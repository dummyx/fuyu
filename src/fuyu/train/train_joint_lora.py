"""Phase 4 Training Script: Native 4th Stream (`motion_proj`) + `Haru-4B` PyTorch PEFT LoRA (`r=16`).

Trains end-to-end on CUDA `bf16` (RTX 5090 / A100 / L4) using a SINGLE `HaruModel` instance:
- Zero-initialized `MotionStreamProjector` (`80-D` body+face -> `2560-D` Haru LM embedding space)
  summed alongside `embed_tokens + model_audio_proj + user_audio_proj`.
- Dynamic PEFT LoRA (`r=16, alpha=32`) across Qwen3.5 full-attention (`q/k/v/o_proj`) and
  GatedDeltaNet (`in_proj_qkv, out_proj`) projections with gradient checkpointing.
- Frozen-teacher voice-preservation loss computed on the SAME model via
  `with model.lm.disable_adapter():` under `torch.no_grad()` (top-256 + PAD/EOP exact KL +
  hidden drift anchor + `model.head` MeanFlow audio velocity MSE).
- 3-mode training mixture:
  1. Audio-duplex acting (`BEAT2 + Seamless`, 50%): pre-scaled audio latents + `motion_proj(z_{t-1})`
  2. Open-vocabulary text-to-motion (`Motion-X++`, 25%): `<|im_start|>user\\n{caption}<|im_end|>\\n`
     followed by silent acting ticks with `motion_proj(z_{t-1})` supervising `ActionChunkMeanFlowDiT`
  3. Audio-only duplex replay (`BEAT2`, 25%, `motion_proj` off): pure voice & turn-taking KL replay
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fuyu.data.dataset import split_source_files
from fuyu.data.retarget_smplx_vrm import FACE_FEATURE_DIM, canonicalize_face_features
from fuyu.modeling.action_chunk_dit import (
    ActionChunkMeanFlowDiT,
    MotionStreamProjector,
    MotionTextContrastiveHead,
)
from fuyu.modeling.motion_vae_v2 import FactoredCausalVRMVAE, sanitize_motion_window
from fuyu.modeling.semantic_head import SemanticActingHead, SemanticActingLoss
from fuyu.train.train_motion_vae import select_device
from fuyu.vrm.spec import VRM_SUBFRAMES_PER_TICK


def build_haru_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "out_proj",
    ),
):
    """Create a PEFT `LoraConfig` targeting `Haru-4B`'s Qwen3.5 backbone projections."""
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise ImportError(
            "Phase 4 LoRA fine-tuning requires optional dependencies: `uv sync --extra haru`."
        ) from exc

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=list(target_modules),
    )


def _discover_matching_linear_targets(
    lm: nn.Module,
    candidates: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"),
) -> list[str]:
    leaf_names: set[str] = set()
    for name, mod in lm.named_modules():
        if isinstance(mod, nn.Linear):
            leaf_names.add(name.rsplit(".", 1)[-1])
    matched = [c for c in candidates if c in leaf_names]
    if not matched:
        raise RuntimeError(
            f"None of candidate LoRA targets {candidates} found in lm Linear leaves: {sorted(leaf_names)[:20]}"
        )
    return matched


def _load_window_for_lora(
    npz_path: Path,
    window_ticks: int,
    pad_token_id: int,
    rng: random.Random,
    deterministic: bool = False,
) -> dict:
    """Load one window directly for Phase 4 including `text_tokens` and `caption_text`."""
    win_frames = window_ticks * VRM_SUBFRAMES_PER_TICK
    with np.load(npz_path, allow_pickle=False) as d:
        mot_raw = np.asarray(d["motion_30hz"], dtype=np.float32)
        n_ticks = max(1, mot_raw.shape[0] // VRM_SUBFRAMES_PER_TICK)
        if n_ticks > window_ticks:
            start = 0 if deterministic else rng.randint(0, n_ticks - window_ticks)
        else:
            start = 0
        end = start + window_ticks

        def _slice_30(arr: np.ndarray) -> np.ndarray:
            lo = start * VRM_SUBFRAMES_PER_TICK
            hi = end * VRM_SUBFRAMES_PER_TICK
            w = arr[lo:hi]
            if w.shape[0] < win_frames:
                pad_n = win_frames - w.shape[0]
                w = np.concatenate([w, np.repeat(w[-1:], pad_n, axis=0)], axis=0)
            return w

        def _slice_75(key: str, tail: tuple[int, ...], dtype, fill: float = 0.0) -> np.ndarray:
            if key not in d:
                return np.full((window_ticks, *tail), fill, dtype=dtype)
            arr = np.asarray(d[key], dtype=dtype)
            w = arr[start:end]
            if w.shape[0] < window_ticks:
                pad_n = window_ticks - w.shape[0]
                if w.shape[0] > 0:
                    w = np.concatenate([w, np.repeat(w[-1:], pad_n, axis=0)], axis=0)
                else:
                    w = np.full((window_ticks, *tail), fill, dtype=dtype)
            return w

        mot_win = _slice_30(mot_raw)
        emo_win = _slice_75("emotion", (5,), np.float32)
        va_win = _slice_75("valence_arousal", (2,), np.float32)
        act_win = _slice_75("act_idx", (), np.int64)
        look_win = _slice_75("look_at_deg", (2,), np.float32)
        blink_win = _slice_75("blink", (1,), np.float32)
        aud_win = _slice_75("audio_latent", (64,), np.float32)
        uaud_win = _slice_75("user_audio_latent", (64,), np.float32)
        tok_win = _slice_75("text_tokens", (), np.int64, fill=float(pad_token_id))
        has_audio = _slice_75("has_audio_mask", (), bool, fill=1.0)

        if "face_30hz" in d:
            face_win = _slice_30(np.asarray(d["face_30hz"], dtype=np.float32))
            has_face = _slice_75("has_face_mask", (), bool, fill=1.0)
        else:
            flame_win = _slice_75("flame_top_pcs", (10,), np.float32)
            face_win, f_mask = canonicalize_face_features(
                num_frames_30hz=win_frames,
                emotion_5=emo_win,
                flame_top10=flame_win if "flame_top_pcs" in d else None,
                gaze_deg_2=look_win,
                blink_1=blink_win,
            )
            has_face = f_mask[:window_ticks]

        cap_text = str(d["caption_text"].item()) if "caption_text" in d else ""
        cap_emb = (
            np.asarray(d["caption_emb"], dtype=np.float32).reshape(-1)
            if "caption_emb" in d
            else np.zeros((2560,), dtype=np.float32)
        )

    return {
        "motion_30hz": torch.from_numpy(mot_win),
        "face_30hz": torch.from_numpy(face_win.astype(np.float32)),
        "audio_latent": torch.from_numpy(aud_win),
        "user_audio_latent": torch.from_numpy(uaud_win),
        "text_tokens": torch.from_numpy(tok_win),
        "has_audio_mask": torch.from_numpy(has_audio),
        "has_face_mask": torch.from_numpy(has_face),
        "emotion": torch.from_numpy(emo_win),
        "valence_arousal": torch.from_numpy(va_win),
        "act_idx": torch.from_numpy(act_win),
        "look_at_deg": torch.from_numpy(look_win),
        "blink": torch.from_numpy(blink_win),
        "caption_text": cap_text,
        "caption_emb": torch.from_numpy(cap_emb),
    }


def _collate_lora_samples(samples: list[dict], device: torch.device) -> dict:
    out: dict = {}
    for k in samples[0]:
        if k == "caption_text":
            out[k] = [s[k] for s in samples]
        else:
            out[k] = torch.stack([s[k] for s in samples], dim=0).to(device, non_blocking=True)
    return out


def _compute_topk_pad_kl(
    h_lora: torch.Tensor,
    h_ref: torch.Tensor,
    out_emb: torch.Tensor,
    special_ids: torch.Tensor,
    topk: int = 256,
) -> tuple[torch.Tensor, float]:
    """Memory-safe KL(p_ref || p_lora) over ref's top-K tokens + special {PAD, EOP} tokens.

    Avoids materializing giant `(B, T, 248k)` autograd graphs while guaranteeing exact
    preservation of both the dominant next-token distribution and PAD/EOP turn-taking logits.
    """
    b, t, h_dim = h_lora.shape
    h_l_flat = h_lora.reshape(b * t, h_dim).float()
    h_r_flat = h_ref.reshape(b * t, h_dim).float()
    w_emb = out_emb.float()

    with torch.no_grad():
        # Compute ref top-K in small position chunks to cap peak VRAM
        top_ids_list = []
        chunk = 16
        for s in range(0, h_r_flat.shape[0], chunk):
            lg = h_r_flat[s : s + chunk] @ w_emb.T  # (chunk, vocab)
            _, idx = torch.topk(lg, k=min(topk, lg.shape[-1]), dim=-1)
            top_ids_list.append(idx)
        top_ids = torch.cat(top_ids_list, dim=0)  # (N, topk)
        spec_exp = special_ids.view(1, -1).expand(top_ids.shape[0], -1)
        cand_ids = torch.cat((top_ids, spec_exp), dim=-1)  # (N, topk + n_spec)

    # Gather candidate embeddings: (N, C, H) — small tensor!
    cand_w = out_emb[cand_ids].float()
    logits_r = torch.einsum("nh,nch->nc", h_r_flat, cand_w).detach()
    logits_l = torch.einsum("nh,nch->nc", h_l_flat, cand_w)

    log_p_r = F.log_softmax(logits_r, dim=-1)
    p_r = log_p_r.exp()
    log_p_l = F.log_softmax(logits_l, dim=-1)
    kl = F.kl_div(log_p_l, p_r, reduction="batchmean", log_target=False)

    # PAD/EOP agreement rate on the special-token slice
    n_spec = int(special_ids.numel())
    with torch.no_grad():
        agree = float(
            (logits_l[:, -n_spec:].argmax(dim=-1) == logits_r[:, -n_spec:].argmax(dim=-1))
            .float()
            .mean()
            .item()
        )
    return kl, agree


def _load_stage1_v2(
    stage1_ckpt: Path,
    device: torch.device,
) -> tuple[FactoredCausalVRMVAE, ActionChunkMeanFlowDiT, SemanticActingHead, MotionTextContrastiveHead | None, dict]:
    ckpt = torch.load(stage1_ckpt, map_location=device, weights_only=True)
    vcfg = ckpt.get("vae_config") or ckpt.get("config", {}).get("vae_config") or {}
    dcfg = ckpt.get("dit_config") or ckpt.get("config") or {}

    vae = FactoredCausalVRMVAE(
        profile_name=str(vcfg.get("profile_name", "full_body_52")),
        body_latent_dim=int(vcfg.get("body_latent_dim", 64)),
        face_latent_dim=int(vcfg.get("face_latent_dim", 16)),
        body_hidden_dim=int(vcfg.get("body_hidden_dim", 640)),
        body_res_blocks=int(vcfg.get("body_res_blocks", 4)),
        face_dim=int(vcfg.get("face_dim", FACE_FEATURE_DIM)),
        face_hidden_dim=int(vcfg.get("face_hidden_dim", 192)),
        face_res_blocks=int(vcfg.get("face_res_blocks", 3)),
    ).to(device)
    vae.load_state_dict(ckpt["factored_vae"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    dit = ActionChunkMeanFlowDiT(
        hidden_size=int(dcfg.get("hidden_size", 2560)),
        audio_latent_dim=int(dcfg.get("audio_latent_dim", 64)),
        latent_dim=int(dcfg.get("latent_dim", vae.total_latent_dim)),
        body_latent_dim=int(dcfg.get("body_latent_dim", vae.body_latent_dim)),
        chunk_horizon=int(dcfg.get("chunk_horizon", 12)),
        history_ticks=int(dcfg.get("history_ticks", 6)),
        d_model=int(dcfg.get("d_model", 512)),
        num_layers=int(dcfg.get("num_layers", 6)),
        num_heads=int(dcfg.get("num_heads", 8)),
    ).to(device)
    dit.load_state_dict(ckpt["action_dit"])

    sem_head = SemanticActingHead(hidden_size=2560, head_hidden_dim=512, act_embed_dim=64).to(device)
    sem_head.load_state_dict(ckpt["semantic_head"])

    ctr_head = None
    if "contrastive_head" in ckpt:
        ctr_head = MotionTextContrastiveHead(
            hidden_size=2560, latent_dim=vae.total_latent_dim, proj_dim=256
        ).to(device)
        ctr_head.load_state_dict(ckpt["contrastive_head"])

    return vae, dit, sem_head, ctr_head, ckpt


def train_joint_lora(
    stage1_ckpt: Path = Path("checkpoints/v2_stage1_action_dit.pt"),
    haru_repo: str = "higurashi-ai/Haru-4B",
    beat2_dir: Path = Path("data/beat2_vrm"),
    motionx_dir: Path = Path("data/motionx_vrm"),
    seamless_dir: Path = Path("data/seamless_vrm"),
    adapter_out_dir: Path = Path("checkpoints/v2_haru_lora_adapter"),
    motion_proj_out: Path = Path("checkpoints/v2_motion_proj.pt"),
    stage2_dit_out: Path = Path("checkpoints/v2_stage2_action_dit.pt"),
    voice_check_out: Path = Path("outputs/v2_phase4_voice_check.json"),
    rank: int = 16,
    steps: int = 1200,
    micro_batch: int = 2,
    grad_accum: int = 8,
    window_ticks: int = 32,
    lr_lora: float = 5e-5,
    lr_motion_proj: float = 1e-4,
    lr_heads: float = 3e-5,
    w_kl: float = 1.0,
    w_h_drift: float = 0.25,
    w_aud_head: float = 0.5,
    save_every: int = 300,
    device_str: str = "auto",
    seed: int = 42,
) -> Path:
    from haru import HaruModel
    from peft import get_peft_model

    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = select_device(device_str)
    if device.type != "cuda":
        raise RuntimeError(f"Phase 4 LoRA requires CUDA bf16, got device={device}")

    vae, dit, sem_head, ctr_head, s1_ckpt = _load_stage1_v2(stage1_ckpt, device=device)
    sem_criterion = SemanticActingLoss(focal_gamma=1.5).to(device)

    print(f"[Phase 4] Loading {haru_repo} in bf16 on {device}...", flush=True)
    haru = HaruModel.from_pretrained(haru_repo, device=device, dtype=torch.bfloat16)
    haru.eval()
    for p in haru.parameters():
        p.requires_grad_(False)

    targets = _discover_matching_linear_targets(haru.lm)
    lora_cfg = build_haru_lora_config(r=rank, lora_alpha=rank * 2, lora_dropout=0.05, target_modules=targets)
    haru.lm = get_peft_model(haru.lm, lora_cfg)
    haru.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    haru.lm.print_trainable_parameters()

    motion_proj = MotionStreamProjector(latent_dim=vae.total_latent_dim, hidden_size=2560).to(
        device=device, dtype=torch.bfloat16
    )

    # Leak-free splits
    beat_tr, beat_va = split_source_files(beat2_dir, "beat2", val_ratio=0.15, seed=seed)
    mx_tr, _ = split_source_files(motionx_dir, "motionx", val_ratio=0.15, seed=seed)
    sm_tr, _ = split_source_files(seamless_dir, "seamless", val_ratio=0.15, seed=seed)
    audio_pool = beat_tr + sm_tr
    if not audio_pool or not mx_tr:
        raise RuntimeError(f"Need non-empty BEAT2/Seamless ({len(audio_pool)}) and Motion-X++ ({len(mx_tr)}) splits.")
    print(
        f"[Phase 4] Pools: audio_duplex={len(audio_pool)} (beat2={len(beat_tr)}, seamless={len(sm_tr)}) "
        f"| motionx={len(mx_tr)} | val_beat2={len(beat_va)} | targets={targets}",
        flush=True,
    )

    pad_id = int(haru.config.pad_token_id)
    eop_id = int(getattr(haru.config, "eop_token_id", pad_id))
    special_ids = torch.tensor(sorted({pad_id, eop_id}), device=device, dtype=torch.long)

    lora_params = [p for p in haru.lm.parameters() if p.requires_grad]
    head_params = list(dit.parameters()) + list(sem_head.parameters()) + (
        list(ctr_head.parameters()) if ctr_head is not None else []
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
            {"params": list(motion_proj.parameters()), "lr": lr_motion_proj, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_heads, "weight_decay": 1e-4},
        ]
    )

    warmup = min(100, max(10, steps // 10))

    def _lr_mult(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)
    k_hist = dit.history_ticks
    horizon = dit.chunk_horizon
    eff_win = max(window_ticks, k_hist + horizon + 2)
    out_emb = haru.output_embedding  # frozen (vocab, 2560) bf16

    def _run_lm(emb: torch.Tensor) -> torch.Tensor:
        return haru.lm(inputs_embeds=emb, use_cache=False).last_hidden_state

    def _audio_head_drift(h_lora: torch.Tensor, h_ref: torch.Tensor) -> torch.Tensor:
        # Compare 1-step MeanFlow audio head velocity outputs on random noise at a subset of positions
        b_sz, t_len, h_dim = h_lora.shape
        n_pick = min(16, b_sz * t_len)
        idx = torch.randperm(b_sz * t_len, device=device)[:n_pick]
        hl = h_lora.reshape(-1, h_dim)[idx].to(torch.bfloat16)
        hr = h_ref.reshape(-1, h_dim)[idx].to(torch.bfloat16).detach()
        z_n = torch.randn(n_pick, haru.config.latent_dim, device=device, dtype=torch.bfloat16)
        g = torch.full((n_pick,), float(haru.head.config.guidance_scale), device=device, dtype=torch.float32)
        c_l = haru.head.cond_proj(hl)
        with torch.no_grad():
            c_r = haru.head.cond_proj(hr)
            v_r = haru.head.velocity(z_n, c_r, 0.0, 1.0, g).float()
        v_l = haru.head.velocity(z_n, c_l, 0.0, 1.0, g).float()
        return F.mse_loss(v_l, v_r)

    def _audio_duplex_microstep(batch: dict, enable_motion: bool) -> dict[str, torch.Tensor | float]:
        mot = batch["motion_30hz"]
        fac = batch["face_30hz"]
        aud = batch["audio_latent"]  # ALREADY scaled! Do NOT call haru.scale_latents!
        uaud = batch["user_audio_latent"]  # ALREADY scaled!
        tok = batch["text_tokens"].clamp(min=0)
        has_aud = batch["has_audio_mask"]
        has_fac = batch["has_face_mask"]

        with torch.no_grad():
            z_mu, _ = vae.encode(sanitize_motion_window(mot, vae.profile), fac)  # (B, T, D)

        # Strictly causal shift: position t receives (tok[t-1], aud[t-1], uaud[t-1], z[t-1])
        b_sz, t_len, _ = aud.shape
        tok_in = torch.cat((torch.full((b_sz, 1), pad_id, device=device, dtype=torch.long), tok[:, :-1]), dim=1)
        aud_in = torch.cat((torch.zeros(b_sz, 1, 64, device=device), aud[:, :-1]), dim=1).to(torch.bfloat16)
        uaud_in = torch.cat((torch.zeros(b_sz, 1, 64, device=device), uaud[:, :-1]), dim=1).to(torch.bfloat16)
        z_prev = torch.cat((torch.zeros(b_sz, 1, vae.total_latent_dim, device=device), z_mu[:, :-1]), dim=1).to(torch.bfloat16)

        with torch.no_grad():
            base_emb = (
                haru.lm.get_input_embeddings()(tok_in)
                + haru.model_audio_proj(aud_in)
                + haru.user_audio_proj(uaud_in)
            )
            with haru.lm.disable_adapter():
                h_ref = _run_lm(base_emb)

        emb_in = base_emb + motion_proj(z_prev) if enable_motion else base_emb
        h_lora = _run_lm(emb_in)

        kl_loss, pad_agree = _compute_topk_pad_kl(h_lora, h_ref, out_emb, special_ids, topk=256)
        h_drift = F.mse_loss(h_lora.float(), h_ref.float().detach())
        aud_mse = _audio_head_drift(h_lora, h_ref)

        loss = w_kl * kl_loss + w_h_drift * h_drift + w_aud_head * aud_mse
        mf_val = 0.0
        if enable_motion:
            h_f32 = h_lora.float()
            sem_out = sem_head(h_f32)
            t_a = rng.randint(k_hist, t_len - horizon)
            z_hist = z_mu[:, t_a - k_hist : t_a, :]
            tgt_chunk = z_mu[:, t_a : t_a + horizon, :]
            c_dit, htok = dit.encode_conditions(
                h_t=h_f32[:, t_a, :],
                audio_latent_t=aud[:, t_a, :],
                user_audio_latent_t=uaud[:, t_a, :],
                emotion_weights=sem_out.emotion_weights[:, t_a, :],
                valence_arousal=sem_out.valence_arousal[:, t_a, :],
                act_embed=sem_out.act_embed[:, t_a, :],
                z_history=z_hist,
                has_audio_mask=has_aud[:, t_a],
            )
            mf_loss, _, _ = dit.compute_chunk_meanflow_loss(
                tgt_chunk, c_dit, htok, z_hist_last=z_hist[:, -1, :], has_face_mask=has_fac[:, t_a : t_a + horizon]
            )
            sem_l = sem_criterion(
                sem_out,
                target_emotion=batch["emotion"],
                target_va=batch["valence_arousal"],
                target_act_idx=batch["act_idx"],
                target_look_at_deg=batch["look_at_deg"],
                target_blink=batch["blink"],
            )["semantic_total"]
            loss = loss + mf_loss + 0.3 * sem_l
            mf_val = float(mf_loss.item())

        return {
            "loss": loss,
            "kl": float(kl_loss.item()),
            "aud_mse": float(aud_mse.item()),
            "pad_agree": pad_agree,
            "mf": mf_val,
        }

    def _motionx_text_microstep(batch: dict) -> dict[str, torch.Tensor | float]:
        mot = batch["motion_30hz"]
        fac = batch["face_30hz"]
        has_fac = batch["has_face_mask"]
        captions: list[str] = batch["caption_text"]

        with torch.no_grad():
            z_mu, _ = vae.encode(sanitize_motion_window(mot, vae.profile), fac)  # (B, T, D)

        b_sz = mot.shape[0]
        # Build per-item prompt tokens + T silent acting ticks (all padded to same prompt len)
        prompt_ids_list = []
        for cap in captions:
            clean = (cap or "").strip() or "standing naturally"
            p_str = f"<|im_start|>user\n{clean[:220]}<|im_end|>\n"
            ids = haru.tokenizer.encode(p_str, add_special_tokens=False).ids[:64]
            if not ids:
                ids = [pad_id]
            prompt_ids_list.append(ids)
        max_p = max(len(x) for x in prompt_ids_list)
        # Left-pad prompts with pad_id so the acting tick stream aligns across the micro-batch
        p_mat = torch.full((b_sz, max_p), pad_id, device=device, dtype=torch.long)
        for i, ids in enumerate(prompt_ids_list):
            p_mat[i, max_p - len(ids) :] = torch.tensor(ids, device=device, dtype=torch.long)

        t_act = min(eff_win, k_hist + horizon + 2)
        act_toks = torch.full((b_sz, t_act), pad_id, device=device, dtype=torch.long)
        full_toks = torch.cat((p_mat, act_toks), dim=1)  # (B, max_p + t_act)

        z_prev = torch.cat(
            (torch.zeros(b_sz, 1, vae.total_latent_dim, device=device), z_mu[:, : t_act - 1]), dim=1
        ).to(torch.bfloat16)

        with torch.no_grad():
            tok_emb = haru.lm.get_input_embeddings()(full_toks)
            with haru.lm.disable_adapter():
                h_ref_full = _run_lm(tok_emb)

        m_emb = motion_proj(z_prev)
        pad_zero_m = torch.zeros(b_sz, max_p, 2560, device=device, dtype=torch.bfloat16)
        emb_in = tok_emb + torch.cat((pad_zero_m, m_emb), dim=1)
        h_lora_full = _run_lm(emb_in)

        h_act = h_lora_full[:, max_p:, :].float()  # (B, t_act, 2560)
        h_ref_p = h_ref_full[:, max_p - 1 : max_p, :]
        h_lora_p = h_lora_full[:, max_p - 1 : max_p, :]
        kl_p, _ = _compute_topk_pad_kl(h_lora_p, h_ref_p, out_emb, special_ids, topk=128)

        sem_out = sem_head(h_act)
        t_a = k_hist
        z_hist = z_mu[:, :k_hist, :]
        tgt_chunk = z_mu[:, t_a : t_a + horizon, :]
        has_a = torch.zeros((b_sz,), device=device, dtype=torch.bool)
        c_dit, htok = dit.encode_conditions(
            h_t=h_act[:, t_a, :],
            audio_latent_t=None,
            user_audio_latent_t=None,
            emotion_weights=sem_out.emotion_weights[:, t_a, :],
            valence_arousal=sem_out.valence_arousal[:, t_a, :],
            act_embed=sem_out.act_embed[:, t_a, :],
            z_history=z_hist,
            has_audio_mask=has_a,
        )
        mf_loss, z0_hat, t_flow = dit.compute_chunk_meanflow_loss(
            tgt_chunk, c_dit, htok, z_hist_last=z_hist[:, -1, :], has_face_mask=has_fac[:, t_a : t_a + horizon]
        )
        loss = mf_loss + 0.5 * kl_p
        if ctr_head is not None and b_sz >= 2:
            low_n = t_flow < 0.7
            if int(low_n.sum().item()) >= 2:
                loss = loss + 0.10 * ctr_head(z0_hat.float(), batch["caption_emb"].float(), valid_mask=low_n)

        return {"loss": loss, "kl": float(kl_p.item()), "mf": float(mf_loss.item())}

    @torch.no_grad()
    def _voice_preservation_eval() -> dict[str, float]:
        haru.lm.eval()
        motion_proj.eval()
        kls, agrees, aud_mses = [], [], []
        eval_files = beat_va[: min(24, len(beat_va))]
        for i in range(0, len(eval_files), micro_batch):
            chunk_f = eval_files[i : i + micro_batch]
            if not chunk_f:
                continue
            samps = [_load_window_for_lora(p, eff_win, pad_id, rng, deterministic=True) for p in chunk_f]
            b = _collate_lora_samples(samps, device)
            res = _audio_duplex_microstep(b, enable_motion=False)
            kls.append(float(res["kl"]))
            agrees.append(float(res["pad_agree"]))
            aud_mses.append(float(res["aud_mse"]))
        haru.lm.train()
        motion_proj.train()
        return {
            "val_kl_top256_pad": round(float(np.mean(kls)) if kls else 0.0, 5),
            "val_pad_eop_agreement": round(float(np.mean(agrees)) if agrees else 0.0, 4),
            "val_audio_head_mse": round(float(np.mean(aud_mses)) if aud_mses else 0.0, 6),
        }

    def _save_all(step_idx: int) -> None:
        adapter_out_dir.mkdir(parents=True, exist_ok=True)
        haru.lm.save_pretrained(str(adapter_out_dir))
        motion_proj_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "checkpoint_version": "fuyu.v2.motion_proj",
                "motion_proj": {k: v.detach().cpu() for k, v in motion_proj.state_dict().items()},
                "latent_dim": vae.total_latent_dim,
                "hidden_size": 2560,
                "step": step_idx,
            },
            motion_proj_out,
        )
        torch.save(
            {
                "checkpoint_version": "fuyu.v2",
                "factored_vae": {k: v.detach().cpu() for k, v in vae.state_dict().items()},
                "vae_config": s1_ckpt.get("vae_config") or vae.config_dict(),
                "action_dit": {k: v.detach().cpu() for k, v in dit.state_dict().items()},
                "dit_config": dit.config_dict(),
                "semantic_head": {k: v.detach().cpu() for k, v in sem_head.state_dict().items()},
                **(
                    {"contrastive_head": {k: v.detach().cpu() for k, v in ctr_head.state_dict().items()}}
                    if ctr_head is not None
                    else {}
                ),
                "config": {
                    **(s1_ckpt.get("config") or {}),
                    "architecture": "v2",
                    "lora_step": step_idx,
                    "has_motion_proj": True,
                },
                "step": step_idx,
            },
            stage2_dit_out,
        )

    haru.lm.train()
    motion_proj.train()
    dit.train()
    sem_head.train()
    if ctr_head is not None:
        ctr_head.train()

    t_start = time.perf_counter()
    log_loss, log_kl, log_mf, log_mx_mf, log_aud = [], [], [], [], []

    for step_idx in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(grad_accum):
            # 50% audio-duplex (0,1,2,3), 25% Motion-X++ text-to-motion (4,5), 25% audio-only replay (6,7)
            slot = micro % 4
            if slot in (0, 1):
                picks = [rng.choice(audio_pool) for _ in range(micro_batch)]
                batch = _collate_lora_samples(
                    [_load_window_for_lora(p, eff_win, pad_id, rng) for p in picks], device
                )
                out = _audio_duplex_microstep(batch, enable_motion=True)
                log_kl.append(float(out["kl"]))
                log_mf.append(float(out["mf"]))
                log_aud.append(float(out["aud_mse"]))
            elif slot == 2:
                picks = [rng.choice(mx_tr) for _ in range(micro_batch)]
                batch = _collate_lora_samples(
                    [_load_window_for_lora(p, eff_win, pad_id, rng) for p in picks], device
                )
                out = _motionx_text_microstep(batch)
                log_mx_mf.append(float(out["mf"]))
            else:
                picks = [rng.choice(beat_tr) for _ in range(micro_batch)]
                batch = _collate_lora_samples(
                    [_load_window_for_lora(p, eff_win, pad_id, rng) for p in picks], device
                )
                out = _audio_duplex_microstep(batch, enable_motion=False)
                log_kl.append(float(out["kl"]))
                log_aud.append(float(out["aud_mse"]))

            loss_scaled = out["loss"] / float(grad_accum)
            loss_scaled.backward()
            log_loss.append(float(out["loss"].item()))

        torch.nn.utils.clip_grad_norm_(lora_params + list(motion_proj.parameters()) + head_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step_idx in (1, 5, 20) or step_idx % 50 == 0 or step_idx == steps:
            elapsed = time.perf_counter() - t_start
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            mp_norm = float(motion_proj.fc2.weight.detach().float().norm().item())
            print(
                f"[Phase 4 step {step_idx:04d}/{steps:04d}] {elapsed:.0f}s | lr={optimizer.param_groups[0]['lr']:.2e} "
                f"| loss={np.mean(log_loss):.4f} mf={np.mean(log_mf) if log_mf else 0:.4f} "
                f"mx_mf={np.mean(log_mx_mf) if log_mx_mf else 0:.4f} kl={np.mean(log_kl) if log_kl else 0:.4f} "
                f"aud_mse={np.mean(log_aud) if log_aud else 0:.5f} | mp_fc2_norm={mp_norm:.4f} | peak_vram={vram_gb:.1f}GB",
                flush=True,
            )
            log_loss.clear()
            log_kl.clear()
            log_mf.clear()
            log_mx_mf.clear()
            log_aud.clear()

        if step_idx % save_every == 0 or step_idx == steps:
            vc = _voice_preservation_eval()
            print(f"[Phase 4 voice check @ step {step_idx}] {vc}", flush=True)
            _save_all(step_idx)
            voice_check_out.parent.mkdir(parents=True, exist_ok=True)
            voice_check_out.write_text(
                json.dumps({"step": step_idx, "targets": targets, "rank": rank, **vc}, indent=2),
                encoding="utf-8",
            )

    print(
        f"[Phase 4] Done -> adapter={adapter_out_dir}, motion_proj={motion_proj_out}, dit={stage2_dit_out}",
        flush=True,
    )
    return stage2_dit_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Joint Haru-4B LoRA + motion_proj + ActionDiT")
    parser.add_argument("--stage1-ckpt", type=Path, default=Path("checkpoints/v2_stage1_action_dit.pt"))
    parser.add_argument("--haru-repo", type=str, default="higurashi-ai/Haru-4B")
    parser.add_argument("--beat2-dir", type=Path, default=Path("data/beat2_vrm"))
    parser.add_argument("--motionx-dir", type=Path, default=Path("data/motionx_vrm"))
    parser.add_argument("--seamless-dir", type=Path, default=Path("data/seamless_vrm"))
    parser.add_argument("--adapter-out", type=Path, default=Path("checkpoints/v2_haru_lora_adapter"))
    parser.add_argument("--motion-proj-out", type=Path, default=Path("checkpoints/v2_motion_proj.pt"))
    parser.add_argument("--dit-out", type=Path, default=Path("checkpoints/v2_stage2_action_dit.pt"))
    parser.add_argument("--voice-check-out", type=Path, default=Path("outputs/v2_phase4_voice_check.json"))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--window-ticks", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=300)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    train_joint_lora(
        stage1_ckpt=args.stage1_ckpt,
        haru_repo=args.haru_repo,
        beat2_dir=args.beat2_dir,
        motionx_dir=args.motionx_dir,
        seamless_dir=args.seamless_dir,
        adapter_out_dir=args.adapter_out,
        motion_proj_out=args.motion_proj_out,
        stage2_dit_out=args.dit_out,
        voice_check_out=args.voice_check_out,
        rank=args.rank,
        steps=args.steps,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        window_ticks=args.window_ticks,
        save_every=args.save_every,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
