"""Phase 3 Training Script: Receding-Horizon Action-Chunk MeanFlow DiT (`H=12` = `1.6 s`).

Trains `ActionChunkMeanFlowDiT` + `SemanticActingHead` + train-only `MotionTextContrastiveHead`
on top of the frozen Phase 2 `FactoredCausalVRMVAE` (`full_body_52` 64-D + `face` 16-D = 80-D),
across `BEAT2 + Motion-X++ + Seamless Interaction` with:
- Independent modality dropout (`drop_audio=0.40`, `drop_history=0.50`, `drop_semantic=0.15`)
- 2-step receding-horizon rollout consistency loss (`w_rollout=0.35`)
- Symmetric InfoNCE contrastive alignment (`w_ctr=0.15`) on GT & low-noise predicted chunks
- Periodic held-out `Motion-X++` generated 32-way retrieval `R@3` & `BEAT2` jerk/diversity eval
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fuyu.data.dataset import MultiSourceActingDataset, split_source_files
from fuyu.modeling.action_chunk_dit import ActionChunkMeanFlowDiT, MotionTextContrastiveHead
from fuyu.modeling.motion_vae_v2 import FactoredCausalVRMVAE, sanitize_motion_window
from fuyu.modeling.semantic_head import SemanticActingHead, SemanticActingLoss
from fuyu.train.train_motion_vae import (
    ModelEMA,
    make_warmup_cosine_scheduler,
    select_device,
)
from fuyu.vrm.kinematics import forward_kinematics, rot6d_to_matrix, unpack_motion_vector
from fuyu.vrm.spec import ACT_TAGS, VRM_FRAME_RATE_HZ, get_vrm_profile


def load_frozen_factored_vae(
    vae_ckpt_path: Path,
    device: torch.device,
) -> tuple[FactoredCausalVRMVAE, dict, torch.Tensor, torch.Tensor]:
    ckpt = torch.load(vae_ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config") or {}
    vae = FactoredCausalVRMVAE(
        profile_name=str(cfg.get("profile_name", "full_body_52")),
        body_latent_dim=int(cfg.get("body_latent_dim", 64)),
        face_latent_dim=int(cfg.get("face_latent_dim", 16)),
        body_hidden_dim=int(cfg.get("body_hidden_dim", 640)),
        body_res_blocks=int(cfg.get("body_res_blocks", 4)),
        face_dim=int(cfg.get("face_dim", 27)),
        face_hidden_dim=int(cfg.get("face_hidden_dim", 192)),
        face_res_blocks=int(cfg.get("face_res_blocks", 3)),
    ).to(device)
    vae.load_state_dict(ckpt["factored_vae"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    z_mean = ckpt.get("latent_mean")
    z_std = ckpt.get("latent_std")
    if z_mean is None or z_std is None:
        z_mean_t = torch.zeros((vae.total_latent_dim,), device=device, dtype=torch.float32)
        z_std_t = torch.ones((vae.total_latent_dim,), device=device, dtype=torch.float32)
    else:
        z_mean_t = z_mean.to(device=device, dtype=torch.float32).reshape(-1)
        z_std_t = z_std.to(device=device, dtype=torch.float32).reshape(-1).clamp(min=0.15)
    return vae, cfg, z_mean_t, z_std_t


def _compute_multi_source_act_weights(
    sources: list[tuple[str, list[Path], float]],
    max_files_per_source: int = 500,
    min_w: float = 0.4,
    max_w: float = 6.0,
) -> torch.Tensor:
    counts = np.zeros((len(ACT_TAGS),), dtype=np.float64)
    for _src_name, files, _w in sources:
        stride = max(1, len(files) // max_files_per_source)
        for p in files[::stride][:max_files_per_source]:
            try:
                with np.load(p, allow_pickle=False) as d:
                    if "act_idx" not in d:
                        continue
                    ids = np.asarray(d["act_idx"]).reshape(-1)
                    valid = ids[(ids >= 0) & (ids < len(ACT_TAGS))]
                    if valid.size:
                        counts += np.bincount(valid, minlength=len(ACT_TAGS))
            except Exception:
                continue
    present = counts > 0
    if not np.any(present):
        return torch.ones((len(ACT_TAGS),), dtype=torch.float32)
    med = float(np.median(counts[present]))
    w = np.ones((len(ACT_TAGS),), dtype=np.float32)
    for i in range(len(ACT_TAGS)):
        if counts[i] > 0:
            w[i] = float(np.clip(math.sqrt(med / float(counts[i])), min_w, max_w))
    return torch.from_numpy(w)


def _macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((preds == c) & (targets == c)))
        fp = int(np.sum((preds == c) & (targets != c)))
        fn = int(np.sum((preds != c) & (targets == c)))
        if tp + fn == 0:
            continue
        f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0))
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def evaluate_acting_v2(
    vae: FactoredCausalVRMVAE,
    dit: ActionChunkMeanFlowDiT,
    sem_head: SemanticActingHead,
    ctr_head: MotionTextContrastiveHead,
    mx_val_loader: DataLoader | None,
    beat_val_loader: DataLoader | None,
    device: torch.device,
    z_mean: torch.Tensor,
    z_std: torch.Tensor,
) -> dict[str, float]:
    """Validation: Motion-X++ honest frozen-probe R@3, BEAT2 val_mf_loss, act_macro_f1, & multi-tick rollout jerk."""
    dit.eval()
    sem_head.eval()
    ctr_head.eval()
    metrics: dict[str, float] = {}
    k_hist = dit.history_ticks
    horizon = dit.chunk_horizon
    zm = z_mean.view(1, 1, -1)
    zs = z_std.view(1, 1, -1)

    # 1. Held-out Motion-X++ text-to-motion retrieval using GENERATED chunks from caption_emb
    if mx_val_loader is not None:
        gt_chunks_list: list[torch.Tensor] = []
        gen_chunks_list: list[torch.Tensor] = []
        cap_embs_list: list[torch.Tensor] = []
        for b_idx, batch in enumerate(mx_val_loader):
            if b_idx >= 8:
                break
            motion = batch["motion_30hz"].to(device, non_blocking=True)
            face = batch["face_30hz"].to(device, non_blocking=True)
            h_seq = batch["haru_hidden"].to(device, non_blocking=True)
            cap_emb = batch["caption_emb"].to(device, non_blocking=True)

            z_mu, _ = vae.encode(sanitize_motion_window(motion, vae.profile), face)
            z_n = (z_mu - zm) / zs
            t_idx = max(0, min(k_hist, z_n.shape[1] - horizon))
            gt_chunk = z_n[:, t_idx : t_idx + horizon, :]
            if gt_chunk.shape[1] < horizon:
                continue

            sem_out = sem_head(h_seq[:, : t_idx + 1, :])
            h_t = h_seq[:, t_idx, :]
            z_gen = dit.sample_chunk(
                h_t=h_t,
                audio_latent_t=None,
                user_audio_latent_t=None,
                emotion_weights=sem_out.emotion_weights[:, -1, :],
                valence_arousal=sem_out.valence_arousal[:, -1, :],
                act_embed=sem_out.act_embed[:, -1, :],
                z_history=None,
                steps=4,
                cfg_sem=1.65,
                cfg_aud=0.0,
                noise_scale=0.5,
                has_audio=False,
            )
            gt_chunks_list.append(gt_chunk.cpu())
            gen_chunks_list.append(z_gen.cpu())
            cap_embs_list.append(cap_emb.cpu())

        if gen_chunks_list:
            gen_all = torch.cat(gen_chunks_list, dim=0).to(device)
            gt_all = torch.cat(gt_chunks_list, dim=0).to(device)
            cap_all = torch.cat(cap_embs_list, dim=0).to(device)
            gen_r = ctr_head.retrieval_recall_at_k(gen_all, cap_all, ks=(1, 3, 5), pool_size=32)
            gt_r = ctr_head.retrieval_recall_at_k(gt_all, cap_all, ks=(1, 3, 5), pool_size=32)
            metrics["mx_gen_r1"] = gen_r["r_at_1"]
            metrics["mx_gen_r3"] = gen_r["r_at_3"]
            metrics["mx_gen_r5"] = gen_r["r_at_5"]
            metrics["mx_gt_r3"] = gt_r["r_at_3"]

    # 2. Held-out BEAT2 val_mf_loss, act_macro_f1, and multi-tick semi-open-loop rollout jerk & FK diversity
    if beat_val_loader is not None:
        profile = get_vrm_profile(vae.profile_name)
        val_mfs: list[float] = []
        act_preds: list[np.ndarray] = []
        act_tgts: list[np.ndarray] = []
        gen_jerk_sum = 0.0
        gt_jerk_sum = 0.0
        gen_div_list: list[torch.Tensor] = []
        gt_div_list: list[torch.Tensor] = []
        n_b = 0
        for b_idx, batch in enumerate(beat_val_loader):
            if b_idx >= 6:
                break
            motion = batch["motion_30hz"].to(device, non_blocking=True)
            face = batch["face_30hz"].to(device, non_blocking=True)
            h_seq = batch["haru_hidden"].to(device, non_blocking=True)
            aud_seq = batch["audio_latent"].to(device, non_blocking=True)
            uaud_seq = batch["user_audio_latent"].to(device, non_blocking=True)
            has_face = batch["has_face_mask"].to(device, non_blocking=True)
            tgt_act = batch["act_idx"].to(device, non_blocking=True)

            z_mu, _ = vae.encode(sanitize_motion_window(motion, vae.profile), face)
            z_n = (z_mu - zm) / zs
            if z_n.shape[1] < k_hist + horizon:
                continue
            sem_out = sem_head(h_seq.float())
            act_preds.append(sem_out.act_logits.argmax(dim=-1).cpu().numpy().reshape(-1))
            act_tgts.append(tgt_act.cpu().numpy().reshape(-1))

            z_hist = z_n[:, :k_hist, :]
            gt_chunk = z_n[:, k_hist : k_hist + horizon, :]
            c_v, htok_v = dit.encode_conditions(
                h_t=h_seq[:, k_hist, :],
                audio_latent_t=aud_seq[:, k_hist, :],
                user_audio_latent_t=uaud_seq[:, k_hist, :],
                emotion_weights=sem_out.emotion_weights[:, k_hist, :],
                valence_arousal=sem_out.valence_arousal[:, k_hist, :],
                act_embed=sem_out.act_embed[:, k_hist, :],
                z_history=z_hist,
                has_audio_mask=torch.ones((z_n.shape[0],), device=device, dtype=torch.bool),
            )
            mf_v, _, _ = dit.compute_chunk_meanflow_loss(
                gt_chunk, c_v, htok_v, z_hist_last=z_hist[:, -1, :], has_face_mask=has_face[:, k_hist : k_hist + horizon]
            )
            val_mfs.append(float(mf_v.item()))

            # Multi-tick semi-open-loop rollout (K=4 ticks + 2-tick cosine xfade) over 20 ticks
            roll_len = min(20, z_n.shape[1] - k_hist)
            zh_roll = z_hist.clone()
            gen_seq_n: list[torch.Tensor] = []
            active_ch: torch.Tensor | None = None
            prev_tail: torch.Tensor | None = None
            cur = 0
            xf_i = 0
            for step_i in range(roll_len):
                ti = k_hist + step_i
                if active_ch is None or cur >= 4:
                    if active_ch is not None and cur < active_ch.shape[1]:
                        prev_tail = active_ch[:, cur : cur + 2, :]
                        xf_i = 0
                    active_ch = dit.sample_chunk(
                        h_t=h_seq[:, ti, :],
                        audio_latent_t=aud_seq[:, ti, :],
                        user_audio_latent_t=uaud_seq[:, ti, :],
                        emotion_weights=sem_out.emotion_weights[:, ti, :],
                        valence_arousal=sem_out.valence_arousal[:, ti, :],
                        act_embed=sem_out.act_embed[:, ti, :],
                        z_history=zh_roll,
                        steps=4,
                        cfg_sem=1.65,
                        cfg_aud=1.0,
                        noise_scale=0.55,
                        has_audio=True,
                    )
                    cur = 0
                z_step = active_ch[:, cur, :]
                cur += 1
                if prev_tail is not None and xf_i < prev_tail.shape[1]:
                    w = 0.5 * (1.0 - math.cos(math.pi * (xf_i + 1) / (prev_tail.shape[1] + 1)))
                    z_step = (1.0 - w) * prev_tail[:, xf_i, :] + w * z_step
                    xf_i += 1
                gen_seq_n.append(z_step)
                zh_roll = torch.cat((zh_roll[:, 1:, :], z_step.unsqueeze(1)), dim=1)

            z_gen_seq = torch.stack(gen_seq_n, dim=1) * zs + zm
            z_gt_seq = z_mu[:, k_hist : k_hist + roll_len, :]
            z_hist_raw = z_mu[:, :k_hist, :]
            gen_mot, _ = vae.decode(torch.cat((z_hist_raw, z_gen_seq), dim=1))
            gt_mot, _ = vae.decode(torch.cat((z_hist_raw, z_gt_seq), dim=1))
            off30 = k_hist * 4
            gen_mot = gen_mot[:, off30:, :]
            gt_mot = gt_mot[:, off30:, :]

            for label, mot_t in (("gen", gen_mot), ("gt", gt_mot)):
                r6, hips, _ = unpack_motion_vector(mot_t.float(), profile)
                j = forward_kinematics(rot6d_to_matrix(r6), profile, hips_delta_pos=hips)
                vel = (j[:, 1:] - j[:, :-1]) * VRM_FRAME_RATE_HZ
                acc = (vel[:, 1:] - vel[:, :-1]) * VRM_FRAME_RATE_HZ
                jrk = (acc[:, 1:] - acc[:, :-1]) * VRM_FRAME_RATE_HZ
                j_val = float(torch.linalg.norm(jrk, dim=-1).mean().item())
                if label == "gen":
                    gen_jerk_sum += j_val
                    gen_div_list.append(j.mean(dim=1).cpu())
                else:
                    gt_jerk_sum += j_val
                    gt_div_list.append(j.mean(dim=1).cpu())
            n_b += 1

        if n_b > 0:
            gj = gen_jerk_sum / n_b
            tj = gt_jerk_sum / n_b
            metrics["val_mf_loss"] = float(np.mean(val_mfs))
            metrics["beat_act_f1"] = _macro_f1(
                np.concatenate(act_preds), np.concatenate(act_tgts), len(ACT_TAGS)
            )
            metrics["beat_gen_jerk"] = gj
            metrics["beat_gt_jerk"] = tj
            metrics["beat_jerk_ratio"] = gj / max(tj, 1e-6)
            g_pos = torch.cat(gen_div_list, dim=0)
            t_pos = torch.cat(gt_div_list, dim=0)
            g_flat = g_pos.reshape(g_pos.shape[0], -1)
            t_flat = t_pos.reshape(t_pos.shape[0], -1)
            if g_flat.shape[0] >= 4:
                g_div = float(torch.pdist(g_flat).mean().item())
                t_div = float(torch.pdist(t_flat).mean().item())
                metrics["beat_fk_div_ratio"] = g_div / max(t_div, 1e-6)

    return metrics


def train_acting_v2(
    vae_ckpt: Path = Path("checkpoints/v2_stage0_factored_vae.pt"),
    beat2_dir: Path | None = Path("data/beat2_vrm"),
    motionx_dir: Path | None = Path("data/motionx_vrm"),
    seamless_dir: Path | None = Path("data/seamless_vrm"),
    weights: tuple[float, float, float] = (0.50, 0.25, 0.25),
    output_path: Path = Path("checkpoints/v2_stage1_action_dit.pt"),
    d_model: int = 512,
    num_layers: int = 6,
    num_heads: int = 8,
    chunk_horizon: int = 12,
    history_ticks: int = 6,
    epochs: int = 80,
    batch_size: int = 64,
    epoch_samples: int = 24000,
    window_ticks: int = 32,
    lr: float = 2e-4,
    w_rollout: float = 0.35,
    w_ctr: float = 0.15,
    w_sem: float = 0.75,
    ema_decay: float = 0.995,
    val_ratio: float = 0.15,
    lazy_cache_size: int = 64,
    num_workers: int = 4,
    amp_dtype_str: str = "bf16",
    device_str: str = "auto",
    eval_every: int = 5,
    resume: bool = False,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    device = select_device(device_str)
    use_amp = device.type == "cuda" and amp_dtype_str != "none"
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16

    vae, vae_cfg, z_mean, z_std = load_frozen_factored_vae(vae_ckpt, device=device)
    zm_view = z_mean.view(1, 1, -1)
    zs_view = z_std.view(1, 1, -1)
    profile_name = vae.profile_name

    train_sources: list[tuple[str, list[Path], float]] = []
    mx_val_files: list[Path] = []
    beat_val_files: list[Path] = []

    for name, folder, w in (
        ("beat2", beat2_dir, weights[0]),
        ("motionx", motionx_dir, weights[1]),
        ("seamless", seamless_dir, weights[2]),
    ):
        if folder is None or not folder.exists() or w <= 0.0:
            continue
        tr_f, va_f = split_source_files(folder, name, val_ratio=val_ratio, seed=seed)
        if tr_f:
            train_sources.append((name, tr_f, w))
        if name == "motionx":
            mx_val_files = va_f
        elif name == "beat2":
            beat_val_files = va_f
        print(f"[DiT v2] Source {name}: train={len(tr_f)} val={len(va_f)} weight={w:.2f}", flush=True)

    if not train_sources:
        raise RuntimeError("No training datasets found for ActionChunkMeanFlowDiT.")

    min_win = history_ticks + chunk_horizon + 2
    eff_window = max(window_ticks, min_win)

    train_ds = MultiSourceActingDataset(
        sources=train_sources,
        window_ticks=eff_window,
        profile_name=profile_name,
        epoch_samples=epoch_samples,
        deterministic=False,
        lazy_cache_size=lazy_cache_size,
        weighted_sampling=True,
    )
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kwargs)

    mx_val_loader = (
        DataLoader(
            MultiSourceActingDataset(
                sources=[("motionx", mx_val_files, 1.0)],
                window_ticks=eff_window,
                profile_name=profile_name,
                epoch_samples=min(512, len(mx_val_files)),
                deterministic=True,
                lazy_cache_size=lazy_cache_size,
            ),
            batch_size=64,
            shuffle=False,
            num_workers=min(2, num_workers),
        )
        if mx_val_files
        else None
    )
    beat_val_loader = (
        DataLoader(
            MultiSourceActingDataset(
                sources=[("beat2", beat_val_files, 1.0)],
                window_ticks=eff_window,
                profile_name=profile_name,
                epoch_samples=min(384, len(beat_val_files)),
                deterministic=True,
                lazy_cache_size=lazy_cache_size,
            ),
            batch_size=64,
            shuffle=False,
            num_workers=min(2, num_workers),
        )
        if beat_val_files
        else None
    )

    dit = ActionChunkMeanFlowDiT(
        hidden_size=2560,
        audio_latent_dim=64,
        latent_dim=vae.total_latent_dim,
        body_latent_dim=vae.body_latent_dim,
        chunk_horizon=chunk_horizon,
        history_ticks=history_ticks,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)
    sem_head = SemanticActingHead(hidden_size=2560, head_hidden_dim=512, act_embed_dim=64).to(device)
    ctr_head = MotionTextContrastiveHead(hidden_size=2560, latent_dim=vae.total_latent_dim, proj_dim=256).to(device)

    # Wrap all trainable modules for clean EMA + checkpointing
    bundle = nn.ModuleDict({"action_dit": dit, "semantic_head": sem_head, "contrastive_head": ctr_head})
    ema = ModelEMA(bundle, decay=ema_decay)
    act_class_w = _compute_multi_source_act_weights(train_sources, min_w=0.4, max_w=6.0)
    print(
        f"[DiT v2] Act class weights min={act_class_w.min():.2f} max={act_class_w.max():.2f} "
        f"| z_std mean={z_std.mean():.3f}",
        flush=True,
    )
    sem_criterion = SemanticActingLoss(act_class_weights=act_class_w, focal_gamma=1.5).to(device)

    optimizer = torch.optim.AdamW(bundle.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=epochs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = output_path.with_name(f"{output_path.stem}_latest{output_path.suffix}")

    start_epoch = 1
    best_metric = -float("inf")
    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=True)
        bundle.load_state_dict(ckpt["bundle"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric = float(ckpt.get("best_metric", -float("inf")))
        print(f"[DiT v2] Resumed from {latest_path} at epoch {start_epoch} (best={best_metric:.4f})", flush=True)

    n_params = sum(p.numel() for p in bundle.parameters())
    print(
        f"[DiT v2] Trainable params={n_params / 1e6:.2f}M | device={device} | amp={amp_dtype_str if use_amp else 'off'} "
        f"| epochs={epochs} | batch={batch_size} | steps/ep={len(train_loader)}",
        flush=True,
    )

    max_anchor = eff_window - chunk_horizon - 1  # leaves room for t and t+1 rollout

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        bundle.train()
        tot_loss = 0.0
        tot_mf = 0.0
        tot_roll = 0.0
        tot_ctr = 0.0
        n_steps = 0

        for batch in train_loader:
            motion = batch["motion_30hz"].to(device, non_blocking=True)
            face = batch["face_30hz"].to(device, non_blocking=True)
            h_seq = batch["haru_hidden"].to(device, non_blocking=True)
            aud_seq = batch["audio_latent"].to(device, non_blocking=True)
            uaud_seq = batch["user_audio_latent"].to(device, non_blocking=True)
            has_audio = batch["has_audio_mask"].to(device, non_blocking=True)
            has_face = batch["has_face_mask"].to(device, non_blocking=True)
            cap_emb = batch["caption_emb"].to(device, non_blocking=True)
            tgt_emo = batch["emotion"].to(device, non_blocking=True)
            tgt_va = batch["valence_arousal"].to(device, non_blocking=True)
            tgt_act = batch["act_idx"].to(device, non_blocking=True)
            tgt_look = batch["look_at_deg"].to(device, non_blocking=True)
            tgt_blink = batch["blink"].to(device, non_blocking=True)

            with torch.no_grad():
                z_mu_raw, _ = vae.encode(sanitize_motion_window(motion, vae.profile), face)
                z_mu = (z_mu_raw - zm_view) / zs_view

            # Random anchor tick t_a in [history_ticks, max_anchor]
            t_a = int(torch.randint(history_ticks, max_anchor + 1, (1,)).item())
            z_hist = z_mu[:, t_a - history_ticks : t_a, :]
            if torch.rand(1).item() < 0.8:
                z_hist_noisy = z_hist + torch.randn_like(z_hist) * 0.05
            else:
                z_hist_noisy = z_hist
            tgt_chunk0 = z_mu[:, t_a : t_a + chunk_horizon, :]
            tgt_chunk1 = z_mu[:, t_a + 1 : t_a + 1 + chunk_horizon, :]
            face_m0 = has_face[:, t_a : t_a + chunk_horizon]
            face_m1 = has_face[:, t_a + 1 : t_a + 1 + chunk_horizon]

            optimizer.zero_grad(set_to_none=True)
            sem_out = sem_head(h_seq.float())
            # Scheduled GT act_embed teacher-forcing (0.75 -> 0.35) so every ACT_TAG carves a distinct gesture mode
            tf_prob = 0.75 - 0.40 * (float(epoch - 1) / float(max(epochs - 1, 1)))
            gt_act_emb = sem_head.act_embedding_table[tgt_act.clamp(0, len(ACT_TAGS) - 1)]
            use_gt_act = (torch.rand((tgt_act.shape[0], 1, 1), device=device) < tf_prob)
            cond_act_emb = torch.where(use_gt_act, gt_act_emb, sem_out.act_embed)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                c0, htok0 = dit.encode_conditions(
                    h_t=h_seq[:, t_a, :],
                    audio_latent_t=aud_seq[:, t_a, :],
                    user_audio_latent_t=uaud_seq[:, t_a, :],
                    emotion_weights=sem_out.emotion_weights[:, t_a, :],
                    valence_arousal=sem_out.valence_arousal[:, t_a, :],
                    act_embed=cond_act_emb[:, t_a, :],
                    z_history=z_hist_noisy,
                    has_audio_mask=has_audio[:, t_a],
                )
                loss_mf0, z0_hat0, t_flow0 = dit.compute_chunk_meanflow_loss(
                    target_chunk=tgt_chunk0,
                    global_cond=c0,
                    hist_tokens=htok0,
                    z_hist_last=z_hist[:, -1, :],
                    has_face_mask=face_m0,
                )

                # 2-step receding-horizon rollout: feed predicted tick 0 into shifted history at t+1
                loss_roll = torch.zeros((), device=device, dtype=torch.float32)
                if w_rollout > 0.0:
                    pred_tick0 = z0_hat0[:, 0:1, :].detach().clamp(-6.0, 6.0)
                    # Blend clean/noisy history roll based on t_flow0 so high-noise samples don't corrupt step 2
                    trust = (1.0 - t_flow0).view(-1, 1, 1)
                    rolled_tick = trust * pred_tick0 + (1.0 - trust) * tgt_chunk0[:, 0:1, :]
                    z_hist1 = torch.cat((z_hist[:, 1:, :], rolled_tick.to(z_hist.dtype)), dim=1)
                    c1, htok1 = dit.encode_conditions(
                        h_t=h_seq[:, t_a + 1, :],
                        audio_latent_t=aud_seq[:, t_a + 1, :],
                        user_audio_latent_t=uaud_seq[:, t_a + 1, :],
                        emotion_weights=sem_out.emotion_weights[:, t_a + 1, :],
                        valence_arousal=sem_out.valence_arousal[:, t_a + 1, :],
                        act_embed=cond_act_emb[:, t_a + 1, :],
                        z_history=z_hist1,
                        has_audio_mask=has_audio[:, t_a + 1],
                    )
                    loss_roll, _, _ = dit.compute_chunk_meanflow_loss(
                        target_chunk=tgt_chunk1,
                        global_cond=c1,
                        hist_tokens=htok1,
                        z_hist_last=z_hist1[:, -1, :],
                        has_face_mask=face_m1,
                    )

            # FP32 semantic + honest contrastive losses (ctr_head trained strictly on GT; frozen when guiding z0_hat)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                sem_losses = sem_criterion(
                    sem_out,
                    target_emotion=tgt_emo.float(),
                    target_va=tgt_va.float(),
                    target_act_idx=tgt_act,
                    target_look_at_deg=tgt_look.float(),
                    target_blink=tgt_blink.float(),
                )
                has_cap = cap_emb.abs().sum(dim=-1) > 1e-4
                loss_ctr_gt = ctr_head(tgt_chunk0.float(), cap_emb.float(), valid_mask=has_cap)
                low_noise_cap = has_cap & (t_flow0 < 0.65)
                for p in ctr_head.parameters():
                    p.requires_grad_(False)
                loss_ctr_pred = ctr_head(z0_hat0.float(), cap_emb.float(), valid_mask=low_noise_cap)
                for p in ctr_head.parameters():
                    p.requires_grad_(True)
                loss_ctr = loss_ctr_gt + 0.35 * loss_ctr_pred

                loss = (
                    loss_mf0.float()
                    + w_rollout * loss_roll.float()
                    + w_sem * sem_losses["semantic_total"].float()
                    + w_ctr * loss_ctr.float()
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(bundle.parameters(), 1.0)
            optimizer.step()
            ema.update(bundle)

            tot_loss += float(loss.item())
            tot_mf += float(loss_mf0.item())
            tot_roll += float(loss_roll.item())
            tot_ctr += float(loss_ctr.item())
            n_steps += 1

        scheduler.step()
        ep_sec = time.perf_counter() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        msg = (
            f"[DiT v2 ep {epoch:03d}/{epochs:03d}] {ep_sec:.1f}s | lr={cur_lr:.2e} | "
            f"loss={tot_loss / max(n_steps, 1):.4f} mf={tot_mf / max(n_steps, 1):.4f} "
            f"roll={tot_roll / max(n_steps, 1):.4f} ctr={tot_ctr / max(n_steps, 1):.4f}"
        )

        if epoch == 1 or epoch % eval_every == 0 or epoch == epochs:
            orig_sd = {k: v.detach().clone() for k, v in bundle.state_dict().items()}
            ema.load_into(bundle)
            val_m = evaluate_acting_v2(
                vae, dit, sem_head, ctr_head, mx_val_loader, beat_val_loader, device=device, z_mean=z_mean, z_std=z_std
            )
            r3 = val_m.get("mx_gen_r3", 0.0)
            jr = val_m.get("beat_jerk_ratio", 1.0)
            fdr = val_m.get("beat_fk_div_ratio", 1.0)
            val_mf = val_m.get("val_mf_loss", 1.0)
            act_f1 = val_m.get("beat_act_f1", 0.0)
            score = -2.0 * val_mf + 0.5 * r3 + 0.4 * act_f1 - 0.25 * abs(jr - 1.0) - 0.20 * abs(fdr - 1.0)
            msg += (
                f" | VAL mf={val_mf:.4f} act_f1={act_f1:.3f} mx_R@3={r3:.3f} (gt={val_m.get('mx_gt_r3', 0.0):.3f}) "
                f"jerk={jr:.2f}x div={fdr:.2f}x"
            )
            if score > best_metric:
                best_metric = score
                torch.save(
                    {
                        "checkpoint_version": "fuyu.v2",
                        "factored_vae": vae.state_dict(),
                        "vae_config": vae_cfg,
                        "latent_mean": z_mean.detach().cpu(),
                        "latent_std": z_std.detach().cpu(),
                        "action_dit": dit.state_dict(),
                        "dit_config": dit.config_dict(),
                        "semantic_head": sem_head.state_dict(),
                        "contrastive_head": ctr_head.state_dict(),
                        "config": {
                            "architecture": "v2",
                            "vrm_profile": profile_name,
                            **dit.config_dict(),
                            "vae_config": vae_cfg,
                        },
                        "val_metrics": val_m,
                        "epoch": epoch,
                    },
                    output_path,
                )
                msg += " [BEST]"
            bundle.load_state_dict(orig_sd)

        print(msg, flush=True)

        torch.save(
            {
                "checkpoint_version": "fuyu.v2",
                "bundle": bundle.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_metric": best_metric,
            },
            latest_path,
        )

    print(f"[DiT v2] Training complete -> {output_path} (best_score={best_metric:.4f})", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Train Action-Chunk MeanFlow DiT v2")
    parser.add_argument("--vae-ckpt", type=Path, default=Path("checkpoints/v2_stage0_factored_vae.pt"))
    parser.add_argument("--beat2-dir", type=Path, default=Path("data/beat2_vrm"))
    parser.add_argument("--motionx-dir", type=Path, default=Path("data/motionx_vrm"))
    parser.add_argument("--seamless-dir", type=Path, default=Path("data/seamless_vrm"))
    parser.add_argument("--weights", nargs=3, type=float, default=[0.45, 0.35, 0.20])
    parser.add_argument("--out", type=Path, default=Path("checkpoints/v2_stage1_action_dit.pt"))
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--chunk-horizon", type=int, default=12)
    parser.add_argument("--history-ticks", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epoch-samples", type=int, default=20000)
    parser.add_argument("--window-ticks", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lazy-cache-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_acting_v2(
        vae_ckpt=args.vae_ckpt,
        beat2_dir=args.beat2_dir,
        motionx_dir=args.motionx_dir,
        seamless_dir=args.seamless_dir,
        weights=(args.weights[0], args.weights[1], args.weights[2]),
        output_path=args.out,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        chunk_horizon=args.chunk_horizon,
        history_ticks=args.history_ticks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        epoch_samples=args.epoch_samples,
        window_ticks=args.window_ticks,
        lr=args.lr,
        lazy_cache_size=args.lazy_cache_size,
        num_workers=args.num_workers,
        amp_dtype_str=args.amp,
        device_str=args.device,
        eval_every=args.eval_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
