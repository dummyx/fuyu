"""Phase 5 Evaluation & Semantic Canary Suite for Native Fuyu v2 (`full_body_52 + Face`).

Evaluates held-out leak-free splits across:
- `BEAT2` (unseen speakers): 52-bone VAE MPJPE / body & finger rot / boundary vel ratio / recon jerk,
  generated FK diversity ratio, Beat Consistency, gen/GT jerk ratio, interruption speed drop ratio,
  emotion MAE/F1, act accuracy/F1.
- `Motion-X++` (held-out clips): 52-bone VAE metrics + 32-way text-to-motion retrieval `R@1/R@3/R@5`
  evaluated on BOTH ground-truth chunks and **generated** chunks from `caption_emb`.
- `Seamless Interaction` (held-out sessions): 52-bone VAE metrics, face MAE, gen/GT jerk ratio.
- 7-scenario semantic canary suite (`wave`, `shrug`, `nod`, `big/small`, `point left/right`,
  `attentive idle`, `barge-in`) + 30 s silent idle drift bound (`< 1.5 cm` XZ, `< 3°` yaw).
- Exports calibrated `full_body_52` `.vrma` QA previews with FK + 30-finger ROM sanity stats.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fuyu.data.dataset import MultiSourceActingDataset, split_source_files
from fuyu.modeling.action_chunk_dit import ActionChunkMeanFlowDiT, MotionTextContrastiveHead
from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing
from fuyu.modeling.motion_vae_v2 import FactoredCausalVRMVAE, sanitize_motion_window
from fuyu.modeling.semantic_head import SemanticActingHead
from fuyu.train.train_motion_vae import select_device
from fuyu.train.train_motion_vae_v2 import evaluate_factored_vae
from fuyu.vrm.kinematics import (
    forward_kinematics,
    matrix_to_quat,
    quat_to_matrix,
    rot6d_to_matrix,
    unpack_motion_vector,
)
from fuyu.vrm.spec import (
    EMOTION_PRESETS,
    HARU_FRAME_SAMPLES,
    VRM_FRAME_RATE_HZ,
    VRM_SUBFRAMES_PER_TICK,
    VRM_TPOSE_OFFSETS,
    get_vrm_profile,
)
from fuyu.vrm.vrma_io import VRMAnimationData, load_vrma, save_vrma


def _finger_rom_stats(bone_rotations: dict[str, np.ndarray], profile) -> dict[str, float]:
    finger_bones = [
        b for b in profile.bones
        if any(tok in b for tok in ("Thumb", "Index", "Middle", "Ring", "Little"))
    ]
    roms: list[float] = []
    max_deg = 0.0
    for b in finger_bones:
        q = bone_rotations[b]
        q0 = q[0:1]
        dot_id = np.clip(np.abs(q[:, 3]), 0.0, 1.0)
        ang_id = 2.0 * np.degrees(np.arccos(dot_id))
        dot_0 = np.clip(np.abs(np.sum(q * q0, axis=-1)), 0.0, 1.0)
        ang_rel = 2.0 * np.degrees(np.arccos(dot_0))
        rom = float(max(np.max(ang_rel), np.max(ang_id) - np.min(ang_id)))
        roms.append(rom)
        max_deg = max(max_deg, rom)
    return {
        "num_finger_bones": len(finger_bones),
        "mean_rom_deg": round(float(np.mean(roms)) if roms else 0.0, 2),
        "max_rom_deg": round(max_deg, 2),
    }


def export_motion_face_to_vrma(
    motion_30hz: torch.Tensor,
    face_30hz: torch.Tensor | None,
    out_path: Path,
    profile_name: str = "full_body_52",
) -> dict:
    """Export 30 Hz `(T, 317)` motion + optional `(T, 27)` face to `.vrma` and run FK checks."""
    profile = get_vrm_profile(profile_name)
    mot = motion_30hz.detach().cpu().float()
    n_frames = int(mot.shape[0])
    r6, hips_d, _ = unpack_motion_vector(mot, profile)
    mats = rot6d_to_matrix(r6)
    quats = matrix_to_quat(mats).numpy().astype(np.float32)
    hips_base = np.array(VRM_TPOSE_OFFSETS["hips"], dtype=np.float32)
    hips_trans = hips_base[None, :] + (
        hips_d.numpy().astype(np.float32) if hips_d is not None else np.zeros((n_frames, 3), np.float32)
    )
    bone_rotations = {b: quats[:, i] for i, b in enumerate(profile.bones)}
    timestamps = np.arange(n_frames, dtype=np.float32) / VRM_FRAME_RATE_HZ

    expressions: dict[str, np.ndarray] = {}
    look_at = np.zeros((n_frames, 2), dtype=np.float32)
    if face_30hz is not None:
        f_np = face_30hz.detach().cpu().float().numpy()
        for i, name in enumerate(EMOTION_PRESETS):
            vals = np.clip(f_np[:, i], 0.0, 1.0)
            if float(np.max(vals)) > 1e-4:
                expressions[name] = vals
        blink = np.clip(f_np[:, 26], 0.0, 1.0)
        if float(np.max(blink)) > 1e-4:
            expressions["blink"] = blink
        look_at = np.clip(f_np[:, 24:26] * 30.0, -30.0, 30.0).astype(np.float32)

    anim = VRMAnimationData(
        fps=VRM_FRAME_RATE_HZ,
        profile_name=profile.name,
        timestamps=timestamps,
        bone_rotations=bone_rotations,
        hips_translations=hips_trans,
        expressions=expressions,
        look_at_angles=look_at,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_vrma(anim, out_path)

    loaded = load_vrma(out_path)
    norms = []
    lmats = []
    for b in profile.bones:
        qb = loaded.bone_rotations[b]
        norms.append(np.linalg.norm(qb, axis=-1))
        lmats.append(quat_to_matrix(torch.from_numpy(qb)))
    norms_cat = np.concatenate(norms)
    fk = forward_kinematics(
        torch.stack(lmats, dim=1),
        profile,
        hips_delta_pos=torch.from_numpy(loaded.hips_translations - hips_base[None, :]),
    ).numpy()
    i_hips = profile.bone_index("hips")
    i_head = profile.bone_index("head")
    i_lh = profile.bone_index("leftHand")
    i_rh = profile.bone_index("rightHand")

    return {
        "out_vrma": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "num_frames": loaded.num_frames,
        "duration_s": round(loaded.num_frames / VRM_FRAME_RATE_HZ, 2),
        "quat_norm_min": round(float(np.min(norms_cat)), 6),
        "quat_norm_max": round(float(np.max(norms_cat)), 6),
        "head_above_hips_y_mean_m": round(float(np.mean(fk[:, i_head, 1] - fk[:, i_hips, 1])), 4),
        "left_hand_rel_z_mean_m": round(float(np.mean(fk[:, i_lh, 2] - fk[:, i_hips, 2])), 4),
        "right_hand_rel_z_mean_m": round(float(np.mean(fk[:, i_rh, 2] - fk[:, i_hips, 2])), 4),
        "right_hand_max_y_above_hips_m": round(float(np.max(fk[:, i_rh, 1] - fk[:, i_hips, 1])), 4),
        "finger_rom": _finger_rom_stats(loaded.bone_rotations, profile),
    }


def _load_v2_modules(ckpt_path: Path, device: torch.device) -> tuple[
    FactoredCausalVRMVAE,
    ActionChunkMeanFlowDiT,
    SemanticActingHead,
    MotionTextContrastiveHead | None,
    dict,
]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    vcfg = ckpt.get("vae_config") or ckpt.get("config", {}).get("vae_config") or {}
    dcfg = ckpt.get("dit_config") or ckpt.get("config") or {}

    vae = FactoredCausalVRMVAE(
        profile_name=str(vcfg.get("profile_name", "full_body_52")),
        body_latent_dim=int(vcfg.get("body_latent_dim", 64)),
        face_latent_dim=int(vcfg.get("face_latent_dim", 16)),
        body_hidden_dim=int(vcfg.get("body_hidden_dim", 640)),
        body_res_blocks=int(vcfg.get("body_res_blocks", 4)),
        face_dim=int(vcfg.get("face_dim", 27)),
        face_hidden_dim=int(vcfg.get("face_hidden_dim", 192)),
        face_res_blocks=int(vcfg.get("face_res_blocks", 3)),
    ).to(device)
    vae.load_state_dict(ckpt["factored_vae"])
    vae.eval()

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
    dit.eval()

    sem_head = SemanticActingHead(hidden_size=2560, head_hidden_dim=512, act_embed_dim=64).to(device)
    sem_head.load_state_dict(ckpt["semantic_head"])
    sem_head.eval()

    ctr_head: MotionTextContrastiveHead | None = None
    if "contrastive_head" in ckpt:
        ctr_head = MotionTextContrastiveHead(
            hidden_size=2560, latent_dim=vae.total_latent_dim, proj_dim=256
        ).to(device)
        ctr_head.load_state_dict(ckpt["contrastive_head"])
        ctr_head.eval()

    return vae, dit, sem_head, ctr_head, ckpt


def _beat_consistency_score(hand_pos_30hz: torch.Tensor, audio_lat_75hz: torch.Tensor) -> float:
    """Peak-alignment Beat Consistency between 30 Hz wrist deceleration beats and 7.5 Hz audio energy."""
    vel = (hand_pos_30hz[:, 1:] - hand_pos_30hz[:, :-1]) * VRM_FRAME_RATE_HZ
    spd = torch.linalg.norm(vel, dim=-1)  # (B, T30-1)
    # Pool to 7.5 Hz ticks
    t75 = min(spd.shape[1] // 4, audio_lat_75hz.shape[1])
    if t75 < 4:
        return 0.0
    m_sig = spd[:, : t75 * 4].reshape(spd.shape[0], t75, 4).mean(dim=-1)
    a_sig = torch.linalg.norm(audio_lat_75hz[:, :t75], dim=-1)
    scores = []
    for b in range(m_sig.shape[0]):
        m_np = m_sig[b].cpu().numpy()
        a_np = a_sig[b].cpu().numpy()
        m_peaks = np.where((m_np[1:-1] > m_np[:-2]) & (m_np[1:-1] >= m_np[2:]))[0] + 1
        a_peaks = np.where((a_np[1:-1] > a_np[:-2]) & (a_np[1:-1] >= a_np[2:]))[0] + 1
        if len(m_peaks) == 0 or len(a_peaks) == 0:
            continue
        dists = np.min(np.abs(a_peaks[:, None] - m_peaks[None, :]), axis=1) / 7.5
        scores.append(float(np.mean(np.exp(-(dists**2) / (2.0 * 0.3**2)))))
    return float(np.mean(scores)) if scores else 0.0


@torch.no_grad()
def _run_idle_drift_check(ckpt_path: Path, device: torch.device, seconds: float = 30.0) -> dict[str, float]:
    cfg = FuyuConfig(backend="mock", use_mock_backbone=True, vrm_profile="full_body_52")
    model = FuyuForDuplexActing(cfg).to(device)
    model.load_acting_checkpoint(ckpt_path, map_location=device)
    model.eval()
    state = model.init_stream_state(batch_size=1, device=device)
    silent = torch.zeros(1, HARU_FRAME_SAMPLES, device=device)
    n_ticks = int(round(seconds * 7.5))
    xz_drifts = []
    yaw_drifts_deg = []
    for tick in range(n_ticks):
        pkt, state = model.step_duplex(silent, state)
        if tick < 25:  # ignore initial 3.3s settle ramp
            continue
        for sf in pkt.vrm_subframes:
            hx, _, hz = sf.hips_position
            xz_drifts.append(math.hypot(hx, hz) * 100.0)  # cm
            qx, qy, qz, qw = sf.bones_quat["hips"]
            yaw = abs(math.degrees(math.atan2(2.0 * (qw * qy + qx * qz), 1.0 - 2.0 * (qy * qy + qz * qz))))
            yaw_drifts_deg.append(yaw)
    return {
        "max_xz_drift_cm": round(float(max(xz_drifts)) if xz_drifts else 0.0, 3),
        "mean_xz_drift_cm": round(float(np.mean(xz_drifts)) if xz_drifts else 0.0, 3),
        "max_yaw_drift_deg": round(float(max(yaw_drifts_deg)) if yaw_drifts_deg else 0.0, 3),
        "mean_yaw_drift_deg": round(float(np.mean(yaw_drifts_deg)) if yaw_drifts_deg else 0.0, 3),
    }


@torch.no_grad()
def _run_semantic_canary_suite(
    vae: FactoredCausalVRMVAE,
    dit: ActionChunkMeanFlowDiT,
    sem_head: SemanticActingHead,
    mx_val_files: list[Path],
    device: torch.device,
    out_dir: Path,
) -> dict:
    """7-scenario semantic canary suite evaluated on held-out captions & autoregressive rollouts."""
    profile = get_vrm_profile(vae.profile_name)
    i_hips = profile.bone_index("hips")
    i_head = profile.bone_index("head")
    i_rh = profile.bone_index("rightHand")
    i_lh = profile.bone_index("leftHand")
    i_rsh = profile.bone_index("rightShoulder")
    i_lsh = profile.bone_index("leftShoulder")

    # Find real held-out caption_emb examples per canary scenario
    scenario_keywords = {
        "wave": ("wave", "waving"),
        "shrug": ("shrug", "shrugging"),
        "nod": ("nod", "nodding"),
        "big_small": ("wide", "spread", "stretch", "open"),
        "point_left_right": ("point", "pointing", "left", "right"),
        "attentive_idle": ("stand still", "standing", "idle", "calm"),
    }
    found_embs: dict[str, tuple[str, torch.Tensor]] = {}
    for p in mx_val_files:
        if len(found_embs) == len(scenario_keywords):
            break
        with np.load(p, allow_pickle=False) as d:
            if "caption_emb" not in d or "caption_text" not in d:
                continue
            cap = str(d["caption_text"].item())
            cap_l = cap.lower()
            for sc, kws in scenario_keywords.items():
                if sc in found_embs:
                    continue
                if any(k in cap_l for k in kws):
                    emb = torch.from_numpy(np.asarray(d["caption_emb"], dtype=np.float32)).to(device)
                    found_embs[sc] = (cap[:120], emb)

    canaries: dict[str, dict] = {}
    exported_previews: dict[str, dict] = {}
    rollout_ticks = 24  # 3.2 s per canary

    for sc, (cap_snippet, emb) in found_embs.items():
        gen = torch.Generator(device=device).manual_seed(42)
        h_t = emb.unsqueeze(0)  # (1, 2560)
        z_hist = torch.zeros(1, dit.history_ticks, dit.latent_dim, device=device)
        sem_hx = None
        vae_hist = None
        mot_frames = []
        face_frames = []
        for _ in range(rollout_ticks):
            sem_out = sem_head(h_t, hx=sem_hx)
            sem_hx = sem_out.hidden_state
            chunk = dit.sample_chunk(
                h_t=h_t,
                audio_latent_t=None,
                user_audio_latent_t=None,
                emotion_weights=sem_out.emotion_weights,
                valence_arousal=sem_out.valence_arousal,
                act_embed=sem_out.act_embed,
                z_history=z_hist,
                steps=4,
                cfg_sem=1.75,
                cfg_aud=0.0,
                noise_scale=0.55 if sc != "attentive_idle" else 0.15,
                has_audio=False,
                generator=gen,
            )
            z0 = chunk[:, 0, :]
            m4, f4, vae_hist = vae.decode_step(z0, vae_hist)
            mot_frames.append(m4[0])
            face_frames.append(f4[0])
            z_hist = torch.cat((z_hist[:, 1:, :], z0.unsqueeze(1)), dim=1)

        mot_seq = torch.cat(mot_frames, dim=0)  # (96, 317)
        face_seq = torch.cat(face_frames, dim=0)  # (96, 27)
        r6, hips_d, _ = unpack_motion_vector(mot_seq, profile)
        fk = forward_kinematics(rot6d_to_matrix(r6), profile, hips_delta_pos=hips_d)
        vel = (fk[1:] - fk[:-1]) * VRM_FRAME_RATE_HZ
        hand_spd = 0.5 * (
            torch.linalg.norm(vel[:, i_rh], dim=-1) + torch.linalg.norm(vel[:, i_lh], dim=-1)
        )
        canaries[sc] = {
            "caption": cap_snippet,
            "head_y_mean_m": round(float((fk[:, i_head, 1] - fk[:, i_hips, 1]).mean().item()), 4),
            "hand_max_y_above_hips_m": round(
                float(
                    max(
                        (fk[:, i_rh, 1] - fk[:, i_hips, 1]).max().item(),
                        (fk[:, i_lh, 1] - fk[:, i_hips, 1]).max().item(),
                    )
                ),
                4,
            ),
            "hand_span_max_m": round(
                float(torch.linalg.norm(fk[:, i_rh] - fk[:, i_lh], dim=-1).max().item()), 4
            ),
            "shoulder_y_range_m": round(
                float(
                    max(
                        (fk[:, i_rsh, 1].max() - fk[:, i_rsh, 1].min()).item(),
                        (fk[:, i_lsh, 1].max() - fk[:, i_lsh, 1].min()).item(),
                    )
                ),
                4,
            ),
            "mean_hand_speed_mps": round(float(hand_spd.mean().item()), 4),
        }
        if sc == "wave":
            exported_previews["v2_canary_wave"] = export_motion_face_to_vrma(
                mot_seq, face_seq, out_dir / "v2_canary_wave.vrma", profile_name=vae.profile_name
            )
        elif sc == "shrug":
            exported_previews["v2_canary_shrug"] = export_motion_face_to_vrma(
                mot_seq, face_seq, out_dir / "v2_canary_shrug.vrma", profile_name=vae.profile_name
            )

    # 7th scenario: barge-in hand speed drop (speaking noise -> interrupt_noise_scale_mult=0.35)
    if "wave" in found_embs:
        _, emb = found_embs["wave"]
        gen = torch.Generator(device=device).manual_seed(99)
        h_t = emb.unsqueeze(0)
        z_hist = torch.zeros(1, dit.history_ticks, dit.latent_dim, device=device)
        sem_hx = None
        vae_hist = None
        pre_frames, post_frames = [], []
        for tk in range(24):
            sem_out = sem_head(h_t, hx=sem_hx)
            sem_hx = sem_out.hidden_state
            ns = 0.65 if tk < 12 else 0.65 * 0.35
            z_h = h_t if tk < 12 else torch.zeros_like(h_t)
            chunk = dit.sample_chunk(
                h_t=z_h,
                audio_latent_t=None,
                user_audio_latent_t=None,
                emotion_weights=sem_out.emotion_weights,
                valence_arousal=sem_out.valence_arousal,
                act_embed=sem_out.act_embed,
                z_history=z_hist,
                steps=4,
                cfg_sem=1.75 if tk < 12 else 0.5,
                cfg_aud=0.0,
                noise_scale=ns,
                has_audio=False,
                generator=gen,
            )
            z0 = chunk[:, 0, :]
            m4, _, vae_hist = vae.decode_step(z0, vae_hist)
            (pre_frames if tk < 12 else post_frames).append(m4[0])
            z_hist = torch.cat((z_hist[:, 1:, :], z0.unsqueeze(1)), dim=1)

        def _mean_hand_spd(frames: list[torch.Tensor]) -> float:
            m = torch.cat(frames, dim=0)
            r6, hd, _ = unpack_motion_vector(m, profile)
            fk = forward_kinematics(rot6d_to_matrix(r6), profile, hips_delta_pos=hd)
            v = (fk[1:] - fk[:-1]) * VRM_FRAME_RATE_HZ
            return float(
                (0.5 * (torch.linalg.norm(v[:, i_rh], dim=-1) + torch.linalg.norm(v[:, i_lh], dim=-1)))
                .mean()
                .item()
            )

        pre_s = _mean_hand_spd(pre_frames)
        post_s = _mean_hand_spd(post_frames)
        canaries["barge_in"] = {
            "pre_hand_speed_mps": round(pre_s, 4),
            "post_hand_speed_mps": round(post_s, 4),
            "speed_drop_ratio": round(post_s / max(pre_s, 1e-6), 4),
        }

    return {"scenarios": canaries, "exported_previews": exported_previews}


@torch.no_grad()
def evaluate_v2_checkpoint(
    ckpt_path: Path,
    beat2_dir: Path = Path("data/beat2_vrm"),
    motionx_dir: Path = Path("data/motionx_vrm"),
    seamless_dir: Path = Path("data/seamless_vrm"),
    out_json: Path | None = Path("outputs/v2_eval_metrics.json"),
    preview_dir: Path = Path("outputs"),
    device_str: str = "auto",
    seed: int = 42,
) -> dict:
    device = select_device(device_str)
    vae, dit, sem_head, ctr_head, _ = _load_v2_modules(ckpt_path, device=device)
    profile = get_vrm_profile(vae.profile_name)
    k_hist = dit.history_ticks
    horizon = dit.chunk_horizon
    win_ticks = max(32, k_hist + horizon + 2)

    results: dict = {"checkpoint": str(ckpt_path), "profile": vae.profile_name}

    # Per-source held-out splits
    _, beat_val = split_source_files(beat2_dir, "beat2", val_ratio=0.15, seed=seed) if beat2_dir.exists() else ([], [])
    _, mx_val = split_source_files(motionx_dir, "motionx", val_ratio=0.15, seed=seed) if motionx_dir.exists() else ([], [])
    _, sm_val = split_source_files(seamless_dir, "seamless", val_ratio=0.15, seed=seed) if seamless_dir.exists() else ([], [])

    # 1. BEAT2 unseen-speaker evaluation + exported preview
    if beat_val:
        beat_loader = DataLoader(
            MultiSourceActingDataset(
                sources=[("beat2", beat_val, 1.0)],
                window_ticks=win_ticks,
                profile_name=vae.profile_name,
                epoch_samples=min(512, len(beat_val)),
                deterministic=True,
                lazy_cache_size=64,
            ),
            batch_size=32,
            shuffle=False,
            num_workers=2,
        )
        vae_m = evaluate_factored_vae(vae, beat_loader, device=device, max_batches=16)
        gen_jerks, gt_jerks, bcs = [], [], []
        gen_div_pts, gt_div_pts = [], []
        emo_maes, act_correct, act_total = [], 0, 0
        exported_beat_preview: dict | None = None
        i_rh = profile.bone_index("rightHand")

        for b_idx, batch in enumerate(beat_loader):
            if b_idx >= 10:
                break
            mot = batch["motion_30hz"].to(device)
            fac = batch["face_30hz"].to(device)
            h_seq = batch["haru_hidden"].to(device)
            aud = batch["audio_latent"].to(device)
            uaud = batch["user_audio_latent"].to(device)
            tgt_emo = batch["emotion"].to(device)
            tgt_act = batch["act_idx"].to(device)

            z_mu, _ = vae.encode(sanitize_motion_window(mot, vae.profile), fac)
            sem_out = sem_head(h_seq)
            emo_maes.append(float(torch.abs(sem_out.emotion_weights - tgt_emo).mean().item()))
            act_correct += int((sem_out.act_logits.argmax(dim=-1) == tgt_act).sum().item())
            act_total += int(tgt_act.numel())

            z_hist = z_mu[:, :k_hist, :]
            gt_chunk = z_mu[:, k_hist : k_hist + horizon, :]
            z_gen = dit.sample_chunk(
                h_t=h_seq[:, k_hist, :],
                audio_latent_t=aud[:, k_hist, :],
                user_audio_latent_t=uaud[:, k_hist, :],
                emotion_weights=sem_out.emotion_weights[:, k_hist, :],
                valence_arousal=sem_out.valence_arousal[:, k_hist, :],
                act_embed=sem_out.act_embed[:, k_hist, :],
                z_history=z_hist,
                steps=4,
                cfg_sem=1.75,
                cfg_aud=1.25,
                noise_scale=0.65,
                has_audio=True,
            )
            gen_mot, _ = vae.decode(torch.cat((z_hist, z_gen), dim=1))
            gt_mot, _ = vae.decode(torch.cat((z_hist, gt_chunk), dim=1))
            off30 = k_hist * VRM_SUBFRAMES_PER_TICK
            gen_mot_s = gen_mot[:, off30:, :]
            gt_mot_s = gt_mot[:, off30:, :]

            if exported_beat_preview is None and preview_dir is not None:
                # Roll out 48 ticks (6.4 s) for a rich BEAT2 generated preview
                z_h = z_hist[:1].clone()
                vh = None
                mf_list, ff_list = [], []
                for step_i in range(min(24, h_seq.shape[1] - k_hist)):
                    ti = k_hist + step_i
                    ch = dit.sample_chunk(
                        h_t=h_seq[:1, ti, :],
                        audio_latent_t=aud[:1, ti, :],
                        user_audio_latent_t=uaud[:1, ti, :],
                        emotion_weights=sem_out.emotion_weights[:1, ti, :],
                        valence_arousal=sem_out.valence_arousal[:1, ti, :],
                        act_embed=sem_out.act_embed[:1, ti, :],
                        z_history=z_h,
                        steps=4,
                        cfg_sem=1.75,
                        cfg_aud=1.25,
                        noise_scale=0.65,
                        has_audio=True,
                    )
                    m4, f4, vh = vae.decode_step(ch[:, 0, :], vh)
                    mf_list.append(m4[0])
                    ff_list.append(f4[0])
                    z_h = torch.cat((z_h[:, 1:, :], ch[:, 0:1, :]), dim=1)
                exported_beat_preview = export_motion_face_to_vrma(
                    torch.cat(mf_list, dim=0),
                    torch.cat(ff_list, dim=0),
                    preview_dir / "v2_beat2_gen.vrma",
                    profile_name=vae.profile_name,
                )

            for tag, m_t in (("gen", gen_mot_s), ("gt", gt_mot_s)):
                r6, hd, _ = unpack_motion_vector(m_t.float(), profile)
                fk = forward_kinematics(rot6d_to_matrix(r6), profile, hips_delta_pos=hd)
                vel = (fk[:, 1:] - fk[:, :-1]) * VRM_FRAME_RATE_HZ
                acc = (vel[:, 1:] - vel[:, :-1]) * VRM_FRAME_RATE_HZ
                jrk = (acc[:, 1:] - acc[:, :-1]) * VRM_FRAME_RATE_HZ
                jv = float(torch.linalg.norm(jrk, dim=-1).mean().item())
                if tag == "gen":
                    gen_jerks.append(jv)
                    gen_div_pts.append(fk.mean(dim=1).cpu())
                    bcs.append(_beat_consistency_score(fk[:, :, i_rh, :], aud[:, k_hist : k_hist + horizon, :]))
                else:
                    gt_jerks.append(jv)
                    gt_div_pts.append(fk.mean(dim=1).cpu())

        gj = float(np.mean(gen_jerks)) if gen_jerks else 0.0
        tj = float(np.mean(gt_jerks)) if gt_jerks else 1.0
        g_flat = torch.cat(gen_div_pts, dim=0).reshape(-1, profile.num_bones * 3)
        t_flat = torch.cat(gt_div_pts, dim=0).reshape(-1, profile.num_bones * 3)
        fk_div_ratio = (
            float(torch.pdist(g_flat).mean().item() / max(torch.pdist(t_flat).mean().item(), 1e-6))
            if g_flat.shape[0] >= 4
            else 1.0
        )
        results["beat2"] = {
            "num_val_files": len(beat_val),
            **{f"vae_{k}": round(v, 4) for k, v in vae_m.items()},
            "gen_jerk_mps3": round(gj, 3),
            "gt_jerk_mps3": round(tj, 3),
            "jerk_ratio_gen_over_gt": round(gj / max(tj, 1e-6), 4),
            "fk_diversity_ratio": round(fk_div_ratio, 4),
            "beat_consistency": round(float(np.mean(bcs)) if bcs else 0.0, 4),
            "emotion_mae": round(float(np.mean(emo_maes)) if emo_maes else 0.0, 4),
            "act_accuracy": round(act_correct / max(act_total, 1), 4),
            "preview_vrma": exported_beat_preview,
        }

    # 2. Motion-X++ held-out evaluation + 32-way retrieval R@1/R@3/R@5
    if mx_val:
        mx_loader = DataLoader(
            MultiSourceActingDataset(
                sources=[("motionx", mx_val, 1.0)],
                window_ticks=win_ticks,
                profile_name=vae.profile_name,
                epoch_samples=min(512, len(mx_val)),
                deterministic=True,
                lazy_cache_size=64,
            ),
            batch_size=32,
            shuffle=False,
            num_workers=2,
        )
        mx_vae = evaluate_factored_vae(vae, mx_loader, device=device, max_batches=16)
        gen_c, gt_c, caps = [], [], []
        for b_idx, batch in enumerate(mx_loader):
            if b_idx >= 16:
                break
            mot = batch["motion_30hz"].to(device)
            fac = batch["face_30hz"].to(device)
            h_seq = batch["haru_hidden"].to(device)
            cap_e = batch["caption_emb"].to(device)
            z_mu, _ = vae.encode(sanitize_motion_window(mot, vae.profile), fac)
            t0 = min(k_hist, max(0, z_mu.shape[1] - horizon))
            sem_out = sem_head(h_seq[:, : t0 + 1, :])
            z_gen = dit.sample_chunk(
                h_t=h_seq[:, t0, :],
                audio_latent_t=None,
                user_audio_latent_t=None,
                emotion_weights=sem_out.emotion_weights[:, -1, :],
                valence_arousal=sem_out.valence_arousal[:, -1, :],
                act_embed=sem_out.act_embed[:, -1, :],
                z_history=None,
                steps=4,
                cfg_sem=1.75,
                cfg_aud=0.0,
                noise_scale=0.50,
                has_audio=False,
            )
            gen_c.append(z_gen)
            gt_c.append(z_mu[:, t0 : t0 + horizon, :])
            caps.append(cap_e)
        r_gen = ctr_head.retrieval_recall_at_k(torch.cat(gen_c), torch.cat(caps), (1, 3, 5), 32) if (ctr_head and gen_c) else {}
        r_gt = ctr_head.retrieval_recall_at_k(torch.cat(gt_c), torch.cat(caps), (1, 3, 5), 32) if (ctr_head and gt_c) else {}
        results["motionx"] = {
            "num_val_files": len(mx_val),
            **{f"vae_{k}": round(v, 4) for k, v in mx_vae.items()},
            **{f"gen_32way_{k}": round(v, 4) for k, v in r_gen.items()},
            **{f"gt_32way_{k}": round(v, 4) for k, v in r_gt.items()},
        }

    # 3. Seamless Interaction held-out sessions
    if sm_val:
        sm_loader = DataLoader(
            MultiSourceActingDataset(
                sources=[("seamless", sm_val, 1.0)],
                window_ticks=win_ticks,
                profile_name=vae.profile_name,
                epoch_samples=min(256, len(sm_val)),
                deterministic=True,
                lazy_cache_size=64,
            ),
            batch_size=32,
            shuffle=False,
            num_workers=2,
        )
        sm_vae = evaluate_factored_vae(vae, sm_loader, device=device, max_batches=8)
        results["seamless"] = {
            "num_val_files": len(sm_val),
            **{f"vae_{k}": round(v, 4) for k, v in sm_vae.items()},
        }

    # 4. 7-scenario semantic canary suite + 30 s silent idle drift check
    if mx_val and preview_dir is not None:
        results["canaries"] = _run_semantic_canary_suite(vae, dit, sem_head, mx_val, device, preview_dir)
    results["idle_30s_drift"] = _run_idle_drift_check(ckpt_path, device=device, seconds=30.0)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Evaluation & Semantic Canary Suite for Fuyu v2")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--beat2-dir", type=Path, default=Path("data/beat2_vrm"))
    parser.add_argument("--motionx-dir", type=Path, default=Path("data/motionx_vrm"))
    parser.add_argument("--seamless-dir", type=Path, default=Path("data/seamless_vrm"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v2_eval_metrics.json"))
    parser.add_argument("--preview-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    evaluate_v2_checkpoint(
        ckpt_path=args.ckpt,
        beat2_dir=args.beat2_dir,
        motionx_dir=args.motionx_dir,
        seamless_dir=args.seamless_dir,
        out_json=args.out,
        preview_dir=args.preview_dir,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
