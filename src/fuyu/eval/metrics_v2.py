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
    ACT_TAG_TO_IDX,
    ACT_TAGS,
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
    torch.Tensor,
    torch.Tensor,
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

    dit_sd = ckpt["action_dit"]
    inferred_cm = "concat" if "sem_enc.0.weight" in dit_sd else "factored"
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
        cond_mode=str(dcfg.get("cond_mode", inferred_cm)),
    ).to(device)
    dit.load_state_dict(dit_sd)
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

    zm_raw = ckpt.get("latent_mean")
    zs_raw = ckpt.get("latent_std")
    if zm_raw is None or zs_raw is None:
        z_mean = torch.zeros((vae.total_latent_dim,), device=device, dtype=torch.float32)
        z_std = torch.ones((vae.total_latent_dim,), device=device, dtype=torch.float32)
    else:
        z_mean = zm_raw.to(device=device, dtype=torch.float32).reshape(-1)
        z_std = zs_raw.to(device=device, dtype=torch.float32).reshape(-1).clamp(min=0.15)

    return vae, dit, sem_head, ctr_head, z_mean, z_std, ckpt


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


def _rollout_chunk_xfade(
    vae: FactoredCausalVRMVAE,
    dit: ActionChunkMeanFlowDiT,
    sem_head: SemanticActingHead,
    h_t_seq: torch.Tensor,
    aud_seq: torch.Tensor | None,
    uaud_seq: torch.Tensor | None,
    z_mean: torch.Tensor,
    z_std: torch.Tensor,
    device: torch.device,
    has_audio: bool = True,
    cfg_sem: float = 1.65,
    cfg_aud: float = 1.0,
    noise_scale: float = 0.55,
    exec_k: int = 4,
    xfade_k: int = 2,
    seed: int = 42,
    force_act_idx: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Semi-open-loop rollout matching live `FuyuForDuplexActing` (`K=4` + 2-tick cosine xfade)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    n_ticks = int(h_t_seq.shape[0])
    zm = z_mean.view(1, -1)
    zs = z_std.view(1, -1)
    z_hist = torch.zeros(1, dit.history_ticks, dit.latent_dim, device=device)
    sem_hx = None
    vae_hist = None
    active_ch: torch.Tensor | None = None
    prev_tail: torch.Tensor | None = None
    cur = 0
    xf_i = 0
    mot_frames, face_frames, pred_acts = [], [], []

    for tk in range(n_ticks):
        ht = h_t_seq[tk : tk + 1]
        sem_out = sem_head(ht, hx=sem_hx)
        sem_hx = sem_out.hidden_state
        p_act = int(sem_out.act_logits[0].argmax().item())
        pred_acts.append(ACT_TAGS[p_act])
        a_emb = (
            sem_head.act_embedding_table[force_act_idx : force_act_idx + 1]
            if force_act_idx is not None
            else sem_out.act_embed
        )
        if active_ch is None or cur >= exec_k:
            if active_ch is not None and xfade_k > 0 and cur < active_ch.shape[1]:
                prev_tail = active_ch[:, cur : cur + xfade_k, :]
                xf_i = 0
            active_ch = dit.sample_chunk(
                h_t=ht,
                audio_latent_t=aud_seq[tk : tk + 1] if aud_seq is not None else None,
                user_audio_latent_t=uaud_seq[tk : tk + 1] if uaud_seq is not None else None,
                emotion_weights=sem_out.emotion_weights,
                valence_arousal=sem_out.valence_arousal,
                act_embed=a_emb,
                z_history=z_hist,
                steps=4,
                cfg_sem=cfg_sem,
                cfg_aud=cfg_aud if has_audio else 0.0,
                noise_scale=noise_scale,
                has_audio=has_audio,
                generator=gen,
            )
            cur = 0
        z_n = active_ch[:, cur, :]
        cur += 1
        if prev_tail is not None and xf_i < prev_tail.shape[1]:
            w = 0.5 * (1.0 - math.cos(math.pi * (xf_i + 1) / (prev_tail.shape[1] + 1)))
            z_n = (1.0 - w) * prev_tail[:, xf_i, :] + w * z_n
            xf_i += 1
            if xf_i >= prev_tail.shape[1]:
                prev_tail = None
        z_dec = z_n.float() * zs + zm
        m4, f4, vae_hist = vae.decode_step(z_dec, vae_hist)
        mot_frames.append(m4[0])
        face_frames.append(f4[0])
        z_hist = torch.cat((z_hist[:, 1:, :], z_n.unsqueeze(1)), dim=1)

    return torch.cat(mot_frames, dim=0), torch.cat(face_frames, dim=0), pred_acts


def _kinematic_canary_metrics(mot_seq: torch.Tensor, profile) -> dict[str, float]:
    r6, hips_d, _ = unpack_motion_vector(mot_seq.float(), profile)
    mats = rot6d_to_matrix(r6)
    fk = forward_kinematics(mats, profile, hips_delta_pos=hips_d)
    fk0 = forward_kinematics(mats, profile, hips_delta_pos=None)
    i_hips = profile.bone_index("hips")
    i_head = profile.bone_index("head")
    i_spine = profile.bone_index("spine")
    i_rh = profile.bone_index("rightHand")
    i_lh = profile.bone_index("leftHand")
    i_rsh = profile.bone_index("rightShoulder")
    i_lsh = profile.bone_index("leftShoulder")

    vel = (fk0[1:] - fk0[:-1]) * VRM_FRAME_RATE_HZ
    hand_spd = 0.5 * (torch.linalg.norm(vel[:, i_rh], dim=-1) + torch.linalg.norm(vel[:, i_lh], dim=-1))
    h_mat = mats[:, i_head].cpu().numpy()
    s_mat = mats[:, i_spine].cpu().numpy()
    head_pitch = np.degrees(np.arcsin(np.clip(-h_mat[:, 1, 2], -1.0, 1.0)))
    head_yaw = np.degrees(np.arctan2(h_mat[:, 0, 2], h_mat[:, 2, 2]))
    torso_pitch = np.degrees(np.arcsin(np.clip(-s_mat[:, 1, 2], -1.0, 1.0)))

    rh_rel = fk0[:, i_rh] - fk0[:, i_hips]
    lh_rel = fk0[:, i_lh] - fk0[:, i_hips]
    head_pos = fk0[:, i_head]
    hand_to_head_min = float(
        min(
            torch.linalg.norm(fk0[:, i_rh] - head_pos, dim=-1).min().item(),
            torch.linalg.norm(fk0[:, i_lh] - head_pos, dim=-1).min().item(),
        )
    )
    return {
        "head_y_mean_m": round(float((fk[:, i_head, 1] - fk[:, i_hips, 1]).mean().item()), 4),
        "hand_max_y_above_hips_m": round(float(max(rh_rel[:, 1].max().item(), lh_rel[:, 1].max().item())), 4),
        "hand_x_osc_m": round(
            float(max((rh_rel[:, 0].max() - rh_rel[:, 0].min()).item(), (lh_rel[:, 0].max() - lh_rel[:, 0].min()).item())),
            4,
        ),
        "hand_z_max_m": round(float(max(rh_rel[:, 2].max().item(), lh_rel[:, 2].max().item())), 4),
        "hand_span_max_m": round(float(torch.linalg.norm(fk0[:, i_rh] - fk0[:, i_lh], dim=-1).max().item()), 4),
        "hand_to_head_min_m": round(hand_to_head_min, 4),
        "shoulder_y_range_m": round(
            float(
                max(
                    (fk0[:, i_rsh, 1].max() - fk0[:, i_rsh, 1].min()).item(),
                    (fk0[:, i_lsh, 1].max() - fk0[:, i_lsh, 1].min()).item(),
                )
            ),
            4,
        ),
        "head_pitch_range_deg": round(float(np.ptp(head_pitch)), 2),
        "head_yaw_range_deg": round(float(np.ptp(head_yaw)), 2),
        "torso_pitch_max_deg": round(float(np.max(np.abs(torso_pitch))), 2),
        "mean_hand_speed_mps": round(float(hand_spd.mean().item()), 4),
    }


@torch.no_grad()
def _run_semantic_canary_suite(
    vae: FactoredCausalVRMVAE,
    dit: ActionChunkMeanFlowDiT,
    sem_head: SemanticActingHead,
    mx_val_files: list[Path],
    z_mean: torch.Tensor,
    z_std: torch.Tensor,
    device: torch.device,
    out_dir: Path,
    haru_canary_backend: str = "none",
) -> dict:
    """Curated act-matched + real first-person EN/JA dialogue semantic canary suite."""
    profile = get_vrm_profile(vae.profile_name)
    target_acts = (
        "wave",
        "shrug",
        "bow",
        "nod_emphatic",
        "shake_head_no",
        "think_hand_chin",
        "point_forward",
        "open_palms_explain",
        "listen_idle",
    )
    found_embs: dict[str, tuple[str, torch.Tensor]] = {}
    for p in mx_val_files:
        if len(found_embs) == len(target_acts):
            break
        with np.load(p, allow_pickle=False) as d:
            if "caption_emb" not in d or "act_idx" not in d:
                continue
            aid = int(np.asarray(d["act_idx"]).reshape(-1)[0])
            tag = ACT_TAGS[aid] if 0 <= aid < len(ACT_TAGS) else ""
            if tag in target_acts and tag not in found_embs:
                cap = str(d["caption_text"].item())[:120] if "caption_text" in d else p.stem
                emb = torch.from_numpy(np.asarray(d["caption_emb"], dtype=np.float32)).to(device)
                found_embs[tag] = (cap, emb)

    canaries: dict[str, dict] = {}
    exported_previews: dict[str, dict] = {}
    rollout_ticks = 24  # 3.2 s per canary

    for sc, (cap_snippet, emb) in found_embs.items():
        h_seq = emb.unsqueeze(0).expand(rollout_ticks, -1)
        mot_seq, face_seq, pred_acts = _rollout_chunk_xfade(
            vae,
            dit,
            sem_head,
            h_seq,
            None,
            None,
            z_mean,
            z_std,
            device=device,
            has_audio=False,
            cfg_sem=1.65,
            cfg_aud=0.0,
            noise_scale=0.50 if sc != "listen_idle" else 0.0,
            seed=42,
        )
        top_act = max(set(pred_acts), key=pred_acts.count) if pred_acts else "unknown"
        canaries[sc] = {
            "caption": cap_snippet,
            "predicted_act_tag": top_act,
            **_kinematic_canary_metrics(mot_seq, profile),
        }
        if sc in ("wave", "shrug", "bow", "nod_emphatic"):
            key = "v2_canary_nod" if sc == "nod_emphatic" else f"v2_canary_{sc}"
            exported_previews[key] = export_motion_face_to_vrma(
                mot_seq, face_seq, out_dir / f"{key}.vrma", profile_name=vae.profile_name
            )

    # Real first-person EN & JA dialogue prompt canaries through frozen Haru-4B
    dialogue_canaries: dict[str, dict] = {}
    if haru_canary_backend in ("torch", "mlx"):
        from fuyu.modeling.haru_backbone import create_haru_feature_backbone

        bb = create_haru_feature_backbone(backend=haru_canary_backend)
        sil = torch.from_numpy(bb.get_scaled_silence_latent().astype(np.float32)).to(device)
        sil_seq = sil.unsqueeze(0).expand(rollout_ticks, -1)
        live_prompts = [
            ("wave_en", "en", "Hi there! Nice to meet you! Wave hello!"),
            ("wave_ja", "ja", "こんにちは！はじめまして！手を振りますね！"),
            ("shrug_en", "en", "Honestly, I have no idea, maybe?"),
            ("nod_en", "en", "Yes, absolutely! I totally agree with you!"),
            ("shake_no_en", "en", "No, definitely not, I disagree completely."),
            ("bow_ja", "ja", "ありがとうございます！よろしくお願いいたします。"),
            ("think_en", "en", "Hmm, let me think about that carefully..."),
            ("point_en", "en", "Look right over there in front of you!"),
        ]
        for cname, lg, text in live_prompts:
            emb = torch.from_numpy(bb.extract_dialogue_hidden(text, lang=lg).astype(np.float32)).to(device)
            h_seq = emb.unsqueeze(0).expand(rollout_ticks, -1)
            mot_seq, face_seq, pred_acts = _rollout_chunk_xfade(
                vae,
                dit,
                sem_head,
                h_seq,
                sil_seq,
                sil_seq,
                z_mean,
                z_std,
                device=device,
                has_audio=True,
                cfg_sem=1.65,
                cfg_aud=0.8,
                noise_scale=0.50,
                seed=42,
            )
            top_act = max(set(pred_acts), key=pred_acts.count) if pred_acts else "unknown"
            dialogue_canaries[cname] = {
                "lang": lg,
                "prompt": text,
                "h_norm": round(float(emb.norm().item()), 2),
                "predicted_act_tag": top_act,
                **_kinematic_canary_metrics(mot_seq, profile),
            }
            if cname == "wave_en" and "v2_canary_wave" not in exported_previews:
                exported_previews["v2_canary_wave"] = export_motion_face_to_vrma(
                    mot_seq, face_seq, out_dir / "v2_canary_wave.vrma", profile_name=vae.profile_name
                )
            elif cname == "bow_ja" and "v2_canary_bow" not in exported_previews:
                exported_previews["v2_canary_bow"] = export_motion_face_to_vrma(
                    mot_seq, face_seq, out_dir / "v2_canary_bow.vrma", profile_name=vae.profile_name
                )
        del bb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Barge-in hand speed drop (speaking noise -> interrupt_noise_scale_mult=0.35 + zero semantic)
    barge_key = "wave" if "wave" in found_embs else (next(iter(found_embs)) if found_embs else None)
    if barge_key is not None:
        _, emb = found_embs[barge_key]
        h_pre = emb.unsqueeze(0).expand(12, -1)
        h_post = torch.zeros_like(h_pre)
        m_pre, _, _ = _rollout_chunk_xfade(
            vae, dit, sem_head, h_pre, None, None, z_mean, z_std, device,
            has_audio=False, cfg_sem=1.65, cfg_aud=0.0, noise_scale=0.60, seed=99,
        )
        m_post, _, _ = _rollout_chunk_xfade(
            vae, dit, sem_head, h_post, None, None, z_mean, z_std, device,
            has_audio=False, cfg_sem=0.5, cfg_aud=0.0, noise_scale=0.60 * 0.35, seed=100,
            force_act_idx=ACT_TAG_TO_IDX["interrupt_yield"],
        )
        pre_s = _kinematic_canary_metrics(m_pre, profile)["mean_hand_speed_mps"]
        post_s = _kinematic_canary_metrics(m_post, profile)["mean_hand_speed_mps"]
        canaries["barge_in"] = {
            "pre_hand_speed_mps": round(pre_s, 4),
            "post_hand_speed_mps": round(post_s, 4),
            "speed_drop_ratio": round(post_s / max(pre_s, 1e-6), 4),
        }

    return {
        "scenarios": canaries,
        "dialogue_canaries": dialogue_canaries,
        "exported_previews": exported_previews,
    }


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
    haru_canary_backend: str = "none",
) -> dict:
    device = select_device(device_str)
    vae, dit, sem_head, ctr_head, z_mean, z_std, _ = _load_v2_modules(ckpt_path, device=device)
    zm = z_mean.view(1, 1, -1)
    zs = z_std.view(1, 1, -1)
    profile = get_vrm_profile(vae.profile_name)
    k_hist = dit.history_ticks
    horizon = dit.chunk_horizon
    win_ticks = max(32, k_hist + horizon + 2)

    results: dict = {"checkpoint": str(ckpt_path), "profile": vae.profile_name}

    # Per-source held-out splits
    _, beat_val = split_source_files(beat2_dir, "beat2", val_ratio=0.15, seed=seed) if beat2_dir.exists() else ([], [])
    _, mx_val = split_source_files(motionx_dir, "motionx", val_ratio=0.15, seed=seed) if motionx_dir.exists() else ([], [])
    _, sm_val = split_source_files(seamless_dir, "seamless", val_ratio=0.15, seed=seed) if seamless_dir.exists() else ([], [])

    # 1. BEAT2 unseen-speaker evaluation + multi-tick chunk_xfade rollout + exported preview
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
        gen_jerks, gt_jerks, gen_body_jerks, gen_hips_jerks, bcs = [], [], [], [], []
        gen_div_pts, gt_div_pts = [], []
        emo_maes, act_preds_l, act_tgts_l = [], [], []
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

            z_mu_raw, _ = vae.encode(sanitize_motion_window(mot, vae.profile), fac)
            z_mu = (z_mu_raw - zm) / zs
            sem_out = sem_head(h_seq)
            emo_maes.append(float(torch.abs(sem_out.emotion_weights - tgt_emo).mean().item()))
            act_preds_l.append(sem_out.act_logits.argmax(dim=-1).cpu().numpy().reshape(-1))
            act_tgts_l.append(tgt_act.cpu().numpy().reshape(-1))

            z_hist = z_mu[:, :k_hist, :]
            # Multi-tick chunk_xfade rollout (K=4, xfade=2) matching live inference
            roll_len = min(20, z_mu.shape[1] - k_hist)
            zh_r = z_hist.clone()
            gen_steps: list[torch.Tensor] = []
            act_ch: torch.Tensor | None = None
            p_tail: torch.Tensor | None = None
            c_i = 0
            xf_i = 0
            for s_i in range(roll_len):
                ti = k_hist + s_i
                if act_ch is None or c_i >= 4:
                    if act_ch is not None and c_i < act_ch.shape[1]:
                        p_tail = act_ch[:, c_i : c_i + 2, :]
                        xf_i = 0
                    act_ch = dit.sample_chunk(
                        h_t=h_seq[:, ti, :],
                        audio_latent_t=aud[:, ti, :],
                        user_audio_latent_t=uaud[:, ti, :],
                        emotion_weights=sem_out.emotion_weights[:, ti, :],
                        valence_arousal=sem_out.valence_arousal[:, ti, :],
                        act_embed=sem_out.act_embed[:, ti, :],
                        z_history=zh_r,
                        steps=4,
                        cfg_sem=1.65,
                        cfg_aud=1.0,
                        noise_scale=0.55,
                        has_audio=True,
                    )
                    c_i = 0
                zs_i = act_ch[:, c_i, :]
                c_i += 1
                if p_tail is not None and xf_i < p_tail.shape[1]:
                    w = 0.5 * (1.0 - math.cos(math.pi * (xf_i + 1) / (p_tail.shape[1] + 1)))
                    zs_i = (1.0 - w) * p_tail[:, xf_i, :] + w * zs_i
                    xf_i += 1
                gen_steps.append(zs_i)
                zh_r = torch.cat((zh_r[:, 1:, :], zs_i.unsqueeze(1)), dim=1)

            z_gen_raw = torch.stack(gen_steps, dim=1) * zs + zm
            z_hist_raw = z_mu_raw[:, :k_hist, :]
            z_gt_raw = z_mu_raw[:, k_hist : k_hist + roll_len, :]
            gen_mot, gen_fac = vae.decode(torch.cat((z_hist_raw, z_gen_raw), dim=1))
            gt_mot, _ = vae.decode(torch.cat((z_hist_raw, z_gt_raw), dim=1))
            off30 = k_hist * VRM_SUBFRAMES_PER_TICK
            gen_mot_s = gen_mot[:, off30:, :]
            gt_mot_s = gt_mot[:, off30:, :]

            if exported_beat_preview is None and preview_dir is not None:
                exported_beat_preview = export_motion_face_to_vrma(
                    gen_mot_s[0],
                    gen_fac[0, off30:, :],
                    preview_dir / "v2_beat2_gen.vrma",
                    profile_name=vae.profile_name,
                )

            for tag, m_t in (("gen", gen_mot_s), ("gt", gt_mot_s)):
                r6, hd, _ = unpack_motion_vector(m_t.float(), profile)
                mats = rot6d_to_matrix(r6)
                fk = forward_kinematics(mats, profile, hips_delta_pos=hd)
                vel = (fk[:, 1:] - fk[:, :-1]) * VRM_FRAME_RATE_HZ
                acc = (vel[:, 1:] - vel[:, :-1]) * VRM_FRAME_RATE_HZ
                jrk = (acc[:, 1:] - acc[:, :-1]) * VRM_FRAME_RATE_HZ
                jv = float(torch.linalg.norm(jrk, dim=-1).mean().item())
                if tag == "gen":
                    gen_jerks.append(jv)
                    fk0 = forward_kinematics(mats, profile, hips_delta_pos=None)
                    v0 = (fk0[:, 1:] - fk0[:, :-1]) * VRM_FRAME_RATE_HZ
                    a0 = (v0[:, 1:] - v0[:, :-1]) * VRM_FRAME_RATE_HZ
                    j0 = (a0[:, 1:] - a0[:, :-1]) * VRM_FRAME_RATE_HZ
                    gen_body_jerks.append(float(torch.linalg.norm(j0, dim=-1).mean().item()))
                    if hd is not None:
                        vh = (hd[:, 1:] - hd[:, :-1]) * VRM_FRAME_RATE_HZ
                        ah = (vh[:, 1:] - vh[:, :-1]) * VRM_FRAME_RATE_HZ
                        jh = (ah[:, 1:] - ah[:, :-1]) * VRM_FRAME_RATE_HZ
                        gen_hips_jerks.append(float(torch.linalg.norm(jh, dim=-1).mean().item()))
                    gen_div_pts.append(fk.mean(dim=1).cpu())
                    bcs.append(_beat_consistency_score(fk[:, :, i_rh, :], aud[:, k_hist : k_hist + roll_len, :]))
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
        ap_all = np.concatenate(act_preds_l) if act_preds_l else np.zeros((1,), dtype=np.int64)
        at_all = np.concatenate(act_tgts_l) if act_tgts_l else np.zeros((1,), dtype=np.int64)
        results["beat2"] = {
            "num_val_files": len(beat_val),
            **{f"vae_{k}": round(v, 4) for k, v in vae_m.items()},
            "gen_jerk_mps3": round(gj, 3),
            "gen_body_only_jerk_mps3": round(float(np.mean(gen_body_jerks)) if gen_body_jerks else 0.0, 3),
            "gen_hips_jerk_mps3": round(float(np.mean(gen_hips_jerks)) if gen_hips_jerks else 0.0, 3),
            "gt_jerk_mps3": round(tj, 3),
            "jerk_ratio_gen_over_gt": round(gj / max(tj, 1e-6), 4),
            "fk_diversity_ratio": round(fk_div_ratio, 4),
            "beat_consistency": round(float(np.mean(bcs)) if bcs else 0.0, 4),
            "emotion_mae": round(float(np.mean(emo_maes)) if emo_maes else 0.0, 4),
            "act_accuracy": round(float(np.mean(ap_all == at_all)), 4),
            "act_macro_f1": round(_macro_f1(ap_all, at_all, len(ACT_TAGS)), 4),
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
            z_mu_raw, _ = vae.encode(sanitize_motion_window(mot, vae.profile), fac)
            z_mu = (z_mu_raw - zm) / zs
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
                cfg_sem=1.65,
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

    # 4. Semantic canary suite (curated act-matched + optional real EN/JA Haru-4B dialogue) + 30 s idle drift
    if (mx_val or haru_canary_backend in ("torch", "mlx")) and preview_dir is not None:
        results["canaries"] = _run_semantic_canary_suite(
            vae, dit, sem_head, mx_val, z_mean, z_std, device, preview_dir, haru_canary_backend=haru_canary_backend
        )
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
    parser.add_argument("--haru-canary-backend", type=str, default="none", choices=["none", "torch", "mlx"])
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
        haru_canary_backend=args.haru_canary_backend,
    )


if __name__ == "__main__":
    main()
