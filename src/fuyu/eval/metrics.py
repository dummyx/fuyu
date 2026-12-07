"""Objective Evaluation Harness for Fuyu Stage 0 + Stage 1 Checkpoints.

Computes reproducible metrics on the held-out speaker-disjoint (or clip-level) validation split:
1. Stage 0 VAE Reconstruction: MPJPE (mm) in differentiable VRM FK & geodesic rotation error (deg).
2. Semantic Emotion: MAE (overall + per-preset) & dominant-emotion Macro-F1.
3. Communicative Act Classification: Accuracy & Macro-F1 across present `ACT_TAGS`.
4. Motion Diversity: Mean pairwise L2 distance in FK joint space & 64-D latent space (vs. GT).
5. Beat-Speech Alignment: Pearson correlation & Gaussian onset Beat Consistency (BC) between
   speech audio-latent velocity and generated wrist (`leftHand`, `rightHand`) FK speed peaks.
6. Smoothness & Interruption Damping: Generated vs. Ground-Truth mean joint jerk (m/s^3),
   interruption jerk, and post-barge-in hand speed drop ratio.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from fuyu.data.dataset import (
    DuplexActingDataset,
    extract_speaker_id,
    resolve_split_mode,
    split_clip_files,
)
from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing
from fuyu.train.train_motion_vae import select_device
from fuyu.vrm.kinematics import forward_kinematics, rot6d_to_matrix, unpack_motion_vector
from fuyu.vrm.spec import (
    ACT_TAG_TO_IDX,
    ACT_TAGS,
    EMOTION_PRESETS,
    HARU_FRAME_RATE_HZ,
    VRM_FRAME_RATE_HZ,
    VRM_SUBFRAMES_PER_TICK,
    get_vrm_profile,
)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    if classes.size == 0:
        return 0.0
    f1s: list[float] = []
    for c in classes:
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _pairwise_mean_l2(features: np.ndarray, max_items: int = 128) -> float:
    n = min(features.shape[0], max_items)
    if n < 2:
        return 0.0
    x = features[:n].reshape(n, -1).astype(np.float64)
    dists: list[float] = []
    for i in range(n):
        diff = x[i + 1 :] - x[i]
        dists.extend(np.linalg.norm(diff, axis=-1).tolist())
    return float(np.mean(dists)) if dists else 0.0


def _local_peaks(x: np.ndarray, percentile: float = 75.0) -> np.ndarray:
    if x.size < 3:
        return np.array([], dtype=np.int64)
    thresh = float(np.percentile(x, percentile))
    peaks = [
        i
        for i in range(1, x.size - 1)
        if x[i] >= x[i - 1] and x[i] >= x[i + 1] and x[i] > thresh
    ]
    return np.array(peaks, dtype=np.int64)


def _beat_consistency(audio_vel: np.ndarray, hand_vel: np.ndarray, sigma_sec: float = 0.25) -> float:
    a_peaks = _local_peaks(audio_vel, percentile=72.0)
    h_peaks = _local_peaks(hand_vel, percentile=72.0)
    if a_peaks.size == 0 or h_peaks.size == 0:
        return 0.0
    a_t = a_peaks / HARU_FRAME_RATE_HZ
    h_t = h_peaks / HARU_FRAME_RATE_HZ
    scores: list[float] = []
    for t_a in a_t:
        d_min = float(np.min(np.abs(h_t - t_a)))
        scores.append(math.exp(-(d_min * d_min) / (2.0 * sigma_sec * sigma_sec)))
    return float(np.mean(scores))


def _mean_joint_jerk(fk_seq: np.ndarray, dt: float) -> np.ndarray:
    vel = np.diff(fk_seq, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    return np.linalg.norm(jerk, axis=-1).mean(axis=-1)


def _boundary_vs_inner_vel(fk_seq: np.ndarray, dt: float) -> tuple[float, float]:
    vel = np.linalg.norm(np.diff(fk_seq, axis=0) / dt, axis=-1).mean(axis=-1)
    boundary = vel[3::4]
    inner = np.delete(vel, np.arange(3, vel.shape[0], 4))
    b_val = float(np.mean(boundary)) if boundary.size else 0.0
    i_val = float(np.mean(inner)) if inner.size else 0.0
    return b_val, i_val


@torch.no_grad()
def evaluate_checkpoint(
    data_dir: str | Path,
    ckpt_path: str | Path,
    profile_name: str = "upper_body_22",
    val_ratio: float = 0.15,
    split_mode: str = "auto",
    device_str: str = "auto",
    window_ticks: int = 30,
    steps: int = 4,
    cfg_scale: float = 1.5,
    noise_scale: float = 0.75,
    eval_samples_per_clip: int | None = None,
    seed: int = 42,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run full objective evaluation suite on held-out validation clips."""
    device = select_device(device_str)
    profile = get_vrm_profile(profile_name)

    all_npz = sorted(Path(data_dir).glob("*.npz"))
    eff_mode = resolve_split_mode(all_npz, requested=split_mode)
    train_files, val_files = split_clip_files(
        data_dir, val_ratio=val_ratio, seed=seed, split_mode=eff_mode
    )
    eval_files = val_files if val_files else train_files
    num_eval_speakers = len({extract_speaker_id(f) for f in eval_files})
    samples_per = (
        eval_samples_per_clip
        if eval_samples_per_clip is not None
        else (3 if len(eval_files) > 100 else 6)
    )

    dataset = DuplexActingDataset(
        files=eval_files,
        window_ticks=window_ticks,
        profile_name=profile_name,
        samples_per_clip=samples_per,
        deterministic=True,
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    cfg = FuyuConfig(use_mock_backbone=True, backend="mock", vrm_profile=profile_name)
    model = FuyuForDuplexActing(cfg).to(device)
    model.load_acting_checkpoint(ckpt_path, map_location=device)
    model.eval()

    mpjpe_list: list[float] = []
    rot_deg_list: list[float] = []
    pred_emos: list[np.ndarray] = []
    tgt_emos: list[np.ndarray] = []
    pred_acts: list[np.ndarray] = []
    tgt_acts: list[np.ndarray] = []
    gen_fk_windows: list[np.ndarray] = []
    gt_fk_windows: list[np.ndarray] = []
    gen_z_windows: list[np.ndarray] = []
    gt_z_windows: list[np.ndarray] = []
    beat_corrs: list[float] = []
    beat_bcs: list[float] = []
    all_jerks: list[float] = []
    vae_jerks: list[float] = []
    gt_jerks: list[float] = []
    vae_bvels: list[float] = []
    vae_ivels: list[float] = []
    gen_bvels: list[float] = []
    gen_ivels: list[float] = []
    int_jerks: list[float] = []
    int_drop_ratios: list[float] = []

    lh_idx = profile.bone_index("leftHand")
    rh_idx = profile.bone_index("rightHand")
    yield_act_id = ACT_TAG_TO_IDX["interrupt_yield"]
    dt_30 = 1.0 / VRM_FRAME_RATE_HZ
    k_hist = model.motion_meanflow.history_ticks
    use_cfg = abs(cfg_scale - 1.0) > 1e-4
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for batch in loader:
        motion_gt = batch["motion_30hz"].to(device)
        h_seq = batch["haru_hidden"].to(device)
        audio_lat = batch["audio_latent"].to(device)
        user_lat = batch["user_audio_latent"].to(device)
        tgt_emo = batch["emotion"].to(device)
        tgt_act = batch["act_idx"].to(device)

        bsz, t_75, _ = h_seq.shape

        # 1. Stage 0 VAE reconstruction quality
        mu_z, _ = model.motion_vae.encode(motion_gt)
        recon_motion = model.motion_vae.decode(mu_z)

        gt_r6, gt_hips, _ = unpack_motion_vector(motion_gt, profile)
        rec_r6, rec_hips, _ = unpack_motion_vector(recon_motion, profile)
        gt_mat = rot6d_to_matrix(gt_r6)
        rec_mat = rot6d_to_matrix(rec_r6)
        gt_fk = forward_kinematics(gt_mat, profile, hips_delta_pos=gt_hips)
        rec_fk = forward_kinematics(rec_mat, profile, hips_delta_pos=rec_hips)

        mpjpe_mm = float(torch.linalg.norm(rec_fk - gt_fk, dim=-1).mean().item() * 1000.0)
        rel_mat = torch.matmul(rec_mat.transpose(-1, -2), gt_mat)
        trace = rel_mat[..., 0, 0] + rel_mat[..., 1, 1] + rel_mat[..., 2, 2]
        cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        rot_deg = float(torch.rad2deg(torch.acos(cos_theta)).mean().item())
        mpjpe_list.append(mpjpe_mm)
        rot_deg_list.append(rot_deg)

        # 2. Layer 1 Causal Temporal Semantic head predictions
        sem_out = model.semantic_head(h_seq)
        pred_emos.append(sem_out.emotion_weights.cpu().numpy())
        tgt_emos.append(tgt_emo.cpu().numpy())
        pred_acts.append(torch.argmax(sem_out.act_logits, dim=-1).cpu().numpy())
        tgt_acts.append(tgt_act.cpu().numpy())

        # 3. Autoregressive Layer 2 MeanFlow rollout (K-tick history + user audio + CFG + multi-step)
        hist = torch.zeros(bsz, k_hist, model.config.motion_latent_dim, device=device)
        z_steps: list[torch.Tensor] = []
        num_steps = max(1, int(steps))
        for t_idx in range(t_75):
            cond = model.motion_meanflow.build_condition(
                h_t=h_seq[:, t_idx],
                audio_latent_t=audio_lat[:, t_idx],
                user_audio_latent_t=user_lat[:, t_idx],
                emotion_weights=sem_out.emotion_weights[:, t_idx],
                valence_arousal=sem_out.valence_arousal[:, t_idx],
                act_embed=sem_out.act_embed[:, t_idx],
                prev_motion_history=hist,
            )
            uncond = (
                model.motion_meanflow.build_condition(
                    h_t=h_seq[:, t_idx],
                    audio_latent_t=audio_lat[:, t_idx],
                    user_audio_latent_t=user_lat[:, t_idx],
                    emotion_weights=sem_out.emotion_weights[:, t_idx],
                    valence_arousal=sem_out.valence_arousal[:, t_idx],
                    act_embed=sem_out.act_embed[:, t_idx],
                    prev_motion_history=hist,
                    force_uncond=True,
                )
                if use_cfg
                else None
            )
            if noise_scale > 0.0:
                pred_act_t = torch.argmax(sem_out.act_logits[:, t_idx], dim=-1)
                per_sample_scale = torch.where(
                    (pred_act_t == yield_act_id).unsqueeze(-1),
                    torch.full(
                        (bsz, 1),
                        noise_scale * model.config.interrupt_noise_scale_mult,
                        device=device,
                    ),
                    torch.full((bsz, 1), noise_scale, device=device),
                )
                z_cur = (
                    torch.randn(bsz, model.config.motion_latent_dim, generator=gen).to(device)
                    * per_sample_scale
                )
            else:
                z_cur = torch.zeros(bsz, model.config.motion_latent_dim, device=device)

            cond_cat = torch.cat((cond, uncond), dim=0) if (use_cfg and uncond is not None) else None
            for s_i in range(num_steps):
                t_val = 1.0 - s_i / num_steps
                r_val = 1.0 - (s_i + 1) / num_steps
                t_vec = torch.full((bsz,), t_val, device=device)
                r_vec = torch.full((bsz,), r_val, device=device)
                if use_cfg and cond_cat is not None:
                    z_cat = torch.cat((z_cur, z_cur), dim=0)
                    r_cat = torch.cat((r_vec, r_vec), dim=0)
                    t_cat = torch.cat((t_vec, t_vec), dim=0)
                    u_both = model.motion_meanflow.predict_average_velocity(
                        z_cat, r_cat, t_cat, cond_cat
                    )
                    u_c, u_u = u_both.chunk(2, dim=0)
                    u = u_u + cfg_scale * (u_c - u_u)
                else:
                    u = model.motion_meanflow.predict_average_velocity(z_cur, r_vec, t_vec, cond)
                z_cur = z_cur - (t_val - r_val) * u

            z_steps.append(z_cur)
            hist = torch.cat((hist[:, 1:, :], z_cur.unsqueeze(1)), dim=1)

        gen_z = torch.stack(z_steps, dim=1)
        gen_motion = model.motion_vae.decode(gen_z)
        gen_r6, gen_hips, _ = unpack_motion_vector(gen_motion, profile)
        gen_fk = forward_kinematics(rot6d_to_matrix(gen_r6), profile, hips_delta_pos=gen_hips)

        gen_fk_np = gen_fk.cpu().numpy()
        rec_fk_np = rec_fk.cpu().numpy()
        gt_fk_np = gt_fk.cpu().numpy()
        gen_z_np = gen_z.cpu().numpy()
        gt_z_np = mu_z.cpu().numpy()
        audio_np = audio_lat.cpu().numpy()
        act_np = tgt_act.cpu().numpy()

        for b in range(bsz):
            gen_fk_windows.append(gen_fk_np[b])
            gt_fk_windows.append(gt_fk_np[b])
            gen_z_windows.append(gen_z_np[b])
            gt_z_windows.append(gt_z_np[b])

            jerk_mag = _mean_joint_jerk(gen_fk_np[b], dt_30)
            vae_jerk_mag = _mean_joint_jerk(rec_fk_np[b], dt_30)
            gt_jerk_mag = _mean_joint_jerk(gt_fk_np[b], dt_30)
            all_jerks.append(float(np.mean(jerk_mag)))
            vae_jerks.append(float(np.mean(vae_jerk_mag)))
            gt_jerks.append(float(np.mean(gt_jerk_mag)))

            vb, vi = _boundary_vs_inner_vel(rec_fk_np[b], dt_30)
            gb, gi = _boundary_vs_inner_vel(gen_fk_np[b], dt_30)
            vae_bvels.append(vb)
            vae_ivels.append(vi)
            gen_bvels.append(gb)
            gen_ivels.append(gi)

            vel = np.diff(gen_fk_np[b], axis=0) / dt_30
            hand_speed_30 = 0.5 * (
                np.linalg.norm(vel[:, lh_idx], axis=-1) + np.linalg.norm(vel[:, rh_idx], axis=-1)
            )
            hand_speed_30 = np.concatenate(([hand_speed_30[0]], hand_speed_30))
            hand_speed_75 = hand_speed_30.reshape(t_75, VRM_SUBFRAMES_PER_TICK).mean(axis=1)

            aud_vel = np.linalg.norm(np.diff(audio_np[b], axis=0, prepend=audio_np[b, :1]), axis=-1)
            if float(np.std(aud_vel)) > 1e-4 and float(np.std(hand_speed_75)) > 1e-4:
                corr = float(np.corrcoef(aud_vel, hand_speed_75)[0, 1])
                if np.isfinite(corr):
                    beat_corrs.append(corr)
                beat_bcs.append(_beat_consistency(aud_vel, hand_speed_75))

            int_indices = np.where(act_np[b] == yield_act_id)[0]
            if int_indices.size > 0:
                t_int = int(int_indices[0])
                f_lo = max(0, (t_int - 2) * VRM_SUBFRAMES_PER_TICK)
                f_hi = min(jerk_mag.shape[0], (t_int + 6) * VRM_SUBFRAMES_PER_TICK)
                if f_hi > f_lo:
                    int_jerks.append(float(np.mean(jerk_mag[f_lo:f_hi])))
                pre = hand_speed_75[max(0, t_int - 8) : t_int]
                post = hand_speed_75[min(t_75, t_int + 4) : min(t_75, t_int + 12)]
                if pre.size > 0 and post.size > 0 and float(np.mean(pre)) > 1e-4:
                    int_drop_ratios.append(float(np.mean(post) / np.mean(pre)))

    p_emo = np.concatenate(pred_emos, axis=0).reshape(-1, len(EMOTION_PRESETS))
    t_emo = np.concatenate(tgt_emos, axis=0).reshape(-1, len(EMOTION_PRESETS))
    emo_mae_per = {
        name: float(np.mean(np.abs(p_emo[:, i] - t_emo[:, i])))
        for i, name in enumerate(EMOTION_PRESETS)
    }
    active_emo = np.max(t_emo, axis=-1) > 0.2
    emo_f1 = (
        _macro_f1(np.argmax(t_emo[active_emo], axis=-1), np.argmax(p_emo[active_emo], axis=-1))
        if np.any(active_emo)
        else 0.0
    )

    p_act = np.concatenate(pred_acts, axis=0).reshape(-1)
    t_act = np.concatenate(tgt_acts, axis=0).reshape(-1)
    act_acc = float(np.mean(p_act == t_act))
    act_f1 = _macro_f1(t_act, p_act)

    gen_fk_arr = np.stack(gen_fk_windows, axis=0)
    gt_fk_arr = np.stack(gt_fk_windows, axis=0)
    gen_z_arr = np.stack(gen_z_windows, axis=0)
    gt_z_arr = np.stack(gt_z_windows, axis=0)

    div_fk_gen = _pairwise_mean_l2(gen_fk_arr.mean(axis=1))
    div_fk_gt = _pairwise_mean_l2(gt_fk_arr.mean(axis=1))
    div_z_gen = _pairwise_mean_l2(gen_z_arr.mean(axis=1))
    div_z_gt = _pairwise_mean_l2(gt_z_arr.mean(axis=1))

    mean_jerk = float(np.mean(all_jerks)) if all_jerks else 0.0
    vae_recon_jerk = float(np.mean(vae_jerks)) if vae_jerks else 0.0
    gt_mean_jerk = float(np.mean(gt_jerks)) if gt_jerks else 0.0

    metrics: dict[str, Any] = {
        "split_mode_used": eff_mode,
        "num_eval_speakers": num_eval_speakers,
        "eval_files": len(eval_files),
        "eval_windows": len(dataset),
        "sampling_steps": num_steps,
        "cfg_scale": cfg_scale,
        "noise_scale": noise_scale,
        "vae_mpjpe_mm": round(float(np.mean(mpjpe_list)), 3),
        "vae_rot_deg": round(float(np.mean(rot_deg_list)), 3),
        "vae_recon_jerk_mps3": round(vae_recon_jerk, 3),
        "vae_boundary_vel_mps": round(float(np.mean(vae_bvels)) if vae_bvels else 0.0, 4),
        "vae_inner_vel_mps": round(float(np.mean(vae_ivels)) if vae_ivels else 0.0, 4),
        "emotion_mae": round(float(np.mean(list(emo_mae_per.values()))), 4),
        "emotion_mae_per_preset": {k: round(v, 4) for k, v in emo_mae_per.items()},
        "emotion_macro_f1": round(emo_f1, 4),
        "act_accuracy": round(act_acc, 4),
        "act_macro_f1": round(act_f1, 4),
        "act_classes_evaluated": [ACT_TAGS[int(c)] for c in np.unique(t_act)],
        "motion_diversity_fk_m": round(div_fk_gen, 4),
        "gt_diversity_fk_m": round(div_fk_gt, 4),
        "diversity_fk_ratio": round(div_fk_gen / max(div_fk_gt, 1e-6), 4),
        "latent_diversity_l2": round(div_z_gen, 4),
        "gt_latent_diversity_l2": round(div_z_gt, 4),
        "beat_speech_corr": round(float(np.mean(beat_corrs)) if beat_corrs else 0.0, 4),
        "beat_consistency_score": round(float(np.mean(beat_bcs)) if beat_bcs else 0.0, 4),
        "mean_jerk_mps3": round(mean_jerk, 3),
        "gt_mean_jerk_mps3": round(gt_mean_jerk, 3),
        "jerk_ratio_gen_over_gt": round(mean_jerk / max(gt_mean_jerk, 1e-6), 4),
        "gen_boundary_vel_mps": round(float(np.mean(gen_bvels)) if gen_bvels else 0.0, 4),
        "gen_inner_vel_mps": round(float(np.mean(gen_ivels)) if gen_ivels else 0.0, 4),
        "interruption_jerk_mps3": round(float(np.mean(int_jerks)) if int_jerks else 0.0, 3),
        "interruption_hand_speed_drop_ratio": round(
            float(np.mean(int_drop_ratios)) if int_drop_ratios else 0.0, 4
        ),
    }

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


def _print_summary(metrics: dict[str, Any]) -> None:
    print("\n=== Fuyu Objective Evaluation Summary ===")
    print(
        f"Split ({metrics['split_mode_used']}) : {metrics['eval_files']} files / "
        f"{metrics['eval_windows']} windows ({metrics['num_eval_speakers']} eval speakers)"
    )
    print(
        f"Sampler                    : steps={metrics['sampling_steps']}, "
        f"cfg={metrics['cfg_scale']}, noise={metrics['noise_scale']}"
    )
    print(f"Stage 0 VAE MPJPE          : {metrics['vae_mpjpe_mm']:.2f} mm")
    print(f"Stage 0 VAE Geodesic Rot   : {metrics['vae_rot_deg']:.2f} deg")
    print(
        f"Stage 0 VAE Recon Jerk     : {metrics['vae_recon_jerk_mps3']:.2f} m/s^3 "
        f"(b/i vel={metrics['vae_boundary_vel_mps']:.3f}/{metrics['vae_inner_vel_mps']:.3f} m/s)"
    )
    print(
        f"Emotion MAE / Macro-F1     : {metrics['emotion_mae']:.4f} / {metrics['emotion_macro_f1']:.4f}"
    )
    print(
        f"Act Accuracy / Macro-F1    : {metrics['act_accuracy']:.4f} / {metrics['act_macro_f1']:.4f} "
        f"({len(metrics['act_classes_evaluated'])} classes)"
    )
    print(
        f"FK Diversity (gen / GT)    : {metrics['motion_diversity_fk_m']:.4f} / "
        f"{metrics['gt_diversity_fk_m']:.4f} m (ratio={metrics['diversity_fk_ratio']:.2f})"
    )
    print(
        f"Latent Diversity (gen/GT)  : {metrics['latent_diversity_l2']:.4f} / "
        f"{metrics['gt_latent_diversity_l2']:.4f}"
    )
    print(
        f"Beat-Speech Corr / BC      : {metrics['beat_speech_corr']:.4f} / "
        f"{metrics['beat_consistency_score']:.4f}"
    )
    print(
        f"Mean Jerk (gen / GT)       : {metrics['mean_jerk_mps3']:.2f} / "
        f"{metrics['gt_mean_jerk_mps3']:.2f} m/s^3 (ratio={metrics['jerk_ratio_gen_over_gt']:.2f}x | "
        f"b/i vel={metrics['gen_boundary_vel_mps']:.3f}/{metrics['gen_inner_vel_mps']:.3f})"
    )
    print(
        f"Interruption Jerk / Ratio  : {metrics['interruption_jerk_mps3']:.2f} m/s^3 | "
        f"speed_ratio={metrics['interruption_hand_speed_drop_ratio']:.3f} (< 1.0 = damped)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Fuyu Stage 0/1 Acting Checkpoint")
    parser.add_argument("--data-dir", type=Path, default=Path("data/beat2_vrm"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/stage1_acting_heads.pt"))
    parser.add_argument("--profile", type=str, default="upper_body_22")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-mode", type=str, default="auto", choices=["auto", "speaker", "clip"])
    parser.add_argument("--window-ticks", type=int, default=30)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--noise-scale", type=float, default=0.75)
    parser.add_argument("--eval-samples-per-clip", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    metrics = evaluate_checkpoint(
        data_dir=args.data_dir,
        ckpt_path=args.ckpt,
        profile_name=args.profile,
        val_ratio=args.val_ratio,
        split_mode=args.split_mode,
        device_str=args.device,
        window_ticks=args.window_ticks,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        noise_scale=args.noise_scale,
        eval_samples_per_clip=args.eval_samples_per_clip,
        out_json=args.out,
    )
    _print_summary(metrics)


if __name__ == "__main__":
    main()
