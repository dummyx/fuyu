"""Phase 2 Training Script: Factored Causal `full_body_52 + Face` VRM VAE v2.

Trains `FactoredCausalVRMVAE` (Body 64-D <-> 317-D full_body_52 + Face 16-D <-> 27-D)
across leak-free splits of `BEAT2 + Motion-X++ + Seamless Interaction` with CUDA `bf16` AMP,
fp32 geometric/FK/KL losses, EMA weights, `--resume`, and full 52-bone + finger validation.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fuyu.data.dataset import MultiSourceActingDataset, split_source_files
from fuyu.modeling.motion_vae_v2 import (
    FactoredCausalVRMVAE,
    FactoredVAELoss,
    sanitize_motion_window,
)
from fuyu.train.train_motion_vae import (
    ModelEMA,
    make_warmup_cosine_scheduler,
    select_device,
)
from fuyu.vrm.kinematics import forward_kinematics, rot6d_to_matrix, unpack_motion_vector
from fuyu.vrm.spec import VRM_FRAME_RATE_HZ, VRM_SUBFRAMES_PER_TICK, get_vrm_profile


@torch.no_grad()
def evaluate_factored_vae(
    vae: FactoredCausalVRMVAE,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 80,
) -> dict[str, float]:
    """Compute held-out full_body_52 MPJPE, body/finger rot deg, vel ratio, jerk, & face MAE."""
    vae.eval()
    profile = get_vrm_profile(vae.profile_name)
    finger_tokens = ("Thumb", "Index", "Middle", "Ring", "Little")
    finger_mask = torch.tensor(
        [any(tok in b for tok in finger_tokens) for b in profile.bones],
        device=device,
        dtype=torch.bool,
    )
    body_mask = ~finger_mask

    mpjpe_sum = 0.0
    rot_all_sum = 0.0
    rot_body_sum = 0.0
    rot_finger_sum = 0.0
    bvel_sum = 0.0
    ivel_sum = 0.0
    jerk_sum = 0.0
    face_mae_sum = 0.0
    face_count = 0.0
    n_batches = 0

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        motion = sanitize_motion_window(
            batch["motion_30hz"].to(device, non_blocking=True), profile
        )
        face = batch["face_30hz"].to(device, non_blocking=True)
        has_face = batch["has_face_mask"].to(device, non_blocking=True)

        out = vae(motion, face)
        pred_r6, pred_hips, _ = unpack_motion_vector(out.recon_motion.float(), profile)
        tgt_r6, tgt_hips, _ = unpack_motion_vector(motion.float(), profile)

        pred_mat = rot6d_to_matrix(pred_r6)
        tgt_mat = rot6d_to_matrix(tgt_r6)
        pred_j = forward_kinematics(pred_mat, profile, hips_delta_pos=pred_hips)
        tgt_j = forward_kinematics(tgt_mat, profile, hips_delta_pos=tgt_hips)

        mpjpe_mm = torch.linalg.norm(pred_j - tgt_j, dim=-1).mean().item() * 1000.0
        mpjpe_sum += mpjpe_mm

        # Geodesic rotation angle error in degrees: arccos((tr(R_p^T R_t) - 1) / 2)
        rel_trace = (pred_mat * tgt_mat).sum(dim=(-2, -1))
        cos_ang = ((rel_trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        ang_deg = torch.acos(cos_ang) * (180.0 / math.pi)  # (B, T, J)
        rot_all_sum += float(ang_deg.mean().item())
        rot_body_sum += float(ang_deg[:, :, body_mask].mean().item())
        if finger_mask.any():
            rot_finger_sum += float(ang_deg[:, :, finger_mask].mean().item())

        # Physical-unit boundary vs inner velocity & recon jerk (30 Hz)
        vel = (pred_j[:, 1:] - pred_j[:, :-1]) * VRM_FRAME_RATE_HZ
        spd = torch.linalg.norm(vel, dim=-1)  # (B, T-1, J)
        idx = torch.arange(spd.shape[1], device=device)
        is_bnd = (idx % VRM_SUBFRAMES_PER_TICK) == (VRM_SUBFRAMES_PER_TICK - 1)
        bvel_sum += float(spd[:, is_bnd].mean().item())
        ivel_sum += float(spd[:, ~is_bnd].mean().item())

        if vel.shape[1] >= 3:
            acc = (vel[:, 1:] - vel[:, :-1]) * VRM_FRAME_RATE_HZ
            jrk = (acc[:, 1:] - acc[:, :-1]) * VRM_FRAME_RATE_HZ
            jerk_sum += float(torch.linalg.norm(jrk, dim=-1).mean().item())

        m30 = has_face.float().repeat_interleave(VRM_SUBFRAMES_PER_TICK, dim=1).unsqueeze(-1)
        if m30.sum().item() > 0:
            mae_num = (torch.abs(out.recon_face.float() - face.float()) * m30).sum().item()
            face_mae_sum += mae_num
            face_count += m30.sum().item() * face.shape[-1]

        n_batches += 1

    denom = max(n_batches, 1)
    bvel = bvel_sum / denom
    ivel = ivel_sum / denom
    return {
        "mpjpe_mm": mpjpe_sum / denom,
        "rot_deg": rot_all_sum / denom,
        "body_rot_deg": rot_body_sum / denom,
        "finger_rot_deg": rot_finger_sum / denom,
        "boundary_vel_mps": bvel,
        "inner_vel_mps": ivel,
        "boundary_vel_ratio": bvel / max(ivel, 1e-6),
        "recon_jerk_mps3": jerk_sum / denom,
        "face_mae": face_mae_sum / max(face_count, 1.0),
    }


def train_motion_vae_v2(
    beat2_dir: Path | None = Path("data/beat2_vrm"),
    motionx_dir: Path | None = Path("data/motionx_vrm"),
    seamless_dir: Path | None = Path("data/seamless_vrm"),
    weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
    output_path: Path = Path("checkpoints/v2_stage0_factored_vae.pt"),
    profile_name: str = "full_body_52",
    body_latent_dim: int = 96,
    face_latent_dim: int = 16,
    body_hidden_dim: int = 768,
    body_res_blocks: int = 4,
    face_hidden_dim: int = 192,
    face_res_blocks: int = 3,
    epochs: int = 100,
    batch_size: int = 96,
    epoch_samples: int = 16000,
    window_ticks: int = 30,
    lr: float = 3e-4,
    ema_decay: float = 0.995,
    val_ratio: float = 0.15,
    lazy_cache_size: int = 64,
    num_workers: int = 4,
    amp_dtype_str: str = "bf16",
    device_str: str = "auto",
    resume: bool = False,
    eval_every: int = 5,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    device = select_device(device_str)
    use_amp = device.type == "cuda" and amp_dtype_str != "none"
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16

    train_sources: list[tuple[str, list[Path], float]] = []
    val_sources: list[tuple[str, list[Path], float]] = []
    source_specs = [
        ("beat2", beat2_dir, weights[0]),
        ("motionx", motionx_dir, weights[1]),
        ("seamless", seamless_dir, weights[2]),
    ]
    for name, folder, w in source_specs:
        if folder is None or not folder.exists() or w <= 0.0:
            continue
        tr_f, va_f = split_source_files(folder, name, val_ratio=val_ratio, seed=seed)
        if tr_f:
            train_sources.append((name, tr_f, w))
        if va_f:
            val_sources.append((name, va_f, 1.0))
        print(f"[VAE v2] Source {name}: train={len(tr_f)} val={len(va_f)} weight={w:.2f}", flush=True)

    if not train_sources:
        raise RuntimeError("No training datasets found for FactoredCausalVRMVAE.")

    train_ds = MultiSourceActingDataset(
        sources=train_sources,
        window_ticks=window_ticks,
        profile_name=profile_name,
        epoch_samples=epoch_samples,
        deterministic=False,
        lazy_cache_size=lazy_cache_size,
        weighted_sampling=False,
    )
    val_ds = MultiSourceActingDataset(
        sources=val_sources if val_sources else train_sources,
        window_ticks=window_ticks,
        profile_name=profile_name,
        epoch_samples=min(4096, sum(len(f) for _, f, _ in (val_sources or train_sources))),
        deterministic=True,
        lazy_cache_size=lazy_cache_size,
    )

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **loader_kwargs)
    per_source_val_loaders: dict[str, DataLoader] = {}
    for src_name, src_files, _ in val_sources:
        sub_ds = MultiSourceActingDataset(
            sources=[(src_name, src_files, 1.0)],
            window_ticks=window_ticks,
            profile_name=profile_name,
            epoch_samples=min(256, len(src_files)),
            deterministic=True,
            lazy_cache_size=lazy_cache_size,
        )
        per_source_val_loaders[src_name] = DataLoader(
            sub_ds, batch_size=batch_size, shuffle=False, num_workers=min(2, num_workers)
        )

    vae = FactoredCausalVRMVAE(
        profile_name=profile_name,
        body_latent_dim=body_latent_dim,
        face_latent_dim=face_latent_dim,
        body_hidden_dim=body_hidden_dim,
        body_res_blocks=body_res_blocks,
        face_hidden_dim=face_hidden_dim,
        face_res_blocks=face_res_blocks,
    ).to(device)
    criterion = FactoredVAELoss(profile_name=profile_name).to(device)
    ema = ModelEMA(vae, decay=ema_decay)

    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=epochs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = output_path.with_name(f"{output_path.stem}_latest{output_path.suffix}")

    start_epoch = 1
    best_score = float("inf")
    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=True)
        vae.load_state_dict(ckpt["factored_vae"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", float("inf")))
        print(f"[VAE v2] Resumed from {latest_path} at epoch {start_epoch} (best_score={best_score:.3f})", flush=True)

    n_params = sum(p.numel() for p in vae.parameters())
    print(
        f"[VAE v2] Params={n_params / 1e6:.2f}M | device={device} | amp={amp_dtype_str if use_amp else 'off'} "
        f"| epochs={epochs} | batch={batch_size} | steps/ep={len(train_loader)}",
        flush=True,
    )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        vae.train()
        kl_scale = min(1.0, float(epoch) / 10.0)
        tot_loss = 0.0
        tot_fk = 0.0
        tot_face = 0.0
        n_steps = 0

        for batch in train_loader:
            motion = sanitize_motion_window(
                batch["motion_30hz"].to(device, non_blocking=True), vae.profile
            )
            face = batch["face_30hz"].to(device, non_blocking=True)
            has_face = batch["has_face_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = vae(motion, face)
            losses = criterion(out, motion, face, has_face_mask_75hz=has_face, kl_scale=kl_scale)
            loss = losses["vae_total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            optimizer.step()
            ema.update(vae)

            tot_loss += float(loss.item())
            tot_fk += float(losses["vae_fk"].item())
            tot_face += float(losses["vae_face"].item())
            n_steps += 1

        scheduler.step()
        ep_sec = time.perf_counter() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        msg = (
            f"[VAE v2 ep {epoch:03d}/{epochs:03d}] {ep_sec:.1f}s | lr={cur_lr:.2e} | "
            f"loss={tot_loss / max(n_steps, 1):.4f} fk={tot_fk / max(n_steps, 1):.4f} "
            f"face={tot_face / max(n_steps, 1):.4f}"
        )

        val_metrics: dict[str, float] | None = None
        if epoch == 1 or epoch % eval_every == 0 or epoch == epochs:
            # Evaluate EMA weights cleanly (overall + per-source)
            orig_sd = {k: v.detach().clone() for k, v in vae.state_dict().items()}
            ema.load_into(vae)
            val_metrics = evaluate_factored_vae(vae, val_loader, device=device)
            src_m: dict[str, dict[str, float]] = {
                s_name: evaluate_factored_vae(vae, s_loader, device=device, max_batches=8)
                for s_name, s_loader in per_source_val_loaders.items()
            }
            if src_m:
                w_map = {"beat2": 0.50, "motionx": 0.30, "seamless": 0.20}
                num_s, den_s = 0.0, 0.0
                for s_name, sm in src_m.items():
                    sw = w_map.get(s_name, 0.2)
                    num_s += sw * (sm["mpjpe_mm"] + 1.5 * sm["rot_deg"])
                    den_s += sw
                score = num_s / max(den_s, 1e-6)
            else:
                score = val_metrics["mpjpe_mm"] + 1.5 * val_metrics["rot_deg"]
            src_str = " ".join(
                f"{sn}={sm['mpjpe_mm']:.1f}mm/{sm['body_rot_deg']:.1f}b/{sm['finger_rot_deg']:.1f}f"
                for sn, sm in src_m.items()
            )
            msg += (
                f" | VAL [{src_str}] bvel={val_metrics['boundary_vel_ratio']:.2f}x "
                f"jerk={val_metrics['recon_jerk_mps3']:.1f} face_mae={val_metrics['face_mae']:.4f}"
            )
            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "checkpoint_version": "fuyu.v2.vae",
                        "factored_vae": vae.state_dict(),
                        "config": vae.config_dict(),
                        "val_metrics": val_metrics,
                        "per_source_val_metrics": src_m,
                        "epoch": epoch,
                    },
                    output_path,
                )
                msg += " [BEST]"
            vae.load_state_dict(orig_sd)

        print(msg, flush=True)

        # Crash-safe latest checkpoint
        torch.save(
            {
                "checkpoint_version": "fuyu.v2.vae",
                "factored_vae": vae.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": vae.config_dict(),
                "epoch": epoch,
                "best_score": best_score,
            },
            latest_path,
        )

    # Compute exact per-channel latent (mean, std) on the best EMA checkpoint for normalized MeanFlow DiT training
    if output_path.exists():
        best_ckpt = torch.load(output_path, map_location=device, weights_only=True)
        vae.load_state_dict(best_ckpt["factored_vae"])
        vae.eval()
        sum_z = torch.zeros((vae.total_latent_dim,), dtype=torch.float64, device=device)
        sum_z2 = torch.zeros((vae.total_latent_dim,), dtype=torch.float64, device=device)
        count_z = 0
        with torch.no_grad():
            for b_i, batch in enumerate(train_loader):
                if b_i >= 40:
                    break
                mot = sanitize_motion_window(batch["motion_30hz"].to(device, non_blocking=True), vae.profile)
                fac = batch["face_30hz"].to(device, non_blocking=True)
                z_mu, _ = vae.encode(mot, fac)
                zf = z_mu.float().reshape(-1, vae.total_latent_dim).double()
                sum_z += zf.sum(dim=0)
                sum_z2 += (zf * zf).sum(dim=0)
                count_z += int(zf.shape[0])
        if count_z > 0:
            z_mean = (sum_z / count_z).float().cpu()
            z_var = (sum_z2 / count_z - (sum_z / count_z).pow(2)).clamp(min=0.0)
            z_std = torch.sqrt(z_var).float().clamp(min=0.15).cpu()
            best_ckpt["latent_mean"] = z_mean
            best_ckpt["latent_std"] = z_std
            torch.save(best_ckpt, output_path)
            print(
                f"[VAE v2] Saved latent stats (n={count_z}): z_std min={z_std.min():.3f} "
                f"mean={z_std.mean():.3f} max={z_std.max():.3f}",
                flush=True,
            )

    print(f"[VAE v2] Training complete -> {output_path} (best_score={best_score:.3f})", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Train Factored Causal full_body_52 + Face VAE")
    parser.add_argument("--beat2-dir", type=Path, default=Path("data/beat2_vrm"))
    parser.add_argument("--motionx-dir", type=Path, default=Path("data/motionx_vrm"))
    parser.add_argument("--seamless-dir", type=Path, default=Path("data/seamless_vrm"))
    parser.add_argument("--weights", nargs=3, type=float, default=[0.45, 0.35, 0.20])
    parser.add_argument("--out", type=Path, default=Path("checkpoints/v2_stage0_factored_vae.pt"))
    parser.add_argument("--body-latent-dim", type=int, default=96)
    parser.add_argument("--body-hidden-dim", type=int, default=768)
    parser.add_argument("--body-res-blocks", type=int, default=4)
    parser.add_argument("--face-hidden-dim", type=int, default=192)
    parser.add_argument("--face-res-blocks", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--epoch-samples", type=int, default=16000)
    parser.add_argument("--window-ticks", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lazy-cache-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_motion_vae_v2(
        beat2_dir=args.beat2_dir,
        motionx_dir=args.motionx_dir,
        seamless_dir=args.seamless_dir,
        weights=(args.weights[0], args.weights[1], args.weights[2]),
        output_path=args.out,
        body_latent_dim=args.body_latent_dim,
        body_hidden_dim=args.body_hidden_dim,
        body_res_blocks=args.body_res_blocks,
        face_hidden_dim=args.face_hidden_dim,
        face_res_blocks=args.face_res_blocks,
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
