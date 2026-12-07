"""Stage 1 Training Script: Frozen `Haru-4B` + Temporal `SemanticActingHead` + CFG `MotionMeanFlowHead`."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fuyu.data.dataset import (
    DuplexActingDataset,
    SyntheticDuplexMotionDataset,
    base_clip_stem,
    extract_speaker_id,
    resolve_split_mode,
    split_clip_files,
)
from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing
from fuyu.modeling.semantic_head import SemanticActingLoss
from fuyu.train.train_motion_vae import (
    ModelEMA,
    make_warmup_cosine_scheduler,
    select_device,
)


def train_acting_heads(
    data_dir: Path | None = None,
    vae_ckpt: Path | None = None,
    output_path: Path = Path("checkpoints/stage1_acting_heads.pt"),
    profile_name: str = "upper_body_22",
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 2e-4,
    window_ticks: int = 24,
    device_str: str = "auto",
    val_ratio: float = 0.15,
    split_mode: str = "auto",
    samples_per_clip: int = 12,
    lazy_cache_size: int | None = None,
    ema_decay: float = 0.995,
    balance_acts: bool = True,
    weighted_sampling: bool = True,
    focal_gamma: float = 1.5,
    vel_loss_weight: float = 0.25,
    resume_path: Path | None = None,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    device = select_device(device_str)

    val_loader: DataLoader | None = None
    act_weights: torch.Tensor | None = None
    if data_dir is not None and data_dir.exists():
        all_npz = sorted(data_dir.glob("*.npz"))
        unique_stems = {base_clip_stem(p) for p in all_npz}
        if len(unique_stems) >= 4 and val_ratio > 0.0:
            eff_mode = resolve_split_mode(all_npz, requested=split_mode)
            train_files, val_files = split_clip_files(
                data_dir, val_ratio=val_ratio, seed=seed, split_mode=eff_mode
            )
            train_dataset = DuplexActingDataset(
                files=train_files,
                window_ticks=window_ticks,
                profile_name=profile_name,
                samples_per_clip=samples_per_clip,
                lazy_cache_size=lazy_cache_size,
                weighted_sampling=weighted_sampling,
            )
            val_dataset = DuplexActingDataset(
                files=val_files,
                window_ticks=window_ticks,
                profile_name=profile_name,
                samples_per_clip=max(4, samples_per_clip // 2),
                deterministic=True,
                lazy_cache_size=lazy_cache_size,
            )
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            n_val_spk = len({extract_speaker_id(f) for f in val_files})
            print(
                f"[Stage 1 Acting] Split ({eff_mode}): {len(train_files)} train / {len(val_files)} val files "
                f"({len(unique_stems)} clips, {n_val_spk} val speakers, weighted_sampling={weighted_sampling})"
            )
        else:
            train_dataset = DuplexActingDataset(
                data_dir=data_dir,
                window_ticks=window_ticks,
                profile_name=profile_name,
                samples_per_clip=samples_per_clip,
                lazy_cache_size=lazy_cache_size,
                weighted_sampling=weighted_sampling,
            )
        if balance_acts:
            act_weights = train_dataset.compute_act_class_weights()
    else:
        train_dataset = SyntheticDuplexMotionDataset(
            num_samples=48, window_ticks=window_ticks, profile_name=profile_name
        )

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    # Match Stage 0 VAE dimensions automatically from checkpoint metadata
    vae_hidden = 512
    vae_blocks = 4
    vae_data = None
    if vae_ckpt is not None and vae_ckpt.exists():
        vae_data = torch.load(vae_ckpt, map_location=device, weights_only=True)
        vae_hidden = int(vae_data.get("hidden_dim", 384))
        vae_blocks = int(vae_data.get("num_res_blocks", 3))

    cfg = FuyuConfig(
        use_mock_backbone=True,
        backend="mock",
        vrm_profile=profile_name,
        vae_hidden_dim=vae_hidden,
        vae_res_blocks=vae_blocks,
    )
    model = FuyuForDuplexActing(cfg).to(device)

    if vae_data is not None:
        model.motion_vae.load_state_dict(vae_data["state_dict"])
        print(
            f"Loaded Stage 0 Motion VAE weights from {vae_ckpt} "
            f"(hidden_dim={vae_hidden}, res_blocks={vae_blocks})"
        )

    # Freeze backbone & Stage 0 Motion VAE during Stage 1 acting alignment
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.motion_vae.parameters():
        p.requires_grad = False
    model.motion_vae.eval()

    trainable_params = list(model.semantic_head.parameters()) + list(
        model.motion_meanflow.parameters()
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=epochs)
    semantic_criterion = SemanticActingLoss(
        act_class_weights=act_weights, focal_gamma=focal_gamma
    ).to(device)

    sem_ema = ModelEMA(model.semantic_head, decay=ema_decay)
    mf_ema = ModelEMA(model.motion_meanflow, decay=ema_decay)

    start_epoch = 1
    best_val_total = float("inf")
    best_metrics: dict[str, float] = {}
    best_sem_state: dict[str, torch.Tensor] | None = None
    best_mf_state: dict[str, torch.Tensor] | None = None

    if resume_path is not None and resume_path.exists():
        res = torch.load(resume_path, map_location=device, weights_only=False)
        model.semantic_head.load_state_dict(res["semantic_head"])
        model.motion_meanflow.load_state_dict(res["motion_meanflow"])
        sem_ema.load_state_dict(res["sem_ema"])
        mf_ema.load_state_dict(res["mf_ema"])
        optimizer.load_state_dict(res["optimizer"])
        scheduler.load_state_dict(res["scheduler"])
        start_epoch = int(res.get("epoch", 0)) + 1
        best_val_total = float(res.get("best_val_total", float("inf")))
        best_metrics = dict(res.get("metrics", {}))
        if output_path.exists():
            prev_best = torch.load(output_path, map_location=device, weights_only=True)
            best_sem_state = prev_best.get("semantic_head")
            best_mf_state = prev_best.get("motion_meanflow")
        print(
            f"[Stage 1 Acting] Resumed from {resume_path} at epoch {start_epoch} "
            f"(best_val_total={best_val_total:.4f})"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = output_path.with_name(f"{output_path.stem}_latest.pt")

    for epoch in range(start_epoch, epochs + 1):
        model.semantic_head.train()
        model.motion_meanflow.train()
        running_sem = 0.0
        running_mf = 0.0

        for batch in loader:
            motion_30hz = batch["motion_30hz"].to(device)
            h_seq = batch["haru_hidden"].to(device)
            audio_lat = batch["audio_latent"].to(device)
            user_lat = batch["user_audio_latent"].to(device)
            tgt_emo = batch["emotion"].to(device)
            tgt_va = batch["valence_arousal"].to(device)
            tgt_act = batch["act_idx"].to(device)
            tgt_gaze = batch["look_at_deg"].to(device)
            tgt_blink = batch["blink"].to(device)

            with torch.no_grad():
                mu_z, _ = model.motion_vae.encode(motion_30hz)

            optimizer.zero_grad(set_to_none=True)
            sem_out, mf_loss = model.forward_acting_heads(
                h_seq=h_seq,
                audio_latent_seq=audio_lat,
                user_audio_latent_seq=user_lat,
                target_motion_latents=mu_z,
                vel_loss_weight=vel_loss_weight,
            )
            sem_losses = semantic_criterion(
                pred=sem_out,
                target_emotion=tgt_emo,
                target_va=tgt_va,
                target_act_idx=tgt_act,
                target_look_at_deg=tgt_gaze,
                target_blink=tgt_blink,
            )
            total_loss = sem_losses["semantic_total"] + 2.0 * mf_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            sem_ema.update(model.semantic_head)
            mf_ema.update(model.motion_meanflow)

            running_sem += float(sem_losses["semantic_total"].item())
            running_mf += float(mf_loss.item())

        scheduler.step()
        n = max(len(loader), 1)
        tr_sem = running_sem / n
        tr_mf = running_mf / n

        if val_loader is not None:
            raw_sem = {k: v.detach().clone() for k, v in model.semantic_head.state_dict().items()}
            raw_mf = {k: v.detach().clone() for k, v in model.motion_meanflow.state_dict().items()}
            sem_ema.load_into(model.semantic_head)
            mf_ema.load_into(model.motion_meanflow)
            model.semantic_head.eval()
            model.motion_meanflow.eval()

            v_sem, v_mf = 0.0, 0.0
            with torch.no_grad():
                for batch in val_loader:
                    motion_30hz = batch["motion_30hz"].to(device)
                    h_seq = batch["haru_hidden"].to(device)
                    audio_lat = batch["audio_latent"].to(device)
                    user_lat = batch["user_audio_latent"].to(device)
                    tgt_emo = batch["emotion"].to(device)
                    tgt_va = batch["valence_arousal"].to(device)
                    tgt_act = batch["act_idx"].to(device)
                    tgt_gaze = batch["look_at_deg"].to(device)
                    tgt_blink = batch["blink"].to(device)

                    mu_z, _ = model.motion_vae.encode(motion_30hz)
                    sem_out, mf_loss = model.forward_acting_heads(
                        h_seq=h_seq,
                        audio_latent_seq=audio_lat,
                        user_audio_latent_seq=user_lat,
                        target_motion_latents=mu_z,
                        proprioception_noise_std=0.0,
                        vel_loss_weight=vel_loss_weight,
                    )
                    sem_losses = semantic_criterion(
                        pred=sem_out,
                        target_emotion=tgt_emo,
                        target_va=tgt_va,
                        target_act_idx=tgt_act,
                        target_look_at_deg=tgt_gaze,
                        target_blink=tgt_blink,
                    )
                    v_sem += float(sem_losses["semantic_total"].item())
                    v_mf += float(mf_loss.item())

            vn = max(len(val_loader), 1)
            v_sem /= vn
            v_mf /= vn
            v_tot = v_sem + 2.0 * v_mf
            marker = ""
            if v_tot < best_val_total:
                best_val_total = v_tot
                best_sem_state = sem_ema.state_dict()
                best_mf_state = mf_ema.state_dict()
                best_metrics = {
                    "best_epoch": float(epoch),
                    "val_semantic_loss": v_sem,
                    "val_meanflow_loss": v_mf,
                    "val_total_loss": v_tot,
                }
                marker = " *"
                torch.save(
                    {
                        "config": cfg.__dict__,
                        "semantic_head": best_sem_state,
                        "motion_meanflow": best_mf_state,
                        "motion_vae": model.motion_vae.state_dict(),
                        "metrics": best_metrics,
                    },
                    output_path,
                )

            model.semantic_head.load_state_dict(raw_sem)
            model.motion_meanflow.load_state_dict(raw_mf)
            torch.save(
                {
                    "config": cfg.__dict__,
                    "semantic_head": model.semantic_head.state_dict(),
                    "motion_meanflow": model.motion_meanflow.state_dict(),
                    "sem_ema": sem_ema.state_dict(),
                    "mf_ema": mf_ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "best_val_total": best_val_total,
                    "metrics": best_metrics,
                },
                latest_path,
            )
            print(
                f"[Stage 1 Acting] Epoch {epoch:03d}/{epochs} | "
                f"train=(sem:{tr_sem:.4f}, mf:{tr_mf:.4f}) | "
                f"val_ema=(sem:{v_sem:.4f}, mf:{v_mf:.4f}) | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}{marker}"
            )
        else:
            print(
                f"[Stage 1 Acting] Epoch {epoch:03d}/{epochs} | "
                f"semantic_loss={tr_sem:.4f} | meanflow_loss={tr_mf:.4f}"
            )

    if val_loader is None or best_sem_state is None:
        final_sem = best_sem_state if best_sem_state is not None else model.semantic_head.state_dict()
        final_mf = best_mf_state if best_mf_state is not None else model.motion_meanflow.state_dict()
        torch.save(
            {
                "config": cfg.__dict__,
                "semantic_head": final_sem,
                "motion_meanflow": final_mf,
                "motion_vae": model.motion_vae.state_dict(),
                "metrics": best_metrics,
            },
            output_path,
        )
    print(f"Saved Stage 1 Acting checkpoint to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Semantic & Motion MeanFlow Heads")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--vae-ckpt", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/stage1_acting_heads.pt"))
    parser.add_argument("--profile", type=str, default="upper_body_22")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--window-ticks", type=int, default=24)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-mode", type=str, default="auto", choices=["auto", "speaker", "clip"])
    parser.add_argument("--samples-per-clip", type=int, default=12)
    parser.add_argument("--lazy-cache", type=int, default=None)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--no-balance-acts", action="store_true")
    parser.add_argument(
        "--weighted-sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--vel-loss-weight", type=float, default=0.25)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    train_acting_heads(
        data_dir=args.data_dir,
        vae_ckpt=args.vae_ckpt,
        output_path=args.out,
        profile_name=args.profile,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        window_ticks=args.window_ticks,
        device_str=args.device,
        val_ratio=args.val_ratio,
        split_mode=args.split_mode,
        samples_per_clip=args.samples_per_clip,
        lazy_cache_size=args.lazy_cache,
        ema_decay=args.ema_decay,
        balance_acts=not args.no_balance_acts,
        weighted_sampling=args.weighted_sampling,
        focal_gamma=args.focal_gamma,
        vel_loss_weight=args.vel_loss_weight,
        resume_path=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
