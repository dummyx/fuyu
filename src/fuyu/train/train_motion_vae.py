"""Stage 0 Training Script: Causal VRM Motion VAE (`30 Hz` VRM 6D <-> `7.5 Hz` 64-D latent)."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from fuyu.data.dataset import (
    DuplexActingDataset,
    SyntheticDuplexMotionDataset,
    base_clip_stem,
    extract_speaker_id,
    resolve_split_mode,
    split_clip_files,
)
from fuyu.modeling.motion_vae import CausalVRMMotionVAE, MotionVAELoss


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelEMA:
    """Lightweight Exponential Moving Average tracker for PyTorch module weights."""

    def __init__(self, module: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in module.state_dict().items()
        }

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        for k, v in module.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k].copy_(v)
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return copy.deepcopy(self.shadow)

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device))

    def load_into(self, module: nn.Module) -> None:
        module.load_state_dict(self.shadow)


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_epochs = max(1, int(round(total_epochs * 0.05)))

    def _lr_lambda(epoch_idx: int) -> float:
        if total_epochs <= 1:
            return 1.0
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = float(epoch_idx - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def train_motion_vae(
    data_dir: Path | None = None,
    output_path: Path = Path("checkpoints/stage0_motion_vae.pt"),
    profile_name: str = "upper_body_22",
    hidden_dim: int = 512,
    num_res_blocks: int = 4,
    latent_dim: int = 64,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    window_ticks: int = 30,
    device_str: str = "auto",
    val_ratio: float = 0.15,
    split_mode: str = "auto",
    samples_per_clip: int = 12,
    lazy_cache_size: int | None = None,
    ema_decay: float = 0.995,
    resume_path: Path | None = None,
    reset_schedule: bool = False,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    device = select_device(device_str)

    val_loader: DataLoader | None = None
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
                f"[Stage 0 VAE] Split ({eff_mode}): {len(train_files)} train / {len(val_files)} val files "
                f"({len(unique_stems)} clips, {n_val_spk} val speakers)"
            )
        else:
            train_dataset = DuplexActingDataset(
                data_dir=data_dir,
                window_ticks=window_ticks,
                profile_name=profile_name,
                samples_per_clip=samples_per_clip,
                lazy_cache_size=lazy_cache_size,
            )
    else:
        train_dataset = SyntheticDuplexMotionDataset(
            num_samples=64, window_ticks=window_ticks, profile_name=profile_name
        )

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    model = CausalVRMMotionVAE(
        profile_name=profile_name,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        num_res_blocks=num_res_blocks,
    ).to(device)
    ema = ModelEMA(model, decay=ema_decay)
    eval_model = CausalVRMMotionVAE(
        profile_name=profile_name,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        num_res_blocks=num_res_blocks,
    ).to(device)
    criterion = MotionVAELoss(profile_name=profile_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=epochs)

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    if resume_path is not None and resume_path.exists():
        res = torch.load(resume_path, map_location=device, weights_only=False)
        model_state = res["model"] if "model" in res else res["state_dict"]
        ema_state = res["ema"] if "ema" in res else model_state
        model.load_state_dict(model_state)
        ema.load_state_dict(ema_state)
        start_epoch = int(res.get("epoch", 0)) + 1
        if reset_schedule:
            rem_epochs = max(1, epochs - start_epoch + 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=rem_epochs)
            best_val_loss = float("inf")
            best_epoch = start_epoch
            best_state = None
            print(
                f"[Stage 0 VAE] Resumed weights from {resume_path} "
                f"(reset optimizer/schedule for epochs {start_epoch}..{epochs}, lr={lr:.2e})"
            )
        else:
            if "optimizer" in res:
                optimizer.load_state_dict(res["optimizer"])
            if "scheduler" in res:
                scheduler.load_state_dict(res["scheduler"])
            best_val_loss = float(res.get("best_val_loss", float("inf")))
            best_epoch = int(res.get("best_epoch", start_epoch - 1))
            if output_path.exists():
                prev_best = torch.load(output_path, map_location=device, weights_only=True)
                best_state = prev_best.get("state_dict")
            print(
                f"[Stage 0 VAE] Resumed from {resume_path} at epoch {start_epoch} "
                f"(best_val={best_val_loss:.5f})"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = output_path.with_name(f"{output_path.stem}_latest.pt")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            motion = batch["motion_30hz"].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(motion)
            losses = criterion(out, motion)
            losses["vae_total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            running += float(losses["vae_total"].item())
        scheduler.step()
        avg_loss = running / max(len(loader), 1)

        if val_loader is not None:
            ema.load_into(eval_model)
            eval_model.eval()
            val_running = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    motion = batch["motion_30hz"].to(device)
                    out = eval_model(motion)
                    losses = criterion(out, motion)
                    val_running += float(losses["vae_total"].item())
            val_loss = val_running / max(len(val_loader), 1)
            marker = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = ema.state_dict()
                marker = " *"
                torch.save(
                    {
                        "profile_name": profile_name,
                        "hidden_dim": hidden_dim,
                        "num_res_blocks": num_res_blocks,
                        "latent_dim": latent_dim,
                        "state_dict": best_state,
                        "best_val_loss": best_val_loss,
                        "epoch": best_epoch,
                    },
                    output_path,
                )
            torch.save(
                {
                    "profile_name": profile_name,
                    "hidden_dim": hidden_dim,
                    "num_res_blocks": num_res_blocks,
                    "latent_dim": latent_dim,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                },
                latest_path,
            )
            print(
                f"[Stage 0 VAE] Epoch {epoch:03d}/{epochs} | train={avg_loss:.5f} "
                f"| val_ema={val_loss:.5f} | lr={optimizer.param_groups[0]['lr']:.2e}{marker}"
            )
        else:
            print(f"[Stage 0 VAE] Epoch {epoch:03d}/{epochs} | total_loss={avg_loss:.5f}")

    if val_loader is None or best_state is None:
        final_state = best_state if best_state is not None else model.state_dict()
        torch.save(
            {
                "profile_name": profile_name,
                "hidden_dim": hidden_dim,
                "num_res_blocks": num_res_blocks,
                "latent_dim": latent_dim,
                "state_dict": final_state,
                "best_val_loss": None if best_state is None else best_val_loss,
                "epoch": best_epoch,
            },
            output_path,
        )
    print(f"Saved Stage 0 Motion VAE checkpoint to {output_path} (epoch={best_epoch})")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 0 Causal VRM Motion VAE")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/stage0_motion_vae.pt"))
    parser.add_argument("--profile", type=str, default="upper_body_22")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--res-blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--window-ticks", type=int, default=30)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-mode", type=str, default="auto", choices=["auto", "speaker", "clip"])
    parser.add_argument("--samples-per-clip", type=int, default=12)
    parser.add_argument("--lazy-cache", type=int, default=None)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--reset-schedule", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    train_motion_vae(
        data_dir=args.data_dir,
        output_path=args.out,
        profile_name=args.profile,
        hidden_dim=args.hidden_dim,
        num_res_blocks=args.res_blocks,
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
        resume_path=args.resume,
        reset_schedule=args.reset_schedule,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
