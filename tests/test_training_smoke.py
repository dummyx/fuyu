from pathlib import Path

from fuyu.train.train_acting_heads import train_acting_heads
from fuyu.train.train_motion_vae import train_motion_vae


def test_stage0_and_stage1_training_smoke(tmp_path: Path) -> None:
    vae_ckpt = tmp_path / "stage0_vae.pt"
    acting_ckpt = tmp_path / "stage1_acting.pt"

    train_motion_vae(
        data_dir=None,
        output_path=vae_ckpt,
        profile_name="upper_body_22",
        epochs=2,
        batch_size=8,
        window_ticks=8,
        device_str="cpu",
    )
    assert vae_ckpt.exists()

    train_acting_heads(
        data_dir=None,
        vae_ckpt=vae_ckpt,
        output_path=acting_ckpt,
        profile_name="upper_body_22",
        epochs=2,
        batch_size=8,
        window_ticks=8,
        device_str="cpu",
    )
    assert acting_ckpt.exists()
