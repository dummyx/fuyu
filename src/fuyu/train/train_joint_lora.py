"""Stage 2 Training Script (Optional): Joint Persona + Duplex Acting LoRA on `higurashi-ai/Haru-4B`.

Attaches rank-16 PEFT LoRA adapters onto Qwen3.5 attention projections (`q_proj`, `k_proj`,
`v_proj`, `o_proj`) while mixing audio-only duplex trajectories with acting dialogues so
verbal phrasing and physical acting co-adapt without harming Haru-4B's duplex fluency.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


def build_haru_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
):
    """Create a PEFT `LoraConfig` targeting `Haru-4B`'s Qwen3.5 backbone projections."""
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise ImportError(
            "Stage 2 LoRA fine-tuning requires optional dependencies: `uv sync --extra haru`."
        ) from exc

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=list(target_modules),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Joint Persona + Acting LoRA for Haru-4B")
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--haru-repo", type=str, default="higurashi-ai/Haru-4B")
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()

    lora_cfg = build_haru_lora_config(r=args.rank)
    print(
        f"Configured Stage 2 LoRA (r={lora_cfg.r}, targets={lora_cfg.target_modules}) "
        f"for {args.haru_repo} starting from {args.stage1_ckpt}."
    )
    print(
        "To run full end-to-end Stage 2 training, supply paired 24 kHz duplex audio + 30 Hz VRM "
        "motion clips alongside a 50% audio-only duplex replay mix on CUDA BF16."
    )


if __name__ == "__main__":
    main()
