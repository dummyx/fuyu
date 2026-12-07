"""Pure `torch + safetensors` PEFT LoRA merger for `higurashi-ai/Haru-4B` checkpoints.

Merges a compact PEFT adapter directory (`adapter_model.safetensors` + `adapter_config.json`,
~50–120 MB) directly into a base `Haru-4B` `model.safetensors` checkpoint so local Apple Silicon
`haru_mlx` can load the merged directory natively with zero `peft` / `transformers` dependency.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _resolve_base_dir(base_dir_or_repo: str | Path) -> Path:
    p = Path(base_dir_or_repo).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            str(base_dir_or_repo),
            allow_patterns=["config.json", "model.safetensors", "tokenizer.json"],
            local_files_only=False,
        )
    )


def _normalize_adapter_target_key(raw_key: str) -> tuple[str, str] | None:
    """Parse a PEFT LoRA key into `(target_weight_key, 'A' | 'B')`.

    Handles keys produced by wrapping `HaruModel.lm` with `peft.get_peft_model`:
    - `base_model.model.layers.0.self_attn.q_proj.lora_A.weight` -> `lm.layers.0.self_attn.q_proj.weight`
    - `base_model.model.lm.layers.0.self_attn.q_proj.lora_A.weight` -> `lm.layers.0.self_attn.q_proj.weight`
    """
    k = raw_key
    for prefix in ("base_model.model.", "base_model."):
        if k.startswith(prefix):
            k = k[len(prefix) :]
            break

    kind: str | None = None
    for marker, tag in (
        (".lora_A.default.weight", "A"),
        (".lora_B.default.weight", "B"),
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
    ):
        if k.endswith(marker):
            k = k[: -len(marker)] + ".weight"
            kind = tag
            break
    if kind is None:
        return None
    return k, kind


def merge_peft_lora_into_haru(
    base_dir_or_repo: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    weight_prefix: str = "lm.",
) -> Path:
    """Merge PEFT LoRA adapter weights into base `Haru-4B` `model.safetensors`.

    Computes `W' = W + (B @ A) * (lora_alpha / r)` in `float32` and casts back to the base
    tensor's original dtype (`bfloat16`), saving a single `model.safetensors` alongside
    `config.json` and `tokenizer.json` for direct loading in `haru_mlx`.
    """
    base_dir = _resolve_base_dir(base_dir_or_repo)
    ad_dir = Path(adapter_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg_path = ad_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {ad_dir}")
    ad_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = float(ad_cfg["r"])
    alpha = float(ad_cfg.get("lora_alpha", r))
    scale = alpha / max(r, 1e-8)

    ad_weights_path = ad_dir / "adapter_model.safetensors"
    if not ad_weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {ad_dir}")
    ad_tensors = load_file(str(ad_weights_path), device="cpu")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for raw_k, tensor in ad_tensors.items():
        parsed = _normalize_adapter_target_key(raw_k)
        if parsed is None:
            continue
        base_k, kind = parsed
        pairs.setdefault(base_k, {})[kind] = tensor

    base_weights_path = base_dir / "model.safetensors"
    if not base_weights_path.is_file():
        raise FileNotFoundError(f"Expected single model.safetensors in {base_dir}")
    state = load_file(str(base_weights_path), device="cpu")

    merged_count = 0
    max_delta = 0.0
    for key_no_prefix, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        # Match either direct key or with `lm.` prefix
        if key_no_prefix in state:
            target_k = key_no_prefix
        elif (weight_prefix + key_no_prefix) in state:
            target_k = weight_prefix + key_no_prefix
        else:
            raise KeyError(
                f"LoRA target '{key_no_prefix}' (or '{weight_prefix + key_no_prefix}') not found in base checkpoint."
            )
        w_base = state[target_k]
        orig_dtype = w_base.dtype
        delta = (ab["B"].float() @ ab["A"].float()) * scale
        if delta.shape != w_base.shape:
            raise ValueError(
                f"Shape mismatch merging '{target_k}': base={tuple(w_base.shape)} vs delta={tuple(delta.shape)}"
            )
        max_delta = max(max_delta, float(delta.abs().max().item()))
        state[target_k] = (w_base.float() + delta).to(orig_dtype)
        merged_count += 1

    if merged_count == 0:
        raise RuntimeError(f"No LoRA A/B pairs found to merge in {ad_dir}")

    save_file(state, str(out / "model.safetensors"))
    for fname in ("config.json", "tokenizer.json"):
        src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, out / fname)

    print(
        f"[LoRA merge] Merged {merged_count} matrices (scale={scale:.3f}, max_abs_delta={max_delta:.5f}) "
        f"-> {out}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA adapter into Haru-4B safetensors")
    parser.add_argument("--base", type=str, default="higurashi-ai/Haru-4B")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/v2_haru_lora_merged"))
    args = parser.parse_args()
    merge_peft_lora_into_haru(args.base, args.adapter, args.out)


if __name__ == "__main__":
    main()
