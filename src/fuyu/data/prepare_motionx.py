"""Prepare `YuhongZhang/Motion-Xplusplus` (`smplx322` + captions) -> unified VRM 1.0 `.npz`.

Stores all 52 VRM 1.0 bones (`full_body_52`, 317-D) + canonical 27-D `face_30hz` + GPT-4V /
Posescript `caption_text` + frozen `Haru-4B` `caption_emb (2560,) fp16` (no audio stream).
Crash-safe atomic writes with automatic skip-on-resume.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from fuyu.data.retarget_smplx_vrm import (
    canonicalize_face_features,
    retarget_flame_to_vrm_expressions,
    smplx322_to_vrm,
)
from fuyu.modeling.haru_backbone import create_haru_feature_backbone
from fuyu.vrm.kinematics import forward_kinematics, rot6d_to_matrix, unpack_motion_vector
from fuyu.vrm.spec import ACT_TAG_TO_IDX, ACT_TAGS, VRM_SUBFRAMES_PER_TICK, get_vrm_profile

MOTIONX_REPO = "YuhongZhang/Motion-Xplusplus"
DEFAULT_SUBSETS = ("animation", "perform", "humman", "haa500", "music", "idea400")

# Keyword patterns for diagnostic communicative act tagging & stratified priority sampling
_ACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("wave", re.compile(r"\b(wave|waving|waves|hello|goodbye|farewell)\b", re.I)),
    ("bow", re.compile(r"\b(bow|bowing|bows|salute|curtsy)\b", re.I)),
    ("shrug", re.compile(r"\b(shrug|shrugging|shrugs|confused|don't know)\b", re.I)),
    ("nod_emphatic", re.compile(r"\b(nod|nodding|nods|agree|yes)\b", re.I)),
    ("shake_head_no", re.compile(r"\b(shake.{0,12}head|head.{0,8}shake|refuse|disagree)\b", re.I)),
    ("think_hand_chin", re.compile(r"\b(think|thinking|chin|ponder|scratch.{0,10}head)\b", re.I)),
    ("point_forward", re.compile(r"\b(point|pointing|points|beckon|direct)\b", re.I)),
    ("point_self", re.compile(r"\b(point.{0,10}(self|chest|me)|chest|heart)\b", re.I)),
    ("react_surprised", re.compile(r"\b(surprise|surprised|shock|shocked|gasp|startle)\b", re.I)),
    ("open_palms_explain", re.compile(r"\b(explain|present|welcome|open.{0,8}arm|talk|speak|chat|clap|applaud)\b", re.I)),
    ("lean_in", re.compile(r"\b(lean|leaning|listen|listening|whisper)\b", re.I)),
    ("listen_idle", re.compile(r"\b(stand still|idle|rest|relax|calm|wait|waiting)\b", re.I)),
]


_BOW_NON_GREETING_RE = re.compile(
    r"\b(violin|viola|cello|bass|gaohu|erhu|fiddle|instrument|string|play(?:ing|s)?|"
    r"archery|arrow|hair|ribbon|tie|shoe|shoelace|crossbow|longbow|rainbow)\b",
    re.I,
)


def infer_act_from_caption(caption: str, subset: str = "") -> int:
    sub_l = subset.strip().lower()
    for tag, pat in _ACT_PATTERNS:
        if pat.search(caption):
            if tag == "bow" and (sub_l == "music" or _BOW_NON_GREETING_RE.search(caption)):
                continue
            return ACT_TAG_TO_IDX[tag]
    return ACT_TAG_TO_IDX["beat_subtle"]


def relabel_motionx_dir(out_dir: Path) -> dict[str, int]:
    """Fast metadata-only relabel of `act_idx` across cached Motion-X++ `.npz` files."""
    files = sorted(out_dir.glob("*.npz"))
    changed = 0
    hist: Counter[str] = Counter()
    for p in files:
        sub = p.stem.split("__")[0] if "__" in p.stem else ""
        with np.load(p, allow_pickle=False) as d:
            cap = str(d["caption_text"].item()) if "caption_text" in d else p.stem.replace("_", " ")
            old_act = int(d["act_idx"][0]) if "act_idx" in d and d["act_idx"].size > 0 else -1
            new_act = infer_act_from_caption(cap, subset=sub)
            hist[ACT_TAGS[new_act]] += 1
            if new_act == old_act:
                continue
            payload = {k: d[k] for k in d.files}
            n_ticks = int(payload["act_idx"].shape[0])
            payload["act_idx"] = np.full((n_ticks,), new_act, dtype=np.int64)
        tmp_path = p.with_name(f".{p.stem}.relabel.tmp.npz")
        np.savez_compressed(tmp_path, **payload)
        os.replace(tmp_path, p)
        changed += 1
    print(
        f"[Motion-X++ relabel] scanned={len(files)} updated={changed} | breakdown={dict(hist.most_common())}",
        flush=True,
    )
    return dict(hist)


def _extract_pose_summary(raw_json_bytes: bytes | None) -> str:
    if not raw_json_bytes:
        return ""
    try:
        data = json.loads(raw_json_bytes.decode("utf-8", "replace"))
    except Exception:
        return ""
    if not isinstance(data, dict) or not data:
        return ""
    keys = list(data.keys())
    picks = [keys[0]]
    if len(keys) >= 3:
        picks.append(keys[len(keys) // 2])
    snippets: list[str] = []
    for k in picks:
        entry = data.get(k)
        if isinstance(entry, dict):
            bp = str(entry.get("body_pose") or "").strip()
            fe = str(entry.get("face_expr") or entry.get("facial_expression") or "").strip()
            if bp:
                snippets.append(bp[:140])
            if fe:
                snippets.append(fe[:80])
    return " ".join(snippets)[:220]


def _check_upright_and_clean(motion_30hz: torch.Tensor, profile_name: str = "full_body_52") -> bool:
    if not torch.isfinite(motion_30hz).all():
        return False
    profile = get_vrm_profile(profile_name)
    r6, hips, _ = unpack_motion_vector(motion_30hz, profile)
    fk = forward_kinematics(rot6d_to_matrix(r6), profile, hips_delta_pos=hips)  # (T, J, 3)
    if not torch.isfinite(fk).all():
        return False
    idx_hips = profile.bone_index("hips")
    idx_head = profile.bone_index("head")
    idx_lh = profile.bone_index("leftHand")
    idx_rh = profile.bone_index("rightHand")

    # Require upright torso (filters out handstands, pushups, lying flat)
    head_rel_y = float((fk[:, idx_head, 1] - fk[:, idx_hips, 1]).median().item())
    if head_rel_y < 0.28:
        return False

    # Filter corrupted teleport spikes (p95 wrist speed > 12 m/s)
    if fk.shape[0] >= 3:
        vel = (fk[1:] - fk[:-1]) * 30.0
        w_spd = 0.5 * (
            torch.linalg.norm(vel[:, idx_lh], dim=-1) + torch.linalg.norm(vel[:, idx_rh], dim=-1)
        )
        if float(torch.quantile(w_spd, 0.95).item()) > 12.0:
            return False
    return True


def _safe_stem(zip_member: str) -> str:
    stem = Path(zip_member).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:96]


def prepare_motionx(
    subsets: tuple[str, ...] = DEFAULT_SUBSETS,
    out_dir: Path = Path("data/motionx_vrm"),
    max_clips: int = 4000,
    min_frames: int = 32,
    max_frames: int = 600,
    local_files_only: bool = False,
    backend: str = "auto",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Resolve zips from HF cache (or download if missing)
    zip_paths: dict[tuple[str, str], str] = {}
    for sub in subsets:
        for kind, prefix in (
            ("smplx", "motion/motion_generation/smplx322"),
            ("sem", "text/semantic_label"),
            ("pose", "text/pose_description"),
        ):
            zip_paths[(sub, kind)] = hf_hub_download(
                MOTIONX_REPO,
                f"{prefix}/{sub}.zip",
                repo_type="dataset",
                local_files_only=local_files_only,
            )

    # 2. Index clips & semantic captions across subsets, prioritizing communicative/expressive acts
    priority_items: list[tuple[str, str, str, str | None, str | None]] = []
    regular_items: list[tuple[str, str, str, str | None, str | None]] = []

    for sub in subsets:
        with (
            zipfile.ZipFile(zip_paths[(sub, "smplx")]) as z_sm,
            zipfile.ZipFile(zip_paths[(sub, "sem")]) as z_sem,
            zipfile.ZipFile(zip_paths[(sub, "pose")]) as z_pos,
        ):
            sem_by_stem = {
                Path(n).stem: n
                for n in z_sem.namelist()
                if n.endswith(".txt") and not n.startswith("__MACOSX")
            }
            pos_by_stem = {
                Path(n).stem: n
                for n in z_pos.namelist()
                if n.endswith(".json") and not n.startswith("__MACOSX")
            }
            npys = sorted(
                n for n in z_sm.namelist() if n.endswith(".npy") and not n.startswith("__MACOSX")
            )
            for npy_name in npys:
                raw_stem = Path(npy_name).stem
                sem_name = sem_by_stem.get(raw_stem)
                pos_name = pos_by_stem.get(raw_stem)
                caption = ""
                if sem_name is not None:
                    caption = z_sem.read(sem_name).decode("utf-8", "replace").strip()
                if not caption:
                    caption = raw_stem.replace("_", " ")
                act_id = infer_act_from_caption(caption, subset=sub)
                entry = (sub, npy_name, caption, pos_name, f"{sub}__{_safe_stem(npy_name)}")
                if act_id != ACT_TAG_TO_IDX["beat_subtle"]:
                    priority_items.append(entry)
                else:
                    regular_items.append(entry)

    # Select all expressive/semantic-act clips first, then evenly stratified regular clips up to max_clips
    if max_clips > 0:
        selected = list(priority_items[:max_clips])
        rem = max(0, max_clips - len(selected))
        if rem > 0 and regular_items:
            stride = max(1, len(regular_items) // rem)
            selected.extend(regular_items[::stride][:rem])
    else:
        selected = priority_items + regular_items

    pending = [e for e in selected if not (out_dir / f"{e[4]}.npz").exists()]
    print(
        f"[Motion-X++] Selected {len(selected)} clips "
        f"(expressive priority={len(priority_items)}, pending={len(pending)})",
        flush=True,
    )

    backbone = None
    if pending:
        print(f"[Motion-X++] Loading frozen Haru-4B (backend={backend}) for caption_emb extraction...", flush=True)
        backbone = create_haru_feature_backbone(backend=backend)

    # Open zip handles once per subset for fast streaming
    open_sm = {sub: zipfile.ZipFile(zip_paths[(sub, "smplx")]) for sub in subsets}
    open_pos = {sub: zipfile.ZipFile(zip_paths[(sub, "pose")]) for sub in subsets}
    emb_cache: dict[str, np.ndarray] = {}

    saved = 0
    skipped = 0
    failed = 0
    total_frames = 0
    act_hist: Counter[str] = Counter()

    try:
        for idx, (sub, npy_name, caption, pos_name, out_stem) in enumerate(pending, start=1):
            out_path = out_dir / f"{out_stem}.npz"
            if out_path.exists():
                continue
            try:
                arr = np.load(io.BytesIO(open_sm[sub].read(npy_name)))
                if arr.ndim != 2 or arr.shape[1] < 312 or arr.shape[0] < min_frames:
                    skipped += 1
                    continue
                if arr.shape[0] > max_frames:
                    arr = arr[:max_frames]

                # Trim to exact multiple of 4 frames (7.5 Hz ticks)
                n_ticks = arr.shape[0] // VRM_SUBFRAMES_PER_TICK
                if n_ticks < max(4, min_frames // VRM_SUBFRAMES_PER_TICK):
                    skipped += 1
                    continue
                arr = arr[: n_ticks * VRM_SUBFRAMES_PER_TICK]

                motion_30hz, flame_top10_30, _ = smplx322_to_vrm(
                    arr, src_fps=30.0, profile_name="full_body_52"
                )
                if not _check_upright_and_clean(motion_30hz, "full_body_52"):
                    skipped += 1
                    continue

                pose_snippet = ""
                if pos_name is not None:
                    pose_snippet = _extract_pose_summary(open_pos[sub].read(pos_name))
                full_caption = f"{caption} {pose_snippet}".strip() if pose_snippet else caption

                if full_caption in emb_cache:
                    cap_emb = emb_cache[full_caption]
                else:
                    assert backbone is not None
                    cap_emb = backbone.extract_text_embedding(full_caption)
                    if len(emb_cache) < 8192:
                        emb_cache[full_caption] = cap_emb

                emo_30 = retarget_flame_to_vrm_expressions(flame_top10_30, is_arkit_52=False).numpy()
                emo_75 = emo_30.reshape(n_ticks, VRM_SUBFRAMES_PER_TICK, 5).mean(axis=1)
                flame_75 = flame_top10_30.reshape(n_ticks, VRM_SUBFRAMES_PER_TICK, 10).mean(axis=1)
                face_30, has_face = canonicalize_face_features(
                    num_frames_30hz=n_ticks * VRM_SUBFRAMES_PER_TICK,
                    emotion_5=emo_30,
                    flame_top10=flame_top10_30,
                )
                act_id = infer_act_from_caption(caption, subset=sub)
                act_hist[ACT_TAGS[act_id]] += 1

                va_75 = np.zeros((n_ticks, 2), dtype=np.float16)
                va_75[:, 0] = (0.8 * emo_75[:, 0] + 0.3 * emo_75[:, 3] - 0.8 * emo_75[:, 1] - 0.8 * emo_75[:, 2]).astype(np.float16)
                va_75[:, 1] = (0.6 * emo_75[:, 0] + 0.8 * emo_75[:, 1] + 0.8 * emo_75[:, 4] - 0.4 * emo_75[:, 3]).astype(np.float16)

                tmp_path = out_dir / f".{out_stem}.tmp.npz"
                np.savez_compressed(
                    tmp_path,
                    motion_30hz=motion_30hz.numpy().astype(np.float32),
                    motion_profile=np.array("full_body_52"),
                    source_kind=np.array("motionx"),
                    has_audio_mask=np.zeros((n_ticks,), dtype=bool),
                    has_face_mask=has_face,
                    face_30hz=face_30.astype(np.float16),
                    flame_top_pcs=flame_75.astype(np.float16),
                    caption_text=np.array(full_caption),
                    caption_emb=cap_emb.astype(np.float16),
                    emotion=emo_75.astype(np.float16),
                    valence_arousal=va_75,
                    act_idx=np.full((n_ticks,), act_id, dtype=np.int64),
                    look_at_deg=np.zeros((n_ticks, 2), dtype=np.float16),
                    blink=np.zeros((n_ticks, 1), dtype=np.float16),
                    duplex_role=np.zeros((n_ticks,), dtype=np.int8),
                )
                os.replace(tmp_path, out_path)
                saved += 1
                total_frames += n_ticks * VRM_SUBFRAMES_PER_TICK

                if saved <= 3 or idx % 200 == 0 or idx == len(pending):
                    elapsed = time.perf_counter() - t_start
                    rate = idx / max(elapsed / 60.0, 1e-4)
                    print(
                        f"[Motion-X++ {idx}/{len(pending)}] saved={saved} skipped={skipped} "
                        f"failed={failed} | {rate:.0f} clips/min | latest={out_stem} ({ACT_TAGS[act_id]})",
                        flush=True,
                    )
            except Exception as exc:
                failed += 1
                if failed <= 5:
                    print(f"[Motion-X++] WARN failed {sub}/{npy_name}: {exc}", flush=True)
    finally:
        for zf in open_sm.values():
            zf.close()
        for zf in open_pos.values():
            zf.close()

    total_npz = len(list(out_dir.glob("*.npz")))
    print(
        f"[Motion-X++] Done in {time.perf_counter() - t_start:.1f}s | newly_saved={saved} "
        f"({total_frames / 30.0 / 3600.0:.2f} h) | skipped={skipped} | failed={failed} | "
        f"total .npz={total_npz}",
        flush=True,
    )
    print(f"[Motion-X++] Act tag breakdown (newly saved): {dict(act_hist.most_common())}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Motion-X++ smplx322 into VRM 1.0 .npz")
    parser.add_argument("--subsets", nargs="+", default=list(DEFAULT_SUBSETS))
    parser.add_argument("--out-dir", type=Path, default=Path("data/motionx_vrm"))
    parser.add_argument("--max-clips", type=int, default=4000)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "mlx", "torch"])
    parser.add_argument(
        "--relabel-dir",
        type=Path,
        default=None,
        help="Run fast metadata-only act_idx relabel on an existing motionx_vrm directory and exit.",
    )
    args = parser.parse_args()
    if args.relabel_dir is not None:
        relabel_motionx_dir(args.relabel_dir)
        return
    prepare_motionx(
        subsets=tuple(args.subsets),
        out_dir=args.out_dir,
        max_clips=args.max_clips,
        local_files_only=args.local_only,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
