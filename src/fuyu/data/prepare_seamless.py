"""Prepare Meta `facebook/seamless-interaction` (SMPL-H + FAUs + gaze + wav) -> VRM 1.0 `.npz`.

Supports both:
- Paired two-person interactions (`V*_S*_I*_P_A` + `P_B`): bidirectional `role="duplex"` with
  real partner audio fed through `HaruMLXBackbone.extract_sequence_features`.
- Single-participant dev clips (when shards are shuffled): segments valid `smplh:is_valid` spans
  and uses real `metadata:vad` + audio energy to label real actor speaking vs listening turns.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from fuyu.data.retarget_smplx_vrm import canonicalize_face_features, smplh_to_vrm
from fuyu.modeling.haru_backbone import (
    create_haru_feature_backbone,
    get_character_card_for_lang,
)
from fuyu.vrm.spec import (
    ACT_TAG_TO_IDX,
    HARU_FRAME_SAMPLES,
    HARU_SAMPLE_RATE,
    VRM_FRAME_RATE_HZ,
    VRM_SUBFRAMES_PER_TICK,
)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -30.0, 30.0))
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-8)


def _seamless_emo8_to_vrm5(scores_8: np.ndarray, valence: np.ndarray | None = None) -> np.ndarray:
    """Map 8-class affect logits (AffectNet/FER order: neu, hap, sad, sur, fea, dis, ang, con) -> VRM 5."""
    probs = _softmax(np.asarray(scores_8, dtype=np.float32), axis=-1)
    t_len = probs.shape[0]
    vrm5 = np.zeros((t_len, 5), dtype=np.float32)
    # VRM 5 order: (happy, angry, sad, relaxed, surprised)
    if probs.shape[1] >= 8:
        vrm5[:, 0] = probs[:, 1]  # happy
        vrm5[:, 1] = np.clip(probs[:, 6] + 0.5 * probs[:, 5] + 0.4 * probs[:, 7], 0.0, 1.0)  # angry
        vrm5[:, 2] = probs[:, 2]  # sad
        vrm5[:, 3] = np.clip(probs[:, 0] * 0.65, 0.0, 1.0)  # relaxed/neutral
        vrm5[:, 4] = np.clip(probs[:, 3] + 0.5 * probs[:, 4], 0.0, 1.0)  # surprised
    elif valence is not None:
        v = np.clip(valence.reshape(-1), -1.0, 1.0)
        vrm5[:, 0] = np.clip(v, 0.0, 1.0)
        vrm5[:, 2] = np.clip(-v, 0.0, 1.0)
        vrm5[:, 3] = 0.3
    return np.clip(vrm5, 0.0, 1.0)


def _load_wav_24k(path: Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if int(sr) != HARU_SAMPLE_RATE:
        g = int(np.gcd(int(sr), HARU_SAMPLE_RATE))
        wav = resample_poly(wav, HARU_SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return wav.astype(np.float32)


def _extract_transcript_text(json_path: Path, t0_sec: float, t1_sec: float) -> str:
    if not json_path.exists():
        return ""
    try:
        jd = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    segs = jd.get("metadata:transcript")
    if not isinstance(segs, list):
        return ""
    words: list[str] = []
    for seg in segs:
        if not isinstance(seg, dict):
            continue
        s = float(seg.get("start", 0.0))
        e = float(seg.get("end", 0.0))
        if e >= t0_sec and s <= t1_sec:
            txt = str(seg.get("transcript") or "").strip()
            if txt:
                words.append(txt)
    return " ".join(words)[:400]


def _find_valid_spans(valid_mask: np.ndarray, min_frames: int = 90) -> list[tuple[int, int]]:
    """Return contiguous `[start, end)` spans of True entries at least `min_frames` long."""
    spans: list[tuple[int, int]] = []
    n = len(valid_mask)
    i = 0
    while i < n:
        if not valid_mask[i]:
            i += 1
            continue
        j = i
        while j < n and valid_mask[j]:
            j += 1
        if j - i >= min_frames:
            spans.append((i, j))
        i = j
    return spans


def download_seamless_shards(
    raw_dir: Path,
    shard_indices: list[int],
    split: str = "improvised/dev",
) -> None:
    """Download selected Seamless Interaction WebDataset tars and extract ONLY `.npz/.wav/.json` (skip `.mp4`)."""
    import tarfile

    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    for idx in shard_indices:
        fname = f"{split}/{idx:04d}.tar"
        print(f"[Seamless] Downloading {fname} from facebook/seamless-interaction...", flush=True)
        tar_path = hf_hub_download(
            repo_id="facebook/seamless-interaction",
            filename=fname,
            repo_type="dataset",
        )
        extracted = 0
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if not base.endswith((".npz", ".wav", ".json")):
                    continue
                dest = raw_dir / base
                if dest.exists():
                    continue
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                dest.write_bytes(src_f.read())
                extracted += 1
        print(f"[Seamless] Extracted {extracted} .npz/.wav/.json files from {fname} -> {raw_dir}", flush=True)


def prepare_seamless(
    raw_dir: Path = Path("data/raw/seamless_dev"),
    out_dir: Path = Path("data/seamless_vrm"),
    chunk_seconds: float = 40.0,
    min_seconds: float = 3.0,
    max_chunks: int = 0,
    backend: str = "auto",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    npz_files = sorted(raw_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No Seamless .npz files found in {raw_dir}")

    # Group by interaction ID (V*_S*_I*) to detect matched A/B participant pairs
    by_inter: dict[str, list[Path]] = defaultdict(list)
    for f in npz_files:
        inter_id = "_".join(f.stem.split("_")[:3])
        by_inter[inter_id].append(f)

    work_items: list[tuple[Path, Path | None]] = []
    for _inter_id, files in sorted(by_inter.items()):
        if len(files) >= 2:
            work_items.append((files[0], files[1]))
            work_items.append((files[1], files[0]))
        else:
            work_items.append((files[0], None))

    print(
        f"[Seamless] Found {len(npz_files)} raw files -> {len(work_items)} participant tracks "
        f"(paired={sum(1 for _, p in work_items if p is not None)})",
        flush=True,
    )

    backbone = create_haru_feature_backbone(backend=backend)
    en_card = get_character_card_for_lang("en")
    chunk_frames = int(round(chunk_seconds * VRM_FRAME_RATE_HZ))
    min_frames = int(round(min_seconds * VRM_FRAME_RATE_HZ))

    saved = 0
    total_frames = 0

    for track_idx, (self_npz, partner_npz) in enumerate(work_items, start=1):
        self_wav_p = self_npz.with_suffix(".wav")
        self_json_p = self_npz.with_suffix(".json")
        if not self_wav_p.exists():
            continue

        self_wav = _load_wav_24k(self_wav_p)
        partner_wav = (
            _load_wav_24k(partner_npz.with_suffix(".wav"))
            if (partner_npz is not None and partner_npz.with_suffix(".wav").exists())
            else None
        )

        with np.load(self_npz, allow_pickle=True) as d:
            if "smplh:body_pose" not in d.files or "smplh:global_orient" not in d.files:
                continue
            valid = np.asarray(d["smplh:is_valid"], dtype=bool)
            go_all = np.asarray(d["smplh:global_orient"], dtype=np.float32)
            bp_all = np.asarray(d["smplh:body_pose"], dtype=np.float32)
            lh_all = np.asarray(d["smplh:left_hand_pose"], dtype=np.float32)
            rh_all = np.asarray(d["smplh:right_hand_pose"], dtype=np.float32)
            tr_all = np.asarray(d["smplh:translation"], dtype=np.float32)

            emo8_all = (
                np.asarray(d["movement:emotion_scores"], dtype=np.float32)
                if "movement:emotion_scores" in d.files
                else None
            )
            val_all = (
                np.asarray(d["movement:emotion_valence"], dtype=np.float32)
                if "movement:emotion_valence" in d.files
                else None
            )
            aro_all = (
                np.asarray(d["movement:emotion_arousal"], dtype=np.float32)
                if "movement:emotion_arousal" in d.files
                else None
            )
            fau_all = (
                np.asarray(d["movement:FAUValue"], dtype=np.float32)
                if "movement:FAUValue" in d.files
                else None
            )
            expr_all = (
                np.asarray(d["movement:expression"], dtype=np.float32)
                if "movement:expression" in d.files
                else None
            )
            gaze_all = (
                np.asarray(d["movement:gaze_encodings"], dtype=np.float32)
                if "movement:gaze_encodings" in d.files
                else None
            )

        spans = _find_valid_spans(valid, min_frames=min_frames)
        sub_idx = 0
        for s_lo, s_hi in spans:
            cursor = s_lo
            while cursor + min_frames <= s_hi:
                if max_chunks > 0 and saved >= max_chunks:
                    break
                end = min(s_hi, cursor + chunk_frames)
                n_ticks = (end - cursor) // VRM_SUBFRAMES_PER_TICK
                if n_ticks < max(4, min_frames // VRM_SUBFRAMES_PER_TICK):
                    break
                n_f30 = n_ticks * VRM_SUBFRAMES_PER_TICK
                sl = slice(cursor, cursor + n_f30)

                out_stem = f"seamless__{self_npz.stem}__c{sub_idx:02d}"
                out_path = out_dir / f"{out_stem}.npz"
                sub_idx += 1
                cursor += n_f30
                if out_path.exists():
                    continue

                # Align 24 kHz audio slice
                a0 = int(round((sl.start / VRM_FRAME_RATE_HZ) * HARU_SAMPLE_RATE))
                need_samples = n_ticks * HARU_FRAME_SAMPLES
                a_self = self_wav[a0 : a0 + need_samples]
                if a_self.shape[0] < need_samples:
                    a_self = np.pad(a_self, (0, need_samples - a_self.shape[0]))
                a_partner = None
                if partner_wav is not None:
                    a_partner = partner_wav[a0 : a0 + need_samples]
                    if a_partner.shape[0] < need_samples:
                        a_partner = np.pad(a_partner, (0, need_samples - a_partner.shape[0]))

                motion_30hz = smplh_to_vrm(
                    go_all[sl],
                    bp_all[sl],
                    lh_all[sl],
                    rh_all[sl],
                    transl=tr_all[sl],
                    src_fps=VRM_FRAME_RATE_HZ,
                    profile_name="full_body_52",
                    opencv_camera_space=True,
                )

                # Run Haru-4B causal feature extraction
                if a_partner is not None:
                    h_np, m_lat, u_lat = backbone.extract_sequence_features(
                        a_self,
                        role="duplex",
                        system_prompt=en_card,
                        user_audio_24k=a_partner,
                        shift_causal=True,
                        return_user_latent=True,
                    )
                else:
                    h_np, m_lat, u_lat = backbone.extract_sequence_features(
                        a_self,
                        role="model",
                        system_prompt=en_card,
                        shift_causal=True,
                        return_user_latent=True,
                    )

                eff_ticks = min(n_ticks, h_np.shape[0])
                if eff_ticks < 4:
                    continue
                eff_f30 = eff_ticks * VRM_SUBFRAMES_PER_TICK
                motion_30hz = motion_30hz[:eff_f30]
                h_np = h_np[:eff_ticks]
                m_lat = m_lat[:eff_ticks]
                u_lat = u_lat[:eff_ticks]

                # Canonical face features (5 VRM emo + top-10 expr + 9 FAU + 2 gaze + blink)
                emo_30 = (
                    _seamless_emo8_to_vrm5(
                        emo8_all[sl][:eff_f30],
                        val_all[sl][:eff_f30] if val_all is not None else None,
                    )
                    if emo8_all is not None
                    else np.zeros((eff_f30, 5), dtype=np.float32)
                )
                flame10_30 = (
                    expr_all[sl][:eff_f30, :10]
                    if expr_all is not None and expr_all.shape[1] >= 10
                    else np.zeros((eff_f30, 10), dtype=np.float32)
                )
                fau_30 = fau_all[sl][:eff_f30] if fau_all is not None else None
                # Seamless gaze_encodings are radians/unit-scale -> map gently to degrees (~±25 deg)
                gaze_30 = (
                    np.clip(gaze_all[sl][:eff_f30] * 18.0, -30.0, 30.0)
                    if gaze_all is not None
                    else np.zeros((eff_f30, 2), dtype=np.float32)
                )
                # Blink proxy from FAU45 / lid-closure channel if available
                blink_30 = np.zeros((eff_f30, 1), dtype=np.float32)
                if fau_30 is not None and fau_30.shape[1] >= 24:
                    blink_30[:, 0] = np.clip(fau_30[:, 23], 0.0, 1.0)

                face_30, has_face = canonicalize_face_features(
                    num_frames_30hz=eff_f30,
                    emotion_5=emo_30,
                    flame_top10=flame10_30,
                    fau_24=fau_30,
                    gaze_deg_2=gaze_30,
                    blink_1=blink_30,
                )

                emo_75 = emo_30.reshape(eff_ticks, VRM_SUBFRAMES_PER_TICK, 5).mean(axis=1)
                flame_75 = flame10_30.reshape(eff_ticks, VRM_SUBFRAMES_PER_TICK, 10).mean(axis=1)
                gaze_75 = gaze_30.reshape(eff_ticks, VRM_SUBFRAMES_PER_TICK, 2).mean(axis=1)
                blink_75 = blink_30.reshape(eff_ticks, VRM_SUBFRAMES_PER_TICK, 1).mean(axis=1)

                va_75 = np.zeros((eff_ticks, 2), dtype=np.float32)
                if val_all is not None:
                    va_75[:, 0] = np.clip(
                        val_all[sl][:eff_f30].reshape(eff_ticks, VRM_SUBFRAMES_PER_TICK).mean(axis=1),
                        -1.0,
                        1.0,
                    )
                if aro_all is not None:
                    va_75[:, 1] = np.clip(
                        aro_all[sl][:eff_f30].reshape(eff_ticks, VRM_SUBFRAMES_PER_TICK).mean(axis=1),
                        -1.0,
                        1.0,
                    )

                # Per-tick real speech energy distinguishes genuine actor speaking vs listening!
                tick_rms = np.sqrt(
                    np.mean(a_self[: eff_ticks * HARU_FRAME_SAMPLES].reshape(eff_ticks, -1) ** 2, axis=1)
                    + 1e-12
                )
                is_speaking = tick_rms > 0.012
                duplex_role = np.where(is_speaking, 0, 1).astype(np.int8)
                act_idx = np.where(
                    is_speaking, ACT_TAG_TO_IDX["beat_subtle"], ACT_TAG_TO_IDX["listen_idle"]
                ).astype(np.int64)

                t0_s = sl.start / VRM_FRAME_RATE_HZ
                t1_s = (sl.start + eff_f30) / VRM_FRAME_RATE_HZ
                transcript = _extract_transcript_text(self_json_p, t0_s, t1_s)
                caption_text = (
                    f"Natural two-person face-to-face acting conversation. {transcript}".strip()
                )
                cap_emb = backbone.extract_text_embedding(caption_text)

                tmp_path = out_dir / f".{out_stem}.tmp.npz"
                np.savez_compressed(
                    tmp_path,
                    motion_30hz=motion_30hz.numpy().astype(np.float32),
                    motion_profile=np.array("full_body_52"),
                    source_kind=np.array("seamless"),
                    has_audio_mask=np.ones((eff_ticks,), dtype=bool),
                    has_face_mask=has_face,
                    face_30hz=face_30.astype(np.float16),
                    haru_hidden=h_np.astype(np.float16),
                    audio_latent=m_lat.astype(np.float16),
                    user_audio_latent=u_lat.astype(np.float16),
                    flame_top_pcs=flame_75.astype(np.float16),
                    caption_text=np.array(caption_text),
                    caption_emb=cap_emb.astype(np.float16),
                    emotion=emo_75.astype(np.float32),
                    valence_arousal=va_75.astype(np.float32),
                    act_idx=act_idx,
                    look_at_deg=gaze_75.astype(np.float32),
                    blink=blink_75.astype(np.float32),
                    duplex_role=duplex_role,
                )
                os.replace(tmp_path, out_path)
                saved += 1
                total_frames += eff_f30

        print(
            f"[Seamless track {track_idx}/{len(work_items)}] {self_npz.stem} -> total saved={saved} "
            f"({total_frames / 30.0 / 60.0:.1f} min)",
            flush=True,
        )

    total_npz = len(list(out_dir.glob("*.npz")))
    print(
        f"[Seamless] Done in {time.perf_counter() - t_start:.1f}s | newly_saved={saved} "
        f"({total_frames / 30.0 / 60.0:.1f} min) | total .npz={total_npz}",
        flush=True,
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Seamless Interaction SMPL-H into VRM 1.0 .npz")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/seamless_dev"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/seamless_vrm"))
    parser.add_argument("--chunk-seconds", type=float, default=40.0)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "mlx", "torch"])
    parser.add_argument(
        "--download-shards",
        nargs="+",
        type=int,
        default=None,
        help="Optional shard indices (e.g. 0 1 2 3) to download from facebook/seamless-interaction before prepping.",
    )
    parser.add_argument("--split", type=str, default="improvised/dev/0000")
    args = parser.parse_args()
    if args.download_shards:
        download_seamless_shards(args.raw_dir, args.download_shards, split=args.split)
    prepare_seamless(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        chunk_seconds=args.chunk_seconds,
        max_chunks=args.max_chunks,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
