"""Fast, Resumable, Cache-Once BEAT2 Mocap + Causal `Haru-4B` (MLX) Full-Duplex Data Pipeline.

Key upgrades for scaling up to the full 4-language BEAT2 corpus (`2,048` clips):
1. **Cache-once `full_body_52` storage**: stores all 52 VRM 1.0 bones + unclamped median-centered
   yaw-aligned hips + real FK foot contacts once; `DuplexActingDataset` slices `upper_body_22`
   on the fly.
2. **Raw component channels**: saves `user_audio_latent`, `ser_emotion`, `text_emotion`,
   `script_emotion`, `flame_top_pcs`, and `text_tokens` separately alongside fused `emotion` so
   emotion fusion can be adjusted later without re-running `Haru-4B` or Wav2Vec2.
3. **Emotion-stratified selection & language-matched character cards**: balances across BEAT2's
   acted emotion IDs (`65–118`) and conversational clips, using official EN/JA/ZH/ES Haru cards.
4. **Parallel HF prefetch + batched SER/Text inference + atomic crash-safe skip-on-resume**:
   re-running without `--overwrite` skips already-completed speaking and duplex clips in seconds.
"""

from __future__ import annotations

import argparse
import time
import zlib
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

from fuyu.acting.semantic_engine import _DISCOURSE_RULES, RealSemanticEmotionEngine, _compute_va
from fuyu.data.dataset import (
    extract_speaker_id,
    resolve_split_mode,
    select_val_keys,
)
from fuyu.data.retarget_smplx_vrm import retarget_smplx_to_vrm_motion
from fuyu.data.textgrid import (
    WordSpan,
    align_words_to_haru_tokens,
    parse_textgrid,
    windowed_transcript,
)
from fuyu.modeling.haru_backbone import (
    create_haru_feature_backbone,
    get_character_card_for_lang,
)
from fuyu.vrm.kinematics import (
    pack_motion_vector,
    quat_to_rot6d,
    rot6d_to_matrix,
    rot6d_to_quat,
    unpack_motion_vector,
)
from fuyu.vrm.spec import (
    ACT_TAG_TO_IDX,
    EMOTION_PRESETS,
    HARU_FRAME_RATE_HZ,
    HARU_FRAME_SAMPLES,
    HARU_SAMPLE_RATE,
    VRM_FRAME_RATE_HZ,
    VRM_SUBFRAMES_PER_TICK,
    VRM_TPOSE_OFFSETS,
    get_vrm_profile,
)
from fuyu.vrm.vrma_io import VRMAnimationData, save_vrma

BEAT2_REPO = "haiyangliu0/BEAT2"

_SUBSET_SHORT_TAG = {
    "beat_english_v2.0.0": "en",
    "beat_japanese_v2.0.0": "ja",
    "beat_chinese_v2.0.0": "zh",
    "beat_spanish_v2.0.0": "es",
}

_CJK_SUBSETS = frozenset({"beat_japanese_v2.0.0", "beat_chinese_v2.0.0"})


@dataclass
class _DownloadedClipFiles:
    subset: str
    stem: str
    base_id: str
    npz_local: Path
    wav_local: Path
    sem_local: Path | None
    tg_local: Path | None


def beat2_script_emotion_prior(stem: str) -> tuple[str, np.ndarray]:
    """Map verified BEAT2 clip naming `{spk}_{name}_{rec_type}_{start}_{end}` to emotion bucket & prior.

    VRM preset order: `(happy, angry, sad, relaxed, surprised)`.
    """
    parts = stem.split("_")
    rec_type = int(parts[2]) if len(parts) >= 5 and parts[2].isdigit() else 0
    script_id = int(parts[3]) if len(parts) >= 5 and parts[3].isdigit() else 0

    # Odd recording types (1=EN, 3=ZH, 5=ES, 7=JA) are spontaneous conversational clips
    if rec_type % 2 == 1:
        return "conversation", np.array([0.08, 0.0, 0.0, 0.35, 0.0], dtype=np.float32)

    if 65 <= script_id <= 72:
        return "happy", np.array([0.75, 0.0, 0.0, 0.10, 0.05], dtype=np.float32)
    if 73 <= script_id <= 80:
        return "angry", np.array([0.0, 0.75, 0.0, 0.0, 0.05], dtype=np.float32)
    if 81 <= script_id <= 86:
        return "sad", np.array([0.0, 0.0, 0.75, 0.05, 0.0], dtype=np.float32)
    if 87 <= script_id <= 94:
        return "contempt", np.array([0.0, 0.45, 0.10, 0.05, 0.0], dtype=np.float32)
    if 95 <= script_id <= 102:
        return "surprised", np.array([0.10, 0.0, 0.0, 0.0, 0.75], dtype=np.float32)
    if 103 <= script_id <= 110:
        return "fear", np.array([0.0, 0.05, 0.25, 0.0, 0.55], dtype=np.float32)
    if 111 <= script_id <= 118:
        return "disgust", np.array([0.0, 0.55, 0.10, 0.0, 0.05], dtype=np.float32)
    return "neutral", np.array([0.05, 0.0, 0.0, 0.40, 0.0], dtype=np.float32)


def select_stratified_stems(candidate_stems: list[str], max_clips: int) -> list[str]:
    """Select `max_clips` stems round-robin across BEAT2 emotion buckets with speaker diversity."""
    if max_clips >= len(candidate_stems):
        return list(candidate_stems)

    bucket_order = [
        "happy",
        "angry",
        "sad",
        "surprised",
        "conversation",
        "fear",
        "disgust",
        "contempt",
        "neutral",
    ]
    buckets: dict[str, list[str]] = defaultdict(list)
    for stem in candidate_stems:
        bname, _ = beat2_script_emotion_prior(stem)
        buckets[bname].append(stem)

    # Interleave speakers inside each bucket so every emotion spans diverse speakers
    interleaved: dict[str, list[str]] = {}
    for bname, stems in buckets.items():
        by_spk: dict[str, list[str]] = defaultdict(list)
        for s in stems:
            by_spk[extract_speaker_id(s)].append(s)
        spk_lists = [by_spk[k] for k in sorted(by_spk.keys())]
        merged: list[str] = []
        idx = 0
        while True:
            added = False
            for sl in spk_lists:
                if idx < len(sl):
                    merged.append(sl[idx])
                    added = True
            if not added:
                break
            idx += 1
        interleaved[bname] = merged

    selected: list[str] = []
    cursors = {b: 0 for b in bucket_order}
    while len(selected) < max_clips:
        progressed = False
        for b in bucket_order:
            pool = interleaved.get(b, [])
            c = cursors[b]
            if c < len(pool):
                selected.append(pool[c])
                cursors[b] = c + 1
                progressed = True
                if len(selected) >= max_clips:
                    break
        if not progressed:
            break
    return selected


def _atomic_savez(out_path: Path, **arrays: np.ndarray) -> None:
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.npz")
    np.savez(tmp_path, **arrays)
    tmp_path.replace(out_path)


def _load_wav_24k(wav_path: Path) -> np.ndarray:
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if int(sr) != HARU_SAMPLE_RATE:
        return resample_poly(wav, HARU_SAMPLE_RATE, int(sr)).astype(np.float32)
    return wav.astype(np.float32)


def parse_beat2_sem_file(sem_path: Path | None, num_ticks: int) -> np.ndarray:
    """Convert BEAT2 `sem/*.txt` timestamped semantic gesture spans -> 7.5 Hz `act_idx` `(T_7.5,)`."""
    act_ids = np.full((num_ticks,), ACT_TAG_TO_IDX["beat_subtle"], dtype=np.int64)
    if sem_path is None or not sem_path.exists():
        return act_ids

    for line in sem_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 4:
            continue
        label = parts[0].lower()
        try:
            start_s = float(parts[1])
            end_s = float(parts[2])
        except ValueError:
            continue
        keyword = parts[5].lower() if len(parts) > 5 else ""

        if "deictic" in label:
            tag = "point_self" if keyword in ("i", "me", "my", "myself") else "point_forward"
        elif "iconic" in label:
            tag = "open_palms_explain"
        elif "metaphoric" in label:
            if any(w in keyword for w in ("no", "not", "never", "stop")):
                tag = "shake_head_no"
            elif any(w in keyword for w in ("maybe", "unsure", "wonder", "know")):
                tag = "shrug"
            elif any(w in keyword for w in ("yes", "right", "agree", "sure")):
                tag = "nod_emphatic"
            else:
                tag = "beat_emphatic"
        else:
            tag = "beat_subtle"

        s_idx = max(0, int(round(start_s * HARU_FRAME_RATE_HZ)))
        e_idx = min(num_ticks, int(round(end_s * HARU_FRAME_RATE_HZ)))
        if e_idx > s_idx:
            act_ids[s_idx:e_idx] = ACT_TAG_TO_IDX[tag]

    return act_ids


def label_speaking_acts(
    sem_path: Path | None,
    words: list[WordSpan],
    wav_24k: np.ndarray,
    num_ticks: int,
    emo_75: np.ndarray,
    is_cjk: bool = False,
) -> np.ndarray:
    """Fuse human `sem/*.txt`, TextGrid multilingual discourse cues, and audio energy into `act_idx`."""
    act_ids = parse_beat2_sem_file(sem_path, num_ticks)
    beat_subtle_idx = ACT_TAG_TO_IDX["beat_subtle"]

    if words:
        joiner = "" if is_cjk else " "
        n_words = len(words)
        for i in range(n_words):
            phrase_words = words[i : min(n_words, i + 4)]
            phrase_text = joiner.join(w.word for w in phrase_words)
            matched_tag: str | None = None
            for tag, pattern in _DISCOURSE_RULES:
                if pattern.search(phrase_text):
                    matched_tag = tag
                    break
            if matched_tag is None:
                continue
            s_idx = max(0, int(round(phrase_words[0].start_s * HARU_FRAME_RATE_HZ)))
            e_idx = min(
                num_ticks, max(s_idx + 2, int(round(phrase_words[-1].end_s * HARU_FRAME_RATE_HZ)))
            )
            for t in range(s_idx, e_idx):
                if act_ids[t] == beat_subtle_idx:
                    act_ids[t] = ACT_TAG_TO_IDX[matched_tag]

    tick_audio = wav_24k[: num_ticks * HARU_FRAME_SAMPLES].reshape(num_ticks, HARU_FRAME_SAMPLES)
    tick_rms = np.sqrt(np.mean(tick_audio**2, axis=1) + 1e-12)
    active_rms = tick_rms[tick_rms > 0.008]
    high_thresh = float(np.percentile(active_rms, 78)) if active_rms.size > 8 else 0.08

    silent_run = 0
    for t in range(num_ticks):
        if tick_rms[t] < 0.006:
            silent_run += 1
            if silent_run >= 4 and act_ids[t] == beat_subtle_idx:
                act_ids[t] = ACT_TAG_TO_IDX["listen_idle"]
        else:
            silent_run = 0
            if act_ids[t] == beat_subtle_idx:
                if emo_75[t, 4] > 0.45:
                    act_ids[t] = ACT_TAG_TO_IDX["react_surprised"]
                elif tick_rms[t] > high_thresh:
                    act_ids[t] = ACT_TAG_TO_IDX["beat_emphatic"]

    return act_ids


def compute_windowed_audio_emotions(
    engine: RealSemanticEmotionEngine,
    audio_24k: np.ndarray,
    num_ticks: int,
    window_sec: float = 1.6,
    stride_ticks: int = 6,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched pretrained Wav2Vec2 SER over sliding windows -> 7.5 Hz `(T, 5)` + `(T, 2)` VA."""
    emo_arr = np.zeros((num_ticks, len(EMOTION_PRESETS)), dtype=np.float32)
    va_arr = np.zeros((num_ticks, 2), dtype=np.float32)

    half_win = int(0.5 * window_sec * HARU_SAMPLE_RATE)
    anchors: list[int] = list(range(0, num_ticks, stride_ticks))
    if anchors and anchors[-1] != num_ticks - 1:
        anchors.append(num_ticks - 1)

    windows = []
    for tick in anchors:
        center = tick * HARU_FRAME_SAMPLES
        lo = max(0, center - half_win)
        hi = min(audio_24k.shape[0], center + half_win)
        windows.append(audio_24k[lo:hi])

    anchor_y = engine.predict_audio_emotions_batch(
        windows, sample_rate=HARU_SAMPLE_RATE, batch_size=batch_size
    )
    anchor_x = np.array(anchors, dtype=np.float32)
    all_x = np.arange(num_ticks, dtype=np.float32)
    for c in range(len(EMOTION_PRESETS)):
        emo_arr[:, c] = np.interp(all_x, anchor_x, anchor_y[:, c])

    for t in range(num_ticks):
        d = {name: float(emo_arr[t, i]) for i, name in enumerate(EMOTION_PRESETS)}
        va_arr[t, 0], va_arr[t, 1] = _compute_va(d)

    return emo_arr, va_arr


def compute_windowed_text_emotions(
    engine: RealSemanticEmotionEngine,
    words: list[WordSpan],
    num_ticks: int,
    half_win_s: float = 1.8,
    stride_ticks: int = 6,
    is_cjk: bool = False,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched, deduplicated multilingual text emotion classifier over `.TextGrid` windows."""
    emo_arr = np.zeros((num_ticks, len(EMOTION_PRESETS)), dtype=np.float32)
    has_text = np.zeros((num_ticks,), dtype=np.float32)
    if not words or engine.text_model is None:
        return emo_arr, has_text

    joiner = "" if is_cjk else " "
    anchors: list[int] = list(range(0, num_ticks, stride_ticks))
    if anchors and anchors[-1] != num_ticks - 1:
        anchors.append(num_ticks - 1)

    anchor_texts = [
        windowed_transcript(words, center_s=tick / HARU_FRAME_RATE_HZ, half_win_s=half_win_s, joiner=joiner)
        for tick in anchors
    ]
    anchor_has = np.array([1.0 if txt else 0.0 for txt in anchor_texts], dtype=np.float32)
    anchor_y = engine.predict_text_emotions_batch(anchor_texts, batch_size=batch_size)

    anchor_x = np.array(anchors, dtype=np.float32)
    all_x = np.arange(num_ticks, dtype=np.float32)
    for c in range(len(EMOTION_PRESETS)):
        emo_arr[:, c] = np.interp(all_x, anchor_x, anchor_y[:, c])
    has_text = (np.interp(all_x, anchor_x, anchor_has) > 0.35).astype(np.float32)
    return emo_arr, has_text


def derive_head_gaze_and_blinks(
    motion_30hz: torch.Tensor,
    profile_name: str,
    seed_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive natural 7.5 Hz eye gaze (`look_at_deg`) from head motion & varied blink pulses."""
    profile = get_vrm_profile(profile_name)
    num_ticks = motion_30hz.shape[0] // VRM_SUBFRAMES_PER_TICK
    rot6d, _, _ = unpack_motion_vector(motion_30hz, profile)
    head_idx = profile.bone_index("head")
    neck_idx = profile.bone_index("neck")

    mats_h = rot6d_to_matrix(rot6d[:, head_idx])
    mats_n = rot6d_to_matrix(rot6d[:, neck_idx])
    mats = torch.matmul(mats_n, mats_h)
    fwd = mats[:, :, 2].cpu().numpy()

    yaw_30 = np.degrees(np.arctan2(fwd[:, 0], np.clip(fwd[:, 2], 1e-4, None)))
    pitch_30 = np.degrees(np.arcsin(np.clip(-fwd[:, 1], -0.999, 0.999)))

    yaw_75 = yaw_30.reshape(num_ticks, VRM_SUBFRAMES_PER_TICK).mean(axis=1)
    pitch_75 = pitch_30.reshape(num_ticks, VRM_SUBFRAMES_PER_TICK).mean(axis=1)

    yaw_vel = np.diff(yaw_75, prepend=yaw_75[:1])
    pitch_vel = np.diff(pitch_75, prepend=pitch_75[:1])
    gaze_yaw = np.clip(0.35 * yaw_75 + 0.8 * yaw_vel, -20.0, 20.0)
    gaze_pitch = np.clip(0.30 * pitch_75 + 0.6 * pitch_vel, -12.0, 12.0)
    look_at_deg = np.stack((gaze_yaw, gaze_pitch), axis=-1).astype(np.float32)

    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    blink = np.zeros((num_ticks, 1), dtype=np.float32)
    cursor = int(rng.integers(10, 24))
    while cursor < num_ticks:
        blink[cursor, 0] = 1.0
        cursor += int(rng.integers(20, 38))
    return look_at_deg, blink


def _extract_quiet_motion_segment(
    motion_30hz: torch.Tensor,
    profile_name: str,
    target_ticks: int,
) -> tuple[torch.Tensor, np.ndarray]:
    """Select the lowest-energy contiguous real human mocap window for active listening."""
    profile = get_vrm_profile(profile_name)
    total_ticks = motion_30hz.shape[0] // VRM_SUBFRAMES_PER_TICK
    rot6d, _, _ = unpack_motion_vector(motion_30hz, profile)

    arm_bones = [
        profile.bone_index(b)
        for b in ("leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand")
        if b in profile.bones
    ]
    arm_r6 = rot6d[:, arm_bones, :]
    vel_30 = torch.linalg.norm(arm_r6[1:] - arm_r6[:-1], dim=-1).mean(dim=-1)
    vel_30 = torch.cat((vel_30[:1], vel_30), dim=0)
    vel_75 = vel_30.reshape(total_ticks, VRM_SUBFRAMES_PER_TICK).mean(dim=1).cpu().numpy()

    win_ticks = min(target_ticks, total_ticks)
    if total_ticks > win_ticks:
        kernel = np.ones(win_ticks, dtype=np.float32) / float(win_ticks)
        window_energy = np.convolve(vel_75, kernel, mode="valid")
        best_start = int(np.argmin(window_energy))
    else:
        best_start = 0

    seg = motion_30hz[
        best_start * VRM_SUBFRAMES_PER_TICK : (best_start + win_ticks) * VRM_SUBFRAMES_PER_TICK
    ]
    if win_ticks < target_ticks:
        need_frames = target_ticks * VRM_SUBFRAMES_PER_TICK
        pieces = [seg]
        rev = True
        while sum(p.shape[0] for p in pieces) < need_frames:
            pieces.append(torch.flip(seg, dims=(0,)) if rev else seg)
            rev = not rev
        seg = torch.cat(pieces, dim=0)[:need_frames]

    seg_r6, _, _ = unpack_motion_vector(seg, profile)
    head_mats = rot6d_to_matrix(seg_r6[:, profile.bone_index("head")])
    head_pitch_30 = -head_mats[:, 1, 2].cpu().numpy()
    head_pitch_75 = head_pitch_30.reshape(target_ticks, VRM_SUBFRAMES_PER_TICK).mean(axis=1)
    pitch_speed = np.abs(np.diff(head_pitch_75, prepend=head_pitch_75[:1]))
    nod_thresh = max(0.035, float(np.percentile(pitch_speed, 88)))
    nod_mask = pitch_speed > nod_thresh
    return seg.clone(), nod_mask


def _blend_motion_transition(
    motion_a: torch.Tensor,
    motion_b: torch.Tensor,
    profile_name: str,
) -> torch.Tensor:
    """Smooth cubic ease-in-out geodesic (quaternion SLERP + linear hips) blend between equal-length segments."""
    profile = get_vrm_profile(profile_name)
    n_frames = motion_a.shape[0]
    r6_a, hips_a, fc_a = unpack_motion_vector(motion_a, profile)
    r6_b, hips_b, fc_b = unpack_motion_vector(motion_b, profile)

    qa = rot6d_to_quat(r6_a)
    qb = rot6d_to_quat(r6_b)
    dots = (qa * qb).sum(dim=-1, keepdim=True)
    qb = torch.where(dots < 0.0, -qb, qb)
    dots = dots.abs().clamp(0.0, 1.0)

    u = torch.linspace(0.0, 1.0, n_frames, device=motion_a.device, dtype=motion_a.dtype)
    alpha = (u * u * (3.0 - 2.0 * u)).view(n_frames, 1, 1)

    theta = torch.acos(dots.clamp(max=0.9999))
    sin_t = torch.sin(theta)
    use_lerp = sin_t < 1e-4
    s0 = torch.where(use_lerp, 1.0 - alpha, torch.sin((1.0 - alpha) * theta) / sin_t.clamp(min=1e-4))
    s1 = torch.where(use_lerp, alpha, torch.sin(alpha * theta) / sin_t.clamp(min=1e-4))
    q_blend = s0 * qa + s1 * qb
    q_blend = q_blend / torch.linalg.norm(q_blend, dim=-1, keepdim=True).clamp(min=1e-8)
    r6_blend = quat_to_rot6d(q_blend)

    alpha_vec = alpha.squeeze(-1)
    hips_blend = (
        (1.0 - alpha_vec) * hips_a + alpha_vec * hips_b
        if hips_a is not None and hips_b is not None
        else None
    )
    fc_blend = (
        (1.0 - alpha_vec) * fc_a + alpha_vec * fc_b
        if fc_a is not None and fc_b is not None
        else None
    )
    return pack_motion_vector(r6_blend, profile, hips_pos=hips_blend, foot_contact=fc_blend)


def _empathetic_listening_emotions(user_ser_emo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_ticks = user_ser_emo.shape[0]
    emo = np.zeros_like(user_ser_emo, dtype=np.float32)
    emo[:, 0] = np.clip(0.75 * user_ser_emo[:, 0], 0.0, 1.0)
    emo[:, 1] = np.clip(0.25 * user_ser_emo[:, 1], 0.0, 1.0)
    emo[:, 2] = np.clip(0.65 * user_ser_emo[:, 2], 0.0, 1.0)
    emo[:, 3] = np.clip(np.maximum(0.25, user_ser_emo[:, 3]), 0.0, 1.0)
    emo[:, 4] = np.clip(0.80 * user_ser_emo[:, 4], 0.0, 1.0)

    va = np.zeros((num_ticks, 2), dtype=np.float32)
    for t in range(num_ticks):
        d = {k: float(emo[t, c]) for c, k in enumerate(EMOTION_PRESETS)}
        va[t, 0], va[t, 1] = _compute_va(d)
    return emo, va


def _label_listening_acts(emo: np.ndarray, va: np.ndarray, nod_mask: np.ndarray) -> np.ndarray:
    num_ticks = emo.shape[0]
    acts = np.full((num_ticks,), ACT_TAG_TO_IDX["listen_idle"], dtype=np.int64)
    for t in range(num_ticks):
        if emo[t, 4] > 0.42:
            acts[t] = ACT_TAG_TO_IDX["react_surprised"]
        elif nod_mask[t]:
            acts[t] = ACT_TAG_TO_IDX["nod_backchannel"]
        elif va[t, 1] > 0.30:
            acts[t] = ACT_TAG_TO_IDX["lean_in"]
    return acts


def export_motion_tensor_to_vrma(
    motion_30hz: torch.Tensor,
    emotions_75hz: np.ndarray,
    profile_name: str,
    out_path: Path,
    max_frames: int = 450,
) -> Path:
    """Export a retargeted BEAT2 VRM motion tensor directly to a `.vrma` file for visual QA."""
    profile = get_vrm_profile(profile_name)
    m = motion_30hz[:max_frames]
    num_frames = int(m.shape[0])
    rot6d, hips_delta, _ = unpack_motion_vector(m, profile)
    quats = rot6d_to_quat(rot6d).cpu().numpy()

    bone_rotations = {bone: quats[:, i, :] for i, bone in enumerate(profile.bones)}
    hips_base = np.array(VRM_TPOSE_OFFSETS["hips"], dtype=np.float32)
    hips_trans = (
        hips_base + hips_delta.cpu().numpy()
        if hips_delta is not None
        else np.tile(hips_base, (num_frames, 1))
    )

    emo_30 = np.repeat(emotions_75hz, VRM_SUBFRAMES_PER_TICK, axis=0)[:num_frames]
    expr_dict = {name: emo_30[:, i].astype(np.float32) for i, name in enumerate(EMOTION_PRESETS)}

    anim = VRMAnimationData(
        fps=VRM_FRAME_RATE_HZ,
        profile_name=profile_name,
        timestamps=np.arange(num_frames, dtype=np.float32) / VRM_FRAME_RATE_HZ,
        bone_rotations=bone_rotations,
        hips_translations=hips_trans.astype(np.float32),
        expressions=expr_dict,
    )
    return save_vrma(anim, out_path)


def _hf_download_retry(filename: str, max_retries: int = 3) -> Path:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return Path(hf_hub_download(BEAT2_REPO, filename, repo_type="dataset"))
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(2.0 ** (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _download_clip_files(
    subset: str,
    stem: str,
    base_id: str,
    file_set: set[str],
) -> _DownloadedClipFiles:
    npz_local = _hf_download_retry(f"{subset}/smplxflame_30/{stem}.npz")
    wav_local = _hf_download_retry(f"{subset}/wave16k/{stem}.wav")
    sem_local: Path | None = None
    if f"{subset}/sem/{stem}.txt" in file_set:
        sem_local = _hf_download_retry(f"{subset}/sem/{stem}.txt")
    tg_local: Path | None = None
    for tg_ext in (".TextGrid", ".textgrid"):
        tg_rel = f"{subset}/textgrid/{stem}{tg_ext}"
        if tg_rel in file_set:
            tg_local = _hf_download_retry(tg_rel)
            break
    return _DownloadedClipFiles(
        subset=subset,
        stem=stem,
        base_id=base_id,
        npz_local=npz_local,
        wav_local=wav_local,
        sem_local=sem_local,
        tg_local=tg_local,
    )


def prepare_beat2_dataset(
    out_dir: Path = Path("data/beat2_vrm"),
    subsets: list[str] | None = None,
    max_clips_per_subset: list[int] | None = None,
    storage_profile: str = "full_body_52",
    haru_repo: str = "higurashi-ai/Haru-4B",
    extract_haru_features: bool = True,
    extract_ser_emotions: bool = True,
    include_duplex: bool = True,
    duplex_ratio: float = 0.5,
    val_ratio: float = 0.15,
    split_mode: str = "auto",
    split_seed: int = 42,
    prefetch_workers: int = 6,
    overwrite: bool = False,
    backend: str = "auto",
) -> list[Path]:
    """Download real BEAT2 human mocap clips & build fast, resumable `Haru-4B` + VRM `.npz` files."""
    t_wall_start = time.perf_counter()
    if subsets is None:
        subsets = ["beat_english_v2.0.0"]
    if max_clips_per_subset is None:
        max_clips_per_subset = [12] * len(subsets)
    elif len(max_clips_per_subset) == 1 and len(subsets) > 1:
        max_clips_per_subset = max_clips_per_subset * len(subsets)
    elif len(max_clips_per_subset) != len(subsets):
        raise ValueError("max_clips_per_subset must have length 1 or match subsets length.")

    out_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for old_npz in out_dir.glob("*.npz"):
            old_npz.unlink()

    api = HfApi()
    all_files = api.list_repo_files(BEAT2_REPO, repo_type="dataset")
    file_set = set(all_files)

    # 1. Select emotion-stratified stems across all requested subsets
    selected_items: list[tuple[str, str, str]] = []  # (subset, stem, base_id)
    for subset, max_clips in zip(subsets, max_clips_per_subset, strict=True):
        npz_prefix = f"{subset}/smplxflame_30/"
        wav_prefix = f"{subset}/wave16k/"
        candidate_stems: list[str] = []
        for f in sorted(all_files):
            if f.startswith(npz_prefix) and f.endswith(".npz"):
                stem = Path(f).stem
                if f"{wav_prefix}{stem}.wav" in file_set:
                    candidate_stems.append(stem)

        picked = select_stratified_stems(candidate_stems, max_clips)
        lang_tag = _SUBSET_SHORT_TAG.get(subset, subset[:2])
        selected_items.extend((subset, stem, f"{lang_tag}__{stem}") for stem in picked)
        print(f"Selected {len(picked)}/{len(candidate_stems)} stratified clips from {BEAT2_REPO}/{subset}")

    # Determine which speaking clips actually need work (true skip-on-resume!)
    pending_speaking = [
        item for item in selected_items if overwrite or not (out_dir / f"{item[2]}.npz").exists()
    ]

    # Determine train/val split bucket keys identically to `split_clip_files`
    all_base_ids = [b for _, _, b in selected_items]
    effective_split_mode = resolve_split_mode(all_base_ids, requested=split_mode)
    key_fn = extract_speaker_id if effective_split_mode == "speaker" else (lambda s: s)
    group_keys = [key_fn(b) for b in all_base_ids]
    min_val = 2 if (effective_split_mode == "speaker" and len(set(group_keys)) >= 6) else 1
    val_group_set = select_val_keys(group_keys, val_ratio=val_ratio, seed=split_seed, min_val=min_val)
    print(
        f"Split mode: '{effective_split_mode}' "
        f"({len(set(group_keys)) - len(val_group_set)} train / {len(val_group_set)} val groups)"
    )

    # Determine which duplex clips need synthesis
    duplex_jobs: list[tuple[str, tuple[str, str, str], tuple[str, str, str]]] = []
    if include_duplex and len(selected_items) >= 2:
        step = max(1, int(round(1.0 / max(duplex_ratio, 0.05))))
        for bucket_name, bucket_items in (
            ("train", [it for it in selected_items if key_fn(it[2]) not in val_group_set]),
            ("val", [it for it in selected_items if key_fn(it[2]) in val_group_set]),
        ):
            if len(bucket_items) < 2:
                continue
            for pos in range(0, len(bucket_items), step):
                item_a = bucket_items[pos]
                # Prefer a different speaker within the same bucket when possible
                item_b = bucket_items[(pos + 1) % len(bucket_items)]
                spk_a = extract_speaker_id(item_a[2])
                for offset in range(1, len(bucket_items)):
                    cand = bucket_items[(pos + offset) % len(bucket_items)]
                    if extract_speaker_id(cand[2]) != spk_a:
                        item_b = cand
                        break
                need_listen = overwrite or not (out_dir / f"{item_a[2]}__listen.npz").exists()
                need_int = overwrite or not (out_dir / f"{item_a[2]}__interrupt.npz").exists()
                if need_listen or need_int:
                    duplex_jobs.append((bucket_name, item_a, item_b))

    need_haru = extract_haru_features and (bool(pending_speaking) or bool(duplex_jobs))
    need_ser = extract_ser_emotions and bool(pending_speaking)

    haru_backbone = None
    if need_haru:
        print(f"Loading real {haru_repo} (backend={backend}) for causal 7.5 Hz feature extraction...")
        haru_backbone = create_haru_feature_backbone(backend=backend, repo_id=haru_repo)

    ser_engine: RealSemanticEmotionEngine | None = None
    if need_ser:
        ser_dev = "cuda" if (backend == "torch" and torch.cuda.is_available()) else None
        print(f"Loading real pretrained Wav2Vec2 SER + multilingual Text Emotion engine (batched, device={ser_dev or 'auto'})...")
        ser_engine = RealSemanticEmotionEngine(load_audio_ser=True, load_text_emo=True, device=ser_dev)

    pad_token_id = int(haru_backbone.pad_token_id) if haru_backbone is not None else 248076
    haru_tokenizer = haru_backbone.tokenizer if haru_backbone is not None else None

    saved_paths: list[Path] = [
        out_dir / f"{b}.npz" for _, _, b in selected_items if (out_dir / f"{b}.npz").exists()
    ]
    preview_path = out_dir / "preview_beat2_mocap.vrma"
    preview_exported = preview_path.exists() and not overwrite
    processed_speaking = 0
    total_audio_sec = 0.0

    # 2. Process pending speaking clips with parallel HF prefetching + fault tolerance
    failed_clips = 0
    consecutive_failures = 0
    if pending_speaking:
        print(
            f"Processing {len(pending_speaking)}/{len(selected_items)} speaking clips "
            f"(storage={storage_profile}, prefetch_workers={prefetch_workers})..."
        )
        prefetch_ahead = max(2, prefetch_workers * 2)
        with ThreadPoolExecutor(max_workers=max(1, prefetch_workers)) as pool:
            futures: dict[int, Future[_DownloadedClipFiles]] = {}
            next_submit = 0

            def _refill() -> None:
                nonlocal next_submit
                while next_submit < len(pending_speaking) and len(futures) < prefetch_ahead:
                    sub_i, stem_i, bid_i = pending_speaking[next_submit]
                    futures[next_submit] = pool.submit(
                        _download_clip_files, sub_i, stem_i, bid_i, file_set
                    )
                    next_submit += 1

            _refill()
            for idx in range(len(pending_speaking)):
                try:
                    dl = futures.pop(idx).result()
                    _refill()

                    out_npz = out_dir / f"{dl.base_id}.npz"
                    lang_tag = _SUBSET_SHORT_TAG.get(dl.subset, dl.subset[:2])
                    is_cjk = dl.subset in _CJK_SUBSETS

                    wav_24k = _load_wav_24k(dl.wav_local)
                    raw = np.load(dl.npz_local, allow_pickle=True)
                    poses = raw["poses"].astype(np.float32)
                    trans = raw["trans"].astype(np.float32)
                    flame_expr = raw["expressions"].astype(np.float32)

                    ticks_audio = wav_24k.shape[0] // HARU_FRAME_SAMPLES
                    ticks_mocap = poses.shape[0] // VRM_SUBFRAMES_PER_TICK
                    num_ticks = min(ticks_audio, ticks_mocap)
                    if num_ticks < 24:
                        continue

                    num_frames_30 = num_ticks * VRM_SUBFRAMES_PER_TICK
                    wav_24k = wav_24k[: num_ticks * HARU_FRAME_SAMPLES]
                    motion_30hz = retarget_smplx_to_vrm_motion(
                        poses[:num_frames_30],
                        hips_trans=trans[:num_frames_30],
                        profile_name=storage_profile,
                        align_root_yaw=True,
                        center_hips_median=True,
                        clamp_upper_body_hips=(storage_profile == "upper_body_22"),
                    )

                    # Align real `.TextGrid` words -> Haru 7.5 Hz token stream
                    words = parse_textgrid(dl.tg_local) if dl.tg_local is not None else []
                    token_ids = align_words_to_haru_tokens(
                        words=words,
                        tokenizer=haru_tokenizer,
                        num_ticks=num_ticks,
                        pad_token_id=pad_token_id,
                        fps=HARU_FRAME_RATE_HZ,
                        is_cjk=is_cjk,
                    )

                    # Save top-10 FLAME PCA components pooled to 7.5 Hz for future re-fusion
                    flame_10 = flame_expr[:num_frames_30, :10]
                    if flame_10.shape[1] < 10:
                        flame_10 = np.pad(flame_10, ((0, 0), (0, 10 - flame_10.shape[1])))
                    flame_top_pcs = flame_10.reshape(num_ticks, VRM_SUBFRAMES_PER_TICK, 10).mean(
                        axis=1
                    )

                    # Emotion supervision: batched SER + batched Text Emotion + verified BEAT2 script prior
                    bucket_name, script_prior = beat2_script_emotion_prior(dl.stem)
                    script_arr = np.broadcast_to(
                        script_prior[None, :], (num_ticks, len(EMOTION_PRESETS))
                    )
                    if ser_engine is not None:
                        ser_emo_75, _ = compute_windowed_audio_emotions(
                            ser_engine, wav_24k, num_ticks
                        )
                        txt_emo_75, has_txt = compute_windowed_text_emotions(
                            ser_engine, words, num_ticks, is_cjk=is_cjk
                        )
                        has_txt_col = has_txt[:, None]
                        if bucket_name not in ("neutral", "conversation"):
                            emo_with_txt = 0.40 * ser_emo_75 + 0.35 * txt_emo_75 + 0.25 * script_arr
                            emo_no_txt = 0.70 * ser_emo_75 + 0.30 * script_arr
                        else:
                            emo_with_txt = 0.50 * ser_emo_75 + 0.40 * txt_emo_75 + 0.10 * script_arr
                            emo_no_txt = 0.85 * ser_emo_75 + 0.15 * script_arr
                        emo_75 = np.clip(
                            has_txt_col * emo_with_txt + (1.0 - has_txt_col) * emo_no_txt, 0.0, 1.0
                        ).astype(np.float32)
                    else:
                        ser_emo_75 = script_arr.astype(np.float32).copy()
                        txt_emo_75 = np.zeros_like(ser_emo_75)
                        emo_75 = ser_emo_75.copy()

                    va_75 = np.zeros((num_ticks, 2), dtype=np.float32)
                    for t_i in range(num_ticks):
                        d = {k: float(emo_75[t_i, c]) for c, k in enumerate(EMOTION_PRESETS)}
                        va_75[t_i, 0], va_75[t_i, 1] = _compute_va(d)

                    act_idx = label_speaking_acts(
                        dl.sem_local, words, wav_24k, num_ticks, emo_75, is_cjk=is_cjk
                    )
                    look_at_deg, blink = derive_head_gaze_and_blinks(
                        motion_30hz, storage_profile, dl.base_id
                    )

                    # Extract real causal Haru-4B features using language-matched character card
                    if haru_backbone is not None:
                        card_prompt = get_character_card_for_lang(lang_tag)
                        haru_hidden, audio_latent, user_audio_latent = (
                            haru_backbone.extract_sequence_features(
                                wav_24k,
                                role="model",
                                system_prompt=card_prompt,
                                text_tokens=token_ids,
                                shift_causal=True,
                                return_user_latent=True,
                            )
                        )
                        haru_hidden = haru_hidden[:num_ticks]
                        audio_latent = audio_latent[:num_ticks]
                        user_audio_latent = user_audio_latent[:num_ticks]
                    else:
                        haru_hidden = np.zeros((num_ticks, 2560), dtype=np.float32)
                        audio_latent = np.zeros((num_ticks, 64), dtype=np.float32)
                        user_audio_latent = np.zeros((num_ticks, 64), dtype=np.float32)

                    _atomic_savez(
                        out_npz,
                        motion_30hz=motion_30hz.numpy().astype(np.float32),
                        motion_profile=np.array(storage_profile),
                        haru_hidden=haru_hidden.astype(np.float16),
                        audio_latent=audio_latent.astype(np.float16),
                        user_audio_latent=user_audio_latent.astype(np.float16),
                        ser_emotion=ser_emo_75.astype(np.float16),
                        text_emotion=txt_emo_75.astype(np.float16),
                        script_emotion=script_prior.astype(np.float32),
                        flame_top_pcs=flame_top_pcs.astype(np.float16),
                        text_tokens=token_ids.astype(np.int32),
                        emotion=emo_75,
                        valence_arousal=va_75,
                        act_idx=act_idx,
                        look_at_deg=look_at_deg,
                        blink=blink,
                        duplex_role=np.zeros((num_ticks,), dtype=np.int8),
                    )
                    saved_paths.append(out_npz)
                    processed_speaking += 1
                    consecutive_failures = 0
                    clip_sec = num_ticks / HARU_FRAME_RATE_HZ
                    total_audio_sec += clip_sec
                    n_tok_active = int(np.sum(token_ids != pad_token_id))
                    done_n = idx + 1
                    if done_n <= 5 or done_n % 25 == 0 or done_n == len(pending_speaking):
                        dt_s = max(time.perf_counter() - t_wall_start, 1e-3)
                        rate = processed_speaking / (dt_s / 60.0)
                        rem_min = (len(pending_speaking) - done_n) / max(rate, 1e-3)
                        print(
                            f"[{done_n}/{len(pending_speaking)}] Saved {out_npz.name} "
                            f"({clip_sec:.1f}s | {bucket_name} | toks={n_tok_active}) | "
                            f"{rate:.1f} clips/min | ETA ~{rem_min:.1f}m",
                            flush=True,
                        )

                    if not preview_exported:
                        export_motion_tensor_to_vrma(
                            motion_30hz, emo_75, storage_profile, preview_path
                        )
                        print(f"Exported calibrated {storage_profile} preview VRMA -> {preview_path}")
                        preview_exported = True
                except Exception as exc:
                    _refill()
                    failed_clips += 1
                    consecutive_failures += 1
                    _, stem_err, _ = pending_speaking[idx]
                    print(f"[WARN] Skipping speaking clip {stem_err}: {exc}", flush=True)
                    if consecutive_failures > 20:
                        raise RuntimeError(
                            "Aborting BEAT2 prep after >20 consecutive clip failures."
                        ) from exc
    else:
        print(f"All {len(selected_items)} speaking clips already cached in {out_dir} (skipped).")

    # 3. Synthesize missing leak-free listening (`role="user"`) & interruption (`role="duplex"`) clips
    processed_duplex = 0
    if duplex_jobs:
        print(
            f"Synthesizing duplex pairs for {len(duplex_jobs)} pending clip pairs (loading cached `.npz`)...",
            flush=True,
        )
        for j_idx, (_bucket_name, item_a, item_b) in enumerate(duplex_jobs, 1):
            try:
                sub_a, stem_a, bid_a = item_a
                sub_b, stem_b, bid_b = item_b
                npz_a_path = out_dir / f"{bid_a}.npz"
                npz_b_path = out_dir / f"{bid_b}.npz"
                if not npz_a_path.exists() or not npz_b_path.exists():
                    continue

                with np.load(npz_a_path) as za:
                    motion_a = torch.from_numpy(za["motion_30hz"].astype(np.float32))
                    prof_a = (
                        str(za["motion_profile"].item())
                        if "motion_profile" in za.files
                        else storage_profile
                    )
                    emo_a = za["emotion"].astype(np.float32)
                    va_a = za["valence_arousal"].astype(np.float32)
                    act_a = za["act_idx"].astype(np.int64)
                    tok_a = (
                        za["text_tokens"].astype(np.int32)
                        if "text_tokens" in za.files
                        else np.full((emo_a.shape[0],), pad_token_id, dtype=np.int32)
                    )
                with np.load(npz_b_path) as zb:
                    ser_b = (
                        zb["ser_emotion"].astype(np.float32)
                        if "ser_emotion" in zb.files
                        else zb["emotion"].astype(np.float32)
                    )

                wav_a = _load_wav_24k(_hf_download_retry(f"{sub_a}/wave16k/{stem_a}.wav"))
                wav_b = _load_wav_24k(_hf_download_retry(f"{sub_b}/wave16k/{stem_b}.wav"))
                ticks_a = min(
                    motion_a.shape[0] // VRM_SUBFRAMES_PER_TICK,
                    wav_a.shape[0] // HARU_FRAME_SAMPLES,
                )
                ticks_b = min(ser_b.shape[0], wav_b.shape[0] // HARU_FRAME_SAMPLES)
                lang_a = _SUBSET_SHORT_TAG.get(sub_a, sub_a[:2])
                card_prompt = get_character_card_for_lang(lang_a)

                # A. Active Listening clip (`role="user"`)
                listen_npz = out_dir / f"{bid_a}__listen.npz"
                listen_ticks = min(180, ticks_b)
                if listen_ticks >= 32 and (overwrite or not listen_npz.exists()):
                    quiet_motion, nod_mask = _extract_quiet_motion_segment(
                        motion_a[: ticks_a * VRM_SUBFRAMES_PER_TICK],
                        prof_a,
                        target_ticks=listen_ticks,
                    )
                    user_wav = wav_b[: listen_ticks * HARU_FRAME_SAMPLES]
                    listen_emo, listen_va = _empathetic_listening_emotions(ser_b[:listen_ticks])
                    listen_act = _label_listening_acts(listen_emo, listen_va, nod_mask)
                    listen_gaze, listen_blink = derive_head_gaze_and_blinks(
                        quiet_motion, prof_a, f"{bid_a}__listen"
                    )
                    if haru_backbone is not None:
                        h_l, a_l, u_l = haru_backbone.extract_sequence_features(
                            user_wav,
                            role="user",
                            system_prompt=card_prompt,
                            shift_causal=True,
                            return_user_latent=True,
                        )
                        h_l, a_l, u_l = (
                            h_l[:listen_ticks],
                            a_l[:listen_ticks],
                            u_l[:listen_ticks],
                        )
                    else:
                        h_l = np.zeros((listen_ticks, 2560), dtype=np.float32)
                        a_l = np.zeros((listen_ticks, 64), dtype=np.float32)
                        u_l = np.zeros((listen_ticks, 64), dtype=np.float32)

                    _atomic_savez(
                        listen_npz,
                        motion_30hz=quiet_motion.numpy().astype(np.float32),
                        motion_profile=np.array(prof_a),
                        haru_hidden=h_l.astype(np.float16),
                        audio_latent=a_l.astype(np.float16),
                        user_audio_latent=u_l.astype(np.float16),
                        emotion=listen_emo,
                        valence_arousal=listen_va,
                        act_idx=listen_act,
                        look_at_deg=listen_gaze,
                        blink=listen_blink,
                        duplex_role=np.ones((listen_ticks,), dtype=np.int8),
                    )
                    saved_paths.append(listen_npz)
                    processed_duplex += 1

                # B. Mid-Speech Interruption clip (`role="duplex"`)
                int_npz = out_dir / f"{bid_a}__interrupt.npz"
                int_ticks = min(160, ticks_a, ticks_b)
                if int_ticks >= 48 and (overwrite or not int_npz.exists()):
                    rng = np.random.default_rng(zlib.crc32(f"{bid_a}__int".encode()))
                    t_cut = int(rng.integers(int(int_ticks * 0.38), int(int_ticks * 0.62)))
                    yield_ticks = min(5, int_ticks - t_cut - 1)
                    post_ticks = int_ticks - t_cut

                    m_wav = np.zeros((int_ticks * HARU_FRAME_SAMPLES,), dtype=np.float32)
                    cut_sample = t_cut * HARU_FRAME_SAMPLES
                    m_wav[:cut_sample] = wav_a[:cut_sample]
                    fade_end = min(m_wav.shape[0], cut_sample + HARU_FRAME_SAMPLES)
                    fade_len = fade_end - cut_sample
                    if fade_len > 0:
                        m_wav[cut_sample:fade_end] = wav_a[cut_sample:fade_end] * np.linspace(
                            1.0, 0.0, fade_len, dtype=np.float32
                        )

                    u_wav = np.zeros((int_ticks * HARU_FRAME_SAMPLES,), dtype=np.float32)
                    u_wav[cut_sample:] = wav_b[: (int_ticks - t_cut) * HARU_FRAME_SAMPLES]

                    m_tok = np.full((int_ticks,), pad_token_id, dtype=np.int32)
                    m_tok[:t_cut] = tok_a[:t_cut]

                    quiet_post, post_nod = _extract_quiet_motion_segment(
                        motion_a[: ticks_a * VRM_SUBFRAMES_PER_TICK],
                        prof_a,
                        target_ticks=post_ticks,
                    )
                    speak_motion = motion_a[: int_ticks * VRM_SUBFRAMES_PER_TICK].clone()
                    cut_f = t_cut * VRM_SUBFRAMES_PER_TICK
                    yield_f = yield_ticks * VRM_SUBFRAMES_PER_TICK
                    blend_seg = _blend_motion_transition(
                        speak_motion[cut_f : cut_f + yield_f],
                        quiet_post[:yield_f],
                        profile_name=prof_a,
                    )
                    int_motion = torch.cat(
                        (speak_motion[:cut_f], blend_seg, quiet_post[yield_f:]), dim=0
                    )

                    post_emo, post_va = _empathetic_listening_emotions(ser_b[:post_ticks])
                    int_emo = np.concatenate((emo_a[:t_cut], post_emo), axis=0)
                    int_va = np.concatenate((va_a[:t_cut], post_va), axis=0)

                    post_act = _label_listening_acts(post_emo, post_va, post_nod)
                    post_act[:yield_ticks] = ACT_TAG_TO_IDX["interrupt_yield"]
                    int_act = np.concatenate((act_a[:t_cut], post_act), axis=0)

                    int_gaze, int_blink = derive_head_gaze_and_blinks(
                        int_motion, prof_a, f"{bid_a}__int"
                    )
                    if haru_backbone is not None:
                        h_i, a_i, u_i = haru_backbone.extract_sequence_features(
                            m_wav,
                            role="duplex",
                            system_prompt=card_prompt,
                            text_tokens=m_tok,
                            user_audio_24k=u_wav,
                            shift_causal=True,
                            return_user_latent=True,
                        )
                        h_i, a_i, u_i = h_i[:int_ticks], a_i[:int_ticks], u_i[:int_ticks]
                    else:
                        h_i = np.zeros((int_ticks, 2560), dtype=np.float32)
                        a_i = np.zeros((int_ticks, 64), dtype=np.float32)
                        u_i = np.zeros((int_ticks, 64), dtype=np.float32)

                    duplex_role = np.zeros((int_ticks,), dtype=np.int8)
                    duplex_role[t_cut : t_cut + yield_ticks] = 2
                    duplex_role[t_cut + yield_ticks :] = 1

                    _atomic_savez(
                        int_npz,
                        motion_30hz=int_motion.numpy().astype(np.float32),
                        motion_profile=np.array(prof_a),
                        haru_hidden=h_i.astype(np.float16),
                        audio_latent=a_i.astype(np.float16),
                        user_audio_latent=u_i.astype(np.float16),
                        emotion=int_emo,
                        valence_arousal=int_va,
                        act_idx=int_act,
                        look_at_deg=int_gaze,
                        blink=int_blink,
                        duplex_role=duplex_role,
                    )
                    saved_paths.append(int_npz)
                    processed_duplex += 1

                if j_idx % 50 == 0 or j_idx == len(duplex_jobs):
                    print(
                        f"Duplex progress: {j_idx}/{len(duplex_jobs)} pairs "
                        f"({processed_duplex} files saved)",
                        flush=True,
                    )
            except Exception as exc:
                failed_clips += 1
                print(f"[WARN] Skipping duplex pair {item_a[2]}: {exc}", flush=True)
    elif include_duplex:
        print("All duplex listening/interruption pairs already cached (skipped).")

    elapsed = time.perf_counter() - t_wall_start
    all_out = sorted(out_dir.glob("*.npz"))
    print(
        f"Done in {elapsed:.1f}s | newly processed: {processed_speaking} speaking + "
        f"{processed_duplex} duplex | failed: {failed_clips} | "
        f"total `.npz` in {out_dir}: {len(all_out)}"
    )
    if processed_speaking > 0:
        cpm = processed_speaking / max(elapsed / 60.0, 1e-6)
        eta_2048_min = 2048.0 / max(cpm, 1e-6)
        print(
            f"Throughput: {cpm:.1f} speaking clips/min ({total_audio_sec / 60.0:.1f} speaking min "
            f"in {elapsed:.1f}s) | projected ETA for all 2,048 BEAT2 clips: ~{eta_2048_min:.1f} min"
        )
    return all_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast resumable BEAT2 (`full_body_52`) + causal Haru-4B (MLX) duplex pipeline"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/beat2_vrm"))
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["beat_english_v2.0.0"],
        choices=[
            "beat_english_v2.0.0",
            "beat_japanese_v2.0.0",
            "beat_chinese_v2.0.0",
            "beat_spanish_v2.0.0",
        ],
    )
    parser.add_argument("--max-clips", nargs="+", type=int, default=[12])
    parser.add_argument(
        "--storage-profile",
        "--profile",
        dest="storage_profile",
        type=str,
        default="full_body_52",
        choices=["full_body_52", "upper_body_22"],
    )
    parser.add_argument("--haru-repo", type=str, default="higurashi-ai/Haru-4B")
    parser.add_argument(
        "--include-duplex",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--duplex-ratio", type=float, default=0.5)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-mode", type=str, default="auto", choices=["auto", "speaker", "clip"])
    parser.add_argument("--prefetch-workers", type=int, default=6)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "mlx", "torch"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    prepare_beat2_dataset(
        out_dir=args.out_dir,
        subsets=args.subsets,
        max_clips_per_subset=args.max_clips,
        storage_profile=args.storage_profile,
        haru_repo=args.haru_repo,
        include_duplex=args.include_duplex,
        duplex_ratio=args.duplex_ratio,
        val_ratio=args.val_ratio,
        split_mode=args.split_mode,
        prefetch_workers=args.prefetch_workers,
        overwrite=args.overwrite,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
