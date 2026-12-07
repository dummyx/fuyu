"""Datasets for Stage 0 (Causal Motion VAE) and Stage 1 (Frozen Haru-4B Acting Heads).

Supports:
- Transparent on-the-fly slicing from cached `full_body_52` (317-dim) -> `upper_body_22` (135-dim)
- Speaker-disjoint or clip-level train/val splits with zero duplex variant leakage
- Optional LRU lazy disk caching (`lazy_cache_size`) for very large corpora
- Optional rare-act & high-emotion weighted window sampling (`weighted_sampling=True`)
"""

from __future__ import annotations

import math
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from fuyu.data.retarget_smplx_vrm import (
    FACE_FEATURE_DIM,
    canonicalize_face_features,
    slice_motion_profile,
)
from fuyu.vrm.kinematics import identity_rot6d, pack_motion_vector
from fuyu.vrm.spec import (
    ACT_TAG_TO_IDX,
    ACT_TAGS,
    EMOTION_PRESETS,
    VRM_SUBFRAMES_PER_TICK,
    get_vrm_profile,
)

_LANG_PREFIXES = ("en__", "ja__", "zh__", "es__")


def base_clip_stem(path: str | Path) -> str:
    """Strip duplex variant suffixes (`__listen`, `__interrupt`) to group related clips."""
    stem = Path(path).stem
    for suffix in ("__listen", "__interrupt"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def extract_speaker_id(path_or_stem: str | Path) -> str:
    """Extract canonical BEAT2 speaker ID (e.g. `10_kieks`) across language prefixes & duplex variants."""
    stem = base_clip_stem(path_or_stem)
    for pref in _LANG_PREFIXES:
        if stem.startswith(pref):
            stem = stem[len(pref) :]
            break
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0].isdigit():
        return f"{parts[0]}_{parts[1]}"
    return base_clip_stem(path_or_stem)


def _has_numeric_speaker(path_or_stem: str | Path) -> bool:
    spk = extract_speaker_id(path_or_stem)
    parts = spk.split("_")
    return len(parts) >= 2 and parts[0].isdigit()


def _stable_hash(key: str, seed: int) -> int:
    return zlib.crc32(f"{seed}:{key}".encode()) % 10000


def is_val_group(
    base_id: str,
    val_ratio: float = 0.15,
    seed: int = 42,
    split_mode: str = "speaker",
) -> bool:
    """Deterministic validation bucket check (shared with `prepare_beat2.py`)."""
    if val_ratio <= 0.0:
        return False
    key = extract_speaker_id(base_id) if split_mode == "speaker" else base_clip_stem(base_id)
    return _stable_hash(key, seed) < int(round(val_ratio * 10000))


def is_val_stem(stem: str, val_ratio: float = 0.15, seed: int = 42) -> bool:
    """Backwards-compatible clip-level validation bucket check."""
    return is_val_group(stem, val_ratio=val_ratio, seed=seed, split_mode="clip")


def resolve_split_mode(keys: list[str] | list[Path], requested: str = "auto") -> str:
    """Resolve `auto` -> `speaker` when `>= 6` numeric BEAT2 speakers exist, else `clip`."""
    if requested in ("speaker", "clip"):
        return requested
    numeric_speakers = {extract_speaker_id(k) for k in keys if _has_numeric_speaker(k)}
    return "speaker" if len(numeric_speakers) >= 6 else "clip"


def select_val_keys(
    keys: list[str],
    val_ratio: float = 0.15,
    seed: int = 42,
    min_val: int = 1,
) -> set[str]:
    """Deterministically pick validation group keys via hash threshold with guaranteed minimum."""
    unique = sorted(set(keys))
    if len(unique) < 2 or val_ratio <= 0.0:
        return set()

    threshold = int(round(val_ratio * 10000))
    val_set = {k for k in unique if _stable_hash(k, seed) < threshold}
    target_min = min(max(1, min_val), len(unique) - 1)

    if len(val_set) < target_min:
        ordered = sorted(unique, key=lambda k: (_stable_hash(k, seed), k))
        for k in ordered:
            val_set.add(k)
            if len(val_set) >= target_min:
                break
    elif len(val_set) >= len(unique):
        ordered = sorted(unique, key=lambda k: (_stable_hash(k, seed), k), reverse=True)
        val_set.discard(ordered[0])
    return val_set


def split_clip_files(
    data_dir: str | Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    split_mode: str = "auto",
) -> tuple[list[Path], list[Path]]:
    """Split `.npz` clips strictly by speaker (or clip stem) so variants never leak across splits."""
    all_files = sorted(Path(data_dir).glob("*.npz"))
    if not all_files:
        raise FileNotFoundError(f"No .npz clips found in {data_dir}")

    effective_mode = resolve_split_mode(all_files, requested=split_mode)
    key_fn = extract_speaker_id if effective_mode == "speaker" else base_clip_stem

    groups: dict[str, list[Path]] = {}
    for f in all_files:
        groups.setdefault(key_fn(f), []).append(f)

    keys = sorted(groups.keys())
    if len(keys) < 2 or val_ratio <= 0.0:
        return all_files, []

    min_val = 2 if (effective_mode == "speaker" and len(keys) >= 6) else 1
    val_keys = select_val_keys(keys, val_ratio=val_ratio, seed=seed, min_val=min_val)
    train_keys = [k for k in keys if k not in val_keys]
    val_key_list = [k for k in keys if k in val_keys]

    train_files = [f for k in train_keys for f in groups[k]]
    val_files = [f for k in val_key_list for f in groups[k]]
    return train_files, val_files


def _detect_motion_profile(data: dict[str, np.ndarray]) -> str:
    if "motion_profile" in data:
        raw = data["motion_profile"]
        return str(raw.item() if raw.ndim == 0 else raw[0])
    dim = int(data["motion_30hz"].shape[-1])
    if dim == get_vrm_profile("full_body_52").frame_dim:
        return "full_body_52"
    return "upper_body_22"


def _compute_window_sampling_probs(
    data: dict[str, np.ndarray],
    total_ticks: int,
    window_ticks: int,
) -> np.ndarray | None:
    """Compute per-start-tick sampling probabilities boosting rare acts, interruptions & emotions."""
    max_start = total_ticks - window_ticks
    if max_start <= 0:
        return None

    weights = np.ones((total_ticks,), dtype=np.float64)
    if "act_idx" in data:
        acts = data["act_idx"].reshape(-1)[:total_ticks]
        subtle = ACT_TAG_TO_IDX["beat_subtle"]
        idle = ACT_TAG_TO_IDX["listen_idle"]
        int_id = ACT_TAG_TO_IDX["interrupt_yield"]
        rare_mask = (acts != subtle) & (acts != idle)
        weights[rare_mask] += 2.5
        weights[acts == int_id] += 5.0

    if "emotion" in data:
        emo = data["emotion"][:total_ticks]
        if emo.ndim == 2 and emo.shape[1] >= 5:
            expressive = np.max(emo[:, [0, 1, 2, 4]], axis=-1) > 0.35
            weights[expressive] += 2.0

    # Sliding-window sum via prefix sums -> probability for each valid start_tick
    csum = np.concatenate(([0.0], np.cumsum(weights)))
    win_w = csum[window_ticks : total_ticks + 1] - csum[: max_start + 1]
    win_w = np.maximum(win_w, 1e-6)
    return (win_w / win_w.sum()).astype(np.float64)


class DuplexActingDataset(Dataset):
    """Loads preprocessed `.npz` clips with aligned 7.5 Hz Haru features & 30 Hz VRM motion.

    Transparently slices `full_body_52` (317-dim) cached `.npz` files into `upper_body_22`
    (135-dim) when requested, and supports optional LRU disk caching and rare-act oversampling.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        window_ticks: int = 30,
        profile_name: str = "upper_body_22",
        samples_per_clip: int = 16,
        files: list[Path] | None = None,
        deterministic: bool = False,
        lazy_cache_size: int | None = None,
        weighted_sampling: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.window_ticks = window_ticks
        self.window_frames_30 = window_ticks * VRM_SUBFRAMES_PER_TICK
        self.profile = get_vrm_profile(profile_name)
        self.samples_per_clip = max(1, samples_per_clip)
        self.deterministic = deterministic
        self.lazy_cache_size = lazy_cache_size
        self.weighted_sampling = weighted_sampling and not deterministic

        if files is not None:
            self.files: list[Path] = sorted(Path(f) for f in files)
        elif self.data_dir is not None:
            self.files = sorted(self.data_dir.glob("*.npz"))
        else:
            raise ValueError("Provide either `data_dir` or `files` to DuplexActingDataset.")

        if not self.files:
            raise FileNotFoundError(f"No .npz clips found in {self.data_dir or 'files list'}")

        self._eager_cache: list[dict[str, np.ndarray]] | None = None
        self._lru_cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()
        self._start_probs: list[np.ndarray | None] = [None] * len(self.files)

        if self.lazy_cache_size is None:
            self._eager_cache = [self._load_npz(f) for f in self.files]
            if self.weighted_sampling:
                for idx, data in enumerate(self._eager_cache):
                    total_ticks = data["motion_30hz"].shape[0] // VRM_SUBFRAMES_PER_TICK
                    self._start_probs[idx] = _compute_window_sampling_probs(
                        data, total_ticks, self.window_ticks
                    )

    @staticmethod
    def _load_npz(path: Path) -> dict[str, np.ndarray]:
        with np.load(path) as zf:
            return {k: np.array(zf[k]) for k in zf.files}

    def _get_clip_data(self, clip_idx: int) -> dict[str, np.ndarray]:
        if self._eager_cache is not None:
            return self._eager_cache[clip_idx]
        if clip_idx in self._lru_cache:
            self._lru_cache.move_to_end(clip_idx)
            return self._lru_cache[clip_idx]
        data = self._load_npz(self.files[clip_idx])
        self._lru_cache[clip_idx] = data
        if self.weighted_sampling and self._start_probs[clip_idx] is None:
            total_ticks = data["motion_30hz"].shape[0] // VRM_SUBFRAMES_PER_TICK
            self._start_probs[clip_idx] = _compute_window_sampling_probs(
                data, total_ticks, self.window_ticks
            )
        if self.lazy_cache_size is not None and len(self._lru_cache) > max(1, self.lazy_cache_size):
            self._lru_cache.popitem(last=False)
        return data

    def __len__(self) -> int:
        return len(self.files) * self.samples_per_clip

    def compute_act_class_weights(self, min_w: float = 0.5, max_w: float = 4.0) -> torch.Tensor:
        """Compute smoothed inverse-sqrt class weights across `act_idx` to avoid majority collapse."""
        counts = np.zeros((len(ACT_TAGS),), dtype=np.float64)
        for i, path in enumerate(self.files):
            if self._eager_cache is not None:
                data = self._eager_cache[i]
                ids = data["act_idx"].reshape(-1) if "act_idx" in data else np.empty((0,), np.int64)
            else:
                with np.load(path) as zf:
                    ids = zf["act_idx"].reshape(-1) if "act_idx" in zf.files else np.empty((0,), np.int64)
            valid = ids[(ids >= 0) & (ids < len(ACT_TAGS))]
            if valid.size:
                counts += np.bincount(valid, minlength=len(ACT_TAGS))
        present = counts > 0
        if not np.any(present):
            return torch.ones((len(ACT_TAGS),), dtype=torch.float32)

        median_c = float(np.median(counts[present]))
        weights = np.ones((len(ACT_TAGS),), dtype=np.float32)
        for i in range(len(ACT_TAGS)):
            if counts[i] > 0:
                w = math.sqrt(median_c / float(counts[i]))
                weights[i] = float(np.clip(w, min_w, max_w))
        return torch.from_numpy(weights)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        clip_idx = index % len(self.files)
        sample_slot = index // len(self.files)
        data = self._get_clip_data(clip_idx)
        motion_raw = torch.from_numpy(data["motion_30hz"].astype(np.float32))
        src_profile = _detect_motion_profile(data)
        total_ticks = motion_raw.shape[0] // VRM_SUBFRAMES_PER_TICK

        if total_ticks >= self.window_ticks:
            max_start = total_ticks - self.window_ticks
            if self.deterministic:
                if self.samples_per_clip <= 1 or max_start == 0:
                    start_tick = 0
                else:
                    start_tick = int(
                        round(sample_slot * max_start / max(self.samples_per_clip - 1, 1))
                    )
            elif self.weighted_sampling and self._start_probs[clip_idx] is not None:
                probs = self._start_probs[clip_idx]
                assert probs is not None
                cdf = np.cumsum(probs)
                u = float(torch.rand(1).item())
                start_tick = int(min(max_start, np.searchsorted(cdf, u)))
            else:
                start_tick = int(torch.randint(0, max_start + 1, (1,)).item())
            end_tick = start_tick + self.window_ticks
            motion_win = motion_raw[
                start_tick * VRM_SUBFRAMES_PER_TICK : end_tick * VRM_SUBFRAMES_PER_TICK
            ]
        else:
            pad_frames = self.window_frames_30 - motion_raw.shape[0]
            motion_win = torch.cat((motion_raw, motion_raw[-1:].expand(pad_frames, -1)), dim=0)
            start_tick, end_tick = 0, total_ticks

        if src_profile != self.profile.name:
            motion_win = slice_motion_profile(
                motion_win, src_profile, self.profile.name, clamp_upper_body_hips=True
            )

        sample: dict[str, torch.Tensor] = {"motion_30hz": motion_win}

        def _slice_75(key: str, default_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if key not in data:
                return torch.zeros(self.window_ticks, *default_shape, dtype=dtype)
            arr = torch.from_numpy(data[key]).to(dtype)
            chunk = arr[start_tick:end_tick]
            if chunk.shape[0] < self.window_ticks:
                pad_n = self.window_ticks - chunk.shape[0]
                chunk = torch.cat((chunk, chunk[-1:].expand(pad_n, *chunk.shape[1:])), dim=0)
            return chunk

        if "haru_hidden" in data:
            sample["haru_hidden"] = _slice_75("haru_hidden", (2560,), torch.float32)
        elif "dialogue_embs" in data:
            d_embs = torch.from_numpy(np.asarray(data["dialogue_embs"], dtype=np.float32))
            if d_embs.ndim == 2 and d_embs.shape[0] > 0 and not self.deterministic and float(torch.rand(1).item()) < 0.75:
                pick_i = int(torch.randint(0, d_embs.shape[0], (1,)).item())
                row = d_embs[pick_i : pick_i + 1]
                row = row + torch.randn_like(row) * (0.015 * row.std().clamp(min=1e-4))
                sample["haru_hidden"] = row.expand(self.window_ticks, -1).contiguous()
            elif "caption_emb" in data:
                cap_e = torch.from_numpy(np.asarray(data["caption_emb"], dtype=np.float32)).reshape(1, -1)
                sample["haru_hidden"] = cap_e.expand(self.window_ticks, -1).contiguous()
            else:
                sample["haru_hidden"] = d_embs[0:1].expand(self.window_ticks, -1).contiguous()
        elif "caption_emb" in data:
            cap_e = torch.from_numpy(np.asarray(data["caption_emb"], dtype=np.float32)).reshape(1, -1)
            sample["haru_hidden"] = cap_e.expand(self.window_ticks, -1).contiguous()
        else:
            sample["haru_hidden"] = torch.zeros(self.window_ticks, 2560, dtype=torch.float32)

        sample["audio_latent"] = _slice_75("audio_latent", (64,), torch.float32)
        sample["user_audio_latent"] = _slice_75("user_audio_latent", (64,), torch.float32)
        sample["emotion"] = _slice_75("emotion", (len(EMOTION_PRESETS),), torch.float32)
        sample["valence_arousal"] = _slice_75("valence_arousal", (2,), torch.float32)
        sample["act_idx"] = _slice_75("act_idx", (), torch.long)
        sample["look_at_deg"] = _slice_75("look_at_deg", (2,), torch.float32)
        sample["blink"] = _slice_75("blink", (1,), torch.float32)
        sample["duplex_role"] = _slice_75("duplex_role", (), torch.long)

        # Native Fuyu v2 unified masks & 30 Hz face features (100% backwards-compatible with v1 BEAT2)
        if "has_audio_mask" in data:
            sample["has_audio_mask"] = _slice_75("has_audio_mask", (), torch.bool)
        else:
            sample["has_audio_mask"] = torch.ones(self.window_ticks, dtype=torch.bool)

        src_raw = str(data["source_kind"].item()) if "source_kind" in data else "beat2"
        # Bridge curated Motion-X++ directly into the live has_audio=True duplex manifold 60% of the time
        if (
            src_raw == "motionx"
            and "silence_audio_latent" in data
            and not self.deterministic
            and float(torch.rand(1).item()) < 0.60
        ):
            sil_l = torch.from_numpy(np.asarray(data["silence_audio_latent"], dtype=np.float32)).reshape(1, 64)
            sample["audio_latent"] = sil_l.expand(self.window_ticks, -1) + torch.randn(self.window_ticks, 64) * 0.02
            sample["user_audio_latent"] = sil_l.expand(self.window_ticks, -1) + torch.randn(self.window_ticks, 64) * 0.02
            sample["has_audio_mask"] = torch.ones(self.window_ticks, dtype=torch.bool)

        if "face_30hz" in data:
            f_raw = torch.from_numpy(np.asarray(data["face_30hz"], dtype=np.float32))
            f_lo = start_tick * VRM_SUBFRAMES_PER_TICK
            f_hi = end_tick * VRM_SUBFRAMES_PER_TICK
            f_win = f_raw[f_lo:f_hi]
            if f_win.shape[0] < self.window_frames_30:
                pad_f = self.window_frames_30 - f_win.shape[0]
                f_win = torch.cat((f_win, f_win[-1:].expand(pad_f, -1)), dim=0)
            sample["face_30hz"] = f_win
            if "has_face_mask" in data:
                sample["has_face_mask"] = _slice_75("has_face_mask", (), torch.bool)
            else:
                sample["has_face_mask"] = torch.ones(self.window_ticks, dtype=torch.bool)
        else:
            flame_win = _slice_75("flame_top_pcs", (10,), torch.float32).numpy()
            f_np, f_mask = canonicalize_face_features(
                num_frames_30hz=self.window_frames_30,
                emotion_5=sample["emotion"].numpy(),
                flame_top10=flame_win if "flame_top_pcs" in data else None,
                gaze_deg_2=sample["look_at_deg"].numpy(),
                blink_1=sample["blink"].numpy(),
            )
            sample["face_30hz"] = torch.from_numpy(f_np)
            sample["has_face_mask"] = torch.from_numpy(f_mask[: self.window_ticks])

        if "caption_emb" in data:
            sample["caption_emb"] = torch.from_numpy(
                np.asarray(data["caption_emb"], dtype=np.float32)
            ).reshape(-1)
        else:
            sample["caption_emb"] = torch.zeros(2560, dtype=torch.float32)

        src_map = {"beat2": 0, "motionx": 1, "seamless": 2}
        sample["source_id"] = torch.tensor(src_map.get(src_raw, 0), dtype=torch.long)
        return sample


def extract_source_group_id(path: str | Path, source_name: str) -> str:
    """Leak-free split group ID per dataset source (BEAT2 speaker, Seamless session, Motion-X clip)."""
    stem = Path(path).stem
    if source_name == "beat2":
        return extract_speaker_id(path)
    if source_name == "seamless":
        # seamless__V00_S0644_I00000129_P0799__c00 -> S0644
        for part in stem.split("_"):
            if len(part) >= 2 and part.startswith("S") and part[1:].isdigit():
                return part
        return stem.split("__")[1] if "__" in stem else stem
    return base_clip_stem(path)


def split_source_files(
    data_dir: str | Path,
    source_name: str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Split a source directory leak-free by its canonical group ID."""
    files = sorted(Path(data_dir).glob("*.npz"))
    if not files:
        return [], []
    if source_name == "beat2":
        return split_clip_files(data_dir, val_ratio=val_ratio, seed=seed, split_mode="auto")

    groups: dict[str, list[Path]] = {}
    for f in files:
        groups.setdefault(extract_source_group_id(f, source_name), []).append(f)
    keys = sorted(groups.keys(), key=lambda g: (_stable_hash(g, seed), g))
    if len(keys) < 2 or val_ratio <= 0.0:
        return files, []
    n_val = max(1, int(round(len(keys) * val_ratio)))
    n_val = min(n_val, len(keys) - 1)
    val_keys = set(keys[:n_val])
    train_f, val_f = [], []
    for k, grp in groups.items():
        (val_f if k in val_keys else train_f).extend(grp)
    return sorted(train_f), sorted(val_f)


class MultiSourceActingDataset(Dataset):
    """Balanced multi-source dataset combining `beat2`, `motionx`, and `seamless` `.npz` corpora.

    Uses bounded per-source LRU caching (`lazy_cache_size`) and exposes identical tensors across
    all sources (`motion_30hz`, `face_30hz`, `haru_hidden`, `audio_latent`, `user_audio_latent`,
    `has_audio_mask`, `has_face_mask`, `caption_emb`, `source_id`, plus semantic targets).
    """

    def __init__(
        self,
        sources: list[tuple[str, list[Path], float]],
        window_ticks: int = 30,
        profile_name: str = "full_body_52",
        epoch_samples: int | None = None,
        deterministic: bool = False,
        lazy_cache_size: int | None = 256,
        weighted_sampling: bool = False,
    ) -> None:
        self.window_ticks = window_ticks
        self.profile_name = profile_name
        self.deterministic = deterministic
        self.sub_datasets: list[DuplexActingDataset] = []
        self.source_names: list[str] = []
        weights: list[float] = []

        for src_name, files, w in sources:
            if not files or w <= 0.0:
                continue
            ds = DuplexActingDataset(
                files=files,
                window_ticks=window_ticks,
                profile_name=profile_name,
                samples_per_clip=1,
                deterministic=deterministic,
                lazy_cache_size=lazy_cache_size,
                weighted_sampling=weighted_sampling and (src_name == "beat2"),
            )
            self.sub_datasets.append(ds)
            self.source_names.append(src_name)
            weights.append(float(w))

        if not self.sub_datasets:
            raise ValueError("MultiSourceActingDataset requires at least one non-empty source.")

        total_w = sum(weights)
        self.source_probs = np.array([w / total_w for w in weights], dtype=np.float64)
        self.source_cdf = np.cumsum(self.source_probs)
        self._total_clips = sum(len(ds) for ds in self.sub_datasets)
        self._epoch_samples = (
            int(epoch_samples) if epoch_samples is not None else self._total_clips
        )
        self._face_dim = FACE_FEATURE_DIM

    def __len__(self) -> int:
        return self._epoch_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.deterministic:
            # Deterministic round-robin / linear traversal across all sources
            rem = index % max(1, self._total_clips)
            for ds in self.sub_datasets:
                if rem < len(ds):
                    return ds[rem]
                rem -= len(ds)
            return self.sub_datasets[-1][0]

        u = float(torch.rand(1).item())
        src_idx = int(min(len(self.sub_datasets) - 1, np.searchsorted(self.source_cdf, u)))
        ds = self.sub_datasets[src_idx]
        clip_i = int(torch.randint(0, len(ds), (1,)).item())
        return ds[clip_i]


class SyntheticDuplexMotionDataset(Dataset):
    """In-memory synthetic duplex acting dataset for fast Stage 0 / Stage 1 smoke testing."""

    def __init__(
        self,
        num_samples: int = 64,
        window_ticks: int = 16,
        hidden_size: int = 2560,
        profile_name: str = "upper_body_22",
    ) -> None:
        self.num_samples = num_samples
        self.window_ticks = window_ticks
        self.window_frames_30 = window_ticks * VRM_SUBFRAMES_PER_TICK
        self.hidden_size = hidden_size
        self.profile = get_vrm_profile(profile_name)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(1000 + index)
        t_30 = torch.linspace(0.0, self.window_frames_30 / 30.0, self.window_frames_30)
        freq = 0.8 + 0.1 * (index % 5)

        rot6d = identity_rot6d(self.window_frames_30, self.profile.num_bones)
        angle = 0.25 * torch.sin(2.0 * math.pi * freq * t_30)
        c, s = torch.cos(angle), torch.sin(angle)
        head_idx = self.profile.bone_index("head")
        rot6d[:, head_idx, 4] = c
        rot6d[:, head_idx, 5] = s

        hips_pos = torch.zeros(self.window_frames_30, 3)
        hips_pos[:, 1] = 0.015 * torch.sin(2.0 * math.pi * 0.5 * t_30)
        motion_30hz = pack_motion_vector(rot6d, self.profile, hips_pos=hips_pos)

        act_id = index % len(ACT_TAGS)
        emotion = torch.zeros(self.window_ticks, len(EMOTION_PRESETS))
        emotion[:, index % len(EMOTION_PRESETS)] = 0.7

        return {
            "motion_30hz": motion_30hz,
            "haru_hidden": torch.randn(self.window_ticks, self.hidden_size, generator=gen) * 0.2,
            "audio_latent": torch.randn(self.window_ticks, 64, generator=gen) * 0.2,
            "user_audio_latent": torch.randn(self.window_ticks, 64, generator=gen) * 0.1,
            "emotion": emotion,
            "valence_arousal": torch.tanh(torch.randn(self.window_ticks, 2, generator=gen) * 0.5),
            "act_idx": torch.full((self.window_ticks,), act_id, dtype=torch.long),
            "look_at_deg": torch.randn(self.window_ticks, 2, generator=gen) * 5.0,
            "blink": (torch.rand(self.window_ticks, 1, generator=gen) > 0.92).float(),
            "duplex_role": torch.zeros((self.window_ticks,), dtype=torch.long),
        }
