"""Zero-dependency Praat `.TextGrid` parser and 7.5 Hz Haru text-token aligner.

Supports both long-format (`ooTextFile`) and short-format Praat TextGrids shipped with
`haiyangliu0/BEAT2` (`textgrid/*.TextGrid`), aligning real spoken words to Haru-4B's
native 7.5 Hz frame grid (`1 token / frame`, `pad_token_id` on silent frames).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fuyu.vrm.spec import HARU_FRAME_RATE_HZ

_SILENCE_MARKERS = frozenset({"", "sp", "sil", "spn", "<unk>", "<eps>", "nsn", "pause"})
_QUOTED_RE = re.compile(r'"((?:""|[^"])*)"')
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class WordSpan:
    """One spoken word interval from a Praat `.TextGrid` word tier."""

    word: str
    start_s: float
    end_s: float


def _unquote(text: str) -> str:
    m = _QUOTED_RE.search(text)
    if not m:
        return text.strip().strip('"')
    return m.group(1).replace('""', '"').strip()


def _parse_float_after_eq(line: str) -> float | None:
    if "=" in line:
        line = line.split("=", 1)[1]
    m = _NUM_RE.search(line)
    return float(m.group(0)) if m else None


def parse_textgrid_str(raw: str) -> list[WordSpan]:
    """Parse a Praat TextGrid string into filtered `WordSpan` entries from the word tier."""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return []

    # Detect long format ("item [1]:" / "xmin =") vs short format
    is_long = any("xmin =" in ln or "item [" in ln for ln in lines[:40])
    tiers = _parse_long_tiers(lines) if is_long else _parse_short_tiers(lines)
    if not tiers:
        return []

    # Prefer a tier explicitly named "words" / "word", otherwise take the first IntervalTier
    chosen: list[WordSpan] | None = None
    for name, spans in tiers:
        low = name.lower().strip()
        if low in ("words", "word", "text", "transcript"):
            chosen = spans
            break
    if chosen is None:
        for _, spans in tiers:
            if spans:
                chosen = spans
                break
    return chosen or []


def _parse_long_tiers(lines: list[str]) -> list[tuple[str, list[WordSpan]]]:
    tiers: list[tuple[str, list[WordSpan]]] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("item [") and ln.endswith("]:"):
            tier_class = ""
            tier_name = ""
            spans: list[WordSpan] = []
            i += 1
            while i < n and not (lines[i].startswith("item [") and lines[i].endswith("]:")):
                cur = lines[i]
                if cur.startswith("class ="):
                    tier_class = _unquote(cur)
                elif cur.startswith("name ="):
                    tier_name = _unquote(cur)
                elif cur.startswith("intervals [") and cur.endswith("]:"):
                    xmin: float | None = None
                    xmax: float | None = None
                    text: str = ""
                    i += 1
                    while i < n:
                        sub = lines[i]
                        if (
                            (sub.startswith("intervals [") and sub.endswith("]:"))
                            or (sub.startswith("item [") and sub.endswith("]:"))
                        ):
                            i -= 1
                            break
                        if sub.startswith("xmin ="):
                            xmin = _parse_float_after_eq(sub)
                        elif sub.startswith("xmax ="):
                            xmax = _parse_float_after_eq(sub)
                        elif sub.startswith("text ="):
                            text = _unquote(sub)
                        i += 1
                    if (
                        xmin is not None
                        and xmax is not None
                        and xmax > xmin
                        and text.lower() not in _SILENCE_MARKERS
                    ):
                        spans.append(WordSpan(word=text, start_s=xmin, end_s=xmax))
                i += 1
            if "interval" in tier_class.lower() or spans:
                tiers.append((tier_name, spans))
        else:
            i += 1
    return tiers


def _parse_short_tiers(lines: list[str]) -> list[tuple[str, list[WordSpan]]]:
    """Fallback parser for Praat short-format TextGrid files."""
    tiers: list[tuple[str, list[WordSpan]]] = []
    i = 0
    n = len(lines)
    while i < n:
        if "IntervalTier" in lines[i]:
            tier_name = _unquote(lines[i + 1]) if i + 1 < n else ""
            # Header lines: "IntervalTier", name, xmin, xmax, size
            if i + 4 >= n:
                break
            try:
                count = int(float(lines[i + 4]))
            except ValueError:
                i += 1
                continue
            i += 5
            spans: list[WordSpan] = []
            for _ in range(count):
                if i + 2 >= n:
                    break
                try:
                    xmin = float(lines[i])
                    xmax = float(lines[i + 1])
                except ValueError:
                    break
                text = _unquote(lines[i + 2])
                i += 3
                if xmax > xmin and text.lower() not in _SILENCE_MARKERS:
                    spans.append(WordSpan(word=text, start_s=xmin, end_s=xmax))
            tiers.append((tier_name, spans))
        else:
            i += 1
    return tiers


def parse_textgrid(path: str | Path) -> list[WordSpan]:
    """Read and parse a `.TextGrid` file from disk."""
    p = Path(path)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8", errors="ignore")
    return parse_textgrid_str(raw)


def _encode_ids(tokenizer: Any, piece: str) -> list[int]:
    """Support both Hugging Face `tokenizers.Tokenizer` (used by haru_mlx) and `transformers`."""
    try:
        out = tokenizer.encode(piece, add_special_tokens=False)
    except TypeError:
        out = tokenizer.encode(piece)
    if hasattr(out, "ids"):
        return [int(x) for x in out.ids]
    return [int(x) for x in out]


def align_words_to_haru_tokens(
    words: list[WordSpan],
    tokenizer: Any,
    num_ticks: int,
    pad_token_id: int,
    fps: float = HARU_FRAME_RATE_HZ,
    is_cjk: bool = False,
) -> np.ndarray:
    """Place spoken word tokens strictly onto Haru-4B's 7.5 Hz frame grid (`1 token/frame`).

    Tokens are placed starting at `round(word.start_s * fps)` without overwriting prior tokens,
    shifting forward up to `end_tick + 3` if a multi-token word spans adjacent ticks.
    """
    tokens = np.full((num_ticks,), int(pad_token_id), dtype=np.int32)
    if not words or tokenizer is None or num_ticks <= 0:
        return tokens

    next_free = 0
    for idx, span in enumerate(words):
        piece = span.word if (is_cjk or idx == 0) else f" {span.word}"
        ids = _encode_ids(tokenizer, piece)
        if not ids:
            continue
        start_tick = max(0, int(round(span.start_s * fps)))
        end_tick = min(num_ticks - 1, int(round(span.end_s * fps)))
        cursor = max(start_tick, next_free)
        max_slot = min(num_ticks - 1, max(end_tick + 3, start_tick + len(ids)))
        for tok_id in ids:
            if cursor > max_slot or cursor >= num_ticks:
                break
            tokens[cursor] = tok_id
            cursor += 1
        next_free = cursor

    return tokens


def windowed_transcript(
    words: list[WordSpan],
    center_s: float,
    half_win_s: float = 1.8,
    joiner: str = " ",
) -> str:
    """Return spoken transcript overlapping `[center_s - half_win_s, center_s + half_win_s]`."""
    lo = center_s - half_win_s
    hi = center_s + half_win_s
    selected = [w.word for w in words if w.end_s >= lo and w.start_s <= hi]
    return joiner.join(selected).strip()
