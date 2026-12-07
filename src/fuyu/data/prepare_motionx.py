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
CURATED_SUBSETS = ("animation", "perform", "humman", "haa500", "idea400")

# Explicit blocklist removing sports, floor/locomotion, instruments, sleeping, and prop mime clips
_NON_CONVERSATIONAL_BLOCK_RE = re.compile(
    r"\b("
    r"surf(?:ing|board)?|skateboard(?:ing)?|snowboard(?:ing)?|ski(?:ing)?|swim(?:ming)?|div(?:e|ing)|"
    r"long jump|high jump|jumping jack|backflip|cartwheel|handstand|somersault|kick(?:ing|box)?|"
    r"punch(?:ing)?|boxing|martial|kung ?fu|karate|taekwondo|wrestl(?:e|ing)|fenc(?:e|ing)|"
    r"squat(?:ting|s)?|push-?ups?|sit-?ups?|pull-?ups?|deadlift|barbell|dumbbell|weightlift|"
    r"kettlebell|plank|burpee|lunge|yoga|pilates|golf|tennis|badminton|basketball|soccer|football|"
    r"baseball|volleyball|bowling|hockey|cricket|archery|ballet|waltz|salsa|tango|breakdance|"
    r"hip.?hop|moonwalk|guitar|air guitar|violin|viola|cello|bass|piano|drum(?:s|ming)?|flute|"
    r"trumpet|saxophone|gaohu|erhu|dj|turntable|sleep(?:ing|y)?|in bed|lying down|lie down|"
    r"crawl(?:ing)?|climb(?:ing)?|ladder|bicycle|bike|motorcycle|driv(?:e|ing)|horse|riding|"
    r"baby|bubble ?gum|putting on (?:a |the )?(?:jacket|coat|shirt|pants|shoe|sock)|shoelace|"
    r"sweep(?:ing)?|mop(?:ping)?|vacuum|cook(?:ing)?|chop(?:ping)?|washing|brush.{0,10}teeth|"
    r"stairs|knocked over|go limp|fall(?:ing)? down|falling over|tumble|texting|smartphone|"
    r"on (?:a |the )?couch|seated|sitting on|chair|bench|toilet|shower|eating|drinking|smoking|"
    r"jog(?:ging)?|sprint(?:ing)?|running|run fast|march(?:ing)?|skip(?:ping)?|hop(?:ping)?|"
    r"slid(?:e|ing)|skat(?:e|ing)|juggle|rope|hula|fishing|rowing|paddle|dig(?:ging)?|shovel|"
    r"hammer|saw(?:ing)?|headbang(?:ing)?"
    r")\b",
    re.I,
)

# High-precision curated act regexes evaluated on clip stem + first sentence only
_WAVE_EXCLUDE_RE = re.compile(r"\b(surf|water|ocean|hair|flag|sword|wand|mic|radio|sound|waveboard)\b", re.I)
_BOW_EXTRA_EXCLUDE_RE = re.compile(r"\b(elbow|rainbow|eyebrow|bowl)\b", re.I)
_POINT_EXCLUDE_RE = re.compile(r"\b(point of|ballet|toe|tiptoe|sword|gun|weapon|knife|rifle)\b", re.I)
_IDLE_EXCLUDE_RE = re.compile(
    r"\b(jump|walk|run|knock|limp|fall|dance|kick|punch|squat|turn around|spin|sit|chair|bed|sleep)\b",
    re.I,
)

_CURATED_ACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "wave",
        re.compile(
            r"\b(?:wave|waving|waves)\b.{0,45}\b(?:hand|hands|arm|arms|hello|hi|bye|goodbye|farewell|greet|crowd|audience)\b"
            r"|\b(?:hand|arm)\s+wav(?:e|ing)\b|\bwav(?:e|ing)\s+(?:hello|hi|goodbye|bye)\b",
            re.I,
        ),
    ),
    ("bow", re.compile(r"\b(bow|bowing|bows|curtsy|salute)\b", re.I)),
    ("shrug", re.compile(r"\b(shrug|shrugging|shrugs)\b", re.I)),
    ("shake_head_no", re.compile(r"\b(shak(?:e|ing|es)\s+(?:his|her|their|the)?\s*head|head\s+shake)\b", re.I)),
    ("nod_emphatic", re.compile(r"\b(nod|nodding|nods)\b", re.I)),
    (
        "think_hand_chin",
        re.compile(
            r"\b(hand.{0,15}chin|chin.{0,15}hand|ponder(?:ing)?|thinking pose|"
            r"rub(?:bing)?\s+(?:his|her|their)?\s*chin|scratch(?:ing)?\s+(?:his|her|their)?\s*head|"
            r"deep in thought)\b",
            re.I,
        ),
    ),
    (
        "point_self",
        re.compile(
            r"\b(point(?:s|ing)?\s+(?:at|to)\s+(?:himself|herself|themselves|self|chest|own)|"
            r"hand(?:s)?\s+(?:on|over|to)\s+(?:his|her|their)?\s*(?:chest|heart))\b",
            re.I,
        ),
    ),
    (
        "point_forward",
        re.compile(
            r"\b(?:point|pointing|points)\b.{0,40}\b(?:finger|hand|arm|forward|ahead|at|left|right|"
            r"direction|away|over there|someone|something|sky|up|down)\b",
            re.I,
        ),
    ),
    ("react_surprised", re.compile(r"\b(surpris(?:e|ed)|startl(?:e|ed)|shock(?:ed)?|gasp(?:ing)?|astonish(?:ed)?)\b", re.I)),
    ("head_tilt_curious", re.compile(r"\b(tilt(?:s|ing)?\s+(?:his|her|their)?\s*head|curious(?:ly)?|head\s+tilt)\b", re.I)),
    (
        "open_palms_explain",
        re.compile(
            r"\b(open\s+(?:palms|arms|hands)|spread(?:s|ing)?\s+(?:his|her|their)?\s*(?:arms|hands)|"
            r"explain(?:ing|s)?|presenting|welcom(?:e|ing)|gestur(?:e|ing)\s+while\s+(?:talk|speak)|"
            r"convers(?:ing|ation)|talk(?:ing)?|speak(?:ing)?|applaud(?:ing)?|clap(?:ping)?)\b",
            re.I,
        ),
    ),
    ("lean_in", re.compile(r"\b(lean(?:s|ing)?\s+(?:forward|in)|listening\s+attentively)\b", re.I)),
    (
        "listen_idle",
        re.compile(
            r"\b(stand(?:s|ing)?\s+(?:still|calmly|quietly|idle|neutral|relaxed|upright)|"
            r"idle\s+stand|waiting\s+calmly)\b",
            re.I,
        ),
    ),
]

# Diverse first-person EN/JA/ZH/ES conversational turns per act for Haru-4B duplex h_t alignment
ACT_DIALOGUE_PROMPTS: dict[str, list[tuple[str, str]]] = {
    "wave": [
        ("en", "Hey there! Hi, nice to meet you!"),
        ("en", "Bye-bye! Take care and see you next time!"),
        ("en", "Can you wave hello? Sure, hi everyone!"),
        ("en", "Hello! I am waving hello to you right now!"),
        ("ja", "こんにちは！はじめまして！手を振りますね、やっほー！"),
        ("zh", "你好呀！很高兴见到你，再见！"),
    ],
    "bow": [
        ("en", "Thank you so much! I truly appreciate your help."),
        ("en", "It is an honor to meet you, please excuse me."),
        ("en", "Could you bow politely? Of course, thank you very much!"),
        ("ja", "ありがとうございます！よろしくお願いいたします。"),
        ("ja", "申し訳ございません、本当にありがとうございます。"),
        ("zh", "非常感谢您的帮助，请多关照！"),
    ],
    "shrug": [
        ("en", "Honestly, I have no idea. Who knows?"),
        ("en", "Hmm, maybe? I really can't say for sure."),
        ("en", "I don't know what happened, I guess we'll see."),
        ("en", "Not sure at all, whatever works for you is fine."),
        ("ja", "うーん、ちょっと分からないなあ。どうなんでしょうね。"),
        ("zh", "说实话我也不太清楚，谁知道呢。"),
    ],
    "nod_emphatic": [
        ("en", "Yes, absolutely! I completely agree with you!"),
        ("en", "Definitely, that makes total sense!"),
        ("en", "Right, exactly! You nailed it."),
        ("en", "Of course, yes, let's do that!"),
        ("ja", "うん、まさにその通り！賛成です！"),
        ("zh", "对对对，完全同意，说得太对了！"),
    ],
    "shake_head_no": [
        ("en", "No, definitely not. I don't think that's right."),
        ("en", "Nope, sorry, I disagree completely."),
        ("en", "No way, I would never do that."),
        ("en", "That's not true at all, no."),
        ("ja", "いや、それは違うと思います。ううん、違います。"),
        ("zh", "不不不，不是这样的，我不同意。"),
    ],
    "think_hand_chin": [
        ("en", "Hmm, let me think about that for a second..."),
        ("en", "That's a really interesting question, let me ponder it."),
        ("en", "Wait, let me carefully figure this out..."),
        ("en", "Hold on, I'm trying to remember the exact details."),
        ("ja", "うーん、ちょっと考えさせてくださいね…どうかな。"),
        ("zh", "嗯，让我想一想这个问题……"),
    ],
    "point_forward": [
        ("en", "Look right over there in front of you!"),
        ("en", "See that over on the side? Right there!"),
        ("en", "You should check out that direction over there."),
        ("en", "Can you point over there? Yes, right ahead!"),
        ("ja", "ほら、あっちを見て！目の前のあそこですよ！"),
        ("zh", "你看那边，就在正前方！"),
    ],
    "point_self": [
        ("en", "That was me! I personally love doing that."),
        ("en", "Wait, you mean me? Yes, I'm the one!"),
        ("en", "From my own point of view, I feel really proud."),
        ("en", "Speaking for myself, I really enjoy this."),
        ("ja", "私自身はそう思いますよ。えっ、私のこと？"),
        ("zh", "是我呀，我自己非常喜欢这个！"),
    ],
    "open_palms_explain": [
        ("en", "So basically, here is how the whole thing works."),
        ("en", "Welcome! Let me walk you through the big picture."),
        ("en", "On one hand we have this, and on the other hand that."),
        ("en", "That's awesome, bravo! Let me explain why."),
        ("ja", "つまりですね、こういう仕組みになっているんです。ようこそ！"),
        ("zh", "简单来说，整件事是这样的，欢迎大家！"),
    ],
    "react_surprised": [
        ("en", "Wait, what?! Really?! No way, I'm shocked!"),
        ("en", "Whoa! That completely caught me off guard!"),
        ("en", "Oh my goodness, seriously?! I can't believe it!"),
        ("en", "Gasp! Are you kidding me right now?!"),
        ("ja", "えっ、本当ですか？！びっくりした！信じられない！"),
        ("zh", "天哪！真的吗？！太让人惊讶了！"),
    ],
    "head_tilt_curious": [
        ("en", "Huh? What do you mean by that?"),
        ("en", "Wait, really? I'm curious to hear more."),
        ("en", "Oh, that's intriguing, how does that work?"),
        ("en", "Tell me more, I'm genuinely curious!"),
        ("ja", "えっ、どういうこと？もっと詳しく聞かせて！"),
        ("zh", "咦？这是什么意思？好好奇呀！"),
    ],
    "lean_in": [
        ("en", "Ooh, tell me everything, I'm listening closely!"),
        ("en", "Wait, go on, I want to hear the rest of the story."),
        ("en", "Really? Lean in and tell me the secret!"),
        ("en", "I'm all ears, keep going!"),
        ("ja", "それでそれで？もっと聞かせて、気になってきました！"),
        ("zh", "然后呢？快告诉我，我在认真听呢！"),
    ],
    "listen_idle": [
        ("en", "Mm-hmm, I'm here listening quietly."),
        ("en", "Go ahead, take your time, I'm listening."),
        ("en", "Standing calmly and listening attentively."),
        ("ja", "はい、ゆっくりどうぞ。静かに聞いていますよ。"),
        ("zh", "嗯，我在安静地听你说。"),
        ("es", "Claro, te escucho con calma."),
    ],
    "beat_subtle": [
        ("en", "Yeah, I think that's a nice way to look at it."),
        ("en", "Sure, we can talk about whatever you like today."),
        ("ja", "そうですね、そういう見方もいいと思いますよ。"),
        ("zh", "嗯，我觉得这样看也挺不错的。"),
        ("es", "Sí, me parece una buena idea."),
        ("en", "Right, let's chat about how your day is going."),
    ],
    "beat_emphatic": [
        ("en", "This is super important, you really need to hear this!"),
        ("en", "I am so excited about how amazing this turned out!"),
        ("ja", "ここが本当に大事なポイントなんです！すごいですよね！"),
        ("zh", "这一点非常关键，真的太棒了！"),
        ("es", "¡Esto es súper importante, qué increíble!"),
        ("en", "Definitely pay close attention to this part!"),
    ],
}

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


def _first_sentence(text: str, max_chars: int = 180) -> str:
    clean = " ".join((text or "").strip().split())
    if not clean:
        return ""
    part = re.split(r"[.!?\n]", clean, maxsplit=1)[0].strip()
    return (part or clean)[:max_chars]


def infer_curated_act(caption: str, subset: str = "", raw_stem: str = "") -> int | None:
    """High-precision curated act tagger rejecting sports, music, floor, and prop clips.

    Returns an `ACT_TAG_TO_IDX` integer for verified conversational acting clips, or `None` to reject.
    """
    sub_l = subset.strip().lower()
    if sub_l == "music":
        return None
    full = f"{raw_stem.replace('_', ' ')} {caption}".strip()
    if _NON_CONVERSATIONAL_BLOCK_RE.search(full):
        return None

    head = f"{raw_stem.replace('_', ' ')} . {_first_sentence(caption)}".strip()
    for tag, pat in _CURATED_ACT_PATTERNS:
        if not pat.search(head):
            continue
        if tag == "wave" and _WAVE_EXCLUDE_RE.search(full):
            continue
        if tag == "bow" and (_BOW_NON_GREETING_RE.search(full) or _BOW_EXTRA_EXCLUDE_RE.search(full)):
            continue
        if tag == "point_forward" and _POINT_EXCLUDE_RE.search(full):
            continue
        if tag == "listen_idle" and _IDLE_EXCLUDE_RE.search(full):
            continue
        if tag == "lean_in" and re.search(r"\b(against|wall|back|surf|chair|table|railing)\b", full, re.I):
            continue
        return ACT_TAG_TO_IDX[tag]
    return None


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


def _check_upright_and_clean(
    motion_30hz: torch.Tensor,
    profile_name: str = "full_body_52",
    max_root_yaw_range_deg: float = 0.0,
) -> bool:
    if not torch.isfinite(motion_30hz).all():
        return False
    profile = get_vrm_profile(profile_name)
    r6, hips, _ = unpack_motion_vector(motion_30hz, profile)
    mats = rot6d_to_matrix(r6)
    fk = forward_kinematics(mats, profile, hips_delta_pos=hips)  # (T, J, 3)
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

    # Optional root yaw stability check for curated conversational clips (reject spinning/walking away)
    if max_root_yaw_range_deg > 0.0 and mats.shape[0] >= 4:
        # Forward vector (+Z) rotated by root hips matrix -> atan2(x, z)
        fwd = mats[:, idx_hips, :, 2]  # (T, 3)
        yaws = torch.rad2deg(torch.atan2(fwd[:, 0], fwd[:, 2]))
        dy = torch.remainder(yaws - yaws[0:1] + 180.0, 360.0) - 180.0
        if float((dy.max() - dy.min()).item()) > max_root_yaw_range_deg:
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
    subsets: tuple[str, ...] | None = None,
    out_dir: Path = Path("data/motionx_vrm"),
    max_clips: int = 4000,
    min_frames: int = 32,
    max_frames: int = 600,
    local_files_only: bool = False,
    backend: str = "auto",
    curated: bool = False,
    max_per_act: int = 600,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    if subsets is None:
        subsets = CURATED_SUBSETS if curated else DEFAULT_SUBSETS
    elif curated:
        subsets = tuple(s for s in subsets if s.strip().lower() != "music")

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

    # 2. Index clips & semantic captions across subsets
    priority_items: list[tuple[str, str, str, str | None, str, int]] = []
    regular_items: list[tuple[str, str, str, str | None, str, int]] = []
    per_act_buckets: dict[int, list[tuple[str, str, str, str | None, str, int]]] = {}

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
                if curated:
                    c_act = infer_curated_act(caption, subset=sub, raw_stem=raw_stem)
                    if c_act is None:
                        continue
                    entry = (sub, npy_name, caption, pos_name, f"{sub}__{_safe_stem(npy_name)}", c_act)
                    per_act_buckets.setdefault(c_act, []).append(entry)
                else:
                    act_id = infer_act_from_caption(caption, subset=sub)
                    entry = (sub, npy_name, caption, pos_name, f"{sub}__{_safe_stem(npy_name)}", act_id)
                    if act_id != ACT_TAG_TO_IDX["beat_subtle"]:
                        priority_items.append(entry)
                    else:
                        regular_items.append(entry)

    if curated:
        selected: list[tuple[str, str, str, str | None, str, int]] = []
        bucket_summary: dict[str, int] = {}
        for act_id, items in sorted(per_act_buckets.items()):
            if max_per_act > 0 and len(items) > max_per_act:
                stride = max(1, len(items) // max_per_act)
                chosen = items[::stride][:max_per_act]
            else:
                chosen = items
            selected.extend(chosen)
            bucket_summary[ACT_TAGS[act_id]] = len(chosen)
        if max_clips > 0:
            selected = selected[:max_clips]
        print(
            f"[Motion-X++ CURATED] Selected {len(selected)} clean conversational clips | "
            f"per_act={bucket_summary}",
            flush=True,
        )
    else:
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
        f"[Motion-X++] Total selected={len(selected)} (pending={len(pending)}, curated={curated})",
        flush=True,
    )

    backbone = None
    dialogue_bank: dict[int, np.ndarray] = {}
    sil_lat_fp16: np.ndarray | None = None
    if pending:
        print(f"[Motion-X++] Loading frozen Haru-4B (backend={backend}) for duplex h_t extraction...", flush=True)
        backbone = create_haru_feature_backbone(backend=backend)
        if curated:
            sil_lat_fp16 = backbone.get_scaled_silence_latent()
            for tag_name, prompts in ACT_DIALOGUE_PROMPTS.items():
                if tag_name not in ACT_TAG_TO_IDX:
                    continue
                embs = [backbone.extract_dialogue_hidden(txt, lang=lg) for lg, txt in prompts]
                dialogue_bank[ACT_TAG_TO_IDX[tag_name]] = np.stack(embs, axis=0).astype(np.float16)
            sample_n = float(np.linalg.norm(next(iter(dialogue_bank.values()))[0].astype(np.float32)))
            print(
                f"[Motion-X++] Precomputed {len(dialogue_bank)} multilingual first-person dialogue banks "
                f"(sample L2 norm={sample_n:.1f})",
                flush=True,
            )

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
        for idx, (sub, npy_name, caption, pos_name, out_stem, act_id) in enumerate(pending, start=1):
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
                if not _check_upright_and_clean(
                    motion_30hz,
                    "full_body_52",
                    max_root_yaw_range_deg=60.0 if curated else 0.0,
                ):
                    skipped += 1
                    continue

                pose_snippet = ""
                if pos_name is not None:
                    pose_snippet = _extract_pose_summary(open_pos[sub].read(pos_name))
                full_caption = f"{caption} {pose_snippet}".strip() if pose_snippet else caption
                emb_text = _first_sentence(caption) if curated else full_caption

                if emb_text in emb_cache:
                    cap_emb = emb_cache[emb_text]
                else:
                    assert backbone is not None
                    cap_emb = (
                        backbone.extract_dialogue_hidden(emb_text, lang="en")
                        if curated
                        else backbone.extract_text_embedding(emb_text)
                    )
                    if len(emb_cache) < 8192:
                        emb_cache[emb_text] = cap_emb

                emo_30 = retarget_flame_to_vrm_expressions(flame_top10_30, is_arkit_52=False).numpy()
                emo_75 = emo_30.reshape(n_ticks, VRM_SUBFRAMES_PER_TICK, 5).mean(axis=1)
                flame_75 = flame_top10_30.reshape(n_ticks, VRM_SUBFRAMES_PER_TICK, 10).mean(axis=1)
                face_30, has_face = canonicalize_face_features(
                    num_frames_30hz=n_ticks * VRM_SUBFRAMES_PER_TICK,
                    emotion_5=emo_30,
                    flame_top10=flame_top10_30,
                )
                act_hist[ACT_TAGS[act_id]] += 1

                va_75 = np.zeros((n_ticks, 2), dtype=np.float16)
                va_75[:, 0] = (0.8 * emo_75[:, 0] + 0.3 * emo_75[:, 3] - 0.8 * emo_75[:, 1] - 0.8 * emo_75[:, 2]).astype(np.float16)
                va_75[:, 1] = (0.6 * emo_75[:, 0] + 0.8 * emo_75[:, 1] + 0.8 * emo_75[:, 4] - 0.4 * emo_75[:, 3]).astype(np.float16)

                payload: dict[str, np.ndarray] = dict(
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
                if curated and act_id in dialogue_bank:
                    payload["dialogue_embs"] = dialogue_bank[act_id]
                if curated and sil_lat_fp16 is not None:
                    payload["silence_audio_latent"] = sil_lat_fp16

                tmp_path = out_dir / f".{out_stem}.tmp.npz"
                np.savez_compressed(tmp_path, **payload)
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
    parser.add_argument("--subsets", nargs="+", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/motionx_vrm"))
    parser.add_argument("--max-clips", type=int, default=4000)
    parser.add_argument("--curated", action="store_true", help="Strict conversational curation + duplex dialogue_embs")
    parser.add_argument("--max-per-act", type=int, default=600)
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
        subsets=tuple(args.subsets) if args.subsets else None,
        out_dir=args.out_dir,
        max_clips=args.max_clips,
        local_files_only=args.local_only,
        backend=args.backend,
        curated=args.curated,
        max_per_act=args.max_per_act,
    )


if __name__ == "__main__":
    main()
