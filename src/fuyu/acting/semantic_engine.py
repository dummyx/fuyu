"""Real Pretrained Semantic Emotion & Communicative Act Engine.

Replaces hardcoded/random emotions with two real pretrained neural models running locally:
1. Acoustic Speech Emotion Recognition (`superb/wav2vec2-base-superb-er`) on sliding 24 kHz
   audio windows (resampled to 16 kHz) of BOTH Haru's speech AND the user's speech (for
   empathetic listening reactions).
2. Text Emotion Classification (`j-hartmann/emotion-english-distilroberta-base`) on Haru's
   live generated transcript, combined with multilingual English/Japanese discourse-act cues.

Used BOTH:
- Offline during BEAT2 dataset preparation (`prepare_beat2.py`) to create ground-truth
  frame-aligned emotion & valence/arousal supervision targets.
- Online during live duplex streaming (in a non-blocking background worker thread so
  Haru-4B's 7.5 Hz audio loop never stalls!).
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import resample_poly

from fuyu.vrm.protocol import DuplexState
from fuyu.vrm.spec import EMOTION_PRESETS, HARU_SAMPLE_RATE

SER_MODEL_ID = "superb/wav2vec2-base-superb-er"
TEXT_EMO_MODEL_ID = "AnasAlokla/multilingual_go_emotions"
ENGLISH_TEXT_EMO_MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"

# Multilingual (EN + JA + ZH + ES) discourse act patterns for real-time semantic gesture selection
_DISCOURSE_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "wave",
        re.compile(
            r"\b(hello|hi|hey|goodbye|bye|see you|nice to meet|hola|adi[oó]s|chao|hasta luego)\b"
            r"|こんにちは|おはよう|こんばんは|バイバイ|またね|你好|嗨|再见|拜拜",
            re.I,
        ),
    ),
    (
        "bow",
        re.compile(
            r"\b(thank you|thanks|sorry|apologize|excuse me|appreciate|gracias|perd[oó]n|lo siento|disculpa)\b"
            r"|ありがとう|すみません|ごめん|申し訳|谢谢|感谢|对不起|抱歉",
            re.I,
        ),
    ),
    (
        "shake_head_no",
        re.compile(
            r"\b(no|nope|not really|never|don't think|disagree|wrong|nunca|tampoco|no creo)\b"
            r"|いや|ううん|違う|ちがう|無理|ダメ|不行|不是|不对|没有|不同意",
            re.I,
        ),
    ),
    (
        "shrug",
        re.compile(
            r"\b(i don't know|not sure|maybe|perhaps|who knows|hard to say|quiz[aá]s?|tal vez|no s[eé])\b"
            r"|わからない|さあ|どうかな|たぶん|不知道|不确定|也许|可能吧|说不准",
            re.I,
        ),
    ),
    (
        "think_hand_chin",
        re.compile(
            r"\b(hmm|let me think|interesting|wonder|suppose|interesante|déjame pensar|me pregunto)\b"
            r"|うーん|そうですね|なんだろう|考えて|嗯|让我想想|有意思|我觉得吧",
            re.I,
        ),
    ),
    (
        "nod_emphatic",
        re.compile(
            r"\b(yes|yeah|totally|exactly|definitely|of course|agreed|right!|s[ií]|claro|exacto|por supuesto)\b"
            r"|うん|はい|たしかに|なるほど|そうそう|わかる|是的|对啊|没错|当然|确实",
            re.I,
        ),
    ),
    (
        "point_self",
        re.compile(
            r"\b(i think|i feel|for me|personally|myself|yo creo|para m[ií]|personalmente)\b"
            r"|私は|僕は|個人的には|我觉得|对我来说|我自己",
            re.I,
        ),
    ),
    (
        "head_tilt_curious",
        re.compile(
            r"\?|？|\b(really|why|how come|what do you mean|en serio|por qu[eé]|c[oó]mo)\b"
            r"|えっ|なんで|どうして|本当|真的吗|为什么|怎么回事",
            re.I,
        ),
    ),
]


@dataclass
class SemanticSignal:
    """Real neural emotion + valence/arousal + communicative act prediction."""

    emotion: dict[str, float]  # VRM 1.0 presets: happy, angry, sad, relaxed, surprised
    valence: float  # [-1, 1]
    arousal: float  # [-1, 1]
    act_tag: str
    act_confidence: float


def _map_ser_scores(scores: dict[str, float]) -> dict[str, float]:
    happy = scores.get("hap", scores.get("happy", scores.get("joy", 0.0)))
    angry = scores.get("ang", scores.get("angry", scores.get("anger", 0.0)))
    sad = scores.get("sad", scores.get("sadness", 0.0))
    neu = scores.get("neu", scores.get("neutral", scores.get("calm", 0.0)))
    surprised = scores.get("sur", scores.get("surprised", scores.get("surprise", 0.0)))
    return {
        "happy": float(np.clip(happy, 0.0, 1.0)),
        "angry": float(np.clip(angry, 0.0, 1.0)),
        "sad": float(np.clip(sad, 0.0, 1.0)),
        "relaxed": float(np.clip(0.55 * neu, 0.0, 1.0)),
        "surprised": float(np.clip(surprised, 0.0, 1.0)),
    }


def _map_text_scores(scores: dict[str, float]) -> dict[str, float]:
    happy = (
        scores.get("joy", 0.0)
        + scores.get("happiness", 0.0)
        + scores.get("amusement", 0.0)
        + scores.get("excitement", 0.0)
        + scores.get("love", 0.0)
        + scores.get("gratitude", 0.0)
        + scores.get("optimism", 0.0)
        + scores.get("admiration", 0.0)
        + scores.get("pride", 0.0)
    )
    angry = (
        scores.get("anger", 0.0)
        + scores.get("annoyance", 0.0)
        + scores.get("disapproval", 0.0)
        + 0.6 * scores.get("disgust", 0.0)
    )
    sad = (
        scores.get("sadness", 0.0)
        + scores.get("disappointment", 0.0)
        + scores.get("grief", 0.0)
        + scores.get("remorse", 0.0)
        + scores.get("embarrassment", 0.0)
    )
    relaxed = (
        0.55 * scores.get("neutral", 0.0)
        + 0.7 * scores.get("calm", 0.0)
        + 0.6 * scores.get("relief", 0.0)
        + 0.4 * scores.get("approval", 0.0)
        + 0.5 * scores.get("caring", 0.0)
    )
    surprised = (
        scores.get("surprise", 0.0)
        + 0.45 * scores.get("fear", 0.0)
        + 0.45 * scores.get("realization", 0.0)
        + 0.35 * scores.get("curiosity", 0.0)
        + 0.3 * scores.get("confusion", 0.0)
        + 0.3 * scores.get("nervousness", 0.0)
    )
    return {
        "happy": float(np.clip(happy, 0.0, 1.0)),
        "angry": float(np.clip(angry, 0.0, 1.0)),
        "sad": float(np.clip(sad, 0.0, 1.0)),
        "relaxed": float(np.clip(relaxed, 0.0, 1.0)),
        "surprised": float(np.clip(surprised, 0.0, 1.0)),
    }


def _neutral_signal() -> SemanticSignal:
    return SemanticSignal(
        emotion={"happy": 0.08, "angry": 0.0, "sad": 0.0, "relaxed": 0.35, "surprised": 0.0},
        valence=0.15,
        arousal=0.05,
        act_tag="listen_idle",
        act_confidence=0.8,
    )


def _compute_va(emo: dict[str, float]) -> tuple[float, float]:
    valence = (
        0.9 * emo["happy"]
        + 0.45 * emo["relaxed"]
        + 0.15 * emo["surprised"]
        - 0.85 * emo["angry"]
        - 0.9 * emo["sad"]
    )
    arousal = (
        0.65 * emo["happy"]
        + 0.9 * emo["angry"]
        + 0.85 * emo["surprised"]
        - 0.55 * emo["sad"]
        - 0.45 * emo["relaxed"]
    )
    return float(np.clip(valence, -1.0, 1.0)), float(np.clip(arousal, -1.0, 1.0))


class RealSemanticEmotionEngine:
    """Fuses pretrained Acoustic SER (Wav2Vec2) + Text Emotion (DistilRoBERTa) locally."""

    def __init__(
        self,
        device: str = "auto",
        load_audio_ser: bool = True,
        load_text_emo: bool = True,
        ser_model_id: str = SER_MODEL_ID,
        text_model_id: str = TEXT_EMO_MODEL_ID,
    ) -> None:
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.ser_extractor = None
        self.ser_model = None
        self.text_tokenizer = None
        self.text_model = None

        from transformers import (
            AutoFeatureExtractor,
            AutoModelForAudioClassification,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        if load_audio_ser:
            self.ser_extractor = AutoFeatureExtractor.from_pretrained(ser_model_id)
            self.ser_model = AutoModelForAudioClassification.from_pretrained(ser_model_id).to(
                self.device
            )
            self.ser_model.eval()

        if load_text_emo:
            try:
                self.text_tokenizer = AutoTokenizer.from_pretrained(text_model_id)
                self.text_model = AutoModelForSequenceClassification.from_pretrained(
                    text_model_id
                ).to(self.device)
            except Exception:
                if text_model_id == ENGLISH_TEXT_EMO_MODEL_ID:
                    raise
                # Automatic offline fallback to cached English DistilRoBERTa emotion model
                self.text_tokenizer = AutoTokenizer.from_pretrained(ENGLISH_TEXT_EMO_MODEL_ID)
                self.text_model = AutoModelForSequenceClassification.from_pretrained(
                    ENGLISH_TEXT_EMO_MODEL_ID
                ).to(self.device)
            self.text_model.eval()

        # Rolling state for live non-blocking async inference
        self._lock = threading.Lock()
        self._latest = _neutral_signal()
        self._busy = False
        self._has_updated = False

    @property
    def has_updated(self) -> bool:
        """Whether at least one async background inference has completed."""
        with self._lock:
            return self._has_updated

    @torch.no_grad()
    def predict_audio_emotion(
        self,
        audio_pcm: np.ndarray,
        sample_rate: int = HARU_SAMPLE_RATE,
    ) -> dict[str, float]:
        """Run pretrained Wav2Vec2 SER on mono audio -> VRM 1.0 emotion weights."""
        if self.ser_model is None or self.ser_extractor is None:
            return {k: 0.0 for k in EMOTION_PRESETS}
        arr = self.predict_audio_emotions_batch([audio_pcm], sample_rate=sample_rate, batch_size=1)
        return {k: float(arr[0, i]) for i, k in enumerate(EMOTION_PRESETS)}

    @torch.no_grad()
    def predict_audio_emotions_batch(
        self,
        audio_windows: list[np.ndarray],
        sample_rate: int = HARU_SAMPLE_RATE,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Batched Wav2Vec2 SER over many sliding audio windows -> `(N, 5)` float32."""
        n = len(audio_windows)
        out = np.zeros((n, len(EMOTION_PRESETS)), dtype=np.float32)
        if n == 0 or self.ser_model is None or self.ser_extractor is None:
            return out

        neutral_vec = np.array([0.05, 0.0, 0.0, 0.35, 0.0], dtype=np.float32)
        min_len = int(0.25 * sample_rate)
        active_idx: list[int] = []
        active_wavs: list[np.ndarray] = []

        for i, raw in enumerate(audio_windows):
            wav = np.asarray(raw, dtype=np.float32).reshape(-1)
            if wav.size < min_len or float(np.sqrt(np.mean(wav**2))) < 0.006:
                out[i] = neutral_vec
                continue
            if sample_rate != 16000:
                wav = resample_poly(wav, 16000, sample_rate).astype(np.float32)
            active_idx.append(i)
            active_wavs.append(wav)

        if not active_wavs:
            return out

        id2label = self.ser_model.config.id2label
        for start in range(0, len(active_wavs), max(1, batch_size)):
            chunk = active_wavs[start : start + batch_size]
            inputs = self.ser_extractor(
                chunk, sampling_rate=16000, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            probs_batch = torch.softmax(self.ser_model(**inputs).logits, dim=-1).cpu().numpy()
            for offset, probs in enumerate(probs_batch):
                scores = {str(id2label[c]).lower(): float(probs[c]) for c in range(len(probs))}
                mapped = _map_ser_scores(scores)
                out[active_idx[start + offset]] = [mapped[k] for k in EMOTION_PRESETS]

        return out

    @torch.no_grad()
    def predict_text_emotion(self, text: str) -> dict[str, float]:
        """Run pretrained multilingual text emotion classifier -> VRM 1.0 emotion weights."""
        if self.text_model is None or self.text_tokenizer is None or not text.strip():
            return {k: 0.0 for k in EMOTION_PRESETS}
        arr = self.predict_text_emotions_batch([text], batch_size=1)
        return {k: float(arr[0, i]) for i, k in enumerate(EMOTION_PRESETS)}

    @torch.no_grad()
    def predict_text_emotions_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Deduplicated, batched multilingual text emotion inference -> `(N, 5)` float32."""
        n = len(texts)
        out = np.zeros((n, len(EMOTION_PRESETS)), dtype=np.float32)
        if n == 0 or self.text_model is None or self.text_tokenizer is None:
            return out

        unique_texts: list[str] = []
        text_to_uid: dict[str, int] = {}
        item_uids: list[int] = [-1] * n
        for i, raw in enumerate(texts):
            norm = raw.strip()[-256:]
            if not norm:
                continue
            uid = text_to_uid.get(norm)
            if uid is None:
                uid = len(unique_texts)
                text_to_uid[norm] = uid
                unique_texts.append(norm)
            item_uids[i] = uid

        if not unique_texts:
            return out

        unique_vecs = np.zeros((len(unique_texts), len(EMOTION_PRESETS)), dtype=np.float32)
        is_multilabel = (
            getattr(self.text_model.config, "problem_type", None) == "multi_label_classification"
        )
        id2label = self.text_model.config.id2label

        for start in range(0, len(unique_texts), max(1, batch_size)):
            chunk = unique_texts[start : start + batch_size]
            enc = self.text_tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.text_model(**enc).logits
            probs_batch = (
                torch.sigmoid(logits) if is_multilabel else torch.softmax(logits, dim=-1)
            ).cpu().numpy()
            for offset, probs in enumerate(probs_batch):
                scores = {str(id2label[c]).lower(): float(probs[c]) for c in range(len(probs))}
                mapped = _map_text_scores(scores)
                unique_vecs[start + offset] = [mapped[k] for k in EMOTION_PRESETS]

        for i, uid in enumerate(item_uids):
            if uid >= 0:
                out[i] = unique_vecs[uid]
        return out

    def infer_signal(
        self,
        model_audio_window: np.ndarray,
        user_audio_window: np.ndarray,
        recent_text: str,
        duplex_state: DuplexState,
    ) -> SemanticSignal:
        """Synchronously compute fused acoustic + textual emotion and semantic communicative act."""
        # Speaking: analyze Haru's voice + Haru's words; Listening: empathetic SER on user's voice
        if duplex_state == DuplexState.SPEAKING:
            aud_emo = self.predict_audio_emotion(model_audio_window)
            txt_emo = self.predict_text_emotion(recent_text)
            has_text = bool(recent_text.strip())
            fused = {
                k: float(
                    np.clip(
                        (0.45 * aud_emo[k] + 0.55 * txt_emo[k]) if has_text else aud_emo[k],
                        0.0,
                        1.0,
                    )
                )
                for k in EMOTION_PRESETS
            }
        else:
            # Empathetic active listening: mirror user's emotional tone softly
            usr_emo = self.predict_audio_emotion(user_audio_window)
            fused = {
                "happy": float(np.clip(0.75 * usr_emo["happy"], 0.0, 1.0)),
                "angry": float(np.clip(0.25 * usr_emo["angry"], 0.0, 1.0)),
                "sad": float(np.clip(0.65 * usr_emo["sad"], 0.0, 1.0)),
                "relaxed": float(np.clip(max(0.25, usr_emo["relaxed"]), 0.0, 1.0)),
                "surprised": float(np.clip(0.8 * usr_emo["surprised"], 0.0, 1.0)),
            }

        valence, arousal = _compute_va(fused)
        act_tag, conf = self._select_act_tag(recent_text, duplex_state, fused, arousal)
        return SemanticSignal(
            emotion=fused,
            valence=valence,
            arousal=arousal,
            act_tag=act_tag,
            act_confidence=conf,
        )

    def _select_act_tag(
        self,
        recent_text: str,
        duplex_state: DuplexState,
        emo: dict[str, float],
        arousal: float,
    ) -> tuple[str, float]:
        if duplex_state == DuplexState.INTERRUPTED:
            return "interrupt_yield", 0.92

        if duplex_state == DuplexState.BACKCHANNEL:
            return ("react_surprised", 0.85) if emo["surprised"] > 0.45 else ("nod_backchannel", 0.88)

        if duplex_state == DuplexState.LISTENING:
            if emo["surprised"] > 0.45:
                return "react_surprised", 0.82
            if arousal > 0.35:
                return "lean_in", 0.78
            return "listen_idle", 0.85

        # Speaking state: check semantic discourse cues on the latest generated phrase
        tail = recent_text[-80:]
        for tag, pattern in _DISCOURSE_RULES:
            if pattern.search(tail):
                return tag, 0.88

        if emo["surprised"] > 0.5:
            return "react_surprised", 0.84
        if arousal > 0.35 or emo["happy"] > 0.55 or emo["angry"] > 0.45:
            return "beat_emphatic", 0.80
        return "open_palms_explain", 0.76

    def trigger_async_update(
        self,
        model_audio_window: np.ndarray,
        user_audio_window: np.ndarray,
        recent_text: str,
        duplex_state: DuplexState,
    ) -> SemanticSignal:
        """Non-blocking live update: returns latest signal immediately and refreshes in background."""
        with self._lock:
            current = self._latest
            if self._busy:
                return current
            self._busy = True

        m_copy = model_audio_window.copy()
        u_copy = user_audio_window.copy()

        def _worker() -> None:
            try:
                sig = self.infer_signal(m_copy, u_copy, recent_text, duplex_state)
                with self._lock:
                    self._latest = sig
                    self._has_updated = True
            finally:
                with self._lock:
                    self._busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return current
