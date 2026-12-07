"""Real backbones around `higurashi-ai/Haru-4B` (Apple Silicon MLX + PyTorch + Mock).

Haru-4B runs natively at 7.5 Hz (3,200 audio samples @ 24 kHz per 133.33 ms frame),
summing {user_audio_latent_t, model_audio_latent_{t-1}, model_text_{t-1}} into a
single Qwen3.5-4B backbone position (`hidden_size = 2560`).

Backends provided:
1. `HaruMLXBackbone` (Recommended on Apple Silicon macOS):
   Wraps official `haru_mlx` (`higurashi-ai/Haru`) on Apple Metal, capturing the
   EXACT real 7.5 Hz hidden state `h_t` (2560-D), normalized `model_audio_latent` (64-D),
   `user_audio_latent` (64-D), 24 kHz audio PCM, and detokenized text. Also provides
   fast parallel prefill `extract_sequence_features()` for offline BEAT2 training prep.
2. `Haru4BBackbone`: PyTorch wrapper for CUDA hosts with `higurashi-ai/Haru` (`haru`).
3. `MockHaruBackbone`: Lightweight offline stand-in for headless CI tests.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from fuyu.vrm.spec import HARU_FRAME_SAMPLES, HARU_SAMPLE_RATE

DEFAULT_CHARACTER_CARD = (
    "You are the person described below, talking with the other person by voice.\n"
    "[Your Persona]\n"
    "Fuyu is friendly, observant, and easygoing, speaking in a warm, natural conversational voice. "
    "She reacts honestly to what the other person says, asks curious follow-up questions, and laughs easily.\n"
    "[Your Name]\n"
    "Fuyu\n"
    "[Your Gender]\n"
    "female\n"
    "[Your Backchannels]\n"
    "moderate\n"
    "[Relationship]\n"
    "Fuyu and the other person have just met and are having a relaxed voice chat.\n"
    "[Situation]\n"
    "The two are chatting naturally for the first time. Start by greeting each other, "
    "listening attentively, and letting the conversation flow with questions and natural reactions."
)


def _load_official_haru_card(lang: str) -> dict[str, Any] | None:
    for pkg in ("haru_mlx", "haru"):
        try:
            card_path = resources.files(pkg) / "assets" / "cards" / f"{lang}.json"
            data = json.loads(card_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                first = next(iter(data.values()))
                if isinstance(first, dict):
                    return dict(first)
        except Exception:
            continue
    return None


def get_builtin_character_cards() -> dict[str, dict[str, str]]:
    """Return multilingual character card presets formatted in Haru-4B's official card syntax."""
    en_base = _load_official_haru_card("en") or {}
    ja_base = _load_official_haru_card("ja") or {}
    zh_base = _load_official_haru_card("zh") or {}
    es_base = _load_official_haru_card("es") or {}

    specs: list[tuple[str, str, str, dict[str, Any]]] = [
        (
            "fuyu_en",
            "Fuyu (English · First-Time Chat)",
            "en",
            {
                **en_base,
                "name": "Fuyu",
                "gender": "female",
                "backchannel": "mid",
                "relationship": en_base.get(
                    "relationship", "Fuyu and the other person have never met before."
                ).replace("Haru", "Fuyu"),
                "situation": en_base.get(
                    "situation",
                    "The two are meeting for the first time and just chatting naturally, "
                    "starting by introducing themselves with questions and quick reactions.",
                ).replace("Haru", "Fuyu"),
                "persona": en_base.get(
                    "persona",
                    "Friendly, observant, and emotionally expressive in real-time spoken dialogue.",
                ).replace("Haru", "Fuyu"),
            },
        ),
        (
            "fuyu_ja",
            "フユ (日本語 · 初対面トーク)",
            "ja",
            {
                **ja_base,
                "name": "フユ",
                "gender": "female",
                "backchannel": "mid",
                "relationship": ja_base.get("relationship", "フユと相手は初対面。").replace(
                    "ハル", "フユ"
                ),
                "situation": ja_base.get(
                    "situation",
                    "初対面で自由に雑談している。最初に自己紹介をしてから、質問や相槌を交えて自然に会話を続ける。",
                ).replace("ハル", "フユ"),
                "persona": ja_base.get(
                    "persona",
                    "明るく親しみやすく、相手の話に共感しながら自然にリアクションする話し相手。",
                ).replace("ハル", "フユ"),
            },
        ),
        (
            "fuyu_zh",
            "冬 (中文 · 初次聊天)",
            "zh",
            {
                **zh_base,
                "name": "冬",
                "gender": "female",
                "backchannel": "mid",
                "relationship": zh_base.get("relationship", "冬和对方是第一次见面。").replace(
                    "Haru", "冬"
                ),
                "situation": zh_base.get(
                    "situation",
                    "两个人初次见面，随意地聊天，先做个自我介绍，然后互相提问和自然接话。",
                ).replace("Haru", "冬"),
                "persona": zh_base.get(
                    "persona",
                    "温暖、细心、富有情感表现力的实时语音对话伙伴。",
                ).replace("Haru", "冬"),
            },
        ),
        (
            "fuyu_es",
            "Fuyu (Español · Charla Natural)",
            "es",
            {
                **es_base,
                "name": "Fuyu",
                "gender": "female",
                "backchannel": "mid",
                "relationship": es_base.get(
                    "relationship", "Fuyu y la otra persona acaban de conocerse."
                ).replace("Haru", "Fuyu"),
                "situation": es_base.get(
                    "situation",
                    "Están charlando por primera vez de forma relajada, presentándose y haciéndose preguntas.",
                ).replace("Haru", "Fuyu"),
                "persona": es_base.get(
                    "persona",
                    "Compañera de conversación amable, atenta y emocionalmente expresiva.",
                ).replace("Haru", "Fuyu"),
            },
        ),
        (
            "fuyu_calm_en",
            "Fuyu (English · Calm Mentor)",
            "en",
            {
                "name": "Fuyu",
                "persona": "Calm, thoughtful mentor who listens carefully, speaks at a steady pace, and explains ideas clearly without interrupting.",
                "gender": "female",
                "backchannel": "low",
                "relationship": "Fuyu is a friendly mentor chatting one-on-one with the other person.",
                "situation": "A relaxed voice conversation where the other person shares what they are working on and Fuyu listens, asks clarifying questions, and offers thoughtful feedback.",
            },
        ),
    ]

    templates: dict[str, Any] | None = None
    render_fn = None
    for mod_name in ("haru_mlx.prompt", "haru.prompt"):
        try:
            import importlib

            p_mod = importlib.import_module(mod_name)
            templates = p_mod.card_templates().get("templates", {})
            render_fn = p_mod.render_card
            break
        except Exception:
            continue

    cards: dict[str, dict[str, str]] = {}
    for card_id, label, lang, fields in specs:
        if templates is not None and render_fn is not None and lang in templates:
            prompt = render_fn(fields, templates[lang])
        else:
            prompt = (
                "You are the person described below, talking with the other person by voice.\n"
                f"[Your Persona]\n{fields['persona']}\n"
                f"[Your Name]\n{fields['name']}"
            )
        cards[card_id] = {"id": card_id, "label": label, "lang": lang, "prompt": prompt}
    return cards


def get_character_card_for_lang(lang: str) -> str:
    """Return the official Haru character card prompt matching a 2-letter language tag."""
    cards = get_builtin_character_cards()
    key = f"fuyu_{lang.lower()[:2]}"
    if key in cards:
        return cards[key]["prompt"]
    return DEFAULT_CHARACTER_CARD


@dataclass
class HaruStepOutput:
    """Outputs produced by one 7.5 Hz (`133.33 ms`) Haru duplex step."""

    hidden_state: torch.Tensor  # (B, hidden_size=2560) float32
    model_audio_latent: torch.Tensor  # (B, 64) float32 (scaled latent space)
    model_audio_pcm: torch.Tensor  # (B, 3200) float32 in [-1, 1]
    user_audio_latent: torch.Tensor  # (B, 64) float32
    text_delta: str
    is_model_speaking: bool
    is_user_speaking: bool
    compute_ms: float = 0.0


class HaruBackboneBase(nn.Module):
    """Abstract interface for a 7.5 Hz full-duplex Haru backbone."""

    hidden_size: int = 2560
    audio_latent_dim: int = 64

    def reset_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> Any:
        raise NotImplementedError

    def step(
        self,
        user_audio_pcm: torch.Tensor,
        state: Any,
        system_prompt: str | None = None,
        prev_motion_latent: torch.Tensor | None = None,
    ) -> tuple[HaruStepOutput, Any]:
        raise NotImplementedError


class HaruMLXBackbone(HaruBackboneBase):
    """Real Apple Silicon MLX backend for `higurashi-ai/Haru-4B` via `haru_mlx`.

    Runs directly on Apple Metal (e.g. ~30 ms/frame on M5 Max — >4x faster than 7.5 Hz)
    and exposes the real Qwen3.5-4B 2560-D hidden state `h_t` at every tick without
    altering Haru's speech/text generation.
    """

    def __init__(
        self,
        repo_or_path: str = "higurashi-ai/Haru-4B",
        quantize: int | None = None,
        system_prompt: str = DEFAULT_CHARACTER_CARD,
        reference_audio_path: str | Path | None = None,
        speak_first: bool = False,
        guidance_scale: float = 1.5,
        temperature: float = 0.7,
        eop_bias: float = 0.0,
        motion_proj_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        try:
            import haru_mlx
            import mlx.core as mx
        except ImportError as exc:
            raise ImportError(
                "HaruMLXBackbone requires `mlx` and `haru-speech-mlx` "
                "(install `third_party/Haru/haru_mlx` into your venv)."
            ) from exc

        self._haru_mlx = haru_mlx
        self._mx = mx
        self.repo_or_path = repo_or_path
        self.system_prompt = system_prompt
        self.speak_first = speak_first
        self.guidance_scale = guidance_scale
        self.temperature = temperature
        self.eop_bias = eop_bias

        self.mlx_model = haru_mlx.load_model(repo_or_path, quantize=quantize)
        self.hidden_size = int(self.mlx_model.config.lm["hidden_size"])
        self.audio_latent_dim = int(self.mlx_model.config.latent_dim)

        # Optional native 4th stream projector (`z_body_face -> 2560-D`) loaded into MLX arrays
        self._motion_proj_mlx: dict[str, Any] | None = None
        if motion_proj_path is not None and Path(motion_proj_path).is_file():
            mp_ckpt = torch.load(motion_proj_path, map_location="cpu", weights_only=True)
            sd = mp_ckpt.get("motion_proj", mp_ckpt)
            dt = self.mlx_model.dtype
            gate_val = (
                float(torch.tanh(sd["gate"].float()).item())
                if "gate" in sd
                else 1.0
            )
            self._motion_proj_mlx = {
                "fc1_w": mx.array(sd["fc1.weight"].float().numpy()).astype(dt),
                "fc1_b": mx.array(sd["fc1.bias"].float().numpy()).astype(dt),
                "norm_w": mx.array(sd["norm.weight"].float().numpy()).astype(dt),
                "fc2_w": mx.array(sd["fc2.weight"].float().numpy()).astype(dt),
                "fc2_b": mx.array(sd["fc2.bias"].float().numpy()).astype(dt),
                "gate_tanh": gate_val,
                "max_output_norm": float(mp_ckpt.get("max_output_norm", 4.0)),
            }
            mx.eval(
                self._motion_proj_mlx["fc1_w"],
                self._motion_proj_mlx["fc1_b"],
                self._motion_proj_mlx["norm_w"],
                self._motion_proj_mlx["fc2_w"],
                self._motion_proj_mlx["fc2_b"],
            )
        self._dialogue_emb_cache: dict[tuple[str, str], np.ndarray] = {}
        self._scaled_silence_np: np.ndarray | None = None

        self.reference_pcm: np.ndarray | None = None
        if reference_audio_path is not None and Path(reference_audio_path).exists():
            from haru_mlx.audio import load_audio, prepare_reference

            self.reference_pcm = prepare_reference(load_audio(str(reference_audio_path)))

    def _project_motion_mlx(self, z_prev_np: np.ndarray | None) -> Any | None:
        if self._motion_proj_mlx is None or z_prev_np is None:
            return None
        mx = self._mx
        mp = self._motion_proj_mlx
        gate_t = float(mp.get("gate_tanh", 1.0))
        if abs(gate_t) < 1e-7:
            return None
        x = mx.array(z_prev_np.reshape(1, 1, -1), dtype=mp["fc1_w"].dtype)
        h = x @ mp["fc1_w"].T + mp["fc1_b"]
        rms = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
        h = (h.astype(mx.float32) / rms).astype(h.dtype) * mp["norm_w"]
        raw = h @ mp["fc2_w"].T + mp["fc2_b"]
        max_n = float(mp.get("max_output_norm", 4.0))
        if max_n > 0.0:
            raw_f = raw.astype(mx.float32)
            nrm = mx.sqrt(mx.sum(raw_f * raw_f, axis=-1, keepdims=True) + 1e-12)
            scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_n, dtype=mx.float32) / nrm)
            raw = (raw_f * scale).astype(raw.dtype)
        return raw * mx.array(gate_t, dtype=raw.dtype)

    @property
    def tokenizer(self) -> Any:
        return self.mlx_model.tokenizer

    @property
    def pad_token_id(self) -> int:
        return int(self.mlx_model.config.pad_token_id)

    def _make_instrumented_session(self, system_prompt: str | None = None) -> Any:
        """Build a `DuplexSession` subclass that captures real `hidden` & latents at every step."""
        haru_mlx = self._haru_mlx
        mx = self._mx
        parent_cls = haru_mlx.DuplexSession

        outer_self = self

        class _InstrumentedDuplexSession(parent_cls):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.last_hidden_np: np.ndarray | None = None
                self.last_model_latent_np: np.ndarray | None = None
                self.last_user_latent_np: np.ndarray | None = None
                self._pending_user_latent: Any = None

            def step(
                self,
                user_audio: np.ndarray | None = None,
                prev_motion_np: np.ndarray | None = None,
            ):
                if self._latent is None:
                    raise RuntimeError("call start() first")
                import time

                started = time.perf_counter()
                model = self.model
                if user_audio is not None:
                    audio = np.asarray(user_audio, dtype=np.float32).reshape(-1)
                    if audio.shape[0] != self.frame_samples:
                        raise ValueError(
                            f"a user frame is {self.frame_samples} samples, got {audio.shape[0]}"
                        )
                    self._codec.feed(mx.array(audio))
                user_latent = model.codec.sample(self._codec.pop(), self._next_key())
                self._pending_user_latent = model.scale_latents(user_latent[:, -1])
                embeddings = model.embed(self._token[None], self._latent[None], user_latent)
                m_emb = outer_self._project_motion_mlx(prev_motion_np)
                if m_emb is not None:
                    embeddings = embeddings + m_emb
                hidden = model(embeddings, self._cache)[:, -1]
                return self._emit(hidden, started)

            def _emit(self, hidden: Any, started: float):
                frame = super()._emit(hidden, started)
                h_f32 = hidden.astype(mx.float32)
                m_scaled = self.model.scale_latents(self._latent)
                if self._pending_user_latent is not None:
                    u_scaled = self._pending_user_latent
                    mx.eval(h_f32, m_scaled, u_scaled)
                    self.last_user_latent_np = np.array(u_scaled, dtype=np.float32)
                    self._pending_user_latent = None
                else:
                    mx.eval(h_f32, m_scaled)
                    if self.last_user_latent_np is None:
                        self.last_user_latent_np = np.zeros(
                            (1, self.model.config.latent_dim), dtype=np.float32
                        )
                self.last_hidden_np = np.array(h_f32, dtype=np.float32)  # (1, 2560)
                self.last_model_latent_np = np.array(m_scaled, dtype=np.float32)  # (1, 64)
                return frame

        cfg = haru_mlx.DuplexConfig(
            guidance_scale=self.guidance_scale,
            temperature=self.temperature,
            speak_first=self.speak_first,
            eop_bias=self.eop_bias,
        )
        return _InstrumentedDuplexSession(
            self.mlx_model,
            system_prompt=system_prompt if system_prompt is not None else self.system_prompt,
            reference=self.reference_pcm,
            config=cfg,
        )

    def reset_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> dict:
        if batch_size != 1:
            raise ValueError("HaruMLXBackbone live streaming supports batch_size=1.")
        return {
            "session": None,
            "started": False,
            "device": torch.device(device),
            "step": 0,
        }

    def step(
        self,
        user_audio_pcm: torch.Tensor,
        state: dict,
        system_prompt: str | None = None,
        prev_motion_latent: torch.Tensor | None = None,
    ) -> tuple[HaruStepOutput, dict]:
        if user_audio_pcm.ndim == 2:
            user_np = user_audio_pcm[0].detach().cpu().numpy().astype(np.float32)
        else:
            user_np = user_audio_pcm.detach().cpu().numpy().astype(np.float32)
        if user_np.shape[0] != HARU_FRAME_SAMPLES:
            if user_np.shape[0] < HARU_FRAME_SAMPLES:
                user_np = np.pad(user_np, (0, HARU_FRAME_SAMPLES - user_np.shape[0]))
            else:
                user_np = user_np[:HARU_FRAME_SAMPLES]

        user_rms = float(np.sqrt(np.mean(user_np**2) + 1e-12))

        prev_m_np = (
            prev_motion_latent[0].detach().cpu().float().numpy()
            if (prev_motion_latent is not None and prev_motion_latent.ndim >= 2)
            else (prev_motion_latent.detach().cpu().float().numpy() if prev_motion_latent is not None else None)
        )

        session = state["session"]
        if session is None:
            session = self._make_instrumented_session(system_prompt=system_prompt)
            frame = session.start()
            state["session"] = session
            state["started"] = True
        else:
            frame = session.step(user_np, prev_motion_np=prev_m_np)

        target_dev = state.get("device", torch.device("cpu"))
        hidden_t = torch.from_numpy(session.last_hidden_np).to(target_dev)  # (1, 2560)
        model_lat_t = torch.from_numpy(session.last_model_latent_np).to(target_dev)  # (1, 64)
        user_lat_t = torch.from_numpy(session.last_user_latent_np).to(target_dev)  # (1, 64)
        model_pcm_t = torch.from_numpy(frame.audio).unsqueeze(0).to(target_dev)  # (1, 3200)

        model_rms = float(np.sqrt(np.mean(frame.audio**2) + 1e-12))
        next_state = {
            "session": session,
            "started": True,
            "device": target_dev,
            "step": state["step"] + 1,
        }

        return (
            HaruStepOutput(
                hidden_state=hidden_t,
                model_audio_latent=model_lat_t,
                model_audio_pcm=model_pcm_t,
                user_audio_latent=user_lat_t,
                text_delta=frame.text,
                is_model_speaking=model_rms > 0.012 or bool(frame.text.strip()),
                is_user_speaking=user_rms > 0.015,
                compute_ms=frame.seconds * 1000.0,
            ),
            next_state,
        )

    def get_scaled_silence_latent(self) -> np.ndarray:
        """Return `(64,) fp16` scaled silence audio latent matching live `Haru-4B`."""
        if self._scaled_silence_np is not None:
            return self._scaled_silence_np
        mx = self._mx
        from haru_mlx.prompt import silence_latent

        sil = self.mlx_model.scale_latents(silence_latent(self.mlx_model.codec))
        mx.eval(sil)
        self._scaled_silence_np = np.array(sil, dtype=np.float16).reshape(-1)
        return self._scaled_silence_np

    def extract_dialogue_hidden(
        self,
        text: str,
        lang: str = "en",
        max_tokens: int = 96,
    ) -> np.ndarray:
        """Extract `Haru-4B` duplex-manifold hidden state (`~174` norm) for a first-person utterance."""
        clean = (text or "").strip() or "Standing calmly and listening."
        cache_key = (lang.lower(), clean)
        if cache_key in self._dialogue_emb_cache:
            return self._dialogue_emb_cache[cache_key]

        mx = self._mx
        from haru_mlx.prompt import build_prompt, silence_latent

        model = self.mlx_model
        cfg = model.config
        card = get_character_card_for_lang(lang)
        cache = model.new_cache()
        prompt = build_prompt(
            cfg,
            model.codec,
            model.tokenizer,
            system_prompt=card,
            reference=None,
            speak_first=True,
            key=mx.random.key(0),
        )
        p_emb = model.embed(
            prompt.tokens[None],
            prompt.model_latents[None],
            prompt.user_latents[None],
            prompt.model_mask[None],
            prompt.user_mask[None],
        )
        _ = model(p_emb, cache)

        ids = model.tokenizer.encode(clean, add_special_tokens=False).ids[:max_tokens]
        if not ids:
            ids = [cfg.pad_token_id]
        n_tok = len(ids)
        toks = mx.array([ids], dtype=mx.int32)
        sil = mx.broadcast_to(silence_latent(model.codec)[None, None, :], (1, n_tok, self.audio_latent_dim))
        emb = model.embed(toks, sil, sil)
        h_seq = model(emb, cache)[0]
        tail = h_seq[-min(4, n_tok) :].astype(mx.float32).mean(axis=0).astype(mx.float16)
        mx.eval(tail)
        out = np.array(tail, dtype=np.float16)
        if len(self._dialogue_emb_cache) < 8192:
            self._dialogue_emb_cache[cache_key] = out
        return out

    def extract_text_embedding(self, text: str, max_tokens: int = 128) -> np.ndarray:
        """Fast single-pass frozen `Haru-4B` LM hidden state for a text caption (no audio codec).

        Returns `(hidden_size,)` float16 vector representing the caption's final-token LM state.
        """
        mx = self._mx
        model = self.mlx_model
        clean = (text or "").strip() or "standing naturally"
        prompt_str = f"<|im_start|>user\n{clean}<|im_end|>\n"
        ids = model.tokenizer.encode(prompt_str, add_special_tokens=False).ids
        if not ids:
            ids = [model.config.pad_token_id]
        if len(ids) > max_tokens:
            ids = ids[:max_tokens]
        tok_arr = mx.array([ids], dtype=mx.int32)
        cache = model.new_cache()
        emb = model.lm.embed_tokens(tok_arr)
        h = model(emb, cache)[0, -1].astype(mx.float16)
        mx.eval(h)
        return np.array(h, dtype=np.float16)

    def extract_sequence_features(
        self,
        audio_24k: np.ndarray,
        role: str = "model",
        system_prompt: str = DEFAULT_CHARACTER_CARD,
        chunk_size: int = 512,
        text_tokens: np.ndarray | None = None,
        user_audio_24k: np.ndarray | None = None,
        shift_causal: bool = True,
        return_user_latent: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast batched prefill extraction of real 7.5 Hz `Haru-4B` hidden states & audio latents.

        Matches live `DuplexSession` exact causal framing when `shift_causal=True`:
        - Tick `0` hidden state is the final hidden state of `build_prompt(...)` (`start()`).
        - Tick `t >= 1` hidden state comes from feeding `(text[t-1], model_lat[t-1], user_lat[t-1])`
          (`step()`), predicting frame `t`.
        - Returned `audio_latents_np[t]` is `scale_latents(model_lat[t])` (silence for `role="user"`).
        - When `return_user_latent=True`, also returns `scale_latents(user_lat[t])`.
        """
        mx = self._mx
        from haru_mlx.prompt import build_prompt, silence_latent

        model = self.mlx_model
        cfg = model.config
        pcm = np.asarray(audio_24k, dtype=np.float32).reshape(-1)
        num_ticks = pcm.shape[0] // HARU_FRAME_SAMPLES
        if num_ticks == 0:
            empty_h = np.zeros((0, self.hidden_size), dtype=np.float32)
            empty_a = np.zeros((0, self.audio_latent_dim), dtype=np.float32)
            if return_user_latent:
                return empty_h, empty_a, empty_a.copy()
            return empty_h, empty_a
        pcm = pcm[: num_ticks * HARU_FRAME_SAMPLES]

        # 1. Encode audio through Haru's causal VibeVoice acoustic codec -> (T_7.5, 64) raw latents
        mean_lat = model.codec.encode(mx.array(pcm))
        mx.eval(mean_lat)
        raw_latents = mean_lat[0, :num_ticks, :]  # (T_7.5, 64)

        sil = mx.broadcast_to(
            silence_latent(model.codec)[None, :], (num_ticks, self.audio_latent_dim)
        )
        if role == "duplex" and user_audio_24k is not None:
            u_pcm = np.asarray(user_audio_24k, dtype=np.float32).reshape(-1)
            need = num_ticks * HARU_FRAME_SAMPLES
            if u_pcm.shape[0] < need:
                u_pcm = np.pad(u_pcm, (0, need - u_pcm.shape[0]))
            else:
                u_pcm = u_pcm[:need]
            u_mean = model.codec.encode(mx.array(u_pcm))
            mx.eval(u_mean)
            model_lat = raw_latents
            user_lat = u_mean[0, :num_ticks, :]
        elif role == "model":
            model_lat = raw_latents
            user_lat = sil
        else:
            model_lat = sil
            user_lat = raw_latents

        scaled_model_latents = model.scale_latents(model_lat)
        if return_user_latent:
            scaled_user_latents = model.scale_latents(user_lat)
            mx.eval(scaled_model_latents, scaled_user_latents)
            user_latents_np = np.array(scaled_user_latents, dtype=np.float32)
        else:
            mx.eval(scaled_model_latents)
            user_latents_np = None
        audio_latents_np = np.array(scaled_model_latents, dtype=np.float32)

        # 2. Prefill official Haru prompt (character card + optional speak_first grid) into fresh cache
        cache = model.new_cache()
        prompt = build_prompt(
            cfg,
            model.codec,
            model.tokenizer,
            system_prompt=system_prompt,
            reference=None,
            speak_first=(role in ("model", "duplex")),
            key=mx.random.key(0),
        )
        n_prompt = prompt.length
        last_prompt_hidden: np.ndarray | None = None
        for s in range(0, n_prompt, chunk_size):
            e = min(n_prompt, s + chunk_size)
            span = slice(s, e)
            p_emb = model.embed(
                prompt.tokens[None, span],
                prompt.model_latents[None, span],
                prompt.user_latents[None, span],
                prompt.model_mask[None, span],
                prompt.user_mask[None, span],
            )
            p_h = model(p_emb, cache)[:, -1].astype(mx.float32)
            mx.eval(p_h, [arr for layer in cache for arr in layer.arrays()])
            last_prompt_hidden = np.array(p_h, dtype=np.float32)  # (1, 2560)

        # 3. Prepare aligned 7.5 Hz text token stream
        if text_tokens is not None:
            tok_np = np.asarray(text_tokens, dtype=np.int32).reshape(-1)
            if tok_np.shape[0] < num_ticks:
                tok_np = np.pad(
                    tok_np, (0, num_ticks - tok_np.shape[0]), constant_values=cfg.pad_token_id
                )
            else:
                tok_np = tok_np[:num_ticks]
            tokens = mx.array(tok_np, dtype=mx.int32)
        else:
            tokens = mx.full((num_ticks,), cfg.pad_token_id, dtype=mx.int32)

        # 4. Feed aligned 7.5 Hz frames in parallel chunks through Qwen3.5-4B backbone
        hidden_chunks: list[np.ndarray] = []
        if shift_causal:
            assert last_prompt_hidden is not None
            hidden_chunks.append(last_prompt_hidden)
            feed_len = num_ticks - 1
        else:
            feed_len = num_ticks

        for s in range(0, feed_len, chunk_size):
            e = min(feed_len, s + chunk_size)
            emb = model.embed(
                tokens[None, s:e],
                model_lat[None, s:e],
                user_lat[None, s:e],
            )
            h_chunk = model(emb, cache)[0].astype(mx.float32)  # (chunk, 2560)
            mx.eval(h_chunk, [arr for layer in cache for arr in layer.arrays()])
            hidden_chunks.append(np.array(h_chunk, dtype=np.float32))

        mx.clear_cache()
        hidden_np = np.concatenate(hidden_chunks, axis=0)
        if return_user_latent:
            assert user_latents_np is not None
            return hidden_np, audio_latents_np, user_latents_np
        return hidden_np, audio_latents_np


class Haru4BBackbone(HaruBackboneBase):
    """PyTorch CUDA adapter for `higurashi-ai/Haru-4B` (wraps official `haru` package)."""

    def __init__(
        self,
        repo_id: str = "higurashi-ai/Haru-4B",
        system_prompt: str = DEFAULT_CHARACTER_CARD,
        freeze: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        try:
            from haru import DuplexSession, HaruModel
        except ImportError as exc:
            raise ImportError(
                "PyTorch Haru4BBackbone requires `haru` from `third_party/Haru/haru` "
                "(on Apple Silicon macOS, use `HaruMLXBackbone` instead)."
            ) from exc

        self._session_cls = DuplexSession
        self.repo_id = repo_id
        self.system_prompt = system_prompt
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None and str(device).startswith("cuda"):
            dtype = torch.bfloat16
        self.model = HaruModel.from_pretrained(repo_id, device=device, dtype=dtype)
        self.hidden_size = int(getattr(self.model.config, "hidden_size", 2560))
        self.audio_latent_dim = int(getattr(self.model.config, "latent_dim", 64))
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()
        self._dialogue_emb_cache: dict[tuple[str, str], np.ndarray] = {}
        self._prompt_emb_cache: dict[str, torch.Tensor] = {}
        self._scaled_silence_np: np.ndarray | None = None
        self._raw_silence_t: torch.Tensor | None = None

    @property
    def tokenizer(self) -> Any:
        return self.model.tokenizer

    @property
    def pad_token_id(self) -> int:
        return int(self.model.config.pad_token_id)

    @torch.no_grad()
    def get_scaled_silence_latent(self) -> np.ndarray:
        """Return `(64,) fp16` scaled silence audio latent matching live `Haru-4B`."""
        if self._scaled_silence_np is not None:
            return self._scaled_silence_np
        from haru.prompt import silence_latent

        sil_raw = silence_latent(self.model.codec).to(self.model.device)
        self._raw_silence_t = sil_raw
        sil_scaled = self.model.scale_latents(sil_raw.unsqueeze(0))[0]
        self._scaled_silence_np = sil_scaled.float().cpu().numpy().astype(np.float16).reshape(-1)
        return self._scaled_silence_np

    @torch.no_grad()
    def extract_dialogue_hidden(
        self,
        text: str,
        lang: str = "en",
        max_tokens: int = 96,
    ) -> np.ndarray:
        """PyTorch CUDA mirror of `HaruMLXBackbone.extract_dialogue_hidden` (`~174`-norm duplex `h_t`)."""
        clean = (text or "").strip() or "Standing calmly and listening."
        lang_k = lang.lower()
        cache_key = (lang_k, clean)
        if cache_key in self._dialogue_emb_cache:
            return self._dialogue_emb_cache[cache_key]

        from haru.prompt import build_prompt, silence_latent

        model = self.model
        cfg = model.config
        dev = model.device
        if self._raw_silence_t is None:
            self._raw_silence_t = silence_latent(model.codec).to(dev)
        sil_1 = self._raw_silence_t

        if lang_k not in self._prompt_emb_cache:
            card = get_character_card_for_lang(lang_k)
            prompt = build_prompt(
                cfg,
                model.codec,
                model.tokenizer,
                system_prompt=card,
                reference=None,
                speak_first=True,
            )
            p_emb = model.embed(
                prompt.tokens[None],
                prompt.model_latents[None],
                prompt.user_latents[None],
                prompt.model_mask[None],
                prompt.user_mask[None],
            )
            self._prompt_emb_cache[lang_k] = p_emb.detach()

        p_emb = self._prompt_emb_cache[lang_k]
        ids = model.tokenizer.encode(clean, add_special_tokens=False).ids[:max_tokens]
        if not ids:
            ids = [self.pad_token_id]
        n_tok = len(ids)
        toks = torch.tensor([ids], device=dev, dtype=torch.long)
        sil_seq = sil_1.view(1, 1, -1).expand(1, n_tok, -1)
        t_emb = model.embed(toks, sil_seq, sil_seq)
        full_emb = torch.cat((p_emb, t_emb), dim=1)
        h_all = model.lm(inputs_embeds=full_emb, use_cache=False).last_hidden_state[0]
        tail = h_all[-min(4, n_tok) :].float().mean(dim=0)
        out = tail.cpu().numpy().astype(np.float16)
        if len(self._dialogue_emb_cache) < 8192:
            self._dialogue_emb_cache[cache_key] = out
        return out

    @torch.no_grad()
    def extract_text_embedding(self, text: str, max_tokens: int = 128) -> np.ndarray:
        """Fast single-pass frozen `Haru-4B` (PyTorch) LM hidden state for a text caption."""
        model = self.model
        clean = (text or "").strip() or "standing naturally"
        prompt_str = f"<|im_start|>user\n{clean}<|im_end|>\n"
        ids = model.tokenizer.encode(prompt_str, add_special_tokens=False).ids[:max_tokens]
        if not ids:
            ids = [self.pad_token_id]
        tok = torch.tensor([ids], device=model.device, dtype=torch.long)
        emb = model.lm.embed_tokens(tok)
        h = model.lm(inputs_embeds=emb, use_cache=False).last_hidden_state[0, -1]
        return h.float().cpu().numpy().astype(np.float16)

    @torch.no_grad()
    def extract_sequence_features(
        self,
        audio_24k: np.ndarray,
        role: str = "model",
        system_prompt: str = DEFAULT_CHARACTER_CARD,
        chunk_size: int = 256,
        text_tokens: np.ndarray | None = None,
        user_audio_24k: np.ndarray | None = None,
        shift_causal: bool = True,
        return_user_latent: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """PyTorch CUDA mirror of `HaruMLXBackbone.extract_sequence_features` (scaled latents)."""
        from haru.models.vibevoice_codec import CodecStream
        from haru.prompt import build_prompt, silence_latent

        model = self.model
        cfg = model.config
        dev = model.device
        pcm = np.asarray(audio_24k, dtype=np.float32).reshape(-1)
        num_ticks = pcm.shape[0] // HARU_FRAME_SAMPLES
        if num_ticks == 0:
            empty_h = np.zeros((0, self.hidden_size), dtype=np.float32)
            empty_a = np.zeros((0, self.audio_latent_dim), dtype=np.float32)
            if return_user_latent:
                return empty_h, empty_a, empty_a.copy()
            return empty_h, empty_a
        pcm = pcm[: num_ticks * HARU_FRAME_SAMPLES]

        def _encode_chunked(wav_np: np.ndarray, codec_chunk_frames: int = 128) -> torch.Tensor:
            stream = CodecStream(model.codec, batch=1)
            parts: list[torch.Tensor] = []
            for s in range(0, num_ticks, codec_chunk_frames):
                e = min(num_ticks, s + codec_chunk_frames)
                seg = torch.from_numpy(
                    wav_np[s * HARU_FRAME_SAMPLES : e * HARU_FRAME_SAMPLES]
                ).unsqueeze(0)
                parts.append(stream.encode(seg)[0].float())
            del stream
            return torch.cat(parts, dim=0)

        raw_latents = _encode_chunked(pcm)  # (T_7.5, 64)

        sil_1 = silence_latent(model.codec).to(dev)
        sil = sil_1.unsqueeze(0).expand(num_ticks, self.audio_latent_dim)
        if role == "duplex" and user_audio_24k is not None:
            u_pcm = np.asarray(user_audio_24k, dtype=np.float32).reshape(-1)
            need = num_ticks * HARU_FRAME_SAMPLES
            if u_pcm.shape[0] < need:
                u_pcm = np.pad(u_pcm, (0, need - u_pcm.shape[0]))
            else:
                u_pcm = u_pcm[:need]
            model_lat = raw_latents
            user_lat = _encode_chunked(u_pcm)
        elif role == "model":
            model_lat = raw_latents
            user_lat = sil
        else:
            model_lat = sil
            user_lat = raw_latents

        audio_latents_np = model.scale_latents(model_lat).float().cpu().numpy().astype(np.float32)
        user_latents_np = (
            model.scale_latents(user_lat).float().cpu().numpy().astype(np.float32)
            if return_user_latent
            else None
        )

        cache = model.new_cache()
        prompt = build_prompt(
            cfg,
            model.codec,
            model.tokenizer,
            system_prompt=system_prompt,
            reference=None,
            speak_first=(role in ("model", "duplex")),
        )
        n_prompt = prompt.length
        last_prompt_hidden: np.ndarray | None = None
        for s in range(0, n_prompt, chunk_size):
            e = min(n_prompt, s + chunk_size)
            span = slice(s, e)
            p_emb = model.embed(
                prompt.tokens[None, span],
                prompt.model_latents[None, span],
                prompt.user_latents[None, span],
                prompt.model_mask[None, span],
                prompt.user_mask[None, span],
            )
            p_h = model(p_emb, cache)[:, -1].float()
            last_prompt_hidden = p_h.cpu().numpy().astype(np.float32)

        if text_tokens is not None:
            tok_np = np.asarray(text_tokens, dtype=np.int64).reshape(-1)
            if tok_np.shape[0] < num_ticks:
                tok_np = np.pad(
                    tok_np, (0, num_ticks - tok_np.shape[0]), constant_values=self.pad_token_id
                )
            else:
                tok_np = tok_np[:num_ticks]
            tokens = torch.from_numpy(tok_np).to(dev, dtype=torch.long)
        else:
            tokens = torch.full((num_ticks,), self.pad_token_id, device=dev, dtype=torch.long)

        hidden_chunks: list[np.ndarray] = []
        if shift_causal:
            assert last_prompt_hidden is not None
            hidden_chunks.append(last_prompt_hidden)
            feed_len = num_ticks - 1
        else:
            feed_len = num_ticks

        for s in range(0, feed_len, chunk_size):
            e = min(feed_len, s + chunk_size)
            emb = model.embed(
                tokens[None, s:e],
                model_lat[None, s:e],
                user_lat[None, s:e],
            )
            h_chunk = model(emb, cache)[0].float()
            hidden_chunks.append(h_chunk.cpu().numpy().astype(np.float32))

        del cache
        if dev.type == "cuda" and num_ticks > 600:
            torch.cuda.empty_cache()
        hidden_np = np.concatenate(hidden_chunks, axis=0)
        if return_user_latent:
            assert user_latents_np is not None
            return hidden_np, audio_latents_np, user_latents_np
        return hidden_np, audio_latents_np

    def reset_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> dict:
        return {"session": None, "device": torch.device(device), "step": 0}

    @torch.no_grad()
    def step(
        self,
        user_audio_pcm: torch.Tensor,
        state: dict,
        system_prompt: str | None = None,
        prev_motion_latent: torch.Tensor | None = None,
    ) -> tuple[HaruStepOutput, dict]:
        user_np = user_audio_pcm.reshape(-1).detach().cpu().numpy().astype(np.float32)
        user_rms = float(np.sqrt(np.mean(user_np**2) + 1e-12))
        session = state["session"]
        if session is None:
            session = self._session_cls(
                self.model, system_prompt=system_prompt or self.system_prompt
            )
            frame = session.start()
            state["session"] = session
        else:
            frame = session.step(user_np)

        dev = state["device"]
        audio_np = np.asarray(frame.audio, dtype=np.float32).reshape(-1)
        model_rms = float(np.sqrt(np.mean(audio_np**2) + 1e-12))
        hidden = getattr(frame, "hidden", None)
        hidden_t = (
            torch.as_tensor(hidden, dtype=torch.float32, device=dev).reshape(1, self.hidden_size)
            if hidden is not None
            else torch.zeros(1, self.hidden_size, device=dev)
        )
        return (
            HaruStepOutput(
                hidden_state=hidden_t,
                model_audio_latent=torch.zeros(1, self.audio_latent_dim, device=dev),
                model_audio_pcm=torch.from_numpy(audio_np).unsqueeze(0).to(dev),
                user_audio_latent=torch.zeros(1, self.audio_latent_dim, device=dev),
                text_delta=str(frame.text),
                is_model_speaking=model_rms > 0.012,
                is_user_speaking=user_rms > 0.015,
            ),
            {"session": session, "device": dev, "step": state["step"] + 1},
        )


class MockHaruBackbone(HaruBackboneBase):
    """Fast offline 7.5 Hz full-duplex stand-in for headless CI & unit tests."""

    def __init__(
        self,
        hidden_size: int = 2560,
        audio_latent_dim: int = 64,
        vad_threshold: float = 0.015,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.audio_latent_dim = audio_latent_dim
        self.vad_threshold = vad_threshold

        self.user_proj = nn.Linear(16, hidden_size, bias=False)
        self.state_gru = nn.GRUCell(hidden_size, hidden_size)
        self.latent_proj = nn.Linear(hidden_size, audio_latent_dim, bias=False)
        self._demo_words = [
            "Oh,", " that's", " really", " interesting!", " Tell", " me", " more", " about", " it.",
        ]

    def reset_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> dict:
        return {
            "h": torch.zeros(batch_size, self.hidden_size, device=device),
            "step": 0,
            "silence_ticks": 0,
            "speak_ticks_remaining": 0,
            "word_idx": 0,
            "phase": 0.0,
        }

    def _extract_audio_summary(self, pcm: torch.Tensor) -> torch.Tensor:
        bsz = pcm.shape[0]
        chunks = pcm.reshape(bsz, 16, -1)
        return torch.sqrt(torch.mean(chunks**2, dim=-1) + 1e-8)

    def step(
        self,
        user_audio_pcm: torch.Tensor,
        state: dict,
        system_prompt: str | None = None,
        prev_motion_latent: torch.Tensor | None = None,
    ) -> tuple[HaruStepOutput, dict]:
        if user_audio_pcm.ndim == 1:
            user_audio_pcm = user_audio_pcm.unsqueeze(0)
        bsz, n_samples = user_audio_pcm.shape
        device = user_audio_pcm.device

        user_rms = float(torch.sqrt(torch.mean(user_audio_pcm**2) + 1e-12).item())
        user_speaking = user_rms > self.vad_threshold

        silence_ticks = state["silence_ticks"]
        speak_rem = state["speak_ticks_remaining"]
        word_idx = state["word_idx"]
        step_idx = state["step"]

        if user_speaking:
            silence_ticks = 0
            if speak_rem > 0:
                speak_rem = 0
        else:
            silence_ticks += 1
            if silence_ticks == 4 and speak_rem == 0 and step_idx > 4:
                speak_rem = 14

        model_speaking = speak_rem > 0
        text_delta = ""
        if model_speaking:
            if speak_rem % 2 == 0:
                text_delta = self._demo_words[word_idx % len(self._demo_words)]
                word_idx += 1
            speak_rem -= 1

        feat = self._extract_audio_summary(user_audio_pcm)
        proj = self.user_proj(feat)
        if model_speaking:
            proj = proj + 0.15
        h_prev = state["h"].to(device)
        h_next = self.state_gru(proj, h_prev)

        user_latent = self.latent_proj(proj)
        model_latent = self.latent_proj(h_next) if model_speaking else torch.zeros_like(user_latent)

        phase = state["phase"]
        if model_speaking:
            t = torch.arange(n_samples, device=device, dtype=torch.float32) / HARU_SAMPLE_RATE
            f0 = 195.0 + 25.0 * math.sin(step_idx * 0.45)
            f1 = 550.0 + 220.0 * math.sin(step_idx * 0.9)
            env = 0.18 * (0.65 + 0.35 * torch.sin(2.0 * math.pi * 4.0 * t))
            wave = env * (
                0.6 * torch.sin(2.0 * math.pi * f0 * t + phase)
                + 0.4 * torch.sin(2.0 * math.pi * f1 * t)
            )
            model_pcm = wave.unsqueeze(0).expand(bsz, -1).clone()
            phase = (phase + 2.0 * math.pi * f0 * (n_samples / HARU_SAMPLE_RATE)) % (2.0 * math.pi)
        else:
            model_pcm = torch.zeros(bsz, HARU_FRAME_SAMPLES, device=device, dtype=torch.float32)

        next_state = {
            "h": h_next.detach(),
            "step": step_idx + 1,
            "silence_ticks": silence_ticks,
            "speak_ticks_remaining": speak_rem,
            "word_idx": word_idx,
            "phase": phase,
        }
        return (
            HaruStepOutput(
                hidden_state=h_next,
                model_audio_latent=model_latent,
                model_audio_pcm=model_pcm,
                user_audio_latent=user_latent,
                text_delta=text_delta,
                is_model_speaking=model_speaking,
                is_user_speaking=user_speaking,
            ),
            next_state,
        )


def create_haru_feature_backbone(
    backend: str = "auto",
    repo_id: str = "higurashi-ai/Haru-4B",
    device: str | None = None,
) -> HaruMLXBackbone | Haru4BBackbone:
    """Create a frozen `Haru-4B` feature extractor (`HaruMLXBackbone` on Apple Silicon or `Haru4BBackbone` on CUDA)."""
    mode = backend.strip().lower()
    if mode not in ("auto", "mlx", "torch"):
        raise ValueError(f"Unsupported backend '{backend}'; expected one of 'auto', 'mlx', 'torch'.")
    if mode == "mlx":
        return HaruMLXBackbone(repo_or_path=repo_id)
    if mode == "torch":
        return Haru4BBackbone(repo_id=repo_id, freeze=True, device=device)
    try:
        import haru_mlx  # noqa: F401

        return HaruMLXBackbone(repo_or_path=repo_id)
    except ImportError:
        return Haru4BBackbone(repo_id=repo_id, freeze=True, device=device)
