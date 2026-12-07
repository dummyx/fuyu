"""FastAPI + WebSocket real-time duplex acting server (`fuyu.duplex.v1`).

Defaults on Apple Silicon macOS:
- Real `higurashi-ai/Haru-4B` via `HaruMLXBackbone` (dedicated MLX GPU worker thread)
- Auto-loads trained BEAT2 acting checkpoint (`checkpoints/stage1_acting_heads.pt`) if present
- Real pretrained Acoustic SER + Multilingual Text Emotion engine (`RealSemanticEmotionEngine`)
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from scipy.signal import resample_poly

from fuyu.acting.semantic_engine import RealSemanticEmotionEngine
from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing
from fuyu.modeling.haru_backbone import get_builtin_character_cards
from fuyu.runtime.session import DuplexActingSession
from fuyu.train.train_motion_vae import select_device
from fuyu.vrm.protocol import encode_packet_json, encode_packet_msgpack
from fuyu.vrm.spec import HARU_FRAME_RATE_HZ, HARU_FRAME_SAMPLES, HARU_SAMPLE_RATE

DEFAULT_ACTING_CKPT = Path("checkpoints/stage1_acting_heads.pt")
DEFAULT_VOICES_DIR = Path("data/voices")

VRMA_QA_PRESETS: dict[str, tuple[str, Path]] = {
    "beat2_gt": ("BEAT2 Ground Truth (Calibrated)", Path("data/beat2_vrm/preview_beat2_mocap.vrma")),
    "live_neural": ("Fuyu Live Neural Output", Path("outputs/live_haru_fuyu_acting.vrma")),
    "motionx_wave": ("Motion-X++ Wave (Full-Body 52)", Path("outputs/preview_motionx_wave.vrma")),
    "seamless_actor": ("Seamless Actor Dyadic (Full-Body 52)", Path("outputs/preview_seamless_dyadic.vrma")),
    "v2_canary_wave": ("Fuyu v2 Canary: Wave (Full-Body 52)", Path("outputs/v2_canary_wave.vrma")),
    "v2_canary_shrug": ("Fuyu v2 Canary: Shrug (Full-Body 52)", Path("outputs/v2_canary_shrug.vrma")),
    "v2_beat2_gen": ("Fuyu v2 Generated: BEAT2 (Full-Body 52)", Path("outputs/v2_beat2_gen.vrma")),
}


def _trim_voice_reference(wav_24k: np.ndarray, max_seconds: float = 60.0) -> np.ndarray:
    """Trim leading/trailing silence on real voice clips while preserving tiny silent test clips."""
    wav = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
    try:
        from haru_mlx.audio import trim_silence

        trimmed = trim_silence(wav, sample_rate=HARU_SAMPLE_RATE)
        if trimmed.size >= HARU_SAMPLE_RATE:  # >= 1.0 s of voiced speech
            wav = trimmed
    except Exception:
        pass
    max_samples = int(max_seconds * HARU_SAMPLE_RATE)
    if wav.shape[0] > max_samples:
        wav = wav[:max_samples]
    return wav.astype(np.float32)


def _discover_voice_presets(voices_dir: Path = DEFAULT_VOICES_DIR) -> dict[str, tuple[str, Path]]:
    presets: dict[str, tuple[str, Path]] = {}
    if not voices_dir.exists():
        return presets
    for path in sorted(voices_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".ogg"}:
            voice_id = path.stem
            label = voice_id.replace("_", " ").replace("beat2 ", "BEAT2 Sample ").title()
            presets[voice_id] = (label, path)
    return presets


def create_app(
    backend: str = "mlx",
    haru_repo_id: str = "higurashi-ai/Haru-4B",
    acting_ckpt: Path | None = DEFAULT_ACTING_CKPT,
    reference_audio: Path | None = None,
    profile_name: str = "upper_body_22",
    enable_semantic_teacher: bool = True,
    speak_first: bool = False,
    device_str: str = "auto",
    motion_proj_path: Path | None = None,
    haru_quantize: int | None = None,
) -> FastAPI:
    device = select_device(device_str)
    # MLX requires all GPU calls to run on the exact same thread that loaded the model
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fuyu-mlx")

    ckpt_exists = acting_ckpt is not None and acting_ckpt.exists()
    use_teacher = enable_semantic_teacher and backend != "mock"
    # Keep background SER/Text teacher on CPU when Haru uses Metal/MLX so there is zero GPU contention
    teacher_device = "cpu" if backend == "mlx" else str(device)
    teacher = RealSemanticEmotionEngine(device=teacher_device) if use_teacher else None

    def _init_model() -> FuyuForDuplexActing:
        cfg = FuyuConfig(
            haru_repo_id=haru_repo_id,
            backend=backend,
            use_mock_backbone=(backend == "mock"),
            haru_quantize=haru_quantize,
            haru_speak_first=speak_first,
            reference_audio_path=str(reference_audio) if reference_audio else None,
            motion_proj_path=str(motion_proj_path) if (motion_proj_path and motion_proj_path.exists()) else None,
            vrm_profile=profile_name,
            live_semantic_teacher_alpha=0.55
            if (teacher is not None and ckpt_exists)
            else (1.0 if teacher is not None else 0.0),
            procedural_prior_alpha=0.0 if ckpt_exists else 0.75,
        )
        m = FuyuForDuplexActing(cfg, semantic_teacher=teacher).to(device)
        m.eval()
        if ckpt_exists and acting_ckpt is not None:
            m.load_acting_checkpoint(acting_ckpt, map_location=device)
        return m

    # Load model on the dedicated MLX worker thread
    model = mlx_executor.submit(_init_model).result()

    app = FastAPI(title="Fuyu Duplex Acting Server", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.last_session = None
    app.state.active_duplex = None
    app.state.active_voice = (
        reference_audio.stem if (reference_audio is not None and reference_audio.exists()) else "none"
    )
    init_ref = getattr(model.backbone, "reference_pcm", None)
    app.state.active_voice_duration_s = (
        round(float(len(init_ref)) / HARU_SAMPLE_RATE, 2) if init_ref is not None else 0.0
    )

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "schema": "fuyu.duplex.v1",
            "backend": backend,
            "backbone": "mock" if backend == "mock" else haru_repo_id,
            "trained_acting_checkpoint": str(acting_ckpt) if ckpt_exists else None,
            "semantic_teacher_active": teacher is not None,
            "device": str(device),
            "profile": profile_name,
            "duplex_hz": HARU_FRAME_RATE_HZ,
            "sample_rate": HARU_SAMPLE_RATE,
        }

    @app.get("/api/cards")
    async def list_character_cards() -> dict:
        cards = get_builtin_character_cards()
        return {"cards": list(cards.values())}

    @app.get("/api/vrma-presets")
    async def list_vrma_presets() -> dict:
        items = []
        for preset_id, (label, path) in VRMA_QA_PRESETS.items():
            if path.exists():
                items.append(
                    {
                        "id": preset_id,
                        "label": label,
                        "url": f"/api/vrma-presets/{preset_id}",
                        "size_bytes": path.stat().st_size,
                    }
                )
        return {"presets": items}

    @app.get("/api/vrma-presets/{preset_id}")
    async def get_vrma_preset(preset_id: str) -> FileResponse:
        if preset_id not in VRMA_QA_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown VRMA preset '{preset_id}'")
        _, path = VRMA_QA_PRESETS[preset_id]
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Preset file not found on disk: {path}")
        return FileResponse(path, media_type="model/gltf-binary", filename=path.name)

    @app.get("/api/voices")
    async def list_voices() -> dict:
        presets = _discover_voice_presets()
        return {
            "active": app.state.active_voice,
            "active_duration_s": app.state.active_voice_duration_s,
            "voices": [
                {"id": vid, "label": label, "filename": path.name}
                for vid, (label, path) in presets.items()
            ],
        }

    @app.post("/api/voices/{voice_id}")
    async def select_voice(voice_id: str) -> dict:
        loop = asyncio.get_running_loop()
        if voice_id == "none":

            def _clear_ref() -> None:
                if hasattr(model.backbone, "reference_pcm"):
                    model.backbone.reference_pcm = None

            await loop.run_in_executor(mlx_executor, _clear_ref)
            app.state.active_voice = "none"
            app.state.active_voice_duration_s = 0.0
            return {"ok": True, "active": "none", "duration_s": 0.0}

        presets = _discover_voice_presets()
        if voice_id not in presets:
            raise HTTPException(status_code=404, detail=f"Unknown voice preset '{voice_id}'")
        _, vpath = presets[voice_id]
        wav, sr = sf.read(vpath, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if int(sr) != HARU_SAMPLE_RATE:
            wav = resample_poly(wav, HARU_SAMPLE_RATE, int(sr)).astype(np.float32)
        wav = _trim_voice_reference(wav)

        def _set_preset_ref() -> None:
            if hasattr(model.backbone, "reference_pcm"):
                model.backbone.reference_pcm = wav

        await loop.run_in_executor(mlx_executor, _set_preset_ref)
        dur = round(float(wav.shape[0]) / HARU_SAMPLE_RATE, 2)
        app.state.active_voice = voice_id
        app.state.active_voice_duration_s = dur
        return {"ok": True, "active": voice_id, "duration_s": dur}

    @app.post("/api/reference-audio")
    async def upload_reference_audio(request: Request) -> dict:
        """Accept raw WAV/FLAC/OGG audio bytes, resample to 24 kHz mono, and update Haru's voice ref."""
        raw = await request.body()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty audio payload")
        try:
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

        if wav.size == 0:
            raise HTTPException(status_code=400, detail="Decoded audio has zero samples")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if int(sr) != HARU_SAMPLE_RATE:
            wav = resample_poly(wav, HARU_SAMPLE_RATE, int(sr)).astype(np.float32)
        else:
            wav = wav.astype(np.float32)

        wav = _trim_voice_reference(wav, max_seconds=60.0)

        def _set_ref() -> None:
            if hasattr(model.backbone, "reference_pcm"):
                model.backbone.reference_pcm = wav

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(mlx_executor, _set_ref)
        dur = round(float(wav.shape[0]) / HARU_SAMPLE_RATE, 2)
        app.state.active_voice = "custom"
        app.state.active_voice_duration_s = dur
        resp: dict[str, Any] = {
            "ok": True,
            "duration_s": dur,
            "samples": int(wav.shape[0]),
            "sample_rate": HARU_SAMPLE_RATE,
        }
        if dur < 3.0:
            resp["warning"] = "Reference clip is under 3.0s; 5-15s of clean speech works best for Haru-4B."
        return resp

    @app.get("/api/export-vrma")
    async def export_last_vrma() -> FileResponse:
        session: DuplexActingSession | None = app.state.last_session
        if session is None or not session._recorded_packets:

            def _make_short_clip() -> DuplexActingSession:
                s = DuplexActingSession(model, device=device)
                for _ in range(15):
                    s.step_frame(np.zeros(HARU_FRAME_SAMPLES, dtype=np.float32))
                return s

            loop = asyncio.get_running_loop()
            session = await loop.run_in_executor(mlx_executor, _make_short_clip)
        tmp = Path(tempfile.gettempdir()) / "fuyu_session.vrma"
        session.export_vrma(tmp)
        return FileResponse(
            tmp,
            media_type="model/gltf-binary",
            filename="fuyu_duplex_acting.vrma",
        )

    @app.websocket("/ws/duplex")
    async def ws_duplex(
        ws: WebSocket,
        wire_format: str = Query(default="json", alias="format"),
    ) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()

        # Evict any prior active duplex session so only ONE Haru-4B session runs on MLX at a time
        prev: dict[str, Any] | None = app.state.active_duplex
        if prev is not None:
            prev["stop_event"].set()
            prev["ticker_task"].cancel()
            with suppress(Exception):
                await prev["ws"].close(code=1000, reason="replaced by newer connection")
            print("[ws/duplex] Replaced previous active duplex session", flush=True)

        session = await loop.run_in_executor(
            mlx_executor, lambda: DuplexActingSession(model, device=device)
        )
        app.state.last_session = session

        incoming_pcm_queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=64)
        stop_event = asyncio.Event()
        pcm_ready_event = asyncio.Event()
        pcm_accum = np.zeros((0,), dtype=np.float32)
        max_accum_samples = 8 * HARU_FRAME_SAMPLES  # 1.07s cap (fits 6-frame sim bursts)
        last_mic_rx_time = 0.0
        mic_logged = False
        mic_voiced_logged = False
        mic_chunks_rx = 0
        mic_peak_rms = 0.0
        mic_silent_warned = False
        tick_count = 0

        def _drain_queue() -> None:
            nonlocal pcm_accum
            chunks: list[np.ndarray] = []
            while True:
                try:
                    chunks.append(incoming_pcm_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            if chunks:
                merged = np.concatenate(chunks)
                pcm_accum = (
                    np.concatenate((pcm_accum, merged)) if pcm_accum.size > 0 else merged
                )
                if pcm_accum.size > max_accum_samples:
                    pcm_accum = pcm_accum[-max_accum_samples:]

        def _clear_audio_buffers() -> None:
            nonlocal pcm_accum
            while True:
                try:
                    incoming_pcm_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            pcm_accum = np.zeros((0,), dtype=np.float32)
            pcm_ready_event.clear()

        async def _send_packet(pkt) -> None:
            if wire_format == "msgpack":
                await ws.send_bytes(encode_packet_msgpack(pkt))
            else:
                await ws.send_text(encode_packet_json(pkt))

        async def _ticker_loop() -> None:
            nonlocal pcm_accum, tick_count
            tick_interval = 1.0 / HARU_FRAME_RATE_HZ
            next_idle_tick = loop.time()
            while not stop_event.is_set():
                _drain_queue()
                now = loop.time()
                mic_active = last_mic_rx_time > 0.0 and (now - last_mic_rx_time) < 0.45

                if mic_active:
                    # Mic-clocked mode: wait for a full 3200-sample user frame (up to 1 tick)
                    deadline = now + tick_interval
                    while (
                        pcm_accum.size < HARU_FRAME_SAMPLES
                        and not stop_event.is_set()
                        and loop.time() < deadline
                    ):
                        pcm_ready_event.clear()
                        _drain_queue()
                        if pcm_accum.size >= HARU_FRAME_SAMPLES:
                            break
                        rem = max(0.005, deadline - loop.time())
                        with suppress(TimeoutError):
                            await asyncio.wait_for(pcm_ready_event.wait(), timeout=rem)
                        _drain_queue()
                    next_idle_tick = loop.time() + tick_interval
                else:
                    # Drift-free idle/silence 7.5 Hz pacing when mic is off
                    wait_s = next_idle_tick - now
                    if wait_s > 0.002:
                        pcm_ready_event.clear()
                        with suppress(TimeoutError):
                            await asyncio.wait_for(pcm_ready_event.wait(), timeout=wait_s)
                        _drain_queue()
                    next_idle_tick = max(loop.time(), next_idle_tick + tick_interval)

                if stop_event.is_set():
                    break

                if pcm_accum.size >= HARU_FRAME_SAMPLES:
                    frame = pcm_accum[:HARU_FRAME_SAMPLES]
                    pcm_accum = pcm_accum[HARU_FRAME_SAMPLES:]
                else:
                    frame = np.zeros(HARU_FRAME_SAMPLES, dtype=np.float32)

                try:
                    pkt = await loop.run_in_executor(mlx_executor, session.step_frame, frame)
                    await _send_packet(pkt)
                    tick_count += 1
                except Exception:
                    stop_event.set()
                    break

        ticker_task = asyncio.create_task(_ticker_loop())
        conn_entry: dict[str, Any] = {
            "ws": ws,
            "stop_event": stop_event,
            "ticker_task": ticker_task,
        }
        app.state.active_duplex = conn_entry
        try:
            while not stop_event.is_set():
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    raw: bytes = msg["bytes"]
                    even_len = len(raw) - (len(raw) % 2)
                    if even_len > 0:
                        pcm_s16 = np.frombuffer(raw[:even_len], dtype="<i2")
                        pcm_f32 = pcm_s16.astype(np.float32) / 32767.0
                        rms = float(np.sqrt(np.mean(pcm_f32**2) + 1e-12))
                        last_mic_rx_time = loop.time()
                        mic_chunks_rx += 1
                        if rms > mic_peak_rms:
                            mic_peak_rms = rms
                        if not mic_logged:
                            print(
                                f"[ws/duplex] Receiving mic PCM16 audio "
                                f"({pcm_f32.size} samples, rms={rms:.4f})",
                                flush=True,
                            )
                            mic_logged = True
                        if not mic_voiced_logged and rms > 0.002:
                            print(
                                f"[ws/duplex] Active mic voice detected (rms={rms:.4f})",
                                flush=True,
                            )
                            mic_voiced_logged = True
                        elif not mic_silent_warned and mic_chunks_rx >= 45 and mic_peak_rms < 1e-5:
                            print(
                                "[ws/duplex] WARNING: 45 mic chunks (~3s) all digital silence "
                                "(rms < 1e-5). Check browser mic device / macOS mute.",
                                flush=True,
                            )
                            mic_silent_warned = True
                        if incoming_pcm_queue.full():
                            with suppress(asyncio.QueueEmpty):
                                incoming_pcm_queue.get_nowait()
                        incoming_pcm_queue.put_nowait(pcm_f32)
                        pcm_ready_event.set()
                elif msg.get("text") is not None:
                    cmd = json.loads(msg["text"])
                    action = cmd.get("type")
                    if action == "reset":
                        _clear_audio_buffers()
                        await loop.run_in_executor(mlx_executor, session.reset)
                    elif action == "configure":
                        new_prompt = cmd.get("system_prompt")
                        new_speak_first = cmd.get("speak_first")
                        new_eop_bias = cmd.get("eop_bias")
                        _clear_audio_buffers()

                        def _apply_cfg(
                            prompt_text: str | None,
                            sf_flag: bool | None,
                            eop_val: float | None,
                        ) -> None:
                            if isinstance(prompt_text, str) and prompt_text.strip():
                                session.system_prompt = prompt_text.strip()
                            if sf_flag is not None and hasattr(model.backbone, "speak_first"):
                                model.backbone.speak_first = bool(sf_flag)
                            if eop_val is not None and hasattr(model.backbone, "eop_bias"):
                                model.backbone.eop_bias = float(max(-2.0, min(4.0, eop_val)))
                            session.reset()

                        await loop.run_in_executor(
                            mlx_executor,
                            _apply_cfg,
                            new_prompt if isinstance(new_prompt, str) else None,
                            bool(new_speak_first) if isinstance(new_speak_first, bool) else None,
                            float(new_eop_bias) if isinstance(new_eop_bias, int | float) else None,
                        )
                    elif action == "simulate_user_speech":
                        t = np.arange(HARU_FRAME_SAMPLES, dtype=np.float32) / HARU_SAMPLE_RATE
                        tone = (0.12 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
                        last_mic_rx_time = loop.time()
                        for _ in range(6):
                            if not incoming_pcm_queue.full():
                                incoming_pcm_queue.put_nowait(tone)
                        pcm_ready_event.set()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            stop_event.set()
            pcm_ready_event.set()
            ticker_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await ticker_task
            if app.state.active_duplex is conn_entry:
                app.state.active_duplex = None
            print(f"[ws/duplex] Session closed (ticks={tick_count})", flush=True)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fuyu Duplex Acting WebSocket Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--backend",
        type=str,
        default="mlx",
        choices=["mlx", "torch", "mock"],
        help="Backbone: 'mlx' (real Haru-4B on Apple Silicon), 'torch' (CUDA), or 'mock'",
    )
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_ACTING_CKPT)
    parser.add_argument("--haru-model", type=str, default="higurashi-ai/Haru-4B", help="HF repo or local merged Haru-4B dir")
    parser.add_argument("--motion-proj", type=Path, default=None, help="Optional Phase 4 MotionStreamProjector .pt")
    parser.add_argument("--quantize", type=int, default=None, choices=[8], help="Optional 8-bit MLX quantization")
    parser.add_argument("--reference-wav", type=Path, default=None, help="Voice reference WAV")
    parser.add_argument("--profile", type=str, default="upper_body_22")
    parser.add_argument("--speak-first", action="store_true", help="Let Haru open the conversation")
    parser.add_argument("--no-semantic-teacher", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    ref_wav = args.reference_wav
    if ref_wav is None:
        default_sample = DEFAULT_VOICES_DIR / "beat2_en.wav"
        if default_sample.exists():
            ref_wav = default_sample
            print(f"[fuyu-server] Auto-loaded clean sample voice reference: {ref_wav}", flush=True)

    app = create_app(
        backend=args.backend,
        haru_repo_id=args.haru_model,
        acting_ckpt=args.ckpt,
        reference_audio=ref_wav,
        profile_name=args.profile,
        enable_semantic_teacher=not args.no_semantic_teacher,
        speak_first=args.speak_first,
        device_str=args.device,
        motion_proj_path=args.motion_proj,
        haru_quantize=args.quantize,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
