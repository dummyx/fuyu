"""Stateful 7.5 Hz real-time duplex acting session with audio framing & `.vrma` recording."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from fuyu.modeling.fuyu_for_acting import FuyuForDuplexActing, FuyuStreamState
from fuyu.vrm.protocol import DuplexActingPacket
from fuyu.vrm.spec import HARU_FRAME_SAMPLES
from fuyu.vrm.vrma_io import VRMAnimationData, save_vrma


class DuplexActingSession:
    """Manages one live full-duplex conversation with 24 kHz PCM framing and VRMA export."""

    def __init__(
        self,
        model: FuyuForDuplexActing,
        device: torch.device | str = "cpu",
        system_prompt: str | None = None,
        max_recorded_ticks: int = 1800,  # ~4 minutes @ 7.5 Hz
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.system_prompt = system_prompt
        self.state: FuyuStreamState = model.init_stream_state(batch_size=1, device=self.device)

        self._pcm_buffer = np.zeros((0,), dtype=np.float32)
        self._recorded_packets: deque[DuplexActingPacket] = deque(maxlen=max_recorded_ticks)
        self._latencies_ms: deque[float] = deque(maxlen=60)

    def reset(self) -> None:
        self.state = self.model.init_stream_state(batch_size=1, device=self.device)
        self._pcm_buffer = np.zeros((0,), dtype=np.float32)
        self._recorded_packets.clear()
        self._latencies_ms.clear()

    @property
    def avg_step_ms(self) -> float:
        if not self._latencies_ms:
            return 0.0
        return float(sum(self._latencies_ms) / len(self._latencies_ms))

    def step_frame(self, user_pcm_frame: np.ndarray) -> DuplexActingPacket:
        """Process exactly one 3,200-sample (133.33 ms @ 24 kHz) user audio frame."""
        frame = np.asarray(user_pcm_frame, dtype=np.float32).reshape(-1)
        if frame.size < HARU_FRAME_SAMPLES:
            frame = np.pad(frame, (0, HARU_FRAME_SAMPLES - frame.size))
        elif frame.size > HARU_FRAME_SAMPLES:
            frame = frame[:HARU_FRAME_SAMPLES]

        pcm_tensor = torch.from_numpy(frame).unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        packet, next_state = self.model.step_duplex(
            user_audio_pcm=pcm_tensor,
            state=self.state,
            system_prompt=self.system_prompt,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.state = next_state
        self._latencies_ms.append(elapsed_ms)
        self._recorded_packets.append(packet)
        return packet

    def push_audio(self, pcm_chunk: np.ndarray) -> list[DuplexActingPacket]:
        """Push arbitrary-length 24 kHz float32 audio and yield all completed 7.5 Hz packets."""
        chunk = np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)
        self._pcm_buffer = np.concatenate((self._pcm_buffer, chunk))

        packets: list[DuplexActingPacket] = []
        while self._pcm_buffer.size >= HARU_FRAME_SAMPLES:
            frame = self._pcm_buffer[:HARU_FRAME_SAMPLES]
            self._pcm_buffer = self._pcm_buffer[HARU_FRAME_SAMPLES:]
            packets.append(self.step_frame(frame))
        return packets

    def export_vrma(self, out_path: str | Path) -> Path:
        """Export recorded session motion, expressions, and gaze into a standard `.vrma` file."""
        anim = VRMAnimationData.from_packets(
            list(self._recorded_packets),
            profile_name=self.model.profile.name,
        )
        return save_vrma(anim, out_path)
