"""Real-time duplex streaming wire protocol (`fuyu.duplex.v1`).

Emitted once per 7.5 Hz Haru tick (133.33 ms), carrying:
- Duplex conversational state & text token delta
- 3,200-sample 24 kHz audio chunk
- Semantic emotion weights, valence/arousal, and communicative act tag
- 4 VRM subframes @ 30 Hz (`offset_ms` = 0, 33.33, 66.67, 100.0) ready for SLERP rendering
"""

from __future__ import annotations

import base64
from enum import StrEnum
from typing import Literal

import msgpack
import numpy as np
from pydantic import BaseModel, Field

from fuyu.vrm.spec import HARU_FRAME_SAMPLES, HARU_SAMPLE_RATE


class DuplexState(StrEnum):
    LISTENING = "listening"
    SPEAKING = "speaking"
    BACKCHANNEL = "backchannel"
    INTERRUPTED = "interrupted"


class AudioChunk(BaseModel):
    """24 kHz audio chunk aligned to one 7.5 Hz Haru tick."""

    sample_rate: int = HARU_SAMPLE_RATE
    samples: int = HARU_FRAME_SAMPLES
    encoding: Literal["pcm_f32le", "pcm_s16le", "silence"] = "pcm_s16le"
    data_b64: str = ""

    @classmethod
    def from_float32(cls, pcm: np.ndarray, sample_rate: int = HARU_SAMPLE_RATE) -> AudioChunk:
        pcm_f32 = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if np.max(np.abs(pcm_f32)) < 1e-6:
            return cls(
                sample_rate=sample_rate,
                samples=int(pcm_f32.size),
                encoding="silence",
                data_b64="",
            )
        pcm_s16 = np.clip(pcm_f32 * 32767.0, -32768.0, 32767.0).astype("<i2")
        return cls(
            sample_rate=sample_rate,
            samples=int(pcm_f32.size),
            encoding="pcm_s16le",
            data_b64=base64.b64encode(pcm_s16.tobytes()).decode("ascii"),
        )

    def to_float32(self) -> np.ndarray:
        if self.encoding == "silence" or not self.data_b64:
            return np.zeros(self.samples, dtype=np.float32)
        raw = base64.b64decode(self.data_b64)
        if self.encoding == "pcm_s16le":
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
        return np.frombuffer(raw, dtype="<f4").copy()


class LookAtTarget(BaseModel):
    """VRM 1.0 eye gaze target angles in degrees (VRMC_vrm_animation lookAt convention)."""

    yaw_deg: float = 0.0
    pitch_deg: float = 0.0


class SemanticActingState(BaseModel):
    """High-level semantic emotion & communicative intent at 7.5 Hz."""

    act_tag: str = "listen_idle"
    act_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    valence: float = Field(default=0.0, ge=-1.0, le=1.0)
    arousal: float = Field(default=0.0, ge=-1.0, le=1.0)
    emotion: dict[str, float] = Field(
        default_factory=lambda: {
            "happy": 0.0,
            "angry": 0.0,
            "sad": 0.0,
            "relaxed": 0.2,
            "surprised": 0.0,
        }
    )


class VRMSubframe(BaseModel):
    """Single 30 Hz VRM 1.0 frame (quaternion rotations + expressions + gaze)."""

    subframe_idx: int = Field(ge=0, le=3)
    offset_ms: float = 0.0
    hips_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bones_quat: dict[str, tuple[float, float, float, float]] = Field(default_factory=dict)
    expressions: dict[str, float] = Field(default_factory=dict)
    look_at: LookAtTarget = Field(default_factory=LookAtTarget)
    foot_contact: tuple[bool, bool] | None = None


class DuplexActingPacket(BaseModel):
    """Canonical real-time streaming packet (`fuyu.duplex.v1`) emitted at 7.5 Hz."""

    schema_id: Literal["fuyu.duplex.v1"] = Field(default="fuyu.duplex.v1", alias="schema")
    seq: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0.0)
    profile: str = "upper_body_22"
    duplex_state: DuplexState = DuplexState.LISTENING
    text_delta: str = ""
    audio: AudioChunk = Field(default_factory=AudioChunk)
    semantic: SemanticActingState = Field(default_factory=SemanticActingState)
    vrm_subframes: list[VRMSubframe] = Field(default_factory=list)

    model_config = {"populate_by_name": True}


def encode_packet_msgpack(packet: DuplexActingPacket) -> bytes:
    """Serialize packet to compact MessagePack bytes for WebSocket/WebRTC streaming."""
    payload = packet.model_dump(by_alias=True, mode="json")
    return msgpack.packb(payload, use_bin_type=True)


def decode_packet_msgpack(data: bytes) -> DuplexActingPacket:
    """Deserialize a MessagePack binary frame into a `DuplexActingPacket`."""
    payload = msgpack.unpackb(data, raw=False)
    return DuplexActingPacket.model_validate(payload)


def encode_packet_json(packet: DuplexActingPacket) -> str:
    """Serialize packet to UTF-8 JSON (useful for debugging and web prototypes)."""
    return packet.model_dump_json(by_alias=True)


def decode_packet_json(text: str) -> DuplexActingPacket:
    """Deserialize UTF-8 JSON into a `DuplexActingPacket`."""
    return DuplexActingPacket.model_validate_json(text)
