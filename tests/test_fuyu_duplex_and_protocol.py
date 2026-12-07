from pathlib import Path

import numpy as np
import torch

from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing
from fuyu.modeling.motion_vae import CausalVRMMotionVAE
from fuyu.runtime.session import DuplexActingSession
from fuyu.vrm.protocol import (
    DuplexState,
    decode_packet_json,
    decode_packet_msgpack,
    encode_packet_json,
    encode_packet_msgpack,
)
from fuyu.vrm.spec import HARU_FRAME_SAMPLES, HARU_SAMPLE_RATE, VRM_SUBFRAMES_PER_TICK
from fuyu.vrm.vrma_io import load_vrma


def test_causal_motion_vae_streaming_matches_offline() -> None:
    torch.manual_seed(7)
    vae = CausalVRMMotionVAE(profile_name="upper_body_22")
    vae.eval()

    z_seq = torch.randn(1, 12, 64)
    with torch.no_grad():
        offline = vae.decode(z_seq)  # (1, 48, frame_dim)

        history = None
        chunks = []
        for t in range(z_seq.shape[1]):
            sub, history = vae.decode_step(z_seq[:, t, :], history)
            chunks.append(sub)
        streamed = torch.cat(chunks, dim=1)

    assert streamed.shape == offline.shape
    assert torch.allclose(streamed, offline, atol=1e-5)


def test_fuyu_duplex_turn_taking_protocol_and_vrma_export(tmp_path: Path) -> None:
    cfg = FuyuConfig(use_mock_backbone=True, procedural_prior_alpha=0.8)
    model = FuyuForDuplexActing(cfg)
    model.eval()

    session = DuplexActingSession(model, device="cpu")
    t = np.arange(HARU_FRAME_SAMPLES, dtype=np.float32) / HARU_SAMPLE_RATE
    voiced_user = (0.15 * np.sin(2.0 * np.pi * 190.0 * t)).astype(np.float32)
    silence = np.zeros(HARU_FRAME_SAMPLES, dtype=np.float32)

    states_seen = set()
    packets = []

    # 1. User speaks for 6 ticks (0.8s) -> listening / backchannel
    for _ in range(6):
        pkt = session.step_frame(voiced_user)
        states_seen.add(pkt.duplex_state)
        packets.append(pkt)

    # 2. User pauses for 8 ticks -> model responds (speaking)
    for _ in range(8):
        pkt = session.step_frame(silence)
        states_seen.add(pkt.duplex_state)
        packets.append(pkt)

    # 3. User interrupts mid-utterance -> interrupted
    interrupt_pkt = session.step_frame(voiced_user)
    states_seen.add(interrupt_pkt.duplex_state)
    packets.append(interrupt_pkt)

    assert DuplexState.LISTENING in states_seen
    assert DuplexState.SPEAKING in states_seen
    assert DuplexState.INTERRUPTED in states_seen

    # Verify wire packet contents and codecs (MsgPack + JSON)
    sample_pkt = packets[10]
    assert len(sample_pkt.vrm_subframes) == VRM_SUBFRAMES_PER_TICK
    assert "head" in sample_pkt.vrm_subframes[0].bones_quat
    assert "happy" in sample_pkt.vrm_subframes[0].expressions
    assert "aa" in sample_pkt.vrm_subframes[0].expressions

    mp_bytes = encode_packet_msgpack(sample_pkt)
    pkt_mp = decode_packet_msgpack(mp_bytes)
    assert pkt_mp.seq == sample_pkt.seq
    assert pkt_mp.duplex_state == sample_pkt.duplex_state

    json_str = encode_packet_json(sample_pkt)
    pkt_json = decode_packet_json(json_str)
    assert pkt_json.seq == sample_pkt.seq
    assert pkt_json.semantic.act_tag == sample_pkt.semantic.act_tag

    # Export full recorded duplex conversation to .vrma and reload
    vrma_path = session.export_vrma(tmp_path / "duplex_session.vrma")
    loaded = load_vrma(vrma_path)
    assert loaded.num_frames == len(packets) * VRM_SUBFRAMES_PER_TICK
