"""Unit tests for Native Fuyu v2 (Step A relabel, Phase 2 Factored VAE, Phase 3 ActionDiT, Phase 4 LoRA merge)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from fuyu.data.prepare_motionx import infer_act_from_caption
from fuyu.data.retarget_smplx_vrm import FACE_FEATURE_DIM
from fuyu.modeling.action_chunk_dit import (
    ActionChunkMeanFlowDiT,
    MotionStreamProjector,
    MotionTextContrastiveHead,
)
from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing
from fuyu.modeling.lora_merge import merge_peft_lora_into_haru
from fuyu.modeling.motion_vae_v2 import (
    FactoredCausalVRMVAE,
    FactoredVAELoss,
    sanitize_motion_window,
)
from fuyu.vrm.spec import ACT_TAG_TO_IDX, HARU_FRAME_SAMPLES, get_vrm_profile


def test_motionx_bow_regex_filters_instruments() -> None:
    assert infer_act_from_caption("playing the violin with a bow", subset="music") != ACT_TAG_TO_IDX["bow"]
    assert infer_act_from_caption("playing viola using a wooden bow", subset="perform") != ACT_TAG_TO_IDX["bow"]
    assert infer_act_from_caption("shooting an arrow with a bow", subset="haa500") != ACT_TAG_TO_IDX["bow"]
    assert infer_act_from_caption("she bows deeply to greet the audience", subset="perform") == ACT_TAG_TO_IDX["bow"]


def test_factored_causal_vrm_vae_streaming_matches_offline() -> None:
    torch.manual_seed(0)
    vae = FactoredCausalVRMVAE(
        profile_name="full_body_52",
        body_hidden_dim=64,
        body_res_blocks=2,
        face_hidden_dim=32,
        face_res_blocks=2,
    )
    vae.eval()
    prof = get_vrm_profile("full_body_52")
    n_ticks = vae.receptive_field_ticks + 6
    z = torch.randn(1, n_ticks, vae.total_latent_dim)

    off_mot, off_face = vae.decode(z)
    assert off_mot.shape == (1, n_ticks * 4, prof.frame_dim)
    assert off_face.shape == (1, n_ticks * 4, FACE_FEATURE_DIM)

    hist = None
    stream_mots, stream_faces = [], []
    for t in range(n_ticks):
        m4, f4, hist = vae.decode_step(z[:, t, :], hist)
        stream_mots.append(m4)
        stream_faces.append(f4)
    st_mot = torch.cat(stream_mots, dim=1)
    st_face = torch.cat(stream_faces, dim=1)

    assert torch.allclose(st_mot, off_mot, atol=1e-4)
    assert torch.allclose(st_face, off_face, atol=1e-4)

    # Check FP32 loss forward + backward
    vae.train()
    crit = FactoredVAELoss(profile_name="full_body_52")
    mot_in = torch.zeros(2, 16, prof.frame_dim)
    face_in = torch.zeros(2, 16, FACE_FEATURE_DIM)
    out = vae(mot_in, face_in)
    losses = crit(out, mot_in, face_in, has_face_mask_75hz=torch.tensor([[True, True, True, True], [False, False, False, False]]))
    assert torch.isfinite(losses["vae_total"])
    losses["vae_total"].backward()


def test_action_chunk_dit_dual_cfg_loss_and_contrastive() -> None:
    torch.manual_seed(1)
    dit = ActionChunkMeanFlowDiT(
        hidden_size=64,
        audio_latent_dim=16,
        latent_dim=80,
        body_latent_dim=64,
        act_embed_dim=16,
        chunk_horizon=12,
        history_ticks=4,
        d_model=64,
        num_layers=2,
        num_heads=4,
    )
    bsz = 4
    h_t = torch.randn(bsz, 64)
    aud = torch.randn(bsz, 16)
    uaud = torch.randn(bsz, 16)
    emo = torch.softmax(torch.randn(bsz, 5), dim=-1)
    va = torch.tanh(torch.randn(bsz, 2))
    act_e = torch.randn(bsz, 16)
    z_hist = torch.randn(bsz, 4, 80)
    tgt = torch.randn(bsz, 12, 80)
    has_a = torch.tensor([True, False, True, False])
    has_f = torch.ones(bsz, 12, dtype=torch.bool)

    dit.train()
    c, htok = dit.encode_conditions(h_t, aud, uaud, emo, va, act_e, z_hist, has_audio_mask=has_a)
    loss, z0_hat, t_flow = dit.compute_chunk_meanflow_loss(
        tgt, c, htok, z_hist_last=z_hist[:, -1, :], has_face_mask=has_f
    )
    assert torch.isfinite(loss) and z0_hat.shape == (bsz, 12, 80) and t_flow.shape == (bsz,)
    loss.backward()

    dit.eval()
    s_audio = dit.sample_chunk(h_t, aud, uaud, emo, va, act_e, z_hist, steps=2, has_audio=True)
    s_noaud = dit.sample_chunk(h_t, None, None, emo, va, act_e, None, steps=2, has_audio=False)
    assert s_audio.shape == (bsz, 12, 80) and torch.isfinite(s_audio).all()
    assert s_noaud.shape == (bsz, 12, 80) and torch.isfinite(s_noaud).all()

    ctr = MotionTextContrastiveHead(hidden_size=64, latent_dim=80, proj_dim=32)
    ctr_loss = ctr(tgt, h_t)
    assert torch.isfinite(ctr_loss)
    rec = ctr.retrieval_recall_at_k(tgt, h_t, ks=(1, 3), pool_size=4)
    assert 0.0 <= rec["r_at_1"] <= rec["r_at_3"] <= 1.0


def test_motion_stream_projector_zero_init() -> None:
    proj = MotionStreamProjector(latent_dim=80, hidden_size=256)
    out = proj(torch.randn(2, 5, 80))
    assert out.shape == (2, 5, 256)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-7)


def test_v2_checkpoint_roundtrip_and_idle_drift(tmp_path: Path) -> None:
    torch.manual_seed(7)
    vae = FactoredCausalVRMVAE(
        profile_name="full_body_52",
        body_hidden_dim=64,
        body_res_blocks=2,
        face_hidden_dim=32,
        face_res_blocks=2,
    )
    dit = ActionChunkMeanFlowDiT(
        hidden_size=2560,
        audio_latent_dim=64,
        latent_dim=vae.total_latent_dim,
        body_latent_dim=vae.body_latent_dim,
        chunk_horizon=8,
        history_ticks=4,
        d_model=64,
        num_layers=2,
        num_heads=4,
    )
    cfg = FuyuConfig(backend="mock", use_mock_backbone=True, vrm_profile="full_body_52", architecture="v2")
    m = FuyuForDuplexActing(cfg)
    ckpt_path = tmp_path / "v2_smoke.pt"
    torch.save(
        {
            "checkpoint_version": "fuyu.v2",
            "factored_vae": vae.state_dict(),
            "vae_config": vae.config_dict(),
            "action_dit": dit.state_dict(),
            "dit_config": dit.config_dict(),
            "semantic_head": m.semantic_head.state_dict(),
            "config": {"architecture": "v2", "vrm_profile": "full_body_52"},
        },
        ckpt_path,
    )

    m2 = FuyuForDuplexActing(FuyuConfig(backend="mock", use_mock_backbone=True))
    m2.load_acting_checkpoint(ckpt_path)
    assert m2.config.architecture == "v2" and m2.profile.name == "full_body_52"
    m2.eval()

    state = m2.init_stream_state(batch_size=1)
    silent = torch.zeros(1, HARU_FRAME_SAMPLES)
    max_xz = 0.0
    max_yaw = 0.0
    for tick in range(90):
        pkt, state = m2.step_duplex(silent, state)
        assert len(pkt.vrm_subframes) == 4
        assert len(pkt.vrm_subframes[0].bones_quat) == 52
        if tick >= 30:
            for sf in pkt.vrm_subframes:
                hx, _, hz = sf.hips_position
                max_xz = max(max_xz, math.hypot(hx, hz))
                qx, qy, qz, qw = sf.bones_quat["hips"]
                yaw = abs(math.degrees(math.atan2(2.0 * (qw * qy + qx * qz), 1.0 - 2.0 * (qy * qy + qz * qz))))
                max_yaw = max(max_yaw, yaw)
    assert max_xz < 0.05 and max_yaw < 5.0


def test_lora_merge_exact_numerical_equivalence(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    ad_dir = tmp_path / "adapter"
    out_dir = tmp_path / "merged"
    base_dir.mkdir()
    ad_dir.mkdir()

    w0 = torch.randn(16, 12, dtype=torch.bfloat16)
    save_file({"lm.layers.0.self_attn.q_proj.weight": w0, "other.weight": torch.ones(4)}, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text('{"hidden_size": 16}', encoding="utf-8")
    (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    a = torch.randn(4, 12, dtype=torch.float32) * 0.1
    b = torch.randn(16, 4, dtype=torch.float32) * 0.1
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a,
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b,
        },
        str(ad_dir / "adapter_model.safetensors"),
    )
    (ad_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")

    merge_peft_lora_into_haru(base_dir, ad_dir, out_dir)
    merged = load_file(str(out_dir / "model.safetensors"))
    expected = (w0.float() + (b @ a) * (8.0 / 4.0)).to(torch.bfloat16)
    assert torch.equal(merged["lm.layers.0.self_attn.q_proj.weight"], expected)
    assert (out_dir / "config.json").is_file() and (out_dir / "tokenizer.json").is_file()


def test_feature_backbone_factory_validation() -> None:
    import inspect

    import pytest

    from fuyu.data.prepare_beat2 import prepare_beat2_dataset
    from fuyu.data.prepare_motionx import prepare_motionx
    from fuyu.data.prepare_seamless import prepare_seamless
    from fuyu.modeling.haru_backbone import create_haru_feature_backbone

    with pytest.raises(ValueError, match="Unsupported backend"):
        create_haru_feature_backbone(backend="invalid_backend")

    for fn in (prepare_beat2_dataset, prepare_motionx, prepare_seamless):
        assert "backend" in inspect.signature(fn).parameters


def test_sanitize_motion_window_removes_teleport_spike_and_preserves_beat2() -> None:
    prof = get_vrm_profile("full_body_52")
    lo = prof.num_bones * 6
    hi = lo + 3
    # 1. Clean standing BEAT2-like motion (|hips| <= 0.25 m) must remain bit-for-bit identical
    clean = torch.zeros(2, 20, prof.frame_dim)
    clean[:, :, lo:hi] = torch.linspace(-0.2, 0.2, 20).view(1, 20, 1) * 0.5
    out_clean = sanitize_motion_window(clean, prof)
    assert torch.equal(out_clean, clean)

    # 2. 4.2 m 1-frame SMPL-H tracking spike must be interpolated away
    spiked = clean.clone()
    spiked[0, 10, lo + 2] = 4.2
    out_fixed = sanitize_motion_window(spiked, prof)
    assert float(out_fixed[0, 10, lo + 2].abs().item()) < 0.25
    assert torch.allclose(out_fixed[0, 10, lo:hi], 0.5 * (clean[0, 9, lo:hi] + clean[0, 11, lo:hi]), atol=1e-5)


def test_v2_act_temporal_ensembling_and_hips_smoothing(tmp_path: Path) -> None:
    torch.manual_seed(7)
    vae = FactoredCausalVRMVAE(
        profile_name="full_body_52",
        body_latent_dim=16,
        face_latent_dim=8,
        body_hidden_dim=64,
        body_res_blocks=2,
        face_hidden_dim=32,
        face_res_blocks=1,
    )
    dit = ActionChunkMeanFlowDiT(
        hidden_size=2560,
        audio_latent_dim=64,
        latent_dim=vae.total_latent_dim,
        body_latent_dim=vae.body_latent_dim,
        chunk_horizon=8,
        history_ticks=4,
        d_model=64,
        num_layers=2,
        num_heads=4,
    )
    m = FuyuForDuplexActing(FuyuConfig(backend="mock", use_mock_backbone=True, vrm_profile="full_body_52"))
    ckpt_path = tmp_path / "v2_ens.pt"
    torch.save(
        {
            "checkpoint_version": "fuyu.v2",
            "factored_vae": vae.state_dict(),
            "vae_config": vae.config_dict(),
            "action_dit": dit.state_dict(),
            "dit_config": dit.config_dict(),
            "semantic_head": m.semantic_head.state_dict(),
            "config": {"architecture": "v2", "vrm_profile": "full_body_52"},
        },
        ckpt_path,
    )
    m.load_acting_checkpoint(ckpt_path)
    m.config.dit_ensemble_decay = 0.25
    m.eval()

    state = m.init_stream_state(batch_size=1)
    silent = torch.zeros(1, HARU_FRAME_SAMPLES)
    for _ in range(15):
        pkt, state = m.step_duplex(silent, state)
        assert len(state.chunk_ensemble_buf) <= dit.chunk_horizon - 1
        assert all(k >= state.seq for k in state.chunk_ensemble_buf)
        assert state.prev_hips_pos_1 is not None and state.prev_hips_pos_2 is not None
        for sf in pkt.vrm_subframes:
            hx, hy, hz = sf.hips_position
            assert abs(hx) <= m.config.v2_hips_max_xz_m + 1e-4
            assert abs(hz) <= m.config.v2_hips_max_xz_m + 1e-4
            assert abs(hy) <= m.config.v2_hips_max_y_m + 1e-4

    # Interruption must clear stale chunk predictions immediately
    assert max(len(v) for v in state.chunk_ensemble_buf.values()) > 1
    state.was_model_speaking = True
    loud_user = torch.full((1, HARU_FRAME_SAMPLES), 0.15)
    orig_step = m.backbone.step

    def _mock_interrupt_step(*args, **kwargs):
        ho, hs = orig_step(*args, **kwargs)
        ho.is_model_speaking = False
        ho.is_user_speaking = True
        return ho, hs

    m.backbone.step = _mock_interrupt_step  # type: ignore[method-assign]
    _, state = m.step_duplex(loud_user, state)
    assert all(len(v) == 1 for v in state.chunk_ensemble_buf.values())


def test_sanitize_motion_window_denoises_seamless_hips_and_motionx_rot6d() -> None:
    torch.manual_seed(0)
    prof = get_vrm_profile("full_body_52")
    lo = prof.num_bones * 6
    hi = lo + 3
    t_len = 60

    # Valid identity rot6d baseline
    base = torch.zeros(1, t_len, prof.frame_dim)
    r6_id = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).view(1, 1, 1, 6).expand(1, t_len, prof.num_bones, 6)
    base[:, :, :lo] = r6_id.reshape(1, t_len, lo)

    # 1. Seamless-like high-jerk hips flicker (> 1000 m/s^3) must drop < 60 m/s^3
    flicker = base.clone()
    flicker[:, :, lo:hi] = torch.randn(1, t_len, 3) * 0.04
    d3_before = (flicker[:, 3:, lo:hi] - 3 * flicker[:, 2:-1, lo:hi] + 3 * flicker[:, 1:-2, lo:hi] - flicker[:, :-3, lo:hi]) * 27000.0
    assert float(torch.linalg.norm(d3_before, dim=-1).mean().item()) > 1000.0
    cleaned_h = sanitize_motion_window(flicker, prof)
    d3_after = (cleaned_h[:, 3:, lo:hi] - 3 * cleaned_h[:, 2:-1, lo:hi] + 3 * cleaned_h[:, 1:-2, lo:hi] - cleaned_h[:, :-3, lo:hi]) * 27000.0
    assert float(torch.linalg.norm(d3_after, dim=-1).mean().item()) < 60.0

    # 2. Motion-X++-like noisy monocular rot6d (> 40,000) must drop < 15,000 and stay orthonormal on SO(3)
    noisy_r = base.clone()
    noisy_r[:, :, :lo] = noisy_r[:, :, :lo] + torch.randn(1, t_len, lo) * 0.05
    r_before = (noisy_r[:, 3:, :lo] - 3 * noisy_r[:, 2:-1, :lo] + 3 * noisy_r[:, 1:-2, :lo] - noisy_r[:, :-3, :lo]) * 27000.0
    assert float(torch.linalg.norm(r_before, dim=-1).mean().item()) > 40000.0
    cleaned_r = sanitize_motion_window(noisy_r, prof)
    r_after = (cleaned_r[:, 3:, :lo] - 3 * cleaned_r[:, 2:-1, :lo] + 3 * cleaned_r[:, 1:-2, :lo] - cleaned_r[:, :-3, :lo]) * 27000.0
    assert float(torch.linalg.norm(r_after, dim=-1).mean().item()) < 15000.0
    r6_out = cleaned_r[0, :, :lo].reshape(t_len, prof.num_bones, 6)
    b1, b2 = r6_out[..., :3], r6_out[..., 3:6]
    assert torch.allclose(torch.linalg.norm(b1, dim=-1), torch.ones(t_len, prof.num_bones), atol=1e-4)
    assert torch.allclose(torch.linalg.norm(b2, dim=-1), torch.ones(t_len, prof.num_bones), atol=1e-4)
    assert float((b1 * b2).sum(dim=-1).abs().max().item()) < 1e-4


def test_motion_stream_projector_hard_norm_cap() -> None:
    mp = MotionStreamProjector(latent_dim=112, hidden_size=2560, max_output_norm=4.0)
    z = torch.randn(2, 8, 112) * 100.0
    assert torch.all(mp(z) == 0.0)
    with torch.no_grad():
        mp.fc2.weight.fill_(1.0)
        mp.gate.fill_(5.0)
    out = mp(z)
    norms = torch.linalg.norm(out.float(), dim=-1)
    assert float(norms.max().item()) <= 4.0 + 1e-3


def test_chunk_xfade_replans_on_interrupt_and_act_shift(tmp_path: Path) -> None:
    torch.manual_seed(11)
    vae = FactoredCausalVRMVAE(
        profile_name="full_body_52",
        body_latent_dim=16,
        face_latent_dim=8,
        body_hidden_dim=64,
        body_res_blocks=2,
        face_hidden_dim=32,
        face_res_blocks=1,
    )
    dit = ActionChunkMeanFlowDiT(
        hidden_size=2560,
        audio_latent_dim=64,
        latent_dim=vae.total_latent_dim,
        body_latent_dim=vae.body_latent_dim,
        chunk_horizon=8,
        history_ticks=4,
        d_model=64,
        num_layers=2,
        num_heads=4,
        cond_mode="factored",
    )
    m = FuyuForDuplexActing(FuyuConfig(backend="mock", use_mock_backbone=True, vrm_profile="full_body_52"))
    ckpt_path = tmp_path / "v2_xfade.pt"
    torch.save(
        {
            "checkpoint_version": "fuyu.v2",
            "factored_vae": vae.state_dict(),
            "vae_config": vae.config_dict(),
            "latent_mean": torch.zeros(vae.total_latent_dim),
            "latent_std": torch.ones(vae.total_latent_dim) * 1.5,
            "action_dit": dit.state_dict(),
            "dit_config": dit.config_dict(),
            "semantic_head": m.semantic_head.state_dict(),
            "config": {"architecture": "v2", "vrm_profile": "full_body_52"},
        },
        ckpt_path,
    )
    m.load_acting_checkpoint(ckpt_path)
    assert m.action_dit is not None and m.action_dit.cond_mode == "factored"
    m.eval()

    state = m.init_stream_state(batch_size=1)
    silent = torch.zeros(1, HARU_FRAME_SAMPLES)
    for _ in range(6):
        _, state = m.step_duplex(silent, state)
    assert state.active_chunk is not None and 1 <= state.active_chunk_cursor <= m.config.dit_chunk_exec_ticks

    # Interruption must force immediate replan (active_chunk_cursor resets to 1 after consuming tick 0)
    state.was_model_speaking = True
    orig_step = m.backbone.step

    def _mock_interrupt(*args, **kwargs):
        ho, hs = orig_step(*args, **kwargs)
        ho.is_model_speaking = False
        ho.is_user_speaking = True
        return ho, hs

    m.backbone.step = _mock_interrupt  # type: ignore[method-assign]
    _, state = m.step_duplex(torch.full((1, HARU_FRAME_SAMPLES), 0.15), state)
    assert state.active_chunk_cursor == 1 and state.prev_chunk_tail is None


def test_curated_motionx_and_seamless_act_labeling() -> None:
    import numpy as np

    from fuyu.data.prepare_motionx import infer_curated_act
    from fuyu.data.prepare_seamless import infer_seamless_act_labels

    # Reject non-conversational / noisy clips
    assert infer_curated_act("The person is simulating surfing movements on a wave", "animation") is None
    assert infer_curated_act("Playing violin with a bow", "music") is None
    assert infer_curated_act("The person is performing air guitar and nodding to the beat", "haa500") is None
    assert infer_curated_act("The person is acting out being knocked over while relaxing", "animation") is None
    assert infer_curated_act("The person is performing a standing long jump and pointing ahead", "animation") is None
    assert infer_curated_act("The person is putting on a jacket while standing", "animation") is None

    # Accept genuine conversational acts
    assert infer_curated_act("The person waves their right hand hello warmly.", "haa500", "arm_wave_1") == ACT_TAG_TO_IDX["wave"]
    assert infer_curated_act("The person performs a formal bow at the waist.", "haa500") == ACT_TAG_TO_IDX["bow"]
    assert infer_curated_act("The person shrugs both shoulders uncertainly.", "idea400") == ACT_TAG_TO_IDX["shrug"]
    assert infer_curated_act("The person nods their head emphatically.", "idea400") == ACT_TAG_TO_IDX["nod_emphatic"]
    assert infer_curated_act("The person shakes their head side to side.", "idea400") == ACT_TAG_TO_IDX["shake_head_no"]
    assert infer_curated_act("The person puts a hand on their chin deep in thought.", "idea400") == ACT_TAG_TO_IDX["think_hand_chin"]

    # Seamless adaptive VAD detects speaking even on quiet headset RMS (~0.005)
    prof = get_vrm_profile("full_body_52")
    n_ticks = 20
    mot = torch.zeros(n_ticks * 4, prof.frame_dim)
    r6_id = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).view(1, 1, 6).expand(n_ticks * 4, prof.num_bones, 6)
    mot[:, : prof.num_bones * 6] = r6_id.reshape(n_ticks * 4, -1)
    rms = np.array([0.0005] * 10 + [0.006] * 10, dtype=np.float32)
    emo = np.zeros((n_ticks, 5), dtype=np.float32)
    role, act = infer_seamless_act_labels(mot, tick_rms=rms, emo_75=emo)
    assert int((role == 0).sum()) >= 8
    assert int((act == ACT_TAG_TO_IDX["beat_subtle"]).sum()) >= 8
