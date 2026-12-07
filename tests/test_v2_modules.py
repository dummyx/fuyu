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
