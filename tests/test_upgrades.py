"""Unit tests for calibration fixes, MeanFlow convergence, TextGrid parsing, splits, eval, and server APIs."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from fuyu.acting.semantic_engine import RealSemanticEmotionEngine
from fuyu.data.dataset import DuplexActingDataset, extract_speaker_id, split_clip_files
from fuyu.data.prepare_beat2 import beat2_script_emotion_prior
from fuyu.data.retarget_smplx_vrm import (
    compute_foot_contact_labels,
    retarget_smplx_to_vrm_motion,
    slice_motion_profile,
)
from fuyu.data.textgrid import align_words_to_haru_tokens, parse_textgrid_str, windowed_transcript
from fuyu.eval.metrics import evaluate_checkpoint
from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing
from fuyu.modeling.motion_meanflow import MotionMeanFlowHead
from fuyu.modeling.motion_vae import CausalVRMMotionVAE
from fuyu.modeling.semantic_head import SemanticActingHead
from fuyu.runtime.server import create_app
from fuyu.train.train_acting_heads import train_acting_heads
from fuyu.train.train_motion_vae import train_motion_vae
from fuyu.vrm.kinematics import (
    forward_kinematics,
    identity_rot6d,
    pack_motion_vector,
    quat_to_matrix,
    rot6d_to_matrix,
    unpack_motion_vector,
)
from fuyu.vrm.protocol import DuplexState
from fuyu.vrm.spec import ACT_TAG_TO_IDX, ACT_TAGS, EMOTION_PRESETS, get_vrm_profile


def test_meanflow_one_step_convergence() -> None:
    """Ensure MeanFlow `t=0` (data) <-> `t=1` (noise) endpoint matches `sample_one_step`."""
    torch.manual_seed(0)
    head = MotionMeanFlowHead(
        hidden_size=16,
        audio_latent_dim=4,
        motion_latent_dim=8,
        act_embed_dim=4,
        mlp_hidden_dim=64,
        num_layers=2,
        time_embed_dim=32,
        proprioception_dropout=0.0,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)

    # Two distinct conditioning vectors -> two well-separated target latents
    cond_raw = torch.zeros(2, 64)
    cond_raw[0, :32] = 1.5
    cond_raw[1, 32:] = -1.5
    targets = torch.tensor(
        [
            [1.0, -1.0, 0.8, -0.8, 0.5, -0.5, 1.0, -1.0],
            [-1.0, 1.0, -0.8, 0.8, -0.5, 0.5, -1.0, 1.0],
        ],
        dtype=torch.float32,
    )

    head.train()
    batch_cond = cond_raw.repeat(32, 1)
    batch_tgt = targets.repeat(32, 1)
    for _ in range(140):
        opt.zero_grad(set_to_none=True)
        loss = head.compute_meanflow_loss(batch_tgt, batch_cond)
        loss.backward()
        opt.step()

    head.eval()
    pred = head.sample_one_step(cond_raw, noise_scale=0.0)
    mse = float(torch.mean((pred - targets) ** 2).item())
    assert torch.isfinite(pred).all()
    assert mse < 0.10, f"MeanFlow 1-step recovery failed (MSE={mse:.4f})"


def test_smplx_retarget_yaw_alignment_and_hips_stabilization() -> None:
    """Root yaw aligns to +Z; upper_body_22 soft-clamps floating outliers while full_body_52 keeps raw."""
    num_frames = 32
    poses = torch.zeros(num_frames, 55, 3)
    # Rotate root `hips` (joint 0) by +45 degrees around +Y
    poses[:, 0, 1] = math.pi / 4.0

    # Frame 0 starts crouched (-0.8 m below standing median), frames 1..31 stand with a huge spike
    hips = torch.zeros(num_frames, 3)
    hips[0, 1] = -0.8
    hips[1:, 1] = 0.0
    hips[-1, 1] = 0.85  # +0.85 m floating spike
    hips[-1, 2] = -0.90  # large walking Z offset

    prof_upper = get_vrm_profile("upper_body_22")
    m_upper = retarget_smplx_to_vrm_motion(poses, hips, profile_name="upper_body_22")
    r6_u, hips_u, _ = unpack_motion_vector(m_upper, prof_upper)
    mats_u = rot6d_to_matrix(r6_u)
    fwd_z = mats_u[:, prof_upper.bone_index("hips"), 2, 2].median().item()
    assert fwd_z > 0.99, f"Expected root facing +Z after yaw alignment, got fwd_z={fwd_z}"
    assert hips_u is not None
    assert float(hips_u[:, 0].abs().max()) <= 0.12 + 1e-5
    assert float(hips_u[:, 1].abs().max()) <= 0.06 + 1e-5
    assert float(hips_u[:, 2].abs().max()) <= 0.12 + 1e-5

    # full_body_52 stays unclamped for walking
    prof_full = get_vrm_profile("full_body_52")
    m_full = retarget_smplx_to_vrm_motion(poses, hips, profile_name="full_body_52")
    _, hips_f, _ = unpack_motion_vector(m_full, prof_full)
    assert hips_f is not None
    assert float(hips_f[:, 1].abs().max()) > 0.5


def test_procedural_prior_elbows_bend_forward() -> None:
    """Verify procedural fallback bends both left and right forearms forward (+Z) via FK."""
    cfg = FuyuConfig(use_mock_backbone=True, backend="mock")
    model = FuyuForDuplexActing(cfg)
    profile = get_vrm_profile("upper_body_22")

    prior = model._procedural_pose_prior(t_sec=0.5, duplex_state=DuplexState.SPEAKING)
    local_mats = torch.eye(3).unsqueeze(0).repeat(profile.num_bones, 1, 1)
    for b_idx, bone in enumerate(profile.bones):
        if bone in prior:
            q = torch.tensor(prior[bone], dtype=torch.float32)
            local_mats[b_idx] = quat_to_matrix(q)

    pos = forward_kinematics(local_mats, profile)  # (J, 3)
    l_elbow_z = float(pos[profile.bone_index("leftLowerArm"), 2])
    l_hand_z = float(pos[profile.bone_index("leftHand"), 2])
    r_elbow_z = float(pos[profile.bone_index("rightLowerArm"), 2])
    r_hand_z = float(pos[profile.bone_index("rightHand"), 2])

    assert l_hand_z > l_elbow_z + 0.05, f"Left forearm bent backward: elbow_z={l_elbow_z}, hand_z={l_hand_z}"
    assert r_hand_z > r_elbow_z + 0.05, f"Right forearm bent backward: elbow_z={r_elbow_z}, hand_z={r_hand_z}"


def test_textgrid_parser_and_token_aligner() -> None:
    sample_tg = """
File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 2.0
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2.0
        intervals: size = 4
        intervals [1]:
            xmin = 0.0
            xmax = 0.2
            text = "sil"
        intervals [2]:
            xmin = 0.2
            xmax = 0.6
            text = "hello"
        intervals [3]:
            xmin = 0.6
            xmax = 0.8
            text = ""
        intervals [4]:
            xmin = 0.8
            xmax = 1.4
            text = "world"
"""
    words = parse_textgrid_str(sample_tg)
    assert [w.word for w in words] == ["hello", "world"]
    assert windowed_transcript(words, center_s=0.5, half_win_s=0.5) == "hello world"

    class _DummyTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False):
            class _Enc:
                ids = [100 + idx for idx, _ in enumerate(text.strip().split())] + [200]

            return _Enc()

    pad_id = 999
    toks = align_words_to_haru_tokens(words, _DummyTokenizer(), num_ticks=20, pad_token_id=pad_id)
    assert toks.shape == (20,)
    non_pad = np.where(toks != pad_id)[0]
    assert non_pad.size == 4
    assert np.all(np.diff(non_pad) >= 1)


def _write_dummy_npz(
    path: Path,
    num_ticks: int = 36,
    act_id: int = 6,
    with_interrupt: bool = False,
    profile_name: str = "upper_body_22",
) -> None:
    profile = get_vrm_profile(profile_name)
    n_frames = num_ticks * 4
    r6 = identity_rot6d(n_frames, profile.num_bones)
    r6[:, profile.bone_index("rightHand"), 4] = torch.cos(torch.linspace(0, 1.0, n_frames))
    r6[:, profile.bone_index("rightHand"), 5] = torch.sin(torch.linspace(0, 1.0, n_frames))
    motion = pack_motion_vector(r6, profile).numpy().astype(np.float32)

    acts = np.full((num_ticks,), act_id, dtype=np.int64)
    if with_interrupt and num_ticks >= 20:
        acts[12:16] = ACT_TAG_TO_IDX["interrupt_yield"]
        acts[16:] = ACT_TAG_TO_IDX["listen_idle"]

    emo = np.zeros((num_ticks, len(EMOTION_PRESETS)), dtype=np.float32)
    emo[:, act_id % len(EMOTION_PRESETS)] = 0.6
    np.savez(
        path,
        motion_30hz=motion,
        haru_hidden=np.random.randn(num_ticks, 2560).astype(np.float16) * 0.1,
        audio_latent=np.random.randn(num_ticks, 64).astype(np.float32) * 0.2,
        emotion=emo,
        valence_arousal=np.zeros((num_ticks, 2), dtype=np.float32),
        act_idx=acts,
        look_at_deg=np.zeros((num_ticks, 2), dtype=np.float32),
        blink=np.zeros((num_ticks, 1), dtype=np.float32),
        duplex_role=np.zeros((num_ticks,), dtype=np.int8),
    )


def test_clip_level_split_and_act_class_weights(tmp_path: Path) -> None:
    for i in range(6):
        stem = f"en__clip_{i}"
        _write_dummy_npz(tmp_path / f"{stem}.npz", act_id=6)
        _write_dummy_npz(tmp_path / f"{stem}__listen.npz", act_id=0)
        _write_dummy_npz(tmp_path / f"{stem}__interrupt.npz", act_id=6, with_interrupt=True)

    train_files, val_files = split_clip_files(tmp_path, val_ratio=0.3, seed=42)
    assert train_files and val_files
    train_stems = {f.stem.replace("__listen", "").replace("__interrupt", "") for f in train_files}
    val_stems = {f.stem.replace("__listen", "").replace("__interrupt", "") for f in val_files}
    assert train_stems.isdisjoint(val_stems), "Variant files leaked across train/val split!"

    ds = DuplexActingDataset(files=train_files, window_ticks=16, samples_per_clip=2, deterministic=True)
    weights = ds.compute_act_class_weights()
    assert weights.shape == (len(ACT_TAGS),)
    # Dominant class (6) should have lower weight than rare class (interrupt_yield)
    assert float(weights[ACT_TAG_TO_IDX["interrupt_yield"]]) > float(weights[6])


def test_eval_metrics_harness_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "npz"
    data_dir.mkdir()
    for i in range(5):
        _write_dummy_npz(data_dir / f"en__s{i}.npz", num_ticks=32, act_id=6)
        _write_dummy_npz(data_dir / f"en__s{i}__interrupt.npz", num_ticks=32, act_id=6, with_interrupt=True)

    vae_ckpt = tmp_path / "vae.pt"
    act_ckpt = tmp_path / "acting.pt"
    train_motion_vae(
        data_dir=data_dir,
        output_path=vae_ckpt,
        epochs=2,
        batch_size=4,
        window_ticks=24,
        samples_per_clip=2,
        device_str="cpu",
    )
    train_acting_heads(
        data_dir=data_dir,
        vae_ckpt=vae_ckpt,
        output_path=act_ckpt,
        epochs=2,
        batch_size=4,
        window_ticks=24,
        samples_per_clip=2,
        device_str="cpu",
    )

    out_json = tmp_path / "eval.json"
    metrics = evaluate_checkpoint(
        data_dir=data_dir,
        ckpt_path=act_ckpt,
        window_ticks=24,
        device_str="cpu",
        out_json=out_json,
    )
    assert out_json.exists()
    for key in (
        "vae_mpjpe_mm",
        "vae_rot_deg",
        "emotion_mae",
        "emotion_macro_f1",
        "act_accuracy",
        "act_macro_f1",
        "motion_diversity_fk_m",
        "beat_consistency_score",
        "mean_jerk_mps3",
    ):
        assert math.isfinite(float(metrics[key])), f"Non-finite metric {key}: {metrics[key]}"


def test_fastapi_server_endpoints_mock() -> None:
    app = create_app(backend="mock", acting_ckpt=None, enable_semantic_teacher=False, device_str="cpu")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["schema"] == "fuyu.duplex.v1"

    r_cards = client.get("/api/cards")
    assert r_cards.status_code == 200
    assert len(r_cards.json()["cards"]) >= 3

    r_presets = client.get("/api/vrma-presets")
    assert r_presets.status_code == 200
    assert "presets" in r_presets.json()

    r_missing = client.get("/api/vrma-presets/nonexistent")
    assert r_missing.status_code == 404

    # Upload valid 0.5s mono 16 kHz WAV -> resampled to 24 kHz
    buf = io.BytesIO()
    sf.write(buf, np.zeros((8000,), dtype=np.float32), 16000, format="WAV")
    r_ref_ok = client.post("/api/reference-audio", content=buf.getvalue())
    assert r_ref_ok.status_code == 200
    body = r_ref_ok.json()
    assert body["ok"] is True
    assert body["sample_rate"] == 24000
    assert abs(body["duration_s"] - 0.5) < 0.05

    # Invalid bytes -> 400
    r_ref_bad = client.post("/api/reference-audio", content=b"not-a-wav")
    assert r_ref_bad.status_code == 400


def test_foot_contact_and_profile_slicing() -> None:
    """Left foot planted while right leg swings -> left contact > right contact; 52->22 slicing works."""
    prof52 = get_vrm_profile("full_body_52")
    prof22 = get_vrm_profile("upper_body_22")
    t_len = 24
    poses = torch.zeros(t_len, 55, 3)
    # Swing rightUpperLeg (index 2) rapidly so right foot lifts off the floor and moves fast
    t = torch.linspace(0.0, 1.0, t_len)
    poses[:, 2, 0] = -0.9 * torch.sin(math.pi * t)
    hips = torch.zeros(t_len, 3)
    hips[:, 1] = 0.0
    hips[-1, 1] = 0.5  # big outlier to test upper-body tanh clamping on slice

    m52 = retarget_smplx_to_vrm_motion(poses, hips, profile_name="full_body_52")
    assert m52.shape == (t_len, prof52.frame_dim)
    r6_52, hips_52, fc_52 = unpack_motion_vector(m52, prof52)
    assert fc_52 is not None
    # Verify direct helper agrees and left foot stays planted more than swinging right foot
    fc_direct = compute_foot_contact_labels(rot6d_to_matrix(r6_52), prof52, hips_delta_pos=hips_52)
    assert torch.allclose(fc_52, fc_direct)
    assert float(fc_52[:, 0].mean()) > float(fc_52[:, 1].mean()) + 0.2

    # Slice full_body_52 -> upper_body_22
    m22 = slice_motion_profile(m52, "full_body_52", "upper_body_22", clamp_upper_body_hips=True)
    assert m22.shape == (t_len, prof22.frame_dim)
    r6_22, hips_22, fc_22 = unpack_motion_vector(m22, prof22)
    assert fc_22 is None and hips_22 is not None
    assert float(hips_22[:, 1].abs().max()) <= 0.06 + 1e-5
    # Verify head bone 6D rotation matches identically after slicing
    assert torch.allclose(
        r6_22[:, prof22.bone_index("head")], r6_52[:, prof52.bone_index("head")]
    )


def test_batched_semantic_helpers_offline() -> None:
    """Confirm batched SER skips silence and batched text deduplicates repeated transcripts."""
    engine = RealSemanticEmotionEngine.__new__(RealSemanticEmotionEngine)
    engine.device = torch.device("cpu")

    ser_calls = {"count": 0}
    text_calls = {"unique_seen": 0}

    class _DummyCfg:
        id2label = {0: "neu", 1: "hap", 2: "ang", 3: "sad"}
        problem_type = "single_label_classification"

    class _DummySER(torch.nn.Module):
        config = _DummyCfg()

        def forward(self, input_values):
            ser_calls["count"] += input_values.shape[0]
            bsz = input_values.shape[0]
            logits = torch.tensor([[0.1, 2.5, 0.0, 0.0]]).expand(bsz, -1)
            return type("Out", (), {"logits": logits})()

    def _dummy_ser_extractor(wavs, sampling_rate=16000, return_tensors="pt", padding=True):
        max_len = max(len(w) for w in wavs)
        arr = np.zeros((len(wavs), max_len), dtype=np.float32)
        for i, w in enumerate(wavs):
            arr[i, : len(w)] = w
        return {"input_values": torch.from_numpy(arr)}

    class _DummyTxtCfg:
        id2label = {0: "joy", 1: "anger", 2: "sadness", 3: "neutral", 4: "surprise"}
        problem_type = "multi_label_classification"

    class _DummyTxt(torch.nn.Module):
        config = _DummyTxtCfg()

        def forward(self, input_ids):
            text_calls["unique_seen"] += input_ids.shape[0]
            bsz = input_ids.shape[0]
            logits = torch.tensor([[2.0, -3.0, -3.0, -2.0, -2.0]]).expand(bsz, -1)
            return type("Out", (), {"logits": logits})()

    def _dummy_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128):
        return {"input_ids": torch.ones((len(texts), 4), dtype=torch.long)}

    engine.ser_extractor = _dummy_ser_extractor
    engine.ser_model = _DummySER()
    engine.text_tokenizer = _dummy_tokenizer
    engine.text_model = _DummyTxt()

    silent = np.zeros((24000,), dtype=np.float32)
    voiced = (0.15 * np.sin(np.linspace(0, 80, 24000))).astype(np.float32)
    aud_res = engine.predict_audio_emotions_batch([silent, voiced, silent], sample_rate=24000, batch_size=2)
    assert aud_res.shape == (3, 5)
    assert ser_calls["count"] == 1  # only the 1 voiced window ran through the model!
    assert aud_res[1, 0] > 0.7  # happy

    txt_res = engine.predict_text_emotions_batch(
        ["hello world", "hello world", "", "hello world", "new phrase"], batch_size=4
    )
    assert txt_res.shape == (5, 5)
    assert text_calls["unique_seen"] == 2  # deduplicated to 2 unique non-empty strings!
    assert np.allclose(txt_res[0], txt_res[1]) and np.allclose(txt_res[2], 0.0)


def test_semantic_head_causal_streaming_matches_batched() -> None:
    """Tick-by-tick GRU `SemanticActingHead` with `hx` matches batched `(B, T, H)` output."""
    torch.manual_seed(11)
    head = SemanticActingHead(hidden_size=64, head_hidden_dim=32, act_embed_dim=16, dropout=0.0)
    head.eval()

    h_seq = torch.randn(2, 10, 64)
    with torch.no_grad():
        batched = head(h_seq)
        hx = None
        emo_steps, act_steps = [], []
        for t in range(10):
            out_t = head(h_seq[:, t, :], hx=hx)
            hx = out_t.hidden_state
            emo_steps.append(out_t.emotion_weights)
            act_steps.append(out_t.act_logits)
        stream_emo = torch.stack(emo_steps, dim=1)
        stream_act = torch.stack(act_steps, dim=1)

    assert torch.allclose(batched.emotion_weights, stream_emo, atol=1e-4)
    assert torch.allclose(batched.act_logits, stream_act, atol=1e-4)


def test_meanflow_history_cfg_and_multistep_convergence() -> None:
    """Verify K-tick history + user_audio_latent + CFG dropout + velocity loss + 2-step sampling."""
    torch.manual_seed(3)
    head = MotionMeanFlowHead(
        hidden_size=16,
        audio_latent_dim=4,
        user_audio_latent_dim=4,
        motion_latent_dim=6,
        act_embed_dim=4,
        mlp_hidden_dim=64,
        num_layers=2,
        time_embed_dim=32,
        history_ticks=4,
        proprioception_dropout=0.0,
        cfg_dropout=0.1,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)

    h = torch.randn(4, 6, 16)
    a = torch.randn(4, 6, 4)
    u = torch.randn(4, 6, 4)
    emo = torch.rand(4, 6, 5)
    va = torch.zeros(4, 6, 2)
    act = torch.randn(4, 6, 4)
    hist = torch.zeros(4, 6, 4, 6)
    tgt = torch.linspace(-0.5, 0.5, 6).view(1, 6, 1).expand(4, 6, 6).clone()

    head.train()
    for _ in range(90):
        opt.zero_grad(set_to_none=True)
        cond = head.build_condition(
            h_t=h,
            audio_latent_t=a,
            user_audio_latent_t=u,
            emotion_weights=emo,
            valence_arousal=va,
            act_embed=act,
            prev_motion_history=hist,
        )
        loss = head.compute_meanflow_loss(tgt, cond, vel_loss_weight=0.25)
        loss.backward()
        opt.step()

    head.eval()
    c_eval = head.build_condition(
        h_t=h,
        audio_latent_t=a,
        user_audio_latent_t=u,
        emotion_weights=emo,
        valence_arousal=va,
        act_embed=act,
        prev_motion_history=hist,
    )
    u_eval = head.build_condition(
        h_t=h,
        audio_latent_t=a,
        user_audio_latent_t=u,
        emotion_weights=emo,
        valence_arousal=va,
        act_embed=act,
        prev_motion_history=hist,
        force_uncond=True,
    )
    pred = head.sample_one_step(c_eval, noise_scale=0.0, steps=2, uncond=u_eval, guidance_scale=1.2)
    assert pred.shape == tgt.shape
    assert torch.isfinite(pred).all()
    assert float(torch.mean((pred - tgt) ** 2).item()) < 0.15


def test_speaker_disjoint_split(tmp_path: Path) -> None:
    """Speaker-disjoint split guarantees zero speaker overlap across languages & duplex variants."""
    speakers = ["1_wayne", "2_scott", "3_solomon", "4_lawrence", "6_carla", "7_sophie", "10_kieks", "17_itoi"]
    for spk in speakers:
        _write_dummy_npz(tmp_path / f"en__{spk}_0_10_10.npz", num_ticks=28)
        _write_dummy_npz(tmp_path / f"en__{spk}_0_10_10__listen.npz", num_ticks=28)
        _write_dummy_npz(tmp_path / f"ja__{spk}_6_10_10.npz", num_ticks=28)

    train_files, val_files = split_clip_files(tmp_path, val_ratio=0.25, seed=42, split_mode="speaker")
    assert train_files and val_files
    train_spks = {extract_speaker_id(f) for f in train_files}
    val_spks = {extract_speaker_id(f) for f in val_files}
    assert len(val_spks) >= 2
    assert train_spks.isdisjoint(val_spks), f"Speaker leak: {train_spks & val_spks}"


def test_beat2_script_emotion_prior() -> None:
    b_hap, v_hap = beat2_script_emotion_prior("9_miranda_0_68_68")
    b_ang, v_ang = beat2_script_emotion_prior("1_wayne_0_76_76")
    b_sad, v_sad = beat2_script_emotion_prior("11_nidal_0_86_86")
    b_sur, v_sur = beat2_script_emotion_prior("2_scott_0_98_98")
    b_fea, v_fea = beat2_script_emotion_prior("27_yingqing_0_104_104")
    b_dis, v_dis = beat2_script_emotion_prior("21_ayana_0_117_117")
    b_neu, v_neu = beat2_script_emotion_prior("20_li_0_12_12")
    b_conv, _ = beat2_script_emotion_prior("30_katya_1_1_1")

    assert b_hap == "happy" and v_hap[0] > 0.7
    assert b_ang == "angry" and v_ang[1] > 0.7
    assert b_sad == "sad" and v_sad[2] > 0.7
    assert b_sur == "surprised" and v_sur[4] > 0.7
    assert b_fea == "fear" and v_fea[4] > 0.5
    assert b_dis == "disgust" and v_dis[1] > 0.5
    assert b_neu == "neutral" and v_neu[3] >= 0.35
    assert b_conv == "conversation"


def test_causal_motion_vae_infinite_stream_causality() -> None:
    """Verify 30 Hz causal refiner + ChannelLayerNorm matches offline decode for T > receptive_field."""
    torch.manual_seed(17)
    vae = CausalVRMMotionVAE(profile_name="upper_body_22", hidden_dim=128, num_res_blocks=4)
    vae.eval()

    t_ticks = vae.receptive_field_ticks + 18  # strictly longer than receptive field (42 -> 60 ticks)
    z_seq = torch.randn(1, t_ticks, 64)
    with torch.no_grad():
        offline = vae.decode(z_seq)
        history = None
        chunks = []
        for t in range(t_ticks):
            sub, history = vae.decode_step(z_seq[:, t, :], history)
            chunks.append(sub)
        streamed = torch.cat(chunks, dim=1)

    assert streamed.shape == offline.shape
    assert torch.allclose(streamed, offline, atol=1e-4)


def test_ws_duplex_drains_half_frames_without_silence_gaps() -> None:
    """Half-frame (1600-sample) PCM16 mic chunks drain cleanly into 3200-sample frames."""
    from fastapi.testclient import TestClient

    from fuyu.runtime.server import create_app

    app = create_app(
        backend="mock",
        acting_ckpt=None,
        enable_semantic_teacher=False,
        device_str="cpu",
    )
    t = np.arange(1600, dtype=np.float32) / 24000.0
    half_pcm16 = (np.clip(0.25 * np.sin(2.0 * np.pi * 220.0 * t), -1.0, 1.0) * 32767.0).astype(
        "<i2"
    )
    payload = half_pcm16.tobytes()

    with TestClient(app) as client, client.websocket_connect("/ws/duplex?format=json") as ws:
        # Send 4 consecutive half-frames (2 full 3200-sample frames of active user speech)
        for _ in range(4):
            ws.send_bytes(payload)
        packets = [ws.receive_json() for _ in range(3)]
        assert len(packets) == 3
        for pkt in packets:
            assert pkt["schema"] == "fuyu.duplex.v1"
            assert len(pkt["vrm_subframes"]) == 4
        # Reset clears buffered PCM cleanly without error
        ws.send_json({"type": "reset"})
        pkt_after = ws.receive_json()
        assert pkt_after["schema"] == "fuyu.duplex.v1"


def test_ws_duplex_single_active_session_and_voices_api() -> None:
    """Voices API works and a newer /ws/duplex session cleanly replaces the prior one."""
    from fastapi.testclient import TestClient

    from fuyu.runtime.server import create_app

    app = create_app(
        backend="mock",
        acting_ckpt=None,
        enable_semantic_teacher=False,
        device_str="cpu",
    )
    with TestClient(app) as client:
        r_voices = client.get("/api/voices")
        assert r_voices.status_code == 200
        body = r_voices.json()
        assert "active" in body and "voices" in body

        r_none = client.post("/api/voices/none")
        assert r_none.status_code == 200
        assert r_none.json()["active"] == "none"

        with client.websocket_connect("/ws/duplex?format=json") as ws1:
            p1 = ws1.receive_json()
            assert p1["schema"] == "fuyu.duplex.v1"
            ws1.send_json({"type": "configure", "speak_first": True, "eop_bias": 0.5})
            p1_cfg = ws1.receive_json()
            assert p1_cfg["schema"] == "fuyu.duplex.v1"

            with client.websocket_connect("/ws/duplex?format=json") as ws2:
                p2 = ws2.receive_json()
                assert p2["schema"] == "fuyu.duplex.v1"
                assert app.state.active_duplex is not None


def test_idle_drift_bounded_over_30_seconds() -> None:
    """Over 225 silent ticks (30s), idle recentering bounds hips XZ drift and root yaw."""
    import math

    from fuyu.modeling.fuyu_for_acting import FuyuConfig, FuyuForDuplexActing

    torch.manual_seed(0)
    cfg = FuyuConfig(
        use_mock_backbone=True,
        backend="mock",
        vrm_profile="upper_body_22",
        procedural_prior_alpha=0.0,
        idle_noise_scale_mult=0.20,
        idle_recenter_strength=0.85,
    )
    model = FuyuForDuplexActing(cfg)
    model.eval()

    # Inject a deliberate large constant bias into VAE decoder output to simulate drift pressure
    with torch.no_grad():
        # hips_pos sits at indices [22*6 : 22*6+3] = [132:135]; set large XZ bias (+0.10m, -0.09m)
        model.motion_vae.dec_out.bias[132] = 0.10
        model.motion_vae.dec_out.bias[134] = -0.09

    state = model.init_stream_state(batch_size=1, device="cpu")
    silence = torch.zeros(1, 3200, dtype=torch.float32)
    late_xz: list[float] = []
    late_yaw_deg: list[float] = []

    for tick in range(225):  # 30.0 s @ 7.5 Hz
        pkt, state = model.step_duplex(silence, state)
        if tick >= 60:  # settled idle
            for sf in pkt.vrm_subframes:
                hx, _, hz = sf.hips_position
                late_xz.append(math.hypot(hx, hz))
                qx, qy, qz, qw = sf.bones_quat["hips"]
                yaw = abs(
                    math.degrees(
                        math.atan2(2.0 * (qw * qy + qx * qz), 1.0 - 2.0 * (qy * qy + qz * qz))
                    )
                )
                late_yaw_deg.append(yaw)

    assert state.idle_blend > 0.99
    assert float(np.mean(late_xz)) < 0.025, f"Idle XZ drift too large: {np.mean(late_xz):.4f} m"
    assert float(np.mean(late_yaw_deg)) < 4.0, f"Idle yaw drift too large: {np.mean(late_yaw_deg):.2f} deg"


def test_smplx322_and_smplh_finger_joint_retargeting() -> None:
    """Verify Motion-X++ Z-up & Seamless OpenCV SMPL-H retarget upright +Z and align fingers."""
    from fuyu.data.retarget_smplx_vrm import (
        FACE_FEATURE_DIM,
        canonicalize_face_features,
        smplh_to_vrm,
        smplx322_to_vrm,
    )
    from fuyu.vrm.kinematics import forward_kinematics, rot6d_to_matrix, unpack_motion_vector

    prof = get_vrm_profile("full_body_52")
    t_len = 16

    # 1. Motion-X++ smplx322: Z-up root orient (+pi/2 around X) + deliberate leftIndexProximal bend
    arr322 = np.zeros((t_len, 322), dtype=np.float32)
    arr322[:, 0] = np.pi / 2.0  # Z-up root
    arr322[:, 66:69] = np.array([0.0, 0.0, 0.7], dtype=np.float32)  # lhand joint 0 = leftIndexProximal
    arr322[:, 111:114] = np.array([0.0, 0.0, -0.7], dtype=np.float32)  # rhand joint 0 = rightIndexProximal
    arr322[:, 310] = 0.92  # Y-up hips trans
    m_mx, flame10, _ = smplx322_to_vrm(arr322, profile_name="full_body_52")
    assert m_mx.shape == (t_len, prof.frame_dim)
    assert flame10.shape == (t_len, 10)
    r6_mx, hips_mx, _ = unpack_motion_vector(m_mx, prof)
    fk_mx = forward_kinematics(rot6d_to_matrix(r6_mx), prof, hips_delta_pos=hips_mx)
    head_y_mx = float((fk_mx[:, prof.bone_index("head"), 1] - fk_mx[:, 0, 1]).mean().item())
    assert head_y_mx > 0.50, f"Motion-X++ retarget not upright: head_y={head_y_mx:.3f}"

    # 2. Seamless OpenCV SMPL-H: pi around X + deliberate left/right index finger bend (must NOT shift by 3!)
    go = np.zeros((t_len, 3), dtype=np.float32)
    go[:, 0] = np.pi  # OpenCV camera space (-Y up, -Z fwd)
    bp = np.zeros((t_len, 21, 3), dtype=np.float32)
    lh = np.zeros((t_len, 15, 3), dtype=np.float32)
    rh = np.zeros((t_len, 15, 3), dtype=np.float32)
    lh[:, 0, 2] = 0.8  # leftIndexProximal
    rh[:, 0, 2] = -0.8  # rightIndexProximal
    tr = np.zeros((t_len, 3), dtype=np.float32)
    m_sm = smplh_to_vrm(go, bp, lh, rh, transl=tr, profile_name="full_body_52", opencv_camera_space=True)
    r6_sm, hips_sm, _ = unpack_motion_vector(m_sm, prof)
    fk_sm = forward_kinematics(rot6d_to_matrix(r6_sm), prof, hips_delta_pos=hips_sm)
    head_y_sm = float((fk_sm[:, prof.bone_index("head"), 1] - fk_sm[:, 0, 1]).mean().item())
    assert head_y_sm > 0.50, f"Seamless SMPL-H retarget not upright: head_y={head_y_sm:.3f}"

    # Confirm leftIndexProximal & rightIndexProximal received the exact non-identity bend
    mats_sm = rot6d_to_matrix(r6_sm)
    eye = torch.eye(3)
    li_err = float(torch.linalg.norm(mats_sm[0, prof.bone_index("leftIndexProximal")] - eye).item())
    ri_err = float(torch.linalg.norm(mats_sm[0, prof.bone_index("rightIndexProximal")] - eye).item())
    lm_err = float(torch.linalg.norm(mats_sm[0, prof.bone_index("leftMiddleProximal")] - eye).item())
    assert li_err > 0.5 and ri_err > 0.5 and lm_err < 1e-4

    # 3. Canonical face features shape check
    face30, mask = canonicalize_face_features(t_len, flame_top10=flame10)
    assert face30.shape == (t_len, FACE_FEATURE_DIM)
    assert mask.dtype == bool and mask.all()


def test_multi_source_acting_dataset_compat_and_masks(tmp_path: Path) -> None:
    """Legacy BEAT2, Motion-X++ (caption_emb-only), and Seamless .npz batch cleanly together."""
    from torch.utils.data import DataLoader

    from fuyu.data.dataset import MultiSourceActingDataset
    from fuyu.data.retarget_smplx_vrm import FACE_FEATURE_DIM

    d_beat = tmp_path / "beat2"
    d_mx = tmp_path / "motionx"
    d_sm = tmp_path / "seamless"
    for d in (d_beat, d_mx, d_sm):
        d.mkdir()

    # Legacy BEAT2 clip (upper_body_22 or full_body_52, no source_kind/face_30hz/has_audio_mask)
    _write_dummy_npz(d_beat / "en__1_wayne_0_10_10.npz", num_ticks=24, profile_name="full_body_52")

    # Motion-X++ clip (no haru_hidden, caption_emb only, has_audio_mask=False)
    prof52 = get_vrm_profile("full_body_52")
    n_t = 24
    np.savez_compressed(
        d_mx / "idea400__wave_hand.npz",
        motion_30hz=np.zeros((n_t * 4, prof52.frame_dim), dtype=np.float32),
        motion_profile=np.array("full_body_52"),
        source_kind=np.array("motionx"),
        has_audio_mask=np.zeros((n_t,), dtype=bool),
        has_face_mask=np.ones((n_t,), dtype=bool),
        face_30hz=np.zeros((n_t * 4, FACE_FEATURE_DIM), dtype=np.float16),
        caption_emb=np.ones((2560,), dtype=np.float16) * 0.5,
        emotion=np.zeros((n_t, 5), dtype=np.float16),
        valence_arousal=np.zeros((n_t, 2), dtype=np.float16),
        act_idx=np.full((n_t,), 12, dtype=np.int64),
        look_at_deg=np.zeros((n_t, 2), dtype=np.float16),
        blink=np.zeros((n_t, 1), dtype=np.float16),
        duplex_role=np.zeros((n_t,), dtype=np.int8),
    )

    # Seamless clip (full_body_52 + haru_hidden + audio + face_30hz)
    np.savez_compressed(
        d_sm / "seamless__V00_S0644_I00000129_P0799__c00.npz",
        motion_30hz=np.zeros((n_t * 4, prof52.frame_dim), dtype=np.float32),
        motion_profile=np.array("full_body_52"),
        source_kind=np.array("seamless"),
        has_audio_mask=np.ones((n_t,), dtype=bool),
        has_face_mask=np.ones((n_t,), dtype=bool),
        face_30hz=np.ones((n_t * 4, FACE_FEATURE_DIM), dtype=np.float16) * 0.2,
        haru_hidden=np.ones((n_t, 2560), dtype=np.float16) * 0.1,
        audio_latent=np.zeros((n_t, 64), dtype=np.float16),
        user_audio_latent=np.zeros((n_t, 64), dtype=np.float16),
        caption_emb=np.ones((2560,), dtype=np.float16) * 0.25,
        emotion=np.zeros((n_t, 5), dtype=np.float32),
        valence_arousal=np.zeros((n_t, 2), dtype=np.float32),
        act_idx=np.zeros((n_t,), dtype=np.int64),
        look_at_deg=np.zeros((n_t, 2), dtype=np.float32),
        blink=np.zeros((n_t, 1), dtype=np.float32),
        duplex_role=np.ones((n_t,), dtype=np.int8),
    )

    ds = MultiSourceActingDataset(
        sources=[
            ("beat2", sorted(d_beat.glob("*.npz")), 0.3),
            ("motionx", sorted(d_mx.glob("*.npz")), 0.35),
            ("seamless", sorted(d_sm.glob("*.npz")), 0.35),
        ],
        window_ticks=16,
        profile_name="full_body_52",
        deterministic=True,
        lazy_cache_size=8,
    )
    batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
    assert batch["motion_30hz"].shape == (3, 64, prof52.frame_dim)
    assert batch["face_30hz"].shape == (3, 64, FACE_FEATURE_DIM)
    assert batch["haru_hidden"].shape == (3, 16, 2560)
    assert batch["has_audio_mask"].shape == (3, 16)
    assert batch["has_face_mask"].shape == (3, 16)
    assert batch["has_audio_mask"][0].all()  # beat2
    assert not batch["has_audio_mask"][1].any()  # motionx
    assert batch["has_audio_mask"][2].all()  # seamless
    # Verify Motion-X++ caption_emb was cleanly broadcast into haru_hidden
    assert torch.allclose(batch["haru_hidden"][1], torch.full((16, 2560), 0.5), atol=1e-3)
