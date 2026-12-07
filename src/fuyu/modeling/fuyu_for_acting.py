"""Unified `FuyuForDuplexActing`: full-duplex speech + semantic emotion + VRM 3D motion model."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fuyu.acting.semantic_engine import RealSemanticEmotionEngine
from fuyu.modeling.action_chunk_dit import ActionChunkMeanFlowDiT
from fuyu.modeling.haru_backbone import (
    Haru4BBackbone,
    HaruBackboneBase,
    HaruMLXBackbone,
    MockHaruBackbone,
)
from fuyu.modeling.motion_meanflow import MotionMeanFlowHead
from fuyu.modeling.motion_vae import CausalVRMMotionVAE
from fuyu.modeling.motion_vae_v2 import FactoredCausalVRMVAE
from fuyu.modeling.semantic_head import SemanticActingHead, SemanticOutput
from fuyu.modeling.viseme_extractor import CausalVisemeExtractor
from fuyu.vrm.kinematics import rot6d_to_quat, unpack_motion_vector
from fuyu.vrm.protocol import (
    AudioChunk,
    DuplexActingPacket,
    DuplexState,
    LookAtTarget,
    SemanticActingState,
    VRMSubframe,
)
from fuyu.vrm.spec import (
    ACT_TAG_TO_IDX,
    ACT_TAGS,
    EMOTION_PRESETS,
    HARU_FRAME_RATE_HZ,
    VISEME_PRESETS,
    VRM_FRAME_RATE_HZ,
    VRM_SUBFRAMES_PER_TICK,
    get_vrm_profile,
)


@dataclass
class FuyuConfig:
    haru_repo_id: str = "higurashi-ai/Haru-4B"
    backend: str = "mlx"  # "mlx" (Apple Silicon Haru-4B), "torch" (CUDA Haru-4B), or "mock"
    use_mock_backbone: bool = False
    freeze_backbone: bool = True
    haru_quantize: int | None = None
    haru_speak_first: bool = False
    reference_audio_path: str | None = None
    hidden_size: int = 2560
    audio_latent_dim: int = 64
    motion_latent_dim: int = 64
    vrm_profile: str = "upper_body_22"
    semantic_hidden_dim: int = 512
    act_embed_dim: int = 64
    vae_hidden_dim: int = 512
    vae_res_blocks: int = 4
    meanflow_hidden_dim: int = 1024
    meanflow_layers: int = 4
    meanflow_history_ticks: int = 4
    meanflow_steps: int = 4
    meanflow_cfg_scale: float = 1.5
    meanflow_noise_scale: float = 0.75
    interrupt_noise_scale_mult: float = 0.35
    idle_noise_scale_mult: float = 0.20
    idle_recenter_strength: float = 0.85
    meanflow_cfg_dropout: float = 0.12
    # Native Fuyu v2 fields (auto-populated when loading a `fuyu.v2` checkpoint)
    architecture: str = "v1"
    face_latent_dim: int = 16
    dit_d_model: int = 512
    dit_layers: int = 6
    dit_heads: int = 8
    dit_chunk_horizon: int = 12
    dit_history_ticks: int = 6
    dit_cfg_sem: float = 1.75
    dit_cfg_aud: float = 1.25
    dit_noise_scale: float = 0.65
    motion_proj_path: str | None = None
    # Optional live pretrained SER + Text emotion fusion weight (0.0 = pure SemanticActingHead)
    live_semantic_teacher_alpha: float = 0.0
    # Optional procedural acting blend (0.0 for trained checkpoints!)
    procedural_prior_alpha: float = 0.0


@dataclass
class FuyuStreamState:
    """Persistent streaming state across 7.5 Hz (`133.33 ms`) duplex ticks."""

    haru_state: Any
    prev_motion_latent: torch.Tensor  # (B, 64)
    vae_history: torch.Tensor | None  # (B, T_hist, 64)
    prev_viseme: torch.Tensor | None  # (B, 5)
    prev_emotion: torch.Tensor  # (B, 5)
    semantic_hx: torch.Tensor | None = None  # (1, B, semantic_hidden_dim)
    motion_latent_history: torch.Tensor | None = None  # (B, K, 64)
    was_model_speaking: bool = False
    idle_blend: float = 0.0
    seq: int = 0
    blink_cooldown_ticks: int = 18
    recent_text: str = ""
    model_audio_ring: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=10))
    user_audio_ring: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=10))


def _axis_angle_to_quat(axis: tuple[float, float, float], angle_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    return (ax / norm * s, ay / norm * s, az / norm * s, c)


def _quat_mul(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def _quat_slerp_tuple(
    q0: tuple[float, float, float, float],
    q1: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
    if dot < 0.0:
        q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    if dot > 0.9995:
        out = tuple(q0[i] + t * (q1[i] - q0[i]) for i in range(4))
    else:
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        sin_theta_0 = math.sin(theta_0)
        s0 = math.sin((1.0 - t) * theta_0) / sin_theta_0
        s1 = math.sin(t * theta_0) / sin_theta_0
        out = tuple(s0 * q0[i] + s1 * q1[i] for i in range(4))
    norm = math.sqrt(sum(v * v for v in out)) or 1.0
    return (out[0] / norm, out[1] / norm, out[2] / norm, out[3] / norm)


class FuyuForDuplexActing(nn.Module):
    """Full-duplex Speech + Semantic Emotion + VRM 3D Motion model on `higurashi-ai/Haru-4B`."""

    def __init__(
        self,
        config: FuyuConfig,
        backbone: HaruBackboneBase | None = None,
        semantic_teacher: RealSemanticEmotionEngine | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.profile = get_vrm_profile(config.vrm_profile)
        self.semantic_teacher = semantic_teacher

        if backbone is not None:
            self.backbone = backbone
        elif config.use_mock_backbone or config.backend == "mock":
            self.backbone = MockHaruBackbone(
                hidden_size=config.hidden_size,
                audio_latent_dim=config.audio_latent_dim,
            )
        elif config.backend == "mlx":
            self.backbone = HaruMLXBackbone(
                repo_or_path=config.haru_repo_id,
                quantize=config.haru_quantize,
                reference_audio_path=config.reference_audio_path,
                speak_first=config.haru_speak_first,
                motion_proj_path=config.motion_proj_path,
            )
        else:
            self.backbone = Haru4BBackbone(
                repo_id=config.haru_repo_id,
                freeze=config.freeze_backbone,
            )

        self.semantic_head = SemanticActingHead(
            hidden_size=config.hidden_size,
            head_hidden_dim=config.semantic_hidden_dim,
            act_embed_dim=config.act_embed_dim,
        )
        self.motion_vae = CausalVRMMotionVAE(
            profile_name=config.vrm_profile,
            latent_dim=config.motion_latent_dim,
            hidden_dim=config.vae_hidden_dim,
            num_res_blocks=config.vae_res_blocks,
        )
        self.motion_meanflow = MotionMeanFlowHead(
            hidden_size=config.hidden_size,
            audio_latent_dim=config.audio_latent_dim,
            user_audio_latent_dim=config.audio_latent_dim,
            motion_latent_dim=config.motion_latent_dim,
            act_embed_dim=config.act_embed_dim,
            mlp_hidden_dim=config.meanflow_hidden_dim,
            num_layers=config.meanflow_layers,
            history_ticks=config.meanflow_history_ticks,
            cfg_dropout=config.meanflow_cfg_dropout,
        )
        self.factored_vae: FactoredCausalVRMVAE | None = None
        self.action_dit: ActionChunkMeanFlowDiT | None = None
        if config.architecture == "v2":
            self.factored_vae = FactoredCausalVRMVAE(
                profile_name=config.vrm_profile,
                body_latent_dim=config.motion_latent_dim,
                face_latent_dim=config.face_latent_dim,
            )
            self.action_dit = ActionChunkMeanFlowDiT(
                hidden_size=config.hidden_size,
                audio_latent_dim=config.audio_latent_dim,
                latent_dim=config.motion_latent_dim + config.face_latent_dim,
                body_latent_dim=config.motion_latent_dim,
                act_embed_dim=config.act_embed_dim,
                chunk_horizon=config.dit_chunk_horizon,
                history_ticks=config.dit_history_ticks,
                d_model=config.dit_d_model,
                num_layers=config.dit_layers,
                num_heads=config.dit_heads,
            )
        self.viseme_extractor = CausalVisemeExtractor()

    def load_acting_checkpoint(
        self,
        ckpt_path: str | Path,
        map_location: torch.device | str = "cpu",
    ) -> None:
        """Load trained Stage 0/1 (v1) or Native Fuyu v2 acting weights & disable fallback."""
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        saved_cfg = ckpt.get("config") or {}
        dev = next(self.semantic_head.parameters()).device

        if ckpt.get("checkpoint_version") == "fuyu.v2" or "action_dit" in ckpt:
            self.config.architecture = "v2"
            vcfg = ckpt.get("vae_config") or saved_cfg.get("vae_config") or {}
            dcfg = ckpt.get("dit_config") or saved_cfg
            prof_name = str(vcfg.get("profile_name", saved_cfg.get("vrm_profile", "full_body_52")))
            self.config.vrm_profile = prof_name
            self.profile = get_vrm_profile(prof_name)
            self.config.motion_latent_dim = int(vcfg.get("body_latent_dim", 64))
            self.config.face_latent_dim = int(vcfg.get("face_latent_dim", 16))
            self.config.dit_chunk_horizon = int(dcfg.get("chunk_horizon", 12))
            self.config.dit_history_ticks = int(dcfg.get("history_ticks", 6))
            self.config.dit_d_model = int(dcfg.get("d_model", 512))
            self.config.dit_layers = int(dcfg.get("num_layers", 6))
            self.config.dit_heads = int(dcfg.get("num_heads", 8))

            self.factored_vae = FactoredCausalVRMVAE(
                profile_name=prof_name,
                body_latent_dim=self.config.motion_latent_dim,
                face_latent_dim=self.config.face_latent_dim,
                body_hidden_dim=int(vcfg.get("body_hidden_dim", 640)),
                body_res_blocks=int(vcfg.get("body_res_blocks", 4)),
                face_dim=int(vcfg.get("face_dim", 27)),
                face_hidden_dim=int(vcfg.get("face_hidden_dim", 192)),
                face_res_blocks=int(vcfg.get("face_res_blocks", 3)),
            ).to(dev)
            if "factored_vae" in ckpt:
                self.factored_vae.load_state_dict(ckpt["factored_vae"])

            self.action_dit = ActionChunkMeanFlowDiT(
                hidden_size=int(dcfg.get("hidden_size", self.config.hidden_size)),
                audio_latent_dim=int(dcfg.get("audio_latent_dim", self.config.audio_latent_dim)),
                latent_dim=int(dcfg.get("latent_dim", self.factored_vae.total_latent_dim)),
                body_latent_dim=self.config.motion_latent_dim,
                act_embed_dim=self.config.act_embed_dim,
                chunk_horizon=self.config.dit_chunk_horizon,
                history_ticks=self.config.dit_history_ticks,
                d_model=self.config.dit_d_model,
                num_layers=self.config.dit_layers,
                num_heads=self.config.dit_heads,
            ).to(dev)
            if "action_dit" in ckpt:
                self.action_dit.load_state_dict(ckpt["action_dit"])
            if "semantic_head" in ckpt:
                self.semantic_head.load_state_dict(ckpt["semantic_head"])
            self.config.procedural_prior_alpha = 0.0
            return

        # Rebuild VAE / MeanFlow if checkpoint was trained with different width/depth/history
        saved_vae_h = int(saved_cfg.get("vae_hidden_dim", self.config.vae_hidden_dim))
        saved_vae_b = int(saved_cfg.get("vae_res_blocks", self.config.vae_res_blocks))
        if saved_vae_h != self.config.vae_hidden_dim or saved_vae_b != self.config.vae_res_blocks:
            self.config.vae_hidden_dim = saved_vae_h
            self.config.vae_res_blocks = saved_vae_b
            self.motion_vae = CausalVRMMotionVAE(
                profile_name=self.config.vrm_profile,
                latent_dim=self.config.motion_latent_dim,
                hidden_dim=saved_vae_h,
                num_res_blocks=saved_vae_b,
            ).to(dev)

        saved_hist = int(saved_cfg.get("meanflow_history_ticks", self.config.meanflow_history_ticks))
        if saved_hist != self.config.meanflow_history_ticks:
            self.config.meanflow_history_ticks = saved_hist
            self.motion_meanflow = MotionMeanFlowHead(
                hidden_size=self.config.hidden_size,
                audio_latent_dim=self.config.audio_latent_dim,
                user_audio_latent_dim=self.config.audio_latent_dim,
                motion_latent_dim=self.config.motion_latent_dim,
                act_embed_dim=self.config.act_embed_dim,
                mlp_hidden_dim=self.config.meanflow_hidden_dim,
                num_layers=self.config.meanflow_layers,
                history_ticks=saved_hist,
                cfg_dropout=self.config.meanflow_cfg_dropout,
            ).to(dev)

        if "semantic_head" in ckpt:
            self.semantic_head.load_state_dict(ckpt["semantic_head"])
        if "motion_meanflow" in ckpt:
            self.motion_meanflow.load_state_dict(ckpt["motion_meanflow"])
        if "motion_vae" in ckpt:
            self.motion_vae.load_state_dict(ckpt["motion_vae"])
        self.config.procedural_prior_alpha = 0.0

    def init_stream_state(
        self,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
    ) -> FuyuStreamState:
        is_v2 = self.config.architecture == "v2" and self.action_dit is not None
        lat_dim = (
            self.action_dit.latent_dim
            if (is_v2 and self.action_dit is not None)
            else self.config.motion_latent_dim
        )
        hist_len = (
            self.action_dit.history_ticks
            if (is_v2 and self.action_dit is not None)
            else self.motion_meanflow.history_ticks
        )
        return FuyuStreamState(
            haru_state=self.backbone.reset_state(batch_size=batch_size, device=device),
            prev_motion_latent=torch.zeros(batch_size, lat_dim, device=device),
            vae_history=None,
            prev_viseme=None,
            prev_emotion=torch.tensor([[0.0, 0.0, 0.0, 0.25, 0.0]], device=device).expand(
                batch_size, -1
            ),
            semantic_hx=None,
            motion_latent_history=torch.zeros(batch_size, hist_len, lat_dim, device=device),
            was_model_speaking=False,
            seq=0,
        )

    def forward_acting_heads(
        self,
        h_seq: torch.Tensor,
        audio_latent_seq: torch.Tensor,
        target_motion_latents: torch.Tensor,
        user_audio_latent_seq: torch.Tensor | None = None,
        proprioception_noise_std: float = 0.05,
        vel_loss_weight: float = 0.25,
    ) -> tuple[SemanticOutput, torch.Tensor]:
        """Stage 1 batched training forward pass over 7.5 Hz sequences `(B, T, *)`.

        Returns `(semantic_output, motion_meanflow_loss)`.
        """
        sem_out = self.semantic_head(h_seq)

        # Build K-tick strictly causal teacher-forced motion history `(B, T, K, 64)`
        k_hist = self.motion_meanflow.history_ticks
        bsz, t_len, d_z = target_motion_latents.shape
        zero_pad = torch.zeros(
            bsz, k_hist, d_z, device=target_motion_latents.device, dtype=target_motion_latents.dtype
        )
        padded = torch.cat((zero_pad, target_motion_latents[:, :-1, :]), dim=1)  # (B, T+K-1, D)
        prev_hist = padded.unfold(1, k_hist, 1).permute(0, 1, 3, 2).contiguous()  # (B, T, K, D)
        if self.training and proprioception_noise_std > 0.0:
            prev_hist = prev_hist + torch.randn_like(prev_hist) * proprioception_noise_std

        cond = self.motion_meanflow.build_condition(
            h_t=h_seq,
            audio_latent_t=audio_latent_seq,
            user_audio_latent_t=user_audio_latent_seq,
            emotion_weights=sem_out.emotion_weights,
            valence_arousal=sem_out.valence_arousal,
            act_embed=sem_out.act_embed,
            prev_motion_history=prev_hist,
        )
        mf_loss = self.motion_meanflow.compute_meanflow_loss(
            target_motion_latents, cond, vel_loss_weight=vel_loss_weight
        )
        return sem_out, mf_loss

    def _procedural_pose_prior(
        self,
        t_sec: float,
        duplex_state: DuplexState,
    ) -> dict[str, tuple[float, float, float, float]]:
        """Natural conversational idle/listening/speaking pose prior (used when `procedural_prior_alpha > 0`).

        Brings VRM avatars out of T-pose into a relaxed standing/conversational posture, with:
        - Relaxed downward arms (not T-pose!), breathing chest motion
        - Listening backchannel nods & gentle curious head tilts
        - Speaking prosodic beat hand gestures & slight torso lean
        """
        breath = math.sin(2.0 * math.pi * 0.28 * t_sec)
        sway = math.sin(2.0 * math.pi * 0.16 * t_sec)

        # Relaxed arms down from T-pose (VRM 1.0: +X left arm, -X right arm -> rotate around Z)
        # Forward elbow bend toward +Z: negative Y on left (+X), positive Y on right (-X)
        l_arm_drop = -1.18 + 0.04 * breath
        r_arm_drop = 1.18 - 0.04 * breath
        l_elbow = -0.25
        r_elbow = 0.25
        head_pitch = 0.03 * breath
        head_yaw = 0.05 * sway
        head_roll = 0.02 * sway

        if duplex_state == DuplexState.BACKCHANNEL:
            head_pitch = 0.16 * math.sin(2.0 * math.pi * 1.6 * t_sec)
            head_roll = 0.06
        elif duplex_state == DuplexState.SPEAKING:
            beat = math.sin(2.0 * math.pi * 1.35 * t_sec)
            l_arm_drop = -0.82 + 0.18 * beat
            r_arm_drop = 0.82 - 0.22 * math.cos(2.0 * math.pi * 1.1 * t_sec)
            l_elbow = -0.65 - 0.18 * beat
            r_elbow = 0.72 + 0.15 * beat
            head_pitch = 0.06 * beat
            head_yaw = 0.09 * math.sin(2.0 * math.pi * 0.45 * t_sec)
        elif duplex_state == DuplexState.INTERRUPTED:
            head_pitch = -0.05
            head_roll = 0.08

        q_head = _quat_mul(
            _axis_angle_to_quat((0.0, 1.0, 0.0), head_yaw),
            _quat_mul(
                _axis_angle_to_quat((1.0, 0.0, 0.0), head_pitch),
                _axis_angle_to_quat((0.0, 0.0, 1.0), head_roll),
            ),
        )
        return {
            "spine": _axis_angle_to_quat((1.0, 0.0, 0.0), 0.02 + 0.015 * breath),
            "chest": _axis_angle_to_quat((0.0, 1.0, 0.0), 0.03 * sway),
            "neck": _axis_angle_to_quat((1.0, 0.0, 0.0), head_pitch * 0.35),
            "head": q_head,
            "leftUpperArm": _quat_mul(
                _axis_angle_to_quat((0.0, 0.0, 1.0), l_arm_drop),
                _axis_angle_to_quat((0.0, 1.0, 0.0), 0.15),
            ),
            "leftLowerArm": _axis_angle_to_quat((0.0, 1.0, 0.0), l_elbow),
            "rightUpperArm": _quat_mul(
                _axis_angle_to_quat((0.0, 0.0, 1.0), r_arm_drop),
                _axis_angle_to_quat((0.0, 1.0, 0.0), -0.15),
            ),
            "rightLowerArm": _axis_angle_to_quat((0.0, 1.0, 0.0), r_elbow),
        }

    @torch.no_grad()
    def step_duplex(
        self,
        user_audio_pcm: torch.Tensor,
        state: FuyuStreamState,
        system_prompt: str | None = None,
        noise_scale: float | None = None,
    ) -> tuple[DuplexActingPacket, FuyuStreamState]:
        """Run one synchronous 7.5 Hz (`133.33 ms`) duplex acting tick -> `fuyu.duplex.v1` packet."""
        haru_out, next_haru_state = self.backbone.step(
            user_audio_pcm=user_audio_pcm,
            state=state.haru_state,
            system_prompt=system_prompt,
            prev_motion_latent=state.prev_motion_latent,
        )

        # Determine high-level duplex conversational state
        if state.was_model_speaking and not haru_out.is_model_speaking and haru_out.is_user_speaking:
            duplex_state = DuplexState.INTERRUPTED
        elif haru_out.is_model_speaking:
            duplex_state = DuplexState.SPEAKING
        elif haru_out.is_user_speaking and (state.seq % 10 in (4, 5, 6)):
            duplex_state = DuplexState.BACKCHANNEL
        else:
            duplex_state = DuplexState.LISTENING

        # Update rolling 1.3s audio & text windows for real pretrained SER + Text Emotion teacher
        recent_text = (state.recent_text + haru_out.text_delta)[-240:]
        state.model_audio_ring.append(haru_out.model_audio_pcm[0].detach().cpu().numpy())
        state.user_audio_ring.append(user_audio_pcm.reshape(-1).detach().cpu().numpy())

        # Layer 1: Causal Temporal Semantic Head from Haru's h_t
        dev = haru_out.hidden_state.device
        prev_hx = state.semantic_hx.to(dev) if state.semantic_hx is not None else None
        sem_out = self.semantic_head(haru_out.hidden_state, hx=prev_hx)
        emo_target = sem_out.emotion_weights
        va_vec = sem_out.valence_arousal
        teacher_sig = None
        teacher_ready = False

        if self.semantic_teacher is not None and self.config.live_semantic_teacher_alpha > 0.0:
            m_win = np.concatenate(list(state.model_audio_ring), axis=0)
            u_win = np.concatenate(list(state.user_audio_ring), axis=0)
            teacher_sig = self.semantic_teacher.trigger_async_update(
                model_audio_window=m_win,
                user_audio_window=u_win,
                recent_text=recent_text,
                duplex_state=duplex_state,
            )
            teacher_ready = bool(getattr(self.semantic_teacher, "has_updated", True))
            if teacher_ready:
                t_emo = torch.tensor(
                    [[teacher_sig.emotion[k] for k in EMOTION_PRESETS]],
                    device=emo_target.device,
                    dtype=emo_target.dtype,
                )
                t_va = torch.tensor(
                    [[teacher_sig.valence, teacher_sig.arousal]],
                    device=va_vec.device,
                    dtype=va_vec.dtype,
                )
                alpha_t = self.config.live_semantic_teacher_alpha
                emo_target = (1.0 - alpha_t) * emo_target + alpha_t * t_emo
                va_vec = (1.0 - alpha_t) * va_vec + alpha_t * t_va

        # Smooth emotional inertia (EMA) so facial expressions transition naturally across ticks
        emo_smooth = 0.65 * state.prev_emotion.to(emo_target.device) + 0.35 * emo_target

        # Layer 2: Multi-step CFG Motion MeanFlow (v1) OR Receding-Horizon Action-Chunk DiT (v2)
        pred_act_id = int(torch.argmax(sem_out.act_logits[0]).item())
        is_interrupted = (
            duplex_state == DuplexState.INTERRUPTED
            or pred_act_id == ACT_TAG_TO_IDX["interrupt_yield"]
        )
        is_quiet_idle = (
            duplex_state == DuplexState.LISTENING
            and not haru_out.is_user_speaking
            and not haru_out.is_model_speaking
        )
        idle_blend = (
            min(1.0, state.idle_blend + 0.05) if is_quiet_idle else max(0.0, state.idle_blend - 0.25)
        )
        face_subframes: torch.Tensor | None = None
        is_v2 = (
            self.config.architecture == "v2"
            and self.action_dit is not None
            and self.factored_vae is not None
        )

        if is_v2:
            assert self.action_dit is not None and self.factored_vae is not None
            lat_dim = self.action_dit.latent_dim
            hist_k = self.action_dit.history_ticks
            if state.motion_latent_history is not None and state.motion_latent_history.shape[-1] == lat_dim:
                hist_t = state.motion_latent_history.to(dev)
            else:
                hist_t = torch.zeros(
                    haru_out.hidden_state.shape[0], hist_k, lat_dim, device=dev, dtype=haru_out.hidden_state.dtype
                )
            eff_noise = self.config.dit_noise_scale if noise_scale is None else noise_scale
            if noise_scale is None:
                if is_interrupted:
                    eff_noise = eff_noise * self.config.interrupt_noise_scale_mult
                elif idle_blend > 0.0:
                    eff_noise = eff_noise * (1.0 - idle_blend * (1.0 - self.config.idle_noise_scale_mult))
            chunk_z = self.action_dit.sample_chunk(
                h_t=haru_out.hidden_state,
                audio_latent_t=haru_out.model_audio_latent,
                user_audio_latent_t=haru_out.user_audio_latent,
                emotion_weights=emo_smooth,
                valence_arousal=va_vec,
                act_embed=sem_out.act_embed,
                z_history=hist_t,
                steps=self.config.meanflow_steps,
                cfg_sem=self.config.dit_cfg_sem,
                cfg_aud=self.config.dit_cfg_aud,
                noise_scale=eff_noise,
                has_audio=not is_quiet_idle,
            )
            z_motion_t = chunk_z[:, 0, :]
            motion_subframes, face_subframes, next_vae_hist = self.factored_vae.decode_step(
                z_motion_t, state.vae_history
            )
            next_motion_hist = torch.cat((hist_t[:, 1:, :], z_motion_t.unsqueeze(1)), dim=1).detach()
        else:
            if state.motion_latent_history is not None:
                hist_t = state.motion_latent_history.to(dev)
            else:
                hist_t = torch.zeros(
                    haru_out.hidden_state.shape[0],
                    self.motion_meanflow.history_ticks,
                    self.config.motion_latent_dim,
                    device=dev,
                    dtype=haru_out.hidden_state.dtype,
                )
                hist_t[:, -1, :] = state.prev_motion_latent.to(dev)

            cond = self.motion_meanflow.build_condition(
                h_t=haru_out.hidden_state,
                audio_latent_t=haru_out.model_audio_latent,
                user_audio_latent_t=haru_out.user_audio_latent,
                emotion_weights=emo_smooth,
                valence_arousal=va_vec,
                act_embed=sem_out.act_embed,
                prev_motion_history=hist_t,
            )
            cfg_scale = self.config.meanflow_cfg_scale
            uncond = (
                self.motion_meanflow.build_condition(
                    h_t=haru_out.hidden_state,
                    audio_latent_t=haru_out.model_audio_latent,
                    user_audio_latent_t=haru_out.user_audio_latent,
                    emotion_weights=emo_smooth,
                    valence_arousal=va_vec,
                    act_embed=sem_out.act_embed,
                    prev_motion_history=hist_t,
                    force_uncond=True,
                )
                if abs(cfg_scale - 1.0) > 1e-4
                else None
            )
            eff_noise = self.config.meanflow_noise_scale if noise_scale is None else noise_scale
            if noise_scale is None:
                if is_interrupted:
                    eff_noise = eff_noise * self.config.interrupt_noise_scale_mult
                elif idle_blend > 0.0:
                    eff_noise = eff_noise * (1.0 - idle_blend * (1.0 - self.config.idle_noise_scale_mult))
            z_motion_t = self.motion_meanflow.sample_one_step(
                cond,
                noise_scale=eff_noise,
                steps=self.config.meanflow_steps,
                uncond=uncond,
                guidance_scale=cfg_scale,
            )
            motion_subframes, next_vae_hist = self.motion_vae.decode_step(z_motion_t, state.vae_history)
            next_motion_hist = torch.cat((hist_t[:, 1:, :], z_motion_t.unsqueeze(1)), dim=1).detach()

        # Audio-locked 30 Hz VRM Visemes (`aa, ih, ou, ee, oh`)
        visemes_4, next_viseme = self.viseme_extractor(haru_out.model_audio_pcm, state.prev_viseme)

        # Unpack neural 30 Hz motion subframes -> unit quaternions
        rot6d, hips_pos, foot_contact = unpack_motion_vector(motion_subframes[0], self.profile)
        quats = rot6d_to_quat(rot6d).cpu().numpy()  # (4, J, 4)
        hips_np = hips_pos.cpu().numpy() if hips_pos is not None else None
        fc_np = (torch.sigmoid(foot_contact) > 0.5).cpu().numpy() if foot_contact is not None else None

        # Prevent autoregressive Brownian drift of hips XZ and root yaw during prolonged silent idle
        if idle_blend > 1e-4 and self.config.idle_recenter_strength > 0.0:
            damp = idle_blend * self.config.idle_recenter_strength
            if hips_np is not None:
                hips_np[:, 0] *= 1.0 - damp
                hips_np[:, 2] *= 1.0 - damp
            for k in range(quats.shape[0]):
                qx, qy, qz, qw = (
                    float(quats[k, 0, 0]),
                    float(quats[k, 0, 1]),
                    float(quats[k, 0, 2]),
                    float(quats[k, 0, 3]),
                )
                yaw = math.atan2(2.0 * (qw * qy + qx * qz), 1.0 - 2.0 * (qy * qy + qz * qz))
                q_unyaw = _axis_angle_to_quat((0.0, 1.0, 0.0), -damp * yaw)
                ux, uy, uz, uw = _quat_mul(q_unyaw, (qx, qy, qz, qw))
                nrm = math.sqrt(ux * ux + uy * uy + uz * uz + uw * uw) or 1.0
                quats[k, 0, :] = (ux / nrm, uy / nrm, uz / nrm, uw / nrm)

        # Soft probability blend between SemanticActingHead & live async teacher (no hard override!)
        act_probs = torch.softmax(sem_out.act_logits[0], dim=-1)
        if teacher_sig is not None and teacher_ready and self.config.live_semantic_teacher_alpha > 0.0:
            n_acts = len(ACT_TAGS)
            t_probs = torch.full(
                (n_acts,),
                (1.0 - teacher_sig.act_confidence) / max(n_acts, 1),
                device=act_probs.device,
                dtype=act_probs.dtype,
            )
            if teacher_sig.act_tag in ACT_TAGS:
                t_idx = ACT_TAGS.index(teacher_sig.act_tag)
                t_probs[t_idx] = t_probs[t_idx] + teacher_sig.act_confidence
            alpha_t = self.config.live_semantic_teacher_alpha
            act_probs = (1.0 - alpha_t) * act_probs + alpha_t * t_probs

        act_idx = int(torch.argmax(act_probs).item())
        act_conf = float(act_probs[act_idx].item())
        act_tag = ACT_TAGS[act_idx]
        if self.config.procedural_prior_alpha > 0.5:
            act_tag = {
                DuplexState.LISTENING: "listen_idle",
                DuplexState.BACKCHANNEL: "nod_backchannel",
                DuplexState.SPEAKING: "open_palms_explain",
                DuplexState.INTERRUPTED: "interrupt_yield",
            }[duplex_state]

        blink_cd = state.blink_cooldown_ticks - 1
        do_blink = blink_cd <= 0 or float(sem_out.blink_prob[0, 0].item()) > 0.88
        if do_blink:
            blink_cd = 22 + (state.seq % 11)  # ~3–4.5 s natural blink interval

        emo_dict = {
            name: round(float(emo_smooth[0, i].item()), 4)
            for i, name in enumerate(EMOTION_PRESETS)
        }
        yaw_deg = float(sem_out.look_at_deg[0, 0].item())
        pitch_deg = float(sem_out.look_at_deg[0, 1].item())
        face_np = face_subframes[0].detach().cpu().float().numpy() if face_subframes is not None else None

        tick_start_ms = state.seq * (1000.0 / HARU_FRAME_RATE_HZ)
        sub_dt_ms = 1000.0 / VRM_FRAME_RATE_HZ

        vrm_subframes = []
        prior_alpha = self.config.procedural_prior_alpha
        for k in range(VRM_SUBFRAMES_PER_TICK):
            t_sec = (tick_start_ms + k * sub_dt_ms) / 1000.0
            prior_bones = (
                self._procedural_pose_prior(t_sec, duplex_state) if prior_alpha > 0.0 else {}
            )

            bones_quat: dict[str, tuple[float, float, float, float]] = {}
            for b_idx, bone_name in enumerate(self.profile.bones):
                q_neural = (
                    float(quats[k, b_idx, 0]),
                    float(quats[k, b_idx, 1]),
                    float(quats[k, b_idx, 2]),
                    float(quats[k, b_idx, 3]),
                )
                if prior_alpha > 0.0 and bone_name in prior_bones:
                    q_final = _quat_slerp_tuple(q_neural, prior_bones[bone_name], prior_alpha)
                else:
                    q_final = q_neural
                bones_quat[bone_name] = tuple(round(v, 5) for v in q_final)  # type: ignore[assignment]

            # Build per-subframe VRM expressions (emotions + 30 Hz FaceVAE blend + audio visemes + blink)
            expr_frame = dict(emo_dict)
            sub_yaw = yaw_deg
            sub_pitch = pitch_deg
            if face_np is not None:
                for e_idx, e_name in enumerate(EMOTION_PRESETS):
                    f_val = float(np.clip(face_np[k, e_idx], 0.0, 1.0))
                    expr_frame[e_name] = round(0.6 * expr_frame[e_name] + 0.4 * f_val, 4)
                sub_yaw = 0.5 * yaw_deg + 0.5 * float(np.clip(face_np[k, 24] * 30.0, -30.0, 30.0))
                sub_pitch = 0.5 * pitch_deg + 0.5 * float(np.clip(face_np[k, 25] * 30.0, -30.0, 30.0))
            for v_idx, v_name in enumerate(VISEME_PRESETS):
                expr_frame[v_name] = round(float(visemes_4[0, k, v_idx].item()), 4)
            blink_curve = (0.0, 0.85, 1.0, 0.25)[k] if do_blink else (
                float(np.clip(face_np[k, 26], 0.0, 1.0)) if face_np is not None else 0.0
            )
            expr_frame["blink"] = round(blink_curve, 4)

            hips_tuple = (
                (
                    round(float(hips_np[k, 0]), 5),
                    round(float(hips_np[k, 1]), 5),
                    round(float(hips_np[k, 2]), 5),
                )
                if hips_np is not None
                else (0.0, 0.0, 0.0)
            )
            fc_tuple = (bool(fc_np[k, 0]), bool(fc_np[k, 1])) if fc_np is not None else None

            vrm_subframes.append(
                VRMSubframe(
                    subframe_idx=k,
                    offset_ms=round(k * sub_dt_ms, 2),
                    hips_position=hips_tuple,
                    bones_quat=bones_quat,
                    expressions=expr_frame,
                    look_at=LookAtTarget(yaw_deg=round(sub_yaw, 2), pitch_deg=round(sub_pitch, 2)),
                    foot_contact=fc_tuple,
                )
            )

        packet = DuplexActingPacket(
            seq=state.seq,
            timestamp_ms=round(tick_start_ms, 2),
            profile=self.profile.name,
            duplex_state=duplex_state,
            text_delta=haru_out.text_delta,
            audio=AudioChunk.from_float32(haru_out.model_audio_pcm[0].cpu().numpy()),
            semantic=SemanticActingState(
                act_tag=act_tag,
                act_confidence=round(act_conf, 4),
                valence=round(float(va_vec[0, 0].item()), 4),
                arousal=round(float(va_vec[0, 1].item()), 4),
                emotion=emo_dict,
            ),
            vrm_subframes=vrm_subframes,
        )

        next_state = FuyuStreamState(
            haru_state=next_haru_state,
            prev_motion_latent=z_motion_t.detach(),
            vae_history=next_vae_hist,
            prev_viseme=next_viseme,
            prev_emotion=emo_smooth.detach(),
            semantic_hx=sem_out.hidden_state.detach() if sem_out.hidden_state is not None else None,
            motion_latent_history=next_motion_hist,
            was_model_speaking=haru_out.is_model_speaking,
            idle_blend=idle_blend,
            seq=state.seq + 1,
            blink_cooldown_ticks=blink_cd,
            recent_text=recent_text,
            model_audio_ring=state.model_audio_ring,
            user_audio_ring=state.user_audio_ring,
        )
        return packet, next_state
