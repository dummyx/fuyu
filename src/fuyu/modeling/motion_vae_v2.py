"""Phase 2: Factored Causal VRM Motion + Face VAE (`full_body_52` 317-D + `face` 27-D <-> 80-D).

Strictly causal 4x temporal compression (`30 Hz` <-> `7.5 Hz`) with zero future lookahead:
- `BodyVAE`: wraps `CausalVRMMotionVAE` (`full_body_52`, 317-D <-> 64-D) with `ChannelLayerNorm`
  and a causal 30 Hz temporal refiner.
- `CausalFaceVAE`: symmetric strictly causal VAE for canonical 27-D face/gaze features
  (`27-D` <-> `16-D`) with masked loss support for sources without face annotations.
- Combined 7.5 Hz latent `z_80 = cat([z_body_64, z_face_16], dim=-1)` (`80-D`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from fuyu.data.retarget_smplx_vrm import FACE_FEATURE_DIM
from fuyu.modeling.motion_vae import (
    CausalResBlock,
    CausalVRMMotionVAE,
    ChannelLayerNorm,
    MotionVAELoss,
    MotionVAEOutput,
)
from fuyu.vrm.kinematics import forward_kinematics, rot6d_to_matrix, unpack_motion_vector
from fuyu.vrm.spec import VRM_FRAME_RATE_HZ, VRM_SUBFRAMES_PER_TICK, get_vrm_profile


@dataclass
class FaceVAEOutput:
    recon_face: torch.Tensor  # (B, T_30, 27)
    z: torch.Tensor  # (B, T_7.5, 16)
    mu: torch.Tensor  # (B, T_7.5, 16)
    logvar: torch.Tensor  # (B, T_7.5, 16)


@dataclass
class FactoredVAEOutput:
    recon_motion: torch.Tensor  # (B, T_30, frame_dim)
    recon_face: torch.Tensor  # (B, T_30, 27)
    z: torch.Tensor  # (B, T_7.5, 80)
    mu: torch.Tensor  # (B, T_7.5, 80)
    logvar: torch.Tensor  # (B, T_7.5, 80)
    body_out: MotionVAEOutput
    face_out: FaceVAEOutput


class CausalFaceVAE(nn.Module):
    """Strictly causal 4x temporal VAE between 30 Hz 27-D canonical face/gaze & 7.5 Hz 16-D latents."""

    def __init__(
        self,
        face_dim: int = FACE_FEATURE_DIM,
        latent_dim: int = 16,
        hidden_dim: int = 192,
        num_res_blocks: int = 3,
        subframes_per_tick: int = VRM_SUBFRAMES_PER_TICK,
    ) -> None:
        super().__init__()
        self.face_dim = face_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_res_blocks = num_res_blocks
        self.subframes_per_tick = subframes_per_tick
        self.refine_dim = max(64, hidden_dim // 2)

        self.enc_in = nn.Conv1d(face_dim * subframes_per_tick, hidden_dim, kernel_size=1)
        self.enc_blocks = nn.Sequential(
            *[CausalResBlock(hidden_dim, kernel_size=3, dilation=2**i) for i in range(num_res_blocks)]
        )
        self.enc_norm = ChannelLayerNorm(hidden_dim)
        self.enc_mu = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)
        self.enc_logvar = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)

        self.dec_in = nn.Conv1d(latent_dim, hidden_dim, kernel_size=1)
        self.dec_blocks = nn.Sequential(
            *[CausalResBlock(hidden_dim, kernel_size=3, dilation=2**i) for i in range(num_res_blocks)]
        )
        self.dec_norm = ChannelLayerNorm(hidden_dim)
        self.dec_expand = nn.Conv1d(hidden_dim, self.refine_dim * subframes_per_tick, kernel_size=1)

        self.refine_blocks = nn.Sequential(
            CausalResBlock(self.refine_dim, kernel_size=5, dilation=1),
            CausalResBlock(self.refine_dim, kernel_size=3, dilation=1),
        )
        self.refine_norm = ChannelLayerNorm(self.refine_dim)
        self.dec_out = nn.Conv1d(self.refine_dim, face_dim, kernel_size=1)
        nn.init.zeros_(self.dec_out.bias)

        rf_75 = 1 + sum(blk.total_pad for blk in self.dec_blocks)
        pad_30 = sum(blk.total_pad for blk in self.refine_blocks)
        self.receptive_field_ticks = rf_75 + math.ceil(pad_30 / subframes_per_tick)

    def encode(self, face_30hz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, t_30, d = face_30hz.shape
        if t_30 % self.subframes_per_tick != 0:
            raise ValueError(
                f"Expected 30 Hz face length divisible by {self.subframes_per_tick}, got {t_30}."
            )
        t_75 = t_30 // self.subframes_per_tick
        x = face_30hz.reshape(bsz, t_75, self.subframes_per_tick * d).transpose(1, 2)
        h = F.silu(self.enc_norm(self.enc_blocks(self.enc_in(x))))
        mu = self.enc_mu(h).transpose(1, 2)
        logvar = self.enc_logvar(h).transpose(1, 2).clamp(-10.0, 4.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z_75hz: torch.Tensor) -> torch.Tensor:
        bsz, t_75, _ = z_75hz.shape
        x = z_75hz.transpose(1, 2)
        h = F.silu(self.dec_norm(self.dec_blocks(self.dec_in(x))))
        exp = (
            self.dec_expand(h)
            .transpose(1, 2)
            .reshape(bsz, t_75 * self.subframes_per_tick, self.refine_dim)
            .transpose(1, 2)
        )
        ref = F.silu(self.refine_norm(self.refine_blocks(exp)))
        return self.dec_out(ref).transpose(1, 2).contiguous()

    def decode_step(
        self,
        z_t: torch.Tensor,
        history_buffer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_step = z_t.unsqueeze(1)
        if history_buffer is None:
            history = z_step
        else:
            history = torch.cat((history_buffer, z_step), dim=1)
            if history.shape[1] > self.receptive_field_ticks:
                history = history[:, -self.receptive_field_ticks :, :]
        decoded_all = self.decode(history)
        subframes = decoded_all[:, -self.subframes_per_tick :, :]
        return subframes, history.detach()

    def forward(self, face_30hz: torch.Tensor) -> FaceVAEOutput:
        mu, logvar = self.encode(face_30hz)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return FaceVAEOutput(recon_face=recon, z=z, mu=mu, logvar=logvar)


class FactoredCausalVRMVAE(nn.Module):
    """Factored Causal 30 Hz VRM Body (`full_body_52`, 64-D) + Face (`27-D`, 16-D) VAE."""

    def __init__(
        self,
        profile_name: str = "full_body_52",
        body_latent_dim: int = 64,
        face_latent_dim: int = 16,
        body_hidden_dim: int = 640,
        body_res_blocks: int = 4,
        face_dim: int = FACE_FEATURE_DIM,
        face_hidden_dim: int = 192,
        face_res_blocks: int = 3,
        subframes_per_tick: int = VRM_SUBFRAMES_PER_TICK,
    ) -> None:
        super().__init__()
        self.profile = get_vrm_profile(profile_name)
        self.profile_name = self.profile.name
        self.body_latent_dim = body_latent_dim
        self.face_latent_dim = face_latent_dim
        self.total_latent_dim = body_latent_dim + face_latent_dim
        self.face_dim = face_dim
        self.subframes_per_tick = subframes_per_tick

        self.body_vae = CausalVRMMotionVAE(
            profile_name=self.profile_name,
            latent_dim=body_latent_dim,
            hidden_dim=body_hidden_dim,
            num_res_blocks=body_res_blocks,
            subframes_per_tick=subframes_per_tick,
        )
        self.face_vae = CausalFaceVAE(
            face_dim=face_dim,
            latent_dim=face_latent_dim,
            hidden_dim=face_hidden_dim,
            num_res_blocks=face_res_blocks,
            subframes_per_tick=subframes_per_tick,
        )
        self.receptive_field_ticks = max(
            self.body_vae.receptive_field_ticks, self.face_vae.receptive_field_ticks
        )

    def encode(
        self,
        motion_30hz: torch.Tensor,
        face_30hz: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_mu, b_lv = self.body_vae.encode(motion_30hz)
        if face_30hz is None:
            face_30hz = torch.zeros(
                motion_30hz.shape[0],
                motion_30hz.shape[1],
                self.face_dim,
                device=motion_30hz.device,
                dtype=motion_30hz.dtype,
            )
        f_mu, f_lv = self.face_vae.encode(face_30hz)
        return torch.cat((b_mu, f_mu), dim=-1), torch.cat((b_lv, f_lv), dim=-1)

    def decode(self, z_80: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_body = z_80[..., : self.body_latent_dim]
        z_face = z_80[..., self.body_latent_dim :]
        return self.body_vae.decode(z_body), self.face_vae.decode(z_face)

    def decode_step(
        self,
        z_t_80: torch.Tensor,
        history_buffer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streaming 1-tick causal decode: `z_t_80 (B, 80)` -> `(motion_4, face_4, next_hist)`."""
        z_step = z_t_80.unsqueeze(1)
        if history_buffer is None:
            history = z_step
        else:
            history = torch.cat((history_buffer, z_step), dim=1)
            if history.shape[1] > self.receptive_field_ticks:
                history = history[:, -self.receptive_field_ticks :, :]

        mot_all, face_all = self.decode(history)
        return (
            mot_all[:, -self.subframes_per_tick :, :],
            face_all[:, -self.subframes_per_tick :, :],
            history.detach(),
        )

    def forward(
        self,
        motion_30hz: torch.Tensor,
        face_30hz: torch.Tensor | None = None,
    ) -> FactoredVAEOutput:
        body_out = self.body_vae(motion_30hz)
        if face_30hz is None:
            face_30hz = torch.zeros(
                motion_30hz.shape[0],
                motion_30hz.shape[1],
                self.face_dim,
                device=motion_30hz.device,
                dtype=motion_30hz.dtype,
            )
        face_out = self.face_vae(face_30hz)
        return FactoredVAEOutput(
            recon_motion=body_out.recon_motion,
            recon_face=face_out.recon_face,
            z=torch.cat((body_out.z, face_out.z), dim=-1),
            mu=torch.cat((body_out.mu, face_out.mu), dim=-1),
            logvar=torch.cat((body_out.logvar, face_out.logvar), dim=-1),
            body_out=body_out,
            face_out=face_out,
        )

    def config_dict(self) -> dict:
        return {
            "profile_name": self.profile_name,
            "body_latent_dim": self.body_latent_dim,
            "face_latent_dim": self.face_latent_dim,
            "body_hidden_dim": self.body_vae.hidden_dim,
            "body_res_blocks": self.body_vae.num_res_blocks,
            "face_dim": self.face_dim,
            "face_hidden_dim": self.face_vae.hidden_dim,
            "face_res_blocks": self.face_vae.num_res_blocks,
        }


class FactoredVAELoss(nn.Module):
    """FP32-safe Stage 0 v2 loss: full_body_52 geometric + foot-skate + masked face loss."""

    def __init__(
        self,
        profile_name: str = "full_body_52",
        w_rot6d: float = 3.5,
        w_hips_pos: float = 2.0,
        w_fk: float = 4.5,
        w_vel: float = 0.4,
        w_acc: float = 0.25,
        w_jerk: float = 0.15,
        w_rot_vel: float = 0.20,
        w_kl: float = 5e-5,
        w_foot_skate: float = 0.4,
        w_face: float = 1.5,
        w_face_vel: float = 0.25,
    ) -> None:
        super().__init__()
        self.profile = get_vrm_profile(profile_name)
        self.body_loss = MotionVAELoss(
            profile_name=profile_name,
            w_rot6d=w_rot6d,
            w_hips_pos=w_hips_pos,
            w_fk=w_fk,
            w_vel=w_vel,
            w_acc=w_acc,
            w_jerk=w_jerk,
            w_rot_vel=w_rot_vel,
            w_kl=w_kl,
        )
        self.w_kl_base = w_kl
        self.w_foot_skate = w_foot_skate
        self.w_face = w_face
        self.w_face_vel = w_face_vel
        self._has_feet = "leftFoot" in self.profile.bones and "rightFoot" in self.profile.bones
        self._lf_idx = self.profile.bone_index("leftFoot") if self._has_feet else -1
        self._rf_idx = self.profile.bone_index("rightFoot") if self._has_feet else -1

        # Channel importance weights for 27-D canonical face (upweight VRM emotions 0:5 & gaze 24:26)
        fw = torch.ones((FACE_FEATURE_DIM,), dtype=torch.float32)
        fw[0:5] = 2.0
        fw[24:26] = 1.5
        fw = fw / fw.mean().clamp(min=1e-6)
        self.register_buffer("face_channel_weights", fw.view(1, 1, -1))

    def forward(
        self,
        out: FactoredVAEOutput,
        target_motion_30hz: torch.Tensor,
        target_face_30hz: torch.Tensor,
        has_face_mask_75hz: torch.Tensor | None = None,
        kl_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        # Run all geometric, FK, BCE, and KL math strictly in fp32 for bf16 AMP safety
        dev_type = target_motion_30hz.device.type
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            body_out_f32 = MotionVAEOutput(
                recon_motion=out.body_out.recon_motion.float(),
                z=out.body_out.z.float(),
                mu=out.body_out.mu.float(),
                logvar=out.body_out.logvar.float(),
            )
            self.body_loss.w_kl = self.w_kl_base * kl_scale
            losses = self.body_loss(body_out_f32, target_motion_30hz.float())
            total = losses["vae_total"]

            # Foot-skate penalty on planted feet (full_body_52)
            if self._has_feet and self.w_foot_skate > 0.0:
                pred_r6, pred_hips, _ = unpack_motion_vector(body_out_f32.recon_motion, self.profile)
                _, _, tgt_fc = unpack_motion_vector(target_motion_30hz.float(), self.profile)
                if tgt_fc is not None:
                    pred_j = forward_kinematics(
                        rot6d_to_matrix(pred_r6), self.profile, hips_delta_pos=pred_hips
                    )
                    # Horizontal XZ foot velocity (m/s)
                    lf_v = (pred_j[:, 1:, self._lf_idx, [0, 2]] - pred_j[:, :-1, self._lf_idx, [0, 2]]) * VRM_FRAME_RATE_HZ
                    rf_v = (pred_j[:, 1:, self._rf_idx, [0, 2]] - pred_j[:, :-1, self._rf_idx, [0, 2]]) * VRM_FRAME_RATE_HZ
                    lf_mask = (tgt_fc[:, 1:, 0] > 0.5).float() * (tgt_fc[:, :-1, 0] > 0.5).float()
                    rf_mask = (tgt_fc[:, 1:, 1] > 0.5).float() * (tgt_fc[:, :-1, 1] > 0.5).float()
                    skate_l = (torch.linalg.norm(lf_v, dim=-1) * lf_mask).sum() / lf_mask.sum().clamp(min=1.0)
                    skate_r = (torch.linalg.norm(rf_v, dim=-1) * rf_mask).sum() / rf_mask.sum().clamp(min=1.0)
                    loss_skate = 0.5 * (skate_l + skate_r)
                    total = total + self.w_foot_skate * loss_skate
                    losses["vae_foot_skate"] = loss_skate

            # Masked FaceVAE reconstruction + 30 Hz smoothness + KL
            pred_f = out.face_out.recon_face.float()
            tgt_f = target_face_30hz.float()
            if has_face_mask_75hz is not None:
                m75 = has_face_mask_75hz.float()  # (B, T_75)
                m30 = m75.repeat_interleave(VRM_SUBFRAMES_PER_TICK, dim=1)  # (B, T_30)
            else:
                m75 = torch.ones(out.face_out.mu.shape[:2], device=pred_f.device)
                m30 = torch.ones(pred_f.shape[:2], device=pred_f.device)

            m30_exp = m30.unsqueeze(-1)
            f_denom = m30_exp.sum().clamp(min=1.0) * FACE_FEATURE_DIM
            face_err = F.smooth_l1_loss(pred_f, tgt_f, beta=0.05, reduction="none") * self.face_channel_weights
            loss_face = (face_err * m30_exp).sum() / f_denom

            m30_v = (m30[:, 1:] * m30[:, :-1]).unsqueeze(-1)
            fv_denom = m30_v.sum().clamp(min=1.0) * FACE_FEATURE_DIM
            f_vel_err = F.smooth_l1_loss(
                (pred_f[:, 1:] - pred_f[:, :-1]) * 10.0,
                (tgt_f[:, 1:] - tgt_f[:, :-1]) * 10.0,
                beta=0.1,
                reduction="none",
            )
            loss_face_vel = (f_vel_err * m30_v).sum() / fv_denom

            f_mu = out.face_out.mu.float()
            f_lv = out.face_out.logvar.float()
            kl_per = -0.5 * (1.0 + f_lv - f_mu.pow(2) - f_lv.exp()).mean(dim=-1)  # (B, T_75)
            loss_face_kl = (kl_per * m75).sum() / m75.sum().clamp(min=1.0)

            total = (
                total
                + self.w_face * loss_face
                + self.w_face_vel * loss_face_vel
                + (self.w_kl_base * kl_scale) * loss_face_kl
            )
            losses["vae_face"] = loss_face
            losses["vae_face_vel"] = loss_face_vel
            losses["vae_face_kl"] = loss_face_kl
            losses["vae_total"] = total
            return losses
