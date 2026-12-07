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
from fuyu.vrm.spec import VRM_FRAME_RATE_HZ, VRM_SUBFRAMES_PER_TICK, VRMProfile, get_vrm_profile


def _gaussian_smooth_1d(seq: torch.Tensor, sigma: float, half_width: int) -> torch.Tensor:
    """Zero-phase reflect-padded 1D Gaussian low-pass filter on `(T, C)` tensor."""
    t_len, channels = seq.shape
    hw = min(half_width, max(0, (t_len - 1) // 2))
    if hw <= 0 or sigma <= 0.0:
        return seq
    offs = torch.arange(-hw, hw + 1, device=seq.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (offs / sigma) ** 2)
    kernel = kernel / kernel.sum()
    k = kernel.view(1, 1, -1).expand(channels, 1, -1)
    x_in = seq.float().transpose(0, 1).unsqueeze(0)  # (1, C, T)
    x_pad = F.pad(x_in, (hw, hw), mode="reflect")
    y = F.conv1d(x_pad, k, groups=channels)
    return y[0].transpose(0, 1).to(seq.dtype)


def _orthonormalize_rot6d(r6_flat: torch.Tensor, num_bones: int) -> torch.Tensor:
    """Gram-Schmidt re-orthonormalize `(T, num_bones * 6)` back onto valid `SO(3)` 6D columns."""
    r6 = r6_flat.float().reshape(-1, num_bones, 6)
    a1 = r6[..., :3]
    a2 = r6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2 - proj, dim=-1, eps=1e-6)
    return torch.cat((b1, b2), dim=-1).reshape(-1, num_bones * 6).to(r6_flat.dtype)


def sanitize_motion_window(
    motion_30hz: torch.Tensor,
    profile: VRMProfile,
    max_hips_m: float = 0.45,
    max_step_m: float = 0.15,
    hips_jerk_thresh: float = 60.0,
    rot_jerk_thresh: float = 18000.0,
) -> torch.Tensor:
    """Repair tracking spikes and adaptively low-pass denoise jittery monocular/SMPL-H sources.

    - Leaves clean standing optical-mocap clips (e.g. BEAT2 with |hips| <= 0.35 m, hips jerk <= 60 m/s³,
      rot6d jerk <= 18,000, and smooth steps) bit-for-bit unchanged.
    - Repairs single/multi-frame teleport jumps (||hips[t] - hips[t-1]|| > max_step_m).
    - Adaptively Gaussian-smooths high-jerk `hips` flicker (e.g. Seamless 4,574 m/s³ -> < 25 m/s³).
    - Adaptively Gaussian-smooths high-jerk monocular `rot6d` jitter (e.g. Motion-X++ 52k–68k -> ~6k)
      and re-orthonormalizes every bone back onto `SO(3)`.
    """
    squeeze = motion_30hz.ndim == 2
    x = motion_30hz.unsqueeze(0).clone() if squeeze else motion_30hz.clone()
    bsz, t_len, _ = x.shape
    rot_dim = profile.num_bones * 6

    # 1. Adaptive zero-phase Gaussian smoothing on jittery monocular bone rotations (leaves BEAT2/Seamless untouched)
    if t_len >= 7 and rot_jerk_thresh > 0.0:
        r6_all = x[:, :, :rot_dim].float()
        d3_rot = (
            r6_all[:, 3:] - 3.0 * r6_all[:, 2:-1] + 3.0 * r6_all[:, 1:-2] - r6_all[:, :-3]
        ) * (VRM_FRAME_RATE_HZ**3)
        rot_jerks = torch.linalg.norm(d3_rot, dim=-1).mean(dim=-1)  # (B,)
        if bool((rot_jerks > rot_jerk_thresh).any().item()):
            for b in range(bsz):
                if float(rot_jerks[b].item()) > rot_jerk_thresh:
                    sm_r6 = _gaussian_smooth_1d(x[b, :, :rot_dim], sigma=1.6, half_width=5)
                    x[b, :, :rot_dim] = _orthonormalize_rot6d(sm_r6, profile.num_bones)

    if not profile.include_hips_position:
        return x.squeeze(0) if squeeze else x

    lo = rot_dim
    hi = lo + 3
    hips = x[:, :, lo:hi]  # (B, T, 3)

    if t_len >= 2:
        med = hips.median(dim=1, keepdim=True).values  # (B, 1, 3)
        # Guard frame 0 against an initial spike relative to window median
        bad0 = torch.linalg.norm(hips[:, 0:1, :] - med, dim=-1, keepdim=True) > max_hips_m
        if bad0.any():
            hips[:, 0:1, :] = torch.where(bad0, med, hips[:, 0:1, :])

        # Vectorized spike detection; only loop when a batch actually contains a teleport step
        step_dist = torch.linalg.norm(hips[:, 1:, :] - hips[:, :-1, :], dim=-1)  # (B, T-1)
        if bool((step_dist > max_step_m).any().item()):
            for b in range(bsz):
                if not bool((step_dist[b] > max_step_m).any().item()):
                    continue
                for t in range(1, t_len):
                    if float(torch.linalg.norm(hips[b, t] - hips[b, t - 1]).item()) > max_step_m:
                        if t + 1 < t_len and float(
                            torch.linalg.norm(hips[b, t + 1] - hips[b, t - 1]).item()
                        ) <= 2.0 * max_step_m:
                            hips[b, t] = 0.5 * (hips[b, t - 1] + hips[b, t + 1])
                        else:
                            hips[b, t] = hips[b, t - 1]

    # 2. Adaptive zero-phase Gaussian smoothing on high-jerk hips flicker (e.g. Seamless / Motion-X++)
    if t_len >= 9 and hips_jerk_thresh > 0.0:
        hf = hips.float()
        d3_h = (hf[:, 3:] - 3.0 * hf[:, 2:-1] + 3.0 * hf[:, 1:-2] - hf[:, :-3]) * (VRM_FRAME_RATE_HZ**3)
        h_jerks = torch.linalg.norm(d3_h, dim=-1).mean(dim=-1)  # (B,)
        if bool((h_jerks > hips_jerk_thresh).any().item()):
            for b in range(bsz):
                if float(h_jerks[b].item()) > hips_jerk_thresh:
                    sm_h = _gaussian_smooth_1d(hips[b], sigma=3.5, half_width=10)
                    med_b = sm_h[:, [0, 2]].median(dim=0, keepdim=True).values
                    sm_h[:, [0, 2]] = (sm_h[:, [0, 2]] - med_b).clamp(-0.25, 0.25)
                    sm_h[:, 1] = sm_h[:, 1].clamp(-0.15, 0.15)
                    hips[b] = sm_h

    # Center wide walking XZ offsets (leave standing clips with |med_xz| <= 0.35 m untouched)
    med_xz = hips[:, :, [0, 2]].median(dim=1, keepdim=True).values  # (B, 1, 2)
    far_mask = torch.linalg.norm(med_xz, dim=-1, keepdim=True) > 0.35
    if far_mask.any():
        hips[:, :, [0, 2]] = torch.where(far_mask, hips[:, :, [0, 2]] - med_xz, hips[:, :, [0, 2]])

    hips.clamp_(-max_hips_m, max_hips_m)
    x[:, :, lo:hi] = hips
    return x.squeeze(0) if squeeze else x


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
    """Factored Causal 30 Hz VRM Body (`full_body_52`, 96-D) + Face (`27-D`, 16-D) VAE."""

    def __init__(
        self,
        profile_name: str = "full_body_52",
        body_latent_dim: int = 96,
        face_latent_dim: int = 16,
        body_hidden_dim: int = 768,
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
        w_rot6d: float = 5.0,
        w_hips_pos: float = 3.0,
        w_fk: float = 6.0,
        w_vel: float = 0.8,
        w_acc: float = 0.4,
        w_jerk: float = 0.3,
        w_rot_vel: float = 0.45,
        w_kl: float = 1e-5,
        w_foot_skate: float = 1.0,
        w_face: float = 1.5,
        w_face_vel: float = 0.25,
        max_gt_joint_speed_mps: float = 8.0,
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
        # Upweight wrists/hands, 30 finger bones, head/neck, and feet for crisp 52-bone accuracy
        jw_list: list[float] = []
        for bone in self.profile.bones:
            if bone in ("leftHand", "rightHand"):
                jw_list.append(2.5)
            elif any(tok in bone for tok in ("Thumb", "Index", "Middle", "Ring", "Little")):
                jw_list.append(2.2)
            elif bone in ("head", "neck"):
                jw_list.append(2.0)
            elif bone in ("leftFoot", "rightFoot", "leftToes", "rightToes"):
                jw_list.append(1.6)
            elif bone in ("leftLowerArm", "rightLowerArm", "leftUpperArm", "rightUpperArm"):
                jw_list.append(1.5)
            else:
                jw_list.append(1.0)
        jw_t = torch.tensor(jw_list, dtype=torch.float32)
        jw_t = jw_t / jw_t.mean().clamp(min=1e-6)
        self.body_loss.joint_weights.copy_(jw_t.view(1, 1, -1, 1))
        self.w_kl_base = w_kl
        self.w_foot_skate = w_foot_skate
        self.w_face = w_face
        self.w_face_vel = w_face_vel
        self.max_gt_joint_speed_mps = max_gt_joint_speed_mps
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
            pred_mot = out.body_out.recon_motion.float()
            tgt_mot = target_motion_30hz.float()
            pred_r6, pred_hips, pred_fc = unpack_motion_vector(pred_mot, self.profile)
            tgt_r6, tgt_hips, tgt_fc = unpack_motion_vector(tgt_mot, self.profile)

            jw = self.body_loss.joint_weights
            loss_rot6d = (F.smooth_l1_loss(pred_r6, tgt_r6, beta=0.05, reduction="none") * jw).mean()

            pred_mat = rot6d_to_matrix(pred_r6)
            tgt_mat = rot6d_to_matrix(tgt_r6)
            pred_j = forward_kinematics(pred_mat, self.profile, hips_delta_pos=pred_hips)
            tgt_j = forward_kinematics(tgt_mat, self.profile, hips_delta_pos=tgt_hips)
            loss_fk = (
                F.smooth_l1_loss(pred_j.contiguous(), tgt_j.contiguous(), beta=0.03, reduction="none") * jw
            ).mean()

            # Mask out extreme tracking-glitch frames (GT max joint speed > max_gt_joint_speed_mps)
            pred_vel = ((pred_j[:, 1:] - pred_j[:, :-1]) * VRM_FRAME_RATE_HZ).contiguous()
            tgt_vel = ((tgt_j[:, 1:] - tgt_j[:, :-1]) * VRM_FRAME_RATE_HZ).contiguous()
            gt_step_max_spd = torch.linalg.norm(tgt_vel, dim=-1).amax(dim=-1)  # (B, T-1)
            valid_v = (gt_step_max_spd <= self.max_gt_joint_speed_mps).float()  # (B, T-1)
            valid_v_4 = valid_v[:, :, None, None]

            rv_err = F.smooth_l1_loss(
                ((pred_r6[:, 1:] - pred_r6[:, :-1]) * 10.0).contiguous(),
                ((tgt_r6[:, 1:] - tgt_r6[:, :-1]) * 10.0).contiguous(),
                beta=0.1,
                reduction="none",
            )
            loss_rot_vel = (rv_err * valid_v_4).sum() / (valid_v_4.sum() * rv_err.shape[2] * rv_err.shape[3]).clamp(min=1.0)

            bw_vel = self.body_loss._boundary_weights(pred_vel.shape[1], (3,), pred_vel.device)
            vel_w = jw * bw_vel * valid_v_4
            loss_vel = (
                F.smooth_l1_loss(pred_vel, tgt_vel, beta=0.1, reduction="none") * vel_w
            ).sum() / (vel_w.sum() * 3.0).clamp(min=1.0)

            pred_acc = ((pred_vel[:, 1:] - pred_vel[:, :-1]) * 3.0).contiguous()
            tgt_acc = ((tgt_vel[:, 1:] - tgt_vel[:, :-1]) * 3.0).contiguous()
            valid_a = (valid_v[:, 1:] * valid_v[:, :-1])[:, :, None, None]
            bw_acc = self.body_loss._boundary_weights(pred_acc.shape[1], (2, 3), pred_acc.device)
            acc_w = jw * bw_acc * valid_a
            loss_acc = (
                F.smooth_l1_loss(pred_acc, tgt_acc, beta=0.2, reduction="none") * acc_w
            ).sum() / (acc_w.sum() * 3.0).clamp(min=1.0)

            if pred_acc.shape[1] >= 2:
                pred_jerk = ((pred_acc[:, 1:] - pred_acc[:, :-1]) * 0.3).contiguous()
                tgt_jerk = ((tgt_acc[:, 1:] - tgt_acc[:, :-1]) * 0.3).contiguous()
                valid_j = valid_a[:, 1:] * valid_a[:, :-1]
                jrk_w = jw * valid_j
                loss_jerk = (
                    F.smooth_l1_loss(pred_jerk, tgt_jerk, beta=0.2, reduction="none") * jrk_w
                ).sum() / (jrk_w.sum() * 3.0).clamp(min=1.0)
            else:
                loss_jerk = torch.zeros((), device=pred_j.device, dtype=pred_j.dtype)

            b_mu = out.body_out.mu.float()
            b_lv = out.body_out.logvar.float()
            loss_kl = -0.5 * torch.mean(1.0 + b_lv - b_mu.pow(2) - b_lv.exp())

            bl = self.body_loss
            total = (
                bl.w_rot6d * loss_rot6d
                + bl.w_rot_vel * loss_rot_vel
                + bl.w_fk * loss_fk
                + bl.w_vel * loss_vel
                + bl.w_acc * loss_acc
                + bl.w_jerk * loss_jerk
                + (self.w_kl_base * kl_scale) * loss_kl
            )
            losses: dict[str, torch.Tensor] = {
                "vae_rot6d": loss_rot6d,
                "vae_rot_vel": loss_rot_vel,
                "vae_fk": loss_fk,
                "vae_vel": loss_vel,
                "vae_acc": loss_acc,
                "vae_jerk": loss_jerk,
                "vae_kl": loss_kl,
            }

            if pred_hips is not None and tgt_hips is not None:
                loss_hips = F.smooth_l1_loss(pred_hips, tgt_hips, beta=0.05)
                total = total + bl.w_hips_pos * loss_hips
                losses["vae_hips"] = loss_hips

            if pred_fc is not None and tgt_fc is not None:
                loss_fc = F.binary_cross_entropy_with_logits(pred_fc, tgt_fc)
                total = total + 0.5 * loss_fc
                losses["vae_foot_contact"] = loss_fc

            # Foot-skate penalty on planted feet (full_body_52)
            if self._has_feet and self.w_foot_skate > 0.0 and tgt_fc is not None:
                lf_v = (pred_j[:, 1:, self._lf_idx, [0, 2]] - pred_j[:, :-1, self._lf_idx, [0, 2]]) * VRM_FRAME_RATE_HZ
                rf_v = (pred_j[:, 1:, self._rf_idx, [0, 2]] - pred_j[:, :-1, self._rf_idx, [0, 2]]) * VRM_FRAME_RATE_HZ
                lf_mask = (tgt_fc[:, 1:, 0] > 0.5).float() * (tgt_fc[:, :-1, 0] > 0.5).float() * valid_v
                rf_mask = (tgt_fc[:, 1:, 1] > 0.5).float() * (tgt_fc[:, :-1, 1] > 0.5).float() * valid_v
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
