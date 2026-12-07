"""Stage 0: Causal VRM Motion VAE (`30 Hz` VRM 6D <-> `7.5 Hz` 64-D continuous latent).

Every 1 tick at 7.5 Hz (`133.33 ms`) maps strictly causally to 4 subframes at 30 Hz (`33.33 ms`).
Uses per-timestep `ChannelLayerNorm` (zero temporal leakage across streams of any length) and a
strictly causal 30 Hz temporal refinement head that eliminates 7.5 Hz chunk-boundary velocity jumps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from fuyu.vrm.kinematics import forward_kinematics, rot6d_to_matrix, unpack_motion_vector
from fuyu.vrm.spec import VRM_FRAME_RATE_HZ, VRM_SUBFRAMES_PER_TICK, VRMProfile, get_vrm_profile


class ChannelLayerNorm(nn.Module):
    """Per-timestep LayerNorm across channels `(B, C, T)` — zero temporal mixing, exact causality."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (left-padded only; zero future lookahead)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalResBlock(nn.Module):
    """Residual causal temporal block with per-timestep ChannelLayerNorm + SiLU."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.norm1 = ChannelLayerNorm(channels)
        self.conv1 = CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm2 = ChannelLayerNorm(channels)
        self.conv2 = CausalConv1d(channels, channels, kernel_size=3, dilation=1)
        self.total_pad = self.conv1.pad + self.conv2.pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


@dataclass
class MotionVAEOutput:
    recon_motion: torch.Tensor  # (B, T_30, frame_dim)
    z: torch.Tensor  # (B, T_7.5, latent_dim)
    mu: torch.Tensor  # (B, T_7.5, latent_dim)
    logvar: torch.Tensor  # (B, T_7.5, latent_dim)


class CausalVRMMotionVAE(nn.Module):
    """Causal 4x temporal autoencoder between 30 Hz VRM motion and 7.5 Hz 64-D latents."""

    def __init__(
        self,
        profile_name: str = "upper_body_22",
        latent_dim: int = 64,
        hidden_dim: int = 512,
        num_res_blocks: int = 4,
        subframes_per_tick: int = VRM_SUBFRAMES_PER_TICK,
    ) -> None:
        super().__init__()
        self.profile: VRMProfile = get_vrm_profile(profile_name)
        self.frame_dim = self.profile.frame_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_res_blocks = num_res_blocks
        self.subframes_per_tick = subframes_per_tick
        self.refine_dim = max(128, hidden_dim // 4)

        # Encoder: (B, T_30, frame_dim) -> chunks of 4 -> causal temporal convs -> (B, T_7.5, latent_dim)
        self.enc_in = nn.Conv1d(self.frame_dim * subframes_per_tick, hidden_dim, kernel_size=1)
        self.enc_blocks = nn.Sequential(
            *[CausalResBlock(hidden_dim, kernel_size=3, dilation=2**i) for i in range(num_res_blocks)]
        )
        self.enc_norm = ChannelLayerNorm(hidden_dim)
        self.enc_mu = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)
        self.enc_logvar = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)

        # Decoder: 7.5 Hz causal trunk -> expand to 30 Hz features -> strictly causal 30 Hz refiner
        self.dec_in = nn.Conv1d(latent_dim, hidden_dim, kernel_size=1)
        self.dec_blocks = nn.Sequential(
            *[CausalResBlock(hidden_dim, kernel_size=3, dilation=2**i) for i in range(num_res_blocks)]
        )
        self.dec_norm = ChannelLayerNorm(hidden_dim)
        self.dec_expand = nn.Conv1d(hidden_dim, self.refine_dim * subframes_per_tick, kernel_size=1)

        # Native 30 Hz strictly causal refinement smoothing across 7.5 Hz tick boundaries
        self.refine_blocks = nn.Sequential(
            CausalResBlock(self.refine_dim, kernel_size=5, dilation=1),
            CausalResBlock(self.refine_dim, kernel_size=3, dilation=1),
        )
        self.refine_norm = ChannelLayerNorm(self.refine_dim)
        self.dec_out = nn.Conv1d(self.refine_dim, self.frame_dim, kernel_size=1)

        self._init_identity_bias()

        # Exact total causal receptive field (in 7.5 Hz ticks) for infinite-stream decode_step()
        rf_75 = 1 + sum(blk.total_pad for blk in self.dec_blocks)
        pad_30 = sum(blk.total_pad for blk in self.refine_blocks)
        self.receptive_field_ticks = rf_75 + math.ceil(pad_30 / subframes_per_tick)

    def _init_identity_bias(self) -> None:
        nn.init.zeros_(self.dec_out.weight)
        nn.init.zeros_(self.dec_out.bias)
        with torch.no_grad():
            bias = self.dec_out.bias
            for b in range(self.profile.num_bones):
                base = b * 6
                bias[base + 0] = 1.0
                bias[base + 4] = 1.0

    def encode(self, motion_30hz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, T_30, frame_dim)` where `T_30 % 4 == 0` into `(mu, logvar)` at 7.5 Hz."""
        bsz, t_30, d = motion_30hz.shape
        if t_30 % self.subframes_per_tick != 0:
            raise ValueError(
                f"Expected 30 Hz sequence length divisible by {self.subframes_per_tick}, got {t_30}."
            )
        t_75 = t_30 // self.subframes_per_tick
        x = motion_30hz.reshape(bsz, t_75, self.subframes_per_tick * d).transpose(1, 2)
        h = self.enc_blocks(self.enc_in(x))
        h = F.silu(self.enc_norm(h))
        mu = self.enc_mu(h).transpose(1, 2)
        logvar = self.enc_logvar(h).transpose(1, 2).clamp(-10.0, 4.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z_75hz: torch.Tensor) -> torch.Tensor:
        """Causally decode `(B, T_7.5, latent_dim)` into `(B, T_7.5 * 4, frame_dim)` at 30 Hz."""
        bsz, t_75, _ = z_75hz.shape
        x = z_75hz.transpose(1, 2)  # (B, latent_dim, T_7.5)
        h = self.dec_blocks(self.dec_in(x))
        h = F.silu(self.dec_norm(h))

        # Expand 7.5 Hz features -> native 30 Hz feature stream (B, refine_dim, T_30)
        exp = (
            self.dec_expand(h)
            .transpose(1, 2)
            .reshape(bsz, t_75 * self.subframes_per_tick, self.refine_dim)
            .transpose(1, 2)
        )
        ref = self.refine_blocks(exp)
        ref = F.silu(self.refine_norm(ref))
        out = self.dec_out(ref).transpose(1, 2)  # (B, T_30, frame_dim)
        return out.contiguous()

    def decode_step(
        self,
        z_t: torch.Tensor,
        history_buffer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Streaming 1-tick causal decode: takes `z_t` `(B, latent_dim)` -> `(B, 4, frame_dim)`.

        Maintains a sliding window of `receptive_field_ticks` 64-D latents so streaming output
        matches offline `decode()` numerically for arbitrarily long streams.
        """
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

    def forward(self, motion_30hz: torch.Tensor) -> MotionVAEOutput:
        mu, logvar = self.encode(motion_30hz)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return MotionVAEOutput(recon_motion=recon, z=z, mu=mu, logvar=logvar)


class MotionVAELoss(nn.Module):
    """Physical-unit geometric, boundary-weighted velocity/acc/jerk & kinematic Stage 0 loss."""

    def __init__(
        self,
        profile_name: str = "upper_body_22",
        w_rot6d: float = 3.0,
        w_hips_pos: float = 2.0,
        w_fk: float = 4.0,
        w_vel: float = 0.4,
        w_acc: float = 0.25,
        w_jerk: float = 0.15,
        w_rot_vel: float = 0.15,
        w_kl: float = 5e-5,
    ) -> None:
        super().__init__()
        self.profile = get_vrm_profile(profile_name)
        self.w_rot6d = w_rot6d
        self.w_hips_pos = w_hips_pos
        self.w_fk = w_fk
        self.w_vel = w_vel
        self.w_acc = w_acc
        self.w_jerk = w_jerk
        self.w_rot_vel = w_rot_vel
        self.w_kl = w_kl

        high_priority = frozenset(
            {"leftHand", "rightHand", "leftLowerArm", "rightLowerArm", "head", "neck"}
        )
        shoulder_priority = frozenset(
            {"leftShoulder", "rightShoulder", "leftUpperArm", "rightUpperArm"}
        )
        finger_tokens = ("Thumb", "Index", "Middle", "Ring", "Little")
        weights = []
        for bone in self.profile.bones:
            if bone in high_priority:
                weights.append(2.0)
            elif bone in shoulder_priority:
                weights.append(1.5)
            elif any(tok in bone for tok in finger_tokens):
                weights.append(1.5)
            else:
                weights.append(1.0)
        w_tensor = torch.tensor(weights, dtype=torch.float32)
        w_tensor = w_tensor / w_tensor.mean().clamp(min=1e-6)
        self.register_buffer("joint_weights", w_tensor.view(1, 1, -1, 1))

    @staticmethod
    def _boundary_weights(length: int, mod_indices: tuple[int, ...], device: torch.device) -> torch.Tensor:
        w = torch.ones((length,), device=device, dtype=torch.float32)
        idx = torch.arange(length, device=device)
        mask = torch.zeros((length,), device=device, dtype=torch.bool)
        for m in mod_indices:
            mask = mask | ((idx % VRM_SUBFRAMES_PER_TICK) == m)
        w = torch.where(mask, torch.full_like(w, 2.5), w)
        w = w / w.mean().clamp(min=1e-6)
        return w.view(1, length, 1, 1)

    def forward(
        self,
        out: MotionVAEOutput,
        target_motion_30hz: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pred_r6, pred_hips, pred_fc = unpack_motion_vector(out.recon_motion, self.profile)
        tgt_r6, tgt_hips, tgt_fc = unpack_motion_vector(target_motion_30hz, self.profile)

        jw = self.joint_weights
        loss_rot6d = (
            F.smooth_l1_loss(pred_r6, tgt_r6, beta=0.05, reduction="none") * jw
        ).mean()
        loss_rot_vel = F.smooth_l1_loss(
            ((pred_r6[:, 1:] - pred_r6[:, :-1]) * 10.0).contiguous(),
            ((tgt_r6[:, 1:] - tgt_r6[:, :-1]) * 10.0).contiguous(),
            beta=0.1,
        )

        # Differentiable VRM T-pose Forward Kinematics position loss (hand/head-weighted)
        pred_mat = rot6d_to_matrix(pred_r6)
        tgt_mat = rot6d_to_matrix(tgt_r6)
        pred_joints = forward_kinematics(pred_mat, self.profile, hips_delta_pos=pred_hips)
        tgt_joints = forward_kinematics(tgt_mat, self.profile, hips_delta_pos=tgt_hips)
        loss_fk = (
            F.smooth_l1_loss(
                pred_joints.contiguous(), tgt_joints.contiguous(), beta=0.03, reduction="none"
            )
            * jw
        ).mean()

        # Physical-unit 30 Hz velocity (m/s), acceleration (10 m/s^2), and jerk (100 m/s^3)
        pred_vel = ((pred_joints[:, 1:] - pred_joints[:, :-1]) * VRM_FRAME_RATE_HZ).contiguous()
        tgt_vel = ((tgt_joints[:, 1:] - tgt_joints[:, :-1]) * VRM_FRAME_RATE_HZ).contiguous()
        bw_vel = self._boundary_weights(pred_vel.shape[1], (3,), pred_vel.device)
        loss_vel = (
            F.smooth_l1_loss(pred_vel, tgt_vel, beta=0.1, reduction="none") * jw * bw_vel
        ).mean()

        pred_acc = ((pred_vel[:, 1:] - pred_vel[:, :-1]) * 3.0).contiguous()
        tgt_acc = ((tgt_vel[:, 1:] - tgt_vel[:, :-1]) * 3.0).contiguous()
        bw_acc = self._boundary_weights(pred_acc.shape[1], (2, 3), pred_acc.device)
        loss_acc = (
            F.smooth_l1_loss(pred_acc, tgt_acc, beta=0.2, reduction="none") * jw * bw_acc
        ).mean()

        if pred_acc.shape[1] >= 2:
            pred_jerk = ((pred_acc[:, 1:] - pred_acc[:, :-1]) * 0.3).contiguous()
            tgt_jerk = ((tgt_acc[:, 1:] - tgt_acc[:, :-1]) * 0.3).contiguous()
            loss_jerk = (
                F.smooth_l1_loss(pred_jerk, tgt_jerk, beta=0.2, reduction="none") * jw
            ).mean()
        else:
            loss_jerk = torch.zeros((), device=pred_joints.device, dtype=pred_joints.dtype)

        loss_kl = -0.5 * torch.mean(1.0 + out.logvar - out.mu.pow(2) - out.logvar.exp())

        total = (
            self.w_rot6d * loss_rot6d
            + self.w_rot_vel * loss_rot_vel
            + self.w_fk * loss_fk
            + self.w_vel * loss_vel
            + self.w_acc * loss_acc
            + self.w_jerk * loss_jerk
            + self.w_kl * loss_kl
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
            total = total + self.w_hips_pos * loss_hips
            losses["vae_hips"] = loss_hips

        if pred_fc is not None and tgt_fc is not None:
            loss_fc = F.binary_cross_entropy_with_logits(pred_fc, tgt_fc)
            total = total + 0.5 * loss_fc
            losses["vae_foot_contact"] = loss_fc

        losses["vae_total"] = total
        return losses
