"""Layer 2: MeanFlow MLP Head with Multi-Tick Motion History, User Audio Latent & CFG.

Generates a 64-D VRM motion latent `z_motion_t` in 1–4 NFEs directly from:
- Haru unified duplex hidden state `h_t` (2560-D)
- Model audio latent `z_audio_t` (64-D) & User audio latent `z_user_t` (64-D)
- Semantic emotion weights (5-D), valence/arousal (2-D), communicative act embedding (64-D)
- Short autoregressive proprioception history `z_{t-K:t-1}` (`K=4` ticks = 0.53s) for smooth
  transitions, physical momentum, and interruption damping.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow times `t` and `r` in `[0, 1]`."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs
        emb = torch.cat((torch.sin(args), torch.cos(args)), dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.proj(emb)


class AdaLNResBlock(nn.Module):
    """Adaptive LayerNorm Residual MLP Block conditioned on fused Haru + time context."""

    def __init__(self, hidden_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ada_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 3),
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        nn.init.zeros_(self.ada_proj[-1].weight)
        nn.init.zeros_(self.ada_proj[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada_proj(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class MotionMeanFlowHead(nn.Module):
    """Few-step CFG-capable MeanFlow MLP Head for 7.5 Hz VRM motion latent generation."""

    def __init__(
        self,
        hidden_size: int = 2560,
        audio_latent_dim: int = 64,
        user_audio_latent_dim: int = 64,
        motion_latent_dim: int = 64,
        num_emotions: int = 5,
        act_embed_dim: int = 64,
        mlp_hidden_dim: int = 1024,
        num_layers: int = 4,
        time_embed_dim: int = 128,
        history_ticks: int = 4,
        proprioception_dropout: float = 0.15,
        cfg_dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.motion_latent_dim = motion_latent_dim
        self.user_audio_latent_dim = user_audio_latent_dim
        self.history_ticks = max(1, int(history_ticks))
        self.proprioception_dropout = proprioception_dropout
        self.cfg_dropout = cfg_dropout

        raw_cond_dim = (
            hidden_size
            + audio_latent_dim
            + user_audio_latent_dim
            + num_emotions
            + 2  # valence, arousal
            + act_embed_dim
            + self.history_ticks * motion_latent_dim  # z_{t-K:t-1}
        )
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(raw_cond_dim),
            nn.Linear(raw_cond_dim, mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
        )
        self.t_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.dt_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_fuse = nn.Linear(time_embed_dim * 2, mlp_hidden_dim)

        self.z_in = nn.Linear(motion_latent_dim, mlp_hidden_dim)
        self.blocks = nn.ModuleList(
            [AdaLNResBlock(mlp_hidden_dim, mlp_hidden_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(mlp_hidden_dim)
        self.z_out = nn.Linear(mlp_hidden_dim, motion_latent_dim)

    def build_condition(
        self,
        h_t: torch.Tensor,
        audio_latent_t: torch.Tensor,
        emotion_weights: torch.Tensor,
        valence_arousal: torch.Tensor,
        act_embed: torch.Tensor,
        prev_motion_latent: torch.Tensor | None = None,
        user_audio_latent_t: torch.Tensor | None = None,
        prev_motion_history: torch.Tensor | None = None,
        force_uncond: bool = False,
    ) -> torch.Tensor:
        lead_shape = h_t.shape[:-1]
        device = h_t.device
        dtype = h_t.dtype

        if user_audio_latent_t is None:
            user_audio_latent_t = torch.zeros(
                *lead_shape, self.user_audio_latent_dim, device=device, dtype=dtype
            )

        # Build flattened K-tick motion history `hist_flat` (..., K * D)
        if prev_motion_history is not None:
            hist_flat = prev_motion_history.reshape(*lead_shape, self.history_ticks * self.motion_latent_dim)
        elif prev_motion_latent is not None:
            if self.history_ticks == 1:
                hist_flat = prev_motion_latent
            else:
                pad = torch.zeros(
                    *lead_shape,
                    (self.history_ticks - 1) * self.motion_latent_dim,
                    device=device,
                    dtype=dtype,
                )
                hist_flat = torch.cat((pad, prev_motion_latent), dim=-1)
        else:
            hist_flat = torch.zeros(
                *lead_shape,
                self.history_ticks * self.motion_latent_dim,
                device=device,
                dtype=dtype,
            )

        if self.training and self.proprioception_dropout > 0.0:
            keep_hist = (
                torch.rand(*lead_shape, 1, device=device) >= self.proprioception_dropout
            ).to(dtype)
            hist_flat = hist_flat * keep_hist

        # Semantic + audio streams subject to CFG dropout (history kept for physical continuity!)
        sem_audio = torch.cat(
            (h_t, audio_latent_t, user_audio_latent_t, emotion_weights, valence_arousal, act_embed),
            dim=-1,
        )
        if force_uncond:
            sem_audio = torch.zeros_like(sem_audio)
        elif self.training and self.cfg_dropout > 0.0:
            keep_cfg = (torch.rand(*lead_shape, 1, device=device) >= self.cfg_dropout).to(dtype)
            sem_audio = sem_audio * keep_cfg

        raw = torch.cat((sem_audio, hist_flat), dim=-1)
        return self.cond_proj(raw)

    def predict_average_velocity(
        self,
        z_t: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predict MeanFlow average velocity `u(z_t, r, t | cond)` over interval `[r, t]`."""
        t_feat = self.time_fuse(torch.cat((self.t_embed(t), self.dt_embed(t - r)), dim=-1))
        fused_cond = cond + t_feat

        x = self.z_in(z_t)
        for blk in self.blocks:
            x = blk(x, fused_cond)
        return self.z_out(self.final_norm(x))

    def compute_meanflow_loss(
        self,
        target_z1: torch.Tensor,
        cond: torch.Tensor,
        flow_ratio: float = 0.75,
        fd_eps: float = 5e-3,
        vel_loss_weight: float = 0.25,
    ) -> torch.Tensor:
        """MeanFlow objective (Geng et al., 2025) + latent temporal velocity smoothness loss.

        Convention (`t = 0` data `x = target_z1`, `t = 1` Gaussian noise `eps`):
        - Interpolant: `z_t = (1 - t) * x + t * eps`, instantaneous velocity `v = eps - x`.
        - MeanFlow identity: `u(z_t, r, t) = v - (t - r) * d/dt u(z_t, r, t)`.
        - Optional temporal velocity loss aligns implied `z0_hat = z_t - t * u_pred` frame deltas
          with ground-truth latent deltas (weighted toward low-noise `t` pairs for stability).
        """
        lead_shape = target_z1.shape[:-1]
        device = target_z1.device
        dtype = target_z1.dtype

        eps = torch.randn_like(target_z1)
        v = eps - target_z1

        # Sample (r, t) with 0 <= r <= t <= 1; `flow_ratio` fraction has r == t (standard FM anchor)
        u1 = torch.rand(lead_shape, device=device, dtype=dtype)
        u2 = torch.rand(lead_shape, device=device, dtype=dtype)
        t = torch.maximum(u1, u2)
        r = torch.minimum(u1, u2)
        is_fm = torch.rand(lead_shape, device=device) < flow_ratio
        r = torch.where(is_fm, t, r)

        t_exp = t.unsqueeze(-1)
        z_t = (1.0 - t_exp) * target_z1 + t_exp * eps

        u_pred = self.predict_average_velocity(z_t, r, t, cond)

        # Boundary-safe central finite difference d/dt u(z_t, r, t) along (v, dr=0, dt=1)
        with torch.no_grad():
            t_hi = (t + fd_eps).clamp(max=1.0)
            t_lo = (t - fd_eps).clamp(min=0.0)
            dt_span = (t_hi - t_lo).clamp(min=fd_eps)
            z_hi = z_t + (t_hi - t).unsqueeze(-1) * v
            z_lo = z_t + (t_lo - t).unsqueeze(-1) * v
            u_hi = self.predict_average_velocity(z_hi, r, t_hi, cond)
            u_lo = self.predict_average_velocity(z_lo, r, t_lo, cond)
            du_dt = ((u_hi - u_lo) / dt_span.unsqueeze(-1)).clamp(-10.0, 10.0)
            u_target = v - (t - r).unsqueeze(-1) * du_dt

        mf_loss = F.smooth_l1_loss(u_pred.contiguous(), u_target.detach().contiguous())

        if vel_loss_weight > 0.0 and target_z1.ndim == 3 and target_z1.shape[1] >= 2:
            # Implied clean latent estimate `z0_hat` weighted toward lower-noise adjacent pairs
            z0_hat = z_t - t_exp * u_pred
            pred_dz = (z0_hat[:, 1:] - z0_hat[:, :-1]).contiguous()
            tgt_dz = (target_z1[:, 1:] - target_z1[:, :-1]).contiguous()
            pair_w = ((1.0 - t[:, 1:]) * (1.0 - t[:, :-1])).clamp(min=0.1).unsqueeze(-1)
            vel_loss = (F.smooth_l1_loss(pred_dz, tgt_dz, reduction="none") * pair_w).mean()
            return mf_loss + vel_loss_weight * vel_loss

        return mf_loss

    @torch.no_grad()
    def sample_one_step(
        self,
        cond: torch.Tensor,
        noise_scale: float = 0.45,
        generator: torch.Generator | None = None,
        steps: int = 2,
        uncond: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """MeanFlow sampling from noise (`t = 1`) to data (`t = 0`) with optional CFG."""
        lead_shape = cond.shape[:-1]
        if noise_scale > 0.0:
            z = (
                torch.randn(
                    *lead_shape,
                    self.motion_latent_dim,
                    device=cond.device,
                    dtype=cond.dtype,
                    generator=generator,
                )
                * noise_scale
            )
        else:
            z = torch.zeros(
                *lead_shape, self.motion_latent_dim, device=cond.device, dtype=cond.dtype
            )

        num_steps = max(1, int(steps))
        use_cfg = uncond is not None and abs(guidance_scale - 1.0) > 1e-4
        can_batch_cfg = use_cfg and cond.ndim >= 2
        cond_cat = torch.cat((cond, uncond), dim=0) if (can_batch_cfg and uncond is not None) else None
        for i in range(num_steps):
            t_val = 1.0 - i / num_steps
            r_val = 1.0 - (i + 1) / num_steps
            t = torch.full(lead_shape, t_val, device=cond.device, dtype=cond.dtype)
            r = torch.full(lead_shape, r_val, device=cond.device, dtype=cond.dtype)
            if can_batch_cfg and cond_cat is not None:
                z_cat = torch.cat((z, z), dim=0)
                r_cat = torch.cat((r, r), dim=0)
                t_cat = torch.cat((t, t), dim=0)
                u_both = self.predict_average_velocity(z_cat, r_cat, t_cat, cond_cat)
                u_cond, u_uncond = u_both.chunk(2, dim=0)
                u = u_uncond + guidance_scale * (u_cond - u_uncond)
            elif use_cfg:
                assert uncond is not None
                u_cond = self.predict_average_velocity(z, r, t, cond)
                u_uncond = self.predict_average_velocity(z, r, t, uncond)
                u = u_uncond + guidance_scale * (u_cond - u_uncond)
            else:
                u = self.predict_average_velocity(z, r, t, cond)
            z = z - (t_val - r_val) * u
        return z
