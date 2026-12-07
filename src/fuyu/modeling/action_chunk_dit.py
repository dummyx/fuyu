"""Phase 3: Receding-Horizon Action-Chunk MeanFlow DiT (`H=12` ticks = `1.6 s`, `80-D` latent).

Key v2 design properties:
- Predicts a full `H=12` tick (`1.6 s`) body+face latent chunk `z_{t:t+12} ∈ R^{12 × 80}` in 2–4
  MeanFlow steps; at runtime executes tick 0 immediately for 133 ms barge-in latency.
- Separate semantic, audio, and proprioception history encoders with independent modality dropout
  (`drop_audio=0.40`, `drop_history=0.50`, `drop_semantic=0.15`) + explicit `has_audio_mask`
  handling for audio-less Motion-X++ clips.
- Disentangled dual-CFG at inference (`s_sem` semantic guidance vs `s_aud` audio-prosody guidance).
- Train-only `MotionTextContrastiveHead` (InfoNCE) aligning pooled motion chunks to frozen Haru-4B
  `caption_emb` for native open-vocabulary semantic grounding & objective R@3 retrieval evaluation.
- `MotionStreamProjector`: zero-initialized 4th input stream (`80 -> 2560`) mirroring Haru's
  `AudioProjector` for Phase 4 native LLM embodiment.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fuyu.modeling.motion_meanflow import SinusoidalTimeEmbedding


class MotionStreamProjector(nn.Module):
    """Native 4th-stream projector (`z_body_face -> Haru LM 2560-D`) with zero-init `fc2`,
    learnable scalar `tanh(gate)`, and strict L2 norm cap (`<= max_output_norm`).

    Guarantees output is identically zero at step 0 and physically bounded at all steps so
    the motion stream can never overwhelm `Haru-4B`'s token/audio embeddings.
    """

    def __init__(
        self,
        latent_dim: int = 80,
        hidden_size: int = 2560,
        eps: float = 1e-6,
        max_output_norm: float = 4.0,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.max_output_norm = float(max_output_norm)
        self.fc1 = nn.Linear(latent_dim, hidden_size)
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, z_prev: torch.Tensor) -> torch.Tensor:
        raw = self.fc2(self.norm(self.fc1(z_prev)))
        if self.max_output_norm > 0.0:
            raw_f = raw.float()
            nrm = torch.linalg.norm(raw_f, dim=-1, keepdim=True).clamp(min=1e-6)
            scale = (self.max_output_norm / nrm).clamp(max=1.0)
            raw = (raw_f * scale).to(raw.dtype)
        return raw * torch.tanh(self.gate).to(raw.dtype)


class MotionTextContrastiveHead(nn.Module):
    """Symmetric InfoNCE head aligning `H`-tick motion chunks `(B, H, 80)` with `caption_emb (B, 2560)`."""

    def __init__(
        self,
        hidden_size: int = 2560,
        latent_dim: int = 80,
        proj_dim: int = 256,
    ) -> None:
        super().__init__()
        self.proj_dim = proj_dim
        # Pool mean + std + first-to-last delta + mean absolute velocity -> 4 * latent_dim
        self.motion_proj = nn.Sequential(
            nn.LayerNorm(latent_dim * 4),
            nn.Linear(latent_dim * 4, 512),
            nn.SiLU(),
            nn.Linear(512, proj_dim),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 512),
            nn.SiLU(),
            nn.Linear(512, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_motion(self, z_chunk: torch.Tensor) -> torch.Tensor:
        z = z_chunk.float()
        z_mean = z.mean(dim=1)
        z_std = z.std(dim=1, unbiased=False) if z.shape[1] > 1 else torch.zeros_like(z_mean)
        z_delta = z[:, -1] - z[:, 0]
        z_vel = (
            (z[:, 1:] - z[:, :-1]).abs().mean(dim=1)
            if z.shape[1] > 1
            else torch.zeros_like(z_mean)
        )
        feat = torch.cat((z_mean, z_std, z_delta, z_vel), dim=-1)
        return F.normalize(self.motion_proj(feat), dim=-1)

    def encode_text(self, caption_emb: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text_proj(caption_emb.float()), dim=-1)

    def forward(
        self,
        z_chunk: torch.Tensor,
        caption_emb: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_mask is not None:
            idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            if idx.numel() < 2:
                return torch.zeros((), device=z_chunk.device, dtype=torch.float32)
            z_chunk = z_chunk[idx]
            caption_emb = caption_emb[idx]
        if z_chunk.shape[0] < 2:
            return torch.zeros((), device=z_chunk.device, dtype=torch.float32)

        m_emb = self.encode_motion(z_chunk)
        t_emb = self.encode_text(caption_emb)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (m_emb @ t_emb.T)
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    @torch.no_grad()
    def retrieval_recall_at_k(
        self,
        motion_chunks: torch.Tensor,
        caption_embs: torch.Tensor,
        ks: tuple[int, ...] = (1, 3, 5),
        pool_size: int = 32,
    ) -> dict[str, float]:
        """Compute average text-to-motion `R@k` across disjoint `pool_size`-way batches."""
        n = int(motion_chunks.shape[0])
        if n < 2:
            return {f"r_at_{k}": 0.0 for k in ks}
        m_all = self.encode_motion(motion_chunks)
        t_all = self.encode_text(caption_embs)
        eff_pool = min(pool_size, n)
        n_groups = max(1, n // eff_pool)
        hits = {k: 0.0 for k in ks}
        total = 0
        for g in range(n_groups):
            lo = g * eff_pool
            hi = lo + eff_pool
            sim = t_all[lo:hi] @ m_all[lo:hi].T  # (P, P)
            ranks = torch.argsort(sim, dim=-1, descending=True)
            targets = torch.arange(eff_pool, device=sim.device).unsqueeze(-1)
            for k in ks:
                kk = min(k, eff_pool)
                hits[k] += float((ranks[:, :kk] == targets).any(dim=-1).float().sum().item())
            total += eff_pool
        return {f"r_at_{k}": hits[k] / max(total, 1) for k in ks}


class DiTAdaLNBlock(nn.Module):
    """AdaLN-Zero Transformer block using PyTorch SDPA (FlashAttention/cuDNN on CUDA)."""

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        if self.head_dim * num_heads != d_model:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_dim, d_model),
        )

        self.ada_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 6),
        )
        nn.init.zeros_(self.ada_proj[-1].weight)
        nn.init.zeros_(self.ada_proj[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), cond: (B, D)
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_proj(cond).unsqueeze(1).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1) + shift1
        bsz, seq_len, _ = h.shape
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + gate1 * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.mlp(h2)
        return x


class ActionChunkMeanFlowDiT(nn.Module):
    """Receding-horizon Action-Chunk MeanFlow DiT (`H=12` ticks = `1.6 s`, `80-D` body+face)."""

    def __init__(
        self,
        hidden_size: int = 2560,
        audio_latent_dim: int = 64,
        latent_dim: int = 80,
        body_latent_dim: int = 64,
        num_emotions: int = 5,
        act_embed_dim: int = 64,
        chunk_horizon: int = 12,
        history_ticks: int = 6,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        time_embed_dim: int = 128,
        drop_audio: float = 0.35,
        drop_history: float = 0.45,
        drop_semantic: float = 0.15,
        cond_mode: str = "factored",
        drop_h: float = 0.25,
        drop_act: float = 0.15,
        drop_emo: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.audio_latent_dim = audio_latent_dim
        self.latent_dim = latent_dim
        self.body_latent_dim = body_latent_dim
        self.chunk_horizon = chunk_horizon
        self.history_ticks = history_ticks
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.drop_audio = drop_audio
        self.drop_history = drop_history
        self.drop_semantic = drop_semantic
        self.cond_mode = cond_mode
        self.drop_h = drop_h
        self.drop_act = drop_act
        self.drop_emo = drop_emo

        if cond_mode == "factored":
            # Separately LayerNorm-normalized conditioning pathways so 2560-D h_t (norm ~174)
            # never drowns out act_embed (64-D) or emotion/VA (7-D)
            self.h_enc = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.null_h = nn.Parameter(torch.zeros(1, d_model))

            self.act_enc = nn.Sequential(
                nn.LayerNorm(act_embed_dim),
                nn.Linear(act_embed_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.null_act = nn.Parameter(torch.zeros(1, d_model))
            self.act_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

            self.emo_enc = nn.Sequential(
                nn.LayerNorm(num_emotions + 2),
                nn.Linear(num_emotions + 2, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.null_emo = nn.Parameter(torch.zeros(1, d_model))
        else:
            sem_in_dim = hidden_size + num_emotions + 2 + act_embed_dim
            self.sem_enc = nn.Sequential(
                nn.LayerNorm(sem_in_dim),
                nn.Linear(sem_in_dim, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.null_sem = nn.Parameter(torch.zeros(1, d_model))

        aud_in_dim = audio_latent_dim * 2
        self.aud_enc = nn.Sequential(
            nn.LayerNorm(aud_in_dim),
            nn.Linear(aud_in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.null_aud = nn.Parameter(torch.zeros(1, d_model))

        self.hist_in = nn.Linear(latent_dim, d_model)
        self.null_hist = nn.Parameter(torch.zeros(1, history_ticks, d_model))
        self.hist_pos = nn.Parameter(torch.randn(1, history_ticks, d_model) * 0.02)

        self.chunk_in = nn.Linear(latent_dim, d_model)
        self.chunk_pos = nn.Parameter(torch.randn(1, chunk_horizon, d_model) * 0.02)

        self.t_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.dt_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_fuse = nn.Linear(time_embed_dim * 2, d_model)

        self.blocks = nn.ModuleList(
            [DiTAdaLNBlock(d_model, num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.out_proj = nn.Linear(d_model, latent_dim)

    def config_dict(self) -> dict:
        return {
            "hidden_size": self.hidden_size,
            "audio_latent_dim": self.audio_latent_dim,
            "latent_dim": self.latent_dim,
            "body_latent_dim": self.body_latent_dim,
            "chunk_horizon": self.chunk_horizon,
            "history_ticks": self.history_ticks,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "drop_audio": self.drop_audio,
            "drop_history": self.drop_history,
            "drop_semantic": self.drop_semantic,
            "cond_mode": self.cond_mode,
        }

    def encode_conditions(
        self,
        h_t: torch.Tensor,
        audio_latent_t: torch.Tensor | None,
        user_audio_latent_t: torch.Tensor | None,
        emotion_weights: torch.Tensor,
        valence_arousal: torch.Tensor,
        act_embed: torch.Tensor,
        z_history: torch.Tensor | None,
        has_audio_mask: torch.Tensor | None = None,
        force_drop_semantic: bool = False,
        force_drop_audio: bool = False,
        force_drop_history: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(global_cond (B, D), hist_tokens (B, K, D))` with independent modality dropout."""
        bsz = h_t.shape[0]
        device = h_t.device
        dtype = h_t.dtype

        # 1. Semantic stream (factored separately-normalized pathways vs legacy concat)
        if self.cond_mode == "factored":
            c_h = self.h_enc(h_t)
            c_act = self.act_enc(act_embed.to(dtype))
            c_emo = self.emo_enc(torch.cat((emotion_weights, valence_arousal), dim=-1).to(dtype))
            nh = self.null_h.to(dtype).expand(bsz, -1)
            na = self.null_act.to(dtype).expand(bsz, -1)
            ne = self.null_emo.to(dtype).expand(bsz, -1)
            if force_drop_semantic:
                c_h, c_act, c_emo = nh, na, ne
            elif self.training:
                joint_drop = torch.rand(bsz, 1, device=device) < 0.10
                dh = joint_drop | (torch.rand(bsz, 1, device=device) < self.drop_h)
                da = joint_drop | (torch.rand(bsz, 1, device=device) < self.drop_act)
                de = joint_drop | (torch.rand(bsz, 1, device=device) < self.drop_emo)
                c_h = torch.where(dh, nh, c_h)
                c_act = torch.where(da, na, c_act)
                c_emo = torch.where(de, ne, c_emo)
            c_sem = c_h + self.act_scale.to(dtype) * c_act + c_emo
        else:
            sem_raw = torch.cat((h_t, emotion_weights, valence_arousal, act_embed), dim=-1)
            c_sem = self.sem_enc(sem_raw)
            if force_drop_semantic:
                c_sem = self.null_sem.to(dtype).expand(bsz, -1)
            elif self.training and self.drop_semantic > 0.0:
                drop = torch.rand(bsz, 1, device=device) < self.drop_semantic
                c_sem = torch.where(drop, self.null_sem.to(dtype).expand(bsz, -1), c_sem)

        # 2. Audio stream (always masked out when has_audio_mask is False)
        if audio_latent_t is None:
            audio_latent_t = torch.zeros(bsz, self.audio_latent_dim, device=device, dtype=dtype)
        if user_audio_latent_t is None:
            user_audio_latent_t = torch.zeros(bsz, self.audio_latent_dim, device=device, dtype=dtype)
        c_aud = self.aud_enc(torch.cat((audio_latent_t, user_audio_latent_t), dim=-1))
        null_a = self.null_aud.to(dtype).expand(bsz, -1)
        if force_drop_audio:
            c_aud = null_a
        else:
            drop_a = torch.zeros(bsz, 1, device=device, dtype=torch.bool)
            if has_audio_mask is not None:
                drop_a = drop_a | (~has_audio_mask.view(bsz, 1).bool())
            if self.training and self.drop_audio > 0.0:
                drop_a = drop_a | (torch.rand(bsz, 1, device=device) < self.drop_audio)
            c_aud = torch.where(drop_a, null_a, c_aud)

        # 3. Proprioception history tokens
        null_h = self.null_hist.to(dtype).expand(bsz, -1, -1)
        if z_history is None or force_drop_history:
            hist_tok = null_h
        else:
            hist_tok = self.hist_in(z_history.to(dtype)) + self.hist_pos.to(dtype)
            if self.training and self.drop_history > 0.0:
                drop_h = (torch.rand(bsz, 1, 1, device=device) < self.drop_history)
                hist_tok = torch.where(drop_h, null_h, hist_tok)

        return c_sem + c_aud, hist_tok

    def predict_average_velocity(
        self,
        z_chunk_noisy: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        global_cond: torch.Tensor,
        hist_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Predict MeanFlow average velocity `u(z_t, r, t | cond)` of shape `(B, H, 80)`."""
        t_feat = self.time_fuse(
            torch.cat((self.t_embed(t), self.dt_embed(t - r)), dim=-1)
        ).to(global_cond.dtype)
        cond = global_cond + t_feat

        chunk_tok = self.chunk_in(z_chunk_noisy.to(global_cond.dtype)) + self.chunk_pos.to(global_cond.dtype)
        x = torch.cat((hist_tokens.to(global_cond.dtype), chunk_tok), dim=1)  # (B, K+H, D)
        for blk in self.blocks:
            x = blk(x, cond)

        out_tok = x[:, self.history_ticks :, :]
        shift, scale = self.final_ada(cond).unsqueeze(1).chunk(2, dim=-1)
        out_tok = self.final_norm(out_tok) * (1.0 + scale) + shift
        return self.out_proj(out_tok)

    def compute_chunk_meanflow_loss(
        self,
        target_chunk: torch.Tensor,
        global_cond: torch.Tensor,
        hist_tokens: torch.Tensor,
        z_hist_last: torch.Tensor | None = None,
        has_face_mask: torch.Tensor | None = None,
        flow_ratio: float = 0.75,
        fd_eps: float = 5e-3,
        vel_loss_weight: float = 0.25,
        seam_loss_weight: float = 0.20,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """MeanFlow chunk loss + intra-chunk velocity & history-seam continuity.

        Returns `(total_loss, z0_hat, t)` where `z0_hat` is `(B, H, 80)` implied clean chunk.
        """
        bsz, horizon, dim = target_chunk.shape
        device = target_chunk.device

        # Sample flow times & interpolants in fp32 for numerical accuracy
        tgt_f32 = target_chunk.float()
        eps = torch.randn_like(tgt_f32)
        v = eps - tgt_f32

        u1 = torch.rand((bsz,), device=device, dtype=torch.float32)
        u2 = torch.rand((bsz,), device=device, dtype=torch.float32)
        t = torch.maximum(u1, u2)
        r = torch.minimum(u1, u2)
        is_fm = torch.rand((bsz,), device=device) < flow_ratio
        r = torch.where(is_fm, t, r)

        t_exp = t.view(bsz, 1, 1)
        z_t = (1.0 - t_exp) * tgt_f32 + t_exp * eps

        u_pred = self.predict_average_velocity(z_t, r, t, global_cond, hist_tokens).float()

        with torch.no_grad():
            t_hi = (t + fd_eps).clamp(max=1.0)
            t_lo = (t - fd_eps).clamp(min=0.0)
            dt_span = (t_hi - t_lo).clamp(min=fd_eps)
            z_hi = z_t + (t_hi - t).view(bsz, 1, 1) * v
            z_lo = z_t + (t_lo - t).view(bsz, 1, 1) * v
            u_hi = self.predict_average_velocity(z_hi, r, t_hi, global_cond, hist_tokens).float()
            u_lo = self.predict_average_velocity(z_lo, r, t_lo, global_cond, hist_tokens).float()
            du_dt = ((u_hi - u_lo) / dt_span.view(bsz, 1, 1)).clamp(-10.0, 10.0)
            u_target = v - (t - r).view(bsz, 1, 1) * du_dt

        # Per-channel mask: body 0:64 always active, face 64:80 masked by has_face_mask
        ch_mask = torch.ones((bsz, horizon, dim), device=device, dtype=torch.float32)
        if has_face_mask is not None and dim > self.body_latent_dim:
            fm = has_face_mask.float()
            if fm.ndim == 1:
                fm = fm.view(bsz, 1, 1)
            else:
                fm = fm[:, :horizon].unsqueeze(-1)
            ch_mask[:, :, self.body_latent_dim :] = fm

        # Upweight near-horizon ticks 0..3 (1.3x) for crisp immediate execution
        hw = torch.ones((1, horizon, 1), device=device, dtype=torch.float32)
        hw[:, : min(4, horizon), :] = 1.3
        hw = hw / hw.mean()

        err = F.smooth_l1_loss(u_pred.contiguous(), u_target.detach().contiguous(), reduction="none")
        mf_loss = (err * ch_mask * hw).sum() / (ch_mask * hw).sum().clamp(min=1.0)

        z0_hat = z_t - t_exp * u_pred
        total = mf_loss

        low_noise_w = (1.0 - t).clamp(min=0.1).view(bsz, 1, 1)
        if vel_loss_weight > 0.0 and horizon >= 2:
            pred_dz = z0_hat[:, 1:] - z0_hat[:, :-1]
            tgt_dz = tgt_f32[:, 1:] - tgt_f32[:, :-1]
            m_v = ch_mask[:, 1:] * ch_mask[:, :-1]
            vel_loss = (
                F.smooth_l1_loss(pred_dz, tgt_dz, reduction="none") * m_v * low_noise_w
            ).sum() / m_v.sum().clamp(min=1.0)
            total = total + vel_loss_weight * vel_loss

        if seam_loss_weight > 0.0 and z_hist_last is not None:
            pred_seam = z0_hat[:, 0] - z_hist_last.float()
            tgt_seam = tgt_f32[:, 0] - z_hist_last.float()
            m_s = ch_mask[:, 0]
            seam_loss = (
                F.smooth_l1_loss(pred_seam, tgt_seam, reduction="none") * m_s * low_noise_w[:, 0]
            ).sum() / m_s.sum().clamp(min=1.0)
            total = total + seam_loss_weight * seam_loss

        return total, z0_hat, t

    @torch.no_grad()
    def sample_chunk(
        self,
        h_t: torch.Tensor,
        audio_latent_t: torch.Tensor | None,
        user_audio_latent_t: torch.Tensor | None,
        emotion_weights: torch.Tensor,
        valence_arousal: torch.Tensor,
        act_embed: torch.Tensor,
        z_history: torch.Tensor | None,
        steps: int = 4,
        cfg_sem: float = 1.75,
        cfg_aud: float = 1.25,
        noise_scale: float = 0.65,
        has_audio: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Disentangled Dual-CFG MeanFlow sampling -> `(B, H, 80)` clean latent chunk."""
        bsz = h_t.shape[0]
        device = h_t.device
        dtype = h_t.dtype

        if noise_scale > 0.0:
            z = (
                torch.randn(
                    bsz,
                    self.chunk_horizon,
                    self.latent_dim,
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
                * noise_scale
            )
        else:
            z = torch.zeros(bsz, self.chunk_horizon, self.latent_dim, device=device, dtype=torch.float32)

        has_a_mask = torch.full((bsz,), bool(has_audio), device=device, dtype=torch.bool)
        c_uncond, h_tok = self.encode_conditions(
            h_t, audio_latent_t, user_audio_latent_t, emotion_weights, valence_arousal, act_embed,
            z_history, has_audio_mask=has_a_mask, force_drop_semantic=True, force_drop_audio=True,
        )
        c_sem, _ = self.encode_conditions(
            h_t, audio_latent_t, user_audio_latent_t, emotion_weights, valence_arousal, act_embed,
            z_history, has_audio_mask=has_a_mask, force_drop_semantic=False, force_drop_audio=True,
        )
        use_aud_cfg = has_audio and abs(cfg_aud) > 1e-4
        if use_aud_cfg:
            c_full, _ = self.encode_conditions(
                h_t, audio_latent_t, user_audio_latent_t, emotion_weights, valence_arousal, act_embed,
                z_history, has_audio_mask=has_a_mask, force_drop_semantic=False, force_drop_audio=False,
            )
            cond_cat = torch.cat((c_uncond, c_sem, c_full), dim=0)
            hist_cat = torch.cat((h_tok, h_tok, h_tok), dim=0)
            n_ways = 3
        else:
            cond_cat = torch.cat((c_uncond, c_sem), dim=0)
            hist_cat = torch.cat((h_tok, h_tok), dim=0)
            n_ways = 2

        num_steps = max(1, int(steps))
        for i in range(num_steps):
            t_val = 1.0 - i / num_steps
            r_val = 1.0 - (i + 1) / num_steps
            t_arr = torch.full((bsz * n_ways,), t_val, device=device, dtype=torch.float32)
            r_arr = torch.full((bsz * n_ways,), r_val, device=device, dtype=torch.float32)
            z_cat = z.repeat(n_ways, 1, 1)
            u_all = self.predict_average_velocity(z_cat, r_arr, t_arr, cond_cat, hist_cat).float()
            if n_ways == 3:
                u_u, u_s, u_f = u_all.chunk(3, dim=0)
                u = u_u + cfg_sem * (u_s - u_u) + cfg_aud * (u_f - u_s)
            else:
                u_u, u_s = u_all.chunk(2, dim=0)
                u = u_u + cfg_sem * (u_s - u_u)
            z = z - (t_val - r_val) * u

        return z.to(dtype)
