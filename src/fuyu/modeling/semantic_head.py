"""Layer 1: Causal Temporal Semantic Emotion & Communicative Act Head at 7.5 Hz on Haru's `h_t`."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from fuyu.vrm.spec import ACT_TAGS, EMOTION_PRESETS


@dataclass
class SemanticOutput:
    """Outputs from `SemanticActingHead` at 7.5 Hz."""

    emotion_weights: torch.Tensor  # (..., 5) in [0, 1] for EMOTION_PRESETS
    valence_arousal: torch.Tensor  # (..., 2) in [-1, 1]
    act_logits: torch.Tensor  # (..., num_acts)
    act_embed: torch.Tensor  # (..., act_embed_dim) soft/hard semantic conditioning for Motion head
    look_at_deg: torch.Tensor  # (..., 2) [yaw_deg, pitch_deg]
    blink_prob: torch.Tensor  # (..., 1) in [0, 1]
    hidden_state: torch.Tensor | None = None  # (1, B, head_hidden_dim) causal GRU state


class SemanticActingHead(nn.Module):
    """Predicts semantically grounded VRM emotions, communicative acts, gaze, and blinks from `h_t`.

    Integrates phrase-level context strictly causally via a residual `nn.GRU` so both
    batched sequence training `(B, T, H)` and single-step streaming `(B, H)` with `hx`
    produce identical temporal representations.
    """

    def __init__(
        self,
        hidden_size: int = 2560,
        head_hidden_dim: int = 512,
        act_embed_dim: int = 64,
        num_emotions: int = len(EMOTION_PRESETS),
        num_acts: int = len(ACT_TAGS),
        dropout: float = 0.1,
        max_yaw_deg: float = 30.0,
        max_pitch_deg: float = 20.0,
    ) -> None:
        super().__init__()
        self.head_hidden_dim = head_hidden_dim
        self.num_emotions = num_emotions
        self.num_acts = num_acts
        self.act_embed_dim = act_embed_dim
        self.max_yaw_deg = max_yaw_deg
        self.max_pitch_deg = max_pitch_deg

        self.trunk = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, head_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, head_hidden_dim),
            nn.SiLU(),
        )
        self.temporal_gru = nn.GRU(
            head_hidden_dim, head_hidden_dim, num_layers=1, batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(head_hidden_dim)

        self.emotion_proj = nn.Linear(head_hidden_dim, num_emotions)
        self.va_proj = nn.Linear(head_hidden_dim, 2)
        self.act_proj = nn.Linear(head_hidden_dim, num_acts)
        self.gaze_proj = nn.Linear(head_hidden_dim, 2)
        self.blink_proj = nn.Linear(head_hidden_dim, 1)

        self.act_embedding_table = nn.Parameter(torch.randn(num_acts, act_embed_dim) * 0.02)

    def forward(
        self,
        h_t: torch.Tensor,
        hx: torch.Tensor | None = None,
    ) -> SemanticOutput:
        squeeze_time = h_t.ndim == 2
        feat = self.trunk(h_t)
        if squeeze_time:
            feat = feat.unsqueeze(1)  # (B, 1, D)

        gru_in = feat.contiguous()
        hx_in = hx.contiguous() if hx is not None else None
        gru_out, next_hx = self.temporal_gru(gru_in, hx_in)
        feat = self.temporal_norm(feat + 0.5 * gru_out)

        if squeeze_time:
            feat = feat.squeeze(1)

        emotion_weights = torch.sigmoid(self.emotion_proj(feat))
        valence_arousal = torch.tanh(self.va_proj(feat))
        act_logits = self.act_proj(feat)
        act_probs = F.softmax(act_logits, dim=-1)
        act_embed = torch.matmul(act_probs, self.act_embedding_table)

        gaze_raw = torch.tanh(self.gaze_proj(feat))
        yaw = gaze_raw[..., 0:1] * self.max_yaw_deg
        pitch = gaze_raw[..., 1:2] * self.max_pitch_deg
        look_at_deg = torch.cat((yaw, pitch), dim=-1)

        blink_prob = torch.sigmoid(self.blink_proj(feat))
        return SemanticOutput(
            emotion_weights=emotion_weights,
            valence_arousal=valence_arousal,
            act_logits=act_logits,
            act_embed=act_embed,
            look_at_deg=look_at_deg,
            blink_prob=blink_prob,
            hidden_state=next_hx,
        )


class SemanticActingLoss(nn.Module):
    """Multi-task focal + salience-weighted supervision loss for Stage 1 `SemanticActingHead`."""

    def __init__(
        self,
        w_emotion: float = 1.0,
        w_va: float = 0.5,
        w_act: float = 1.0,
        w_gaze: float = 0.5,
        w_blink: float = 0.25,
        act_class_weights: torch.Tensor | None = None,
        focal_gamma: float = 1.5,
        emotion_salience_boost: float = 2.0,
    ) -> None:
        super().__init__()
        self.w_emotion = w_emotion
        self.w_va = w_va
        self.w_act = w_act
        self.w_gaze = w_gaze
        self.w_blink = w_blink
        self.focal_gamma = focal_gamma
        self.emotion_salience_boost = emotion_salience_boost
        if act_class_weights is not None:
            self.register_buffer("act_class_weights", act_class_weights.float())
        else:
            self.act_class_weights: torch.Tensor | None = None

    def forward(
        self,
        pred: SemanticOutput,
        target_emotion: torch.Tensor,
        target_va: torch.Tensor,
        target_act_idx: torch.Tensor,
        target_look_at_deg: torch.Tensor | None = None,
        target_blink: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Boost active non-neutral emotion frames (happy, angry, sad, surprised) so rare peaks stay sharp
        salience = 1.0 + self.emotion_salience_boost * target_emotion[..., [0, 1, 2, 4]].max(
            dim=-1, keepdim=True
        ).values
        loss_emotion = (
            F.smooth_l1_loss(
                pred.emotion_weights.contiguous(),
                target_emotion.contiguous(),
                reduction="none",
            )
            * salience
        ).mean()

        loss_va = F.smooth_l1_loss(pred.valence_arousal.contiguous(), target_va.contiguous())

        logits_flat = pred.act_logits.reshape(-1, pred.act_logits.shape[-1])
        targets_flat = target_act_idx.reshape(-1)
        ce_per = F.cross_entropy(
            logits_flat,
            targets_flat,
            weight=self.act_class_weights,
            label_smoothing=0.05,
            reduction="none",
        )
        if self.focal_gamma > 0.0:
            probs = F.softmax(logits_flat, dim=-1)
            pt = probs.gather(-1, targets_flat.unsqueeze(-1)).squeeze(-1).clamp(1e-5, 1.0)
            loss_act = (((1.0 - pt) ** self.focal_gamma) * ce_per).mean()
        else:
            loss_act = ce_per.mean()

        total = self.w_emotion * loss_emotion + self.w_va * loss_va + self.w_act * loss_act
        losses: dict[str, torch.Tensor] = {
            "semantic_emotion": loss_emotion,
            "semantic_va": loss_va,
            "semantic_act": loss_act,
        }

        if target_look_at_deg is not None:
            loss_gaze = F.smooth_l1_loss(
                (pred.look_at_deg / 30.0).contiguous(),
                (target_look_at_deg / 30.0).contiguous(),
            )
            total = total + self.w_gaze * loss_gaze
            losses["semantic_gaze"] = loss_gaze

        if target_blink is not None:
            loss_blink = F.binary_cross_entropy(
                pred.blink_prob.clamp(1e-5, 1.0 - 1e-5),
                target_blink.clamp(0.0, 1.0),
            )
            total = total + self.w_blink * loss_blink
            losses["semantic_blink"] = loss_blink

        losses["semantic_total"] = total
        return losses
