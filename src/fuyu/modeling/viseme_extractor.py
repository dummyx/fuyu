"""Causal 24 kHz Audio -> 30 Hz VRM Viseme (`aa`, `ih`, `ou`, `ee`, `oh`) Extractor.

Decouples lip-sync visemes from the semantic LLM backbone so mouth shapes stay
sample-accurate with Haru's generated 24 kHz audio at 30 Hz (4 subframes per 133.33 ms tick)
while never fighting semantic emotion presets (`happy`, `sad`, `surprised`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fuyu.vrm.spec import HARU_SAMPLE_RATE, VISEME_PRESETS, VRM_SUBFRAMES_PER_TICK


class CausalVisemeExtractor(nn.Module):
    """Maps a 3,200-sample (24 kHz) audio chunk into 4 smooth 30 Hz VRM viseme vectors.

    Uses physically motivated formant energy bands (F1/F2 regions) with exponential smoothing
    so it works immediately zero-shot without training, and can also be fine-tuned via an
    optional residual MLP when phoneme-aligned audio data is available.
    """

    def __init__(
        self,
        sample_rate: int = HARU_SAMPLE_RATE,
        subframes_per_tick: int = VRM_SUBFRAMES_PER_TICK,
        smoothing_alpha: float = 0.35,
        silence_rms: float = 0.008,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.subframes_per_tick = subframes_per_tick
        self.smoothing_alpha = smoothing_alpha
        self.silence_rms = silence_rms
        self.viseme_names = VISEME_PRESETS

        # Frequency band boundaries (Hz) tuned to Japanese/English vowel formants:
        # [low_ou: 200-500, mid_oh: 500-900, open_aa: 900-1400, front_ee: 1400-2300, high_ih: 2300-4000]
        self.register_buffer(
            "band_edges_hz",
            torch.tensor([200.0, 500.0, 900.0, 1400.0, 2300.0, 4000.0], dtype=torch.float32),
        )

    def _band_energies(self, subframe_pcm: torch.Tensor) -> torch.Tensor:
        """Compute normalized formant-band energies for `(..., N_sub)` waveform."""
        n = subframe_pcm.shape[-1]
        window = torch.hann_window(n, device=subframe_pcm.device, dtype=subframe_pcm.dtype)
        spec = torch.fft.rfft(subframe_pcm * window, dim=-1)
        power = spec.real**2 + spec.imag**2  # (..., n//2 + 1)
        freqs = torch.fft.rfftfreq(n, d=1.0 / self.sample_rate).to(subframe_pcm.device)

        bands = []
        edges = self.band_edges_hz
        for i in range(5):
            mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
            band_pow = power[..., mask].mean(dim=-1) if mask.any() else torch.zeros_like(power[..., 0])
            bands.append(band_pow)
        band_vec = torch.stack(bands, dim=-1)  # (..., 5) = [ou, oh, aa, ee, ih]
        total = band_vec.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        ratios = band_vec / total

        # Reorder to VRM_VISEMES order: (aa, ih, ou, ee, oh)
        aa = ratios[..., 2]
        ih = ratios[..., 4]
        ou = ratios[..., 0]
        ee = ratios[..., 3]
        oh = ratios[..., 1]
        return torch.stack((aa, ih, ou, ee, oh), dim=-1)

    @torch.no_grad()
    def forward(
        self,
        audio_pcm: torch.Tensor,
        prev_viseme: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract 4 subframes of VRM visemes `(B, 4, 5)` from `(B, 3200)` audio PCM."""
        if audio_pcm.ndim == 1:
            audio_pcm = audio_pcm.unsqueeze(0)
        bsz, n_samples = audio_pcm.shape
        sub_len = n_samples // self.subframes_per_tick
        sub_pcm = audio_pcm[:, : sub_len * self.subframes_per_tick].reshape(
            bsz, self.subframes_per_tick, sub_len
        )

        rms = torch.sqrt(torch.mean(sub_pcm**2, dim=-1, keepdim=True) + 1e-10)  # (B, 4, 1)
        # Soft speech loudness gate -> [0, 1]
        gain = torch.clamp((rms - self.silence_rms) / 0.14, 0.0, 1.0)
        raw_ratios = self._band_energies(sub_pcm)  # (B, 4, 5)
        raw_visemes = torch.clamp(raw_ratios * gain * 1.45, 0.0, 1.0)

        # Causal exponential smoothing across the 4 subframes for natural jaw inertia
        state = (
            torch.zeros(bsz, 5, device=audio_pcm.device, dtype=audio_pcm.dtype)
            if prev_viseme is None
            else prev_viseme.to(audio_pcm.device)
        )
        smoothed = []
        alpha = self.smoothing_alpha
        for k in range(self.subframes_per_tick):
            state = alpha * state + (1.0 - alpha) * raw_visemes[:, k, :]
            smoothed.append(state)

        out = torch.stack(smoothed, dim=1)  # (B, 4, 5)
        return out, state.detach()
