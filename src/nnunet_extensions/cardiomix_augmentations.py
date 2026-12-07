"""Augmentation físico de Ressonância Magnética Cardíaca (CardioMix, MICCAI 2026).

Camada complementar em PyTorch puro aplicada sobre batches 2D `(B, C, H, W)` ou 3D
`(B, C, D, H, W)` durante `train_step`, somando-se às deformações elásticas, rotações,
escalas, Gaussian blur, simulação de baixa resolução e gama nativas da `nnU-Net v2`:
  1. Ruído Riciano (*Rician noise* — ruído físico de magnitude em RM).
  2. Simulação de *bias-field* suave de baixa frequência (variação de bobinas RF).
  3. *Cardiac motion blur* direcional no plano XY (artefatos de movimento cardíaco).
  4. *Structured region dropout* (oclusão retangular aleatória de pequenos blocos).
  5. *Random intensity clipping* (saturação de extremos de contraste entre scanners).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class CardioMixAugmentConfig:
    """Probabilidades e intensidades dos artefatos físicos de RM cardíaca."""

    p_bias_field: float = 0.35
    bias_strength_range: tuple[float, float] = (0.10, 0.35)
    p_rician_noise: float = 0.30
    rician_sigma_range: tuple[float, float] = (0.03, 0.12)
    p_motion_blur: float = 0.25
    motion_kernel_sizes: tuple[int, ...] = (3, 5, 7)
    p_intensity_clip: float = 0.25
    p_structured_dropout: float = 0.20


class CardioMixMRIAugmentor(nn.Module):
    """Aplica artefatos físicos realistas de LGE-CMR diretamente em tensores 2D/3D."""

    def __init__(self, config: CardioMixAugmentConfig | None = None) -> None:
        super().__init__()
        self.config = config or CardioMixAugmentConfig()

    def _apply_bias_field(self, sample: torch.Tensor) -> torch.Tensor:
        """Multiplica a imagem por um campo suave polinomial/senoidal de baixa frequência."""
        spatial = sample.shape[1:]
        low_grid = [max(2, min(4, s)) for s in spatial]
        strength = float(
            torch.empty(1).uniform_(self.config.bias_strength_range[0], self.config.bias_strength_range[1]).item()
        )
        ctrl = torch.randn((1, 1, *low_grid), device=sample.device, dtype=sample.dtype)
        mode = "bilinear" if len(spatial) == 2 else "trilinear"
        smooth = F.interpolate(ctrl, size=spatial, mode=mode, align_corners=False).squeeze(0)
        smooth = smooth / (smooth.abs().amax() + 1e-6)
        field = torch.exp(strength * smooth)
        return sample * field

    def _apply_rician_noise(self, sample: torch.Tensor) -> torch.Tensor:
        """Simula ruído Riciano preservando o deslocamento da normalização Z-score."""
        sigma = float(
            torch.empty(1).uniform_(self.config.rician_sigma_range[0], self.config.rician_sigma_range[1]).item()
        )
        min_val = sample.amin()
        shifted = sample - min_val
        n_real = torch.randn_like(shifted) * sigma
        n_imag = torch.randn_like(shifted) * sigma
        noisy = torch.sqrt((shifted + n_real).pow(2) + n_imag.pow(2) + 1e-8)
        return noisy + min_val

    def _apply_cardiac_motion_blur(self, sample: torch.Tensor) -> torch.Tensor:
        """Aplica borrão direcional 1D no plano XY simulando movimento cardíaco/respiratório."""
        idx = int(torch.randint(0, len(self.config.motion_kernel_sizes), (1,)).item())
        ksize = self.config.motion_kernel_sizes[idx]
        angle = float(torch.empty(1).uniform_(0.0, math.pi).item())

        kernel_2d = torch.zeros((ksize, ksize), device=sample.device, dtype=sample.dtype)
        center = ksize // 2
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        for step in range(-center, center + 1):
            rr = int(round(center + step * sin_a))
            cc = int(round(center + step * cos_a))
            if 0 <= rr < ksize and 0 <= cc < ksize:
                kernel_2d[rr, cc] = 1.0
        kernel_2d = kernel_2d / (kernel_2d.sum() + 1e-6)

        channels = sample.shape[0]
        if sample.ndim == 3:
            weight = kernel_2d.view(1, 1, ksize, ksize).repeat(channels, 1, 1, 1)
            return F.conv2d(sample.unsqueeze(0), weight, padding=center, groups=channels).squeeze(0)

        # Para volumes 3D (C, D, H, W), aplica PSF de movimento no plano in-plane (H, W)
        weight_3d = kernel_2d.view(1, 1, 1, ksize, ksize).repeat(channels, 1, 1, 1, 1)
        return F.conv3d(sample.unsqueeze(0), weight_3d, padding=(0, center, center), groups=channels).squeeze(0)

    @staticmethod
    def _apply_intensity_clipping(sample: torch.Tensor) -> torch.Tensor:
        """Corta suavemente percentis extremos de intensidade simulando janelamento de scanner."""
        flat = sample.reshape(-1)
        if flat.numel() < 16:
            return sample
        step = max(1, flat.numel() // 65536)
        sub = flat[::step].float()
        low_q = float(torch.empty(1).uniform_(0.005, 0.03).item())
        high_q = float(torch.empty(1).uniform_(0.97, 0.995).item())
        lo = torch.quantile(sub, low_q).to(sample.dtype)
        hi = torch.quantile(sub, high_q).to(sample.dtype)
        if hi > lo:
            return torch.clamp(sample, min=lo, max=hi)
        return sample

    @staticmethod
    def _apply_structured_dropout(sample: torch.Tensor) -> torch.Tensor:
        """Zera 1 a 2 pequenos blocos contíguos no plano XY simulando artefato de suscetibilidade."""
        out = sample.clone()
        h, w = out.shape[-2], out.shape[-1]
        n_boxes = int(torch.randint(1, 3, (1,)).item())
        fill_val = out.mean()
        for _ in range(n_boxes):
            bh = max(4, int(round(h * float(torch.empty(1).uniform_(0.05, 0.12).item()))))
            bw = max(4, int(round(w * float(torch.empty(1).uniform_(0.05, 0.12).item()))))
            y0 = int(torch.randint(0, max(1, h - bh), (1,)).item())
            x0 = int(torch.randint(0, max(1, w - bw), (1,)).item())
            out[..., y0 : y0 + bh, x0 : x0 + bw] = fill_val
        return out

    @torch.no_grad()
    def forward(self, batch_data: torch.Tensor) -> torch.Tensor:
        """Aplica transformações estocásticas independentemente a cada item do batch."""
        if not self.training:
            return batch_data
        augmented = batch_data.clone()
        bsz = augmented.shape[0]
        for idx in range(bsz):
            sample = augmented[idx]
            if float(torch.rand(1).item()) < self.config.p_bias_field:
                sample = self._apply_bias_field(sample)
            if float(torch.rand(1).item()) < self.config.p_rician_noise:
                sample = self._apply_rician_noise(sample)
            if float(torch.rand(1).item()) < self.config.p_motion_blur:
                sample = self._apply_cardiac_motion_blur(sample)
            if float(torch.rand(1).item()) < self.config.p_intensity_clip:
                sample = self._apply_intensity_clipping(sample)
            if float(torch.rand(1).item()) < self.config.p_structured_dropout:
                sample = self._apply_structured_dropout(sample)
            augmented[idx] = sample
        return augmented
