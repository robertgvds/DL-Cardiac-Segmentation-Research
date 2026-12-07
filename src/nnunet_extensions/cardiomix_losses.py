"""Função de perda híbrida específica para segmentação cardíaca (CardioMix, MICCAI 2026).

Implementa a equação da Seção 2.4.2 do artigo *CardioMix* (Qayyum et al., 2026):
    L_Hybrid = L_Dice + L_CE + lambda_1 * L_TopK + lambda_2 * L_Boundary
com `lambda_1 = 0.5` e `lambda_2 = 0.3`.

Seguindo exatamente a regra de estabilidade do artigo na *deep supervision*:
  - Resolução máxima (índice 0): aplica `L_Dice + L_CE + 0.5 * L_TopK + 0.3 * L_Boundary`.
  - Resoluções inferiores (índice > 0): aplica apenas `L_Dice + L_CE`.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import nn


class TopKCrossEntropyLoss(nn.Module):
    """Cross-Entropy restrita aos `k_percent`% voxels mais difíceis (hard voxel mining)."""

    def __init__(self, k_percent: float = 10.0, ignore_index: int = -100) -> None:
        super().__init__()
        if not (0.0 < k_percent <= 100.0):
            raise ValueError(f"k_percent deve estar em (0, 100], recebido {k_percent}.")
        self.k_percent = float(k_percent)
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == logits.ndim:
            target = target[:, 0]
        target = target.long()

        per_voxel_ce = F.cross_entropy(logits.float(), target, reduction="none", ignore_index=self.ignore_index)
        if self.ignore_index >= 0:
            valid = per_voxel_ce[target != self.ignore_index]
        else:
            valid = per_voxel_ce.reshape(-1)

        if valid.numel() == 0:
            return logits.sum() * 0.0

        k_count = max(1, int(round(valid.numel() * (self.k_percent / 100.0))))
        if k_count >= valid.numel():
            return valid.mean()
        hardest, _ = torch.topk(valid, k=k_count, sorted=False)
        return hardest.mean()


class SoftBoundaryAwareLoss(nn.Module):
    """Perda diferenciável sensível a contornos 2D/3D baseada em gradiente morfológico.

    Extrai a faixa de borda das estruturas de primeiro plano (`classe > 0`, destacando
    paredes finas do miocárdio e interface da fibrose) via dilatação menos erosão com
    `max_pool` na GPU, minimizando o Dice suave sobre os contornos de cada classe.
    """

    def __init__(self, kernel_size: int = 3, smooth: float = 1e-5, ignore_label: Optional[int] = None) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.smooth = float(smooth)
        self.ignore_label = ignore_label

    def _morphological_boundary(self, tensor: torch.Tensor) -> torch.Tensor:
        """Calcula borda morfológica suave `dilate(x) - erode(x)` em 2D ou 3D."""
        if tensor.ndim == 4:
            dilated = F.max_pool2d(tensor, kernel_size=self.kernel_size, stride=1, padding=self.padding)
            eroded = -F.max_pool2d(-tensor, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        elif tensor.ndim == 5:
            dilated = F.max_pool3d(tensor, kernel_size=self.kernel_size, stride=1, padding=self.padding)
            eroded = -F.max_pool3d(-tensor, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        else:
            raise ValueError(f"Esperado tensor 4D (2D) ou 5D (3D), recebido shape={tuple(tensor.shape)}.")
        return torch.clamp(dilated - eroded, min=0.0, max=1.0)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        if target.ndim == logits.ndim:
            target = target[:, 0]
        target_long = target.long()

        probs = F.softmax(logits.float(), dim=1)

        if self.ignore_label is not None:
            valid_mask = (target_long != self.ignore_label).unsqueeze(1).float()
            safe_target = torch.where(target_long == self.ignore_label, torch.zeros_like(target_long), target_long)
        else:
            valid_mask = None
            safe_target = target_long

        target_oh = F.one_hot(safe_target, num_classes=num_classes)
        # Move dimensão de classe do final para eixo 1: (B, ..., C) -> (B, C, ...)
        perm = [0, target_oh.ndim - 1] + list(range(1, target_oh.ndim - 1))
        target_oh = target_oh.permute(*perm).float()

        # Exclui fundo (canal 0) para focar bordas de VE, miocárdio, fibrose e VD
        pred_fg = probs[:, 1:]
        gt_fg = target_oh[:, 1:]
        if valid_mask is not None:
            pred_fg = pred_fg * valid_mask
            gt_fg = gt_fg * valid_mask

        pred_b = self._morphological_boundary(pred_fg)
        gt_b = self._morphological_boundary(gt_fg)

        reduce_dims = tuple(range(2, pred_b.ndim))
        intersection = (pred_b * gt_b).sum(dim=reduce_dims)
        denom = pred_b.sum(dim=reduce_dims) + gt_b.sum(dim=reduce_dims)

        # Ignora canais de borda vazios no batch (ex.: paciente sem fibrose) na média
        present = (gt_b.sum(dim=reduce_dims) > 0).float()
        per_class_loss = 1.0 - (2.0 * intersection + self.smooth) / (denom + self.smooth)
        if present.sum() < 1.0:
            return per_class_loss.mean()
        return (per_class_loss * present).sum() / present.sum()


class CardioMixDeepSupervisionLoss(nn.Module):
    """Wrapper de *deep supervision* que aplica TopK + Boundary apenas na escala máxima."""

    def __init__(
        self,
        base_loss: nn.Module,
        weights: Optional[Sequence[float]] = None,
        lambda_topk: float = 0.5,
        lambda_boundary: float = 0.3,
        topk_percent: float = 10.0,
        ignore_label: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.weights = list(weights) if weights is not None else None
        self.lambda_topk = float(lambda_topk)
        self.lambda_boundary = float(lambda_boundary)
        ignore_idx = int(ignore_label) if ignore_label is not None else -100
        self.topk_loss = TopKCrossEntropyLoss(k_percent=topk_percent, ignore_index=ignore_idx)
        self.boundary_loss = SoftBoundaryAwareLoss(kernel_size=3, ignore_label=ignore_label)

    def _full_resolution_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.base_loss(logits, target)
        if self.lambda_topk > 0.0:
            loss = loss + self.lambda_topk * self.topk_loss(logits, target)
        if self.lambda_boundary > 0.0:
            loss = loss + self.lambda_boundary * self.boundary_loss(logits, target)
        return loss

    def forward(
        self,
        net_output: Union[torch.Tensor, Sequence[torch.Tensor]],
        target: Union[torch.Tensor, Sequence[torch.Tensor]],
    ) -> torch.Tensor:
        if not isinstance(net_output, (list, tuple)):
            return self._full_resolution_loss(net_output, target)  # type: ignore[arg-type]

        outputs = list(net_output)
        targets = list(target) if isinstance(target, (list, tuple)) else [target] * len(outputs)
        weights = self.weights if self.weights is not None else [1.0 / len(outputs)] * len(outputs)

        total_loss = weights[0] * self._full_resolution_loss(outputs[0], targets[0])
        for idx in range(1, len(outputs)):
            w = float(weights[idx]) if idx < len(weights) else 0.0
            if w != 0.0:
                total_loss = total_loss + w * self.base_loss(outputs[idx], targets[idx])
        return total_loss
