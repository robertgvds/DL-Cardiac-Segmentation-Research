"""Funções de perda híbridas específicas para segmentação cardíaca (CardioMix e Exp 09).

Implementa:
  1. Equação da Seção 2.4.2 do artigo *CardioMix* (Qayyum et al., MICCAI 2026):
       L_Hybrid = L_Dice + L_CE + lambda_1 * L_TopK + lambda_2 * L_Boundary
     com `lambda_1 = 0.5` e `lambda_2 = 0.3`.
  2. Extensão ponderada para fibrose (Exp 09, inspirada em Chen & Peng `CMRSeg_018`
     e Al-Antari et al., *Sci. Rep.* 2025):
       L_ScarWeighted = L_Dice + L_WeightedCE + lambda_ft * L_FocalTversky
                        + lambda_1 * L_TopK + lambda_2 * L_Boundary
     com `FocalTverskyLoss` assimétrica (`alpha=0.25, beta=0.75, gamma=1.33`,
     penalizando 3x mais falsos negativos de fibrose) e pesos explícitos por classe.

Regra de estabilidade na *deep supervision*:
  - Resolução máxima (índice 0): aplica todos os termos auxiliares (`FocalTversky`,
    `TopK` e `Boundary`).
  - Resoluções inferiores (índice > 0): aplica apenas `base_loss` (`Dice + CE`).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import nn


class TopKCrossEntropyLoss(nn.Module):
    """Cross-Entropy restrita aos `k_percent`% voxels mais difíceis (hard voxel mining)."""

    def __init__(
        self,
        k_percent: float = 10.0,
        ignore_index: int = -100,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        if not (0.0 < k_percent <= 100.0):
            raise ValueError(f"k_percent deve estar em (0, 100], recebido {k_percent}.")
        self.k_percent = float(k_percent)
        self.ignore_index = int(ignore_index)
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(list(class_weights), dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == logits.ndim:
            target = target[:, 0]
        target = target.long()

        weight = None
        if self.class_weights is not None:
            weight = self.class_weights.to(device=logits.device, dtype=torch.float32)

        per_voxel_ce = F.cross_entropy(
            logits.float(),
            target,
            weight=weight,
            reduction="none",
            ignore_index=self.ignore_index,
        )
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


class FocalTverskyLoss(nn.Module):
    """Perda Focal Tversky assimétrica 2D/3D sobre classes de primeiro plano.

    Penaliza falsos negativos (`beta > alpha`, ex.: `alpha=0.25, beta=0.75`) para
    aumentar sensibilidade em estruturas minoritárias como fibrose miocárdica e MVO,
    com fator focal `(1 - TI)^(1 / gamma)` (`gamma = 1.33`) e suporte opcional a
    pesos por classe de primeiro plano (`fg_class_weights`).
    """

    def __init__(
        self,
        alpha: float = 0.25,
        beta: float = 0.75,
        gamma: float = 1.33,
        smooth: float = 1e-5,
        batch_dice: bool = True,
        fg_class_weights: Optional[Sequence[float]] = None,
        ignore_label: Optional[int] = None,
    ) -> None:
        super().__init__()
        if alpha <= 0.0 or beta <= 0.0 or gamma <= 0.0:
            raise ValueError(f"Parâmetros FocalTversky devem ser positivos: alpha={alpha}, beta={beta}, gamma={gamma}.")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.smooth = float(smooth)
        self.batch_dice = bool(batch_dice)
        self.ignore_label = ignore_label
        if fg_class_weights is not None:
            self.register_buffer("fg_class_weights", torch.tensor(list(fg_class_weights), dtype=torch.float32))
        else:
            self.fg_class_weights = None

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
        perm = [0, target_oh.ndim - 1] + list(range(1, target_oh.ndim - 1))
        target_oh = target_oh.permute(*perm).float()

        # Exclui canal 0 (fundo) para otimizar diretamente cavidades, miocárdio e patologia
        pred_fg = probs[:, 1:]
        gt_fg = target_oh[:, 1:]
        if valid_mask is not None:
            pred_fg = pred_fg * valid_mask
            gt_fg = gt_fg * valid_mask

        # Agrega sobre (B, H, W[, D]) quando batch_dice=True para estabilidade em fatias sem fibrose
        if self.batch_dice:
            reduce_dims = (0,) + tuple(range(2, pred_fg.ndim))
        else:
            reduce_dims = tuple(range(2, pred_fg.ndim))

        tp = (pred_fg * gt_fg).sum(dim=reduce_dims)
        fp = (pred_fg * (1.0 - gt_fg)).sum(dim=reduce_dims)
        fn = ((1.0 - pred_fg) * gt_fg).sum(dim=reduce_dims)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        focal_tversky = torch.clamp(1.0 - tversky, min=1e-6, max=1.0).pow(1.0 / self.gamma)

        # Pondera classes de primeiro plano (ex.: peso extra na fibrose) ignorando classes ausentes no batch
        present = (gt_fg.sum(dim=reduce_dims) > 0).float()
        if self.fg_class_weights is not None:
            cw = self.fg_class_weights.to(device=logits.device, dtype=torch.float32)
            if not self.batch_dice:
                cw = cw.unsqueeze(0)
            weights = present * cw
        else:
            weights = present

        denom = weights.sum()
        if denom < 1e-6:
            return focal_tversky.mean()
        return (focal_tversky * weights).sum() / denom


class SoftBoundaryAwareLoss(nn.Module):
    """Perda diferenciável sensível a contornos 2D/3D baseada em gradiente morfológico.

    Extrai a faixa de borda das estruturas de primeiro plano (`classe > 0`, destacando
    paredes finas do miocárdio e interface da fibrose) via dilatação menos erosão com
    `max_pool` na GPU, minimizando o Dice suave sobre os contornos de cada classe.
    """

    def __init__(
        self,
        kernel_size: int = 3,
        smooth: float = 1e-5,
        ignore_label: Optional[int] = None,
        fg_class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.smooth = float(smooth)
        self.ignore_label = ignore_label
        if fg_class_weights is not None:
            self.register_buffer("fg_class_weights", torch.tensor(list(fg_class_weights), dtype=torch.float32))
        else:
            self.fg_class_weights = None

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

        # Exclui fundo (canal 0) para focar bordas de VE, miocárdio, fibrose e VD/MVO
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
        if self.fg_class_weights is not None:
            cw = self.fg_class_weights.to(device=logits.device, dtype=torch.float32).unsqueeze(0)
            weights = present * cw
        else:
            weights = present

        if weights.sum() < 1e-6:
            return per_class_loss.mean()
        return (per_class_loss * weights).sum() / weights.sum()


class CardioMixDeepSupervisionLoss(nn.Module):
    """Wrapper de *deep supervision* que aplica TopK, Boundary e FocalTversky na escala máxima."""

    def __init__(
        self,
        base_loss: nn.Module,
        weights: Optional[Sequence[float]] = None,
        lambda_topk: float = 0.5,
        lambda_boundary: float = 0.3,
        lambda_focal_tversky: float = 0.0,
        topk_percent: float = 10.0,
        tversky_alpha: float = 0.25,
        tversky_beta: float = 0.75,
        tversky_gamma: float = 1.33,
        batch_dice: bool = True,
        class_weights: Optional[Sequence[float]] = None,
        fg_class_weights: Optional[Sequence[float]] = None,
        ignore_label: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.weights = list(weights) if weights is not None else None
        self.lambda_topk = float(lambda_topk)
        self.lambda_boundary = float(lambda_boundary)
        self.lambda_focal_tversky = float(lambda_focal_tversky)
        ignore_idx = int(ignore_label) if ignore_label is not None else -100
        self.topk_loss = TopKCrossEntropyLoss(
            k_percent=topk_percent,
            ignore_index=ignore_idx,
            class_weights=class_weights,
        )
        self.boundary_loss = SoftBoundaryAwareLoss(
            kernel_size=3,
            ignore_label=ignore_label,
            fg_class_weights=fg_class_weights,
        )
        self.focal_tversky_loss = (
            FocalTverskyLoss(
                alpha=tversky_alpha,
                beta=tversky_beta,
                gamma=tversky_gamma,
                batch_dice=batch_dice,
                fg_class_weights=fg_class_weights,
                ignore_label=ignore_label,
            )
            if self.lambda_focal_tversky > 0.0
            else None
        )

    def _full_resolution_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.base_loss(logits, target)
        if self.focal_tversky_loss is not None and self.lambda_focal_tversky > 0.0:
            loss = loss + self.lambda_focal_tversky * self.focal_tversky_loss(logits, target)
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
