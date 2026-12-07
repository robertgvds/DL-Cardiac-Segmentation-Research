"""Extensões modulares da nnU-Net v2 para replicação do CardioMix (MICCAI 2026).

Inclui:
  - Bottleneck bidirecional `UxLSTM` (Vision-LSTM / mLSTM, Chen et al. 2024; Qayyum et al. 2026).
  - Função de perda híbrida cardíaca (`Dice + CE + 0.5 TopK + 0.3 Boundary` só na escala cheia).
  - Pipeline de data augmentation orientado à física de RM (Ruído Riciano, Bias-Field,
    Cardiac Motion Blur, Structured Dropout e Random Intensity Clipping).
  - Registrador de trainers customizados diretamente no namespace da `nnU-Net v2`.
"""

from __future__ import annotations
