"""Módulo de bottleneck bidirecional UxLSTM (mLSTM) compatível com nnU-Net v2 2D e 3D.

Implementação em PyTorch puro inspirada em:
  - Chen et al. (2024), *xLSTM-UNet can be an Effective 2D & 3D Medical Image
    Segmentation Backbone with Vision-LSTM (ViL)* (`arXiv:2407.01530`).
  - Qayyum, Mazher & Niederer (2026), *CardioMix: A Unified Framework for
    Multi-Sequence and Multi-View Cardiac MRI Segmentation* (MICCAI 2026, Fig. 2).

Corrige o cache de máscara causal da implementação de referência e garante
modelagem estritamente bidirecional (*forward* + *reverse*) segura sob AMP.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class SequenceTraversal(Enum):
    """Direção de varredura sequencial dos tokens espaciais no bottleneck."""

    FORWARD = "rowwise_from_top_left"
    REVERSE = "rowwise_from_bot_right"


def _bias_linspace_init_(param: torch.Tensor, start: float = 3.0, end: float = 6.0) -> torch.Tensor:
    """Inicializa bias do forget gate linearmente para preservar memória longa."""
    with torch.no_grad():
        param.copy_(torch.linspace(start, end, param.shape[0], device=param.device, dtype=param.dtype))
    return param


def _small_init_(param: torch.Tensor, dim: int) -> torch.Tensor:
    """Inicialização normal estabilizada para projeções de entrada."""
    std = math.sqrt(2.0 / (5.0 * max(dim, 1)))
    return nn.init.normal_(param, mean=0.0, std=std)


def _wang_init_(param: torch.Tensor, dim: int, num_blocks: int = 2) -> torch.Tensor:
    """Inicialização reduzida para projeções residuais de saída."""
    std = 2.0 / (max(num_blocks, 1) * math.sqrt(max(dim, 1)))
    return nn.init.normal_(param, mean=0.0, std=std)


def parallel_stabilized_mlstm(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    igate_preact: torch.Tensor,
    fgate_preact: torch.Tensor,
    causal_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Executa a célula mLSTM paralela com estabilização exponencial linha-a-linha.

    Args:
        queries: Tensor `(B, NH, S, DH)`.
        keys: Tensor `(B, NH, S, DH)`.
        values: Tensor `(B, NH, S, DH)`.
        igate_preact: Pré-ativação da porta de entrada `(B, NH, S, 1)`.
        fgate_preact: Pré-ativação da porta de esquecimento `(B, NH, S, 1)`.
        causal_mask: Máscara triangular inferior booleana `(S, S)`.
        eps: Constante numérica para estabilidade da divisão.

    Returns:
        Estado oculto `(B, NH, S, DH)`.
    """
    orig_dtype = queries.dtype
    device = queries.device

    # Executa mLSTM em FP32 mesmo sob AMP para evitar overflow de exp()/cumsum() em FP16 (>65504)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        q = queries.float()
        k = keys.float()
        v = values.float()
        ig = igate_preact.float()
        fg = fgate_preact.float()

        bsz, n_heads, seq_len, head_dim = q.shape
        log_fgates = F.logsigmoid(fg)
        log_fgates_cumsum = torch.cat(
            [
                torch.zeros((bsz, n_heads, 1, 1), dtype=torch.float32, device=device),
                torch.cumsum(log_fgates, dim=-2),
            ],
            dim=-2,
        )
        rep_cumsum = log_fgates_cumsum.expand(bsz, n_heads, seq_len + 1, seq_len + 1)
        raw_log_fg = rep_cumsum - rep_cumsum.transpose(-2, -1)
        log_fg_matrix = torch.where(causal_mask, raw_log_fg[:, :, 1:, 1:], -float("inf"))

        log_d_matrix = log_fg_matrix + ig.transpose(-2, -1)
        max_log_d, _ = torch.max(log_d_matrix, dim=-1, keepdim=True)
        # Limita max_log_d inferiormente antes de exp(-max_log_d) para estabilidade numérica absoluta
        d_matrix = torch.exp(log_d_matrix - max_log_d)

        keys_scaled = k / math.sqrt(head_dim)
        qk_matrix = torch.matmul(q, keys_scaled.transpose(-2, -1))
        c_matrix = qk_matrix * d_matrix
        normalizer = torch.maximum(
            c_matrix.sum(dim=-1, keepdim=True).abs(),
            torch.exp(torch.clamp(-max_log_d, max=20.0)),
        )
        c_norm = c_matrix / (normalizer + eps)
        out = torch.matmul(c_norm, v)

    return out.to(dtype=orig_dtype)


class ResidualLayerNorm(nn.Module):
    """LayerNorm com parametrização residual (`1 + weight`), conforme Vision-LSTM."""

    def __init__(self, ndim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.ndim = ndim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(ndim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, normalized_shape=(self.ndim,), weight=1.0 + self.weight, bias=None, eps=self.eps)


class MultiHeadGroupNorm(nn.Module):
    """Normalização por cabeça sobre tensores `(B, NH, S, DH)`."""

    def __init__(self, ndim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.ndim = ndim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(ndim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_heads, seq_len, head_dim = x.shape
        reshaped = x.transpose(1, 2).reshape(bsz * seq_len, n_heads * head_dim)
        normed = F.group_norm(reshaped, num_groups=n_heads, weight=1.0 + self.weight, bias=None, eps=self.eps)
        return normed.view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)


class LinearHeadwiseExpand(nn.Module):
    """Projeção linear bloco-diagonal por cabeça em PyTorch puro (sem `einops`)."""

    def __init__(self, dim: int, num_heads: int, bias: bool = False) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) deve ser divisível por num_heads ({num_heads}).")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.weight = nn.Parameter(torch.empty(num_heads, self.head_dim, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=math.sqrt(2.0 / (5.0 * self.head_dim)))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x_heads = x.view(bsz, seq_len, self.num_heads, self.head_dim)
        out = torch.einsum("bsnd,nod->bsno", x_heads, self.weight)
        out = out.reshape(bsz, seq_len, self.dim)
        if self.bias is not None:
            out = out + self.bias
        return out


class CausalConv1d(nn.Module):
    """Convolução depthwise 1D estritamente causal sobre sequências `(B, S, C)`."""

    def __init__(self, dim: int, kernel_size: int = 4, bias: bool = True) -> None:
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            padding=self.pad,
            groups=dim,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.transpose(1, 2))
        if self.pad > 0:
            y = y[:, :, : -self.pad]
        return y.transpose(1, 2)


class MatrixLSTMCell(nn.Module):
    """Célula mLSTM com cache seguro de máscara causal por `(seq_len, device)`."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.igate = nn.Linear(3 * dim, num_heads)
        self.fgate = nn.Linear(3 * dim, num_heads)
        self.outnorm = MultiHeadGroupNorm(ndim=dim)
        self._causal_mask_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.fgate.weight)
        _bias_linspace_init_(self.fgate.bias, start=3.0, end=6.0)
        nn.init.zeros_(self.igate.weight)
        nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        key = (seq_len, str(device))
        mask = self._causal_mask_cache.get(key)
        if mask is None:
            mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
            self._causal_mask_cache[key] = mask
        return mask

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = q.shape
        gate_in = torch.cat([q, k, v], dim=-1)

        q_h = q.view(bsz, seq_len, self.num_heads, -1).transpose(1, 2)
        k_h = k.view(bsz, seq_len, self.num_heads, -1).transpose(1, 2)
        v_h = v.view(bsz, seq_len, self.num_heads, -1).transpose(1, 2)

        igate = self.igate(gate_in).transpose(-1, -2).unsqueeze(-1)
        fgate = self.fgate(gate_in).transpose(-1, -2).unsqueeze(-1)
        mask = self._get_causal_mask(seq_len, q.device)

        h_state = parallel_stabilized_mlstm(q_h, k_h, v_h, igate, fgate, causal_mask=mask)
        h_norm = self.outnorm(h_state)
        return h_norm.transpose(1, 2).reshape(bsz, seq_len, self.dim)


class VisionLSTMBlock(nn.Module):
    """Bloco residual Vision-LSTM (mLSTM + gate SiLU) em uma direção de varredura."""

    def __init__(
        self,
        dim: int,
        direction: SequenceTraversal,
        expansion: int = 2,
        qkv_block_size: int = 4,
        kernel_size: int = 4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.direction = direction
        inner_dim = expansion * dim
        if inner_dim % qkv_block_size != 0:
            qkv_block_size = 2 if inner_dim % 2 == 0 else 1
        num_qkv_heads = inner_dim // qkv_block_size

        self.norm = ResidualLayerNorm(dim)
        self.proj_up = nn.Linear(dim, 2 * inner_dim, bias=False)
        self.conv1d = CausalConv1d(inner_dim, kernel_size=kernel_size, bias=True)
        self.q_proj = LinearHeadwiseExpand(inner_dim, num_heads=num_qkv_heads, bias=False)
        self.k_proj = LinearHeadwiseExpand(inner_dim, num_heads=num_qkv_heads, bias=False)
        self.v_proj = LinearHeadwiseExpand(inner_dim, num_heads=num_qkv_heads, bias=False)
        self.mlstm_cell = MatrixLSTMCell(inner_dim, num_heads=qkv_block_size)
        self.learnable_skip = nn.Parameter(torch.ones(inner_dim))
        self.proj_down = nn.Linear(inner_dim, dim, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        _small_init_(self.proj_up.weight, self.dim)
        _wang_init_(self.proj_down.weight, self.dim, num_blocks=2)
        _small_init_(self.q_proj.weight, self.dim)
        _small_init_(self.k_proj.weight, self.dim)
        _small_init_(self.v_proj.weight, self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        if self.direction is SequenceTraversal.REVERSE:
            h = torch.flip(h, dims=[1])

        h_up = self.proj_up(h)
        h_mlstm, z_gate = torch.chunk(h_up, chunks=2, dim=-1)

        h_conv = F.silu(self.conv1d(h_mlstm))
        q = self.q_proj(h_conv)
        k = self.k_proj(h_conv)
        v = self.v_proj(h_mlstm)
        h_state = self.mlstm_cell(q, k, v) + self.learnable_skip * h_conv
        h_gated = h_state * F.silu(z_gate)
        out = self.proj_down(h_gated)

        if self.direction is SequenceTraversal.REVERSE:
            out = torch.flip(out, dims=[1])
        return residual + out


class BidirectionalUxLSTMBottleneck(nn.Module):
    """Bottleneck bidirecional UxLSTM (`Forward + Reverse mLSTM`) compatível com 2D e 3D.

    Executa explicitamente em `float32` (desabilitando autocast apenas dentro do
    bottleneck) para evitar overflow/underflow nos exponenciais da porta mLSTM.
    """

    def __init__(self, dim: int, expansion: int = 2) -> None:
        super().__init__()
        self.dim = dim
        self.forward_block = VisionLSTMBlock(dim=dim, direction=SequenceTraversal.FORWARD, expansion=expansion)
        self.reverse_block = VisionLSTMBlock(dim=dim, direction=SequenceTraversal.REVERSE, expansion=expansion)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        spatial_shape = x.shape[2:]
        bsz, channels = x.shape[:2]
        n_tokens = int(math.prod(spatial_shape))

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            tokens = x_fp32.reshape(bsz, channels, n_tokens).transpose(1, 2)
            tokens = self.forward_block(tokens)
            tokens = self.reverse_block(tokens)
            tokens = self.out_norm(tokens)
            out = tokens.transpose(1, 2).reshape(bsz, channels, *spatial_shape)

        return out.to(orig_dtype)


class UXlstmBotUNetWrapper(nn.Module):
    """Envolve qualquer U-Net da `nnU-Net v2` injetando o bottleneck `UxLSTM` bidirecional.

    Preserva 100% da geometria do encoder/decoder planejado pela `nnU-Net v2` (tanto 2D
    quanto 3D) e expõe `self.decoder` diretamente para controle nativo de *deep supervision*.
    """

    def __init__(self, base_unet: nn.Module, expansion: int = 2) -> None:
        super().__init__()
        if not hasattr(base_unet, "encoder") or not hasattr(base_unet, "decoder"):
            raise AttributeError("A rede base da nnU-Net v2 deve expor atributos `encoder` e `decoder`.")
        self.encoder = base_unet.encoder
        self.decoder = base_unet.decoder
        bottleneck_dim = int(self.encoder.output_channels[-1])
        self.xlstm_bottleneck = BidirectionalUxLSTMBottleneck(dim=bottleneck_dim, expansion=expansion)

    def forward(self, x: torch.Tensor):
        skips = list(self.encoder(x))
        skips[-1] = self.xlstm_bottleneck(skips[-1])
        return self.decoder(skips)
