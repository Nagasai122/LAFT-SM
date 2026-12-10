"""
Stage 3 — Attention-Weighted Pooling
=====================================
Replaces mean pooling with a single learned linear projection that assigns a
scalar importance weight to each token position before aggregation.

Architecture:
  e_t  = w^T x_t                              (scalar score per token)
  α_t  = exp(e_t)*m_t / Σ_j exp(e_j)*m_j     (masked softmax)
  z    = Σ_t α_t x_t                          (attended representation)

  w ∈ R^d  — 100 trainable parameters (no bias)
  m_t ∈ {0,1}  — padding mask from Stage 2

Integration with Stage 2
-------------------------
  Stage 2 produces:
    sequences : np.ndarray  (N, MAX_SEQ_LEN, FASTTEXT_DIM)  float32
    mask      : np.ndarray  (N, MAX_SEQ_LEN)                 bool

  Use `numpy_to_tensors()` to convert both before passing to this layer.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from laftsm.config import FASTTEXT_DIM


def numpy_to_tensors(
    sequences: np.ndarray,
    mask: np.ndarray,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """sequences, mask (from get_sequence_matrix/build_padding_mask) -> tensors on device."""
    x = torch.from_numpy(sequences).to(dtype=torch.float32, device=device)
    # build_padding_mask() returns bool; attention layer expects long (1/0)
    m = torch.from_numpy(mask).to(dtype=torch.long, device=device)
    return x, m


class AttentionPooling(nn.Module):
    """Additive attention pooling over a padded token sequence.

    forward(x, mask) -> (z, alpha): z is (B, embed_dim), the same width as the
    input tokens -- no bottleneck compression. alpha is (B, T), the per-token
    weights, kept around for the attention-heatmap interpretability figure.
    """

    def __init__(self, embed_dim: int = FASTTEXT_DIM) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        # w ∈ R^d — single learnable weight vector, no bias (100 params total)
        self.w = nn.Linear(embed_dim, 1, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x    : (B, T, d)
        mask : (B, T)  long — 1 = real token, 0 = padding
        """
        e = self.w(x).squeeze(-1)                          # (B, T)

        # Mask before softmax, not after -- masking after leaves small
        # non-zero weight on padding positions.
        e = e.masked_fill(mask == 0, float("-inf"))        # (B, T)
        alpha = F.softmax(e, dim=-1)                       # (B, T)

        # An all-padding row softmaxes to NaN.
        alpha = torch.nan_to_num(alpha, nan=0.0)

        z = torch.bmm(alpha.unsqueeze(1), x).squeeze(1)   # (B, d)

        return z, alpha

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, params=w({self.embed_dim},) no bias"


# ══════════════════════════════════════════════════════════════════════════════
# Mean pooling baseline  (Config A in the ablation study)
# ══════════════════════════════════════════════════════════════════════════════

class MeanPooling(nn.Module):
    """
    Masked mean pooling.  Assigns weight 1/n to each real token, 0 to padding.
    Used as Config A in the ablation study.

    Returns (z, None) to match the AttentionPooling API.
    """

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        mask_f = mask.float().unsqueeze(-1)                # (B, T, 1)
        z = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)
        return z, None


