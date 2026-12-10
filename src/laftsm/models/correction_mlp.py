"""Residual correction head: maps [z_A || h_B] to a bounded scalar delta."""

from __future__ import annotations

import torch
import torch.nn as nn

from laftsm.config import FASTTEXT_DIM
from laftsm.models.context_encoder import CONTEXT_HIDDEN

# Input dim = z_A (100-d) + h_B (64-d)
CORRECTION_INPUT_DIM = FASTTEXT_DIM + CONTEXT_HIDDEN   # 164
CORRECTION_ALPHA     = 20.0   # allow context head to override V1 bias on OOD text


class CorrectionMLP(nn.Module):
    """
    delta = raw_delta.

    The tanh constraint was removed because the frozen V1 classifier produces
    extremely biased logits (e.g. -40) on OOD raw payload strings in CSIC,
    and the context head must be unbounded to fully correct them.

    Input:  (B, 164) = concat([z_A.detach(), h_B])
    Output: (B,)     scalar delta per sample
    """

    def __init__(
        self,
        input_dim: int = CORRECTION_INPUT_DIM,
        hidden_dim: int = 64,
        alpha: float = CORRECTION_ALPHA,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, fusion: torch.Tensor) -> torch.Tensor:
        raw = self.net(fusion).squeeze(-1)   # (B,)
        # Soft clamp prevents float overflow on completely unseen domains while
        # preserving full dynamic range for CSIC correction (V1 OOD bias ≈ −40).
        return torch.clamp(raw, -50.0, 50.0)
