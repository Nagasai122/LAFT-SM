"""Branch B encoder: maps 20 HTTP context features to a 64-d representation."""

from __future__ import annotations

import torch
import torch.nn as nn

from laftsm.data.csic import CONTEXT_DIM

CONTEXT_HIDDEN = 64


class ContextEncoder(nn.Module):
    """
    Small MLP encoder for Branch B HTTP context features.

    Input:  (B, CONTEXT_DIM=20) float32
    Output: (B, CONTEXT_HIDDEN=64) float32

    BatchNorm after the linear layer normalises the 20 heterogeneous input
    features (binary, log1p counts, entropy, one-hot) without requiring a
    separate StandardScaler step.
    """

    def __init__(
        self,
        input_dim: int = CONTEXT_DIM,
        hidden_dim: int = CONTEXT_HIDDEN,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.net(ctx)
