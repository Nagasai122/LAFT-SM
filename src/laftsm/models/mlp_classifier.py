"""MLP classifier for binary SQL injection detection."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from laftsm.models.attention_pool import AttentionPooling, MeanPooling, numpy_to_tensors
from laftsm.config import FASTTEXT_DIM


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int = FASTTEXT_DIM, hidden1: int = 128, hidden2: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ModelWrapper:
    """Wraps a pooling layer and MLP for numpy-friendly inference.

    Usage:
        wrapper = ModelWrapper(pooler, mlp, device="cpu")
        probs = wrapper.predict_proba(sequences_np, mask_np)
    """

    def __init__(self, pooler: AttentionPooling | MeanPooling, mlp: MLPClassifier, device: str | torch.device = "cpu") -> None:
        self.pooler = pooler.to(device)
        self.mlp = mlp.to(device)
        self.device = torch.device(device)
        # Auto-detected from the loaded MLP's actual input width rather than a
        # caller-supplied flag, so a marker-fused checkpoint can never be
        # silently fed pooled-embedding-only input (which would crash with a
        # cryptic torch shape-mismatch, or worse -- broadcast-succeed into
        # nonsense -- rather than a clear "markers_np is required" error).
        self.uses_markers = mlp.net[0].in_features > FASTTEXT_DIM

    def predict_proba(self, sequences_np: np.ndarray, mask_np: np.ndarray,
                       markers_np: np.ndarray | None = None, batch_size: int = 1024) -> np.ndarray:
        """Return predicted probabilities for input sequences.

        sequences_np : (N, T, D) float32
        mask_np      : (N, T) bool
        markers_np   : (N, MARKER_DIM) marker features (see
                       laftsm.models.marker_features) -- required when this
                       wrapper's checkpoint is marker-fused (self.uses_markers),
                       ignored (and may be omitted) otherwise.
        """
        if self.uses_markers and markers_np is None:
            raise ValueError(
                "This model was trained with marker-feature fusion "
                f"(mlp input_dim={self.mlp.net[0].in_features}) but predict_proba() "
                "was called without markers_np. Pass extract_marker_features(queries)."
            )

        self.pooler.eval()
        self.mlp.eval()

        probs_out = []
        N = sequences_np.shape[0]
        with torch.no_grad():
            for start in range(0, N, batch_size):
                end = min(N, start + batch_size)
                x_batch = sequences_np[start:end]
                m_batch = mask_np[start:end]
                x_t, m_t = numpy_to_tensors(x_batch, m_batch, device=self.device)
                z, _ = self.pooler(x_t, m_t)
                if markers_np is not None:
                    mk_t = torch.from_numpy(markers_np[start:end]).float().to(self.device)
                    z = torch.cat([z, mk_t], dim=1)
                logits = self.mlp(z)
                probs = torch.sigmoid(logits).cpu().numpy()
                probs_out.append(probs)

        return np.concatenate(probs_out, axis=0)
