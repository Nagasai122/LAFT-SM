"""Pooled representations of a trained model, for the geometry analysis (laftsm.experiments.geometry)."""
from __future__ import annotations

import numpy as np


def extract_latent(wrapper, X: np.ndarray, mask: np.ndarray,
                    device: str = "cpu", batch_size: int = 256) -> np.ndarray:
    """Return (N, 100) pooled representations z for a frozen AttentionPooling
    or MeanPooling module, batched to bound memory on large splits."""
    import torch

    pooler = wrapper.pooler
    try:
        model_device = next(pooler.parameters()).device
    except StopIteration:
        model_device = torch.device(device)
    pooler.eval()

    zs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size].copy()).float().to(model_device)
            mb = torch.from_numpy(mask[i:i + batch_size].copy()).long().to(model_device)
            z, _ = pooler(xb, mb)
            zs.append(z.float().cpu().numpy())
    return np.concatenate(zs, axis=0)
