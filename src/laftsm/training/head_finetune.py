"""Fine-tuning of the classifier head on a few labelled rows (the k-shot transfer to Superviz25-SQL).

The pooler is never updated; only the MLP head is trained, with early stopping on the validation loss.
"""
from __future__ import annotations

import copy

import numpy as np

from laftsm.utils import set_seeds

FINETUNE_EPOCHS       = 60             # upper bound; early stopping will terminate sooner
EARLY_STOP_PATIENCE   = 5              # patience epochs on val BCE loss
FINETUNE_LR           = 5e-4
WEIGHT_DECAY          = 1e-4


def finetune_mlp(mlp_orig, Z_ft: np.ndarray, y_ft: np.ndarray,
                  Z_val: np.ndarray, y_val: np.ndarray,
                  device: str = "cpu", epochs: int = FINETUNE_EPOCHS,
                  patience: int = EARLY_STOP_PATIENCE,
                  lr: float = FINETUNE_LR, wd: float = WEIGHT_DECAY,
                  seed: int = 42):
    """Fine-tune MLP head with early stopping on val BCE loss.

    Pooler is never touched — only MLP parameters are updated.
    Early stopping prevents memorisation on small adapt sets.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    set_seeds(seed)
    mlp     = copy.deepcopy(mlp_orig)
    Z_t     = torch.tensor(Z_ft,  dtype=torch.float32).to(device)
    y_t     = torch.tensor(y_ft,  dtype=torch.float32).to(device)
    Z_vt    = torch.tensor(Z_val, dtype=torch.float32).to(device)
    y_vt    = torch.tensor(y_val, dtype=torch.float32).to(device)
    bs      = max(4, min(32, len(y_ft) // 4))
    loader  = DataLoader(TensorDataset(Z_t, y_t), batch_size=bs,
                         shuffle=True, drop_last=(len(y_ft) % bs == 1))
    opt     = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=wd)
    loss_f  = nn.BCEWithLogitsLoss()

    best_val_loss  = float("inf")
    best_state     = copy.deepcopy(mlp.state_dict())
    stale          = 0

    for _ in range(epochs):
        mlp.train()
        for Zb, yb in loader:
            opt.zero_grad()
            loss_f(mlp(Zb), yb).backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            val_loss = float(loss_f(mlp(Z_vt), y_vt).item())

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state    = copy.deepcopy(mlp.state_dict())
            stale         = 0
        else:
            stale += 1
            if stale >= patience:
                break

    mlp.load_state_dict(best_state)
    return mlp
