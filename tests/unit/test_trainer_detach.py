"""The MIXUP_DETACH switch of the trainer.

The tests isolate the forward pass that laftsm.training.trainer uses (pooler, then mixup_features, then MLP) and
read `.grad` after a backward pass over the synthetic rows only, rather than inferring the behaviour from metrics.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from laftsm.config import FASTTEXT_DIM, build_train_config
from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.mlp_classifier import MLPClassifier, ModelWrapper
from laftsm.training.mixup import mixup_features
from laftsm.training.trainer import train


def _synthetic_batch(B: int = 8, T: int = 5, D: int = FASTTEXT_DIM):
    torch.manual_seed(0)
    x_seq = torch.randn(B, T, D)
    mask_seq = torch.ones(B, T, dtype=torch.long)
    y_batch = torch.tensor([0.0] * (B // 2) + [1.0] * (B // 2))
    groups = np.array([0] * (B // 2) + [1] * (B // 2), dtype=np.int64)
    return x_seq, mask_seq, y_batch, groups


# ── Isolated mechanism test (mirrors trainer.py's inner-loop logic exactly) ───

def test_detach_true_blocks_pooler_gradient_from_synthetic_loss():
    pooler = AttentionPooling()
    mlp = MLPClassifier()
    x_seq, mask_seq, y_batch, groups = _synthetic_batch()

    z, _ = pooler(x_seq, mask_seq)
    B_real = z.shape[0]

    # Mirrors trainer.py's detach_pooler=True branch exactly.
    z_full, y_aug = mixup_features(
        z.detach(), y_batch, alpha=0.4, ratio=1.0, groups=groups, pairing="same_class",
    )
    z_aug = torch.cat([z, z_full[B_real:]], dim=0)

    synth_logits = mlp(z_aug[B_real:])
    synth_loss = synth_logits.sum()

    pooler.zero_grad()
    mlp.zero_grad()
    synth_loss.backward()

    for p in pooler.parameters():
        assert p.grad is None or torch.all(p.grad == 0), \
            "pooler received a gradient from the synthetic-only loss despite MIXUP_DETACH=True"

    # Sanity check: the MLP itself DOES receive gradient from synthetic samples
    # (detach only isolates the pooler, not the classifier head).
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in mlp.parameters())


def test_detach_false_lets_pooler_receive_gradient_from_synthetic_loss():
    pooler = AttentionPooling()
    mlp = MLPClassifier()
    x_seq, mask_seq, y_batch, groups = _synthetic_batch()

    z, _ = pooler(x_seq, mask_seq)
    B_real = z.shape[0]

    # Mirrors trainer.py's detach_pooler=False branch exactly.
    z_aug, y_aug = mixup_features(
        z, y_batch, alpha=0.4, ratio=1.0, groups=groups, pairing="same_class",
    )

    synth_logits = mlp(z_aug[B_real:])
    synth_loss = synth_logits.sum()

    pooler.zero_grad()
    mlp.zero_grad()
    synth_loss.backward()

    assert any(p.grad is not None and torch.any(p.grad != 0) for p in pooler.parameters()), \
        "pooler received no gradient from the synthetic-only loss despite MIXUP_DETACH=False"


@pytest.fixture
def tiny_dataset():
    np.random.seed(42)
    N_train, N_val, T, D = 40, 16, 8, FASTTEXT_DIM
    X_train = np.random.randn(N_train, T, D).astype(np.float32)
    X_val   = np.random.randn(N_val, T, D).astype(np.float32)
    mask_train = np.ones((N_train, T), dtype=bool)
    mask_val   = np.ones((N_val, T), dtype=bool)
    y_train = np.array([0] * (N_train // 2) + [1] * (N_train // 2), dtype=np.float32)
    y_val   = np.array([0] * (N_val // 2) + [1] * (N_val // 2), dtype=np.float32)
    return dict(X_train=X_train, mask_train=mask_train, y_train=y_train,
                X_val=X_val, mask_val=mask_val, y_val=y_val)


@pytest.mark.parametrize("mixup_pairing,mixup_detach", [
    ("same_class", True),
    ("same_class", False),
    ("random", True),
    ("random", False),
])
def test_train_runs_for_every_pairing_detach_combination(tiny_dataset, tmp_path, mixup_pairing, mixup_detach):
    d = tiny_dataset
    cfg = build_train_config(
        pool_type="attention", use_mixup=True, model_subdir="ablation_smoke", device="cpu",
        mixup_pairing=mixup_pairing, mixup_detach=mixup_detach,
    )
    cfg["MAX_EPOCHS"] = 2
    cfg["BATCH_SIZE"] = 16
    cfg["PATIENCE"] = 10
    cfg["MODEL_DIR"] = str(tmp_path / f"ablation_{mixup_pairing}_{mixup_detach}")

    model = ModelWrapper(AttentionPooling(), MLPClassifier(), device="cpu")
    result = train(
        model=model,
        train_data={"X": d["X_train"], "mask": d["mask_train"], "y": d["y_train"]},
        val_data={"X": d["X_val"], "mask": d["mask_val"], "y": d["y_val"]},
        config=cfg,
    )
    assert "best_val_auc" in result
    assert 0.0 <= result["best_val_auc"] <= 1.0
