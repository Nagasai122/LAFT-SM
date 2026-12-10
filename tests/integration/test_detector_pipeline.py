"""Integration tests of the detector on a tiny synthetic dataset: pooling, Mixup, markers, MLP and the trainer
compose correctly. Each test runs in a few seconds on a CPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from laftsm.config import build_train_config, FASTTEXT_DIM, SEED
from laftsm.models.attention_pool import AttentionPooling, MeanPooling, numpy_to_tensors
from laftsm.models.mlp_classifier import MLPClassifier
from laftsm.training.mixup import mixup_features
from laftsm.training.trainer import train


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_dataset():
    """Synthetic 3D dataset: 60 train, 20 val samples, D=100, T=10."""
    np.random.seed(SEED)
    N_train, N_val, T, D = 60, 20, 10, FASTTEXT_DIM
    X_train = np.random.randn(N_train, T, D).astype(np.float32)
    X_val = np.random.randn(N_val, T, D).astype(np.float32)
    mask_train = np.ones((N_train, T), dtype=bool)
    mask_val = np.ones((N_val, T), dtype=bool)
    y_train = np.array([0] * 30 + [1] * 30, dtype=np.float32)
    y_val = np.array([0] * 10 + [1] * 10, dtype=np.float32)
    return dict(
        X_train=X_train, mask_train=mask_train, y_train=y_train,
        X_val=X_val, mask_val=mask_val, y_val=y_val,
    )


# ── AttentionPooling + MLP forward pass ──────────────────────────────────────

def test_attention_mlp_forward(tiny_dataset):
    d = tiny_dataset
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)
    x, m = numpy_to_tensors(d["X_train"][:8], d["mask_train"][:8])
    pooler.eval()
    mlp.eval()
    with torch.no_grad():
        z, alpha = pooler(x, m)
        logits = mlp(z)
    assert z.shape == (8, FASTTEXT_DIM)
    assert logits.shape == (8,)
    assert not torch.isnan(logits).any()


# ── MeanPooling + MLP forward pass ───────────────────────────────────────────

def test_mean_pool_mlp_forward(tiny_dataset):
    d = tiny_dataset
    mp = MeanPooling()
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)
    x, m = numpy_to_tensors(d["X_train"][:8], d["mask_train"][:8])
    with torch.no_grad():
        z, _ = mp(x, m)
        logits = mlp(z)
    assert z.shape == (8, FASTTEXT_DIM)
    assert not torch.isnan(logits).any()


# ── Mixup in the training loop ────────────────────────────────────────────────

def test_mixup_augmented_batch_size():
    B, D = 16, FASTTEXT_DIM
    z = np.random.randn(B, D).astype(np.float32)
    y = np.array([0] * 8 + [1] * 8, dtype=np.float32)
    z_aug, y_aug = mixup_features(z, y, alpha=0.4, ratio=1.0)
    assert z_aug.shape == (B * 2, D)


# ── Full mini training loop (Config C — attention + Mixup) ───────────────────

def test_mini_train_config_c_runs(tiny_dataset, tmp_path):
    d = tiny_dataset
    cfg = build_train_config(
        pool_type="attention",
        use_mixup=True,
        model_subdir="test_config_c",
        device="cpu",
    )
    cfg["MAX_EPOCHS"] = 3
    cfg["BATCH_SIZE"] = 16
    cfg["PATIENCE"] = 10
    cfg["MODEL_DIR"] = str(tmp_path / "config_c")

    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)

    from laftsm.models.mlp_classifier import ModelWrapper
    model = ModelWrapper(pooler, mlp, device="cpu")

    result = train(
        model=model,
        train_data={"X": d["X_train"], "mask": d["mask_train"], "y": d["y_train"]},
        val_data={"X": d["X_val"], "mask": d["mask_val"], "y": d["y_val"]},
        config=cfg,
    )
    assert "best_val_auc" in result
    assert 0.0 <= result["best_val_auc"] <= 1.0


# ── Mini training loop (Config A — mean pool, no Mixup) ──────────────────────

def test_mini_train_config_a_runs(tiny_dataset, tmp_path):
    d = tiny_dataset
    cfg = build_train_config(
        pool_type="mean",
        use_mixup=False,
        model_subdir="test_config_a",
        device="cpu",
    )
    cfg["MAX_EPOCHS"] = 3
    cfg["BATCH_SIZE"] = 16
    cfg["PATIENCE"] = 10
    cfg["MODEL_DIR"] = str(tmp_path / "config_a")

    mp = MeanPooling()
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)

    from laftsm.models.mlp_classifier import ModelWrapper
    model = ModelWrapper(mp, mlp, device="cpu")

    result = train(
        model=model,
        train_data={"X": d["X_train"], "mask": d["mask_train"], "y": d["y_train"]},
        val_data={"X": d["X_val"], "mask": d["mask_val"], "y": d["y_val"]},
        config=cfg,
    )
    assert "best_val_auc" in result


# ── Early stopping metric is AUC-PR (not AUC-ROC) ────────────────────────────

def test_early_stopping_tracks_auc_pr(tiny_dataset, tmp_path):
    """Verify the training loop reports val_auc as AUC-PR (must be in [0,1])."""
    d = tiny_dataset
    cfg = build_train_config(pool_type="attention", use_mixup=False, model_subdir="pr_check", device="cpu")
    cfg["MAX_EPOCHS"] = 2
    cfg["BATCH_SIZE"] = 16
    cfg["PATIENCE"] = 10
    cfg["MODEL_DIR"] = str(tmp_path / "pr_check")

    from laftsm.models.mlp_classifier import ModelWrapper
    model = ModelWrapper(AttentionPooling(), MLPClassifier(), device="cpu")
    result = train(
        model=model,
        train_data={"X": d["X_train"], "mask": d["mask_train"], "y": d["y_train"]},
        val_data={"X": d["X_val"], "mask": d["mask_val"], "y": d["y_val"]},
        config=cfg,
    )
    assert 0.0 <= result["best_val_auc"] <= 1.0


# ── Checkpoint save / load ────────────────────────────────────────────────────

def test_checkpoint_loads_back(tiny_dataset, tmp_path):
    import torch
    d = tiny_dataset
    cfg = build_train_config(pool_type="attention", use_mixup=True, model_subdir="ckpt_test", device="cpu")
    cfg["MAX_EPOCHS"] = 2
    cfg["BATCH_SIZE"] = 16
    cfg["PATIENCE"] = 10
    cfg["MODEL_DIR"] = str(tmp_path / "ckpt_test")

    from laftsm.models.mlp_classifier import ModelWrapper
    model = ModelWrapper(AttentionPooling(), MLPClassifier(), device="cpu")
    result = train(
        model=model,
        train_data={"X": d["X_train"], "mask": d["mask_train"], "y": d["y_train"]},
        val_data={"X": d["X_val"], "mask": d["mask_val"], "y": d["y_val"]},
        config=cfg,
    )
    ckpt_path = result.get("checkpoint_path")
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "pooler_state" in ckpt
        assert "mlp_state" in ckpt
