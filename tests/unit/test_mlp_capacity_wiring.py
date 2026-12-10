"""MLP dropout and hidden widths reach the trained model (laftsm.training.trainer, laftsm.config).

1. A checkpoint saved without these keys reconstructs at 128/64/0.3, the MLPClassifier defaults.
2. build_train_config(mlp_dropout=..., mlp_hidden1=..., mlp_hidden2=...) changes what is trained and saved, not only
   what the configuration records.
"""
from __future__ import annotations

import numpy as np
import torch

from laftsm.config import FASTTEXT_DIM, build_train_config
from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.mlp_classifier import MLPClassifier, ModelWrapper
from laftsm.training.trainer import load_checkpoint, train


def _mlp_shape(mlp: MLPClassifier) -> tuple[int, int, float]:
    """(hidden1, hidden2, dropout_p) read directly off the constructed
    nn.Sequential -- net = [Linear(in,h1), BN, ReLU, Dropout(p), Linear(h1,h2), ReLU, Linear(h2,1)]."""
    return mlp.net[0].out_features, mlp.net[4].out_features, mlp.net[3].p


def test_load_checkpoint_defaults_match_pre_change_hardcoded_shape(tmp_path):
    pooler = AttentionPooling()
    mlp = MLPClassifier()  # class defaults: hidden1=128, hidden2=64, dropout=0.3
    ckpt_path = tmp_path / "legacy_checkpoint.pt"
    torch.save({
        "pooler_state": pooler.state_dict(),
        "mlp_state": mlp.state_dict(),
        "config": {},  # pre-existing checkpoint: no MLP_HIDDEN_1/2/MLP_DROPOUT keys
        "val_auc": 0.99,
    }, ckpt_path)

    loaded = load_checkpoint(str(ckpt_path), device="cpu")
    h1, h2, p = _mlp_shape(loaded["mlp"])
    assert (h1, h2, p) == (128, 64, 0.3)


def test_train_threads_custom_hidden_and_dropout_through_to_saved_checkpoint(tmp_path):
    np.random.seed(42)
    N_train, N_val, T, D = 40, 16, 8, FASTTEXT_DIM
    X_train = np.random.randn(N_train, T, D).astype(np.float32)
    X_val = np.random.randn(N_val, T, D).astype(np.float32)
    mask_train = np.ones((N_train, T), dtype=bool)
    mask_val = np.ones((N_val, T), dtype=bool)
    y_train = np.array([0] * (N_train // 2) + [1] * (N_train // 2), dtype=np.float32)
    y_val = np.array([0] * (N_val // 2) + [1] * (N_val // 2), dtype=np.float32)

    cfg = build_train_config(
        pool_type="attention", use_mixup=False, model_subdir="capacity_smoke", device="cpu",
        mlp_dropout=0.15, mlp_hidden1=96, mlp_hidden2=48,
    )
    cfg["MAX_EPOCHS"] = 2
    cfg["BATCH_SIZE"] = 16
    cfg["PATIENCE"] = 10
    cfg["MODEL_DIR"] = str(tmp_path / "capacity_smoke")

    assert cfg["MLP_DROPOUT"] == 0.15
    assert cfg["MLP_HIDDEN_1"] == 96
    assert cfg["MLP_HIDDEN_2"] == 48

    model = ModelWrapper(AttentionPooling(), MLPClassifier(), device="cpu")
    result = train(
        model=model,
        train_data={"X": X_train, "mask": mask_train, "y": y_train},
        val_data={"X": X_val, "mask": mask_val, "y": y_val},
        config=cfg,
    )

    # The freshly-trained mlp object returned by train() itself must already
    # have the custom shape (train() reconstructs from config, ignoring the
    # placeholder `model` argument, matching test_trainer_detach.py's
    # established convention).
    h1, h2, p = _mlp_shape(result["mlp"])
    assert (h1, h2, p) == (96, 48, 0.15)

    # And the round-trip through the saved checkpoint must reproduce it --
    # this is the property that actually matters for a sensitivity sweep,
    # since every downstream evaluation script reloads via load_checkpoint().
    loaded = load_checkpoint(result["best_path"], device="cpu")
    h1r, h2r, pr = _mlp_shape(loaded["mlp"])
    assert (h1r, h2r, pr) == (96, 48, 0.15)
