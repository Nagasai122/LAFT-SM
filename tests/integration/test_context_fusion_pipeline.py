"""Integration tests of the dual-branch residual context model.

Verifies:
  1. the forward pass on synthetic data;
  2. the gate: with context_available=0 the output equals the logit of Branch A;
  3. the class imbalance is corrected once: train_dual uses no WeightedRandomSampler;
  4. Branch A is unchanged by a short training run.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from laftsm.config import FASTTEXT_DIM
from laftsm.data.csic import CONTEXT_AVAILABLE_INDEX, CONTEXT_DIM
from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.mlp_classifier import MLPClassifier
from laftsm.models.context_encoder import ContextEncoder
from laftsm.models.correction_mlp import CorrectionMLP
from laftsm.models.dual_branch import ResidualContextModel


@pytest.fixture(scope="module")
def v2_model():
    torch.manual_seed(42)
    return ResidualContextModel(
        pooler=AttentionPooling(embed_dim=FASTTEXT_DIM),
        v1_mlp=MLPClassifier(input_dim=FASTTEXT_DIM),
        context_enc=ContextEncoder(),
        correction=CorrectionMLP(),
        context_dropout=0.0,
    )


@pytest.fixture(scope="module")
def synthetic_csic():
    np.random.seed(42)
    N, T, D = 40, 10, FASTTEXT_DIM
    X = np.random.randn(N, T, D).astype(np.float32)
    mask = np.ones((N, T), dtype=bool)
    ctx = np.zeros((N, CONTEXT_DIM), dtype=np.float32)
    ctx[:, CONTEXT_AVAILABLE_INDEX] = 1.0  # context present
    y = np.array([0] * 20 + [1] * 20, dtype=np.float32)
    return dict(X=X, mask=mask, ctx=ctx, y=y)


# ── Mathematical gate identity ─────────────────────────────────────────────────

def test_gate_identity_no_context(v2_model):
    v2_model.eval()
    B, T, D = 10, 10, FASTTEXT_DIM
    torch.manual_seed(7)
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.long)
    ctx_off = torch.zeros(B, CONTEXT_DIM)
    ctx_off[:, CONTEXT_AVAILABLE_INDEX] = 0.0

    with torch.no_grad():
        logit_out, logit_v1, _ = v2_model(x, mask, ctx_off)

    max_diff = (logit_out - logit_v1).abs().max().item()
    assert max_diff < 1e-6, f"Gate identity violated: max diff={max_diff:.2e}"


# ── Residual correction active when context available ────────────────────────

def test_correction_active_with_context(v2_model):
    v2_model.eval()
    B, T, D = 10, 10, FASTTEXT_DIM
    torch.manual_seed(8)
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.long)
    ctx_on = torch.zeros(B, CONTEXT_DIM)
    ctx_on[:, CONTEXT_AVAILABLE_INDEX] = 1.0

    with torch.no_grad():
        logit_out, logit_v1, delta = v2_model(x, mask, ctx_on)

    # logit_out = logit_v1 + context_available * delta
    # => logit_out - logit_v1 = delta (when context_available=1)
    diff = (logit_out - logit_v1).abs()
    delta_abs = delta.abs()
    assert torch.allclose(diff, delta_abs, atol=1e-5)


# ── predict_proba identity: context off matches the Branch A probabilities ──────────────

def test_predict_proba_v1_identity(v2_model):
    v2_model.eval()
    N, T, D = 20, 10, FASTTEXT_DIM
    np.random.seed(5)
    X = np.random.randn(N, T, D).astype(np.float32)
    mask = np.ones((N, T), dtype=bool)
    ctx = np.zeros((N, CONTEXT_DIM), dtype=np.float32)
    ctx[:, CONTEXT_AVAILABLE_INDEX] = 0.0

    probs, probs_v1, _ = v2_model.predict_proba(X, mask, ctx)
    np.testing.assert_allclose(probs, probs_v1, atol=1e-5)


# ── Double imbalance correction: trainer_dual must not use sampler ────────────

def test_trainer_dual_no_weighted_sampler():
    from laftsm.training import trainer_dual
    source = inspect.getsource(trainer_dual)
    # WeightedRandomSampler must not be used — it double-corrects with pos_weight
    assert "WeightedRandomSampler" not in source or "use_sampler=False" in source, (
        "trainer_dual.py still uses WeightedRandomSampler. "
        "This double-corrects the 1:44 imbalance when pos_weight is also set."
    )


# ── Branch A still frozen after many forward passes ───────────────────────────

def test_branch_a_unchanged_after_many_forwards(v2_model):
    v2_model.eval()
    B, T, D = 4, 10, FASTTEXT_DIM
    for _ in range(10):
        x = torch.randn(B, T, D)
        mask = torch.ones(B, T, dtype=torch.long)
        ctx = torch.zeros(B, CONTEXT_DIM)
        ctx[:, CONTEXT_AVAILABLE_INDEX] = 1.0
        with torch.no_grad():
            v2_model(x, mask, ctx)
    # Verify Branch A params still have requires_grad=False
    v2_model.assert_branch_a_unchanged()


# ── Short training loop ───────────────────────────────────────────────────────────

def test_mini_v2_training_loop(synthetic_csic, tmp_path):
    from laftsm.training.trainer_dual import train_dual

    d = synthetic_csic
    save_dir = tmp_path / "v2_model"
    cfg = {
        "SEED": 42, "device": "cpu", "LR": 3e-4, "WEIGHT_DECAY": 1e-4,
        "BATCH_SIZE": 16, "MAX_EPOCHS": 2, "PATIENCE": 10,
        "LR_PATIENCE": 5, "GRAD_CLIP": 1.0,
        "POS_WEIGHT": float((d["y"] == 0).sum()) / max((d["y"] == 1).sum(), 1),
    }

    torch.manual_seed(42)
    model = ResidualContextModel(
        pooler=AttentionPooling(embed_dim=FASTTEXT_DIM),
        v1_mlp=MLPClassifier(input_dim=FASTTEXT_DIM),
        context_enc=ContextEncoder(),
        correction=CorrectionMLP(),
        context_dropout=0.15,
    )

    result = train_dual(
        model=model,
        train_data={"X": d["X"], "mask": d["mask"], "ctx": d["ctx"], "y": d["y"]},
        val_data={"X": d["X"], "mask": d["mask"], "ctx": d["ctx"], "y": d["y"]},
        config=cfg,
        save_dir=save_dir,
    )

    # Branch A must be unchanged after training
    model.assert_branch_a_unchanged()
    assert "best_val_auc_pr" in result
    assert 0.0 <= result["best_val_auc_pr"] <= 1.0
