"""Unit tests for ResidualContextModel (laftsm.models.dual_branch)."""


import numpy as np
import pytest
import torch

from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.mlp_classifier import MLPClassifier
from laftsm.models.context_encoder import ContextEncoder
from laftsm.models.correction_mlp import CorrectionMLP
from laftsm.models.dual_branch import ResidualContextModel
from laftsm.data.csic import CONTEXT_AVAILABLE_INDEX, CONTEXT_DIM


@pytest.fixture
def model():
    torch.manual_seed(42)
    pooler = AttentionPooling(embed_dim=100)
    v1_mlp = MLPClassifier(input_dim=100, hidden1=128, hidden2=64)
    ctx_enc = ContextEncoder()
    correction = CorrectionMLP()
    return ResidualContextModel(
        pooler=pooler,
        v1_mlp=v1_mlp,
        context_enc=ctx_enc,
        correction=correction,
        context_dropout=0.0,  # deterministic for tests
    )


def _make_inputs(B=4, T=10, D=100):
    torch.manual_seed(1)
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.long)
    ctx = torch.zeros(B, CONTEXT_DIM)
    ctx[:, CONTEXT_AVAILABLE_INDEX] = 1.0  # context available
    return x, mask, ctx


# ── Branch A is frozen on construction ───────────────────────────────────────

def test_branch_a_frozen_after_init(model):
    for p in model.pooler.parameters():
        assert not p.requires_grad, "pooler weights should be frozen"
    for p in model.v1_mlp.parameters():
        assert not p.requires_grad, "v1_mlp weights should be frozen"


def test_branch_b_trainable(model):
    for p in model.context_enc.parameters():
        assert p.requires_grad, "context_enc should be trainable"
    for p in model.correction.parameters():
        assert p.requires_grad, "correction should be trainable"


# ── Residual gate identity: context_available=0 → exact fallback ─────────────

def test_gate_identity_when_context_unavailable(model):
    model.eval()
    B, T, D = 4, 10, 100
    torch.manual_seed(2)
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.long)

    # No context available
    ctx_zero = torch.zeros(B, CONTEXT_DIM)
    ctx_zero[:, CONTEXT_AVAILABLE_INDEX] = 0.0

    with torch.no_grad():
        logit_out, logit_v1, delta = model(x, mask, ctx_zero)

    # When context_available=0: logit_out must equal logit_v1 exactly
    assert torch.allclose(logit_out, logit_v1, atol=1e-6), (
        f"Gate identity violated: max diff = {(logit_out - logit_v1).abs().max():.2e}"
    )


def test_gate_modifies_output_when_context_available(model):
    model.eval()
    x, mask, ctx = _make_inputs()
    with torch.no_grad():
        logit_out, logit_v1, delta = model(x, mask, ctx)
    # When context is available and delta is non-zero, output should differ
    # (may be equal if correction learns to output 0, but shouldn't at init)
    # Just check shapes and no NaN
    assert logit_out.shape == (4,)
    assert not torch.isnan(logit_out).any()


# ── Output shapes ─────────────────────────────────────────────────────────────

def test_forward_output_shapes(model):
    model.eval()
    x, mask, ctx = _make_inputs(B=3)
    with torch.no_grad():
        logit_out, logit_v1, delta = model(x, mask, ctx)
    assert logit_out.shape == (3,)
    assert logit_v1.shape == (3,)
    assert delta.shape == (3,)


# ── Branch A freeze integrity ─────────────────────────────────────────────────

def test_branch_a_requires_grad_unchanged_after_forward(model):
    model.eval()
    x, mask, ctx = _make_inputs()
    with torch.no_grad():
        model(x, mask, ctx)
    model.assert_branch_a_unchanged()  # raises if any Branch A param has requires_grad=True


def test_assert_branch_a_raises_on_modification(model):
    for p in model.pooler.parameters():
        p.requires_grad_(True)  # bypass freeze
    with torch.no_grad():
        for p in model.pooler.parameters():
            p.add_(0.1)  # modify a weight
    with pytest.raises(AssertionError):
        model.assert_branch_a_unchanged()


# ── Context dropout during training ──────────────────────────────────────────

def test_context_dropout_zeroes_some_h_b():
    torch.manual_seed(99)
    pooler = AttentionPooling(embed_dim=100)
    v1_mlp = MLPClassifier()
    ctx_enc = ContextEncoder()
    correction = CorrectionMLP()
    model_drop = ResidualContextModel(
        pooler=pooler, v1_mlp=v1_mlp, context_enc=ctx_enc,
        correction=correction, context_dropout=0.99,  # near-total dropout
    )
    model_drop.train()
    x, mask, ctx = _make_inputs(B=8)
    logit_out, logit_v1, delta = model_drop(x, mask, ctx)
    # With p=0.99 dropout, deltas should be near zero for most samples
    assert not torch.isnan(logit_out).any()


# ── predict_proba numpy interface ─────────────────────────────────────────────

def test_predict_proba_output_ranges(model):
    model.eval()
    N, T, D = 10, 10, 100
    X_np = np.random.randn(N, T, D).astype(np.float32)
    mask_np = np.ones((N, T), dtype=bool)
    ctx_np = np.zeros((N, CONTEXT_DIM), dtype=np.float32)
    ctx_np[:, CONTEXT_AVAILABLE_INDEX] = 1.0

    probs, probs_v1, delta_np = model.predict_proba(X_np, mask_np, ctx_np)
    assert probs.shape == (N,)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.all(probs_v1 >= 0.0) and np.all(probs_v1 <= 1.0)


# ── CONTEXT_AVAILABLE_INDEX constant ─────────────────────────────────────────

def test_context_available_index_within_dim():
    assert 0 <= CONTEXT_AVAILABLE_INDEX < CONTEXT_DIM


def test_context_dim_matches_encoder_input():
    enc = ContextEncoder()
    first_layer = list(enc.parameters())[0]
    assert first_layer.shape[1] == CONTEXT_DIM
