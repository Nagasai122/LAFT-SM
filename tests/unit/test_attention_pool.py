"""Unit tests for AttentionPooling and MeanPooling (laftsm.models.attention_pool)."""

import numpy as np
import pytest
import torch

from laftsm.models.attention_pool import AttentionPooling, MeanPooling, numpy_to_tensors


@pytest.fixture
def pool():
    p = AttentionPooling(embed_dim=8)
    torch.manual_seed(42)
    torch.nn.init.constant_(p.w.weight, 1.0)
    return p


def _make_batch(B=2, T=5, D=8):
    torch.manual_seed(0)
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.long)
    return x, mask


# ── Shape contracts ────────────────────────────────────────────────────────────

def test_output_shape():
    pool = AttentionPooling(embed_dim=8)
    x, mask = _make_batch(B=3, T=5, D=8)
    z, alpha = pool(x, mask)
    assert z.shape == (3, 8)
    assert alpha.shape == (3, 5)


def test_alpha_sums_to_one_on_real_tokens():
    pool = AttentionPooling(embed_dim=8)
    x, mask = _make_batch(B=2, T=5, D=8)
    _, alpha = pool(x, mask)
    sums = alpha.sum(dim=-1)
    assert torch.allclose(sums, torch.ones(2), atol=1e-5)


# ── Masking behaviour ──────────────────────────────────────────────────────────

def test_padding_tokens_get_zero_weight():
    pool = AttentionPooling(embed_dim=8)
    x, mask = _make_batch(B=1, T=5, D=8)
    mask[0, 3:] = 0  # last 2 tokens are padding
    _, alpha = pool(x, mask)
    assert alpha[0, 3].item() == pytest.approx(0.0, abs=1e-6)
    assert alpha[0, 4].item() == pytest.approx(0.0, abs=1e-6)


def test_alpha_sums_to_one_despite_partial_padding():
    pool = AttentionPooling(embed_dim=8)
    x, mask = _make_batch(B=1, T=6, D=8)
    mask[0, 4:] = 0
    _, alpha = pool(x, mask)
    assert alpha[0, :4].sum().item() == pytest.approx(1.0, abs=1e-5)


def test_all_padding_row_does_not_produce_nan():
    pool = AttentionPooling(embed_dim=8)
    x = torch.randn(1, 4, 8)
    mask = torch.zeros(1, 4, dtype=torch.long)  # all padding
    z, alpha = pool(x, mask)
    assert not torch.isnan(z).any()
    assert not torch.isnan(alpha).any()


# ── Gradient flow ──────────────────────────────────────────────────────────────

def test_gradient_flows_to_weight():
    pool = AttentionPooling(embed_dim=8)
    x, mask = _make_batch(B=2, T=5, D=8)
    z, _ = pool(x, mask)
    loss = z.sum()
    loss.backward()
    assert pool.w.weight.grad is not None
    assert not torch.all(pool.w.weight.grad == 0)


# ── MeanPooling ───────────────────────────────────────────────────────────────

def test_mean_pooling_shape():
    mp = MeanPooling()
    x, mask = _make_batch(B=2, T=5, D=8)
    z, alpha = mp(x, mask)   # returns (z, None) to match AttentionPooling API
    assert z.shape == (2, 8)
    assert alpha is None


def test_mean_pooling_ignores_padding():
    mp = MeanPooling()
    x = torch.zeros(1, 4, 8)
    x[0, 0] = 1.0  # only first token has signal
    mask = torch.zeros(1, 4, dtype=torch.long)
    mask[0, 0] = 1  # only first token is real
    z, _ = mp(x, mask)
    assert torch.allclose(z, torch.ones(1, 8), atol=1e-6)


# ── numpy_to_tensors bridge ───────────────────────────────────────────────────

def test_numpy_to_tensors_dtypes():
    seq = np.random.randn(3, 10, 8).astype(np.float32)
    mask = np.ones((3, 10), dtype=bool)
    x, m = numpy_to_tensors(seq, mask)
    assert x.dtype == torch.float32
    assert m.dtype == torch.long


def test_numpy_to_tensors_mask_bool_to_long():
    seq = np.zeros((1, 5, 8), dtype=np.float32)
    mask = np.array([[True, True, False, False, False]])
    _, m = numpy_to_tensors(seq, mask)
    assert m[0, 0].item() == 1
    assert m[0, 2].item() == 0


# ── Parameter count ───────────────────────────────────────────────────────────

def test_attention_pool_parameter_count():
    pool = AttentionPooling(embed_dim=100)
    n_params = sum(p.numel() for p in pool.parameters())
    assert n_params == 100, f"Expected 100 params (no bias), got {n_params}"
