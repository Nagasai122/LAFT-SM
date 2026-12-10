"""The `markers_np` parameter of laftsm.gate.ood.extract_features.

Verifies that (a) markers_np=None gives the features of a pooling-only (100-d) wrapper bit for bit, and (b) a
marker-fused (108-d) wrapper with markers_np gives a correctly widened z_fused and h1.
"""
import numpy as np
import torch

from laftsm.gate.ood import extract_features
from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.mlp_classifier import ModelWrapper, MLPClassifier


def _dummy_inputs(n=6, t=5, d=100):
    X = np.random.default_rng(0).normal(size=(n, t, d)).astype(np.float32)
    M = np.ones((n, t), dtype=bool)
    return X, M


def test_markers_none_matches_bare_z_behaviour():
    torch.manual_seed(0)
    pooler = AttentionPooling(100)
    mlp = MLPClassifier(input_dim=100)  # Config-B-shaped: no markers
    wrapper = ModelWrapper(pooler, mlp, device="cpu")
    X, M = _dummy_inputs()

    feats = extract_features(wrapper, X, M, markers_np=None)

    assert set(feats.keys()) == {"z", "z_fused", "h1", "logit", "prob"}
    assert feats["z"].shape == (6, 100)
    # markers_np=None: z_fused must be an exact alias/copy of z.
    assert np.array_equal(feats["z_fused"], feats["z"])
    assert feats["h1"].shape == (6, 128)

    # Sanity: h1/logit are actually derived from z_fused==z (i.e. calling the
    # real mlp/h1_net on z reproduces feats exactly) -- catches a regression
    # where markers_np's presence silently changes the no-markers path.
    with torch.no_grad():
        z_t = torch.tensor(feats["z"], dtype=torch.float32)
        expected_logit = mlp(z_t).numpy()
    assert np.allclose(feats["logit"], expected_logit, atol=1e-6)


def test_markers_supplied_widens_z_fused_and_does_not_crash():
    torch.manual_seed(0)
    pooler = AttentionPooling(100)
    mlp = MLPClassifier(input_dim=108)  # Config-C-shaped: 100 + 8 markers
    wrapper = ModelWrapper(pooler, mlp, device="cpu")
    X, M = _dummy_inputs()
    markers = np.random.default_rng(1).integers(0, 2, size=(6, 8)).astype(np.float32)

    feats = extract_features(wrapper, X, M, markers_np=markers)

    assert feats["z"].shape == (6, 100)
    assert feats["z_fused"].shape == (6, 108)
    assert np.array_equal(feats["z_fused"][:, :100], feats["z"])
    assert np.array_equal(feats["z_fused"][:, 100:], markers)
    assert feats["h1"].shape == (6, 128)
    assert np.isfinite(feats["logit"]).all()


def test_markers_supplied_but_wrapper_is_config_b_shaped_crashes_clearly():
    """Calling extract_features with markers_np on a 100-d (Config B) wrapper
    produces a 108-wide z_fused that the 100-d-expecting mlp cannot consume --
    this must fail loudly (shape mismatch), not silently misbehave, so a
    caller can never accidentally mix a Config B checkpoint with a Config C
    marker array."""
    torch.manual_seed(0)
    pooler = AttentionPooling(100)
    mlp = MLPClassifier(input_dim=100)  # Config-B-shaped
    wrapper = ModelWrapper(pooler, mlp, device="cpu")
    X, M = _dummy_inputs()
    markers = np.zeros((6, 8), dtype=np.float32)

    import pytest
    with pytest.raises(RuntimeError):
        extract_features(wrapper, X, M, markers_np=markers)
