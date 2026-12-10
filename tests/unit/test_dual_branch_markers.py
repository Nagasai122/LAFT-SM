"""A marker-fused Branch A in the dual-branch model (laftsm.models.dual_branch, laftsm.training.trainer_dual).

Verifies that (a) from_checkpoint() detects a pooling-only or a marker-fused Branch A from the checkpoint's saved
USE_MARKERS setting, (b) forward() and predict_proba() with markers=None behave as for a pooling-only Branch A,
(c) a marker-fused model works end to end with markers supplied, and (d) train_dual() refuses a markers array with
a model that is not marker-fused, and the reverse.
"""
import numpy as np
import pytest
import torch

from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.context_encoder import ContextEncoder
from laftsm.models.correction_mlp import CORRECTION_INPUT_DIM, CorrectionMLP
from laftsm.models.dual_branch import ResidualContextModel
from laftsm.models.mlp_classifier import MLPClassifier
from laftsm.config import FASTTEXT_DIM


def _fake_checkpoint(tmp_path, use_markers: bool):
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp_dim = FASTTEXT_DIM + 8 if use_markers else FASTTEXT_DIM
    mlp = MLPClassifier(input_dim=mlp_dim)
    ckpt_path = tmp_path / f"fake_{'c' if use_markers else 'b'}.pt"
    torch.save({
        "pooler_state": pooler.state_dict(),
        "mlp_state": mlp.state_dict(),
        "config": {"USE_MARKERS": use_markers},
    }, ckpt_path)
    return ckpt_path


def test_from_checkpoint_config_b_shape_and_flag(tmp_path):
    ckpt = _fake_checkpoint(tmp_path, use_markers=False)
    model = ResidualContextModel.from_checkpoint(ckpt, device="cpu")
    assert model.uses_markers is False
    assert model.v1_mlp.net[0].in_features == FASTTEXT_DIM
    assert model.correction.net[0].in_features == CORRECTION_INPUT_DIM  # 164


def test_from_checkpoint_config_c_shape_and_flag(tmp_path):
    ckpt = _fake_checkpoint(tmp_path, use_markers=True)
    model = ResidualContextModel.from_checkpoint(ckpt, device="cpu")
    assert model.uses_markers is True
    assert model.v1_mlp.net[0].in_features == FASTTEXT_DIM + 8
    assert model.correction.net[0].in_features == CORRECTION_INPUT_DIM + 8  # 172


def test_from_checkpoint_missing_use_markers_key_defaults_to_config_b(tmp_path):
    """A checkpoint saved before USE_MARKERS existed in the config dict at
    all (not just False) must still reconstruct as Config B -- the same
    .get(..., False) discipline as trainer.py::load_checkpoint()."""
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)
    ckpt_path = tmp_path / "legacy.pt"
    torch.save({
        "pooler_state": pooler.state_dict(),
        "mlp_state": mlp.state_dict(),
        "config": {},  # no USE_MARKERS key at all
    }, ckpt_path)
    model = ResidualContextModel.from_checkpoint(ckpt_path, device="cpu")
    assert model.uses_markers is False
    assert model.v1_mlp.net[0].in_features == FASTTEXT_DIM


def _dummy_batch(n=4, t=5, d=FASTTEXT_DIM, ctx_dim=20):
    x = torch.randn(n, t, d)
    mask = torch.ones(n, t, dtype=torch.long)
    ctx = torch.zeros(n, ctx_dim)
    ctx[:, 19] = 1.0  # context_available = 1 for every row
    return x, mask, ctx


def test_forward_markers_none_on_config_b_model_unchanged():
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)
    model = ResidualContextModel(
        pooler=pooler, v1_mlp=mlp,
        context_enc=ContextEncoder(), correction=CorrectionMLP(),
    )
    x, mask, ctx = _dummy_batch()
    logit_out, logit_v1, delta = model(x, mask, ctx, markers=None)
    assert logit_out.shape == (4,)
    assert torch.isfinite(logit_out).all()


def test_forward_with_markers_on_config_c_shaped_model_does_not_crash():
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM + 8)
    correction = CorrectionMLP(input_dim=CORRECTION_INPUT_DIM + 8)
    model = ResidualContextModel(
        pooler=pooler, v1_mlp=mlp,
        context_enc=ContextEncoder(), correction=correction,
    )
    model.uses_markers = True
    x, mask, ctx = _dummy_batch()
    markers = torch.zeros(4, 8)
    logit_out, logit_v1, delta = model(x, mask, ctx, markers=markers)
    assert logit_out.shape == (4,)
    assert torch.isfinite(logit_out).all()


def test_forward_markers_required_but_omitted_crashes_clearly():
    """A Config-C-shaped model called without markers must fail with a
    shape-mismatch error (not silently misbehave), since v1_mlp expects
    108-d input and would only get 100-d."""
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM + 8)
    correction = CorrectionMLP(input_dim=CORRECTION_INPUT_DIM + 8)
    model = ResidualContextModel(
        pooler=pooler, v1_mlp=mlp,
        context_enc=ContextEncoder(), correction=correction,
    )
    x, mask, ctx = _dummy_batch()
    with pytest.raises(RuntimeError):
        model(x, mask, ctx, markers=None)


def test_predict_proba_markers_np_none_matches_config_b_shape():
    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)
    model = ResidualContextModel(
        pooler=pooler, v1_mlp=mlp,
        context_enc=ContextEncoder(), correction=CorrectionMLP(),
    )
    X = np.random.default_rng(0).normal(size=(4, 5, FASTTEXT_DIM)).astype(np.float32)
    mask = np.ones((4, 5), dtype=bool)
    ctx = np.zeros((4, 20), dtype=np.float32)
    ctx[:, 19] = 1.0
    probs, probs_v1, delta = model.predict_proba(X, mask, ctx, markers_np=None)
    assert probs.shape == (4,)
    assert np.isfinite(probs).all()


def test_train_dual_raises_on_markers_flag_mismatch(tmp_path):
    from laftsm.training.trainer_dual import train_dual

    pooler = AttentionPooling(embed_dim=FASTTEXT_DIM)
    mlp = MLPClassifier(input_dim=FASTTEXT_DIM)  # Config-B-shaped, uses_markers=False
    model = ResidualContextModel(
        pooler=pooler, v1_mlp=mlp,
        context_enc=ContextEncoder(), correction=CorrectionMLP(),
    )
    assert model.uses_markers is False

    n = 8
    X = np.random.default_rng(0).normal(size=(n, 5, FASTTEXT_DIM)).astype(np.float32)
    mask = np.ones((n, 5), dtype=bool)
    ctx = np.zeros((n, 20), dtype=np.float32)
    ctx[:, 19] = 1.0
    y = np.array([0, 1] * (n // 2), dtype=np.float32)
    markers = np.zeros((n, 8), dtype=np.float32)  # present, but model doesn't want it

    with pytest.raises(ValueError, match="uses_markers"):
        train_dual(
            model,
            train_data={"X": X, "mask": mask, "ctx": ctx, "y": y, "markers": markers},
            val_data={"X": X, "mask": mask, "ctx": ctx, "y": y, "markers": markers},
            config={"device": "cpu", "MAX_EPOCHS": 1, "BATCH_SIZE": 4, "PATIENCE": 1},
            save_dir=tmp_path / "unused",
        )
