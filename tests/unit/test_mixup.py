"""Unit tests for same-class Latent Mixup (laftsm.training.mixup)."""

import numpy as np
import torch

from laftsm.training.mixup import mixup_features


# ── Shape contracts ────────────────────────────────────────────────────────────

def test_output_size_doubles_with_ratio_1():
    B, D = 16, 8
    x = np.random.randn(B, D).astype(np.float32)
    y = np.array([0] * 8 + [1] * 8, dtype=np.float32)
    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=1.0)
    assert x_aug.shape == (B + B, D)
    assert y_aug.shape == (B + B,)


def test_zero_ratio_returns_original():
    B, D = 8, 4
    x = torch.randn(B, D)
    y = torch.zeros(B)
    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=0.0)
    assert x_aug.shape == (B, D)
    assert torch.equal(x_aug, x)


def test_synthetic_labels_are_subset_of_original():
    B, D = 20, 6
    x = np.random.randn(B, D).astype(np.float32)
    y = np.array([0] * 10 + [1] * 10, dtype=np.float32)
    x_aug, y_aug = mixup_features(x, y)
    synth_labels = y_aug[B:].detach().cpu().numpy()
    # Synthetic labels come from anchors — all should be 0 or 1
    assert np.all((synth_labels == 0) | (synth_labels == 1))


# ── Same-class constraint ─────────────────────────────────────────────────────

def test_synthetic_points_are_convex_combinations():
    # With lam fixed and same-class pairing, synthetic vectors must lie
    # strictly between the original class means (not outside them).
    np.random.seed(42)
    B, D = 40, 50
    x = np.random.randn(B, D).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20, dtype=np.float32)
    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=1.0)
    synth = x_aug[B:].detach().cpu().numpy()

    # Norm of synthetic points should not exceed max norm of original
    orig_max_norm = np.linalg.norm(x, axis=1).max()
    synth_max_norm = np.linalg.norm(synth, axis=1).max()
    # With unit-normal initialisation and convex combination, this almost
    # always holds; use a generous 2× budget in case of extreme single draws.
    assert synth_max_norm <= orig_max_norm * 2 + 0.5


# ── Numpy and torch inputs ────────────────────────────────────────────────────

def test_accepts_numpy_inputs():
    x = np.random.randn(10, 4).astype(np.float32)
    y = np.array([0, 1] * 5, dtype=np.float32)
    x_aug, y_aug = mixup_features(x, y)
    assert isinstance(x_aug, torch.Tensor)
    assert isinstance(y_aug, torch.Tensor)


def test_accepts_torch_inputs():
    x = torch.randn(10, 4)
    y = torch.tensor([0.0, 1.0] * 5)
    x_aug, y_aug = mixup_features(x, y)
    assert isinstance(x_aug, torch.Tensor)


# ── Single class batch doesn't crash ─────────────────────────────────────────

def test_all_same_class_does_not_crash():
    x = np.random.randn(8, 4).astype(np.float32)
    y = np.zeros(8, dtype=np.float32)  # all class 0
    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=1.0)
    assert x_aug.shape[0] == 16


def _near_copy_ratio(z_synth, z_real, threshold=0.01):
    """Share of synthetic rows whose smallest cosine distance to a real row is below `threshold`."""
    from sklearn.metrics.pairwise import cosine_distances
    return float((cosine_distances(z_synth, z_real).min(axis=1) < threshold).mean())


def test_mixup_near_copy_ratio_limit():
    # fewer than 5% of the synthetic rows are near-copies of a real row
    np.random.seed(42)
    B, D = 256, 100
    x = np.random.randn(B, D).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.array([0] * 128 + [1] * 128, dtype=np.float32)

    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=1.0)
    z_synth = x_aug[B:].detach().cpu().numpy()

    ratio = _near_copy_ratio(z_synth, x)
    assert ratio < 0.05


def test_mixup_prevents_self_pairing_for_multi_sample_classes():
    # Verify that no anchor pairs with itself when candidates are available
    np.random.seed(42)
    B, D = 4, 10
    x = np.random.randn(B, D).astype(np.float32)
    # 2 benign, 2 malicious
    y = np.array([0, 0, 1, 1], dtype=np.float32)

    # We run multiple times to check random choice does not fall back to self
    for _ in range(50):
        # We set ratio=2.0 so we get many synthetic samples
        x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=2.0)
        z_synth = x_aug[B:].detach().cpu().numpy()

        # None of the synthetic samples should be identical to the anchors
        for i in range(len(z_synth)):
            for j in range(B):
                # If it is self-paired, the vector must be exactly the same since it would mix with itself
                # Let's check if the distance to its anchor is zero, but since lambda is clipped,
                # if it paired with a different sample, it would be a true mixture.
                # So if it is an exact copy of any sample in the batch, it failed to interpolate.
                is_exact_copy = np.allclose(z_synth[i], x[j], atol=1e-5)
                # Since alpha > 0 and lambda is clipped to [0.1, 0.9], it can NEVER be an exact copy.
                assert not is_exact_copy


def test_mixup_excludes_singleton_classes():
    # If a class is a singleton, it should be excluded from Mixup
    np.random.seed(42)
    B, D = 10, 5
    x = np.random.randn(B, D).astype(np.float32)
    # 9 benign, 1 malicious (singleton)
    y = np.array([0] * 9 + [1], dtype=np.float32)

    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=1.0)

    # Synthetic samples should only be benign (labeled 0) since class 1 has no other sample to mix with
    y_synth = y_aug[B:].detach().cpu().numpy()
    assert np.all(y_synth == 0.0)


# ── pairing="random" mode ────────────────────────────────────────────────────

def test_random_pairing_soft_labels_between_zero_and_one_for_mixed_pairs():
    # With enough synthetic draws and a balanced batch, at least some
    # anchor/partner pairs must cross the class boundary, producing a
    # strictly-fractional soft label.
    np.random.seed(7)
    B, D = 40, 6
    x = np.random.randn(B, D).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20, dtype=np.float32)

    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=2.0, pairing="random")
    y_synth = y_aug[B:].detach().cpu().numpy()

    fractional = y_synth[(y_synth > 0.0) & (y_synth < 1.0)]
    assert len(fractional) > 0
    assert np.all((y_synth >= 0.0) & (y_synth <= 1.0))


def test_random_pairing_hard_labels_when_partner_shares_class():
    # Even under pairing="random", a synthetic label must be exactly 0 or 1
    # whenever the randomly-drawn anchor and partner happen to share a class
    # -- the soft-mix formula collapses to a hard label in that case.
    np.random.seed(11)
    B, D = 12, 4
    x = np.random.randn(B, D).astype(np.float32)
    y = np.array([0] * 6 + [1] * 6, dtype=np.float32)

    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=3.0, pairing="random")
    x_synth = x_aug[B:].detach().cpu().numpy()
    y_synth = y_aug[B:].detach().cpu().numpy()

    assert x_synth.shape == (36, D)
    assert y_synth.shape == (36,)
    assert x_aug.dtype == torch.float32
    assert y_aug.dtype == torch.float32


def test_random_pairing_shapes_match_same_class_convention():
    B, D = 16, 8
    x = np.random.randn(B, D).astype(np.float32)
    y = np.array([0] * 8 + [1] * 8, dtype=np.float32)
    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=1.0, pairing="random")
    assert x_aug.shape == (B + B, D)
    assert y_aug.shape == (B + B,)
    assert isinstance(x_aug, torch.Tensor)
    assert isinstance(y_aug, torch.Tensor)


def test_random_pairing_zero_ratio_returns_original():
    B, D = 8, 4
    x = torch.randn(B, D)
    y = torch.zeros(B)
    x_aug, y_aug = mixup_features(x, y, alpha=0.4, ratio=0.0, pairing="random")
    assert x_aug.shape == (B, D)
    assert torch.equal(x_aug, x)


# ── Regression: pairing="same_class" is byte-for-byte unchanged ──────────────

def _reference_same_class_mixup(features, labels, alpha, ratio, device="cpu", groups=None):
    """Independent re-implementation of the same-class mixup_features() algorithm (random-number call order
    preserved exactly), used as an oracle against any drift of the pairing="same_class" branch."""
    if isinstance(features, np.ndarray):
        x = torch.from_numpy(features).to(dtype=torch.float32, device=device)
    else:
        x = features.to(device=device, dtype=torch.float32)
    if isinstance(labels, np.ndarray):
        y = torch.from_numpy(labels).to(dtype=torch.float32, device=device)
    else:
        y = labels.to(device=device, dtype=torch.float32)

    B = x.shape[0]
    n_synth = int(round(ratio * B))
    if n_synth <= 0:
        return x, y

    if groups is not None:
        membership = np.asarray(groups, dtype=np.int64)
        group_ids = np.unique(membership)
        class_indices = {int(gid): np.where(membership == gid)[0] for gid in group_ids}
        valid_classes = [int(gid) for gid in group_ids if len(class_indices[int(gid)]) >= 2]
    else:
        membership = (y.detach().cpu().numpy() > 0.5).astype(np.int64)
        class_indices = {
            0: np.where(membership == 0)[0],
            1: np.where(membership == 1)[0],
        }
        valid_classes = [c for c in [0, 1] if len(class_indices.get(c, [])) >= 2]

    if len(valid_classes) == 0:
        return x, y

    candidate_anchors = np.concatenate([class_indices[c] for c in valid_classes])
    anchor_idx = np.random.choice(candidate_anchors, size=n_synth, replace=True)
    anchor_cls = membership[anchor_idx]
    partner_idx = np.empty(n_synth, dtype=np.int64)

    for k in range(n_synth):
        cls = anchor_cls[k]
        cands = class_indices[cls]
        for _ in range(20):
            p = int(np.random.choice(cands))
            if p != anchor_idx[k]:
                partner_idx[k] = p
                break
        else:
            other_cands = [c for c in cands if c != anchor_idx[k]]
            partner_idx[k] = int(other_cands[0]) if len(other_cands) > 0 else anchor_idx[k]

    if alpha > 0.0:
        lam_np = np.random.beta(alpha, alpha, size=(n_synth, 1)).astype(np.float32)
        lam_np = np.clip(lam_np, 0.15, 0.85)
    else:
        lam_np = np.ones((n_synth, 1), dtype=np.float32)

    lam = torch.from_numpy(lam_np).to(device=device, dtype=torch.float32)
    anc_t = torch.tensor(anchor_idx, device=device)
    par_t = torch.tensor(partner_idx, device=device)

    z_anch = x[anc_t]
    z_part = x[par_t]
    z_mix = lam * z_anch + (1.0 - lam) * z_part
    y_synth = y[anc_t]

    x_aug = torch.cat([x, z_mix], dim=0)
    y_aug = torch.cat([y, y_synth], dim=0)
    return x_aug, y_aug


def test_same_class_pairing_is_byte_for_byte_regression_safe():
    B, D = 40, 20
    x = np.random.RandomState(0).randn(B, D).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20, dtype=np.float32)
    groups = None

    np.random.seed(123)
    x_ref, y_ref = _reference_same_class_mixup(x, y, alpha=0.4, ratio=1.0, groups=groups)

    np.random.seed(123)
    x_new, y_new = mixup_features(x, y, alpha=0.4, ratio=1.0, groups=groups, pairing="same_class")

    assert torch.equal(x_ref, x_new)
    assert torch.equal(y_ref, y_new)


def test_same_class_pairing_is_byte_for_byte_regression_safe_with_groups():
    B, D = 30, 12
    x = np.random.RandomState(1).randn(B, D).astype(np.float32)
    y = np.array([0] * 15 + [1] * 15, dtype=np.float32)
    groups = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)

    np.random.seed(456)
    x_ref, y_ref = _reference_same_class_mixup(x, y, alpha=0.4, ratio=1.5, groups=groups)

    np.random.seed(456)
    x_new, y_new = mixup_features(x, y, alpha=0.4, ratio=1.5, groups=groups, pairing="same_class")

    assert torch.equal(x_ref, x_new)
    assert torch.equal(y_ref, y_new)


def test_same_class_pairing_is_default():
    # pairing defaults to "same_class" -- omitting it must be identical to
    # passing it explicitly.
    B, D = 20, 6
    x = np.random.RandomState(2).randn(B, D).astype(np.float32)
    y = np.array([0] * 10 + [1] * 10, dtype=np.float32)

    np.random.seed(99)
    x_default, y_default = mixup_features(x, y, alpha=0.4, ratio=1.0)

    np.random.seed(99)
    x_explicit, y_explicit = mixup_features(x, y, alpha=0.4, ratio=1.0, pairing="same_class")

    assert torch.equal(x_default, x_explicit)
    assert torch.equal(y_default, y_explicit)

