"""Out-of-distribution scores of a trained model.

Features of a frozen model (extract_features) and four scores on them:
  1. MSP       maximum softmax probability, max(p, 1 - p)
  2. Energy    log(1 + exp(|logit|)); higher means more in-distribution
  3. Mahal-z   Mahalanobis distance on the 100-d pooled representation
  4. Mahal-zh1 Mahalanobis distance on the pooled representation and the 128-d first hidden layer (228-d)
auroc_fpr95 gives the AUROC and the FPR at 95% TPR of a score.

The Mahalanobis estimator is fit on the ID *training* set (class-conditional
means + shared tied covariance), following Lee et al. NeurIPS 2018.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from laftsm.models.attention_pool import numpy_to_tensors
from laftsm.models.mlp_classifier import ModelWrapper


# ── Feature extractor ─────────────────────────────────────────────────────────

@torch.no_grad()
def extract_features(
    wrapper: ModelWrapper,
    X_np:    np.ndarray,
    mask_np: np.ndarray,
    markers_np: np.ndarray | None = None,
    batch_size: int = 1024,
) -> Dict[str, np.ndarray]:
    """Extract z (100-d pooled), z_fused, h1 (first hidden), logit, and prob
    from a frozen model.

    ModelWrapper.mlp.net is nn.Sequential; h1 = net[:3](z_fused) — post-BN
    post-ReLU, no Dropout so it's stable across eval passes.

    markers_np: optional (N, MARKER_DIM) marker array. When
    given, the representation fed to BOTH h1_net and wrapper.mlp is
    concat([z, markers]) instead of bare z -- required for a marker-fused
    (Config C) wrapper, whose mlp.net[0] expects FASTTEXT_DIM+MARKER_DIM
    and would otherwise raise a shape mismatch. markers_np=None (default)
    uses z alone (tests/unit/test_ood_detector_markers.py).

    Returns an additional "z_fused" key: concat([z, markers]) when
    markers_np is given, else an alias for "z" -- downstream Mahalanobis
    fitting keys off "z_fused" so the same calling code works for both a
    Config B (100-d) and a Config C (108-d) wrapper.
    """
    device = wrapper.device
    # Slice up to first ReLU (indices 0-2: Linear, BatchNorm1d, ReLU). Built
    # once here (not per-batch): it only references wrapper.mlp.net's
    # existing sub-modules, and its expected input width is fixed for the
    # whole call by whether markers_np was given, not by batch content.
    h1_net = torch.nn.Sequential(*list(wrapper.mlp.net.children())[:3]).to(device)
    h1_net.eval()
    wrapper.pooler.eval()
    wrapper.mlp.eval()

    zs, z_fused_list, h1s, logits = [], [], [], []
    N = X_np.shape[0]
    for start in range(0, N, batch_size):
        end  = min(N, start + batch_size)
        x_t, m_t = numpy_to_tensors(X_np[start:end], mask_np[start:end], device=device)
        z, _  = wrapper.pooler(x_t, m_t)   # (B, 100)
        z_np  = z.cpu().numpy()
        if markers_np is not None:
            z_fused_np = np.concatenate([z_np, markers_np[start:end]], axis=1)
        else:
            z_fused_np = z_np
        z_fused_t = torch.tensor(z_fused_np, dtype=torch.float32, device=device)
        h1    = h1_net(z_fused_t)            # (B, 128)
        logit = wrapper.mlp(z_fused_t)       # (B,)
        zs.append(z_np)
        z_fused_list.append(z_fused_np)
        h1s.append(h1.cpu().numpy())
        logits.append(logit.cpu().numpy())

    logit_all = np.concatenate(logits, axis=0)
    return {
        "z":       np.concatenate(zs,          axis=0),
        "z_fused": np.concatenate(z_fused_list, axis=0),
        "h1":      np.concatenate(h1s,         axis=0),
        "logit":   logit_all,
        "prob":    1.0 / (1.0 + np.exp(-logit_all)),
    }


# ── Mahalanobis estimator ─────────────────────────────────────────────────────

class MahalanobisEstimator:
    """Class-conditional Mahalanobis distance with tied covariance.

    fit(features, labels) — labels are binary (0/1)
    score(features)       — returns ID-score = -min_class MD^2 (higher = more ID)
    """

    def __init__(self, reg: float = 1e-4) -> None:
        self.reg = reg        # regularisation added to diagonal of Σ
        self.means_: dict     = {}
        self.prec_: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "MahalanobisEstimator":
        classes = np.unique(labels.astype(int))
        n, d    = features.shape
        # Class-conditional means
        self.means_ = {c: features[labels == c].mean(axis=0) for c in classes}
        # Shared (pooled) covariance
        cov = np.zeros((d, d), dtype=np.float64)
        for c in classes:
            diff = (features[labels == c] - self.means_[c]).astype(np.float64)
            cov += diff.T @ diff
        cov /= n
        cov += self.reg * np.eye(d)
        self.prec_ = np.linalg.inv(cov)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return ID-likeness score: -min_class( (x-μ_c)^T Σ^{-1} (x-μ_c) ).

        More negative = farther from all classes = more OOD.
        More positive (less negative) = close to some class = more ID.
        """
        f   = features.astype(np.float64)
        mds = []
        for c, mu in self.means_.items():
            diff = f - mu.astype(np.float64)          # (N, d)
            md2  = (diff @ self.prec_ * diff).sum(axis=1)  # (N,)
            mds.append(md2)
        min_md2 = np.minimum(*mds) if len(mds) == 2 else mds[0]
        scores = -min_md2   # negate: higher = more ID
        # Guard against degenerate infs from numerical issues
        finite_mask = np.isfinite(scores)
        if not finite_mask.all():
            scores = np.where(finite_mask, scores, np.nanmin(scores[finite_mask]))
        return scores


# ── Scoring functions ─────────────────────────────────────────────────────────

def score_msp(feats: dict) -> np.ndarray:
    """max(p, 1-p) — higher = more confident = more in-distribution."""
    p = feats["prob"]
    return np.maximum(p, 1.0 - p)


def score_energy(feats: dict, T: float = 1.0) -> np.ndarray:
    """Energy score for binary: softplus(|logit|/T) = log(1 + exp(|logit|/T)).

    Uses the numerically stable logaddexp formulation to avoid overflow.
    Higher = more in-distribution (model is confident in one direction).
    """
    return np.logaddexp(0.0, np.abs(feats["logit"]).astype(np.float64) / T)


# ── OOD metric computation ────────────────────────────────────────────────────

def auroc_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> Tuple[float, float]:
    """OOD AUROC and FPR@95TPR.

    Convention: ID label = 1, OOD label = 0.
    Higher score = more likely ID.

    Returns (auroc, fpr_at_95tpr).
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    scores = np.concatenate([id_scores,  ood_scores])
    labels = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])

    auroc = float(roc_auc_score(labels, scores))

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    # Find first threshold where TPR >= 0.95
    idx = np.searchsorted(tpr, 0.95)
    idx = min(idx, len(fpr) - 1)
    fpr95 = float(fpr[idx])

    return auroc, fpr95
