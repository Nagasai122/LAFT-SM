"""Metrics for V4: per-window evaluation, forgetting, and transfer."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def eval_window(
    wrapper,
    ft_model,
    window_df: pd.DataFrame,
    window_id: str = "W?",
    strategy: str = "unknown",
    seed: int = 42,
) -> dict:
    """Evaluate model on a window DataFrame.

    Returns a flat dict of metrics including per-family detection rates.
    """
    from laftsm.models.fasttext_embedder import build_padding_mask, get_sequence_matrix
    from laftsm.models.tokeniser import tokenize_sql
    from sklearn.metrics import roc_auc_score

    if len(window_df) == 0:
        return {"window_id": window_id, "strategy": strategy, "seed": seed}

    toks = [tokenize_sql(q) for q in window_df["query"]]
    X    = get_sequence_matrix(toks, ft_model)
    M    = build_padding_mask(toks)
    probs = wrapper.predict_proba(X, M)
    preds = (probs >= 0.5).astype(int)
    y     = window_df["label"].values.astype(int)

    result: dict = {"window_id": window_id, "strategy": strategy, "seed": seed,
                    "n_total": len(y), "n_mal": int(y.sum()), "n_ben": int((y == 0).sum())}

    benign_mask = y == 0
    mal_mask    = y == 1

    # Overall AUC
    try:
        result["auc"] = round(float(roc_auc_score(y, probs)), 4)
    except Exception:
        result["auc"] = float("nan")

    # FPR on benign
    if benign_mask.sum() > 0:
        result["fpr"] = round(float(preds[benign_mask].mean()), 4)

    # Overall detection rate (malicious recall)
    if mal_mask.sum() > 0:
        result["dr"] = round(float(preds[mal_mask].mean()), 4)
        result["tpr"] = result["dr"]

    # Per-family detection rates
    for fam in window_df["attack_family"].unique():
        if fam == "Benign":
            continue
        fam_mask = (window_df["attack_family"].values == fam) & mal_mask
        if fam_mask.sum() > 0:
            key = "dr_" + fam.lower().replace("-", "_").replace(" ", "_")
            result[key] = round(float(preds[fam_mask].mean()), 4)

    return result


def compute_forgetting(
    baseline: dict,   # metrics at first observation of a window
    current: dict,    # metrics at a later time on the same window
) -> dict:
    """Return forgetting for a single window.

    forgetting > 0  → performance degraded
    forgetting < 0  → performance improved (backward transfer)
    """
    b_dr  = baseline.get("dr",  float("nan"))
    c_dr  = current.get("dr",   float("nan"))
    b_fpr = baseline.get("fpr", float("nan"))
    c_fpr = current.get("fpr",  float("nan"))

    return {
        "window_id":    baseline.get("window_id"),
        "strategy":     current.get("strategy"),
        "seed":         current.get("seed"),
        "baseline_dr":  b_dr,
        "current_dr":   c_dr,
        "forgetting_dr": float(b_dr - c_dr) if not (np.isnan(b_dr) or np.isnan(c_dr)) else float("nan"),
        "baseline_fpr": b_fpr,
        "current_fpr":  c_fpr,
        "fpr_change":   float(c_fpr - b_fpr) if not (np.isnan(b_fpr) or np.isnan(c_fpr)) else float("nan"),
    }


