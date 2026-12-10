"""Per-window continual adaptation loop for V4.

Entry point: run_adaptation_loop()
  — Takes an initial (pooler, mlp), FastText model, ordered windows, and
    a strategy identifier.
  — Returns (window_metrics_df, forgetting_df).

The loop:
  1. Evaluate current model on window
  2. Collect labeled subset
  3. Compute novelty proxy OOD rate (fraction labeled from new/unseen family)
  4. Update replay buffer
  5. Apply selected update strategy
  6. Re-evaluate past windows for forgetting
"""
from __future__ import annotations

import copy
import logging

import pandas as pd
import torch

from laftsm.continual.config_continual import (
    ADAPT_LEVEL,
    BUFFER_BENIGN_FRAC,
    BUFFER_CAPACITY,
    BUFFER_STRATEGY,
    NEW_FAMILY,
)
from laftsm.continual.continual_metrics import compute_forgetting, eval_window
from laftsm.continual.memory_buffer import ReplayBuffer
from laftsm.continual.update_strategies import apply_strategy
from laftsm.continual.window_builder import StreamWindow
from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.mlp_classifier import MLPClassifier, ModelWrapper

logger = logging.getLogger(__name__)


def run_adaptation_loop(
    pooler_init: AttentionPooling,
    mlp_init: MLPClassifier,
    ft_model,
    windows: list[StreamWindow],
    strategy: str,
    adapt_level: str = ADAPT_LEVEL,
    new_family: str = NEW_FAMILY,
    seed: int = 42,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run one full continual adaptation experiment across all windows.

    Returns
    -------
    window_metrics_df : one row per window evaluation
    forgetting_df     : one row per (past_window × eval_time) pair
    """
    if config is None:
        config = {}

    device = torch.device(config.get("device", "cpu"))

    # Independent copy — experiments must not share state
    pooler = copy.deepcopy(pooler_init).to(device)
    mlp    = copy.deepcopy(mlp_init).to(device)

    buffer = ReplayBuffer(
        capacity=int(config.get("BUFFER_CAPACITY",    BUFFER_CAPACITY)),
        benign_frac=float(config.get("BUFFER_BENIGN_FRAC", BUFFER_BENIGN_FRAC)),
        strategy=config.get("BUFFER_STRATEGY", BUFFER_STRATEGY),
    )

    # Metrics stores
    all_metrics: list[dict]    = []
    first_seen:  dict[str, dict] = {}  # window_id -> metrics at first evaluation
    forgetting_rows: list[dict]  = []

    for w_idx, window in enumerate(windows):
        w_num = w_idx + 1   # 1-indexed window number

        wrapper = ModelWrapper(pooler, mlp, device=device)
        m = eval_window(wrapper, ft_model, window.df, window.window_id, strategy, seed)
        all_metrics.append(m)

        if window.window_id not in first_seen:
            first_seen[window.window_id] = m.copy()

        logger.info(
            "[%s | %s | W%d] DR=%.3f  FPR=%.3f  AUC=%.4f  n=%d",
            strategy, window.window_id, w_num,
            m.get("dr", float("nan")),
            m.get("fpr", float("nan")),
            m.get("auc", float("nan")),
            window.n_total,
        )

        mal_df = window.malicious_df
        ben_df = window.benign_df
        n_mal  = min(window.n_labeled_malicious, len(mal_df))
        n_ben  = min(window.n_labeled_benign,    len(ben_df))

        labeled_parts = []
        if n_mal > 0:
            labeled_parts.append(mal_df.sample(n=n_mal, random_state=seed))
        if n_ben > 0:
            labeled_parts.append(ben_df.sample(n=n_ben, random_state=seed))
        labeled_df = pd.concat(labeled_parts, ignore_index=True) if labeled_parts else pd.DataFrame()

        # Novelty-proxy OOD rate: fraction of labeled malicious samples from the new/unseen family.
        # Peaks at W4 when the new family first arrives with unknown patterns.
        n_novel = int((labeled_df.get("attack_family", pd.Series()) == new_family).sum()) \
                  if len(labeled_df) > 0 else 0
        ood_rate = n_novel / max(1, len(labeled_df))

        if len(labeled_df) > 0:
            buffer.add_batch(labeled_df, window.window_id)

        if len(labeled_df) >= 2:
            pooler, mlp = apply_strategy(
                pooler, mlp, ft_model,
                new_df=labeled_df,
                replay_buffer=buffer,
                strategy=strategy,
                adapt_level=adapt_level,
                config=config,
                ood_rate=ood_rate,
                abstention_rate=ood_rate,   # use same proxy for abstention
            )

        # Backward-forgetting check: re-evaluate every past window under the
        # just-updated model, to measure how much it regressed on old data.
        if w_idx > 0 and strategy != "static":
            wrapper_updated = ModelWrapper(pooler, mlp, device=device)
            for past in windows[:w_idx]:
                m_past = eval_window(
                    wrapper_updated, ft_model, past.df,
                    past.window_id, strategy, seed,
                )
                if past.window_id in first_seen:
                    row = compute_forgetting(first_seen[past.window_id], m_past)
                    row["eval_at_window"] = window.window_id
                    forgetting_rows.append(row)

    metrics_df   = pd.DataFrame(all_metrics)
    forgetting_df = pd.DataFrame(forgetting_rows) if forgetting_rows else pd.DataFrame(
        columns=["window_id", "strategy", "seed", "eval_at_window",
                 "baseline_dr", "current_dr", "forgetting_dr",
                 "baseline_fpr", "current_fpr", "fpr_change"]
    )

    return metrics_df, forgetting_df


