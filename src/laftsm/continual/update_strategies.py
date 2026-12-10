"""P0–P5 update strategies for V4 continual adaptation.

Strategy identifiers
--------------------
static           P0 — no updates
finetune         P1 — naïve fine-tune on latest labeled window only
replay           P2 — fine-tune on new samples + replay buffer
replay_mixup     P3 — P2 with Mixup augmentation
ood_replay       P4 — P2 only when drift trigger fires
ood_replay_mixup P5 — P4 with Mixup augmentation
"""
from __future__ import annotations

import copy
import logging

import numpy as np
import pandas as pd
import torch
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from laftsm.continual.config_continual import (
    ABST_RATE_THRESHOLD,
    ADAPT_LEVEL,
    CONTINUAL_BATCH,
    CONTINUAL_EPOCHS,
    CONTINUAL_GRAD_CLIP,
    CONTINUAL_LR,
    MIXUP_ALPHA,
    OOD_RATE_THRESHOLD,
)
from laftsm.models.attention_pool import AttentionPooling
from laftsm.models.fasttext_embedder import build_padding_mask, get_sequence_matrix
from laftsm.models.mlp_classifier import MLPClassifier
from laftsm.models.tokeniser import tokenize_sql
from laftsm.training.mixup import mixup_features

logger = logging.getLogger(__name__)

_MIN_SAMPLES = 4   # skip update if fewer than this many labeled samples


def _embed(df: pd.DataFrame, ft_model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    toks = [tokenize_sql(q) for q in df["query"]]
    X = get_sequence_matrix(toks, ft_model)
    M = build_padding_mask(toks)
    y = df["label"].values.astype(np.float32)
    return X, M, y


def _fine_tune(
    pooler: AttentionPooling,
    mlp: MLPClassifier,
    X: np.ndarray,
    mask: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    grad_clip: float,
    adapt_level: str,
    use_mixup: bool,
    mixup_alpha: float,
    device: torch.device,
) -> tuple[AttentionPooling, MLPClassifier]:
    """Low-epoch fine-tuning with optional Mixup and selective parameter freezing."""
    if len(y) < _MIN_SAMPLES:
        logger.debug("Skipping update — only %d samples (< %d)", len(y), _MIN_SAMPLES)
        return pooler, mlp

    # Freeze pooler if head-only adaptation
    if adapt_level == "head":
        for p in pooler.parameters():
            p.requires_grad_(False)
        train_params = list(mlp.parameters())
    else:
        for p in pooler.parameters():
            p.requires_grad_(True)
        train_params = list(pooler.parameters()) + list(mlp.parameters())

    pooler.train()
    mlp.train()

    ds = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(mask.astype(np.int64)).long(),
        torch.from_numpy(y).float(),
    )
    drop_last = len(ds) >= batch_size
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)

    optim = Adam(train_params, lr=lr, weight_decay=1e-5)
    criterion = BCEWithLogitsLoss()

    for _ in range(epochs):
        for x_seq, m_seq, y_batch in loader:
            x_seq   = x_seq.to(device)
            m_seq   = m_seq.to(device)
            y_batch = y_batch.to(device)

            z, _ = pooler(x_seq, m_seq)
            if use_mixup:
                z, y_batch = mixup_features(
                    z, y_batch, alpha=mixup_alpha, ratio=1.0, device=device
                )
            logits = mlp(z)
            loss = criterion(logits, y_batch)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, max_norm=grad_clip)
            optim.step()

    # Always restore requires_grad after update
    for p in pooler.parameters():
        p.requires_grad_(True)

    return pooler, mlp


def apply_strategy(
    pooler: AttentionPooling,
    mlp: MLPClassifier,
    ft_model,
    new_df: pd.DataFrame,
    replay_buffer,
    strategy: str,
    adapt_level: str = ADAPT_LEVEL,
    config: dict | None = None,
    ood_rate: float = 0.0,
    abstention_rate: float = 0.0,
) -> tuple[AttentionPooling, MLPClassifier]:
    """Apply strategy; return updated (pooler, mlp) deep copies."""
    if config is None:
        config = {}

    device = torch.device(config.get("device", "cpu"))
    epochs     = int(config.get("CONTINUAL_EPOCHS",    CONTINUAL_EPOCHS))
    lr         = float(config.get("CONTINUAL_LR",      CONTINUAL_LR))
    batch_size = int(config.get("CONTINUAL_BATCH",     CONTINUAL_BATCH))
    grad_clip  = float(config.get("CONTINUAL_GRAD_CLIP", CONTINUAL_GRAD_CLIP))
    alpha      = float(config.get("MIXUP_ALPHA",        MIXUP_ALPHA))
    ood_thr    = float(config.get("OOD_RATE_THRESHOLD",  OOD_RATE_THRESHOLD))
    abst_thr   = float(config.get("ABST_RATE_THRESHOLD", ABST_RATE_THRESHOLD))

    # Deep copy — never mutate caller's model
    pooler = copy.deepcopy(pooler).to(device)
    mlp    = copy.deepcopy(mlp).to(device)

    if strategy == "static":
        return pooler, mlp

    if len(new_df) == 0:
        return pooler, mlp

    # ── OOD trigger check for P4 / P5 ────────────────────────────────────────
    if strategy in ("ood_replay", "ood_replay_mixup"):
        triggered = (ood_rate > ood_thr) or (abstention_rate > abst_thr)
        if not triggered:
            logger.debug(
                "OOD trigger not fired (ood=%.3f, abst=%.3f)", ood_rate, abstention_rate
            )
            return pooler, mlp

    # ── Build training DataFrame ───────────────────────────────────────────────
    use_replay = strategy in ("replay", "replay_mixup", "ood_replay", "ood_replay_mixup")
    if use_replay and len(replay_buffer) > 0:
        replay_items = replay_buffer.sample(min(500, len(replay_buffer)))
        replay_df = pd.DataFrame(replay_items)
        if "query" in replay_df.columns and "label" in replay_df.columns:
            train_df = pd.concat([new_df, replay_df], ignore_index=True)
        else:
            train_df = new_df.copy()
    else:
        train_df = new_df.copy()

    use_mixup = strategy in ("replay_mixup", "ood_replay_mixup")

    X, M, y = _embed(train_df, ft_model)
    pooler, mlp = _fine_tune(
        pooler, mlp, X, M, y,
        epochs=epochs, lr=lr, batch_size=batch_size, grad_clip=grad_clip,
        adapt_level=adapt_level, use_mixup=use_mixup, mixup_alpha=alpha,
        device=device,
    )
    logger.debug(
        "Updated [%s] on %d samples (replay=%s, mixup=%s)",
        strategy, len(train_df), use_replay, use_mixup,
    )
    return pooler, mlp
