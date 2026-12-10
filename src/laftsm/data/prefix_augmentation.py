"""Benign-prefix training augmentation.

A fraction of the malicious training queries gain a copy that starts with a randomly sampled benign SQL preamble, so
that the pooler keeps weight on the injection tokens when a payload is diluted by a benign prefix.
"""
from __future__ import annotations

import random

import pandas as pd


def augment_with_adversarial_prefix(
    train_df: pd.DataFrame,
    fraction: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Return train_df with extra rows: for `fraction` of malicious training
    queries, an additional augmented copy is added with a randomly sampled
    *real benign training query* prepended as a dilution prefix — mirroring
    the V5 A7 attack's benign-preamble construction, but drawn from the
    training distribution rather than a single fixed string so the pooler
    sees varied prefix lengths/content rather than memorising one preamble.

    Original rows are kept unchanged (augmentation adds rows, it does not
    replace the clean malicious samples the model must still learn).
    """
    rng = random.Random(seed)

    malicious = train_df[train_df["label"] == 1]
    benign_pool = train_df.loc[train_df["label"] == 0, "query"].tolist()
    if not benign_pool or malicious.empty:
        return train_df.reset_index(drop=True)

    n_aug = int(len(malicious) * fraction)
    sampled_idx = rng.sample(list(malicious.index), min(n_aug, len(malicious)))

    aug_rows = []
    for idx in sampled_idx:
        row = train_df.loc[idx].copy()
        prefix = rng.choice(benign_pool)
        row["query"] = f"{prefix} {row['query']}"
        aug_rows.append(row)

    aug_df = pd.DataFrame(aug_rows)
    combined = pd.concat([train_df, aug_df], ignore_index=True)
    return combined
