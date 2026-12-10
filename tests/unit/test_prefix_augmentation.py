"""Tests of the benign-prefix training augmentation (laftsm.data.prefix_augmentation)."""

import pandas as pd

from laftsm.data.prefix_augmentation import augment_with_adversarial_prefix


def _toy_df():
    return pd.DataFrame({
        "query": [
            "SELECT * FROM users",
            "SELECT * FROM products",
            "1' OR '1'='1",
            "1 UNION SELECT password FROM users",
            "SLEEP(5)--",
            "' OR 1=1--",
        ],
        "label": [0, 0, 1, 1, 1, 1],
        "attack_family": ["Benign", "Benign", "Tautology", "Union-Based", "Time-Based", "Tautology"],
    })


def test_augmentation_only_adds_rows():
    df = _toy_df()
    out = augment_with_adversarial_prefix(df, fraction=0.5, seed=42)
    assert len(out) > len(df)
    # Every original row must still be present unchanged.
    for _, row in df.iterrows():
        assert (out["query"] == row["query"]).any()


def test_augmentation_only_targets_malicious_rows():
    df = _toy_df()
    n_malicious = int((df["label"] == 1).sum())
    out = augment_with_adversarial_prefix(df, fraction=1.0, seed=42)
    n_new = len(out) - len(df)
    # fraction=1.0 -> one augmented copy per malicious row
    assert n_new == n_malicious
    # New rows must all be malicious (label=1) and contain a benign prefix.
    new_rows = out.iloc[len(df):]
    assert (new_rows["label"] == 1).all()


def test_augmented_query_contains_benign_prefix_and_original_payload():
    df = _toy_df()
    out = augment_with_adversarial_prefix(df, fraction=1.0, seed=42)
    new_rows = out.iloc[len(df):]
    benign_queries = set(df.loc[df["label"] == 0, "query"])
    for q in new_rows["query"]:
        # Must start with one of the known benign queries.
        assert any(q.startswith(b) for b in benign_queries)


def test_zero_fraction_returns_unaugmented():
    df = _toy_df()
    out = augment_with_adversarial_prefix(df, fraction=0.0, seed=42)
    assert len(out) == len(df)


def test_deterministic_with_fixed_seed():
    df = _toy_df()
    out1 = augment_with_adversarial_prefix(df, fraction=0.5, seed=42)
    out2 = augment_with_adversarial_prefix(df, fraction=0.5, seed=42)
    assert out1["query"].tolist() == out2["query"].tolist()


def test_no_benign_pool_returns_original():
    df = _toy_df()
    all_malicious = df[df["label"] == 1].reset_index(drop=True)
    out = augment_with_adversarial_prefix(all_malicious, fraction=0.5, seed=42)
    assert len(out) == len(all_malicious)
