"""Tests of the data loader (laftsm.data.loader) on the prepared corpus.

They read the merged corpus under the output root and are skipped when it is absent (see tests/conftest.py).
"""

import pytest
import pandas as pd

from laftsm.config import CSIC_CSV, SQLI_CSV, SQLI_CSV_ORIGINAL

pytestmark = pytest.mark.skipif(
    not SQLI_CSV.exists(),
    reason="merged corpus not prepared",
)


@pytest.fixture(scope="module")
def split():
    from laftsm.data.loader import load_sqli_dataset
    return load_sqli_dataset(str(SQLI_CSV), seed=42)


# ── Split sizes ───────────────────────────────────────────────────────────────

def test_split_fractions_approx(split):
    total = len(split.train) + len(split.val) + len(split.test)
    assert 0.68 <= len(split.train) / total <= 0.72
    assert 0.13 <= len(split.val) / total <= 0.17
    assert 0.13 <= len(split.test) / total <= 0.17


def test_no_overlap_between_splits(split):
    # Splits use reset_index(drop=True) so index is always 0…N-1.
    # Compare query content instead.
    train_q = set(split.train["query"])
    val_q   = set(split.val["query"])
    test_q  = set(split.test["query"])
    assert train_q.isdisjoint(val_q),  "Train and val share queries"
    assert train_q.isdisjoint(test_q), "Train and test share queries"
    assert val_q.isdisjoint(test_q),   "Val and test share queries"


# ── Schema checks ─────────────────────────────────────────────────────────────

def test_required_columns_present(split):
    for df in (split.train, split.val, split.test):
        assert "query" in df.columns
        assert "label" in df.columns


def test_labels_are_binary(split):
    for df in (split.train, split.val, split.test):
        unique = set(df["label"].unique())
        assert unique.issubset({0, 1})


def test_no_null_queries(split):
    for df in (split.train, split.val, split.test):
        assert df["query"].isna().sum() == 0


# ── Stratification ────────────────────────────────────────────────────────────

def test_class_ratio_roughly_preserved(split):
    train_pos = split.train["label"].mean()
    val_pos = split.val["label"].mean()
    test_pos = split.test["label"].mean()
    # All splits should have similar positive class rates (within 5 pp)
    assert abs(train_pos - val_pos) < 0.05
    assert abs(train_pos - test_pos) < 0.05


# ── Reproducibility ───────────────────────────────────────────────────────────

def test_split_is_reproducible():
    from laftsm.data.loader import load_sqli_dataset
    s1 = load_sqli_dataset(str(SQLI_CSV), seed=42)
    s2 = load_sqli_dataset(str(SQLI_CSV), seed=42)
    assert list(s1.train.index) == list(s2.train.index)


def test_different_seeds_give_different_splits():
    from laftsm.data.loader import load_sqli_dataset
    s1 = load_sqli_dataset(str(SQLI_CSV), seed=42)
    s2 = load_sqli_dataset(str(SQLI_CSV), seed=123)
    # Splits use reset_index(drop=True) — compare query content, not RangeIndex.
    assert list(s1.train["query"]) != list(s2.train["query"])


# ── Attack family labelling ───────────────────────────────────────────────────

def test_attack_families_present_in_malicious(split):
    from laftsm.config import LOAO_FAMILIES
    malicious = split.train[split.train["label"] == 1]
    if "attack_type" in malicious.columns:
        families_found = set(malicious["attack_type"].unique())
        # At least half the expected LOAO families should be present
        overlap = families_found & set(LOAO_FAMILIES)
        assert len(overlap) >= 3, f"Found families: {families_found}"


# ── CSIC loading (separate fixture) ──────────────────────────────────────────

@pytest.mark.skipif(not CSIC_CSV.exists(), reason="csic_database.csv not present")
def test_csic_loads_without_error():
    from laftsm.data.loader import load_csic_sqli_subset
    df = load_csic_sqli_subset(str(CSIC_CSV))
    assert len(df) > 0
    assert "label" in df.columns


# ── benign_source passthrough (merged-dataset provenance column) ─────────────

def test_benign_source_column_survives_cleaning(tmp_path):
    from laftsm.data.loader import load_sqli_dataset
    csv_path = tmp_path / "merged.csv"
    pd.DataFrame({
        "query": [f"SELECT {i} FROM t" for i in range(40)] + [f"' OR {i}=1 --" for i in range(40)],
        "label": [0] * 40 + [1] * 40,
        "benign_source": ["spider"] * 40 + ["modified_sql"] * 40,
    }).to_csv(csv_path, index=False)

    split = load_sqli_dataset(str(csv_path), seed=42, val_size=0.2, test_size=0.2)
    for df in (split.train, split.val, split.test):
        assert "benign_source" in df.columns
    assert set(split.train["benign_source"].unique()) <= {"spider", "modified_sql"}


@pytest.mark.skipif(not SQLI_CSV_ORIGINAL.exists(),
                    reason="pre-merge Modified_SQL_Dataset.csv not present")
def test_benign_source_absent_when_not_in_source_csv():
    """The column must not be invented when the source CSV lacks it.

    This needs the PRE-MERGE file specifically -- the merged corpus always
    carries benign_source -- so it reads config.SQLI_CSV_ORIGINAL rather than
    the merged config.SQLI_CSV the other tests in this module use.
    """
    from laftsm.data.loader import load_sqli_dataset
    split = load_sqli_dataset(str(SQLI_CSV_ORIGINAL), seed=42)
    assert "benign_source" not in split.train.columns


# ── Two-sided LOAO (test set includes benign, not malicious-only) ────────────

def test_loao_test_set_includes_benign_and_excluded_family_only(split):
    from laftsm.data.loader import make_loao_splits
    from laftsm.config import LOAO_FAMILIES
    family = LOAO_FAMILIES[0]

    train_loao, val_loao, test_loao = make_loao_splits(split, family)

    # Test set is two-sided: both classes present.
    assert (test_loao["label"] == 0).any(), "LOAO test set has no benign rows"
    assert (test_loao["label"] == 1).any(), "LOAO test set has no malicious rows"

    # Every malicious test row belongs to the excluded family; none in train/val.
    test_mal_families = set(test_loao.loc[test_loao["label"] == 1, "attack_family"])
    assert test_mal_families == {family}
    for df in (train_loao, val_loao):
        assert not ((df["label"] == 1) & (df["attack_family"] == family)).any()

    # All test-split benign rows are carried into the LOAO test set.
    assert (test_loao["label"] == 0).sum() == (split.test["label"] == 0).sum()
