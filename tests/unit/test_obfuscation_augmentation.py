"""Tests of the structural-obfuscation training augmentation (laftsm.data.obfuscation_augmentation)."""
import random

import pandas as pd

from laftsm.data.obfuscation_augmentation import (
    _whitespace_inflate,
    _char_encode_literal,
    _generalize_tautology,
    augment_with_structural_obfuscation,
)


def test_whitespace_inflate_pads_operators():
    rng = random.Random(1)
    out = _whitespace_inflate("1 AND 1=1", rng)
    assert len(out) > len("1 AND 1=1")
    assert "=" in out and "AND" in out.upper()


def test_char_encode_literal_replaces_quoted_word():
    rng = random.Random(1)
    out = _char_encode_literal("SELECT * WHERE name = 'abc'", rng)
    assert "CHAR(97)" in out and "CHAR(98)" in out and "CHAR(99)" in out
    assert "'abc'" not in out


def test_char_encode_literal_noop_without_quoted_word():
    rng = random.Random(1)
    out = _char_encode_literal("1=1", rng)
    assert out == "1=1"


def test_generalize_tautology_replaces_literal_1eq1():
    rng = random.Random(1)
    out = _generalize_tautology("' OR 1=1 --", rng)
    assert "1=1" not in out
    # some arbitrary matching pair should now be present
    import re
    m = re.search(r"(\d+)=\1", out)
    assert m is not None


def test_generalize_tautology_appends_when_absent():
    rng = random.Random(1)
    out = _generalize_tautology("SELECT * FROM users", rng)
    assert out.startswith("SELECT * FROM users and ")
    import re
    m = re.search(r"(\d+)=\1", out)
    assert m is not None


def test_augment_adds_rows_not_replaces():
    df = pd.DataFrame({
        "query": ["' OR 1=1 --", "SELECT * FROM users WHERE id = 'abc'", "benign query"],
        "label": [1, 1, 0],
    })
    out = augment_with_structural_obfuscation(df, fraction=1.0, seed=42)
    assert len(out) >= len(df)
    # original rows must still be present unchanged
    assert "' OR 1=1 --" in out["query"].tolist()
    assert "SELECT * FROM users WHERE id = 'abc'" in out["query"].tolist()


def test_augment_only_touches_malicious_rows():
    df = pd.DataFrame({
        "query": ["benign one", "benign two"],
        "label": [0, 0],
    })
    out = augment_with_structural_obfuscation(df, fraction=1.0, seed=42)
    assert len(out) == len(df)  # no malicious rows to augment


def test_augment_empty_df():
    df = pd.DataFrame({"query": [], "label": []})
    out = augment_with_structural_obfuscation(df, fraction=0.3, seed=42)
    assert len(out) == 0


def test_augment_deterministic_with_seed():
    df = pd.DataFrame({
        "query": ["' OR 1=1 --"] * 10,
        "label": [1] * 10,
    })
    out1 = augment_with_structural_obfuscation(df, fraction=0.5, seed=7)
    out2 = augment_with_structural_obfuscation(df, fraction=0.5, seed=7)
    assert out1["query"].tolist() == out2["query"].tolist()
