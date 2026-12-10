"""Marker fusion and the two training augmentations are separate factors of every cell.

The driver augments the training rows of a cell according to the `AUG_OBFUSCATION` and `AUG_PREFIX` keys of the
configuration that `laftsm.training.cells.build_config` returns; marker fusion follows `USE_MARKERS`. These tests pin
that the configuration carries the definition of each cell unchanged, that the factorial of markers and both
augmentations is complete for attention pooling, and the order in which the two augmentations compose.
"""
from __future__ import annotations

import itertools

import pandas as pd
import pytest

from laftsm.config import AUG_OBFUSCATION_FRACTION, AUG_PREFIX_FRACTION, SEED
from laftsm.data.obfuscation_augmentation import augment_with_structural_obfuscation
from laftsm.data.prefix_augmentation import augment_with_adversarial_prefix
from laftsm.training import cells

ALL_CELLS = sorted(cells.BASE) + sorted(c for c, (_, kept) in cells.DERIVED.items() if kept is not None)


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_configuration_carries_the_cell_definition(cell):
    d = cells.definition(cell)
    cfg = cells.build_config(cell, seed=SEED, device="cpu")
    assert (cfg["USE_MARKERS"], cfg["AUG_OBFUSCATION"], cfg["AUG_PREFIX"]) == (
        d["use_markers"], d["aug_obfuscation"], d["aug_prefix"])
    assert cfg["POOL_TYPE"] == d["pool_type"]
    assert (cfg["MIXUP_RATIO"] > 0) == (d["mixup"] is not None)
    if d["mixup"] is not None:
        assert (cfg["MIXUP_PAIRING"], cfg["MIXUP_DETACH"]) == (d["mixup"]["pairing"], d["mixup"]["detach"])


def test_attention_cells_cover_every_combination_of_markers_and_augmentations():
    plain = {(b["markers"], b["aug_obfuscation"], b["aug_prefix"])
             for b in cells.BASE.values() if b["pooling"] == "attention" and b["mixup"] is None}
    assert plain == set(itertools.product((False, True), repeat=3))


def test_derived_cells_keep_the_recipe_of_their_base():
    for cell, (base, _) in cells.DERIVED.items():
        d, b = cells.definition(cell), cells.definition(base)
        assert {k: d[k] for k in ("pool_type", "use_markers", "aug_obfuscation", "aug_prefix", "mixup")} == \
               {k: b[k] for k in ("pool_type", "use_markers", "aug_obfuscation", "aug_prefix", "mixup")}, cell


def test_augmentation_fractions_are_carried_on_the_configuration():
    cfg = cells.build_config("attn_m_aug", seed=SEED, device="cpu")
    assert cfg["AUG_OBFUSCATION_FRACTION"] == AUG_OBFUSCATION_FRACTION
    assert cfg["AUG_PREFIX_FRACTION"] == AUG_PREFIX_FRACTION


def _frame() -> pd.DataFrame:
    rows = [("SELECT * FROM users WHERE id = 1", 0, "Benign"),
            ("SELECT name FROM t WHERE a = 'x'", 0, "Benign"),
            ("1' OR '1'='1", 1, "Tautology"),
            ("1' UNION SELECT NULL,NULL--", 1, "Union-Based"),
            ("1'; WAITFOR DELAY '0:0:5'--", 1, "Time-Based"),
            ("1' AND 1=CONVERT(int,@@version)--", 1, "Error-Based")] * 4
    return pd.DataFrame(rows, columns=["query", "label", "attack_family"])


def test_augmentations_only_add_rows_and_compose_obfuscation_then_prefix():
    base = _frame()
    step1 = augment_with_structural_obfuscation(base, fraction=AUG_OBFUSCATION_FRACTION, seed=SEED)
    both = augment_with_adversarial_prefix(step1, fraction=AUG_PREFIX_FRACTION, seed=SEED)
    assert len(base) <= len(step1) <= len(both)
    assert both["query"].tolist()[:len(base)] == base["query"].tolist()
    prefix_only = augment_with_adversarial_prefix(base, fraction=AUG_PREFIX_FRACTION, seed=SEED)
    assert prefix_only["query"].tolist() != both["query"].tolist()
