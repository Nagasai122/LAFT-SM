"""Key-by-key comparison of a recomputed ledger with the reported one (laftsm.ledger.compare)."""
import pandas as pd
import pytest

from laftsm.ledger import compare


def _ledger(folder, stage, rows):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["key", "value", "k", "n", "sd_across_seeds"]).to_csv(folder / f"ledger_{stage}.csv",
                                                                                      index=False)


REPORTED = [("a", 0.5, 1, 2, None), ("b", 0.25, None, None, 0.1)]


def test_equal_ledgers_do_not_differ(tmp_path):
    _ledger(tmp_path / "old", "P06", REPORTED)
    _ledger(tmp_path / "new", "P06", REPORTED)
    c = compare.compare_stage("P06", tmp_path / "new", tmp_path / "old")
    assert c.equal_keys == 2 and not c.counts_as_difference


@pytest.mark.parametrize("rows, field", [
    (REPORTED[:1], "not_recomputed"),
    (REPORTED + [("c", 1.0, 1, 1, None)], "not_reported"),
    ([("a", 0.5, 1, 2, None), ("b", 0.26, None, None, 0.1)], "differing_keys"),
])
def test_a_missing_new_or_changed_key_is_a_difference(tmp_path, rows, field):
    _ledger(tmp_path / "old", "P06", REPORTED)
    _ledger(tmp_path / "new", "P06", rows)
    c = compare.compare_stage("P06", tmp_path / "new", tmp_path / "old")
    assert getattr(c, field) and c.counts_as_difference


def test_changed_values_of_stages_measured_again_do_not_differ(tmp_path):
    _ledger(tmp_path / "old", "P20", REPORTED)
    _ledger(tmp_path / "new", "P20", [(k, v + 1.0, a, b, s) for k, v, a, b, s in REPORTED])
    c = compare.compare_stage("P20", tmp_path / "new", tmp_path / "old")
    assert c.differing_keys and not c.structural and not c.counts_as_difference


def test_a_changed_shape_is_structural_even_for_stages_measured_again(tmp_path):
    _ledger(tmp_path / "old", "P20", REPORTED)
    _ledger(tmp_path / "new", "P20", REPORTED + [("c", 1.0, 1, 1, None)])
    c = compare.compare_stage("P20", tmp_path / "new", tmp_path / "old")
    assert c.structural and c.counts_as_difference


def test_a_changed_value_is_not_structural_but_a_lost_value_is(tmp_path):
    _ledger(tmp_path / "old", "P06", REPORTED)
    _ledger(tmp_path / "new", "P06", [(k, v * 0.5, a, b, s) for k, v, a, b, s in REPORTED])
    c = compare.compare_stage("P06", tmp_path / "new", tmp_path / "old")
    assert c.differing_keys and not c.structural
    _ledger(tmp_path / "new", "P06", [(REPORTED[0][0], None) + tuple(REPORTED[0][2:])] + REPORTED[1:])
    c = compare.compare_stage("P06", tmp_path / "new", tmp_path / "old")
    assert c.missing_values == (REPORTED[0][0],) and c.structural


@pytest.mark.parametrize("side", ["new", "old"])
def test_duplicate_keys_are_refused(tmp_path, side):
    _ledger(tmp_path / "old", "P06", REPORTED + ([REPORTED[0]] if side == "old" else []))
    _ledger(tmp_path / "new", "P06", REPORTED + ([REPORTED[0]] if side == "new" else []))
    with pytest.raises(ValueError, match="duplicate ledger keys"):
        compare.compare_stage("P06", tmp_path / "new", tmp_path / "old")


def test_the_reference_ledger_has_unique_keys():
    from laftsm.runtime import PATHS
    files = sorted(PATHS.reference.glob("ledger_*.csv"))
    assert files
    for f in files:
        assert not pd.read_csv(f)["key"].duplicated().any(), f.name


def test_row_order_and_the_provenance_hash_do_not_count_but_a_value_does(tmp_path):
    """P16 lists its rows, and hashes its prediction files, in the order of the platform's path sorting."""
    def write(folder, rows):
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["key", "value", "k", "n", "sd_across_seeds", "prediction_files_md5"]).to_csv(
            folder / "ledger_P16.csv", index=False)
    write(tmp_path / "old", [r + ("windows",) for r in REPORTED])
    write(tmp_path / "new", [r + ("linux",) for r in reversed(REPORTED)])
    c = compare.compare_stage("P16", tmp_path / "new", tmp_path / "old")
    assert c.equal_keys == 2 and not c.counts_as_difference
    write(tmp_path / "new", [REPORTED[1] + ("linux",), ("a", 0.5000001, 1, 2, None, "windows")])
    c = compare.compare_stage("P16", tmp_path / "new", tmp_path / "old")
    assert c.differing_keys == ("a",) and c.counts_as_difference
