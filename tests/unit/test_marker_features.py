"""Unit tests for the marker features (laftsm.models.marker_features)."""

import numpy as np
import pytest

from laftsm.models.marker_features import (
    extract_marker_features,
    MARKER_DIM,
    FEATURE_NAMES,
    STRUCTURAL_MARKER_NAMES,
    LEXICAL_MARKER_NAMES,
)


def _feature(query: str, name: str) -> int:
    idx = FEATURE_NAMES.index(name)
    return int(extract_marker_features([query])[0, idx])


def test_output_shape():
    out = extract_marker_features(["a", "b", "c"])
    assert out.shape == (3, MARKER_DIM)


def test_benign_query_fires_nothing():
    out = extract_marker_features(["SELECT * FROM users WHERE id = 1"])
    assert out.sum() == 0


def test_tautology_and_comment_and_quote_break():
    assert _feature("' OR 1=1 --", "tautology_pattern") == 1
    assert _feature("' OR 1=1 --", "comment_present") == 1
    assert _feature("' OR 1=1 --", "quote_break") == 1


def test_mixed_case_union_still_breaks_quote():
    # a case-varied keyword must not evade quote_break -- it's the same
    # structural pattern regardless of how the attacker cases the keyword
    assert _feature("' UnIoN SeLeCt null--", "quote_break") == 1
    assert _feature("' UnIoN SeLeCt null--", "mixed_case_keyword") == 1


def test_stacked_query():
    assert _feature("1; DROP TABLE users", "stacked_query") == 1


def test_time_based():
    assert _feature("' AND SLEEP(5)--", "time_fn") == 1


def test_error_based():
    assert _feature("' AND EXTRACTVALUE(1,1)--", "error_fn") == 1


def test_hex_encoded():
    assert _feature("SELECT 0x41424344", "hex_encoded") == 1


def test_generalized_numeric_tautology():
    # blind SQLi fuzzers vary the matched value instead of using literal 1=1
    assert _feature("1) and 7533 = 7533 and (7175 = 7175", "tautology_pattern") == 1


def test_generalized_quoted_tautology():
    assert _feature("select 'ixvd' where 'abcd'='abcd'", "tautology_pattern") == 1


def test_concatenation_quote_break():
    # '||' (SQLite/Oracle/PostgreSQL string concat) breaks out of a quoted
    # context without an OR/AND/UNION keyword right after the quote
    assert _feature("1'||(select 'x' where 1=1)--", "quote_break") == 1


def test_char_function_obfuscation():
    assert _feature("char(111)||char(77)||char(121)", "hex_encoded") == 1


def test_randomblob_obfuscation():
    assert _feature("hex(randomblob(16))", "hex_encoded") == 1


def test_plain_equality_not_flagged_as_tautology():
    # a single ordinary comparison must not trip the generalized backreference
    assert _feature("SELECT * FROM users WHERE id = 1", "tautology_pattern") == 0


def test_accepts_pandas_series():
    import pandas as pd
    out = extract_marker_features(pd.Series(["' OR 1=1 --"]))
    assert out.shape == (1, MARKER_DIM)


# ── feature_mask: a subset of the markers kept active ────────────────────

def test_feature_mask_none_is_backward_compatible():
    query = "' AND SLEEP(5)-- and EXTRACTVALUE(1,1)"
    assert np.array_equal(
        extract_marker_features([query]),
        extract_marker_features([query], feature_mask=None),
    )


def test_feature_mask_zeroes_excluded_columns():
    # a query that trips both lexical markers (time_fn, error_fn) as well as
    # comment_present and quote_break; masking to the structural subset must
    # zero out the two lexical columns even though the query would otherwise
    # trip them.
    query = "' AND SLEEP(5) OR EXTRACTVALUE(1,1)--"
    out = extract_marker_features([query], feature_mask=STRUCTURAL_MARKER_NAMES)
    time_fn_idx = FEATURE_NAMES.index("time_fn")
    error_fn_idx = FEATURE_NAMES.index("error_fn")
    assert out[0, time_fn_idx] == 0
    assert out[0, error_fn_idx] == 0


def test_feature_mask_preserves_included_columns():
    query = "' AND SLEEP(5) OR EXTRACTVALUE(1,1)--"
    out = extract_marker_features([query], feature_mask=STRUCTURAL_MARKER_NAMES)
    comment_idx = FEATURE_NAMES.index("comment_present")
    quote_break_idx = FEATURE_NAMES.index("quote_break")
    assert out[0, comment_idx] == 1
    assert out[0, quote_break_idx] == 1


def test_feature_mask_lexical_only():
    query = "' AND SLEEP(5) OR EXTRACTVALUE(1,1)--"
    out = extract_marker_features([query], feature_mask=LEXICAL_MARKER_NAMES)
    time_fn_idx = FEATURE_NAMES.index("time_fn")
    error_fn_idx = FEATURE_NAMES.index("error_fn")
    comment_idx = FEATURE_NAMES.index("comment_present")
    assert out[0, time_fn_idx] == 1
    assert out[0, error_fn_idx] == 1
    assert out[0, comment_idx] == 0


def test_feature_mask_rejects_unknown_name():
    with pytest.raises(ValueError):
        extract_marker_features(["' OR 1=1--"], feature_mask=["not_a_real_marker"])


def test_feature_mask_output_shape_unchanged():
    out = extract_marker_features(["a", "b"], feature_mask=STRUCTURAL_MARKER_NAMES)
    assert out.shape == (2, MARKER_DIM)


# ── singleton feature_mask (per-marker contribution ablation) ─────────────

# Trips all 8 markers simultaneously, verified directly (not assumed from
# composing the individual passing-test fragments above): quote_break +
# mixed_case_keyword from "' UnIoN SeLeCt", hex_encoded from "0x41424344",
# tautology_pattern + stacked_query from "OR 1=1; DROP TABLE users;",
# time_fn/error_fn from SLEEP(5)/EXTRACTVALUE(1,1), comment_present from
# the trailing "--".
_ALL_MARKERS_QUERY = (
    "' UnIoN SeLeCt 0x41424344 OR 1=1; DROP TABLE users; "
    "SLEEP(5); EXTRACTVALUE(1,1)--"
)


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_feature_mask_singleton_keeps_only_that_marker(name):
    out = extract_marker_features([_ALL_MARKERS_QUERY], feature_mask=[name])
    idx = FEATURE_NAMES.index(name)
    assert out[0, idx] == 1
    assert out.sum() == 1


def test_feature_mask_singleton_shape_unchanged():
    out = extract_marker_features(["a", "b"], feature_mask=[FEATURE_NAMES[0]])
    assert out.shape == (2, MARKER_DIM)
