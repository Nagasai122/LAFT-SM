"""Marker features: eight binary indicators computed from the raw query and concatenated with the pooled FastText
representation before the MLP head (input_dim = FASTTEXT_DIM + MARKER_DIM, MARKER_DIM = 8).

Six markers are structural: they test the form of the query (a mixed-case SQL keyword, a comment, a quote followed by
an operator or delimiter, a tautology, a stacked statement, a hexadecimal or character-code encoding). Two are lexical: time_fn and
error_fn match lists of time-delay and error-provoking function names, which are characteristic of the Time-Based and
Error-Based families. STRUCTURAL_MARKER_NAMES and LEXICAL_MARKER_NAMES name the two groups; the setting
marker_feature_mask (laftsm.config) keeps a subset of the eight active.

The channel gives the classifier direct access to these indicators alongside the token information of the pooled
embedding. Its purpose is to provide signals that several attack families share, so that their effect on detection of
a family withheld from training (leave-one-attack-out, LOAO) can be measured. The marker experiments measure that
effect (loao_factorial, rule_disjoint, marker_ablation).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

MARKER_DIM = 8

FEATURE_NAMES = [
    "mixed_case_keyword",
    "comment_present",
    "quote_break",
    "tautology_pattern",
    "stacked_query",
    "time_fn",
    "error_fn",
    "hex_encoded",
]
assert len(FEATURE_NAMES) == MARKER_DIM

# time_fn and error_fn are keyword lists naming family-specific function tokens
# (SLEEP/BENCHMARK/WAITFOR/PG_SLEEP; EXTRACTVALUE/UPDATEXML/XP_*); the other six
# test the form of the query. The two lists below name the groups, for
# instance to build a marker_feature_mask without the family-specific markers.
STRUCTURAL_MARKER_NAMES = [
    "mixed_case_keyword",
    "comment_present",
    "quote_break",
    "tautology_pattern",
    "stacked_query",
    "hex_encoded",
]
LEXICAL_MARKER_NAMES = ["time_fn", "error_fn"]
assert set(STRUCTURAL_MARKER_NAMES) | set(LEXICAL_MARKER_NAMES) == set(FEATURE_NAMES)

_SQL_KEYWORDS = ("SELECT", "UNION", "INSERT", "UPDATE", "DELETE", "DROP", "WHERE", "FROM", "OR", "AND")
_KEYWORD_RE = re.compile(r"\b(" + "|".join(_SQL_KEYWORDS) + r")\b", re.IGNORECASE)
_COMMENT_RE = re.compile(r"--|#|/\*")
# '||' is string-concatenation in SQLite/Oracle/PostgreSQL -- a common way to
# break out of a quoted context without an obvious keyword right after it,
# e.g. 1'||(select ...
_QUOTE_BREAK_RE = re.compile(r"['\"]\s*(?:OR|AND|UNION|;|\)|\|\|)", re.IGNORECASE)
# Blind/boolean SQLi rarely uses the literal "1=1" -- fuzzers generate an
# arbitrary matching value on each side (e.g. 7533=7533, 'ixvd'='ixvd') to
# dodge signature matching on "1=1" specifically. Catch the general X=X shape
# via a backreference, on top of the classic literal forms.
_TAUTOLOGY_RE = re.compile(
    r"OR\s+['\"]?1['\"]?\s*=\s*['\"]?1|OR\s+TRUE\b|AND\s+1\s*=\s*1\b"
    r"|\b(\d+)\s*=\s*\1\b"
    r"|(['\"])(\w*)\2\s*=\s*\2\3\2",
    re.IGNORECASE,
)
_STACKED_QUERY_RE = re.compile(r";\s*(?:INSERT|UPDATE|DELETE|DROP|CREATE|EXEC|ALTER|SELECT)\b", re.IGNORECASE)
_TIME_FN_RE = re.compile(r"SLEEP\s*\(|BENCHMARK\s*\(|WAITFOR\s+DELAY|PG_SLEEP\b", re.IGNORECASE)
_ERROR_FN_RE = re.compile(r"EXTRACTVALUE\s*\(|UPDATEXML\s*\(|\bXP_\w+", re.IGNORECASE)
# CHAR(n) and RANDOMBLOB(...) build a literal value out of function calls
# instead of writing it directly -- the same obfuscation intent as a hex
# literal (evade string-matching on the payload), so they share this marker.
_HEX_RE = re.compile(r"0x[0-9A-Fa-f]{2,}|CHAR\s*\(\s*\d+|RANDOMBLOB\s*\(", re.IGNORECASE)


def _mixed_case_keyword(query: str) -> bool:
    """True if a SQL keyword appears with non-uniform casing (e.g. UnIoN) --
    a common WAF-evasion technique, itself family-agnostic."""
    for m in _KEYWORD_RE.finditer(query):
        token = m.group(0)
        if token != token.upper() and token != token.lower():
            return True
    return False


def extract_marker_features(
    queries: list[str] | pd.Series,
    feature_mask: list[str] | None = None,
) -> np.ndarray:
    """Return an (N, MARKER_DIM) float32 array of binary structural indicators.

    feature_mask : optional subset of FEATURE_NAMES to keep active; every
        column not named in the subset is zeroed out (shape stays (N, 8), so
        callers/downstream model input width are unaffected). None (default)
        reproduces the full 8-marker output unchanged.
    """
    if isinstance(queries, pd.Series):
        queries = queries.tolist()

    out = np.zeros((len(queries), MARKER_DIM), dtype=np.float32)
    for i, q in enumerate(queries):
        q = str(q)
        out[i, 0] = float(_mixed_case_keyword(q))
        out[i, 1] = float(bool(_COMMENT_RE.search(q)))
        out[i, 2] = float(bool(_QUOTE_BREAK_RE.search(q)))
        out[i, 3] = float(bool(_TAUTOLOGY_RE.search(q)))
        out[i, 4] = float(bool(_STACKED_QUERY_RE.search(q)))
        out[i, 5] = float(bool(_TIME_FN_RE.search(q)))
        out[i, 6] = float(bool(_ERROR_FN_RE.search(q)))
        out[i, 7] = float(bool(_HEX_RE.search(q)))

    if feature_mask is not None:
        unknown = set(feature_mask) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown marker name(s) in feature_mask: {sorted(unknown)}")
        drop_idx = [i for i, name in enumerate(FEATURE_NAMES) if name not in feature_mask]
        if drop_idx:
            out[:, drop_idx] = 0.0

    return out
