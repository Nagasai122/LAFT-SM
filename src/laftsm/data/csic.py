"""
Branch B feature extraction from CSIC 2010 HTTP request fields.

Extracts 20 structural context features per request row.
All features use structural indicators only — no raw lexical strings from
User-Agent, Accept-*, or raw cookie values that would create CSIC-specific
artefacts.

Feature layout (FEATURE_NAMES, dim 0-19):
  [0]     method_is_post
  [1]     url_path_depth
  [2]     url_has_querystring
  [3]     url_param_count
  [4-9]   url_path_ext (one-hot: .jsp / .php / .asp / .html / .cgi / other)
  [10]    url_param_name_sql_kw
  [11]    body_length_log
  [12]    body_present
  [13]    content_type_encoded
  [14]    has_session_cookie
  [15]    cookie_count
  [16]    payload_char_entropy
  [17]    payload_hex_ratio
  [18]    payload_comment_count
  [19]    context_available

CONTEXT_DIM = 20.
"""

from __future__ import annotations

import re
import urllib.parse
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd

from laftsm.data.loader import _CSIC_SQLI_PATTERN, assign_attack_family

# ── Constants ──────────────────────────────────────────────────────────────────

CONTEXT_DIM = 20

# Index of the binary context_available gate within the feature vector.
# This constant is imported by dual_branch.py to avoid the hidden coupling
# of a bare integer literal. If the feature layout ever changes, update here.
CONTEXT_AVAILABLE_INDEX = 19

FEATURE_NAMES = [
    "method_is_post",
    "url_path_depth",
    "url_has_querystring",
    "url_param_count",
    "url_ext_jsp",
    "url_ext_php",
    "url_ext_asp",
    "url_ext_html",
    "url_ext_cgi",
    "url_ext_other",
    "url_param_name_sql_kw",
    "body_length_log",
    "body_present",
    "content_type_encoded",
    "has_session_cookie",
    "cookie_count",
    "payload_char_entropy",
    "payload_hex_ratio",
    "payload_comment_count",
    "context_available",
]
assert len(FEATURE_NAMES) == CONTEXT_DIM

_SQL_PARAM_KW = frozenset([
    "SELECT", "INSERT", "UPDATE", "DELETE", "UNION", "FROM",
    "WHERE", "DROP", "TABLE", "OR", "AND", "JOIN",
])
_HEX_PAT   = re.compile(r"0x[0-9A-Fa-f]{2,}|%[0-9A-Fa-f]{2}")
_CMT_PAT   = re.compile(r"/\*|--|#")
_LEN_PAT   = re.compile(r"\d+")


# ── Row-level feature helpers ──────────────────────────────────────────────────

def _parse_url(raw_url: object) -> tuple[str, str]:
    """Return (path, query_string) from a raw CSIC URL cell."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return "", ""
    clean = raw_url.split(" HTTP/")[0].strip()
    try:
        parsed = urllib.parse.urlparse(clean)
        return parsed.path or "", parsed.query or ""
    except Exception:
        return "", ""


def _path_depth(path: str) -> float:
    """log1p of non-empty path segment count."""
    segments = [s for s in path.split("/") if s]
    return float(np.log1p(len(segments)))


def _ext_onehot(path: str) -> list[float]:
    """One-hot [.jsp, .php, .asp, .html|.htm, .cgi, other]."""
    m = re.search(r"\.(\w+)$", path.lower())
    ext = ("." + m.group(1)) if m else ""
    mapping = {".jsp": 0, ".php": 1, ".asp": 2, ".cgi": 4}
    html_exts = {".html", ".htm"}
    vec = [0.0] * 6
    if ext in mapping:
        vec[mapping[ext]] = 1.0
    elif ext in html_exts:
        vec[3] = 1.0
    elif ext:
        vec[5] = 1.0  # other (not empty, not recognised)
    else:
        vec[5] = 1.0  # no extension — treat as "other"
    return vec


def _param_count(query: str) -> float:
    """log1p of number of query-string parameters."""
    if not query:
        return 0.0
    return float(np.log1p(len(query.split("&"))))


def _sql_kw_in_param_names(query: str) -> float:
    """log1p count of SQL keyword hits in parameter *names* (not values)."""
    if not query:
        return 0.0
    count = 0
    for part in query.split("&"):
        name = part.split("=")[0].upper()
        if name in _SQL_PARAM_KW:
            count += 1
    return float(np.log1p(count))


def _body_length_log(lenght_cell: object) -> float:
    """log1p of Content-Length value parsed from 'Content-Length: N' string."""
    if not isinstance(lenght_cell, str):
        return 0.0
    m = _LEN_PAT.search(lenght_cell)
    return float(np.log1p(int(m.group()))) if m else 0.0


def _shannon_entropy(text: str) -> float:
    """Shannon entropy (bits) of character frequencies in text."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for c in text:
        counts[c] = counts.get(c, 0) + 1
    n = len(text)
    return -sum((v / n) * log2(v / n) for v in counts.values() if v > 0)


def _hex_ratio(text: str) -> float:
    """Fraction of characters belonging to hex-encoded sequences."""
    if not text:
        return 0.0
    matches = _HEX_PAT.findall(text)
    hex_chars = sum(len(m) for m in matches)
    return min(float(hex_chars) / max(len(text), 1), 1.0)


def _comment_count(text: str) -> float:
    """log1p count of SQL comment markers (--, /*, #)."""
    return float(np.log1p(len(_CMT_PAT.findall(text))))


def _extract_payload(url_cell: object, content_cell: object) -> str:
    """Reconstruct the injectable payload (URL params + body) for entropy features."""
    parts: list[str] = []
    _, qs = _parse_url(url_cell)
    if qs:
        parts.append(urllib.parse.unquote(qs))
    if isinstance(content_cell, str) and content_cell.strip() not in ("", "nan"):
        parts.append(urllib.parse.unquote(content_cell))
    return " ".join(parts)


# ── Vectorised extraction ──────────────────────────────────────────────────────

def extract_context_features(df: pd.DataFrame) -> np.ndarray:
    """
    Extract CONTEXT_DIM=20 Branch B features from a CSIC-format DataFrame.

    Parameters
    ----------
    df : DataFrame with columns [Method, URL, content, lenght, cookie,
                                  content-type] as they appear in csic_2010.csv.
         Rows can be benign or malicious — the function does not filter.

    Returns
    -------
    np.ndarray of shape (len(df), 20), dtype float32.
    """
    n = len(df)
    out = np.zeros((n, CONTEXT_DIM), dtype=np.float32)

    # Pre-extract URL path + query once
    urls = df["URL"].tolist() if "URL" in df.columns else [""] * n
    parsed_urls = [_parse_url(u) for u in urls]

    methods      = df["Method"].tolist()   if "Method"       in df.columns else [""] * n
    contents     = df["content"].tolist()  if "content"      in df.columns else [None] * n
    lenghts      = df["lenght"].tolist()   if "lenght"       in df.columns else [None] * n
    cookies      = df["cookie"].tolist()   if "cookie"       in df.columns else [""] * n
    ctypes       = df["content-type"].tolist() if "content-type" in df.columns else [None] * n

    for i in range(n):
        path, qs = parsed_urls[i]
        payload  = _extract_payload(urls[i], contents[i])

        # [0] method_is_post
        out[i, 0] = 1.0 if str(methods[i]).strip().upper() == "POST" else 0.0

        # [1] url_path_depth
        out[i, 1] = _path_depth(path)

        # [2] url_has_querystring
        out[i, 2] = 1.0 if qs else 0.0

        # [3] url_param_count
        out[i, 3] = _param_count(qs)

        # [4-9] url_path_ext one-hot
        ext_vec = _ext_onehot(path)
        out[i, 4:10] = ext_vec

        # [10] url_param_name_sql_kw
        out[i, 10] = _sql_kw_in_param_names(qs)

        # [11] body_length_log
        out[i, 11] = _body_length_log(lenghts[i])

        # [12] body_present
        c = contents[i]
        out[i, 12] = 1.0 if (isinstance(c, str) and c.strip() not in ("", "nan")) else 0.0

        # [13] content_type_encoded
        ct = ctypes[i]
        out[i, 13] = 1.0 if (isinstance(ct, str) and "form-urlencoded" in ct.lower()) else 0.0

        # [14] has_session_cookie
        ck = str(cookies[i]) if cookies[i] is not None else ""
        out[i, 14] = 1.0 if "JSESSIONID" in ck else 0.0

        # [15] cookie_count  (number of key=value pairs)
        out[i, 15] = float(np.log1p(ck.count("=")))

        # [16] payload_char_entropy
        out[i, 16] = _shannon_entropy(payload)

        # [17] payload_hex_ratio
        out[i, 17] = _hex_ratio(payload)

        # [18] payload_comment_count
        out[i, 18] = _comment_count(payload)

        # [19] context_available
        out[i, 19] = 1.0

    return out


# ── Dataset loader for V2 ──────────────────────────────────────────────────────

def load_csic_with_context(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Load CSIC 2010 and return the V2 training/evaluation set with context features.

    Filtering:
    - Malicious class: only SQLi-positive rows (same filter as load_csic_sqli_subset).
    - Benign class: all 36,000 normal rows.

    Returns
    -------
    df   : DataFrame with [query, label, attack_family, source] columns (N rows)
    ctx  : np.ndarray (N, 20) float32 — Branch B context features
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSIC dataset not found: {path}")

    raw = pd.read_csv(path, encoding="utf-8")

    # Extract payload (for the 'query' column used by Branch A)
    raw["query"] = raw.apply(
        lambda r: _extract_payload(r.get("URL"), r.get("content")), axis=1
    )
    raw["label"] = raw["classification"].astype(int)

    # Filter malicious to SQLi-positive only
    benign  = raw[raw["label"] == 0].copy()
    malicious = raw[raw["label"] == 1].copy()

    decoded_upper = malicious["query"].apply(
        lambda x: urllib.parse.unquote(str(x)).upper()
    )
    sqli_mask = decoded_upper.apply(
        lambda x: bool(_CSIC_SQLI_PATTERN.search(x))
    )
    mal_sqli = malicious[sqli_mask].copy()

    combined = pd.concat([benign, mal_sqli], ignore_index=True)
    combined["source"] = "csic"
    combined["attack_family"] = "Benign"
    combined.loc[combined["label"] == 1, "attack_family"] = (
        combined.loc[combined["label"] == 1, "query"].apply(assign_attack_family)
    )

    # Keep only the columns needed by Branch A + metadata
    meta_df = combined[["query", "label", "attack_family", "source"]].reset_index(drop=True)

    # Extract context features from the full rows
    ctx = extract_context_features(combined.reset_index(drop=True))

    return meta_df, ctx


def make_zero_context(n: int) -> np.ndarray:
    """
    Return all-zero (n, 20) context array for payload-only samples.

    context_available=0 (feature index 19 is 0), which zeros the residual
    correction in the dual-branch model by the gate: logit_v1 + 0 * delta.
    """
    return np.zeros((n, CONTEXT_DIM), dtype=np.float32)
