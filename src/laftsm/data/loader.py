"""
Data loading, attack-family labelling, and stratified splitting for the SQLi pipeline.

Split is created before returning so FastText and MLP training only see split.train,
preventing data leakage. Family labels are regex-heuristic, priority-ordered
(most-specific first). CSIC loading retains only SQLi-positive malicious rows.
"""

from __future__ import annotations

import logging
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from laftsm.config import (
    SEED,
    TEST_SIZE,
    VAL_SIZE,
)

logger = logging.getLogger(__name__)


# Attack-family patterns in priority order (most-specific → most-general).
# Ground-truth labels are not provided in the dataset; these cover the canonical
# OWASP / CWE-89 SQLi taxonomy. First match wins.
_FAMILY_PATTERNS: list[tuple[str, str]] = [
    # Most specific — multi-statement injection (two queries in one)
    ("Piggy-Backed",      r";\s*(?:INSERT|UPDATE|DELETE|DROP|CREATE|EXEC|ALTER)\b"),
    ("Time-Based",        r"SLEEP\s*\(|BENCHMARK\s*\(|WAITFOR\s+DELAY|PG_SLEEP\b"
                          r"|UTL_HTTP\b|DBMS_PIPE\b"),
    ("Error-Based",       r"EXTRACTVALUE\s*\(|UPDATEXML\s*\(|\bXP_\w+"
                          r"|UTL_INADDR\b|FLOOR\s*\(.*RAND\s*\("
                          r"|POLYGON\s*\(|LINESTRING\s*\("),
    ("Union-Based",       r"UNION\s+(?:ALL\s+)?SELECT\b"),
    ("Tautology",         r"OR\s+['\"]?1['\"]?\s*=\s*['\"]?1"
                          r"|OR\s+TRUE\b|AND\s+1\s*=\s*1\b"),
    ("Blind-Conditional", r"\bELT\s*\(|\bMAKE_SET\s*\(|\bCASE\s+WHEN\b"
                          r"|\bIF\s*\(\s*\(|ORDER\s+BY\s+\d+\s*--"
                          r"|\bGENERATE_SERIES\b"),
    ("Obfuscated",        r"/\*.*?\*/|0x[0-9A-Fa-f]{2,}|\bCHAR\s*\("
                          r"|\bCHR\s*\(|\bCONCAT\s*\(|%[0-9A-Fa-f]{2}"),
]

_COMPILED_PATTERNS: list[tuple[str, re.Pattern]] = [
    (family, re.compile(pattern, re.IGNORECASE))
    for family, pattern in _FAMILY_PATTERNS
]

# CSIC SQLi detection pattern (URL-decoded text)
_CSIC_SQLI_PATTERN = re.compile(
    r"UNION[\s+]+(?:ALL[\s+]+)?SELECT|SELECT\s+.+\s+FROM|INSERT\s+INTO"
    r"|DROP\s+TABLE|'\s*OR|OR\s+'|1\s*=\s*1|SLEEP\s*\(|BENCHMARK\s*\("
    r"|EXEC\s*\(|XP_\w+|CHAR\s*\(|CAST\s*\(|ORDER\s+BY\s+\d"
    r"|UNION\s+SELECT|AND\s+\d+\s*=\s*\d+",
    re.IGNORECASE,
)


def assign_attack_family(query: str) -> str:
    """Return the first-matching attack family name for a malicious query."""
    q_upper = query.upper()
    for family, pattern in _COMPILED_PATTERNS:
        if pattern.search(q_upper):
            return family
    return "Obfuscated"


def _assign_families_series(queries: pd.Series) -> pd.Series:
    """Vectorized family assignment over a Series of query strings.

    Applies patterns from least-specific to most-specific so that later
    (higher-priority) patterns overwrite earlier ones — equivalent to the
    sequential first-match logic in assign_attack_family().
    """
    q_upper = queries.str.upper()
    family = pd.Series("Obfuscated", index=queries.index)
    for fam_name, pattern in reversed(_COMPILED_PATTERNS):
        mask = q_upper.str.contains(pattern.pattern, regex=True, na=False)
        family[mask] = fam_name
    return family


@dataclass
class DataSplit:
    """Train / val / test partitions with columns: query, label, attack_family."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def __repr__(self) -> str:
        def _summary(name: str, df: pd.DataFrame) -> str:
            pos = (df["label"] == 1).sum()
            return (f"  {name:5s}: {len(df):6,} rows "
                    f"(benign={len(df)-pos:,}, malicious={pos:,})")
        lines = ["DataSplit("]
        for name, df in [("train", self.train), ("val", self.val), ("test", self.test)]:
            lines.append(_summary(name, df))
        lines.append(")")
        return "\n".join(lines)


def load_sqli_dataset(
    path: str | Path,
    seed: int = SEED,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
) -> DataSplit:
    """Load Modified_SQL_Dataset.csv, assign attack families, and stratified-split."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Dataset not found: {path}")

    # Try common encodings so the file loads regardless of how it was saved.
    df: Optional[pd.DataFrame] = None
    for enc in ("utf-8", "utf-8-sig", "latin-1", "utf-16"):
        try:
            df = pd.read_csv(path, encoding=enc)
            logger.info("Loaded %s with encoding=%s (%d rows)", path.name, enc, len(df))
            break
        except (UnicodeDecodeError, Exception):
            continue
    if df is None:
        raise ValueError(f"Could not read {path} with any known encoding")

    # Normalize column names — the CSV uses "Query"/"Sentence" and "Label"/"class" variants.
    rename: dict[str, str] = {}
    for col in df.columns:
        lc = col.lower().strip()
        if lc in ("query", "sentence", "payload", "text", "sql", "full_query"):
            rename[col] = "query"
        elif lc in ("label", "class", "classification", "target", "y"):
            rename[col] = "label"
    if "query" not in rename.values() or "label" not in rename.values():
        raise ValueError(
            f"Could not find query/label columns. Got: {df.columns.tolist()}"
        )
    df = df.rename(columns=rename)
    # benign_source is optional provenance (e.g. "modified_sql" vs "spider" for a
    # merged dataset) — kept through cleaning/splitting when present so callers
    # can break results out by source; absent for single-source CSVs like CSIC.
    keep_cols = ["query", "label"] + (["benign_source"] if "benign_source" in df.columns else [])
    df = df[keep_cols].copy()

    n_before = len(df)
    df["query"] = df["query"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["query", "label"])
    df = df[df["query"].str.len() > 0]
    df = df[df["label"].isin([0, 1])]
    df["label"] = df["label"].astype(int)

    df = df.drop_duplicates(subset=["query"])
    n_after = len(df)
    logger.info("Cleaned: %d → %d rows (%d removed)", n_before, n_after, n_before - n_after)

    malicious_mask = df["label"] == 1
    df["attack_family"] = "Benign"
    df.loc[malicious_mask, "attack_family"] = _assign_families_series(
        df.loc[malicious_mask, "query"]
    )

    fam_counts = df[malicious_mask]["attack_family"].value_counts()
    logger.info("Attack family distribution (malicious only):\n%s", fam_counts.to_string())

    # Stratify on binary label — family-level stratification is unreliable for
    # rare families like Piggy-Backed (n=6).
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=train_val["label"],
        random_state=seed,
    )

    split = DataSplit(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )
    logger.info("Split complete:\n%s", split)
    return split


def make_loao_splits(
    split: DataSplit,
    family: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test) DataFrames for a single LOAO family hold-out.

    Two-sided protocol: train/val drop the excluded family's malicious rows;
    test = excluded-family malicious UNION all test-split benign, so both
    detection rate (recall) and false-positive rate are measurable (a
    malicious-only test set makes AUC undefined and hides over-flagging).
    """
    available = set(split.train["attack_family"].unique())
    if family not in available:
        raise ValueError(
            f"Family '{family}' not found in training split. Available: {sorted(available)}"
        )

    is_excluded_family = lambda df: (
        (df["label"] == 1) & (df["attack_family"] == family)
    )

    train_loao = split.train[~is_excluded_family(split.train)].reset_index(drop=True)
    val_loao   = split.val[~is_excluded_family(split.val)].reset_index(drop=True)

    test_mal  = split.test[is_excluded_family(split.test)]
    test_ben  = split.test[split.test["label"] == 0]
    test_loao = pd.concat([test_mal, test_ben], ignore_index=True)

    logger.info(
        "LOAO split for '%s': train=%d, val=%d, test=%d (mal=%d, ben=%d)",
        family, len(train_loao), len(val_loao), len(test_loao),
        len(test_mal), len(test_ben),
    )
    return train_loao, val_loao, test_loao


def _extract_csic_payload(url: object, content: object) -> str:
    """Extract injectable payload from URL params + POST body, URL-decoded."""
    parts: list[str] = []
    if pd.notna(url):
        try:
            clean = str(url).split(" HTTP/")[0]
            parsed = urllib.parse.urlparse(clean)
            decoded = urllib.parse.unquote(parsed.query)
            if decoded:
                parts.append(decoded)
        except Exception:
            pass
    if pd.notna(content) and str(content).strip() not in ("", "nan"):
        parts.append(urllib.parse.unquote(str(content)))
    return " ".join(parts).strip()


def load_csic_sqli_subset(path: str | Path) -> pd.DataFrame:
    """Load CSIC 2010 and return SQLi-positive rows only (Option A).

    Malicious rows without SQL injection patterns (XSS, path traversal, etc.)
    are excluded so CSIC only tests domain-shift on SQLi detection.
    """
    path = Path(path)
    if not path.exists():
        raise ValueError(f"CSIC dataset not found: {path}")

    df = pd.read_csv(path, encoding="utf-8")
    logger.info("Loaded CSIC: %d rows", len(df))

    df["query"] = df.apply(
        lambda r: _extract_csic_payload(r["URL"], r["content"]),
        axis=1,
    )
    df = df.rename(columns={"classification": "label"})[["query", "label"]].copy()

    # Drop rows where payload extraction produced empty text
    df = df[df["query"].str.len() > 0].copy()

    # For malicious rows: keep only SQLi-positive (Option A).
    # Use the compiled pattern directly to preserve re.IGNORECASE.
    mal = df[df["label"] == 1].copy()
    decoded = mal["query"].apply(lambda x: urllib.parse.unquote(str(x)))
    sqli_mask = decoded.apply(lambda x: bool(_CSIC_SQLI_PATTERN.search(x)))
    mal_sqli = mal[sqli_mask].copy()

    benign = df[df["label"] == 0].copy()

    result = pd.concat([benign, mal_sqli], ignore_index=True)
    result["source"] = "csic"
    result["attack_family"] = "Benign"
    result.loc[result["label"] == 1, "attack_family"] = _assign_families_series(
        result.loc[result["label"] == 1, "query"]
    )

    logger.info(
        "CSIC SQLi subset: %d benign + %d SQLi = %d total",
        len(benign), len(mal_sqli), len(result),
    )
    return result


class MemoryMappedSQLDataset(Dataset):
    def __init__(self, X, mask, labels: np.ndarray, groups: np.ndarray | None = None,
                 markers: np.ndarray | None = None):
        """
        PyTorch Dataset that loads (N, T, D) matrices lazily using memory mapping.
        groups: optional integer-encoded group IDs (e.g. attack family) for within-group Mixup.
        markers: optional (N, MARKER_DIM) marker-feature array (see
                 laftsm.models.marker_features). __getitem__ always returns a 5th
                 tensor so trainer.py has a single unpacking path regardless of
                 whether markers are in use; it is a (1,) zero placeholder when
                 markers is None.
        """
        if isinstance(X, (str, Path)):
            self.X = np.load(X, mmap_mode='r')
        else:
            self.X = X

        if isinstance(mask, (str, Path)):
            self.mask = np.load(mask, mmap_mode='r')
        else:
            self.mask = mask

        self.labels = labels
        self.groups = groups if groups is not None else (labels > 0.5).astype(np.int64)
        self.markers = markers

        assert len(self.X) == len(self.labels), f"Length mismatch: {len(self.X)} vs {len(self.labels)}"

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx].copy()).float()
        m = torch.from_numpy(self.mask[idx].copy()).long()
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        g = torch.tensor(int(self.groups[idx]), dtype=torch.long)
        mk = (torch.from_numpy(self.markers[idx].copy()).float()
              if self.markers is not None else torch.zeros(1, dtype=torch.float32))
        return x, m, y, g, mk

