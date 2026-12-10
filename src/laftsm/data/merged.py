"""The merged corpus: Modified_SQL_Dataset.csv with the benign SQL of Spider (Yale, CC BY-SA 4.0).

The malicious payloads of Modified_SQL are kept as they are. Spider adds syntactically varied SELECT, JOIN and
aggregate queries as a second benign source. The column ``benign_source`` (``modified_sql`` or ``spider``) records
the source of every row, malicious rows included. Cleaning (deduplication, whitespace, label coercion) is left to
``laftsm.data.loader.load_sqli_dataset``, which reads the file written here.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from laftsm.runtime import PATHS

MERGED_FILE = "Modified_SQL_Merged.csv"

# Spider rows that match an injection signature are dropped instead of being trusted as benign. On the published
# Spider files the pattern matches no row; it guards against a changed download.
_INJECTION_SIGNATURE = re.compile(
    r"(?i)\b(?:or|and)\s+(?:\d+\s*=\s*\d+|'[^']*'\s*=\s*'[^']*')"   # tautology
    r"|--\s*\S|/\*.*?\*/"                                            # comment payload
    r"|;\s*(?:drop|insert|update|delete|create|exec|truncate)\b"     # stacked query
    r"|\b(?:sleep|benchmark|waitfor\s+delay|pg_sleep)\s*\("          # time-based
    r"|\b(?:extractvalue|updatexml)\s*\("                            # error-based
)


def load_spider_benign(raw: Path) -> pd.Series:
    """Distinct Spider queries of the training and validation files, without rows matching an injection signature."""
    frames = [pd.read_parquet(raw / "spider_train.parquet"), pd.read_parquet(raw / "spider_val.parquet")]
    queries = pd.concat(frames, ignore_index=True)["query"].astype(str).drop_duplicates()
    suspect = queries.apply(lambda s: bool(_INJECTION_SIGNATURE.search(s)))
    if suspect.any():
        print(f"dropping {int(suspect.sum())} Spider rows that match an injection signature:")
        for s in queries[suspect].head(5):
            print(f"  {s[:120]!r}")
    return queries[~suspect]


def build(raw: Path | None = None, out: Path | None = None) -> Path:
    """Write the merged corpus to ``<output>/data/Modified_SQL_Merged.csv`` (or ``out``) and return its path."""
    raw = PATHS.raw if raw is None else Path(raw)
    out = PATHS.data / MERGED_FILE if out is None else Path(out)
    mod = pd.read_csv(raw / "Modified_SQL_Dataset.csv")
    mod = mod.rename(columns={"Query": "query", "Label": "label"})[["query", "label"]]
    mod["benign_source"] = "modified_sql"
    spider = pd.DataFrame({"query": load_spider_benign(raw), "label": 0, "benign_source": "spider"})
    merged = pd.concat([mod, spider], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    counts = merged.groupby(["benign_source", "label"]).size().to_dict()
    print(f"{out}: {len(merged):,} rows; rows by (source, label): {counts}")
    return out
