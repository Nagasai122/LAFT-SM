"""Train, validation and test split of the merged corpus under a chosen family labelling.

The loader (laftsm.data.loader) assigns the original family labels. Under the corrected labelling, the
`attack_family` column of the malicious rows is replaced in memory, by query id, before any fold is formed; the
labelling file is checked against the md5 that the relabelling stage recorded.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from laftsm.runtime import PATHS

# LOAO folds by labelling; the last fold of each collects the rows that no technique rule claims (fall-through)
FOLDS = {
    "original": ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional", "Obfuscated"],
    "corrected": ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional", "Residual"],
}


def qid(q: str) -> str:
    """Query identifier: md5 of the UTF-8 query text."""
    return hashlib.md5(q.encode("utf-8")).hexdigest()


def primary_labelling() -> str:
    return json.loads((PATHS.stage("P03") / "decision.json").read_text("utf-8"))["primary_labeller"]


def load_split(labelling: str, seed: int | None = None):
    """DataSplit of the loader under `labelling`; `seed` is the split seed (None: the loader's default, 42)."""
    from laftsm.config import SQLI_CSV
    from laftsm.data import loader
    assert labelling in FOLDS
    split = loader.load_sqli_dataset(str(SQLI_CSV)) if seed is None else \
        loader.load_sqli_dataset(str(SQLI_CSV), seed=seed)
    if labelling == "original":
        return split
    rec = json.loads((PATHS.stage("P03") / "relabel_summary.json").read_text("utf-8"))
    p = PATHS.data / "family_both_labellings.parquet"
    assert hashlib.md5(p.read_bytes()).hexdigest() == rec["md5"]["family_both_labellings"]
    fam = pd.read_parquet(p).set_index("query_id")["family_corrected"].to_dict()
    for name in ("train", "val", "test"):
        d = getattr(split, name)
        mal = d["label"] == 1
        new = [fam[qid(q)] for q in d.loc[mal, "query"]]
        d.loc[mal, "attack_family"] = new
        assert (d.loc[~mal, "attack_family"] == "Benign").all()
    return split
