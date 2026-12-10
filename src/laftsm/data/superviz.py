"""The Superviz25-SQL partition used by the transfer experiments.

``data/processed/superviz_partition_rows.json`` holds the row numbers of every part of the partition in the published
``dataset.csv`` (Zenodo record 17086037, MIT licence). ``build`` reads the query texts from the downloaded file,
writes ``<output>/data/superviz_partition.json`` and checks that its md5 equals that of the partition used in the
experiments. The repository distributes only the row numbers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from laftsm import runtime
from laftsm.runtime import PATHS

PARTITION_MD5 = "fd4b13ceacdb9899363a34ad4c8896c9"
ROWS_FILE = runtime.REPOSITORY_ROOT / "data" / "processed" / "superviz_partition_rows.json"


def partition_path() -> Path:
    """Location of the rebuilt partition file."""
    return PATHS.data / "superviz_partition.json"


def build(dataset: Path | None = None) -> Path:
    """Rebuild the partition file from the downloaded dataset; raise ValueError if its md5 differs."""
    dataset = PATHS.raw / "superviz25" / "dataset.csv" if dataset is None else Path(dataset)
    rows = json.loads(ROWS_FILE.read_text("utf-8"))
    df = pd.read_csv(dataset, usecols=["user_inputs", "attack_technique"], low_memory=False)
    out = dict(rows["header"])
    for part, r in rows["rows"].items():
        out[part] = {
            "mal_queries": df["user_inputs"].iloc[r["mal"]].tolist(),
            "ben_queries": df["user_inputs"].iloc[r["ben"]].tolist(),
            "mal_techniques": df["attack_technique"].iloc[r["mal"]].tolist(),
        }
    # the experiments read a file written with CRLF line ends; the bytes are reproduced exactly
    text = json.dumps(out, indent=2, ensure_ascii=False).replace("\n", "\r\n").encode("utf-8")
    got = hashlib.md5(text).hexdigest()
    if got != PARTITION_MD5:
        raise ValueError(f"rebuilt Superviz25-SQL partition has md5 {got}, expected {PARTITION_MD5}")
    target = partition_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text)
    print(f"{target}: {len(text)} bytes, md5 equal to that of the experiments")
    return target
