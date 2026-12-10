"""Names shared by the experiment modules: the output layout, the scorer bound to it, and file checksums."""
from __future__ import annotations

import hashlib
from pathlib import Path

from laftsm.evaluation.scoring import Scorer
from laftsm.runtime import PATHS

MASKS = {"corrected": PATHS.data / "labelling_corrected" / "eval_mask.parquet",
         "original": PATHS.data / "eval_mask.parquet"}
SCORER = Scorer(PATHS.predictions_root, MASKS)


def md5_file(p: str | Path) -> str:
    """md5 of a file, read in 1 MiB blocks."""
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unit_dir(protocol: str, labelling: str, fold: str) -> str:
    """Name of a training unit: <protocol>__<labelling>__<fold>."""
    return f"{protocol}__{labelling}__{fold}"
