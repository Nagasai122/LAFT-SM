"""Download the raw files that have a direct link and check the sha256 of every raw file; the revisions of the
pretrained models.

The two Kaggle files (Modified_SQL_Dataset.csv, csic_database.csv) need an account and are placed in the raw-data
folder by hand (data/README.md).
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from laftsm.runtime import PATHS

SPIDER = "https://huggingface.co/datasets/xlangai/spider/resolve/main/spider/"
# path under the raw-data folder -> (download link or None, sha256)
FILES = {
    "Modified_SQL_Dataset.csv": (None, "60af1d160dcc5c3f61440dc8f0c019e8898243951e283402857c10294c6f5cc5"),
    "csic_database.csv": (None, "c420f0bc0464376de75b6c419a0ac226fe69fe12c8ac4908843273721e44e637"),
    "spider_train.parquet": (SPIDER + "train-00000-of-00001.parquet",
                             "cb4b681558f6f8f428e516fb94c5a1cb19c5a0a0c153c0618c8cc4a28115d4cb"),
    "spider_val.parquet": (SPIDER + "validation-00000-of-00001.parquet",
                           "c3e2a46303899a2d4afe3f6a3a62e59f8d589f241b3cbfb52356479b1f054888"),
}
SUPERVIZ = {
    "superviz25/dataset.csv": ("https://zenodo.org/api/records/17086037/files/dataset.csv/content",
                               "cd343652f37cd5d153a1cf417439e60c5e15f063642905b1d521cb5c5c96c4b5"),
}

# pretrained models of the reported runs -> commit of the Hugging Face repository (PROTOCOL_LOCK)
PRETRAINED = {
    "microsoft/codebert-base": "3b0952feddeffad0063f274080e3c23d75e7eb39",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}


def sha256(path: Path) -> str:
    """sha256 of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(superviz: bool = False, download: bool = True, raw: Path | None = None) -> dict[str, str]:
    """Download missing files that have a link (if ``download``) and return the state of every raw file:
    ``ok``, ``missing`` or ``sha256 differs``."""
    raw = PATHS.raw if raw is None else Path(raw)
    states = {}
    for name, (url, want) in {**FILES, **(SUPERVIZ if superviz else {})}.items():
        p = raw / name
        if not p.exists() and url and download:
            p.parent.mkdir(parents=True, exist_ok=True)
            part = p.with_name(p.name + ".part")          # an interrupted download never takes the final name
            urllib.request.urlretrieve(url, part)
            part.replace(p)
        states[name] = "missing" if not p.exists() else "ok" if sha256(p) == want else "sha256 differs"
    return states


def pretrained_revision(model_id: str) -> str | None:
    """The recorded revision of a pretrained model, or None for a model without one."""
    return PRETRAINED.get(model_id)


def pretrained_state(model_id: str) -> str:
    """``ok`` if the local Hugging Face cache holds the recorded revision of ``model_id`` (its configuration and a
    weights file), otherwise ``missing``. The cache's ``main`` reference plays no part: loading names the revision."""
    from huggingface_hub import try_to_load_from_cache
    revision = PRETRAINED[model_id]
    found = lambda name: isinstance(try_to_load_from_cache(model_id, name, revision=revision), str)  # noqa: E731
    return "ok" if found("config.json") and (found("model.safetensors") or found("pytorch_model.bin")) else "missing"


def fetch_pretrained() -> dict[str, str]:
    """Download the recorded revision of every pretrained model into the local cache and return its state."""
    from huggingface_hub import snapshot_download
    for model_id, revision in PRETRAINED.items():
        snapshot_download(model_id, revision=revision)
    return {m: pretrained_state(m) for m in PRETRAINED}
