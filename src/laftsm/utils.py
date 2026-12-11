"""Shared utilities for the SQLi detection pipeline."""

import os
import random

import numpy as np


def set_seeds(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (if available)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # Force cuDNN to use deterministic algorithms.
            # Without these two lines cuDNN selects the fastest (non-deterministic)
            # kernel each run, causing different results even with identical seeds.
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass




def cpu_model(cpuinfo: str = "/proc/cpuinfo") -> str:
    """Name of the processor as the operating system reports it (machine metadata of the latency records).

    Windows: the WMI processor name, as in the reported runs; Linux: the "model name" of /proc/cpuinfo; macOS: the
    brand string of sysctl. Any other case gives platform.processor(), or "UNKNOWN" when that is empty.
    """
    import platform
    import subprocess
    import sys
    if sys.platform == "win32":
        return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    try:
        with open(cpuinfo, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "UNKNOWN"


def content_digest(path) -> str:
    """SHA-256 of a prepared artefact in a form that admits two differences of the platform that wrote it, and no
    other.

    CSV: the row terminator (pandas ends rows with os.linesep, CRLF on Windows). CRLF outside quoted fields counts
    as LF; every other byte, those inside quoted fields included, is kept.

    parquet: the width of an integer column (numpy 1.x's default integer is int32 on Windows and int64 on Linux).
    An int32 column counts as int64; the shape, the column names and their order, every other dtype, the index,
    every value (a float in its shortest exact form), the Python type of every value of an object column and the
    position of every missing value are kept.

    Any other file: SHA-256 of its bytes."""
    import hashlib
    import json
    from pathlib import Path
    path = Path(path)
    digest = hashlib.sha256()
    if path.suffix == ".csv":
        parts = path.read_bytes().split(b'"')      # even parts lie outside quoted fields
        digest.update(b'"'.join(p.replace(b"\r\n", b"\n") if i % 2 == 0 else p for i, p in enumerate(parts)))
    elif path.suffix == ".parquet":
        import pandas as pd
        df = pd.read_parquet(path)
        index = df.index.to_frame(index=False)

        def width(dtypes):
            return ["int64" if str(d) == "int32" else str(d) for d in dtypes]
        digest.update(json.dumps({"shape": list(df.shape), "columns": [str(c) for c in df.columns],
                                  "dtypes": width(df.dtypes), "index": [str(n) for n in df.index.names],
                                  "index_dtypes": width(index.dtypes)}).encode("utf-8"))
        digest.update(df.to_csv(lineterminator="\n", na_rep="").encode("utf-8"))
        digest.update(df.isna().to_numpy().tobytes() + index.isna().to_numpy().tobytes())
        for c in df.columns:
            if df[c].dtype == object:
                digest.update(" ".join(type(v).__name__ for v in df[c]).encode("utf-8"))
    else:
        digest.update(path.read_bytes())
    return digest.hexdigest()
