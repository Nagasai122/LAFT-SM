"""Runtime settings: where inputs and outputs live, and the process environment.

Runtime settings never change a scientific result; the scientific settings are in laftsm.config. They are read
from the YAML file named by LAFTSM_LOCAL_CONFIG, else configs/local.yaml if it exists, else the defaults below.
LAFTSM_OUTPUT_ROOT, if set, overrides paths.output_root.

Output layout (under paths.output_root; <stage> is the stage identifier of the experiment registry, so that every
table, prediction and ledger source can be traced to the stage that produced it):
    data/                     merged corpus, corpus index, evaluation masks, labellings
    predictions/<stage>/      per-query probabilities, one Parquet file per trained or scored model
    models/<stage>/           checkpoints with their meta.json; models/_fasttext/<stage>/ the FastText models
    stages/<stage>/           result tables (tables/) and stage records of each stage
    gates/                    fold flags shared by several stages
    work/<name>/              intermediate artefacts (row sets, pooled vectors, raw timings, baseline outputs)
    logs/                     stage logs; the latency summaries read the timing logs
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

HOME_ENV_VAR = "LAFTSM_HOME"


def _repository_root() -> Path:
    """The source tree whose configs/, results/reference/ and data/ the commands read: LAFTSM_HOME if set (a clone or
    the extracted source archive, for an installed wheel), else the checkout of an editable installation."""
    raw = os.environ.get(HOME_ENV_VAR, "").strip()
    return Path(raw).expanduser().resolve() if raw else Path(__file__).resolve().parents[2]


REPOSITORY_ROOT = _repository_root()
LOCAL_CONFIG_ENV_VAR = "LAFTSM_LOCAL_CONFIG"
OUTPUT_ROOT_ENV_VAR = "LAFTSM_OUTPUT_ROOT"

DEFAULTS = {
    "paths": {"raw_data": "data/raw", "output_root": "outputs", "reference_results": "results/reference"},
}

# The environment of the reported runs. Thread pools are pinned to one thread (latency and exact reproduction);
# PYTHONHASHSEED and CUBLAS_WORKSPACE_CONFIG take effect only if set before the interpreter starts, so the
# command-line interface starts its worker process with them; pretrained weights come from the local cache only.
REPRODUCIBLE_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
}


def _resolve(raw: str | Path) -> Path:
    p = Path(str(raw).strip().strip('"').strip("'"))
    return p if p.is_absolute() else REPOSITORY_ROOT / p


def load_local_settings() -> dict:
    """The runtime settings in force, with defaults filled in."""
    raw = os.environ.get(LOCAL_CONFIG_ENV_VAR, "").strip()
    path = _resolve(raw) if raw else REPOSITORY_ROOT / "configs" / "local.yaml"
    loaded = {}
    if path.is_file():
        with open(path, encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
    elif raw:
        raise FileNotFoundError(f"{LOCAL_CONFIG_ENV_VAR} names a missing file: {path}")
    unknown = set(loaded) - set(DEFAULTS) | set(loaded.get("paths", {})) - set(DEFAULTS["paths"])
    if unknown:
        raise ValueError(f"unknown runtime settings in {path}: {sorted(unknown)}")
    settings = {"paths": {**DEFAULTS["paths"], **loaded.get("paths", {})}}
    if os.environ.get(OUTPUT_ROOT_ENV_VAR, "").strip():
        settings["paths"]["output_root"] = os.environ[OUTPUT_ROOT_ENV_VAR]
    return settings


@dataclass(frozen=True)
class Paths:
    """Locations of the raw data, the generated outputs and the reference results."""

    raw: Path
    output: Path
    reference: Path

    @classmethod
    def from_settings(cls, settings: dict) -> "Paths":
        p = settings["paths"]
        return cls(_resolve(p["raw_data"]), _resolve(p["output_root"]), _resolve(p["reference_results"]))

    @property
    def data(self) -> Path:
        return self.output / "data"

    @property
    def predictions_root(self) -> Path:
        return self.output / "predictions"

    def predictions(self, stage: str) -> Path:
        return self.predictions_root / stage

    @property
    def models_root(self) -> Path:
        return self.output / "models"

    def models(self, stage: str) -> Path:
        return self.models_root / stage

    def fasttext(self, stage: str) -> Path:
        return self.models_root / "_fasttext" / stage

    @property
    def stages_root(self) -> Path:
        return self.output / "stages"

    def stage(self, stage: str) -> Path:
        return self.stages_root / stage

    def tables(self, stage: str) -> Path:
        return self.stage(stage) / "tables"

    @property
    def gates(self) -> Path:
        return self.output / "gates"

    def work(self, name: str) -> Path:
        return self.output / "work" / name

    @property
    def logs(self) -> Path:
        return self.output / "logs"

    def relative(self, path: Path) -> str:
        """The form in which a generated path is recorded: relative to the output root, with forward slashes.

        Links are not followed: the recorded form is the path under the output root through which the file is read.
        """
        return Path(os.path.abspath(path)).relative_to(os.path.abspath(self.output)).as_posix()

    def recorded(self, recorded: str) -> Path:
        """Resolve a path recorded in a prediction or metadata file.

        Current records are relative to the output root. Records written by the original runs are relative to the
        original repository root and use its layout; LEGACY_RECORDED_PREFIXES maps them onto this layout.
        """
        for old, new in LEGACY_RECORDED_PREFIXES:
            if recorded.startswith(old):
                return self.output / (new + recorded[len(old):])
        return self.output / recorded


# Layout of the original runs (repository-relative) -> layout under the output root. Used only to resolve paths
# that historical prediction files and metadata record; the order matters (longest prefix first).
LEGACY_RECORDED_PREFIXES = (
    ("models_v3/_fasttext/", "models/_fasttext/"),
    ("models_v3/", "models/"),
    ("rerun_v3/preds/", "predictions/"),
    ("rerun_v3/out/data/", "data/"),
    ("rerun_v3/out/", "work/"),
    ("rerun_v3/stages/", "stages/"),
    ("rerun_v3/gates/", "gates/"),
    ("rerun_v3/logs/", "logs/"),
)


SETTINGS = load_local_settings()
PATHS = Paths.from_settings(SETTINGS)


# Values at interpreter start: PYTHONHASHSEED and the thread variables act when the process starts, and
# laftsm.utils.set_seeds later writes PYTHONHASHSEED for child processes only.
ENVIRONMENT_AT_START = {k: os.environ.get(k) for k in REPRODUCIBLE_ENVIRONMENT}


def missing_environment() -> dict[str, str]:
    """Variables of REPRODUCIBLE_ENVIRONMENT that were not set to their required value when this process started."""
    return {k: v for k, v in REPRODUCIBLE_ENVIRONMENT.items() if ENVIRONMENT_AT_START[k] != v}


def environment_metadata(device: str | None = None) -> dict:
    """Thread, seed and device settings of this process, recorded beside every trained model and timing."""
    meta = dict(ENVIRONMENT_AT_START)
    try:
        import torch
        meta["torch_num_threads"] = torch.get_num_threads()
        meta["cuda_available"] = bool(torch.cuda.is_available())
        if device is not None:
            meta["device"] = device
    except ImportError as exc:
        meta["torch"] = f"unavailable ({exc})"
    try:
        from threadpoolctl import threadpool_info
        meta["runtime_thread_pools"] = [{k: p.get(k) for k in ("user_api", "internal_api", "version", "num_threads")}
                                        for p in threadpool_info()]
    except ImportError as exc:
        meta["runtime_thread_pools"] = f"unavailable ({exc})"
    import numpy
    meta["numpy_version"] = numpy.__version__
    return meta
