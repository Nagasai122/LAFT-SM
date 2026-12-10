"""Scientific configuration: the validated settings file, the module constants derived from it, and the
trainer configuration of a run."""

from __future__ import annotations
import os
from pathlib import Path

import yaml

from laftsm import runtime

CONFIG_ENV_VAR = "LAFTSM_CONFIG"


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


REPORTED_CONFIG = _repository_root() / "configs" / "reported.yaml"

# Expected structure of the scientific configuration: section -> key -> type (a dict means a nested section).
# Unknown and missing keys are errors, so that a misspelt setting cannot fall back silently to a default.
_NUM = (int, float)
SCHEMA: dict = {
    "split": {"seed": int, "val_size": float, "test_size": float},
    "seeds": {"core": list, "extra": list},
    "families": {"original_labelling": list},
    "model": {"fasttext": {"dim": int, "window": int, "min_count": int, "epochs": int, "sg": int, "workers": int},
              "max_seq_len": int,
              "mlp": {"hidden_1": int, "hidden_2": int, "dropout": float}},
    "training": {"lr": float, "weight_decay": float, "batch_size": int, "max_epochs": int, "patience": int,
                 "lr_patience": int, "grad_clip": float, "use_amp": bool, "gpu_oom_min_batch": int,
                 "mixup": {"alpha": float, "ratio": float},
                 "augmentation": {"obfuscation_fraction": float, "prefix_fraction": float}},
    "cells": dict,
    "markers": {"all": list, "m5": list},
    "cell_sets": dict,
    "experiments": dict,
}
CELL_KEYS = {"pooling": str, "markers": bool, "aug_obfuscation": bool, "aug_prefix": bool, "mixup": (list, type(None))}


class ConfigError(ValueError):
    """The scientific configuration file does not match the schema."""


def _check(node, schema, where: str) -> None:
    if isinstance(schema, dict):
        if not isinstance(node, dict):
            raise ConfigError(f"{where}: expected a mapping")
        unknown, missing = set(node) - set(schema), set(schema) - set(node)
        if unknown or missing:
            raise ConfigError(f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
        for k, sub in schema.items():
            _check(node[k], sub, f"{where}.{k}")
        return
    want = _NUM if schema is float else schema
    if isinstance(node, bool) and want is not bool and bool not in (want if isinstance(want, tuple) else (want,)):
        raise ConfigError(f"{where}: expected {schema}, got a boolean")
    if not isinstance(node, want):
        raise ConfigError(f"{where}: expected {schema}, got {type(node).__name__}")


def validate(settings: dict) -> dict:
    """Check `settings` against SCHEMA and the cell definitions; return it unchanged."""
    _check(settings, SCHEMA, "config")
    for cell, d in settings["cells"].items():
        _check(d, CELL_KEYS, f"config.cells.{cell}")
        if d["pooling"] not in ("mean", "attention"):
            raise ConfigError(f"config.cells.{cell}.pooling: {d['pooling']!r}")
        if d["mixup"] is not None and (len(d["mixup"]) != 2 or d["mixup"][0] not in ("random", "same_class")
                                       or not isinstance(d["mixup"][1], bool)):
            raise ConfigError(f"config.cells.{cell}.mixup: expected [random|same_class, detach]")
    for name, cells in settings["cell_sets"].items():
        unknown = [c for c in cells if c not in settings["cells"]]
        if unknown:
            raise ConfigError(f"config.cell_sets.{name}: unknown cells {unknown}")
    unknown = set(settings["markers"]["m5"]) - set(settings["markers"]["all"])
    if unknown:
        raise ConfigError(f"config.markers.m5: unknown markers {sorted(unknown)}")
    _check_invocations(settings["experiments"])
    return settings


def _check_invocations(experiments: dict) -> None:
    """Every run operation of the registry has a list of invocations, each a list of strings."""
    from laftsm.experiments.registry import RUN, operations   # the registry imports no configuration

    known = {op.name for op in operations(RUN)}
    unknown, missing = set(experiments) - known, known - set(experiments)
    if unknown or missing:
        raise ConfigError(f"config.experiments: unknown operations {sorted(unknown)}, "
                          f"missing operations {sorted(missing)}")
    for name, invocations in experiments.items():
        if not isinstance(invocations, list) or not invocations or not all(
                isinstance(a, list) and all(isinstance(x, str) for x in a) for a in invocations):
            raise ConfigError(f"config.experiments.{name}: expected a non-empty list of argument lists")


def config_path() -> Path:
    """The scientific configuration in force: LAFTSM_CONFIG if set, else configs/reported.yaml."""
    raw = os.environ.get(CONFIG_ENV_VAR, "").strip()
    return Path(raw).resolve() if raw else REPORTED_CONFIG


def load_settings(path: Path | None = None) -> dict:
    path = config_path() if path is None else Path(path)
    with open(path, encoding="utf-8") as fh:
        return validate(yaml.safe_load(fh))


def is_reported_configuration(settings: dict | None = None) -> bool:
    """True when `settings` (default: the loaded settings) equal the reported configuration value by value."""
    return (SETTINGS if settings is None else settings) == load_settings(REPORTED_CONFIG)


# ── Directory layout (runtime settings: laftsm.runtime) ────────────────────────
ROOT        = runtime.REPOSITORY_ROOT
DATA_DIR    = runtime.PATHS.raw          # third-party raw datasets
OUTPUT_DIR  = runtime.PATHS.output       # every generated artefact; LAFTSM_OUTPUT_ROOT redirects it
MODEL_DIR   = OUTPUT_DIR / "models"


# ── Datasets ───────────────────────────────────────────────────────────────────
# SQLI_CSV is the merged corpus (laftsm.data.merged): the malicious and benign rows of Modified_SQL_Dataset and the
# benign Spider queries, with a `benign_source` column ("modified_sql" or "spider"). It is generated, so it lives
# under the output root; the raw files stay read-only under DATA_DIR.
SQLI_CSV_ORIGINAL = DATA_DIR / "Modified_SQL_Dataset.csv"        # pre-merge, unchanged
SQLI_CSV  = OUTPUT_DIR / "data" / "Modified_SQL_Merged.csv"
CSIC_CSV  = DATA_DIR / "csic_database.csv"


# ── Scientific settings (configs/reported.yaml or the file named by LAFTSM_CONFIG) ─────
# The module constants below are derived from the loaded file, so that every module reads one source. They are
# bound at import: set LAFTSM_CONFIG before laftsm is imported (the command-line interface does this).
SETTINGS = load_settings()

SEED = SETTINGS["split"]["seed"]
VAL_SIZE = SETTINGS["split"]["val_size"]       # train 70%, validation 15%, test 15%; applied before tokenisation
TEST_SIZE = SETTINGS["split"]["test_size"]

# LOAO folds of the original family labels (Piggy-Backed, n = 6, is excluded)
LOAO_FAMILIES = list(SETTINGS["families"]["original_labelling"])

_FT = SETTINGS["model"]["fasttext"]
FASTTEXT_DIM = _FT["dim"]
FASTTEXT_WINDOW = _FT["window"]
FASTTEXT_MIN_COUNT = _FT["min_count"]
FASTTEXT_EPOCHS = _FT["epochs"]
FASTTEXT_SG = _FT["sg"]                         # 1 = skip-gram
FASTTEXT_WORKERS = _FT["workers"]               # 1 = deterministic; more workers break exact reproducibility
MAX_SEQ_LEN = SETTINGS["model"]["max_seq_len"]  # sequences are padded or truncated to this many tokens

MLP_HIDDEN_1 = SETTINGS["model"]["mlp"]["hidden_1"]
MLP_HIDDEN_2 = SETTINGS["model"]["mlp"]["hidden_2"]
MLP_DROPOUT = SETTINGS["model"]["mlp"]["dropout"]

_TR = SETTINGS["training"]
LR = _TR["lr"]                                  # Adam
WEIGHT_DECAY = _TR["weight_decay"]
BATCH_SIZE = _TR["batch_size"]                  # drop_last=True for BatchNorm stability
MAX_EPOCHS = _TR["max_epochs"]
PATIENCE = _TR["patience"]                      # epochs without validation AUC-PR improvement before stopping
LR_PATIENCE = _TR["lr_patience"]                # epochs without improvement before the learning rate is halved
GRAD_CLIP = _TR["grad_clip"]
USE_AMP = _TR["use_amp"]                        # mixed precision; disabled automatically on CPU
GPU_OOM_MIN_BATCH = _TR["gpu_oom_min_batch"]    # after a CUDA out-of-memory error the batch is halved down to this
MIXUP_ALPHA = _TR["mixup"]["alpha"]             # Beta(alpha, alpha)
MIXUP_RATIO = _TR["mixup"]["ratio"]             # synthetic samples per real sample
# Fraction of training rows that gain a structurally obfuscated or a benign-prefixed copy; whether a cell uses
# either augmentation is set per cell (configs: cells.*.aug_obfuscation, aug_prefix).
AUG_OBFUSCATION_FRACTION = _TR["augmentation"]["obfuscation_fraction"]
AUG_PREFIX_FRACTION = _TR["augmentation"]["prefix_fraction"]


def build_train_config(
    pool_type: str = "attention",
    use_mixup: bool = True,
    model_subdir: str = "default",
    device: str = "cpu",
    mixup_pairing: str = "same_class",
    mixup_detach: bool = True,
    seed: int = SEED,
    use_markers: bool = False,
    marker_feature_mask: list[str] | None = None,
    mlp_dropout: float = MLP_DROPOUT,
    mlp_hidden1: int = MLP_HIDDEN_1,
    mlp_hidden2: int = MLP_HIDDEN_2,
    aug_obfuscation: bool | None = None,
    aug_prefix: bool | None = None,
) -> dict:
    """The configuration dict that laftsm.training.trainer.train() reads.

    pool_type           "attention" or "mean".
    use_mixup           train with latent Mixup (MIXUP_RATIO synthetic rows per real row); 0 when False.
    model_subdir        folder of the checkpoint under MODEL_DIR.
    device              torch device string.
    mixup_pairing       "same_class" or "random" (laftsm.training.mixup); ignored without Mixup.
    mixup_detach        True stops the gradient of the synthetic-row loss at the pooler; ignored without Mixup.
    seed                random seed of the run.
    use_markers         concatenate the eight marker features with the pooled vector before the MLP head; the
                        caller passes a "markers" array with the training and validation data.
    marker_feature_mask markers kept active (laftsm.models.marker_features); None keeps all eight.
    mlp_dropout, mlp_hidden1, mlp_hidden2
                        dropout after the first hidden layer and the two hidden widths of the MLP head.
    aug_obfuscation, aug_prefix
                        train on rows with a structurally obfuscated copy and on rows with a benign-prefixed copy.
                        None follows use_markers; the cells of configs: cells state both explicitly.
    """
    return {
        "POOL_TYPE":         pool_type,
        "MIXUP_ALPHA":       MIXUP_ALPHA,
        "MIXUP_RATIO":       MIXUP_RATIO if use_mixup else 0.0,
        "MIXUP_PAIRING":     mixup_pairing,
        "MIXUP_DETACH":      mixup_detach,
        "USE_MARKERS":       use_markers,
        "MARKER_FEATURE_MASK": marker_feature_mask,
        "AUG_OBFUSCATION":   use_markers if aug_obfuscation is None else bool(aug_obfuscation),
        "AUG_PREFIX":        use_markers if aug_prefix is None else bool(aug_prefix),
        "AUG_OBFUSCATION_FRACTION": AUG_OBFUSCATION_FRACTION,
        "AUG_PREFIX_FRACTION":      AUG_PREFIX_FRACTION,
        "MLP_DROPOUT":       mlp_dropout,
        "MLP_HIDDEN_1":      mlp_hidden1,
        "MLP_HIDDEN_2":      mlp_hidden2,
        "LR":                LR,
        "WEIGHT_DECAY":      WEIGHT_DECAY,
        "BATCH_SIZE":        BATCH_SIZE,
        "MAX_EPOCHS":        MAX_EPOCHS,
        "PATIENCE":          PATIENCE,
        "LR_PATIENCE":       LR_PATIENCE,
        "GRAD_CLIP":         GRAD_CLIP,
        "MODEL_DIR":         str(MODEL_DIR / model_subdir),
        "SEED":              seed,
        "device":            device,
        "USE_AMP":           USE_AMP,
        "GPU_OOM_MIN_BATCH": GPU_OOM_MIN_BATCH,
    }

