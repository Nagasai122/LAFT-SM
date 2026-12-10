"""Dropout and hidden-width variants of the production cell."""
from __future__ import annotations

import argparse
import shutil

import pandas as pd

from laftsm.data import loader, splits
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver

VARIANTS = {"attn_m_aug_drop15": {"MLP_DROPOUT": 0.15}, "attn_m_aug_drop45": {"MLP_DROPOUT": 0.45},
            "attn_m_aug_hid96": {"MLP_HIDDEN_1": 96, "MLP_HIDDEN_2": 48}, "attn_m_aug_hid192": {"MLP_HIDDEN_1": 192, "MLP_HIDDEN_2": 96}}
_build = cell_registry.build_config


def build(cell, seed, device, marker_feature_mask=None):
    cfg = _build(cell, seed, device, marker_feature_mask=marker_feature_mask)
    assert set(VARIANTS[cell]) <= set(cfg)
    return {**cfg, **VARIANTS[cell]}


T = PATHS.stages_root / "P08b" / "tables"
FOLDS = ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional", "Residual"]
CELLS = ["attn_m_aug", "attn_m_aug_drop15", "attn_m_aug_drop45", "attn_m_aug_hid96", "attn_m_aug_hid192"]


def run(argv: list[str]) -> None:
    """Launcher of P08b: capacity variants (dropout and hidden widths) of attn_m_aug, trained by the common driver."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    for c in VARIANTS:
        cell_registry.DERIVED[c] = ("attn_m_aug", None)
    cell_registry.build_config = build
    driver.setup(a.device)
    split = splits.load_split("corrected")
    for unit in a.units.split(","):
        assert unit in splits.FOLDS["corrected"]
        src, dst = PATHS.models_root / "_fasttext" / "P06", PATHS.models_root / "_fasttext" / "P08b"
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob(f"fasttext__loao__corrected__{unit}.bin*"):
            if not (dst / f.name).exists():
                shutil.copy2(f, dst / f.name)
        tr, va, te = loader.make_loao_splits(split, unit)
        driver.run_unit("P08b", "corrected", "loao", unit, tr, va, te, cell_registry.CORE_SEEDS, list(VARIANTS), a.device, extra_meta={"variant_of": "attn_m_aug", "variants": VARIANTS})
    print("END", flush=True)


def tables() -> None:
    """P08b tables: capacity variants of attn_m_aug against the P06 reference. Unrounded; macro over the five technique folds, SD over seeds."""
    rows = []
    for c in CELLS:
        for s in (42, 123, 456):
            for f in FOLDS:
                d = pd.read_parquet(PATHS.predictions_root / ("P06" if c == "attn_m_aug" else "P08b") / f"loao__corrected__{f}__{c}__seed{s}.parquet", columns=["split", "label", "pred"])
                d = d[d["split"] == "test"]
                m, b = d[d["label"] == 1]["pred"], d[d["label"] == 0]["pred"]
                rows.append({"cell_id": c, "seed": s, "fold": f, "detected": int(m.sum()), "n_malicious": len(m), "false_positives": int(b.sum()), "n_benign": len(b),
                             "dr": m.mean(), "fpr": b.mean()})
    r = pd.DataFrame(rows)
    r.to_csv(T / "by_fold_seed.csv", index=False)
    g = r[r["fold"] != "Residual"].groupby(["cell_id", "seed"], sort=False)[["dr", "fpr"]].mean().reset_index()
    g["dr_difference"] = g["dr"] - g["seed"].map(g[g["cell_id"] == "attn_m_aug"].set_index("seed")["dr"])
    g.to_csv(T / "macro_by_seed.csv", index=False)
    k = g.groupby("cell_id", sort=False)[["dr", "fpr", "dr_difference"]].agg(["mean", "std"])
    k.columns = [f"{a}_{'sd' if b == 'std' else 'mean'}" for a, b in k.columns]
    k.reset_index().to_csv(T / "macro_core_seeds.csv", index=False)
    print(k.to_string())
