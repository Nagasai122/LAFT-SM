"""Rule-disjoint marker cells."""
from __future__ import annotations

import argparse
import csv
import json
import shutil

import numpy as np
import pandas as pd

from laftsm.data import loader, splits
from laftsm.evaluation.statistics import mcnemar_exact_p as mcnemar
from laftsm.experiments.common import md5_file, SCORER
from laftsm.models.marker_features import FEATURE_NAMES
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver

T6D = driver.PATHS.stages_root / "P03" / "tables" / "p01_corrected" / "T6d_removal_sets_by_held_out_family.csv"
BASE = {"attn_m_ruledisjoint": "attn_m", "attn_m_ruledisjoint_aug": "attn_m_aug"}
D = ["difference_dr_all", "difference_dr_input_disjoint", "difference_fpr", "difference_fpr_masked"]


def run(argv: list[str]) -> None:
    """Launcher of P07: rule-disjoint cells, with the set of removed markers chosen per fold."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    driver.setup(args.device)
    with open(T6D, newline="", encoding="utf-8") as fh:
        removal = {r["rule"]: [m for m in r["reading_B"].split("|") if m] for r in csv.DictReader(fh)}
    print("removal table md5", md5_file(T6D), flush=True)
    split = splits.load_split("corrected")
    for unit in args.units.split(","):
        assert unit in splits.FOLDS["corrected"]
        rm = removal[unit]
        assert all(m in FEATURE_NAMES for m in rm)
        keep = [m for m in FEATURE_NAMES if m not in rm]
        print("fold", unit, "removal set", rm, "markers kept", keep, flush=True)
        src = PATHS.models_root / "_fasttext" / "P06" / f"fasttext__loao__corrected__{unit}.bin"
        dst = PATHS.models_root / "_fasttext" / "P07"
        dst.mkdir(parents=True, exist_ok=True)
        assert src.exists(), "P06 has not fitted the FastText model of this fold yet"
        for f in src.parent.glob(src.name + "*"):
            if not (dst / f.name).exists():
                shutil.copy2(f, dst / f.name)
        tr, va, te = loader.make_loao_splits(split, unit)
        driver.run_unit("P07", "corrected", "loao", unit, tr, va, te, cell_registry.CORE_SEEDS,
                        ["attn_m_ruledisjoint", "attn_m_ruledisjoint_aug"], args.device,
                        marker_mask_of=lambda cell, keep=keep: keep,
                        extra_meta={"removal_set": rm, "removal_reading": "B", "removal_table_md5": md5_file(T6D)})
    print("END", flush=True)


def tables() -> None:
    """P07 tables: rule-disjoint cells against their base cells (same seed, same fold)."""
    T = PATHS.stages_root / "P07" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    run = SCORER.per_run("P07")
    run.to_csv(T / "per_run.csv", index=False)
    base = pd.read_csv(PATHS.stages_root / "P06" / "tables" / "per_run.csv")
    base = base[(base["labelling"] == "corrected") & (base["protocol"] == "loao")]
    mask = SCORER.mask_of("corrected")
    rows = []
    for _, r in run.iterrows():
        bc = BASE[r["cell_id"]]
        br = base[(base["cell_id"] == bc) & (base["seed"] == r["seed"]) & (base["fold"] == r["fold"])]
        assert len(br) == 1, (bc, r["seed"], r["fold"])
        br = br.iloc[0]
        meta = json.loads(PATHS.recorded(r["checkpoint"]).parent.joinpath("meta.json").read_text("utf-8"))
        a = pd.read_parquet(PATHS.predictions_root / "P07" / r["file"], columns=["query_id", "split", "label", "pred", "prob"])
        b = pd.read_parquet(PATHS.predictions_root / "P06" / br["file"], columns=["query_id", "split", "label", "pred", "prob"])
        a, b = a[a["split"] == "test"], b[b["split"] == "test"]
        j = a.merge(b, on=["query_id", "label"], suffixes=("_rd", "_base"), validate="one_to_one")
        assert len(j) == len(a) == len(b)
        m = mask[(mask["protocol"] == "LOAO") & (mask["fold"] == r["fold"])][["query_id", "loao_input_disjoint", "primary_masked"]]
        j = j.merge(m, on="query_id", validate="one_to_one")
        out = {"fold": r["fold"], "seed": r["seed"], "cell_id": r["cell_id"], "base_cell": bc,
               "removal_set": "|".join(meta["removal_set"]), "markers_kept": "|".join(meta["marker_feature_mask"]),
               "predictions_identical_to_base": bool(np.array_equal(j["prob_rd"].values, j["prob_base"].values)),
               "max_abs_probability_difference": float(np.abs(j["prob_rd"] - j["prob_base"]).max())}
        for name, sel in (("malicious_all", j["label"] == 1),
                          ("malicious_input_disjoint", (j["label"] == 1) & j["loao_input_disjoint"].astype("boolean").fillna(False).astype(bool)),
                          ("benign_all", j["label"] == 0), ("benign_masked_retained", (j["label"] == 0) & ~j["primary_masked"])):
            s = j[sel]
            only_base = int(((s["pred_base"] == 1) & (s["pred_rd"] == 0)).sum())
            only_rd = int(((s["pred_base"] == 0) & (s["pred_rd"] == 1)).sum())
            out.update({f"n_{name}": len(s), f"rate_rd_{name}": float(s["pred_rd"].mean()) if len(s) else float("nan"),
                        f"rate_base_{name}": float(s["pred_base"].mean()) if len(s) else float("nan"),
                        f"flagged_by_base_only_{name}": only_base, f"flagged_by_rd_only_{name}": only_rd,
                        f"mcnemar_exact_p_{name}": mcnemar(only_base, only_rd)})
        rows.append(out)
    t = pd.DataFrame(rows)
    t.to_csv(T / "ruledisjoint_against_base_by_seed.csv", index=False)
    num = [c for c in t.columns if c.startswith("rate_")]
    t["difference_dr_all"] = t["rate_rd_malicious_all"] - t["rate_base_malicious_all"]
    t["difference_dr_input_disjoint"] = t["rate_rd_malicious_input_disjoint"] - t["rate_base_malicious_input_disjoint"]
    t["difference_fpr"] = t["rate_rd_benign_all"] - t["rate_base_benign_all"]
    t["difference_fpr_masked"] = t["rate_rd_benign_masked_retained"] - t["rate_base_benign_masked_retained"]
    t.to_csv(T / "ruledisjoint_against_base_by_seed.csv", index=False)
    g = t.groupby(["cell_id", "base_cell", "fold", "removal_set"], sort=False)
    s = g[num + D].mean().add_suffix("_mean").join(g[D].std(ddof=1).add_suffix("_sd")).join(g["seed"].nunique().rename("n_seeds")).reset_index()
    s.to_csv(T / "ruledisjoint_against_base_core_seeds.csv", index=False)
    # macro over the technique folds (Residual excluded), per seed, then mean and sd across seeds
    tech = t[t["fold"] != "Residual"]
    ms = tech.groupby(["cell_id", "base_cell", "seed"], sort=False)[num + D].mean().reset_index()
    ms.to_csv(T / "macro_by_seed.csv", index=False)
    gm = ms.groupby(["cell_id", "base_cell"], sort=False)
    gm[num + D].mean().add_suffix("_mean").join(gm[D].std(ddof=1).add_suffix("_sd")).join(gm["seed"].nunique().rename("n_seeds")).reset_index().to_csv(
        T / "macro_core_seeds.csv", index=False)
    comp = {"prediction_files": len(run), "declared": 36,
            "units_present": len(set(map(tuple, run[["fold", "seed", "cell_id"]].itertuples(index=False, name=None)))),
            "residual_runs_identical_to_base": int(t.loc[t["fold"] == "Residual", "predictions_identical_to_base"].sum()),
            "residual_runs": int((t["fold"] == "Residual").sum()), "seeds": sorted(int(x) for x in set(run["seed"])),
            "all_core": sorted(int(x) for x in set(run["seed"])) == cell_registry.CORE_SEEDS}
    (T / "completeness.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
    print(comp)
