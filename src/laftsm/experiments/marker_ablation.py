"""Leave-one-marker-out and five-marker cells."""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd

from laftsm.data import loader, splits
from laftsm.evaluation.statistics import holm, mcnemar_binomtest_p, mcnemar_exact_p as mcnemar
from laftsm.experiments.common import SCORER
from laftsm.models.marker_features import extract_marker_features, FEATURE_NAMES, STRUCTURAL_MARKER_NAMES
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver
import laftsm.config as config
import laftsm.data.obfuscation_augmentation as obf_mod
import laftsm.data.prefix_augmentation as pre_mod

D = ["difference_dr_all", "difference_dr_input_disjoint", "difference_fpr", "difference_fpr_masked"]
# ---- P08 additions (rationale items 4 and 5) ----
# Holm correction within each seed across (cell x technique fold), on the exact McNemar p of the held-out malicious rows;
# decision rule: a difference is called significant only if it survives in each of the three CORE seeds.
ALPHA = 0.05
T = PATHS.stages_root / "P08" / "tables"
CORE = [42, 123, 456]
alpha = 0.05


def kmin(level):
    k = 1
    while 2 * 0.5 ** k > level:
        k += 1
    return k


def run(argv: list[str]) -> None:
    """Launcher of P08: leave-one-marker-out cells of attn_m_aug and the five-marker cell attn_m5_aug."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--cells", default=",".join(cell_registry.MARKER_ABLATION))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    assert cell_registry.MARKERS == list(FEATURE_NAMES)
    assert cell_registry.M5 == [m for m in FEATURE_NAMES if m in STRUCTURAL_MARKER_NAMES and m != "mixed_case_keyword"]
    cells = args.cells.split(",")
    assert all(c in cell_registry.MARKER_ABLATION for c in cells)
    driver.setup(args.device)
    split = splits.load_split("corrected")
    for unit in args.units.split(","):
        assert unit in splits.FOLDS["corrected"]
        src = PATHS.models_root / "_fasttext" / "P06" / f"fasttext__loao__corrected__{unit}.bin"
        dst = PATHS.models_root / "_fasttext" / "P08"
        dst.mkdir(parents=True, exist_ok=True)
        assert src.exists()
        for f in src.parent.glob(src.name + "*"):
            if not (dst / f.name).exists():
                shutil.copy2(f, dst / f.name)
        tr, va, te = loader.make_loao_splits(split, unit)
        for cell in cells:   # one call per cell: extra_meta carries the removed markers of the cell
            keep = cell_registry.DERIVED[cell][1]
            assert keep and cell_registry.DERIVED[cell][0] == "attn_m_aug"
            driver.run_unit("P08", "corrected", "loao", unit, tr, va, te, cell_registry.CORE_SEEDS, [cell], args.device,
                            marker_mask_of=lambda c, keep=keep: keep,
                            extra_meta={"removed_markers": [m for m in FEATURE_NAMES if m not in keep], "base_cell": "attn_m_aug"})
    print("END", flush=True)


def tables() -> None:
    """P08 tables: leave-one-marker-out cells and attn_m5_aug against attn_m_aug of P06 (same seed, same fold)."""
    T = PATHS.stages_root / "P08" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    run = SCORER.per_run("P08")
    run.to_csv(T / "per_run.csv", index=False)
    base = pd.read_csv(PATHS.stages_root / "P06" / "tables" / "per_run.csv")
    base = base[(base["labelling"] == "corrected") & (base["protocol"] == "loao")]
    BASE = {c: "attn_m_aug" for c in cell_registry.MARKER_ABLATION}
    mask = SCORER.mask_of("corrected")
    rows = []
    for _, r in run.iterrows():
        bc = BASE[r["cell_id"]]
        br = base[(base["cell_id"] == bc) & (base["seed"] == r["seed"]) & (base["fold"] == r["fold"])]
        assert len(br) == 1, (bc, r["seed"], r["fold"])
        br = br.iloc[0]
        meta = json.loads(PATHS.recorded(r["checkpoint"]).parent.joinpath("meta.json").read_text("utf-8"))
        a = pd.read_parquet(PATHS.predictions_root / "P08" / r["file"], columns=["query_id", "split", "label", "pred", "prob"])
        b = pd.read_parquet(PATHS.predictions_root / "P06" / br["file"], columns=["query_id", "split", "label", "pred", "prob"])
        a, b = a[a["split"] == "test"], b[b["split"] == "test"]
        j = a.merge(b, on=["query_id", "label"], suffixes=("_abl", "_base"), validate="one_to_one")
        assert len(j) == len(a) == len(b)
        m = mask[(mask["protocol"] == "LOAO") & (mask["fold"] == r["fold"])][["query_id", "loao_input_disjoint", "primary_masked"]]
        j = j.merge(m, on="query_id", validate="one_to_one")
        out = {"fold": r["fold"], "seed": r["seed"], "cell_id": r["cell_id"], "base_cell": bc,
               "removal_set": "|".join(meta["removed_markers"]), "markers_kept": "|".join(meta["marker_feature_mask"]),
               "predictions_identical_to_base": bool(np.array_equal(j["prob_abl"].values, j["prob_base"].values)),
               "max_abs_probability_difference": float(np.abs(j["prob_abl"] - j["prob_base"]).max())}
        for name, sel in (("malicious_all", j["label"] == 1),
                          ("malicious_input_disjoint", (j["label"] == 1) & j["loao_input_disjoint"].astype("boolean").fillna(False).astype(bool)),
                          ("benign_all", j["label"] == 0), ("benign_masked_retained", (j["label"] == 0) & ~j["primary_masked"])):
            s = j[sel]
            only_base = int(((s["pred_base"] == 1) & (s["pred_abl"] == 0)).sum())
            only_abl = int(((s["pred_base"] == 0) & (s["pred_abl"] == 1)).sum())
            out.update({f"n_{name}": len(s), f"rate_abl_{name}": float(s["pred_abl"].mean()) if len(s) else float("nan"),
                        f"rate_base_{name}": float(s["pred_base"].mean()) if len(s) else float("nan"),
                        f"flagged_by_base_only_{name}": only_base, f"flagged_by_abl_only_{name}": only_abl,
                        f"mcnemar_exact_p_{name}": mcnemar(only_base, only_abl)})
        rows.append(out)
    t = pd.DataFrame(rows)
    t.to_csv(T / "ablation_against_base_by_seed.csv", index=False)
    num = [c for c in t.columns if c.startswith("rate_")]
    t["difference_dr_all"] = t["rate_abl_malicious_all"] - t["rate_base_malicious_all"]
    t["difference_dr_input_disjoint"] = t["rate_abl_malicious_input_disjoint"] - t["rate_base_malicious_input_disjoint"]
    t["difference_fpr"] = t["rate_abl_benign_all"] - t["rate_base_benign_all"]
    t["difference_fpr_masked"] = t["rate_abl_benign_masked_retained"] - t["rate_base_benign_masked_retained"]
    t.to_csv(T / "ablation_against_base_by_seed.csv", index=False)
    g = t.groupby(["cell_id", "base_cell", "fold", "removal_set"], sort=False)
    s = g[num + D].mean().add_suffix("_mean").join(g[D].std(ddof=1).add_suffix("_sd")).join(g["seed"].nunique().rename("n_seeds")).reset_index()
    s.to_csv(T / "ablation_against_base_core_seeds.csv", index=False)
    # macro over the technique folds (Residual excluded), per seed, then mean and sd across seeds
    tech = t[t["fold"] != "Residual"]
    ms = tech.groupby(["cell_id", "base_cell", "seed"], sort=False)[num + D].mean().reset_index()
    ms.to_csv(T / "macro_by_seed.csv", index=False)
    gm = ms.groupby(["cell_id", "base_cell"], sort=False)
    gm[num + D].mean().add_suffix("_mean").join(gm[D].std(ddof=1).add_suffix("_sd")).join(gm["seed"].nunique().rename("n_seeds")).reset_index().to_csv(
        T / "macro_core_seeds.csv", index=False)
    comp = {"prediction_files": len(run), "declared": 162,
            "units_present": len(set(map(tuple, run[["fold", "seed", "cell_id"]].itertuples(index=False, name=None)))),
            "residual_runs_identical_to_base": int(t.loc[t["fold"] == "Residual", "predictions_identical_to_base"].sum()),
            "residual_runs": int((t["fold"] == "Residual").sum()), "seeds": sorted(int(x) for x in set(run["seed"])),
            "all_core": sorted(int(x) for x in set(run["seed"])) == cell_registry.CORE_SEEDS}
    (T / "completeness.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
    print(comp)
    h = t[t["fold"] != "Residual"][["fold", "seed", "cell_id", "removal_set", "n_malicious_all", "rate_abl_malicious_all", "rate_base_malicious_all",
                                   "flagged_by_base_only_malicious_all", "flagged_by_abl_only_malicious_all", "mcnemar_exact_p_malicious_all"]].copy()
    h["holm_adjusted_p"] = np.nan
    for seed, g in h.groupby("seed"):
        h.loc[g.index, "holm_adjusted_p"] = holm(g["mcnemar_exact_p_malicious_all"].values)
    h["holm_family_size"] = h.groupby("seed")["cell_id"].transform("size")
    h["survives_holm"] = h["holm_adjusted_p"] < ALPHA
    h["direction"] = np.sign(h["rate_abl_malicious_all"] - h["rate_base_malicious_all"]).astype(int)
    h.to_csv(T / "mcnemar_holm_by_seed.csv", index=False)
    g = h.groupby(["cell_id", "removal_set", "fold"], sort=False)
    b5 = g.agg(n_seeds=("seed", "nunique"), seeds_surviving_holm=("survives_holm", "sum"), seeds_lower_dr_than_base=("direction", lambda s: int((s < 0).sum())),
               seeds_higher_dr_than_base=("direction", lambda s: int((s > 0).sum())), seeds_equal_dr=("direction", lambda s: int((s == 0).sum())),
               dr_ablated_mean=("rate_abl_malicious_all", "mean"), dr_base_mean=("rate_base_malicious_all", "mean")).reset_index()
    b5["significant_by_rule_B5"] = (b5["seeds_surviving_holm"] == 3) & ((b5["seeds_lower_dr_than_base"] == 3) | (b5["seeds_higher_dr_than_base"] == 3))
    b5["difference_dr_mean"] = b5["dr_ablated_mean"] - b5["dr_base_mean"]
    b5.to_csv(T / "dependence_by_family_and_marker.csv", index=False)
    split = splits.load_split("corrected")
    rows = []
    for name in ("train", "val", "test"):
        d = getattr(split, name)
        F = extract_marker_features(d["query"].tolist())
        grp = np.where(d["label"].values == 1, d["attack_family"].values, "Benign: " + d["benign_source"].astype(str).values)
        for gname in sorted(set(grp)):
            sel = grp == gname
            for k, mk in enumerate(FEATURE_NAMES):
                rows.append({"split": name, "group": gname, "marker": mk, "rows": int(sel.sum()), "rows_firing": int((F[sel, k] != 0).sum()),
                             "firing_rate": float((F[sel, k] != 0).mean())})
    pd.DataFrame(rows).to_csv(T / "marker_firing_by_split_group.csv", index=False)
    print("P08 additions written")


def posthoc_tables() -> None:
    """Post-hoc tables of P08, defined after the stage tables were read:
(1) firing of each marker on the training input of every run as the driver builds it (corpus rows of the fold, then
    the rows appended by obfuscation and by prefix augmentation at the seed of the run), per fold, seed, label, origin;
(2) Residual fold: exact McNemar of every P08 cell against the base run per seed, uncorrected, outside the Holm family;
(3) the smallest number of discordant rows, all in one direction, with which a test can survive Holm at the first and
    at the last rank of the family, and the corresponding difference in DR per fold;
(4) post hoc and descriptive: per fold, the largest absolute DR difference of the inert-marker cell over the seeds, and
    the cells whose mean difference exceeds it in absolute value."""
    split = splits.load_split("corrected")
    fire = []
    for fold in splits.FOLDS["corrected"]:
        tr = loader.make_loao_splits(split, fold)[0]
        n0 = len(tr)
        for seed in CORE:
            a = obf_mod.augment_with_structural_obfuscation(tr, fraction=float(config.AUG_OBFUSCATION_FRACTION), seed=seed)
            n1 = len(a)
            b = pre_mod.augment_with_adversarial_prefix(a, fraction=float(config.AUG_PREFIX_FRACTION), seed=seed)
            origin = np.where(np.arange(len(b)) < n0, "corpus", np.where(np.arange(len(b)) < n1, "obfuscation", "prefix"))
            F = extract_marker_features(b["query"].tolist()) != 0
            for o in ("corpus", "obfuscation", "prefix"):
                for lab in (0, 1):
                    s = (origin == o) & (b["label"].values == lab)
                    fire.append({"fold": fold, "seed": seed, "origin": o, "label": lab, "rows": int(s.sum()), "training_rows_total": len(b),
                                 **{m: int(F[s, i].sum()) for i, m in enumerate(FEATURE_NAMES)}})
            print("fired", fold, seed, len(b), flush=True)
    pd.DataFrame(fire).to_csv(T / "marker_firing_training_input_by_run.csv", index=False)
    res = []
    for f in sorted((PATHS.predictions_root / "P08").glob("loao__corrected__Residual__*.parquet")):
        cell, seed = f.stem.split("__")[3], int(f.stem.split("__")[4][4:])
        a = pd.read_parquet(f, columns=["query_id", "split", "label", "prob"]).query("split == 'test' and label == 1").set_index("query_id")["prob"]
        b = pd.read_parquet(PATHS.predictions_root / "P06" / f"loao__corrected__Residual__attn_m_aug__seed{seed}.parquet", columns=["query_id", "split", "label", "prob"]).query(
            "split == 'test' and label == 1").set_index("query_id")["prob"].loc[a.index]
        pa, pb = a.values >= 0.5, b.values >= 0.5
        x, y = int((pb & ~pa).sum()), int((pa & ~pb).sum())
        res.append({"fold": "Residual", "cell_id": cell, "seed": seed, "n_malicious": len(a), "dr_ablated": float(pa.mean()), "dr_base": float(pb.mean()),
                    "difference_dr": float(pa.mean() - pb.mean()), "flagged_by_base_only": x, "flagged_by_ablated_only": y,
                    "mcnemar_exact_p_uncorrected": mcnemar_binomtest_p(x, y)})
    r = pd.DataFrame(res).sort_values(["cell_id", "seed"])
    r.to_csv(T / "residual_tests_outside_holm_family.csv", index=False)
    g = r.groupby("cell_id", sort=False)
    g.agg(n_malicious=("n_malicious", "first"), dr_ablated_mean=("dr_ablated", "mean"), dr_base_mean=("dr_base", "mean"), difference_dr_mean=("difference_dr", "mean"),
          seeds_lower=("difference_dr", lambda s: int((s < 0).sum())), seeds_higher=("difference_dr", lambda s: int((s > 0).sum())),
          smallest_p_uncorrected=("mcnemar_exact_p_uncorrected", "min"), largest_p_uncorrected=("mcnemar_exact_p_uncorrected", "max")).reset_index().to_csv(T / "residual_summary_outside_holm_family.csv", index=False)
    h = pd.read_csv(T / "mcnemar_holm_by_seed.csv")
    m = int(h.groupby("seed").size().iloc[0])
    k_first, k_last = kmin(alpha / m), kmin(alpha)
    pw = h.drop_duplicates("fold")[["fold", "n_malicious_all"]].copy()
    pw["holm_family_size"] = m
    pw["discordant_rows_needed_first_rank"] = k_first
    pw["discordant_rows_needed_last_rank"] = k_last
    pw["smallest_difference_dr_first_rank"] = k_first / pw["n_malicious_all"]
    pw["smallest_difference_dr_last_rank"] = k_last / pw["n_malicious_all"]
    pw.to_csv(T / "rule_B5_detectable_difference_by_fold.csv", index=False)
    ab = pd.read_csv(T / "ablation_against_base_by_seed.csv")
    core = pd.read_csv(T / "ablation_against_base_core_seeds.csv")
    inert = ab[ab["cell_id"] == "attn_m_aug_loo_mixed_case_keyword"].groupby("fold")["difference_dr_all"].apply(lambda s: float(s.abs().max())).rename("inert_largest_abs_difference_dr")
    sc = core.merge(inert, left_on="fold", right_index=True)
    sc = sc[sc["cell_id"] != "attn_m_aug_loo_mixed_case_keyword"]
    # three states instead of a tolerance chosen after the results were seen; a fold whose scale is
    # zero has no scale; the two sides differ in aggregation (mean over three seeds against the largest single-seed value)
    diff = sc["difference_dr_all_mean"].abs() - sc["inert_largest_abs_difference_dr"]
    sc["scale_is_zero"] = sc["inert_largest_abs_difference_dr"] == 0
    sc["relation_to_scale"] = ["no scale" if z else ("equal within 1e-12" if abs(d) <= 1e-12 else ("above" if d > 0 else "below"))
                               for z, d in zip(sc["scale_is_zero"], diff)]
    sc[["fold", "cell_id", "difference_dr_all_mean", "inert_largest_abs_difference_dr", "scale_is_zero", "relation_to_scale"]].to_csv(T / "post_hoc_inert_scale.csv", index=False)
    print("written")
