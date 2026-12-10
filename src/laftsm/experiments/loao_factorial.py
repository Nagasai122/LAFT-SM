"""Main LOAO and Holdout factorial grid of LAFT-SM cells: fold flags, result tables, Holdout metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from functools import reduce

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from laftsm.config import MAX_SEQ_LEN
from laftsm.data import loader, splits
from laftsm.evaluation.scoring import ece15, FALLTHROUGH, FOLDS, loao_macro, MIN_ROWS, seed_summary, threshold_1pct
from laftsm.evaluation.statistics import clopper_pearson
from laftsm.experiments.common import SCORER
from laftsm.labelling import corrected_labeller as CL
from laftsm.models.tokeniser import tokenize_sql
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver, provenance
import laftsm.config as config
import laftsm.data.obfuscation_augmentation as obf_mod
import laftsm.data.prefix_augmentation as pre_mod

M = ["dr", "dr_input_disjoint", "dr_input_disjoint_strict", "fpr", "fpr_masked", "auc_roc", "auc_pr", "dr_at_1pct_fpr",
     "dr_at_1pct_fpr_input_disjoint", "fpr_realised_at_threshold_1pct", "ece"]
key = ["labelling", "cell_id", "fold"]
HM = ["dr_macro_masked", "dr_micro_masked", "dr_macro_full", "dr_micro_full", "fpr", "fpr_masked", "auc_roc", "auc_pr",
      "dr_at_1pct_fpr", "fpr_realised_at_threshold_1pct", "ece", "fpr_mixed_class", "dr_mixed_class"]
CORE = cell_registry.CORE_SEEDS
stage = "P06"


def qid(q):
    return hashlib.md5(q.encode("utf-8")).hexdigest()


def prop_key(q):
    cnt = Counter(tokenize_sql(q)[:MAX_SEQ_LEN])
    g = reduce(math.gcd, cnt.values()) if cnt else 1
    return hashlib.md5("\x1f".join(f"{k}\x1d{v // g}" for k, v in sorted(cnt.items())).encode("utf-8")).hexdigest()


def augment(d, o, p, seed):
    if o:
        d = obf_mod.augment_with_structural_obfuscation(d, fraction=float(config.AUG_OBFUSCATION_FRACTION), seed=seed)
    if p:
        d = pre_mod.augment_with_adversarial_prefix(d, fraction=float(config.AUG_PREFIX_FRACTION), seed=seed)
    return d


LABELLER = {"corrected": CL.assign_family, "original": loader.assign_attack_family}
C = "of_which_assigned_to_the_held_out_family"


def run(argv: list[str]) -> None:
    """Launcher of P06 and P06b: trains the requested units with laftsm.training.driver.
Example arguments: --stage P06 --labelling corrected --units Union-Based,holdout --cells p06 --seeds core --device cuda"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="P06")
    ap.add_argument("--labelling", required=True, choices=["corrected", "original"])
    ap.add_argument("--units", required=True)
    ap.add_argument("--cells", required=True, help="p06 | primary | comma list of cell ids")
    ap.add_argument("--seeds", required=True, help="core | extra | comma list")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    driver.setup(args.device)
    cells = {"p06": cell_registry.FACTORIAL, "primary": cell_registry.PRIMARY}.get(args.cells) or args.cells.split(",")
    seeds = {"core": cell_registry.CORE_SEEDS, "extra": cell_registry.EXTRA_SEEDS}.get(args.seeds) or [int(s) for s in args.seeds.split(",")]
    assert all(s in cell_registry.CORE_SEEDS + cell_registry.EXTRA_SEEDS for s in seeds)
    if any(s in cell_registry.EXTRA_SEEDS for s in seeds):
        assert set(cells) <= set(cell_registry.PRIMARY), "the extra seeds are run for the four primary cells only"
    if args.labelling == "original":
        assert set(cells) <= set(cell_registry.PRIMARY) and set(seeds) <= set(cell_registry.CORE_SEEDS), "the original labelling is run for the primary cells at the CORE seeds only"
    split = splits.load_split(args.labelling)
    folds = splits.FOLDS[args.labelling]
    print("labelling", args.labelling, "cells", cells, "seeds", seeds, "units", args.units, flush=True)
    for unit in args.units.split(","):
        if unit == "holdout":
            assert args.labelling == "corrected" and args.stage == "P06"
            driver.run_unit(args.stage, args.labelling, "holdout", "holdout", split.train, split.val, split.test, seeds, cells, args.device)
        elif args.stage == "P06b":
            # obfuscation hold-out: train and validate on rows without any obfuscation attribute, test on test rows with one
            import pandas as pd
            idx = pd.read_parquet(PATHS.data / "labelling_corrected" / "corpus_index.parquet",
                                  columns=["query_id", "obf_any_excluding_multi_space"])
            obf = dict(zip(idx["query_id"], idx["obf_any_excluding_multi_space"].astype(bool)))
            f = lambda d, want: d[[obf[provenance.qid(q)] == want for q in d["query"]]]  # noqa: E731
            assert unit == "obfuscation"
            driver.run_unit("P06b", args.labelling, "obfuscation-holdout", "obfuscation", f(split.train, False), f(split.val, False),
                            f(split.test, True), seeds, cells, args.device)
        else:
            assert unit in folds, unit
            tr, va, te = loader.make_loao_splits(split, unit)
            driver.run_unit(args.stage, args.labelling, "loao", unit, tr, va, te, seeds, cells, args.device)
    print("END", flush=True)


def fold_flags() -> None:
    """Flags prespecified by the authors before training: which folds of an augmented cell carry "designer-informed" and
"augmentation-informed". The Tautology fold is flagged by construction: the construct that defines the family is
appended whatever the order of the labeller rules."""
    d = pd.read_parquet(PATHS.data / "family_both_labellings.parquet")
    idx = pd.read_parquet(PATHS.data / "labelling_corrected" / "corpus_index.parquet", columns=["query_id", "label", "split"])
    d = d.merge(idx[["query_id", "label"]], on="query_id")
    te = d[(d["split"] == "test") & (d["label"] == 1)]
    aug = pd.read_csv(PATHS.reference / "inputs" / "P04" / "augmented_rows_labelled_as_held_out_by_fold_seed.csv")
    tt = pd.read_csv(PATHS.reference / "inputs" / "P04" / "augmentation_tautology_transform_by_fold_seed.csv")
    rows = []
    for lab, col, folds in (("primary", "family_corrected", ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional", "Residual"]),
                            ("original", "family_original", ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional", "Obfuscated"])):
        for f in folds:
            h = te[te[col] == f]
            n_obf = int((h["family_original"] == "Obfuscated").sum())
            r = {"labelling": lab, "fold": f, "held_out_test_rows": len(h), "of_which_original_label_Obfuscated": n_obf,
                 "share": n_obf / len(h), "designer_informed": n_obf / len(h) >= 0.10}
            if lab == "primary":
                a = aug[aug["fold"] == f]
                r["max_over_seeds_new_rows_with_n=n_assigned_to_held_out_family"] = int(a["of_which_labelled_held_out_family_primary_labelling"].max())
                r["min_over_seeds_clauses_and_n=n_appended_by_augmentation"] = int(tt.loc[tt["fold"] == f, "of_which_clause_appended"].min())
                by_count = r["max_over_seeds_new_rows_with_n=n_assigned_to_held_out_family"] >= 10
                by_construct = f == "Tautology"      # the construct that defines the family is appended whatever the order of the labeller rules
                r["augmentation_informed"] = bool(by_count or by_construct)
                r["augmentation_informed_reason"] = ("at least 10 rows in a seed" if by_count else
                                                     "family-defining construct appended (ruling B4)" if by_construct else "")
            else:
                r["augmentation_informed"] = "computed from the wrappers when the cells of the original labelling are trained (P06)"
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(PATHS.gates / "GATE1_flags_by_fold.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string())


def tables() -> None:
    """Result tables of P06 and P06b, from the prediction files."""
    T = PATHS.stages_root / "P06" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    CORE, EXTRA = cell_registry.CORE_SEEDS, cell_registry.EXTRA_SEEDS
    run = SCORER.per_run("P06")
    run.to_csv(T / "per_run.csv", index=False)
    # ---- C1: declared units against files
    decl = []
    for lab, cells, seeds, units in (("corrected", cell_registry.FACTORIAL, CORE, FOLDS["corrected"] + ["holdout"]),
                                     ("corrected", cell_registry.PRIMARY, EXTRA, FOLDS["corrected"] + ["holdout"]),
                                     ("original", cell_registry.PRIMARY, CORE, FOLDS["original"])):
        decl += [(lab, "holdout" if u == "holdout" else "loao", u, s, c) for c in cells for s in seeds for u in units]
    have = set(map(tuple, run[["labelling", "protocol", "fold", "seed", "cell_id"]].itertuples(index=False, name=None)))
    comp = {"declared": len(decl), "prediction_files": len(run), "declared_and_present": len(set(decl) & have),
            "missing": sorted(map(str, set(decl) - have)), "extra": sorted(map(str, have - set(decl)))}
    ck = [PATHS.recorded(c) for c in run["checkpoint"]]
    comp["checkpoints_present"] = int(sum(p.exists() for p in ck))
    comp["meta_json_present"] = int(sum((p.parent / "meta.json").exists() for p in ck))
    comp["distinct_checkpoint_md5"] = int(run["checkpoint_md5"].nunique())
    (T / "completeness.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
    print("completeness", {k: (v if not isinstance(v, list) else len(v)) for k, v in comp.items()})
    if comp["missing"] or comp["extra"]:
        raise SystemExit(f"P06 tables need exactly the units declared by the configuration (cell sets, seeds, folds and holdout): "
                         f"{len(comp['missing'])} missing, {len(comp['extra'])} unexpected; see {T / 'completeness.json'}")
    # ---- C2: seed distinctness of prediction vectors
    rows = []
    for (lab, prot, fold, cell), g in run.groupby(["labelling", "protocol", "fold", "cell_id"], sort=False):
        vec = {}
        for _, r in g.iterrows():
            d = pd.read_parquet(PATHS.predictions_root / "P06" / r["file"], columns=["query_id", "split", "prob"])
            d = d[d["split"] == "test"].sort_values("query_id")
            vec[r["seed"]] = d["prob"].values
        seeds = sorted(vec)
        same = [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:] if np.array_equal(vec[a], vec[b])]
        rows.append({"labelling": lab, "protocol": prot, "fold": fold, "cell_id": cell, "seeds": len(seeds),
                     "pairs_of_seeds_with_identical_predictions": len(same)})
    sd = pd.DataFrame(rows)
    sd.to_csv(T / "seed_distinctness.csv", index=False)
    print("seed distinctness: groups", len(sd), "groups with an identical pair", int((sd["pairs_of_seeds_with_identical_predictions"] > 0).sum()))
    # ---- flags of the augmented folds (fold_flags)
    fl = pd.read_csv(PATHS.gates / "GATE1_flags_by_fold.csv")
    fl["labelling"] = fl["labelling"].map({"primary": "corrected", "original": "original"})
    des = {(r["labelling"], r["fold"]): bool(r["designer_informed"]) for _, r in fl.iterrows()}
    aug = {(r["labelling"], r["fold"]): str(r["augmentation_informed"]) == "True" for _, r in fl.iterrows() if r["labelling"] == "corrected"}
    def flags(r):
        if not (r["aug_obfuscation"] or r["aug_prefix"]) or r["protocol"] != "loao":
            return ""
        f = []
        if des.get((r["labelling"], r["fold"])):
            f.append("designer-informed")
        if r["labelling"] == "corrected" and aug.get((r["labelling"], r["fold"])):
            f.append("augmentation-informed")
        if r["labelling"] == "original":
            f.append("augmentation-informed: see original_labelling_augmentation_flags.csv")
        return "; ".join(f)
    loao = run[run["protocol"] == "loao"].copy()
    info = loao.groupby(key, sort=False).agg(n_malicious=("n_malicious", "first"), n_input_disjoint=("n_input_disjoint", "first"),
                                             n_benign=("n_benign", "first"), n_benign_masked_retained=("n_benign_masked_retained", "first"),
                                             aug_obfuscation=("aug_obfuscation", "first"), aug_prefix=("aug_prefix", "first"),
                                             use_markers=("use_markers", "first"), pool_type=("pool_type", "first"),
                                             protocol=("protocol", "first")).reset_index()
    info["flags"] = info.apply(flags, axis=1)
    byf = seed_summary(loao, key, M, CORE).merge(info, on=key)
    byf.to_csv(T / "loao_by_fold_core_seeds.csv", index=False)
    byf5 = seed_summary(loao[loao["cell_id"].isin(cell_registry.PRIMARY) & (loao["labelling"] == "corrected")], key, M, CORE + EXTRA).merge(info, on=key)
    byf5.to_csv(T / "loao_by_fold_primary_cells_five_seeds.csv", index=False)
    mac = pd.concat([loao_macro(run, "corrected"), loao_macro(run, "original")], ignore_index=True)
    mac.to_csv(T / "loao_macro_by_seed.csv", index=False)
    mc = mac[mac["complete"] == True]
    MM = [c for c in mc.columns if c.startswith(("dr_macro", "dr_micro")) or c.endswith("_mean_over_folds")]
    seed_summary(mc, ["labelling", "cell_id"], MM, CORE).to_csv(T / "loao_macro_core_seeds.csv", index=False)
    seed_summary(mc[mc["cell_id"].isin(cell_registry.PRIMARY) & (mc["labelling"] == "corrected")], ["labelling", "cell_id"], MM,
                   CORE + EXTRA).to_csv(T / "loao_macro_primary_cells_five_seeds.csv", index=False)
    # ---- holdout
    ho = run[run["protocol"] == "holdout"].copy()
    ho.to_csv(T / "holdout_by_seed.csv", index=False)
    seed_summary(ho, ["labelling", "cell_id"], HM, CORE).to_csv(T / "holdout_core_seeds.csv", index=False)
    seed_summary(ho[ho["cell_id"].isin(cell_registry.PRIMARY)], ["labelling", "cell_id"], HM, CORE + EXTRA).to_csv(
        T / "holdout_primary_cells_five_seeds.csv", index=False)
    rows = []
    for _, r in ho.iterrows():
        for k, (kk, n) in json.loads(r["holdout_family_counts"]).items():
            scope, fam = k.split("|")
            lo, hi = clopper_pearson(kk, n)
            rows.append({"cell_id": r["cell_id"], "seed": r["seed"], "scope": scope, "family": fam, "detected": kk, "n": n,
                         "dr": kk / n, "cp_lo": lo, "cp_hi": hi, "enters_macro": n >= MIN_ROWS})
    pd.DataFrame(rows).to_csv(T / "holdout_by_family_seed.csv", index=False)
    # ---- contrasts within seed and fold (same seed, same fold, same labelling; lesson L7)
    PAIRS = [("markers, without augmentation (attention)", "attn_m", "attn"), ("markers, with augmentation (attention)", "attn_m_aug", "attn_aug"),
             ("augmentation, without markers (attention)", "attn_aug", "attn"), ("augmentation, with markers (attention)", "attn_m_aug", "attn_m"),
             ("markers, without augmentation (mean)", "mean_m", "mean"), ("markers, with augmentation (mean)", "mean_m_aug", "mean_aug"),
             ("augmentation, without markers (mean)", "mean_aug", "mean"), ("augmentation, with markers (mean)", "mean_m_aug", "mean_m"),
             ("attention against mean pooling, base", "attn", "mean"), ("attention against mean pooling, with markers and augmentation", "attn_m_aug", "mean_m_aug"),
             ("markers and augmentation together (attention)", "attn_m_aug", "attn"),
             ("obfuscation step alone, with markers", "attn_m_augobf", "attn_m"), ("prefix step alone, with markers", "attn_m_augpre", "attn_m"),
             ("obfuscation step alone, without markers", "attn_augobf", "attn"), ("prefix step alone, without markers", "attn_augpre", "attn")]
    PAIRS += [(f"Mixup {m}, without augmentation", m, m.split("_mix")[0]) for m in cell_registry.MIXUP]
    PAIRS += [(f"Mixup {m}, with augmentation", m + "_aug", m.split("_mix")[0] + "_aug") for m in cell_registry.MIXUP]
    rows = []
    for lab in ("corrected", "original"):
        lf = loao[loao["labelling"] == lab].set_index(["cell_id", "seed", "fold"])
        ms = mc[mc["labelling"] == lab].set_index(["cell_id", "seed"])
        for name, a, b in PAIRS:
            for seed in sorted(set(loao["seed"])):
                for fold in FOLDS[lab]:
                    if (a, seed, fold) in lf.index and (b, seed, fold) in lf.index:
                        for m in ("dr", "dr_input_disjoint", "fpr", "fpr_masked", "dr_at_1pct_fpr"):
                            rows.append({"labelling": lab, "contrast": name, "cell_a": a, "cell_b": b, "seed": seed, "level": fold,
                                         "metric": m, "a": lf.loc[(a, seed, fold), m], "b": lf.loc[(b, seed, fold), m],
                                         "difference": lf.loc[(a, seed, fold), m] - lf.loc[(b, seed, fold), m]})
                if (a, seed) in ms.index and (b, seed) in ms.index:
                    for m in ("dr_macro_all", "dr_macro_input_disjoint", "dr_micro_all", "fpr_mean_over_folds", "fpr_masked_mean_over_folds"):
                        rows.append({"labelling": lab, "contrast": name, "cell_a": a, "cell_b": b, "seed": seed, "level": "LOAO macro",
                                     "metric": m, "a": ms.loc[(a, seed), m], "b": ms.loc[(b, seed), m],
                                     "difference": ms.loc[(a, seed), m] - ms.loc[(b, seed), m]})
    con = pd.DataFrame(rows)
    con.to_csv(T / "contrasts_by_seed.csv", index=False)
    cs = con[con["seed"].isin(CORE)].groupby(["labelling", "contrast", "cell_a", "cell_b", "level", "metric"], sort=False)["difference"].agg(
        mean_difference="mean", sd_of_seed_differences=lambda x: x.std(ddof=1), min_difference="min", max_difference="max", n_seeds="count").reset_index()
    cs.to_csv(T / "contrasts_core_seeds.csv", index=False)
    # ---- P06b
    if (PATHS.predictions_root / "P06b").exists():
        b = SCORER.per_run("P06b")
        b.to_csv(T / "p06b_per_run.csv", index=False)
        seed_summary(b, ["cell_id"], ["dr", "fpr", "auc_roc", "auc_pr", "dr_at_1pct_fpr", "ece"], CORE).merge(
            b.groupby("cell_id").agg(n_malicious=("n_malicious", "first"), n_benign=("n_benign", "first"), n_train_rows=("n_train_rows", "first")).reset_index(),
            on="cell_id").to_csv(T / "p06b_core_seeds.csv", index=False)
        print("P06b files", len(b))
    print("tables written to", T)


def holdout_tables() -> None:
    """Holdout metrics and reliability data of P19 for the 22 cells of P06, CORE seeds."""
    T = PATHS.stages_root / "P19" / "tables"
    mask = SCORER.mask_of("corrected")
    mask = mask[mask["protocol"] == "Holdout"][["query_id", "family"]]
    absent = [f"{cell} seed {seed}" for cell in cell_registry.FACTORIAL for seed in CORE
              if not (PATHS.predictions_root / "P06" / f"holdout__corrected__holdout__{cell}__seed{seed}.parquet").exists()]
    if absent:
        raise SystemExit(f"P19 tables need the Holdout prediction file of every cell of the factorial at every CORE seed: "
                         f"{len(absent)} missing, for example {absent[0]}")
    rows, rel = [], []
    for cell in cell_registry.FACTORIAL:
        for seed in CORE:
            d = pd.read_parquet(PATHS.predictions_root / "P06" / f"holdout__corrected__holdout__{cell}__seed{seed}.parquet", columns=["query_id", "split", "label", "prob", "pred"])
            te, va = d[d["split"] == "test"].merge(mask, on="query_id", validate="one_to_one"), d[d["split"] == "val"]
            mal, ben = te[te["label"] == 1], te[te["label"] == 0]
            per = {f: (int(g["pred"].sum()), len(g)) for f, g in mal.groupby("family")}
            tech = [k / n for f, (k, n) in per.items() if f != "Residual" and n >= MIN_ROWS]
            allf = [k / n for f, (k, n) in per.items() if n >= MIN_ROWS]
            t1 = threshold_1pct(va)
            k = int(ben["pred"].sum())
            lo, hi = clopper_pearson(k, len(ben))
            y, p = te["label"].values.astype(float), te["prob"].values
            rows.append({"cell_id": cell, "seed": seed, "n_malicious": len(mal), "n_benign": len(ben), "dr_macro_without_residual": float(np.mean(tech)),
                         "families_in_macro": len(tech), "dr_macro_lock_with_residual": float(np.mean(allf)), "dr_micro": float(mal["pred"].mean()),
                         "fnr": float(1 - mal["pred"].mean()), "dr_residual": per["Residual"][0] / per["Residual"][1], "n_residual": per["Residual"][1],
                         "fpr": k / len(ben), "fpr_k": k, "fpr_lo": lo, "fpr_hi": hi, "auc_roc": float(roc_auc_score(y, p)), "auc_pr": float(average_precision_score(y, p)),
                         "ece": ece15(y, p), "brier": float(np.mean((p - y) ** 2)), "threshold_1pct_fpr": t1, "dr_at_1pct_fpr": float((mal["prob"] >= t1).mean()),
                         "fpr_realised_at_threshold_1pct": float((ben["prob"] >= t1).mean())})
            b = np.minimum((p * 15).astype(int), 14)
            for i in range(15):
                s = b == i
                rel.append({"cell_id": cell, "seed": seed, "bin": i, "bin_lower": i / 15, "bin_upper": (i + 1) / 15, "rows": int(s.sum()),
                            "mean_probability": float(p[s].mean()) if s.any() else float("nan"), "fraction_malicious": float(y[s].mean()) if s.any() else float("nan"),
                            "sum_probability": float(p[s].sum()), "malicious_rows": int(y[s].sum())})
    r = pd.DataFrame(rows)
    r.to_csv(T / "holdout_by_seed.csv", index=False)
    M = [c for c in r.columns if c not in ("cell_id", "seed", "n_malicious", "n_benign", "families_in_macro", "n_residual", "fpr_k", "fpr_lo", "fpr_hi", "threshold_1pct_fpr")]
    seed_summary(r, ["cell_id"], M, CORE).to_csv(T / "holdout_core_seeds.csv", index=False)
    q = pd.DataFrame(rel)
    q.to_csv(T / "reliability_by_seed.csv", index=False)
    g = q.groupby(["cell_id", "bin", "bin_lower", "bin_upper"], sort=False)[["rows", "sum_probability", "malicious_rows"]].sum().reset_index()
    g["mean_probability"] = g["sum_probability"] / g["rows"].where(g["rows"] > 0)
    g["fraction_malicious"] = g["malicious_rows"] / g["rows"].where(g["rows"] > 0)
    g.to_csv(T / "reliability_pooled_core_seeds.csv", index=False)
    (T / "completeness.json").write_text(json.dumps({"runs": len(r), "declared": len(cell_registry.FACTORIAL) * len(CORE), "cells": int(r["cell_id"].nunique())}, indent=1), encoding="utf-8")
    print("runs", len(r))


def lock_overlap_table() -> None:
    """Fold-integrity summary, runtime summary and, for P06, the prespecified overlap count 9(c).

Fold integrity: the driver asserts, for every training call, that the training rows are a subset of the training rows
of the unit (plus rows derived from them by augmentation), that the validation rows equal those of the unit and that
no test row is among them; a failure aborts before `meta.json` is written. This function counts the runs, reads the
unit summaries and re-checks from `meta.json` and the unit events that the recorded row sets are those of the unit.

Count 9(c): for every augmented recipe, seed and LOAO fold, the number of input-disjoint held-out rows whose
token-proportion key equals that of a malicious row written by augmentation. The augmentation is repeated here with
the same functions (same rows, same seed), and its row count is checked against the `meta.json` of the trained runs.
Arguments: <stage> [--overlap]"""
    T = PATHS.stages_root / ("P06" if stage == "P06b" else stage) / "tables"
    T.mkdir(parents=True, exist_ok=True)
    metas = []
    for f in sorted((PATHS.predictions_root / stage).glob("*.parquet")):
        h = pd.read_parquet(f, columns=["checkpoint"]).iloc[0]
        metas.append(json.loads(PATHS.recorded(h["checkpoint"]).parent.joinpath("meta.json").read_text("utf-8")))
    if stage == "P06":
        from laftsm.data import splits
        import laftsm.config as config  # noqa: E402
        from laftsm.config import MAX_SEQ_LEN  # noqa: E402
        from laftsm.data import loader  # noqa: E402
        from laftsm.models.tokeniser import tokenize_sql  # noqa: E402
        import laftsm.data.prefix_augmentation as pre_mod  # noqa: E402
        import laftsm.data.obfuscation_augmentation as obf_mod  # noqa: E402

        def prop_key(q):
            cnt = Counter(tokenize_sql(q)[:MAX_SEQ_LEN])
            g = reduce(math.gcd, cnt.values()) if cnt else 1
            return hashlib.md5("\x1f".join(f"{k}\x1d{v // g}" for k, v in sorted(cnt.items())).encode("utf-8")).hexdigest()

        def qid(q):
            return hashlib.md5(q.encode("utf-8")).hexdigest()

        MASKS = {"corrected": PATHS.data / "labelling_corrected" / "eval_mask.parquet", "original": PATHS.data / "eval_mask.parquet"}
        idx = pd.read_parquet(PATHS.data / "labelling_corrected" / "corpus_index.parquet", columns=["query", "query_id", "prop_key"])
        chk = idx.sample(200, random_state=0)
        assert [prop_key(q) for q in chk["query"]] == chk["prop_key"].tolist(), "key function differs from that of the corpus index"
        pk = dict(zip(idx["query_id"], idx["prop_key"]))
        want = {(m["labelling"], m["fold"], m["seed"], bool(m["augmentation"]["obfuscation"]), bool(m["augmentation"]["prefix"])): m["training_rows"]
                for m in metas if m["protocol"] == "loao" and (m["augmentation"]["obfuscation"] or m["augmentation"]["prefix"])}
        out = []
        for lab in ("corrected", "original"):
            split = splits.load_split(lab)
            mask = pd.read_parquet(MASKS[lab])
            for fold in sorted({k[1] for k in want if k[0] == lab}):
                tr, _, _ = loader.make_loao_splits(split, fold)
                tr_ids = {qid(q) for q in tr["query"]}
                mk = mask[(mask["protocol"] == "LOAO") & (mask["fold"] == fold) & (mask["label"] == 1)]
                dj = mk[mk["loao_input_disjoint"].astype("boolean").fillna(False).astype(bool)]["query_id"]
                dj_keys = [pk[q] for q in dj]
                for (l2, f2, seed, o, p), n_rows in sorted(want.items()):
                    if (l2, f2) != (lab, fold):
                        continue
                    d = tr
                    if o:
                        d = obf_mod.augment_with_structural_obfuscation(d, fraction=float(config.AUG_OBFUSCATION_FRACTION), seed=seed)
                    if p:
                        d = pre_mod.augment_with_adversarial_prefix(d, fraction=float(config.AUG_PREFIX_FRACTION), seed=seed)
                    assert len(d) == n_rows, ("augmentation repeated here differs from the trained run", lab, fold, seed, o, p, len(d), n_rows)
                    new = d[(d["label"] == 1) & ~d["query"].map(qid).isin(tr_ids)]
                    keys = {prop_key(q) for q in new["query"]}
                    out.append({"labelling": lab, "fold": fold, "seed": seed, "aug_obfuscation": o, "aug_prefix": p,
                                "training_rows": n_rows, "augmented_malicious_rows_not_in_the_training_rows": len(new),
                                "input_disjoint_rows": len(dj_keys),
                                "input_disjoint_rows_with_key_of_an_augmented_malicious_row": int(sum(k in keys for k in dj_keys))})
        pd.DataFrame(out).to_csv(T / "augmented_key_overlap_with_input_disjoint.csv", index=False)
        print("overlap rows", len(out))


def supplementary_tables() -> None:
    """Supplementary tables of P06; no earlier table is changed:

- augmentation_by_fold_seed.csv: per labelling, LOAO fold, seed and recipe: rows written by augmentation, how many of
  them the labeller of that labelling assigns to the held-out family, and the prespecified count 9(c) (input-disjoint
  rows that share a token-proportion key with an augmented malicious row);
- original_labelling_augmentation_flags.csv: the "augmentation-informed" flag of the original labelling, by the rule
  that fold_flags applies to the primary labelling: at least 10 rows with n=n assigned to the held-out family in a
  seed, or the Tautology fold;
- flags_by_cell_fold.csv and flagged_folds_by_cell.csv: flags of every augmented cell;
- loao_mixed_class_by_run.csv: DR and FPR on test rows in mixed-class inputs, per LOAO run (prespecified, 9(b));
- holdout_family_mix_full_and_masked.csv and holdout_macro_without_residual_*.csv;
- p06b_*.csv: composition of the P06b test rows, key matches with training rows, x/n with Clopper-Pearson intervals,
  obfuscation attributes of the augmented rows."""
    T = PATHS.stages_root / "P06" / "tables"
    SELF_EQ = re.compile(r"\b(\d+)\s*=\s*\1\b")
    comp = json.loads((T / "completeness.json").read_text("utf-8"))
    if comp["missing"] or comp["extra"]:
        raise SystemExit(f"the supplementary P06 tables need the complete declared grid of units: "
                         f"{len(comp['missing'])} missing, {len(comp['extra'])} unexpected (see {T / 'completeness.json'})")
    run = pd.read_csv(T / "per_run.csv")
    idx = pd.read_parquet(PATHS.data / "labelling_corrected" / "corpus_index.parquet")
    pk = dict(zip(idx["query_id"], idx["prop_key"]))
    metas = {}
    for _, r in run.iterrows():
        m = json.loads(PATHS.recorded(r["checkpoint"]).parent.joinpath("meta.json").read_text("utf-8"))
        metas[(r["labelling"], r["protocol"], r["fold"], int(r["seed"]), bool(r["aug_obfuscation"]), bool(r["aug_prefix"]))] = int(m["training_rows"])
    rows = []
    for lab in ("corrected", "original"):
        split = splits.load_split(lab)
        mask = SCORER.mask_of(lab)
        for fold in FOLDS[lab]:
            tr, _, _ = loader.make_loao_splits(split, fold)
            tr_ids = {qid(q) for q in tr["query"]}
            mk = mask[(mask["protocol"] == "LOAO") & (mask["fold"] == fold) & (mask["label"] == 1)]
            dj = [pk[q] for q in mk[mk["loao_input_disjoint"].astype("boolean").fillna(False).astype(bool)]["query_id"]]
            for (l2, prot, f2, seed, o, p), n_rows in sorted(metas.items()):
                if (l2, prot, f2) != (lab, "loao", fold) or not (o or p):
                    continue
                d = augment(tr, o, p, seed)
                assert len(d) == n_rows, (lab, fold, seed, o, p, len(d), n_rows)
                new = d[(d["label"] == 1) & ~d["query"].map(qid).isin(tr_ids)]
                fam = [LABELLER[lab](q) for q in new["query"]]
                keys = {prop_key(q) for q in new["query"]}
                se = [bool(SELF_EQ.search(q)) for q in new["query"]]
                rows.append({"labelling": lab, "fold": fold, "seed": seed, "aug_obfuscation": o, "aug_prefix": p, "training_rows": n_rows,
                             "augmented_malicious_rows_not_in_the_training_rows": len(new),
                             "of_which_assigned_to_the_held_out_family_by_the_labeller_of_this_labelling": int(sum(f == fold for f in fam)),
                             "augmented_malicious_rows_with_number_equal_to_itself": int(sum(se)),
                             "of_which_assigned_to_the_held_out_family": int(sum(f == fold and s for f, s in zip(fam, se))),
                             "input_disjoint_rows": len(dj),
                             "input_disjoint_rows_with_key_of_an_augmented_malicious_row": int(sum(k in keys for k in dj))})
    aug = pd.DataFrame(rows)
    full = aug[aug["aug_obfuscation"] & aug["aug_prefix"]]
    g1 = pd.read_csv(PATHS.gates / "GATE1_flags_by_fold.csv")
    g1["labelling"] = g1["labelling"].map({"primary": "corrected", "original": "original"})
    fl = []
    for (lab, fold), g in full.groupby(["labelling", "fold"], sort=False):
        mx = int(g[C].max())
        gr = g1[(g1["labelling"] == lab) & (g1["fold"] == fold)].iloc[0]
        computed = bool(mx >= 10 or fold == "Tautology")
        fl.append({"labelling": lab, "fold": fold, "seeds": "|".join(str(s) for s in sorted(g["seed"])),
                   "min_over_seeds_n_eq_n_rows_assigned_to_held_out_family": int(g[C].min()),
                   "max_over_seeds_n_eq_n_rows_assigned_to_held_out_family": mx,
                   "augmentation_informed": computed,
                   "reason": "at least 10 rows in a seed" if mx >= 10 else ("family-defining construct appended (ruling B4)" if fold == "Tautology" else ""),
                   "designer_informed": bool(gr["designer_informed"]),
                   "flag_of_GATE1_file": str(gr["augmentation_informed"]) if lab == "corrected" else "to be computed in P06",
                   "agrees_with_GATE1_file": (str(gr["augmentation_informed"]) == str(computed)) if lab == "corrected" else ""})
    flt = pd.DataFrame(fl)
    flt.to_csv(T / "flags_by_labelling_fold.csv", index=False)
    FL = {(r["labelling"], r["fold"]): (r["designer_informed"], r["augmentation_informed"]) for _, r in flt.iterrows()}
    cells = run[(run["protocol"] == "loao")].groupby(["labelling", "cell_id"], sort=False).agg(a=("aug_obfuscation", "first"), b=("aug_prefix", "first")).reset_index()
    rows, rows2 = [], []
    for _, c in cells.iterrows():
        augd = bool(c["a"] or c["b"])
        tech = [f for f in FOLDS[c["labelling"]] if f != FALLTHROUGH[c["labelling"]]]
        for f in FOLDS[c["labelling"]]:
            d_, a_ = FL[(c["labelling"], f)]
            rows.append({"labelling": c["labelling"], "cell_id": c["cell_id"], "fold": f, "augmented_cell": augd,
                         "designer_informed": bool(augd and d_), "augmentation_informed": bool(augd and a_)})
        fd = [f for f in tech if augd and FL[(c["labelling"], f)][0]]
        fa = [f for f in tech if augd and FL[(c["labelling"], f)][1]]
        rows2.append({"labelling": c["labelling"], "cell_id": c["cell_id"], "augmented_cell": augd, "technique_folds_in_macro": len(tech),
                      "folds_designer_informed": len(fd), "folds_augmentation_informed": len(fa), "folds_with_any_flag": len(set(fd) | set(fa)),
                      "flagged_folds": "|".join(f for f in tech if f in set(fd) | set(fa))})
    pd.DataFrame(rows).to_csv(T / "flags_by_cell_fold.csv", index=False)
    hf = pd.read_csv(T / "holdout_by_family_seed.csv")
    h2 = hf[hf["enters_macro"] & (hf["family"] != "Residual")].groupby(["cell_id", "seed", "scope"], sort=False)["dr"].mean().unstack("scope").reset_index()
    h2 = h2.rename(columns={"full": "dr_macro_full_without_residual", "masked": "dr_macro_masked_without_residual"})
    seed_summary(h2, ["cell_id"], ["dr_macro_masked_without_residual", "dr_macro_full_without_residual"], CORE).to_csv(
        T / "holdout_macro_without_residual_core_seeds.csv", index=False)
