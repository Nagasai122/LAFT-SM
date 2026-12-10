"""Prespecified statistical plan and post-hoc tests."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from laftsm.evaluation.statistics import clopper_pearson, holm, mcnemar_binomtest_p
from laftsm.experiments.common import SCORER
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry

CORE = [42, 123, 456]
TECH = ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional"]
K = [("K1", "markers given no augmentation", "attn_m", "attn"), ("K2", "markers given augmentation", "attn_m_aug", "attn_aug"),
     ("K3", "augmentation given no markers", "attn_aug", "attn"), ("K4", "augmentation given markers", "attn_m_aug", "attn_m"),
     ("K5", "full model against markers alone", "attn_m_aug", "markers_lr"), ("K6", "full model against CodeBERT", "attn_m_aug", "codebert"),
     ("K7", "full model against rule-disjoint markers", "attn_m_aug", "attn_m_ruledisjoint_aug")]
STAGE = {"attn": "P06", "attn_m": "P06", "attn_aug": "P06", "attn_m_aug": "P06", "markers_lr": "P09", "codebert": "P11", "attn_m_ruledisjoint_aug": "P07"}
ALPHA = 0.05


def mcnemar(a, b):
    """a, b: 0/1 arrays of the two cells on the same rows. Returns (A only, B only, exact two-sided p)."""
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return x, y, mcnemar_binomtest_p(x, y)


def tests(get, folds, contrasts, subsets):
    """get(cell, fold, seed) -> DataFrame indexed by query_id with columns label, pred, and one boolean column per subset."""
    rows = []
    for kid, kname, ca, cb in contrasts:
        for fold in folds:
            for seed in CORE:
                a, b = get(ca, fold, seed), get(cb, fold, seed)
                assert a.index.equals(b.index) and (a["label"].values == b["label"].values).all(), (kid, fold, seed)
                r = {"contrast": kid, "contrast_name": kname, "cell_a": ca, "cell_b": cb, "fold": fold, "seed": seed}
                for sname, lab in subsets:
                    sel = (a["label"].values == lab) & a[sname].values
                    pa, pb = a["pred"].values[sel], b["pred"].values[sel]
                    x, y, p = mcnemar(pa, pb)
                    tag = ("malicious_" if lab == 1 else "benign_") + sname
                    r.update({f"n_{tag}": int(sel.sum()), f"flagged_a_{tag}": int(pa.sum()), f"flagged_b_{tag}": int(pb.sum()), f"a_only_{tag}": x, f"b_only_{tag}": y,
                              f"rate_a_{tag}": float(pa.mean()) if sel.any() else float("nan"), f"rate_b_{tag}": float(pb.mean()) if sel.any() else float("nan"),
                              f"difference_{tag}": float(pa.mean() - pb.mean()) if sel.any() else float("nan"), f"mcnemar_exact_p_{tag}": p})
                rows.append(r)
    return pd.DataFrame(rows)


def add_holm(t, tag, family_cols=("seed",)):
    t[f"holm_adjusted_p_{tag}"] = np.nan
    for _, ix in t.groupby(list(family_cols)).groups.items():
        t.loc[ix, f"holm_adjusted_p_{tag}"] = holm(t.loc[ix, f"mcnemar_exact_p_{tag}"].values)
    t[f"holm_family_size_{tag}"] = t.groupby(list(family_cols))[f"mcnemar_exact_p_{tag}"].transform("size")
    t[f"survives_holm_{tag}"] = t[f"holm_adjusted_p_{tag}"] < ALPHA
    return t


def rule_b5(t, tag, keys=("contrast", "contrast_name", "cell_a", "cell_b", "fold")):
    out = []
    for k, g in t.groupby(list(keys), sort=False):
        d = g[f"difference_{tag}"].values
        sv = g[f"survives_holm_{tag}"].values
        same = bool((d > 0).all() or (d < 0).all())
        out.append({**dict(zip(keys, k)), "n_rows": int(g[f"n_{tag}"].iloc[0]), "rate_a_mean": float(g[f"rate_a_{tag}"].mean()), "rate_b_mean": float(g[f"rate_b_{tag}"].mean()),
                    "difference_mean": float(d.mean()), "difference_sd": float(d.std(ddof=1)), "seeds_a_higher": int((d > 0).sum()), "seeds_b_higher": int((d < 0).sum()),
                    "seeds_equal": int((d == 0).sum()), "seeds_surviving_holm": int(sv.sum()), "n_seeds": len(g),
                    "significant_by_rule_B5": bool(len(g) == 3 and sv.all() and same)})
    return pd.DataFrame(out)


SEEDS = [42, 123, 456]


def tables(argv: list[str]) -> None:
    """P21: the analysis of stages/P21/STATS_PLAN.md. usage: p21_tables.py [primary] [p12]
primary: sections 2, 3, 4.1, 4.2 of the plan (LOAO, primary labelling). p12: section 4.4 (Superviz25-SQL b and c)."""
    T = PATHS.stages_root / "P21" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    which = argv or ["primary"]
    if "primary" in which:
        mask = SCORER.mask_of("corrected")
        mask = mask[mask["protocol"] == "LOAO"]
        cache = {}

        def get(cell, fold, seed):
            k = (cell, fold, seed)
            if k not in cache:
                d = pd.read_parquet(PATHS.predictions_root / STAGE[cell] / f"loao__corrected__{fold}__{cell}__seed{seed}.parquet", columns=["query_id", "split", "label", "pred"])
                d = d[d["split"] == "test"].set_index("query_id").sort_index()
                m = mask[mask["fold"] == fold].set_index("query_id")
                assert set(d.index) == set(m.index), k
                d["all"] = True
                # the column is defined for held-out malicious rows only; benign rows are empty
                assert not (m.loc[d.index, "loao_input_disjoint"].isna() & (m.loc[d.index, "label"] == 1)).any(), k
                d["input_disjoint"] = m.loc[d.index, "loao_input_disjoint"].fillna(False).values.astype(bool)
                cache[k] = d
            return cache[k]

        SUB = [("all", 1), ("input_disjoint", 1), ("all", 0)]
        t = tests(get, TECH, K, SUB)
        for tag in ("malicious_all", "malicious_input_disjoint", "benign_all"):
            add_holm(t, tag)
        t.to_csv(T / "tests_by_seed.csv", index=False)
        rule_b5(t, "malicious_all").to_csv(T / "rule_B5_by_contrast_family.csv", index=False)
        rule_b5(t, "malicious_input_disjoint").to_csv(T / "secondary_input_disjoint_rule_B5.csv", index=False)
        rule_b5(t, "benign_all").to_csv(T / "secondary_benign_rule_B5.csv", index=False)
        r = tests(get, ["Residual"], K, SUB)
        r.to_csv(T / "residual_tests.csv", index=False)
        # intervals per run (plan 3.1)
        dr, fp = [], []
        for cell in STAGE:
            for seed in CORE:
                for fold in TECH + ["Residual"]:
                    d = get(cell, fold, seed)
                    mal, ben = d[d["label"] == 1], d[d["label"] == 0]
                    for sname in ("all", "input_disjoint"):
                        g = mal[mal[sname]]
                        k, n = int(g["pred"].sum()), len(g)
                        lo, hi = clopper_pearson(k, n)
                        dr.append({"cell_id": cell, "seed": seed, "fold": fold, "subset": sname, "n": n, "detected": k, "dr": k / n if n else float("nan"), "dr_lo": lo, "dr_hi": hi})
                    k, n = int(ben["pred"].sum()), len(ben)
                    lo, hi = clopper_pearson(k, n)
                    fp.append({"cell_id": cell, "seed": seed, "fold": fold, "n_benign": n, "false_positives": k, "fpr": k / n, "fpr_lo": lo, "fpr_hi": hi})
        pd.DataFrame(dr).to_csv(T / "dr_intervals_by_run.csv", index=False)
        pd.DataFrame(fp).to_csv(T / "fpr_intervals_by_run.csv", index=False)
        # macro difference with a paired bootstrap within folds (plan 3.2; descriptive)
        rng = np.random.default_rng(20261205)
        B = 10_000
        mb = []
        for kid, kname, ca, cb in K:
            for seed in CORE:
                acc = np.zeros(B)
                obs = []
                for fold in TECH:
                    a, b = get(ca, fold, seed), get(cb, fold, seed)
                    sel = a["label"].values == 1
                    dv = a["pred"].values[sel].astype(float) - b["pred"].values[sel].astype(float)
                    obs.append(dv.mean())
                    acc += dv[rng.integers(0, len(dv), size=(B, len(dv)))].mean(axis=1)
                acc /= len(TECH)
                mb.append({"contrast": kid, "contrast_name": kname, "cell_a": ca, "cell_b": cb, "seed": seed, "macro_difference_dr": float(np.mean(obs)),
                           "bootstrap_lo_2.5": float(np.percentile(acc, 2.5)), "bootstrap_hi_97.5": float(np.percentile(acc, 97.5)), "resamples": B})
        mb = pd.DataFrame(mb)
        mb.to_csv(T / "macro_bootstrap_by_seed.csv", index=False)
        g = mb.groupby(["contrast", "contrast_name", "cell_a", "cell_b"], sort=False)["macro_difference_dr"]
        g.agg(macro_difference_dr_mean="mean", macro_difference_dr_sd=lambda s: s.std(ddof=1), seeds_a_higher=lambda s: int((s > 0).sum()), n_seeds="size").reset_index().to_csv(
            T / "macro_difference_core_seeds.csv", index=False)
        # input-disjoint macro DR of every P06 cell with per-family values (plan 3.4)
        idr = []
        for cell in cell_registry.FACTORIAL:
            for seed in CORE:
                v, va = {}, {}
                for fold in TECH + ["Residual"]:
                    d = pd.read_parquet(PATHS.predictions_root / "P06" / f"loao__corrected__{fold}__{cell}__seed{seed}.parquet", columns=["query_id", "split", "label", "pred"])
                    d = d[(d["split"] == "test") & (d["label"] == 1)].set_index("query_id")
                    m = mask[mask["fold"] == fold].set_index("query_id").loc[d.index, "loao_input_disjoint"].values.astype(bool)
                    v[fold], va[fold] = (float(d["pred"].values[m].mean()), int(m.sum())), float(d["pred"].mean())
                idr.append({"cell_id": cell, "seed": seed, "dr_macro_input_disjoint": float(np.mean([v[f][0] for f in TECH])), "dr_macro_all": float(np.mean([va[f] for f in TECH])),
                            **{f"dr_input_disjoint_{f}": v[f][0] for f in TECH + ["Residual"]}, **{f"n_input_disjoint_{f}": v[f][1] for f in TECH + ["Residual"]}})
        idr = pd.DataFrame(idr)
        idr.to_csv(T / "input_disjoint_macro_by_cell_seed.csv", index=False)
        num = [c for c in idr.columns if c.startswith("dr_")]
        g = idr.groupby("cell_id", sort=False)
        g[num].mean().add_suffix("_mean").join(g[num].std(ddof=1).add_suffix("_sd")).join(g[[c for c in idr.columns if c.startswith("n_")]].first()).reset_index().to_csv(
            T / "input_disjoint_macro_by_cell.csv", index=False)
        (T / "primary_summary.json").write_text(json.dumps({"tests": len(t), "holm_family_size": int(t["holm_family_size_malicious_all"].iloc[0]), "alpha": ALPHA,
                                                            "tests_surviving_holm": int(t["survives_holm_malicious_all"].sum()),
                                                            "significant_by_rule_B5": int(pd.read_csv(T / "rule_B5_by_contrast_family.csv")["significant_by_rule_B5"].sum()),
                                                            "comparisons": 35}, indent=1), encoding="utf-8")
        print("primary tests", len(t))
    if "p12" in which:
        SV = PATHS.output / "work" / "superviz"
        for kind, stage, proto in (("b", "P12b", "lto"), ("c", "P12c", "ltamper")):
            folds = sorted(p.stem.split("__")[1] for p in SV.glob(f"{kind}__*.parquet"))
            cache = {}

            def get(cell, fold, seed, stage=stage, proto=proto, cache=cache):
                k = (cell, fold, seed)
                if k not in cache:
                    d = pd.read_parquet(PATHS.predictions_root / stage / f"{proto}__superviz__{fold}__{cell}__seed{seed}.parquet", columns=["query_id", "split", "label", "pred"])
                    d = d[d["split"] == "test"].set_index("query_id").sort_index()
                    d["all"] = True
                    cache[k] = d
                return cache[k]

            t = tests(get, folds, K[:6], [("all", 1), ("all", 0)])
            for tag in ("malicious_all", "benign_all"):
                add_holm(t, tag)
            t.to_csv(T / f"secondary_p12{kind}_tests_by_seed.csv", index=False)
            rule_b5(t, "malicious_all").to_csv(T / f"secondary_p12{kind}_rule_B5.csv", index=False)
            print("p12", kind, len(t))


def posthoc_tables() -> None:
    """Post-hoc, descriptive tables that answer the claim audit of 2026-12-08, from stored predictions. Writes stages/P99/tables/.
augmented_transformer_tests.csv: exact McNemar tests of LAFT-SM against the augmented transformers per fold and seed; Holm over the five technique folds within cell and seed.
cf_threshold_sensitivity_*.csv: request-disjoint context-fusion rates with Youden's J on every validation request instead of the distinct validation inputs."""
    P, T = PATHS.predictions_root, PATHS.stages_root / "P99" / "tables"
    def hits(st, fold, cell, s):
        d = pd.read_parquet(P / st / f"loao__corrected__{fold}__{cell}__seed{s}.parquet")
        return d[(d["split"] == "test") & (d["label"] == 1)].set_index("query_id")["pred"]
    rows = []
    for cell in ("codebert_aug", "minilm_aug"):
        for s in SEEDS:
            g = []
            for f in TECH + ["Residual"]:
                a, b = hits("P06", f, "attn_m_aug", s), hits("P11", f, cell, s)
                assert a.index.is_unique and set(a.index) == set(b.index)
                b = b.reindex(a.index)
                x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
                g.append({"cell_id": cell, "seed": s, "fold": f, "n": len(a), "only_laftsm_detects": x, "only_transformer_detects": y, "p_exact": mcnemar_binomtest_p(x, y)})
            t = sorted((r for r in g if r["fold"] in TECH), key=lambda r: r["p_exact"])
            m = 0.0
            for i, r in enumerate(t):
                m = max(m, min(1.0, r["p_exact"] * (len(t) - i)))
                r["p_holm"] = m
            rows += g
    pd.DataFrame(rows).to_csv(T / "augmented_transformer_tests.csv", index=False)
    rows = []
    for s in SEEDS:
        for bb in ("attn", "attn_m_aug"):
            for m in ("unadapted", "cf_frozen", "cf_tuned"):
                n = {"distinct": [0, 0], "requests": [0, 0]}
                tot = [0, 0]
                for f in range(5):
                    d = pd.read_parquet(P / "P16cf" / f"cv__input-disjoint__{bb}__seed{s}__fold{f}.parquet")
                    va, te = d[d["split"] == "val"], d[d["split"] == "test"].drop_duplicates("input_id")
                    y, q = te["label"].values, te["prob_" + m].values
                    tot = [tot[0] + int((y == 1).sum()), tot[1] + int((y == 0).sum())]
                    for k, v in (("distinct", va.drop_duplicates("input_id")), ("requests", va)):
                        fp, tp, th = roc_curve(v["label"].values, v["prob_" + m].values)
                        b = q >= th[np.argmax(tp - fp)]
                        n[k][0] += int(b[y == 1].sum())
                        n[k][1] += int(b[y == 0].sum())
                for k, (d1, f1) in n.items():
                    rows.append({"threshold_on": k, "backbone": bb, "model": m, "seed": s, "detected": d1, "n_sqli": tot[0], "false_positives": f1, "n_benign": tot[1], "dr": d1 / tot[0], "fpr": f1 / tot[1]})
    r = pd.DataFrame(rows)
    r.to_csv(T / "cf_threshold_sensitivity_by_seed.csv", index=False)
    c = r.groupby(["threshold_on", "backbone", "model"], sort=False)[["dr", "fpr"]].agg(["mean", "std"])
    c.columns = [a + {"mean": "_mean", "std": "_sd"}[b] for a, b in c.columns]
    c.reset_index().to_csv(T / "cf_threshold_sensitivity_core_seeds.csv", index=False)
