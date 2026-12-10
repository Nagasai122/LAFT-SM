"""Ledger of the stages P12, P13, P14, P15, P18, P19, P20 and P21, from prediction files and stage records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from laftsm.runtime import PATHS

P = PATHS.predictions_root
T = PATHS.stages_root / "P23"
CORE = [42, 123, 456]
FAM = {"Union-Based": "union", "Time-Based": "time", "Error-Based": "error", "Tautology": "tautology", "Blind-Conditional": "blind",
       "Residual": "residual", "Piggy-Backed": "piggy", "Obfuscated": "obfuscated_orig"}
TECH = ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional"]
FOLDS = TECH + ["Residual"]
MASK = PATHS.data / "labelling_corrected" / "eval_mask.parquet"


def md5(f):
    return hashlib.md5(Path(f).read_bytes()).hexdigest()


def cp(k, n, level=0.95):
    """Clopper-Pearson interval by the beta quantiles"""
    if n == 0:
        return float("nan"), float("nan")
    a = (1.0 - level) / 2.0
    return (0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))), (1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k)))


def rate(hit, sel):
    n = int(sel.sum())
    k = int(hit[sel].sum())
    return (k / n if n else float("nan"), k, n)


class Ledger:
    def __init__(self, stage, source, files_md5=""):
        self.stage, self.source, self.h, self.rows = stage, source, files_md5, []

    def add(self, proto, conds, metric, cell, scope, per, fold_means=None, source=None, labelling="corrected"):
        """per: {seed: (value, k, n)}; seed 0 = a cell without a seed (agg single)"""
        c = "+".join(x for x in conds if x)
        stem = f"{proto}{'+' + c if c else ''}.{metric}.{cell}.{scope}"
        base = {"protocol": proto, "condition": c, "metric": metric, "cell_id": cell, "scope": scope, "stage": self.stage, "labelling": labelling,
                "prediction_files_md5": self.h, "source": source or self.source}
        sdf = float(np.std(fold_means, ddof=1)) if fold_means is not None and len(fold_means) > 1 else float("nan")
        if sorted(per) == [0]:
            v, k, n = per[0]
            self.rows.append({**base, "key": stem + ".single", "agg": "single", "value": v, "k": k, "n": n, "sd_across_seeds": float("nan"),
                              "sd_across_folds": sdf, "n_seeds": 0, "seeds": "none"})
            return
        for s in sorted(per):
            v, k, n = per[s]
            self.rows.append({**base, "key": stem + f".seed{s}", "agg": f"seed{s}", "value": v, "k": k, "n": n, "sd_across_seeds": float("nan"),
                              "sd_across_folds": float("nan"), "n_seeds": 1, "seeds": str(s)})
        if all(s in per for s in CORE):
            have = [s for s in CORE if not (isinstance(per[s][0], float) and np.isnan(per[s][0]))]
            v = [per[s][0] for s in have]
            ns = sorted({per[s][2] for s in CORE if per[s][2] is not None})
            self.rows.append({**base, "key": stem + ".mean", "agg": "mean", "value": float(np.mean(v)) if v else float("nan"), "k": None,
                              "n": ns[0] if len(ns) == 1 else None, "sd_across_seeds": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                              "sd_across_folds": sdf, "n_seeds": len(have), "seeds": "|".join(str(s) for s in have)})

    def add_core(self, proto, conds, metric, cell, scope, value, source=None):
        c = "+".join(x for x in conds if x)
        self.rows.append({"key": f"{proto}{'+' + c if c else ''}.{metric}.{cell}.{scope}.core", "protocol": proto, "condition": c, "metric": metric,
                          "cell_id": cell, "scope": scope, "stage": self.stage, "labelling": "corrected", "prediction_files_md5": self.h,
                          "source": source or self.source, "agg": "core", "value": value, "k": None, "n": None, "sd_across_seeds": float("nan"),
                          "sd_across_folds": float("nan"), "n_seeds": 3, "seeds": "42|123|456"})


def files_hash(files):
    return hashlib.md5("".join(sorted(md5(f) for f in files)).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------------------- P13
def emit_p13():
    files = sorted((P / "P13").glob("oot__corrected__oot__*.parquet"))
    L = Ledger("P13", "prediction files", files_hash(files))
    it = pd.read_csv(PATHS.stages_root / "P01" / "tables" / "T7a_oot_items.csv", keep_default_na=False).set_index("oot_id")
    o = pd.read_csv(PATHS.stages_root / "P13" / "tables" / "oot_items_labelling_and_overlap.csv", keep_default_na=False).set_index("oot_id").loc[it.index]
    tr = pd.read_csv(PATHS.stages_root / "P13" / "tables" / "oot_items_in_training_by_scope.csv", keep_default_na=False)
    tr = {(k, s): g.set_index("oot_id")["in_training"].astype(str).str.lower().eq("true").loc[it.index].values for (k, s), g in tr.groupby(["input_key", "scope"])}
    runs = pd.read_csv(PATHS.stages_root / "P13" / "tables" / "oot_subsets_by_run.csv", keep_default_na=False)
    runs = runs[runs["scheme"] == "posthoc_overlap"].drop_duplicates(["cell_id", "seed"]).set_index(["cell_id", "seed"])[["input_key", "training_scope"]]
    tb = lambda c: o[c].astype(str).str.lower().eq("true").values  # noqa: E731
    uo = it["rule_unmatched"].astype(str).str.lower().eq("true").values
    assert (uo == tb("rule_unmatched_original")).all()
    up = tb("matches_no_rule_corrected")
    lab = it["label"].astype(int).values
    cat = it["category"].values
    mal, ben = lab == 1, lab == 0
    rec = {}
    mism = 0
    for f in files:
        d = pd.read_parquet(f, columns=["query_id", "label", "prob", "pred", "cell_id", "seed"]).set_index("query_id").loc[it.index]
        assert (d["label"].values == lab).all(), f.name
        hit = d["prob"].values >= 0.5
        mism += int((hit != d["pred"].values.astype(bool)).sum())
        cell, seed = d["cell_id"].iloc[0], int(d["seed"].iloc[0])
        out = {}
        for split, unm in (("", uo), ("posthoc-primary-labelling-split", up)):
            subs = [(("rule-matched",), ~unm), (("rule-unmatched",), unm)]
            if split == "":
                subs = [((), np.ones(len(lab), bool))] + subs
            for cs, sel in subs:
                out[((split,) + cs, "DR")] = rate(hit, mal & sel)
                out[((split,) + cs, "FPR")] = rate(hit, ben & sel)
                for c in ("oob", "json_nosql", "stored", "compound"):
                    out[((split, c) + cs, "DR")] = rate(hit, mal & sel & (cat == c))
        K, sc = runs.loc[(cell, seed), "input_key"], runs.loc[(cell, seed), "training_scope"]
        dist = tb(f"first_of_group_{K}")
        incorp = tb(f"in_corpus_{K}")
        intr = tr[(K, sc)]
        for cs, sel, met in ((("distinct-inputs",), mal & dist, "DR"), (("input-not-in-training",), mal & ~intr, "DR"),
                             (("distinct-input-not-in-training",), mal & dist & ~intr, "DR"), (("distinct-input-not-in-corpus",), mal & dist & ~incorp, "DR"),
                             (("distinct-input-not-in-training", "rule-unmatched"), mal & uo & dist & ~intr, "DR"),
                             (("distinct-input-not-in-training", "posthoc-primary-labelling-split", "rule-unmatched"), mal & up & dist & ~intr, "DR"),
                             (("distinct-inputs",), ben & dist, "FPR"), (("input-not-in-training",), ben & ~intr, "FPR"),
                             (("distinct-input-not-in-training",), ben & dist & ~intr, "FPR")):
            out[(("posthoc-overlap",) + cs, met)] = rate(hit, sel)
        rec[(cell, seed)] = out
    print("P13 prob>=0.5 differing from pred:", mism)
    for cell in sorted({c for c, _ in rec}):
        per_cell = {s: v for (c, s), v in rec.items() if c == cell}
        for ck in sorted({k for v in per_cell.values() for k in v}):
            L.add("OOT", list(ck[0]), ck[1], cell, "micro", {s: v[ck] for s, v in per_cell.items()})
    return L.rows


# --------------------------------------------------------------------------------------------------------------- P14
def gate_decide(f, defaults):
    """escalation from the stored fast probability, Mahalanobis score, OOD threshold and marker count (laftsm.gate.escalation, decide_batch)"""
    p = f["fast_prob"].values
    unc = (p >= defaults["uncertain_lo"]) & (p <= defaults["uncertain_hi"])
    ood = f["mahal_score"].values < f["ood_threshold"].values
    mk = (p < 0.5) & (f["marker_count"].values >= defaults["marker_k"])
    return {"restricted": unc | (ood & (p < 0.5)) | mk, "unrestricted": unc | ood | mk}


# --------------------------------------------------------------------------------------------------------------- P18
P18_COLS = {"share_held_out_nearest_training_row_malicious": ((), "nearest-training-row-malicious-share"),
            "share_held_out_nearest_training_row_malicious_input_disjoint": (("input_disjoint",), "nearest-training-row-malicious-share"),
            "diagnostic_share_held_out_rows_at_distance_zero": ((), "distance-zero-share"),
            "diagnostic_share_train_malicious_rows_with_identical_vector_elsewhere": ((), "training-malicious-identical-vector-share"),
            "nn_held_out_to_train_malicious_median": ((), "nn-distance-to-training-malicious-median"),
            "nn_held_out_to_train_malicious_mean": ((), "nn-distance-to-training-malicious-mean"),
            "nn_test_benign_to_train_malicious_median": (("benign",), "nn-distance-to-training-malicious-median"),
            "nn_test_benign_to_train_malicious_mean": (("benign",), "nn-distance-to-training-malicious-mean"),
            "distance_between_training_centroids": ((), "training-centroid-distance")}


def emit_p18():
    f = PATHS.stages_root / "P18" / "tables" / "geometry_by_run.csv"
    L = Ledger("P18", "stage table", md5(f))
    g = pd.read_csv(f)
    for (fold, cell), x in g.groupby(["fold", "cell_id"]):
        x = x.set_index("seed")
        for col, (cs, met) in P18_COLS.items():
            n = "n_held_out_input_disjoint" if "input_disjoint" in col else ("n_test_benign" if "benign" in col else "n_held_out")
            L.add("LOAO", list(cs), met, cell, FAM[fold], {int(s): (float(x.loc[s, col]), None, int(x.loc[s, n])) for s in x.index})
    return L.rows


# --------------------------------------------------------------------------------------------------------------- P19
def emit_p19():
    files = [P / "P06" / f"holdout__corrected__holdout__{c}__seed{s}.parquet" for c in P19_CELLS() for s in CORE]
    L = Ledger("P19", "prediction files", files_hash(files))
    rec = {}
    for f in files:
        d = pd.read_parquet(f, columns=["split", "label", "prob", "cell_id", "seed"])
        d = d[d["split"] == "test"]
        y, p = d["label"].values.astype(float), d["prob"].values
        b = np.minimum((p * 15).astype(int), 14)
        n = len(y)
        cont = {i: (b == i).mean() * abs(y[b == i].mean() - p[b == i].mean()) for i in range(15) if (b == i).any()}
        e = float(sum(cont.values()))
        end = float(sum(v for i, v in cont.items() if i in (0, 14)))
        mid = float(sum(v for i, v in cont.items() if i not in (0, 14)))
        inend = int(((b == 0) | (b == 14)).sum())
        ben = y == 0
        k = int((p[ben] >= 0.5).sum())
        lo, hi = cp(k, int(ben.sum()))
        rec[(d["cell_id"].iloc[0], int(d["seed"].iloc[0]))] = {(("end-bins",), "ECE"): (end, None, n), (("middle-bins",), "ECE"): (mid, None, n),
                                                               ((), "share-of-ECE-from-end-bins"): (end / e, None, n),
                                                               ((), "share-of-rows-in-end-bins"): (inend / n, inend, n),
                                                               ((), "FPR-CP-lower"): (lo, k, int(ben.sum())), ((), "FPR-CP-upper"): (hi, k, int(ben.sum()))}
    for cell in sorted({c for c, _ in rec}):
        for ck in rec[(cell, CORE[0])]:
            L.add("Holdout", list(ck[0]), ck[1], cell, "micro", {s: rec[(cell, s)][ck] for s in CORE})
    return L.rows


def P19_CELLS():
    return sorted(pd.read_csv(PATHS.stages_root / "P19" / "tables" / "holdout_core_seeds.csv")["cell_id"])


# --------------------------------------------------------------------------------------------------------------- P20
P20_CELL = {"normalise": "attn_m_aug", "markers": "attn_m_aug", "tokenise_embed": "attn_m_aug", "classify": "attn_m_aug", "fast_path": "attn_m_aug",
            "gate_decision": "attn_m_aug", "codebert_forward": "codebert", "minilm_forward": "minilm"}


def emit_p20(p14_rows):
    lat = PATHS.output / "work" / "latency"
    files = sorted(lat.glob("raw_ms__*.npy")) + [lat / "machine.json", lat / "timing_rows_outputs.parquet"]
    L = Ledger("P20", "raw timing files", files_hash(files))
    mach = json.loads((lat / "machine.json").read_text("utf-8"))["protocol"]
    s = {}
    for f in sorted(lat.glob("raw_ms__*.npy")):
        _, path, dev = f.stem.split("__")
        r = np.load(f)
        assert r.shape == (mach["runs"], mach["timed_calls_per_run"]), f.name
        a = r.ravel()
        s[(path, dev)] = {"median": float(np.median(a)), "mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}
        for met, v in s[(path, dev)].items():
            L.add("latency", [dev, f"path-{path}"], f"{met}-ms", P20_CELL[path], "micro", {0: (v, None, int(a.size))})
    for dev in ("cpu", "cuda"):
        for tb in ("codebert", "minilm"):
            for met in ("mean", "median"):
                L.add("latency", [dev, f"path-{tb}_forward", "over-path-fast_path"], f"{met}-ratio", tb, "micro",
                      {0: (s[(f"{tb}_forward", dev)][met] / s[("fast_path", dev)][met], None, None)})
    # escalation rate on the timing rows: the timed restricted gate; the unrestricted gate recomputed from the P14 feature file of the Holdout unit, seed 42
    t = pd.read_parquet(lat / "timing_rows_outputs.parquet", columns=["query_id", "gate_escalated"])
    rt = {"restricted": (float(t["gate_escalated"].mean()), int(t["gate_escalated"].sum()), len(t))}
    fp = P / "P14" / f"gate_features__holdout__corrected__holdout__seed{mach['timing_rows_seed']}.parquet"
    f = pd.read_parquet(fp)
    f = f[f["part"] == "test"].set_index("query_id").loc[t["query_id"]].reset_index()
    e = gate_decide(f, json.loads(fp.with_suffix(".meta.json").read_text("utf-8"))["gate_defaults"])
    print("P20 timed restricted escalation differing from the P14 features:", int((e["restricted"] != t["gate_escalated"].values).sum()))
    rt["unrestricted"] = (float(e["unrestricted"].mean()), int(e["unrestricted"].sum()), len(t))
    for g, v in rt.items():
        L.add("latency", ["timing-rows", "escalation_gate", g], "escalation-rate", "attn_m_aug", "micro", {0: v},
              source="raw timing files" if g == "restricted" else "feature files")
    # expected mean latency on the CPU = mean of gate_decision + escalation rate x mean of the forward pass of the tiebreaker
    p14 = pd.DataFrame(p14_rows).set_index("key")
    gm = s[("gate_decision", "cpu")]["mean"]
    for g in ("restricted", "unrestricted"):
        for tb in ("codebert", "minilm"):
            r14 = float(p14.loc[f"LOAO+escalation_gate+{g}+tiebreaker-{tb}.escalation-rate.attn_m_aug.macro.mean", "value"])
            L.add("latency", ["cpu", "escalation_gate", g, f"tiebreaker-{tb}", "rate-LOAO"], "expected-mean-ms", "attn_m_aug", "micro",
                  {0: (gm + r14 * s[(f"{tb}_forward", "cpu")]["mean"], None, None)}, source="raw timing files and P14 ledger")
            if g == "restricted":
                L.add("latency", ["cpu", "escalation_gate", g, f"tiebreaker-{tb}", "timing-rows"], "expected-mean-ms", "attn_m_aug", "micro",
                      {0: (gm + rt[g][0] * s[(f"{tb}_forward", "cpu")]["mean"], None, None)})
    return L.rows


# --------------------------------------------------------------------------------------------------------------- P21
def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2.0 * binom.cdf(min(b, c), n, 0.5)))


def holm_adj(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="mergesort")
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def emit_p21():
    tab = PATHS.stages_root / "P21" / "tables"
    srcs = [tab / x for x in ("tests_by_seed.csv", "residual_tests.csv", "dr_intervals_by_run.csv", "fpr_intervals_by_run.csv")]
    L = Ledger("P21", "derived from stage table counts", files_hash(srcs))
    t = pd.read_csv(srcs[0])
    SETS = {"malicious_all": (), "malicious_input_disjoint": ("input_disjoint",), "benign_all": ("benign",)}
    for tag, cs in SETS.items():
        t[f"p_{tag}"] = [mcnemar_p(int(b), int(c)) for b, c in zip(t[f"a_only_{tag}"], t[f"b_only_{tag}"])]
        t[f"adj_{tag}"] = np.nan
        for _, ix in t.groupby("seed").groups.items():
            t.loc[ix, f"adj_{tag}"] = holm_adj(t.loc[ix, f"p_{tag}"].values)
        for (a, b, fold), g in t.groupby(["cell_a", "cell_b", "fold"]):
            g = g.set_index("seed")
            for met, col in (("McNemar-p", "p"), ("Holm-p", "adj")):
                L.add("LOAO", list(cs) + [f"vs-{b}"], met, a, FAM[fold], {int(s): (float(g.loc[s, f"{col}_{tag}"]), None, int(g.loc[s, f"a_only_{tag}"] + g.loc[s, f"b_only_{tag}"])) for s in g.index})
            surv = (g[f"adj_{tag}"] < 0.05).values
            d = (g[f"rate_a_{tag}"] - g[f"rate_b_{tag}"]).values
            same = bool((d > 0).all() or (d < 0).all())
            L.add_core("LOAO", list(cs) + [f"vs-{b}"], "rule-B5", a, FAM[fold], float(bool(surv.all() and same and len(g) == 3)))
            L.add_core("LOAO", list(cs) + [f"vs-{b}"], "seeds-surviving-Holm", a, FAM[fold], float(surv.sum()))
    r = pd.read_csv(srcs[1])
    for tag, cs in SETS.items():
        for (a, b, fold), g in r.groupby(["cell_a", "cell_b", "fold"]):
            g = g.set_index("seed")
            L.add("LOAO", list(cs) + [f"vs-{b}"], "McNemar-p", a, FAM[fold],
                  {int(s): (mcnemar_p(int(g.loc[s, f"a_only_{tag}"]), int(g.loc[s, f"b_only_{tag}"])), None, int(g.loc[s, f"a_only_{tag}"] + g.loc[s, f"b_only_{tag}"])) for s in g.index})
    di = pd.read_csv(srcs[2])
    for (cell, fold, sub), g in di.groupby(["cell_id", "fold", "subset"]):
        cs = [] if sub == "all" else [sub]
        for met, i in (("DR-CP-lower", 0), ("DR-CP-upper", 1)):
            L.add("LOAO", cs, met, cell, FAM[fold], {int(x.seed): (cp(int(x.detected), int(x.n))[i], int(x.detected), int(x.n)) for x in g.itertuples()})
    fi = pd.read_csv(srcs[3])
    for (cell, fold), g in fi.groupby(["cell_id", "fold"]):
        for met, i in (("FPR-CP-lower", 0), ("FPR-CP-upper", 1)):
            L.add("LOAO", [], met, cell, FAM[fold], {int(x.seed): (cp(int(x.false_positives), int(x.n_benign))[i], int(x.false_positives), int(x.n_benign)) for x in g.itertuples()})
    return L.rows


# --------------------------------------------------------------------------------------------------------------- P12
def emit_p12():
    """P12 (Superviz25-SQL): a transfer (conditions k-<k> and, for k > 0, the variant), b leave-one-technique-out and
    c leave-one-tamper-out (conditions lto-<fold>, ltamper-<fold>; macro over the folds: lto, ltamper, scope macro).
    Metrics DR, FPR, AUC-ROC and F1 at the threshold 0.5 (column pred) on the test rows, from the prediction files."""
    from sklearn.metrics import f1_score, roc_auc_score
    files = sorted((PATHS.predictions_root).glob("P12[abc]/*.parquet"))
    L = Ledger("P12", "prediction files", files_hash(files))
    runs = {}
    for f in files:
        d = pd.read_parquet(f, columns=["split", "label", "prob", "pred"])
        te = d[d["split"] == "test"]
        y, pr = te["label"].values == 1, te["pred"].values == 1
        proto, _, fold, cell, seed = f.stem.split("__")
        runs[(f.parent.name, fold, cell, int(seed[4:]))] = {"DR": rate(pr, y), "FPR": rate(pr, ~y),
                                                            "AUC-ROC": (float(roc_auc_score(y, te["prob"].values)), None, len(te)),
                                                            "F1": (float(f1_score(y, pr)), None, len(te))}
    groups = {}
    for (part, fold, cell, seed), v in runs.items():
        groups.setdefault((part, fold, cell), {})[seed] = v
    folds_of = {}
    for (part, fold, cell), per in sorted(groups.items()):
        if part == "P12a":
            k, variant = int(fold[1:4]), fold[5:]
            conds = [f"k-{k}"] if variant == "zero" else [f"k-{k}", variant]
        else:
            pre = "lto" if part == "P12b" else "ltamper"
            conds = [f"{pre}-{fold}"]
            folds_of.setdefault((pre, cell), []).append(per)
        for met in ("DR", "FPR", "AUC-ROC", "F1"):
            L.add("Superviz25-SQL", conds, met, cell, "micro", {s: per[s][met] for s in per})
    for (pre, cell), pers in sorted(folds_of.items()):
        for met in ("DR", "FPR", "AUC-ROC"):
            seeds = sorted(set.intersection(*(set(p) for p in pers)))
            fm = [float(np.mean([p[s][met][0] for s in CORE])) for p in pers] if all(s in seeds for s in CORE) else None
            L.add("Superviz25-SQL", [pre], met, cell, "macro", {s: (float(np.mean([p[s][met][0] for p in pers])), None, None) for s in seeds}, fold_means=fm)
    return L.rows


def write(st, rows):
    d = pd.DataFrame(rows)
    assert d["key"].is_unique, (st, d[d["key"].duplicated()]["key"].head().tolist())
    d.to_csv(T / f"ledger_{st}.csv", index=False)
    print(st, "keys", len(d))
    return rows


def build(argv: list[str]) -> None:
    """Ledger of the stages P12, P13, P14, P15, P18, P19, P20 and P21, companion of laftsm.ledger.core.

Same key grammar, columns and rules as laftsm.ledger.core (read its docstring): <protocol>[+<condition>...].<metric>.<cell_id>.<scope>.<agg>;
sd_across_seeds and sd_across_folds are separate; nothing is rounded; no scorer and no stage code is imported. Added here:
- column `source`: where the value comes from ("prediction files", "feature files", "facts and prediction files", "raw timing files",
  "derived from stage table counts" (P21: the discordant counts and n of the stage tables, statistics recomputed with scipy),
  "stage table" (P18: the latent vectors are not stored; the per-run values of the stage are taken as they are, only the mean and SD
  over seeds are computed here));
- agg `core`: a verdict over the CORE seeds 42, 123, 456 that is not a mean (rule B5 of P21);
- where a CORE seed has no rate (empty subset, P13), the mean is over the seeds with a rate; n_seeds and seeds name them.
Terms not in NAMES.yaml are in stages/P23/NAMES_PROPOSED.yaml.
usage: p23_ledger_ext.py [stage ...]   (default: P13 P14 P15 P18 P19 P20 P21; writes stages/P23/ledger_<stage>.csv)"""
    _mask = {}
    def mask():
        if "m" not in _mask:
            _mask["m"] = pd.read_parquet(MASK, columns=["protocol", "fold", "query_id", "label", "family", "primary_masked", "loao_input_disjoint"])
        return _mask["m"]
    def emit_p14():
        ff = sorted((P / "P14").glob("gate_features__*.parquet"))
        tbf = sorted((P / "P11").glob("loao__corrected__*__codebert__seed*.parquet")) + sorted((P / "P11").glob("loao__corrected__*__minilm__seed*.parquet")) + \
            [P / "P11" / "holdout__corrected__holdout__codebert__seed42.parquet"] + sorted((P / "P13").glob("oot__corrected__oot__codebert__seed*.parquet")) + \
            sorted((P / "P13").glob("oot__corrected__oot__minilm__seed*.parquet"))
        L = Ledger("P14", "feature files", files_hash(ff + tbf))
        m = mask()
        m = m[m["protocol"] == "LOAO"]
        mism = {"restricted": 0, "unrestricted": 0}
        rec = {}   # (gate, tb, leaked, fold, seed) -> {(conds, metric): (v,k,n)}
        for seed in CORE:
            for fold in FOLDS:
                fp = P / "P14" / f"gate_features__loao__corrected__{fold}__seed{seed}.parquet"
                meta = json.loads(fp.with_suffix(".meta.json").read_text("utf-8"))
                f = pd.read_parquet(fp)
                f = f[f["part"] == "test"].reset_index(drop=True)
                esc = gate_decide(f, meta["gate_defaults"])
                for g in esc:
                    mism[g] += int((esc[g] != f[f"escalated_{g}"].values.astype(bool)).sum())
                mm = m[m["fold"] == fold].set_index("query_id").loc[f["query_id"]]
                y = f["label"].values
                mal, ben = y == 1, y == 0
                dj = mal & mm["loao_input_disjoint"].astype("boolean").fillna(False).values.astype(bool)
                ret = ben & ~mm["primary_masked"].values.astype(bool)
                fast = f["fast_prob"].values >= 0.5
                combos = [(tb, False, f"loao__corrected__{fold}__{tb}__seed{seed}.parquet") for tb in ("codebert", "minilm")]
                if seed == 42:
                    combos.append(("codebert", True, "holdout__corrected__holdout__codebert__seed42.parquet"))
                for tb, leak, name in combos:
                    t = pd.read_parquet(P / "P11" / name, columns=["query_id", "split", "prob"])
                    tp = t[t["split"] == "test"].set_index("query_id")["prob"].loc[f["query_id"]].values
                    for g, e in esc.items():
                        fin = np.where(e, tp >= 0.5, fast)
                        rec[(g, tb, leak, fold, seed)] = {((), "DR"): rate(fin, mal), ((), "FPR"): rate(fin, ben), (("input_disjoint",), "DR"): rate(fin, dj),
                                                          (("masked",), "FPR"): rate(fin, ret), ((), "escalation-rate"): rate(e, mal | ben),
                                                          (("benign",), "escalation-rate"): rate(e, ben), (("malicious",), "escalation-rate"): rate(e, mal)}
        print("P14 escalation recomputed differing from the stored flags:", mism)
        for g in ("restricted", "unrestricted"):
            for tb, leak in (("codebert", False), ("minilm", False), ("codebert", True)):
                cond0 = ["escalation_gate", g, f"tiebreaker-{tb}"] + (["leaked-tiebreaker"] if leak else [])
                seeds = [42] if leak else CORE
                for fold in FOLDS:
                    for ck in rec[(g, tb, leak, fold, seeds[0])]:
                        L.add("LOAO", cond0 + list(ck[0]), ck[1], "attn_m_aug", FAM[fold], {s: rec[(g, tb, leak, fold, s)][ck] for s in seeds})
                # over the technique folds: mean over folds with at least 20 rows of the subset (DR), mean over folds (FPR, escalation rates), micro
                for ck, kind in ((((), "DR"), "macro+micro"), ((("input_disjoint",), "DR"), "macro+micro"), (((), "FPR"), "macro"), ((("masked",), "FPR"), "macro"),
                                 (((), "escalation-rate"), "macro"), ((("benign",), "escalation-rate"), "macro"), ((("malicious",), "escalation-rate"), "macro+micro")):
                    per, per_mi, fm = {}, {}, []
                    for s in seeds:
                        xs = [rec[(g, tb, leak, fd, s)][ck] for fd in TECH]
                        use = [x for x in xs if x[2] >= 20] if ck[1] == "DR" else xs
                        per[s] = (float(np.mean([x[0] for x in use])), None, len(use))
                        per_mi[s] = (sum(x[1] for x in xs) / sum(x[2] for x in xs), sum(x[1] for x in xs), sum(x[2] for x in xs))
                    if not leak:
                        for fd in TECH:
                            xs = [rec[(g, tb, leak, fd, s)][ck] for s in CORE]
                            if ck[1] == "DR" and xs[0][2] < 20:
                                continue
                            fm.append(float(np.mean([x[0] for x in xs])))
                    L.add("LOAO", cond0 + list(ck[0]), ck[1], "attn_m_aug", "macro", per, fold_means=fm or None)
                    if "micro" in kind:
                        L.add("LOAO", cond0 + list(ck[0]), ck[1], "attn_m_aug", "micro", per_mi)
        # OOT set: Holdout feature files, tiebreakers of P13; subsets by the original family rules
        it = pd.read_csv(PATHS.stages_root / "P01" / "tables" / "T7a_oot_items.csv", keep_default_na=False).set_index("oot_id")
        un = it["rule_unmatched"].astype(str).str.lower().eq("true").values
        orec = {}
        for seed in CORE:
            fp = P / "P14" / f"gate_features__holdout__corrected__holdout__seed{seed}.parquet"
            meta = json.loads(fp.with_suffix(".meta.json").read_text("utf-8"))
            f = pd.read_parquet(fp)
            f = f[f["part"] == "oot"].set_index("query_id").loc[it.index].reset_index()
            esc = gate_decide(f, meta["gate_defaults"])
            for g in esc:
                mism[g] += int((esc[g] != f[f"escalated_{g}"].values.astype(bool)).sum())
            y = f["label"].values
            fast = f["fast_prob"].values >= 0.5
            for tb in ("codebert", "minilm"):
                tp = pd.read_parquet(P / "P13" / f"oot__corrected__oot__{tb}__seed{seed}.parquet", columns=["query_id", "prob"]).set_index("query_id")["prob"].loc[it.index].values
                for g, e in esc.items():
                    fin = np.where(e, tp >= 0.5, fast)
                    for cs, sel in (((), np.ones(len(y), bool)), (("rule-matched",), ~un), (("rule-unmatched",), un)):
                        mal, ben = (y == 1) & sel, (y == 0) & sel
                        vals = [((cs, "DR"), rate(fin, mal)), ((cs, "FPR"), rate(fin, ben)), ((cs, "escalation-rate"), rate(e, mal | ben)),
                                ((cs + ("benign",), "escalation-rate"), rate(e, ben)), ((cs + ("malicious",), "escalation-rate"), rate(e, mal))]
                        for ck, v in vals:
                            orec.setdefault((g, tb, ck), {})[seed] = v
        print("P14 escalation recomputed differing from the stored flags, LOAO and OOT:", mism)
        for (g, tb, ck), per in orec.items():
            L.add("OOT", ["escalation_gate", g, f"tiebreaker-{tb}"] + list(ck[0]), ck[1], "attn_m_aug", "micro", per)
        return L.rows
    # --------------------------------------------------------------------------------------------------------------- P15
    def emit_p15():
        files = sorted(f for f in (P / "P15").glob("*.parquet") if not f.name.startswith("facts__"))
        facts = sorted((P / "P15").glob("facts__*.parquet"))
        L = Ledger("P15", "facts and prediction files", files_hash(files + facts))
        m = mask()
        hfam = m[(m["protocol"] == "Holdout") & (m["label"] == 1)].set_index("query_id")["family"]
        rec = {}    # (cell, unit, seed) -> {(conds, metric, scope): (v,k,n)}
        for f in files:
            d = pd.read_parquet(f, columns=["query_id", "label", "attack", "inference", "prob", "fold", "cell_id", "seed"])
            unit, cell, seed = d["fold"].iloc[0], d["cell_id"].iloc[0], int(d["seed"].iloc[0])
            fk = pd.read_parquet(P / "P15" / f"facts__{'holdout' if unit == 'holdout' else 'loao'}__corrected__{unit}__seed{seed}.parquet", columns=["query_id", "attack"])
            out = {}
            frozen = "frozen_100" if "frozen_100" in set(d["inference"]) else "frozen"
            for inf in sorted(set(d["inference"])):
                x = d[d["inference"] == inf]
                ic = () if inf == frozen else (f"inference-{inf}",)
                for att in sorted(set(x["attack"])):
                    a = x[(x["attack"] == att) & (x["label"] == 1)]
                    if att != "baseline":
                        assert set(a["query_id"]) == set(fk.loc[fk["attack"] == att, "query_id"]), (f.name, att)
                    ac = ("unattacked",) if att == "baseline" else (att,)
                    hit = a["prob"].values >= 0.5
                    if unit == "holdout":
                        fam = hfam.loc[a["query_id"]].values
                        for fm in sorted(set(fam)):
                            out[(ac + ic, "DR", FAM[fm])] = rate(hit, fam == fm)
                        out[(ac + ic, "DR", "micro")] = rate(hit, np.ones(len(a), bool))
                    else:
                        out[(ac + ic, "DR", FAM[unit])] = rate(hit, np.ones(len(a), bool))
                b = x[x["label"] == 0]
                if len(b) and inf != frozen:
                    out[(ic, "FPR", "micro" if unit == "holdout" else FAM[unit])] = rate(b["prob"].values >= 0.5, np.ones(len(b), bool))
            rec[(cell, unit, seed)] = out
        for cell in sorted({k[0] for k in rec}):
            for unit in ["holdout"] + FOLDS:
                us = {s: rec[(cell, unit, s)] for s in CORE if (cell, unit, s) in rec}
                proto = "Holdout" if unit == "holdout" else "LOAO"
                for ck in sorted({c for v in us.values() for c in v}):
                    L.add(proto, list(ck[0]), ck[1], cell, ck[2], {s: v[ck] for s, v in us.items()})
                if unit == "holdout":   # macro over the families with at least 20 rows, Residual excluded
                    for cs in sorted({c[0] for v in us.values() for c in v if c[1] == "DR"}):
                        per = {}
                        for s, v in us.items():
                            xs = [v[(cs, "DR", FAM[fm])] for fm in FAM if (cs, "DR", FAM[fm]) in v and fm != "Residual" and v[(cs, "DR", FAM[fm])][2] >= 20]
                            per[s] = (float(np.mean([x[0] for x in xs])), None, len(xs))
                        L.add("Holdout", list(cs), "DR", cell, "macro", per)
            # LOAO over the technique folds
            conds = sorted({c[0] for (cl, u, s), v in rec.items() if cl == cell and u in TECH for c in v})
            for cs in conds:
                for met in ("DR", "FPR"):
                    if not all((cs, met, FAM[fd]) in rec[(cell, fd, s)] for fd in TECH for s in CORE):
                        continue
                    per, per_mi, fm = {}, {}, []
                    for s in CORE:
                        xs = [rec[(cell, fd, s)][(cs, met, FAM[fd])] for fd in TECH]
                        use = [x for x in xs if x[2] >= 20] if met == "DR" else xs
                        per[s] = (float(np.mean([x[0] for x in use])), None, len(use))
                        per_mi[s] = (sum(x[1] for x in xs) / sum(x[2] for x in xs), sum(x[1] for x in xs), sum(x[2] for x in xs))
                    for fd in TECH:
                        xs = [rec[(cell, fd, s)][(cs, met, FAM[fd])] for s in CORE]
                        if met == "DR" and xs[0][2] < 20:
                            continue
                        fm.append(float(np.mean([x[0] for x in xs])))
                    L.add("LOAO", list(cs), met, cell, "macro", per, fold_means=fm)
                    if met == "DR":
                        L.add("LOAO", list(cs), met, cell, "micro", per_mi)
        return L.rows
    todo = argv or ["P13", "P14", "P15", "P18", "P19", "P20", "P21"]
    p14 = None
    for st in todo:
        if st == "P20":
            p14 = p14 or emit_p14()
            write("P20", emit_p20(p14))
        elif st == "P14":
            p14 = write("P14", emit_p14())
        else:
            write(st, {"P12": emit_p12, "P13": emit_p13, "P15": emit_p15, "P18": emit_p18, "P19": emit_p19, "P21": emit_p21}[st]())
