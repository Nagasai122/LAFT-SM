"""Ledger of the stages P08b, P14b, P15b, P16cf, P17 and P18b, from their stage tables."""
from __future__ import annotations

import hashlib
import re

import pandas as pd

from laftsm.runtime import PATHS

S = PATHS.stages_root
CORE = [42, 123, 456]
FAM = {"Union-Based": "union", "Time-Based": "time", "Error-Based": "error", "Tautology": "tautology", "Blind-Conditional": "blind", "Residual": "residual"}


def rd(st, name):
    global cur
    f = S / st / "tables" / name
    cur = (st, f"{st}/tables/{name}", hashlib.md5(f.read_bytes()).hexdigest())
    return pd.read_csv(f, dtype={"threshold_rule": str})


def wide(d, cols, f):
    """rows of a core-seeds table (<q>_mean, <q>_sd) and of its by-seed table (<q>, seed)"""
    for _, r in d.iterrows():
        for q, m in cols.items():
            if q + "_mean" in d:
                f(r, m, "mean", r[q + "_mean"], r[q + "_sd"])
            elif q in d:
                f(r, m, f"seed{int(r.seed)}", r[q], float("nan"))


# P14b
G = ["escalation_gate", "restricted", "tiebreaker-codebert"]


def gate(r):
    c = str(r.config)
    return G + [{"trigger": "trigger-" + c.replace("+", "-and-"), "band": "band-" + c.replace("0.", ""), "coverage": "coverage-" + c.replace("0.", "")}[r.kind]]


# P16cf
SCH = {"rows": "cv-requests", "input-disjoint": "cv-request-disjoint"}
RULE = {"youden_validation": "threshold-validation", "0.5": "threshold-half"}
# P18b
M = {"malicious_centroid_distance": "malicious-centroid-distance", "benign_centroid_distance": "benign-centroid-distance", "silhouette": "silhouette", "davies_bouldin": "Davies-Bouldin", "knn_same_family": "10-NN-share"}


def build(argv: list[str]) -> None:
    """Ledger of the stages run on 2026-12-08 (P08b, P14b, P15b, P16cf, P17, P18b), read from the stage tables, whose values the stages compute from the
predictions. Key grammar of laftsm.ledger.core; new terms in stages/P23/NAMES_NEW_STAGES.yaml. Values are not rounded. Writes stages/P23/ledger_<stage>.csv."""
    rows = []
    def add(protocol, cond, metric, cell, scope, agg, value, sd=float("nan"), k=float("nan"), n=float("nan")):
        if pd.isna(value):
            return
        c = "+".join(x for x in cond if x)
        rows.append({"protocol": protocol, "condition": c, "metric": metric, "cell_id": cell, "scope": scope, "stage": cur[0], "labelling": "corrected", "source": cur[1], "source_md5": cur[2],
                     "key": f"{protocol}{'+' + c if c else ''}.{metric}.{cell}.{scope}.{agg}", "agg": agg, "value": value, "k": k, "n": n, "sd_across_seeds": sd,
                     "n_seeds": 3 if agg == "mean" else 1, "seeds": "42 123 456" if agg == "mean" else agg.replace("seed", "")})
    # P08b: the reference cell is in ledger_P06
    for t in ("macro_by_seed.csv", "macro_core_seeds.csv"):
        d = rd("P08b", t)
        wide(d[d.cell_id != "attn_m_aug"], {"dr": "DR", "fpr": "FPR", "dr_difference": "DR-difference"}, lambda r, m, a, v, s: add("LOAO", [], m, r.cell_id, "macro", a, v, s))
    d = rd("P08b", "by_fold_seed.csv")
    for _, r in d[d.cell_id != "attn_m_aug"].iterrows():
        add("LOAO", [], "DR", r.cell_id, FAM[r.fold], f"seed{r.seed}", r.dr, k=r.detected, n=r.n_malicious)
        add("LOAO", [], "FPR", r.cell_id, FAM[r.fold], f"seed{r.seed}", r.fpr, k=r.false_positives, n=r.n_benign)
    for t in ("macro_by_seed.csv", "macro_core_seeds.csv"):
        wide(rd("P14b", t), {"dr": "DR", "fpr": "FPR", "escalation_rate": "escalation-rate", "dr_gain": "DR-difference"}, lambda r, m, a, v, s: add("LOAO", gate(r), m, "attn_m_aug", "macro", a, v, s))
    # P15b: one seed
    for t in ("macro.csv", "by_fold.csv"):
        for _, r in (rd("P15b", t).iterrows() if "--without-adversarial" not in argv else ()):  # P15b is private
            c, sc = ["waf-a-mole", r.attack.replace(" ", "-")], "macro" if t == "macro.csv" else FAM[r.fold]
            for q, m, k, n in (("dr_before", "DR-before", "detected_before", "payloads"), ("evasion_rate", "evasion-rate", "evaded", "detected_before"), ("success_rate", "success-rate", "evaded_and_parses", "detected_before"), ("dr_after", "DR-after", None, "payloads")):
                x = {} if t == "macro.csv" or k is None else {"k": r[k], "n": r[n]}
                add("LOAO", c, m, r.cell_id, sc, "seed42", r[q], **x)
    for t in ("cv_by_seed.csv", "cv_core_seeds.csv"):
        wide(rd("P16cf", t), {"dr_pooled": "DR", "fpr_pooled": "FPR"},
             lambda r, m, a, v, s: add("CSIC-2010", [SCH[r.scheme], "" if r.model == "unadapted" else r.model, RULE[r.threshold_rule]], m, r.backbone, "micro", a, v, s))
        d = rd("P16cf", t)
        wide(d[(d.scheme == "rows") & (d.threshold_rule == "0.5")], {"auc_pr": "AUC-PR", "auc_roc": "AUC-ROC"},
             lambda r, m, a, v, s: add("CSIC-2010", ["cv-requests", "" if r.model == "unadapted" else r.model], m, r.backbone, "micro", a, v, s))
    for t in ("two_stage_by_seed.csv", "two_stage_core_seeds.csv"):
        wide(rd("P16cf", t), {"dr": "DR", "fpr": "FPR", "accepted_sqli_share": "acceptance-malicious", "accepted_benign_share": "acceptance-benign"},
             lambda r, m, a, v, s: add("CSIC-2010", [SCH[r.scheme], "domain_gate", "cf_frozen", f"coverage-{round(100 * r.coverage)}"], m, "attn", "micro", a, v, s))
    for t in ("unseen_payload_by_seed.csv", "unseen_payload_core_seeds.csv"):
        wide(rd("P16cf", t), {"dr": "DR", "fpr": "FPR"}, lambda r, m, a, v, s: add("CSIC-2010", ["cv-request-disjoint", "" if r.model == "unadapted" else r.model, r.stratum.replace(" ", "-")], m, r.backbone, "micro", a, v, s))
    # P17: quantity <metric>.<window or aggregate>
    for t in ("by_seed.csv", "core_seeds.csv"):
        for _, r in rd("P17", t).iterrows():
            m, w = r.quantity.split(".", 1)
            scope = "union" if m.startswith("DR_union") else "micro"
            c = [r.strategy, w.replace("_", "-").replace(".", "-"), "unseen-tokens" if m == "DR_union_unseen_tokens" else ""]
            m = m.replace("_unseen_tokens", "")
            if t == "by_seed.csv":
                add("Stream", c, m.replace("DR_union", "DR"), "attn", scope, f"seed{r.seed}", r.value, k=r.k, n=r.n)
            else:
                add("Stream", c, m.replace("DR_union", "DR"), "attn", scope, "mean", r["mean"], r.sd)
    for t in ("fewshot_by_seed.csv", "fewshot_core_seeds.csv"):
        for _, r in rd("P17", t).iterrows():
            m, w = (r.quantity.split("_", 1) + [""])[:2]
            c = [r.strategy, f"few-shot-{r.budget}", "known-families" if w == "known" else ""]
            a = dict(agg=f"seed{r.seed}", value=r.value) if t == "fewshot_by_seed.csv" else dict(agg="mean", value=r["mean"], sd=r.sd)
            add("Stream", c, m, "attn", "union" if w == "union" else "micro", **a)
    d = rd("P17", "batchnorm_diagnostics_core_seeds.csv")
    for _, r in d[(d.variant != "as_coded") & ~d.quantity.str.startswith("fewshot")].iterrows():
        m, w = r.quantity.split(".", 1)
        add("Stream", [r.strategy, {"lr0": "diagnostic-statistics-only", "bn_frozen": "diagnostic-weights-only"}[r.variant], w.replace("_", "-").replace(".", "-")], m.replace("DR_union", "DR"), "attn", "union" if m == "DR_union" else "micro", "mean", r["mean"], r.sd)
    for t in ("cluster_metrics_by_seed.csv", "cluster_metrics_core_seeds.csv"):
        wide(rd("P18b", t), M, lambda r, m, a, v, s: add("Holdout", ["pooled-space"], m, r.cell_id, "micro", a, v, s))
    L = pd.DataFrame(rows)
    dup = L[L.key.duplicated(keep=False)]
    assert dup.empty, dup[["key", "source", "value"]].head(10).to_string()
    old = pd.concat([pd.read_csv(f, usecols=["key"]) for f in sorted((S / "P23").glob("ledger_*.csv")) if f.stem[7:] not in set(L.stage)])
    assert not set(L.key) & set(old.key), sorted(set(L.key) & set(old.key))[:5]
    for st, g in L.groupby("stage"):
        g.to_csv(S / "P23" / f"ledger_{st}.csv", index=False)
        print(st, len(g))
    # a mean key equals the mean of its three seed keys
    v = L.set_index("key")["value"]
    n = 0
    for k in L[L["agg"] == "mean"].key:
        b = re.sub(r"\.mean$", "", k)
        if all(f"{b}.seed{s}" in v for s in CORE):
            n += 1
            assert abs(v[[f"{b}.seed{s}" for s in CORE]].mean() - v[k]) < 1e-12, k
    print("keys", len(L), "means compared with their seed keys", n)
