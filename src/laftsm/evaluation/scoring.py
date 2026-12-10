"""Scoring of per-query prediction files. Every metric is computed here from the stored probabilities; no training
code is imported and nothing is rounded.

score_file() returns one row per prediction file. Definitions:
- DR: share of malicious test rows with prob >= 0.5.
- FPR: share of benign test rows with prob >= 0.5; the "masked" FPR is computed on the benign test rows that the
  primary evaluation mask retains (primary_masked False).
- DR at 1% FPR: threshold t = the smallest value among the validation probabilities of the run such that at most
  floor(0.01 * n) of the n benign validation rows have prob >= t; DR = share of malicious test rows with prob >= t.
  The FPR realised on the benign test rows at t is reported beside it.
- ECE: 15 equal-width bins on [0, 1] over the test rows of the run, sum over bins of (n_bin / n) * |mean(label) -
  mean(prob)|.
- Clopper-Pearson intervals, two-sided 95% (laftsm.evaluation.statistics).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from laftsm.data.splits import FOLDS
from laftsm.evaluation.statistics import clopper_pearson

# the fall-through fold of each labelling: it collects the rows that no technique rule claims
FALLTHROUGH = {"corrected": "Residual", "original": "Obfuscated"}
MIN_ROWS = 20          # a family or fold enters a macro mean only with at least this many malicious rows


def threshold_1pct(val: pd.DataFrame) -> float:
    """Smallest validation probability t with at most floor(1%) of the benign validation rows at prob >= t."""
    ben = np.sort(val.loc[val["label"] == 0, "prob"].values)
    k = int(np.floor(0.01 * len(ben)))
    cands = np.unique(val["prob"].values)                       # ascending
    n_ge = len(ben) - np.searchsorted(ben, cands, side="left")  # benign validation rows with prob >= candidate
    ok = cands[n_ge <= k]
    return float(ok.min()) if len(ok) else float("inf")


def ece15(label: np.ndarray, prob: np.ndarray) -> float:
    """Expected calibration error over 15 equal-width bins."""
    b = np.minimum((prob * 15).astype(int), 14)
    n = len(prob)
    return float(sum((b == i).sum() / n * abs(label[b == i].mean() - prob[b == i].mean()) for i in range(15) if (b == i).any()))


@dataclass
class Scorer:
    """Scores the prediction files under `predictions` (one directory per stage) against the evaluation masks."""

    predictions: Path
    masks: dict[str, Path]                       # labelling -> evaluation mask (Parquet)
    _mask_cache: dict = field(default_factory=dict, repr=False)

    def mask_of(self, labelling: str) -> pd.DataFrame:
        if labelling not in self._mask_cache:
            self._mask_cache[labelling] = pd.read_parquet(self.masks[labelling])
        return self._mask_cache[labelling]

    def score_file(self, path: Path) -> dict:
        d = pd.read_parquet(path)
        h = d.iloc[0]
        r = {k: h[k] for k in ("stage", "protocol", "labelling", "fold", "seed", "cell_id", "aug_obfuscation", "aug_prefix",
                               "use_markers", "pool_type", "n_train_rows", "checkpoint", "checkpoint_md5")}
        r["file"] = path.name
        te, va = d[d["split"] == "test"], d[d["split"] == "val"]
        assert te["prob"].dtype == np.float64
        mal, ben = te[te["label"] == 1], te[te["label"] == 0]
        t = threshold_1pct(va)
        r.update({"n_test": len(te), "n_malicious": len(mal), "n_benign": len(ben),
                  "dr": float(mal["pred"].mean()) if len(mal) else float("nan"), "dr_k": int(mal["pred"].sum()),
                  "threshold_1pct_fpr": t,
                  "dr_at_1pct_fpr": float((mal["prob"] >= t).mean()) if len(mal) else float("nan"),
                  "ece": ece15(te["label"].values.astype(float), te["prob"].values)})
        if len(ben):
            k = int(ben["pred"].sum())
            lo, hi = clopper_pearson(k, len(ben))
            r.update({"fpr": k / len(ben), "fpr_k": k, "fpr_lo": lo, "fpr_hi": hi,
                      "fpr_realised_at_threshold_1pct": float((ben["prob"] >= t).mean())})
        if len(mal) and len(ben):
            r.update({"auc_roc": float(roc_auc_score(te["label"], te["prob"])),
                      "auc_pr": float(average_precision_score(te["label"], te["prob"]))})
        if h["protocol"] in ("loao", "holdout"):
            m = self.mask_of(h["labelling"])
            m = m[(m["protocol"] == ("LOAO" if h["protocol"] == "loao" else "Holdout")) & (m["fold"] == h["fold"])]
            assert set(m["query_id"]) == set(te["query_id"]) and len(m) == len(te), \
                f"test rows differ from the mask rows: {path.name}"
            j = te.merge(m[["query_id", "family", "primary_masked", "loao_input_disjoint", "loao_input_disjoint_strict",
                            "in_mixed_class_input"]], on="query_id", validate="one_to_one")
            jb = j[(j["label"] == 0) & ~j["primary_masked"]]
            k = int(jb["pred"].sum())
            lo, hi = clopper_pearson(k, len(jb))
            r.update({"n_benign_masked_retained": len(jb), "fpr_masked": k / len(jb) if len(jb) else float("nan"),
                      "fpr_masked_k": k, "fpr_masked_lo": lo, "fpr_masked_hi": hi})
            jm = j[j["label"] == 1]
            if h["protocol"] == "loao":
                assert set(jm["family"]) == {h["fold"]}
                for name, col in (("input_disjoint", "loao_input_disjoint"), ("input_disjoint_strict", "loao_input_disjoint_strict")):
                    s = jm[jm[col].astype("boolean").fillna(False).astype(bool)]
                    r[f"n_{name}"] = len(s)
                    r[f"dr_{name}"] = float(s["pred"].mean()) if len(s) else float("nan")
                    r[f"dr_{name}_k"] = int(s["pred"].sum())
                    r[f"dr_at_1pct_fpr_{name}"] = float((s["prob"] >= t).mean()) if len(s) else float("nan")
            else:
                fam = {}
                for scope, sub in (("full", jm), ("masked", jm[~jm["primary_masked"]])):
                    for f, g in sub.groupby("family"):
                        fam[f"{scope}|{f}"] = [int(g["pred"].sum()), len(g)]
                    r[f"dr_micro_{scope}"] = float(sub["pred"].mean())
                    r[f"n_malicious_{scope}"] = len(sub)
                    per = {f: g["pred"].mean() for f, g in sub.groupby("family") if len(g) >= MIN_ROWS}
                    r[f"dr_macro_{scope}"] = float(np.mean(list(per.values())))
                    r[f"families_in_macro_{scope}"] = "|".join(sorted(per))
                r["holdout_family_counts"] = json.dumps(fam, sort_keys=True)
                jmx = j[j["in_mixed_class_input"]]
                r["n_mixed_class_malicious"] = int((jmx["label"] == 1).sum())
                r["n_mixed_class_benign"] = int((jmx["label"] == 0).sum())
                r["fpr_mixed_class"] = float(jmx.loc[jmx["label"] == 0, "pred"].mean()) if (jmx["label"] == 0).any() else float("nan")
                r["dr_mixed_class"] = float(jmx.loc[jmx["label"] == 1, "pred"].mean()) if (jmx["label"] == 1).any() else float("nan")
        return r

    def per_run(self, stage: str) -> pd.DataFrame:
        """One scored row per prediction file of `stage`, in file-name order."""
        files = sorted((self.predictions / stage).glob("*.parquet"))
        return pd.DataFrame([self.score_file(f) for f in files])


def seed_summary(df: pd.DataFrame, by: list, cols: list, seeds: list) -> pd.DataFrame:
    """Mean and standard deviation (n - 1) across the given seeds of per-seed values."""
    s = df[df["seed"].isin(seeds)]
    g = s.groupby(by, sort=False)
    out = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_sd")).join(g["seed"].nunique().rename("n_seeds"))
    return out.reset_index()


def loao_macro(df: pd.DataFrame, labelling: str) -> pd.DataFrame:
    """Per cell and seed: macro and micro values over the LOAO folds.

    The fall-through fold is excluded from the primary macro mean and reported in a second mean; a fold enters only
    with at least MIN_ROWS malicious rows.
    """
    d = df[(df["protocol"] == "loao") & (df["labelling"] == labelling)]
    ft = FALLTHROUGH[labelling]
    rows = []
    for (cell, seed), g in d.groupby(["cell_id", "seed"], sort=False):
        g = g.set_index("fold")
        assert g.index.is_unique
        if set(g.index) != set(FOLDS[labelling]):
            rows.append({"labelling": labelling, "cell_id": cell, "seed": seed, "folds_present": len(g), "complete": False})
            continue
        r = {"labelling": labelling, "cell_id": cell, "seed": seed, "folds_present": len(g), "complete": True}
        for scope, dr, n, k in (("all", "dr", "n_malicious", "dr_k"), ("input_disjoint", "dr_input_disjoint", "n_input_disjoint", "dr_input_disjoint_k")):
            tech = [f for f in g.index if f != ft and g.loc[f, n] >= MIN_ROWS]
            r[f"dr_macro_{scope}"] = float(np.mean([g.loc[f, dr] for f in tech]))
            r[f"folds_in_macro_{scope}"] = "|".join(tech)
            r[f"dr_macro_{scope}_with_fallthrough"] = float(np.mean([g.loc[f, dr] for f in g.index if g.loc[f, n] >= MIN_ROWS]))
            r[f"dr_micro_{scope}"] = float(sum(g.loc[f, k] for f in tech) / sum(g.loc[f, n] for f in tech))
        tech = [f for f in g.index if f != ft]
        for c in ("fpr", "fpr_masked", "auc_roc", "auc_pr", "dr_at_1pct_fpr", "ece"):
            r[f"{c}_mean_over_folds"] = float(np.mean([g.loc[f, c] for f in tech]))
        rows.append(r)
    return pd.DataFrame(rows)
