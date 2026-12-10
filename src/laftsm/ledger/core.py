"""Ledger of the stages scored from the per-query prediction files: P06, P07, P08, P09, P10, P10crs, P11 and P16."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from laftsm.runtime import PATHS

P = PATHS.predictions_root
T = PATHS.stages_root / "P23"
CORE = [42, 123, 456]
FAM = {"Union-Based": "union", "Time-Based": "time", "Error-Based": "error", "Tautology": "tautology", "Blind-Conditional": "blind",
       "Residual": "residual", "Piggy-Backed": "piggy", "Obfuscated": "obfuscated_orig"}
FALL = {"corrected": "Residual", "original": "Obfuscated"}
MASK = {"corrected": PATHS.data / "labelling_corrected" / "eval_mask.parquet", "original": PATHS.data / "eval_mask.parquet"}
BINARY = {"libinjection", "labelling_rules", "crs_pl1", "crs_pl2", "crs_pl3", "crs_pl4"}
SCORE_METRICS = {"AUC-ROC", "AUC-PR", "ECE", "Brier", "DR@1%FPR", "FPR-realised@1%FPR"}


def thr1(val):
    """smallest validation probability t with at most floor(0.01 n) benign validation rows at or above t"""
    b = np.sort(val.loc[val["label"] == 0, "prob"].values)
    k = int(np.floor(0.01 * len(b)))
    c = np.unique(val["prob"].values)
    ok = c[(len(b) - np.searchsorted(b, c, side="left")) <= k]
    return float(ok.min()) if len(ok) else float("inf")


def ece(y, p):
    b = np.minimum((p * 15).astype(int), 14)
    return float(sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean()) for i in range(15) if (b == i).any()))


def file_md5(f):
    return hashlib.md5(f.read_bytes()).hexdigest()


def emit_csic():
    """P16: CSIC-2010, every checkpoint (condition loao-checkpoint, scope = family withheld by the checkpoint, for LOAO units),
    rows as loaded and distinct texts; domain gate of the Holdout checkpoints"""
    rows = []
    rec, gate, rec2 = {}, {}, {}
    for f in sorted((P / "P16").glob("csic__*.parquet")):
        d = pd.read_parquet(f)
        unit, cell, seed = d["fold"].iloc[0], d["cell_id"].iloc[0], int(d["seed"].iloc[0])
        c = d[d["part"] == "csic"]
        for base, x in (("rows-as-loaded", c), ("distinct-texts", c.drop_duplicates("text_md5"))):
            y, p = x["label"].values, x["prob"].values
            h = p >= 0.5
            v = {("DR",): (h[y == 1].mean(), int(h[y == 1].sum()), int((y == 1).sum())), ("FPR",): (h[y == 0].mean(), int(h[y == 0].sum()), int((y == 0).sum())),
                 ("AUC-ROC",): (roc_auc_score(y, p), None, len(y))}
            for (m,), val in v.items():
                rec.setdefault((unit, cell, base, m), {})[seed] = val
        if unit == "holdout":
            va, te = d[d["part"] == "val"], d[d["part"] == "test"]
            u = c.drop_duplicates("text_md5")
            for sc in ("mahalanobis", "msp", "energy"):
                t_ = float(np.percentile(va[sc].values, 5.0))
                for part, x in (("corpus-test", te), ("distinct-texts", u)):
                    for lab, ln in ((0, "benign"), (1, "malicious")):
                        s_ = x[x["label"] == lab][sc].values >= t_
                        gate.setdefault((sc, part, ln, cell), {})[seed] = (float(s_.mean()), int(s_.sum()), len(s_))
    files = [file_md5(f) for f in sorted((P / "P16").glob("csic__*.parquet"))]
    h = hashlib.md5("".join(files).encode()).hexdigest()

    def put(key, cond, metric, cell, scope, per):
        core = [per[s][0] for s in CORE if s in per]
        base = {"protocol": "CSIC-2010", "condition": cond, "metric": metric, "cell_id": cell, "scope": scope, "stage": "P16", "labelling": "corrected", "prediction_files_md5": h}
        for s in sorted(per):
            rows.append({**base, "key": key + f".seed{s}", "agg": f"seed{s}", "value": per[s][0], "k": per[s][1], "n": per[s][2], "sd_across_seeds": float("nan"),
                         "sd_across_folds": float("nan"), "n_seeds": 1, "seeds": str(s)})
        if len(core) == 3:
            rows.append({**base, "key": key + ".mean", "agg": "mean", "value": float(np.mean(core)), "k": None, "n": per[CORE[0]][2], "sd_across_seeds": float(np.std(core, ddof=1)),
                         "sd_across_folds": float("nan"), "n_seeds": 3, "seeds": "42|123|456"})
    for (unit, cell, base, m), per in rec.items():
        cond = base if unit == "holdout" else f"{base}+loao-checkpoint-withheld-{FAM[unit]}"     # the withheld family is a condition, not the scope
        scope = "micro"
        put(f"CSIC-2010+{cond}.{m}.{cell}.{scope}", cond, m, cell, scope, per)
    from sklearn.metrics import f1_score, roc_curve
    for f in sorted((P / "P16").glob("gate_scores__holdout__*.parquet")):
        g = pd.read_parquet(f)
        cell, seed = g["cell_id"].iloc[0], int(g["seed"].iloc[0])
        s = pd.read_parquet(P / "P16" / f"csic__corrected__holdout__{cell}__seed{seed}.parquet")
        g = pd.concat([g[g["part"] == x] for x in s["part"].unique()], ignore_index=True)
        g["msp"], g["energy"] = s["msp"].values, s["energy"].values
        va, te, cs = g[g["part"] == "val"], g[g["part"] == "test"], g[g["part"] == "csic"]
        for basis, cx in (("rows-as-loaded", cs), ("distinct-texts", cs.drop_duplicates("text_md5"))):
            y, pp = cx["label"].values, cx["prob"].values
            rec2.setdefault((basis, "AUC-PR", cell), {})[seed] = (float(average_precision_score(y, pp)), None, len(y))
            rec2.setdefault((basis, "F1", cell), {})[seed] = (float(f1_score(y, (pp >= 0.5).astype(int))), None, len(y))
            for sc in ("msp", "energy", "mahal_z", "mahal_zh1", "mahal_z_fused", "mahal_zh1_fused"):
                if sc not in g.columns or g[sc].isna().all():
                    continue
                thr = float(np.percentile(va[sc].values, 5.0))
                fr, tp, _ = roc_curve(np.r_[np.ones(len(te)), np.zeros(len(cx))], np.r_[te[sc].values, cx[sc].values], pos_label=1)
                rec2.setdefault((f"domain_gate+{sc}+{basis}", "FPR@95%TPR", cell), {})[seed] = (float(fr[min(int(np.searchsorted(tp, 0.95)), len(fr) - 1)]), None, len(cx))
                rec2.setdefault((f"domain_gate+{sc}+{basis}", "AUC-ROC", cell), {})[seed] = (float(roc_auc_score(np.r_[np.ones(len(te)), np.zeros(len(cx))], np.r_[te[sc].values, cx[sc].values])), None, len(te) + len(cx))
                covs = [round(x, 2) for x in np.arange(0.50, 0.951, 0.05)] + [0.96, 0.97, 0.98, 0.99, 1.0]
                zero = [c_ for c_ in covs if (cx[sc].values >= float(np.percentile(va[sc].values, (1.0 - c_) * 100))).sum() == 0]
                rec2.setdefault((f"domain_gate+{sc}+{basis}", "highest-coverage-zero-acceptance", cell), {})[seed] = (float(max(zero)) if zero else float("nan"), None, len(cx))
                for lab, ln in ((0, "benign"), (1, "malicious")):
                    if (sc, basis, ln, cell) in gate:
                        continue      # the same quantity is already a key of the gate of the rationale
                    sel = cx[cx["label"] == lab][sc].values >= thr
                    rec2.setdefault((f"domain_gate+{sc}+{basis}+{ln}", "acceptance", cell), {})[seed] = (float(sel.mean()), int(sel.sum()), len(sel))
    for (cond, metric, cell), per in rec2.items():
        put(f"CSIC-2010+{cond}.{metric}.{cell}.micro", cond, metric, cell, "micro", per)
    for (sc, part, ln, cell), per in gate.items():
        cond = f"domain_gate+{sc}+{part}+{ln}"
        put(f"CSIC-2010+{cond}.acceptance.{cell}.micro", cond, "acceptance", cell, "micro", per)
    return rows


def build(argv: list[str]) -> None:
    """P23 ledger, computed from the per-query prediction files only (it imports no scorer and no stage code).

Key grammar: <protocol>[+<condition>...].<metric>.<cell_id>.<scope>.<agg>
- protocol: a NAMES.yaml protocol (LOAO, Holdout, OOT, Superviz25-SQL, CSIC-2010);
- condition: zero or more terms of NAMES_PROPOSED.yaml (results/reference/protocol);
- metric: a NAMES.yaml metric, or a count term of NAMES_PROPOSED.yaml;
- cell_id: a NAMES.yaml cell id; scope: a NAMES.yaml family id, `macro` or `micro`;
- agg: `mean` (over the CORE seeds), `seed<k>` (one seed), or `single` (a cell without a seed).
Columns sd_across_seeds (n - 1, over the per-seed values of the key) and sd_across_folds (n - 1, over the fold values of
the CORE-seed means; macro keys of LOAO only) are separate. Values are not rounded.
usage: p23_ledger.py [stage ...]   (default: every stage with an emitter; writes stages/P23/ledger_<stage>.csv)"""
    _m = {}
    def mask(lab):
        if lab not in _m:
            _m[lab] = pd.read_parquet(MASK[lab], columns=["protocol", "fold", "query_id", "label", "family", "primary_masked", "loao_input_disjoint"])
        return _m[lab]
    def run_values(f, lab):
        """per-run values of one LOAO or Holdout prediction file: {(condition, metric, scope): (value, k, n)}"""
        d = pd.read_parquet(f, columns=["query_id", "split", "label", "prob", "protocol", "fold", "cell_id", "seed"])
        proto, fold = d["protocol"].iloc[0], d["fold"].iloc[0]
        te, va = d[d["split"] == "test"], d[d["split"] == "val"]
        m = mask(lab)
        m = m[(m["protocol"] == ("LOAO" if proto == "loao" else "Holdout")) & (m["fold"] == fold)].set_index("query_id")
        assert set(m.index) == set(te["query_id"]), f.name
        te = te.join(m[["family", "primary_masked", "loao_input_disjoint"]], on="query_id")
        y, p = te["label"].values, te["prob"].values
        hit = p >= 0.5
        t = thr1(va)
        out = {}
        mal, ben = y == 1, y == 0
        retained = ben & ~te["primary_masked"].values.astype(bool)
        out[("", "FPR", "micro")] = (hit[ben].mean(), int(hit[ben].sum()), int(ben.sum()))
        out[("masked", "FPR", "micro")] = (hit[retained].mean(), int(hit[retained].sum()), int(retained.sum()))
        out[("", "AUC-ROC", "micro")] = (roc_auc_score(y, p), None, len(y))
        out[("", "AUC-PR", "micro")] = (average_precision_score(y, p), None, len(y))
        out[("", "ECE", "micro")] = (ece(y.astype(float), p), None, len(y))
        out[("", "Brier", "micro")] = (float(np.mean((p - y) ** 2)), None, len(y))
        _e = np.linspace(0.0, 1.0, 11)
        _v = 0.0
        for _i in range(10):
            _m = (p >= _e[_i]) & ((p <= _e[_i + 1]) if _i == 9 else (p < _e[_i + 1]))
            if _m.any():
                _v += _m.mean() * abs(y[_m].mean() - p[_m].mean())
        out[("10-bins", "ECE", "micro")] = (float(_v), None, len(y))
        out[("", "DR@1%FPR", "micro")] = ((p[mal] >= t).mean(), int((p[mal] >= t).sum()), int(mal.sum()))
        out[("", "FPR-realised@1%FPR", "micro")] = ((p[ben] >= t).mean(), int((p[ben] >= t).sum()), int(ben.sum()))
        fam = te["family"].values
        if proto == "loao":
            assert set(fam[mal]) == {fold}
            s = FAM[fold]
            out[("", "DR", s)] = (hit[mal].mean(), int(hit[mal].sum()), int(mal.sum()))
            out[("", "FNR", s)] = (1 - hit[mal].mean(), int((~hit[mal]).sum()), int(mal.sum()))
            dj = mal & te["loao_input_disjoint"].astype("boolean").fillna(False).values.astype(bool)
            out[("input_disjoint", "DR", s)] = (hit[dj].mean() if dj.any() else float("nan"), int(hit[dj].sum()), int(dj.sum()))
        else:
            for name, sel in (("", mal), ("masked", mal & ~te["primary_masked"].values.astype(bool))):
                per = {}
                for fm in sorted(set(fam[sel])):
                    g = sel & (fam == fm)
                    out[(name, "DR", FAM[fm])] = (hit[g].mean(), int(hit[g].sum()), int(g.sum()))
                    per[fm] = (hit[g].mean(), int(g.sum()))
                tech = [v for fm, (v, n) in per.items() if fm != FALL[lab] and n >= 20]
                allf = [v for fm, (v, n) in per.items() if n >= 20]
                out[(name, "DR", "macro")] = (float(np.mean(tech)), None, len(tech))
                out[("+".join(x for x in (name, "with-fall-through") if x), "DR", "macro")] = (float(np.mean(allf)), None, len(allf))
                out[(name, "DR", "micro")] = (hit[sel].mean(), int(hit[sel].sum()), int(sel.sum()))
                if name == "":
                    out[("", "FNR", "micro")] = (1 - hit[sel].mean(), int((~hit[sel]).sum()), int(sel.sum()))
        return proto, fold, d["cell_id"].iloc[0], int(d["seed"].iloc[0]), out
    def emit_store(stage, lab, protocols=("loao", "holdout")):
        """every LOAO and Holdout prediction file of a stage store, one labelling"""
        rec, md5s = {}, {}
        for f in sorted((P / stage).glob("*.parquet")):
            pr, lb = f.stem.split("__")[:2]
            if lb != lab or pr not in protocols:
                continue
            proto, fold, cell, seed, out = run_values(f, lab)
            rec[(proto, fold, cell, seed)] = out
            md5s[(proto, fold, cell, seed)] = file_md5(f)
        rows = []
        cond0 = "original-labelling" if lab == "original" else ""

        def key(proto, cond, metric, cell, scope, agg):
            c = "+".join(x for x in (cond0, cond) if x)
            return f"{proto}{'+' + c if c else ''}.{metric}.{cell}.{scope}.{agg}"

        def add(proto, cond, metric, cell, scope, per_seed, fold_means=None, k=None, n=None, files=()):
            seeds = sorted(per_seed)
            core = [s for s in seeds if s in CORE]
            h = hashlib.md5("".join(sorted(files)).encode()).hexdigest()
            base = {"protocol": proto, "condition": "+".join(x for x in (cond0, cond) if x), "metric": metric, "cell_id": cell, "scope": scope,
                    "stage": stage, "labelling": lab, "prediction_files_md5": h,
                    # score-based metrics of a detector whose outputs are only 0 and 1 carry no meaning
                    "interpretable": not (cell in BINARY and metric in SCORE_METRICS)}
            if seeds == [0]:
                rows.append({**base, "key": key(proto, cond, metric, cell, scope, "single"), "agg": "single", "value": per_seed[0][0], "k": per_seed[0][1], "n": per_seed[0][2],
                             "sd_across_seeds": float("nan"), "sd_across_folds": float(np.std(fold_means, ddof=1)) if fold_means else float("nan"), "n_seeds": 0, "seeds": "none"})
                return
            for s in seeds:
                rows.append({**base, "key": key(proto, cond, metric, cell, scope, f"seed{s}"), "agg": f"seed{s}", "value": per_seed[s][0], "k": per_seed[s][1], "n": per_seed[s][2],
                             "sd_across_seeds": float("nan"), "sd_across_folds": float("nan"), "n_seeds": 1, "seeds": str(s)})
            if len(core) == 3:
                v = [per_seed[s][0] for s in core]
                rows.append({**base, "key": key(proto, cond, metric, cell, scope, "mean"), "agg": "mean", "value": float(np.mean(v)), "k": None, "n": per_seed[core[0]][2],
                             "sd_across_seeds": float(np.std(v, ddof=1)), "sd_across_folds": float(np.std(fold_means, ddof=1)) if fold_means else float("nan"),
                             "n_seeds": 3, "seeds": "42|123|456"})

        cells = sorted({k[2] for k in rec})
        for cell in cells:
            # Holdout
            hs = {k[3]: v for k, v in rec.items() if k[0] == "holdout" and k[2] == cell}
            files = [md5s[k] for k in rec if k[0] == "holdout" and k[2] == cell]
            for ckey in sorted({c for v in hs.values() for c in v}):
                per = {s: v[ckey] for s, v in hs.items() if ckey in v}
                add("Holdout", ckey[0], ckey[1], cell, ckey[2], per, files=files)
            # LOAO: per fold
            lo = {(k[1], k[3]): v for k, v in rec.items() if k[0] == "loao" and k[2] == cell}
            if not lo:
                continue
            folds = sorted({f for f, _ in lo})
            files = [md5s[k] for k in rec if k[0] == "loao" and k[2] == cell]
            for fold in folds:
                for ckey in sorted({c for (f, s), v in lo.items() if f == fold for c in v}):
                    per = {s: v[ckey] for (f, s), v in lo.items() if f == fold and ckey in v}
                    scope = ckey[2] if ckey[1] in ("DR", "FNR") else FAM[fold]
                    add("LOAO", ckey[0], ckey[1], cell, scope, per, files=files)
            # LOAO macro and micro over the technique folds (fall-through fold excluded; folds with at least 20 rows)
            tech = [f for f in folds if f != FALL[lab]]
            seeds = sorted({s for _, s in lo})
            for cond, metric in (("", "DR"), ("input_disjoint", "DR"), ("", "FNR"), ("", "FPR"), ("masked", "FPR"), ("", "AUC-ROC"), ("", "AUC-PR"), ("", "ECE"),
                                 ("", "DR@1%FPR"), ("", "FPR-realised@1%FPR")):
                per, per_micro = {}, {}
                for s in seeds:
                    if not all((f, s) in lo for f in tech):
                        continue
                    vals = []
                    for f in tech:
                        sc = FAM[f] if metric in ("DR", "FNR") else "micro"
                        v, k, n = lo[(f, s)][(cond, metric, sc)]
                        if metric in ("DR", "FNR") and n < 20:
                            continue
                        vals.append((v, k, n))
                    per[s] = (float(np.mean([x[0] for x in vals])), None, len(vals))
                    if metric in ("DR", "FNR"):
                        per_micro[s] = (sum(x[1] for x in vals) / sum(x[2] for x in vals), sum(x[1] for x in vals), sum(x[2] for x in vals))
                if not per:
                    continue
                fm = None
                if all(s in per for s in CORE):
                    fm = []
                    for f in tech:
                        sc = FAM[f] if metric in ("DR", "FNR") else "micro"
                        xs = [lo[(f, s)][(cond, metric, sc)] for s in CORE]
                        if metric in ("DR", "FNR") and xs[0][2] < 20:
                            continue
                        fm.append(float(np.mean([x[0] for x in xs])))
                add("LOAO", cond, metric, cell, "macro", per, fold_means=fm, files=files)
                if metric == "DR":
                    allp = {}
                    for s in seeds:
                        if all((f, s) in lo for f in folds):
                            xs = [lo[(f, s)][(cond, "DR", FAM[f])] for f in folds]
                            allp[s] = (float(np.mean([x[0] for x in xs if x[2] >= 20])), None, sum(x[2] >= 20 for x in xs))
                    if allp:
                        add("LOAO", "+".join(x for x in (cond, "with-fall-through") if x), "DR", cell, "macro", allp, files=files)
                if per_micro:
                    add("LOAO", cond, metric, cell, "micro", per_micro, files=files)
        return rows
    EMIT = {"P16": emit_csic, "P06": lambda: emit_store("P06", "corrected") + emit_store("P06", "original"), "P07": lambda: emit_store("P07", "corrected"),
            "P08": lambda: emit_store("P08", "corrected"), "P09": lambda: emit_store("P09", "corrected"), "P10": lambda: emit_store("P10", "corrected"),
            "P10crs": lambda: emit_store("P10crs", "corrected"), "P11": lambda: emit_store("P11", "corrected")}
    for st in (argv or list(EMIT)):
        rows = EMIT[st]()
        d = pd.DataFrame(rows)
        assert d["key"].is_unique, (st, d[d["key"].duplicated()]["key"].head().tolist())
        d.to_csv(T / f"ledger_{st}.csv", index=False)
        print(st, "keys", len(d))
