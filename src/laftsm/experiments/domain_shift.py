"""Domain shift to CSIC 2010."""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
from gensim.models import FastText
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from laftsm.config import CSIC_CSV
from laftsm.data import loader as L, splits
from laftsm.data.loader import load_csic_sqli_subset
from laftsm.evaluation.statistics import clopper_pearson
from laftsm.experiments.common import md5_file
from laftsm.gate.ood import auroc_fpr95, extract_features, MahalanobisEstimator, score_energy, score_msp
from laftsm.models import fasttext_embedder as fte, tokeniser
from laftsm.models.marker_features import extract_marker_features
from laftsm.models.mlp_classifier import ModelWrapper
from laftsm.runtime import PATHS
from laftsm.training import driver, trainer

CORE = [42, 123, 456]
CELLS = ["attn", "attn_m", "attn_aug", "attn_m_aug"]
T = PATHS.stages_root / "P16" / "tables"
P = PATHS.predictions_root / "P16"
TECH = ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional"]
UNITS = ["holdout"] + TECH + ["Residual"]
SCORERS = ["mahalanobis", "msp", "energy"]


def rates(d, tag):
    mal, ben = d[d["label"] == 1], d[d["label"] == 0]
    k, n = int(ben["pred"].sum()), len(ben)
    lo, hi = clopper_pearson(k, n)
    k1, n1 = int(mal["pred"].sum()), len(mal)
    lo1, hi1 = clopper_pearson(k1, n1)
    return {f"n_sqli_{tag}": n1, f"detected_{tag}": k1, f"dr_{tag}": k1 / n1 if n1 else float("nan"), f"dr_lo_{tag}": lo1, f"dr_hi_{tag}": hi1,
            f"n_benign_{tag}": n, f"false_positives_{tag}": k, f"fpr_{tag}": k / n if n else float("nan"), f"fpr_lo_{tag}": lo, f"fpr_hi_{tag}": hi,
            f"auc_roc_{tag}": float(roc_auc_score(d["label"], d["prob"]))}


cols = ["dr_distinct", "fpr_distinct", "auc_roc_distinct", "dr_rows", "fpr_rows"]
SC = ["msp", "energy", "mahal_z", "mahal_zh1", "mahal_z_fused", "mahal_zh1_fused"]


def run(argv: list[str]) -> None:
    """P16: CSIC 2010 domain shift (all units) and domain-gate scores (Holdout units). usage: p16_csic.py [--device cpu] [--stage P16]"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stage", default="P16")
    ap.add_argument("--units", default=",".join(["holdout"] + splits.FOLDS["corrected"]))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    OUT = PATHS.predictions_root / args.stage
    OUT.mkdir(parents=True, exist_ok=True)
    csic = load_csic_sqli_subset(CSIC_CSV).reset_index(drop=True)
    if args.limit:
        csic = pd.concat([csic[csic["label"] == 0].head(args.limit), csic[csic["label"] == 1].head(args.limit)], ignore_index=True)
    csic["text_md5"] = [hashlib.md5(q.encode("utf-8")).hexdigest() for q in csic["query"]]
    csic["row"] = np.arange(len(csic))
    print("CSIC rows", len(csic), csic["label"].value_counts().to_dict(), "distinct texts", csic["text_md5"].nunique(), flush=True)
    split = splits.load_split("corrected")
    def feats(w, q, ft, use_markers):
        """features of the frozen extractor, by blocks of 4000 rows to bound memory"""
        out = {}
        for i in range(0, len(q), 4000):
            b = q[i:i + 4000]
            tk = tokeniser.tokenize_dataframe(b)
            f = extract_features(w, fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk), markers_np=extract_marker_features(b) if use_markers else None)
            for k in ("z_fused", "logit", "prob"):
                out.setdefault(k, []).append(np.asarray(f[k]))
        return {k: np.concatenate(v) for k, v in out.items()}
    for unit in args.units.split(","):
        proto = "holdout" if unit == "holdout" else "loao"
        ft = None
        for cell in CELLS:
            for seed in CORE:
                out = OUT / f"csic__corrected__{unit}__{cell}__seed{seed}.parquet"
                if out.exists():
                    continue
                t0 = time.time()
                ck_dir, pr = driver.paths("P06", cell, seed, proto, "corrected", unit)
                h = pd.read_parquet(pr).iloc[0]
                ck = PATHS.recorded(h["checkpoint"])
                meta = json.loads((ck.parent / "meta.json").read_text("utf-8"))
                md5 = md5_file(ck)
                assert md5 == h["checkpoint_md5"] == meta["checkpoint_md5"] and meta["cell_id"] == cell and int(meta["seed"]) == seed and meta["fold"] == unit
                assert meta.get("marker_feature_mask") is None
                if ft is None:
                    ft = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
                c = trainer.load_checkpoint(str(ck), device=args.device)
                w = ModelWrapper(c["pooler"], c["mlp"], device=args.device)
                fc = feats(w, csic["query"].tolist(), ft, w.uses_markers)
                d = pd.DataFrame({"row": csic["row"].values, "text_md5": csic["text_md5"].values, "part": "csic", "label": csic["label"].values.astype(np.int8),
                                  "prob": fc["prob"].astype(np.float64), "logit": fc["logit"].astype(np.float64)})
                frames = [d]
                if unit == "holdout":
                    tr, va, te = split.train, split.val, split.test
                    if args.limit:
                        tr, va, te = tr.head(20 * args.limit), va.head(4 * args.limit), te.head(4 * args.limit)
                    ftr = feats(w, tr["query"].tolist(), ft, w.uses_markers)
                    mah = MahalanobisEstimator(reg=1e-4).fit(ftr["z_fused"], tr["label"].values.astype(np.float32))
                    d["mahalanobis"] = mah.score(fc["z_fused"])
                    for part, dd in (("val", va), ("test", te)):
                        f = feats(w, dd["query"].tolist(), ft, w.uses_markers)
                        frames.append(pd.DataFrame({"row": -1, "text_md5": [splits.qid(q) for q in dd["query"]], "part": part, "label": dd["label"].values.astype(np.int8),
                                                    "prob": f["prob"].astype(np.float64), "logit": f["logit"].astype(np.float64), "mahalanobis": mah.score(f["z_fused"])}))
                d = pd.concat(frames, ignore_index=True)
                d["msp"] = score_msp({"prob": d["prob"].values})
                d["energy"] = score_energy({"logit": d["logit"].values})
                d["pred"] = (d["prob"] >= 0.5).astype(np.int8)
                for k, v in (("stage", "P16"), ("protocol", proto), ("fold", unit), ("seed", seed), ("cell_id", cell), ("checkpoint", h["checkpoint"]), ("checkpoint_md5", md5)):
                    d[k] = v
                tmp = out.with_suffix(".tmp")
                d.to_parquet(tmp, index=False)
                tmp.replace(out)
                print("done", unit, cell, seed, f"{time.time() - t0:.1f}s", flush=True)
    print("END", flush=True)


def tables() -> None:
    """P16 tables from preds/P16."""
    shift, gate, sd = [], [], {}
    for cell in CELLS:
        for unit in UNITS:
            for seed in CORE:
                d = pd.read_parquet(P / f"csic__corrected__{unit}__{cell}__seed{seed}.parquet")
                c = d[d["part"] == "csic"]
                u = c.drop_duplicates("text_md5")
                assert (c.groupby("text_md5")["prob"].nunique() == 1).all()
                proto = "holdout" if unit == "holdout" else "loao"
                s6 = pd.read_parquet(PATHS.predictions_root / "P06" / f"{proto}__corrected__{unit}__{cell}__seed{seed}.parquet", columns=["split", "label", "pred"])
                s6 = s6[s6["split"] == "test"]
                shift.append({"cell_id": cell, "unit": unit, "seed": seed, **rates(c, "rows"), **rates(u, "distinct"),
                              "dr_corpus_test": float(s6[s6["label"] == 1]["pred"].mean()), "fpr_corpus_test": float(s6[s6["label"] == 0]["pred"].mean())})
                sd.setdefault((cell, unit), {})[seed] = c.sort_values("row")["prob"].values
                if unit != "holdout":
                    continue
                va, te = d[d["part"] == "val"], d[d["part"] == "test"]
                for sc in SCORERS:
                    thr = float(np.percentile(va[sc].values, 5.0))
                    r = {"cell_id": cell, "seed": seed, "scorer": sc, "threshold": thr, "accepted_validation": float((va[sc] >= thr).mean())}
                    for name, x in (("corpus_test", te), ("csic_distinct", u), ("csic_rows", c)):
                        acc = x[sc].values >= thr
                        r[f"accepted_{name}"] = float(acc.mean())
                        for lab, ln in ((0, "benign"), (1, "malicious")):
                            m = x["label"].values == lab
                            r[f"n_{name}_{ln}"], r[f"accepted_{name}_{ln}_k"] = int(m.sum()), int(acc[m].sum())
                            r[f"accepted_{name}_{ln}"] = float(acc[m].mean())
                    for name, a, b in (("overall", te, u), ("benign", te[te["label"] == 0], u[u["label"] == 0]), ("malicious", te[te["label"] == 1], u[u["label"] == 1])):
                        r[f"auroc_corpus_test_against_csic_distinct_{name}"] = float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a[sc].values, b[sc].values]))
                    acc = u[u[sc] >= thr]
                    am, ab = acc[acc["label"] == 1], acc[acc["label"] == 0]
                    r.update({"n_accepted_csic_distinct_sqli": len(am), "detected_accepted_csic_distinct": int(am["pred"].sum()), "dr_accepted_csic_distinct": float(am["pred"].mean()) if len(am) else float("nan"),
                              "n_accepted_csic_distinct_benign": len(ab), "false_positives_accepted_csic_distinct": int(ab["pred"].sum()),
                              "fpr_accepted_csic_distinct": float(ab["pred"].mean()) if len(ab) else float("nan"),
                              "false_positives_all_csic_distinct": int(u[u["label"] == 0]["pred"].sum()), "detected_all_csic_distinct": int(u[u["label"] == 1]["pred"].sum())})
                    gate.append(r)
    sh = pd.DataFrame(shift)
    sh.to_csv(T / "domain_shift_by_run.csv", index=False)
    num = [c for c in sh.columns if c.startswith(("dr_", "fpr_", "auc_", "detected_", "false_positives_")) and "_lo_" not in c and "_hi_" not in c]
    g = sh.groupby(["cell_id", "unit"], sort=False)
    g[num].mean().add_suffix("_mean").join(g[num].std(ddof=1).add_suffix("_sd")).join(g[["n_sqli_rows", "n_benign_rows", "n_sqli_distinct", "n_benign_distinct"]].first()).reset_index().to_csv(
        T / "domain_shift_core_seeds.csv", index=False)
    lm = sh[sh["unit"].isin(TECH)].groupby(["cell_id", "seed"], sort=False)[["dr_distinct", "fpr_distinct", "auc_roc_distinct", "dr_rows", "fpr_rows"]].mean().reset_index()
    g = lm.groupby("cell_id", sort=False)
    g[cols].mean().add_suffix("_mean_over_folds_mean").join(g[cols].std(ddof=1).add_suffix("_mean_over_folds_sd")).reset_index().to_csv(T / "domain_shift_loao_checkpoints_core_seeds.csv", index=False)
    gt = pd.DataFrame(gate)
    gt.to_csv(T / "domain_gate_by_run.csv", index=False)
    num = [c for c in gt.columns if c not in ("cell_id", "seed", "scorer") and not c.startswith("n_")]
    g = gt.groupby(["cell_id", "scorer"], sort=False)
    g[num].mean().add_suffix("_mean").join(g[num].std(ddof=1).add_suffix("_sd")).join(g[[c for c in gt.columns if c.startswith("n_") and "accepted" not in c]].first()).reset_index().to_csv(
        T / "domain_gate_core_seeds.csv", index=False)
    pd.DataFrame([{"cell_id": c, "unit": u, "seeds": len(v), "pairs_with_identical_probabilities": sum(bool(np.array_equal(v[a], v[b])) for i, a in enumerate(sorted(v)) for b in sorted(v)[i + 1:])}
                  for (c, u), v in sd.items()]).to_csv(T / "seed_distinctness.csv", index=False)
    c0 = pd.read_parquet(P / "csic__corrected__holdout__attn__seed42.parquet")
    c0 = c0[c0["part"] == "csic"]
    (T / "csic_counts.json").write_text(json.dumps({"rows": len(c0), "benign_rows": int((c0["label"] == 0).sum()), "sqli_rows": int((c0["label"] == 1).sum()), "distinct_texts": int(c0["text_md5"].nunique()),
                                                    "distinct_sqli_texts": int(c0[c0["label"] == 1]["text_md5"].nunique()), "distinct_benign_texts": int(c0[c0["label"] == 0]["text_md5"].nunique()),
                                                    "score_files": len(list(P.glob("csic__*.parquet"))), "declared_score_files": 84}, indent=1), encoding="utf-8")
    print("runs", len(sh))


def gate_scores() -> None:
    """Post-hoc scores of P16, defined after the stage tables were read: inference with the Holdout checkpoints (4 cells,
CORE seeds) for the out-of-distribution scorers of laftsm.gate.ood: Mahalanobis on z (pooled vector), on z and h1
(first hidden activation) and, for marker cells, on z_fused (pooled vector and markers) and on z_fused and h1; fitted
on the corpus training rows. Score files: predictions/P16/gate_scores__holdout__<cell>__seed<k>.parquet. An existing
score file is reused only if its checkpoint md5, parts and text md5 values equal the present ones."""
    split = splits.load_split("corrected")
    def feats(w, q, ft, markers):
        out = {}
        for i in range(0, len(q), 4000):
            b = q[i:i + 4000]
            tk = tokeniser.tokenize_dataframe(b)
            f = extract_features(w, fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk), markers_np=extract_marker_features(b) if markers else None)
            for k in ("z", "z_fused", "h1", "prob"):
                out.setdefault(k, []).append(np.asarray(f[k]))
        return {k: np.concatenate(v) for k, v in out.items()}
    csic = L.load_csic_sqli_subset(CSIC_CSV).reset_index(drop=True)
    expected_parts = [p for p, d in (("val", split.val), ("test", split.test), ("csic", csic)) for _ in range(len(d))]
    expected_md5 = [hashlib.md5(q.encode("utf-8")).hexdigest() for d in (split.val, split.test, csic) for q in d["query"]]
    for cell in CELLS:
        for seed in CORE:
            out = P / f"gate_scores__holdout__{cell}__seed{seed}.parquet"
            ck_dir, pr = driver.paths("P06", cell, seed, "holdout", "corrected", "holdout")
            h = pd.read_parquet(pr).iloc[0]
            if out.exists():
                # reuse only a score file of the same checkpoint over the same rows
                old = pd.read_parquet(out, columns=["part", "text_md5", "checkpoint_md5"])
                if ((old["checkpoint_md5"] == h["checkpoint_md5"]).all() and old["part"].tolist() == expected_parts
                        and old["text_md5"].tolist() == expected_md5):
                    continue
                raise RuntimeError(f"{out}: stored scores do not match the current checkpoint or rows; move the file away to recompute it")
            ck = PATHS.recorded(h["checkpoint"])
            meta = json.loads((ck.parent / "meta.json").read_text("utf-8"))
            assert md5_file(ck) == h["checkpoint_md5"] == meta["checkpoint_md5"] and meta["cell_id"] == cell and int(meta["seed"]) == seed
            ft = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
            c = trainer.load_checkpoint(str(ck), device="cpu")
            w = ModelWrapper(c["pooler"], c["mlp"], device="cpu")
            mk = w.uses_markers
            F = {k: feats(w, d["query"].tolist(), ft, mk) for k, d in (("train", split.train), ("val", split.val), ("test", split.test), ("csic", csic))}
            ytr = split.train["label"].values.astype(int)
            spaces = {"mahal_z": lambda f: f["z"], "mahal_zh1": lambda f: np.concatenate([f["z"], f["h1"]], axis=1)}
            if mk:
                spaces.update({"mahal_z_fused": lambda f: f["z_fused"], "mahal_zh1_fused": lambda f: np.concatenate([f["z_fused"], f["h1"]], axis=1)})
            frames = []
            for part, d in (("val", split.val), ("test", split.test), ("csic", csic)):
                fr = pd.DataFrame({"part": part, "label": d["label"].values.astype(np.int8), "prob": F[part]["prob"].astype(np.float64),
                                   "text_md5": [hashlib.md5(q.encode("utf-8")).hexdigest() for q in d["query"]], "row": np.arange(len(d))})
                frames.append(fr)
            sc = pd.concat(frames, ignore_index=True)
            for name, fn in spaces.items():
                est = MahalanobisEstimator(reg=1e-4).fit(fn(F["train"]), ytr)
                sc[name] = np.concatenate([est.score(fn(F[p])) for p in ("val", "test", "csic")])
            sc["dims_" + "_".join(spaces)] = ",".join(str(fn(F["test"]).shape[1]) for fn in spaces.values())
            for k, v in (("cell_id", cell), ("seed", seed), ("checkpoint_md5", h["checkpoint_md5"]), ("fasttext_file", meta["fasttext_file"])):
                sc[k] = v
            sc.to_parquet(out, index=False)
            print("done", cell, seed, flush=True)


def scorer_tables() -> None:
    """Post-hoc tables of P16 from the score files of gate_scores (no inference), defined after the stage tables were read.
Tables of stages/P16/tables/:
  gate_all_scorers_by_run.csv / _core_seeds.csv - every scorer (MSP, energy and the four Mahalanobis spaces), both row bases:
      threshold at 95% validation coverage, acceptance by part and label, AUROC corpus test against CSIC (overall and within
      label), FPR@95%TPR (laftsm.gate.ood.auroc_fpr95), DR and FPR on the accepted CSIC rows
  shift_extra_by_run.csv / _core_seeds.csv - AUC-PR and F1 at 0.5 on CSIC (both bases), as the paper reports them
  false_positives_by_text.csv - rows-basis false positives of the Holdout checkpoints grouped by text, with token sequences
  csic_sqli_composition.json - families of the 358 rows under the original and the corrected labeller; texts and token
      sequences; texts by the two injected strings; the other texts verbatim
  csic_empty_payload.json - requests of the raw file left out by the loader because the extracted payload is empty
  paper_v1_v2_reconciliation.csv - each published CSIC number (claim id) with the stored v1 and v2 values and the value
      computed here"""
    rows, shift = [], []
    for cell in CELLS:
        for seed in CORE:
            g = pd.read_parquet(P / f"gate_scores__holdout__{cell}__seed{seed}.parquet")
            s = pd.read_parquet(P / f"csic__corrected__holdout__{cell}__seed{seed}.parquet")
            # consistency with the stage files: same rows, same probabilities, MSP and energy of the stage
            g = pd.concat([g[g["part"] == x] for x in s["part"].unique()], ignore_index=True)     # the order of the parts in the stage file
            assert np.array_equal(g["text_md5"].values, s["text_md5"].values) and np.abs(g["prob"].values - s["prob"].values).max() < 1e-6
            g["msp"], g["energy"] = s["msp"].values, s["energy"].values
            va, te, cs = g[g["part"] == "val"], g[g["part"] == "test"], g[g["part"] == "csic"]
            for basis, cx in (("rows-as-loaded", cs), ("distinct-texts", cs.drop_duplicates("text_md5"))):
                y, p = cx["label"].values, cx["prob"].values
                shift.append({"cell_id": cell, "seed": seed, "basis": basis, "auc_pr": float(average_precision_score(y, p)), "f1_at_0_5": float(f1_score(y, (p >= 0.5).astype(int))),
                              "auc_roc": float(roc_auc_score(y, p)), "fpr": float((p[y == 0] >= 0.5).mean()), "dr": float((p[y == 1] >= 0.5).mean())})
                for sc_ in SC:
                    if sc_ not in g.columns or g[sc_].isna().all():
                        continue
                    thr = float(np.percentile(va[sc_].values, 5.0))
                    au, f95 = auroc_fpr95(te[sc_].values, cx[sc_].values)
                    r = {"cell_id": cell, "seed": seed, "basis": basis, "scorer": sc_, "threshold": thr, "auroc_corpus_test_against_csic": au, "fpr_at_95tpr": f95}
                    for nm, part, lab in (("corpus_test_benign", te, 0), ("corpus_test_malicious", te, 1), ("csic_benign", cx, 0), ("csic_malicious", cx, 1)):
                        sel = part[part["label"] == lab][sc_].values >= thr
                        r[f"n_{nm}"], r[f"accepted_{nm}_k"], r[f"accepted_{nm}"] = len(sel), int(sel.sum()), float(sel.mean())
                    for lab, ln in ((0, "benign"), (1, "malicious")):
                        a_, b_ = te[te["label"] == lab][sc_].values, cx[cx["label"] == lab][sc_].values
                        r[f"auroc_within_{ln}"] = float(roc_auc_score(np.r_[np.ones(len(a_)), np.zeros(len(b_))], np.r_[a_, b_]))
                    acc = cx[cx[sc_].values >= thr]
                    am, ab = acc[acc["label"] == 1], acc[acc["label"] == 0]
                    r.update({"n_accepted_csic_malicious": len(am), "detected_accepted_csic": int((am["prob"] >= 0.5).sum()),
                              "dr_accepted_csic": float((am["prob"] >= 0.5).mean()) if len(am) else float("nan"),
                              "n_accepted_csic_benign": len(ab), "false_positives_accepted_csic": int((ab["prob"] >= 0.5).sum()),
                              "fpr_accepted_csic": float((ab["prob"] >= 0.5).mean()) if len(ab) else float("nan")})
                    rows.append(r)
    ga = pd.DataFrame(rows)
    ga.to_csv(T / "gate_all_scorers_by_run.csv", index=False)
    csic = L.load_csic_sqli_subset(CSIC_CSV).reset_index(drop=True)
    csic["text_md5"] = [hashlib.md5(q.encode("utf-8")).hexdigest() for q in csic["query"]]
    tok = {m: " ".join(tokeniser.tokenize_sql(q)) for m, q in zip(csic["text_md5"], csic["query"])}
    qt = dict(zip(csic["text_md5"], csic["query"]))
    fp = []
    for cell in CELLS:
        for seed in CORE:
            s = pd.read_parquet(P / f"csic__corrected__holdout__{cell}__seed{seed}.parquet")
            c = s[(s["part"] == "csic") & (s["label"] == 0) & (s["pred"] == 1)]
            tot = len(c)
            for rank, (m, n) in enumerate(c["text_md5"].value_counts().head(5).items(), start=1):
                fp.append({"cell_id": cell, "seed": seed, "false_positive_rows": tot, "rank": rank, "text": qt[m], "rows_of_this_text": int(n),
                           "token_sequence": tok[m], "share_of_false_positive_rows": n / tot if tot else float("nan")})
    pd.DataFrame(fp).to_csv(T / "false_positives_by_text.csv", index=False)


def coverage_sweep() -> None:
    """Post-hoc, descriptive tables of P16; no inference.
  gate_coverage_sweep.csv - acceptance of CSIC rows by label for every scorer at 50% to 100% validation coverage (steps of 5%)
  accepted_benign_by_text.csv - rows-basis accepted benign CSIC rows at 95% coverage grouped by text (the two most frequent per run)
  paper_v1_v2_reconciliation_supplementary.csv - the values of the supplementary confound table and of the claim in its
      caption (claim ids), with the stored v1 and v2 values and the value computed here"""
    G = {}
    for cell in CELLS:
        for seed in CORE:
            g = pd.read_parquet(P / f"gate_scores__holdout__{cell}__seed{seed}.parquet")
            s = pd.read_parquet(P / f"csic__corrected__holdout__{cell}__seed{seed}.parquet")
            g = pd.concat([g[g["part"] == x] for x in s["part"].unique()], ignore_index=True)
            assert np.array_equal(g["text_md5"].values, s["text_md5"].values)
            g["msp"], g["energy"] = s["msp"].values, s["energy"].values
            G[(cell, seed)] = g
    _c = L.load_csic_sqli_subset(CSIC_CSV)
    csic_text = {hashlib.md5(q.encode("utf-8")).hexdigest(): q for q in _c["query"]}
    sw, at = [], []
    for (cell, seed), g in G.items():
        va, cs = g[g["part"] == "val"], g[g["part"] == "csic"]
        for sc in SC:
            if sc not in g.columns or g[sc].isna().all():
                continue
            for cov in list(np.round(np.arange(0.50, 0.951, 0.05), 2)) + [0.96, 0.97, 0.98, 0.99, 1.0]:
                thr = float(np.percentile(va[sc].values, (1.0 - cov) * 100))
                for basis, cx in (("rows-as-loaded", cs), ("distinct-texts", cs.drop_duplicates("text_md5"))):
                    r = {"cell_id": cell, "seed": seed, "scorer": sc, "coverage": float(cov), "basis": basis, "threshold": thr}
                    for lab, ln in ((0, "benign"), (1, "malicious")):
                        sel = cx[cx["label"] == lab][sc].values >= thr
                        r[f"n_csic_{ln}"], r[f"accepted_csic_{ln}_k"], r[f"accepted_csic_{ln}"] = len(sel), int(sel.sum()), float(sel.mean())
                    sw.append(r)
            thr = float(np.percentile(va[sc].values, 5.0))
            acc = cs[(cs["label"] == 0) & (cs[sc].values >= thr)]
            for rank, (m, n) in enumerate(acc["text_md5"].value_counts().head(2).items(), start=1):
                at.append({"cell_id": cell, "seed": seed, "scorer": sc, "accepted_benign_rows": len(acc), "rank": rank, "text": csic_text[m], "rows_of_this_text": int(n),
                           "share_of_accepted_benign_rows": n / len(acc)})
    sw = pd.DataFrame(sw)
    sw.to_csv(T / "gate_coverage_sweep.csv", index=False)
