"""Three-way escalation gate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
from gensim.models import FastText

from laftsm.data import loader, splits
from laftsm.evaluation.statistics import clopper_pearson
from laftsm.experiments.common import md5_file
from laftsm.gate.escalation import ZeroDayGate
from laftsm.models import fasttext_embedder as fte, tokeniser
from laftsm.models.marker_features import extract_marker_features
from laftsm.models.mlp_classifier import ModelWrapper
from laftsm.runtime import PATHS
from laftsm.training import driver, trainer

CORE = [42, 123, 456]
CELL = "attn_m_aug"


def emb(q, ft):
    tk = tokeniser.tokenize_dataframe(q)
    return fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk), extract_marker_features(q)


def frame(dec, ids, labels, part):
    return pd.DataFrame({"query_id": ids, "part": part, "label": np.asarray(labels, dtype=np.int8), "fast_prob": [d.fast_prob for d in dec],
                         "marker_count": [d.marker_count for d in dec], "mahal_score": [d.mahal_score for d in dec],
                         "is_uncertain": [d.is_uncertain for d in dec], "is_ood": [d.is_ood for d in dec], "is_marker_escalate": [d.is_marker_escalate for d in dec]})


T = PATHS.stages_root / "P14" / "tables"
F = PATHS.predictions_root / "P14"
TECH = ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional"]
FOLDS = TECH + ["Residual"]
GATES = ["restricted", "unrestricted"]
TB = ["codebert", "minilm"]
LEAK = "codebert (Holdout, leaked reference)"


def feats(proto, unit, seed):
    return pd.read_parquet(F / f"gate_features__{proto}__corrected__{unit}__seed{seed}.parquet")


def tb_prob(stage, name, ids):
    d = pd.read_parquet(PATHS.predictions_root / stage / name, columns=["query_id", "split", "prob"])
    return d[d["split"] == "test"].set_index("query_id")["prob"].loc[ids].values


def decide(f, gate, tp):
    fast = (f["fast_prob"].values >= 0.5).astype(int)
    esc = f[f"escalated_{gate}"].values.astype(bool)
    return fast, esc, np.where(esc, (tp >= 0.5).astype(int), fast)


def measures(f, gate, tp, sel_mal, sel_ben):
    fast, esc, fin = decide(f, gate, tp)
    tba = (tp >= 0.5).astype(int)
    r = {"n_malicious": int(sel_mal.sum()), "n_benign": int(sel_ben.sum())}
    for name, v in (("fast", fast), ("gate", fin), ("tiebreaker_alone", tba)):
        r[f"detected_{name}"], r[f"false_positives_{name}"] = int(v[sel_mal].sum()), int(v[sel_ben].sum())
        r[f"dr_{name}"] = float(v[sel_mal].mean()) if sel_mal.any() else float("nan")
        r[f"fpr_{name}"] = float(v[sel_ben].mean()) if sel_ben.any() else float("nan")
    lo, hi = clopper_pearson(r["false_positives_gate"], r["n_benign"])
    r["fpr_gate_lo"], r["fpr_gate_hi"] = lo, hi
    r["escalated_malicious"], r["escalated_benign"] = int(esc[sel_mal].sum()), int(esc[sel_ben].sum())
    r["escalation_rate"] = float(esc[sel_mal | sel_ben].mean())
    r["escalation_rate_malicious"] = float(esc[sel_mal].mean()) if sel_mal.any() else float("nan")
    r["escalation_rate_benign"] = float(esc[sel_ben].mean()) if sel_ben.any() else float("nan")
    for trig, col in (("uncertain_band", "is_uncertain"), ("ood_distance", f"ood_escalate_{gate}"), ("marker_contradiction", "is_marker_escalate")):
        v = f[col].values.astype(bool)
        r[f"trigger_{trig}_malicious"], r[f"trigger_{trig}_benign"] = int(v[sel_mal].sum()), int(v[sel_ben].sum())
    r["recovered"] = int(((fast == 0) & (fin == 1) & sel_mal).sum())
    r["overturned"] = int(((fast == 1) & (fin == 0) & sel_mal).sum())
    r["missed_by_fast"] = int(((fast == 0) & sel_mal).sum())
    r["false_positives_added"] = int(((fast == 0) & (fin == 1) & sel_ben).sum())
    r["false_positives_removed"] = int(((fast == 1) & (fin == 0) & sel_ben).sum())
    return r, fast, esc, fin


numf = ["dr_fast", "dr_gate", "dr_tiebreaker_alone", "fpr_fast", "fpr_gate", "fpr_tiebreaker_alone", "escalation_rate", "escalation_rate_malicious", "escalation_rate_benign",
        "recovered", "overturned", "missed_by_fast", "false_positives_added", "false_positives_removed", "trigger_uncertain_band_malicious", "trigger_ood_distance_malicious",
        "trigger_marker_contradiction_malicious", "trigger_uncertain_band_benign", "trigger_ood_distance_benign", "trigger_marker_contradiction_benign"]
numo = ["dr_fast", "dr_gate", "dr_tiebreaker_alone", "detected_fast", "detected_gate", "detected_tiebreaker_alone", "false_positives_fast", "false_positives_gate",
        "false_positives_tiebreaker_alone", "escalated_malicious", "escalated_benign", "recovered", "overturned", "false_positives_added", "false_positives_removed"]


def read(f, **k):
    print("INPUT", hashlib.md5(f.read_bytes()).hexdigest(), PATHS.relative(f))
    return pd.read_parquet(f, **k)


BANDS = [(0.40, 0.60), (0.35, 0.65), (0.30, 0.70), (0.25, 0.75), (0.20, 0.80)]
COVER = [0.80, 0.90, 0.95, 0.97, 0.99]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


FLAGS_FILE = PATHS.stages_root / "P06" / "tables" / "flags_by_cell_fold.csv"


def tprob(name, ids):
    d = pd.read_parquet(PATHS.predictions_root / "P11" / name, columns=["query_id", "split", "prob"])
    return d[d["split"] == "test"].set_index("query_id")["prob"].loc[ids].values


KINDS = ["recovered", "overturned", "false_positive_added", "false_positive_removed"]


def run(argv: list[str]) -> None:
    """P14 step (i): run the frozen gate without a tiebreaker on every unit and seed and store the per-row
fast probability, marker count, Mahalanobis score and trigger flags of both variants.
usage: p14_gate_features.py [--device cpu] [--stage P14]"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stage", default="P14")
    ap.add_argument("--units", default=",".join(splits.FOLDS["corrected"] + ["holdout"]))
    args = ap.parse_args(argv)
    OUT = PATHS.predictions_root / args.stage
    OUT.mkdir(parents=True, exist_ok=True)
    split = splits.load_split("corrected")
    spec = importlib.util.spec_from_file_location("oot", importlib.util.find_spec("laftsm.data.oot_items").origin)
    oot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oot)
    items = pd.read_csv(PATHS.stages_root / "P01" / "tables" / "T7a_oot_items.csv", keep_default_na=False)
    oot_q = [q for _, q in oot.NOVEL_MALICIOUS] + list(oot.NOVEL_BENIGN)
    assert items["query"].tolist() == oot_q
    for unit in args.units.split(","):
        proto = "holdout" if unit == "holdout" else "loao"
        tr, va, te = (split.train, split.val, split.test) if unit == "holdout" else loader.make_loao_splits(split, unit)
        ft = None
        for seed in CORE:
            out = OUT / f"gate_features__{proto}__corrected__{unit}__seed{seed}.parquet"
            if out.exists():
                continue
            t0 = time.time()
            ck_dir, pr = driver.paths("P06", CELL, seed, proto, "corrected", unit)
            h = pd.read_parquet(pr).iloc[0]
            ck = PATHS.recorded(h["checkpoint"])
            meta = json.loads((ck.parent / "meta.json").read_text("utf-8"))
            md5 = md5_file(ck)
            assert md5 == h["checkpoint_md5"] == meta["checkpoint_md5"] and meta["cell_id"] == CELL and int(meta["seed"]) == seed and meta["fold"] == unit
            assert meta.get("marker_feature_mask") is None
            if ft is None:
                ft = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
                E = {k: emb(d["query"].tolist(), ft) for k, d in (("train", tr), ("val", va), ("test", te))}
                if unit == "holdout":
                    E["oot"] = emb(oot_q, ft)
            c = trainer.load_checkpoint(str(ck), device=args.device)
            w = ModelWrapper(c["pooler"], c["mlp"], device=args.device)
            frames, thr = [], {}
            for restrict in (True, False):
                g = ZeroDayGate(w, codebert_wrapper=None, device=args.device, ood_restrict_benign=restrict)
                g.fit(E["train"][0], E["train"][1], E["train"][2], tr["label"].values.astype(np.float32), E["val"][0], E["val"][1], E["val"][2])
                thr[restrict] = float(g.ood_threshold)
                parts = [("test", te["query"].tolist(), [splits.qid(q) for q in te["query"]], te["label"].values)]
                if unit == "holdout":
                    parts.append(("oot", oot_q, items["oot_id"].tolist(), items["label"].values))
                fs = []
                for part, q, ids, lab in parts:
                    dec = g.decide_batch(q, *E[part])
                    f = frame(dec, ids, lab, part)
                    f["ood_escalate"] = [d.ood_escalate for d in dec]
                    f["escalated"] = [d.escalated for d in dec]
                    f["escalate_reason"] = [d.escalate_reason or "" for d in dec]
                    fs.append(f)
                frames.append(pd.concat(fs, ignore_index=True))
                if restrict:
                    val_scores = np.asarray(g.val_scores_, dtype=np.float64)
            a, b = frames
            assert a["query_id"].equals(b["query_id"]) and np.array_equal(a["fast_prob"].values, b["fast_prob"].values) and np.array_equal(a["mahal_score"].values, b["mahal_score"].values)
            assert thr[True] == thr[False]
            d = a.rename(columns={"ood_escalate": "ood_escalate_restricted", "escalated": "escalated_restricted", "escalate_reason": "reason_restricted"})
            d["ood_escalate_unrestricted"], d["escalated_unrestricted"], d["reason_unrestricted"] = b["ood_escalate"].values, b["escalated"].values, b["escalate_reason"].values
            for k, v in (("stage", "P14"), ("protocol", proto), ("fold", unit), ("seed", seed), ("fast_cell", CELL), ("fast_checkpoint", h["checkpoint"]),
                         ("fast_checkpoint_md5", md5), ("ood_threshold", thr[True])):
                d[k] = v
            d.to_parquet(out, index=False)
            pd.DataFrame({"query_id": [splits.qid(q) for q in va["query"]], "label": va["label"].values.astype(np.int8), "mahal_score": val_scores}).to_parquet(
                OUT / f"gate_validation_scores__{proto}__corrected__{unit}__seed{seed}.parquet", index=False)
            (OUT / (out.stem + ".meta.json")).write_text(json.dumps({"unit": unit, "seed": seed, "fast_checkpoint": h["checkpoint"], "fast_checkpoint_md5": md5,
                                                                     "fasttext_file": meta["fasttext_file"], "training_rows_of_the_gate": int(len(tr)), "validation_rows": int(len(va)),
                                                                     "ood_threshold": thr[True], "gate_defaults": {"uncertain_lo": g.uncertain_lo, "uncertain_hi": g.uncertain_hi, "marker_k": g.marker_k,
                                                                                                               "ood_coverage": 0.95, "mahalanobis_reg": 1e-4},
                                                                     "device": args.device, "seconds": time.time() - t0,
                                                                     "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1), encoding="utf-8")
            print("done", unit, seed, f"{time.time() - t0:.1f}s", flush=True)
    print("END", flush=True)


def tables() -> None:
    """P14 step (ii): final gate decisions from the feature files and the tiebreaker prediction files; all tables."""
    runs, lists = [], []
    combos = [(g, tb, s, s, "P11", False) for g in GATES for tb in TB for s in CORE] + [(g, LEAK, 42, 42, "P11", True) for g in GATES]
    for gate, tb, seed, tb_seed, stage, leak in combos:
        for fold in FOLDS:
            f = feats("loao", fold, seed)
            f = f[f["part"] == "test"].reset_index(drop=True)
            name = f"holdout__corrected__holdout__codebert__seed{tb_seed}.parquet" if leak else f"loao__corrected__{fold}__{tb}__seed{tb_seed}.parquet"
            tp = tb_prob(stage, name, f["query_id"])
            mal, ben = (f["label"] == 1).values, (f["label"] == 0).values
            r, fast, esc, fin = measures(f, gate, tp, mal, ben)
            runs.append({"gate": gate, "tiebreaker": tb, "seed": seed, "fold": fold, "tiebreaker_file": name, **r})
            ch = (fast != fin)
            for i in np.where(ch)[0]:
                lists.append({"gate": gate, "tiebreaker": tb, "seed": seed, "fold": fold, "query_id": f["query_id"][i], "label": int(f["label"][i]),
                              "kind": {(1, 0): "recovered", (1, 1): "overturned", (0, 0): "false_positive_added", (0, 1): "false_positive_removed"}[(int(f["label"][i]), int(fast[i]))],
                              "fast_prob": float(f["fast_prob"][i]), "tiebreaker_prob": float(tp[i]), "marker_count": int(f["marker_count"][i]), "reason": f[f"reason_{gate}"][i]})
    by = pd.DataFrame(runs)
    by.to_csv(T / "loao_by_run.csv", index=False)
    pd.DataFrame(lists).to_csv(T / "loao_changed_rows.csv", index=False)
    mac = []
    for (gate, tb, seed), g in by[by["fold"].isin(TECH)].groupby(["gate", "tiebreaker", "seed"], sort=False):
        assert len(g) == 5
        r = {"gate": gate, "tiebreaker": tb, "seed": seed}
        for name in ("fast", "gate", "tiebreaker_alone"):
            r[f"dr_macro_{name}"] = float(g[f"dr_{name}"].mean())
            r[f"dr_micro_{name}"] = float(g[f"detected_{name}"].sum() / g["n_malicious"].sum())
            r[f"fpr_mean_over_folds_{name}"] = float(g[f"fpr_{name}"].mean())
            r[f"false_positives_sum_over_folds_{name}"] = int(g[f"false_positives_{name}"].sum())
        r["escalation_rate_mean_over_folds"] = float(g["escalation_rate"].mean())
        r["escalation_rate_benign_mean_over_folds"] = float(g["escalation_rate_benign"].mean())
        r["escalation_rate_malicious_micro"] = float(g["escalated_malicious"].sum() / g["n_malicious"].sum())
        for c in ("recovered", "overturned", "missed_by_fast", "false_positives_added", "false_positives_removed"):
            r[c + "_sum"] = int(g[c].sum())
        mac.append(r)
    mac = pd.DataFrame(mac)
    mac.to_csv(T / "loao_macro_by_seed.csv", index=False)
    num = [c for c in mac.columns if c not in ("gate", "tiebreaker", "seed")]
    m3 = mac[mac["tiebreaker"] != LEAK]
    g = m3.groupby(["gate", "tiebreaker"], sort=False)
    g[num].mean().add_suffix("_mean").join(g[num].std(ddof=1).add_suffix("_sd")).join(g["seed"].nunique().rename("n_seeds")).reset_index().to_csv(T / "loao_macro_core_seeds.csv", index=False)
    mac[mac["tiebreaker"] == LEAK].to_csv(T / "loao_macro_leaked_reference_seed42.csv", index=False)
    b3 = by[by["tiebreaker"] != LEAK]
    g = b3.groupby(["gate", "tiebreaker", "fold"], sort=False)
    g[numf].mean().add_suffix("_mean").join(g[numf].std(ddof=1).add_suffix("_sd")).join(g[["n_malicious", "n_benign"]].first()).reset_index().to_csv(T / "loao_by_fold_core_seeds.csv", index=False)
    # ---- OOT
    it = pd.read_csv(PATHS.stages_root / "P01" / "tables" / "T7a_oot_items.csv", keep_default_na=False).set_index("oot_id")
    un = it["rule_unmatched"].astype(str).str.lower() == "true"
    oruns, olist = [], []
    for gate in GATES:
        for tb in TB:
            for seed in CORE:
                f = feats("holdout", "holdout", seed)
                f = f[f["part"] == "oot"].reset_index(drop=True)
                assert f["query_id"].tolist() == it.index.tolist()
                tp = pd.read_parquet(PATHS.predictions_root / "P13" / f"oot__corrected__oot__{tb}__seed{seed}.parquet").set_index("query_id")["prob"].loc[f["query_id"]].values
                mal, ben = (f["label"] == 1).values, (f["label"] == 0).values
                for sub, sel in (("all", np.ones(len(f), bool)), ("rule_matched", ~un.values), ("rule_unmatched", un.values)):
                    r, fast, esc, fin = measures(f, gate, tp, mal & sel, ben & sel)
                    oruns.append({"gate": gate, "tiebreaker": tb, "seed": seed, "subset": sub, **r})
                r, fast, esc, fin = measures(f, gate, tp, mal, ben)
                for i in range(len(f)):
                    olist.append({"gate": gate, "tiebreaker": tb, "seed": seed, "oot_id": f["query_id"][i], "category": it["category"].iloc[i], "label": int(f["label"][i]),
                                  "rule_unmatched": bool(un.iloc[i]), "fast_prob": float(f["fast_prob"][i]), "escalated": bool(esc[i]), "reason": f[f"reason_{gate}"][i],
                                  "tiebreaker_prob": float(tp[i]), "fast_decision": int(fast[i]), "gate_decision": int(fin[i])})
    ob = pd.DataFrame(oruns)
    ob.to_csv(T / "oot_by_run.csv", index=False)
    ol = pd.DataFrame(olist)
    ol.to_csv(T / "oot_rows.csv", index=False)
    g = ob.groupby(["gate", "tiebreaker", "subset"], sort=False)
    g[numo].mean().add_suffix("_mean").join(g[numo].std(ddof=1).add_suffix("_sd")).join(g[["n_malicious", "n_benign"]].first()).reset_index().to_csv(T / "oot_core_seeds.csv", index=False)
    cat = ol[ol["label"] == 1].groupby(["gate", "tiebreaker", "seed", "category"], sort=False).agg(rows=("oot_id", "size"), detected_fast=("fast_decision", "sum"),
                                                                                                 detected_gate=("gate_decision", "sum"), escalated=("escalated", "sum")).reset_index()
    cat.to_csv(T / "oot_by_category_run.csv", index=False)
    (T / "completeness.json").write_text(json.dumps({"feature_files": len(list(F.glob("gate_features__*.parquet"))), "declared_feature_files": 21,
                                                     "loao_runs": len(by), "declared_loao_runs": 2 * 2 * 3 * 6 + 2 * 6, "oot_runs": int(len(ob) / 3), "declared_oot_runs": 12}, indent=1), encoding="utf-8")
    print("loao runs", len(by), "oot runs", len(ob) // 3)


def sensitivity_tables() -> None:
    """P14b: trigger decomposition, threshold sweeps and marker-contradiction rows of the escalation gate.
Recombines stored per-row values: preds/P14 (fast path, marker count, Mahalanobis score, validation scores) and preds/P11 (CodeBERT of the
same fold and seed). No inference. Writes stages/P14b/tables."""
    t0 = time.time()
    print("COMMAND python", " ".join(sys.argv), time.strftime("%Y-%m-%d %H:%M:%S"))
    T = PATHS.stages_root / "P14b" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    SEEDS, MK = [42, 123, 456], 2
    idx = read(PATHS.data / "labelling_corrected" / "corpus_index.parquet")
    mcols = [c for c in idx.columns if c.startswith("m_")]
    idx = idx.drop_duplicates("query_id").set_index("query_id")
    rows, fired = [], []
    for s in SEEDS:
        for fold in TECH + ["Residual"]:
            f = read(PATHS.predictions_root / "P14" / f"gate_features__loao__corrected__{fold}__seed{s}.parquet")
            f = f[f["part"] == "test"].reset_index(drop=True)
            v = read(PATHS.predictions_root / "P14" / f"gate_validation_scores__loao__corrected__{fold}__seed{s}.parquet")["mahal_score"].values
            d = read(PATHS.predictions_root / "P11" / f"loao__corrected__{fold}__codebert__seed{s}.parquet", columns=["query_id", "split", "prob"])
            tb = d[d["split"] == "test"].set_index("query_id")["prob"].loc[f["query_id"]].values
            p, y, ms = f["fast_prob"].values, f["label"].values, f["mahal_score"].values
            marker = (p < 0.5) & (f["marker_count"].values >= MK)

            def unc(lo=0.30, hi=0.70):
                return (p >= lo) & (p <= hi)

            def ood(c=0.95):
                return (ms < float(np.percentile(v, (1.0 - c) * 100))) & (p < 0.5)

            none = np.zeros(len(p), bool)
            sets = {("trigger", "fast_path"): none, ("trigger", "uncertain"): unc(), ("trigger", "ood"): ood(), ("trigger", "marker"): marker,
                    ("trigger", "uncertain+ood"): unc() | ood(), ("trigger", "uncertain+marker"): unc() | marker, ("trigger", "ood+marker"): ood() | marker,
                    ("trigger", "full"): unc() | ood() | marker}
            sets.update({("band", f"{lo:.2f}-{hi:.2f}"): unc(lo, hi) | ood() | marker for lo, hi in BANDS})
            sets.update({("coverage", f"{c:.2f}"): unc() | ood(c) | marker for c in COVER})
            assert np.array_equal(sets["trigger", "full"], f["escalated_restricted"].values.astype(bool)), (s, fold)
            for (kind, name), e in sets.items():
                fin = np.where(e, tb >= 0.5, p >= 0.5)
                rows.append({"kind": kind, "config": name, "seed": s, "fold": fold, "n_malicious": int((y == 1).sum()), "n_benign": int((y == 0).sum()),
                             "detected": int(fin[y == 1].sum()), "false_positives": int(fin[y == 0].sum()), "escalated": int(e.sum()), "n": len(y),
                             "dr": float(fin[y == 1].mean()), "fpr": float(fin[y == 0].mean()), "escalation_rate": float(e.mean())})
            for i in np.where(marker)[0]:
                q = f["query_id"][i]
                fired.append({"seed": s, "fold": fold, "query_id": q, "label": int(y[i]), "marker_count": int(f["marker_count"][i]),
                              "markers": "+".join(c[2:] for c in mcols if idx.loc[q, c]), "fast_prob": p[i], "codebert_prob": tb[i],
                              "only_trigger": bool(not unc()[i] and not ood()[i]), "benign_source": idx.loc[q, "benign_source"], "query": idx.loc[q, "query"]})
    r = pd.DataFrame(rows)
    r.to_csv(T / "by_fold_seed.csv", index=False)
    m = r[r["fold"].isin(TECH)].groupby(["kind", "config", "seed"], sort=False)[["dr", "fpr", "escalation_rate"]].mean().reset_index()
    m.to_csv(T / "macro_by_seed.csv", index=False)
    base = m[m["config"] == "fast_path"].set_index("seed")["dr"]
    m["dr_gain"] = m["dr"] - m["seed"].map(base)
    g = m.groupby(["kind", "config"], sort=False)[["dr", "fpr", "escalation_rate", "dr_gain"]].agg(["mean", "std"])
    g.columns = [f"{a}_{'sd' if b == 'std' else b}" for a, b in g.columns]
    g.reset_index().to_csv(T / "macro_core_seeds.csv", index=False)
    fi = pd.DataFrame(fired)
    fi.to_csv(T / "marker_contradiction_rows.csv", index=False)
    print(g.to_string())
    print(fi.groupby(["seed", "label"]).agg(rows=("query_id", "size"), distinct=("query_id", "nunique"), codebert_malicious=("codebert_prob", lambda x: int((x >= .5).sum())),
                                            only_trigger=("only_trigger", "sum")).to_string())
    print(fi["marker_count"].value_counts().to_dict())
    print(f"RUNTIME {time.time() - t0:.1f} s")


def supplementary_tables() -> None:
    """Supplementary tables of P14, beside the stage tables, which are not changed. Reads the feature files of P14, the
prediction files of P06, P11 and P13, the meta.json files of the P11 checkpoints, the corpus index and the evaluation
mask.

Tables (stages/P14/tables/):
- locked_measures_by_run.csv (prespecified): per LOAO run and decision maker (fast path, gate, tiebreaker alone): FPR
  on all benign test rows and on the retained benign rows (primary_masked False), each with count, n and
  Clopper-Pearson 95% interval; DR on all held-out malicious rows and on the input-disjoint subset (loao_input_disjoint
  True), with counts; and the prespecified count 9(c) of input-disjoint rows whose key is that of an augmented
  malicious training row (stages/P06/tables/augmented_key_overlap_with_input_disjoint.csv).
- locked_measures_by_seed.csv: the same pooled over the technique folds (counts summed) and as a mean over the
  technique folds, with the distinct benign rows behind each count; input-disjoint DR macro (folds with at least 20
  subset rows) and micro.
- locked_measures_core_seeds.csv: mean and SD over the CORE seeds of locked_measures_by_seed.csv (leaked reference excluded).
- coverage_by_fold_seed.csv (post hoc, descriptive: column missed_and_escalated and its rate; the other columns restate
  loao_by_run.csv): per gate, seed and fold: rows missed by the fast path, missed and escalated, recovered per
  tiebreaker, escalation rate by label.
- coverage_by_seed.csv: the same summed over the technique folds, and the Residual fold apart.
- coverage_by_fold_seed_wide.csv, coverage_by_seed_wide.csv: the two tables above with one row per gate and seed (and
  fold), the tiebreaker-independent columns asserted equal across tiebreakers, and the recovered rows of each tiebreaker.
- posthoc_benign_escalation_by_run.csv (post hoc, descriptive): benign escalation and fast-path false positives on
  retained and on duplicated benign test rows; posthoc_benign_escalation_by_seed.csv: pooled over the technique folds
  per gate and seed.
- changed_rows_by_kind_core_seeds.csv: rows changed by the gate by kind, summed over the CORE seeds (from loao_changed_rows.csv).
- oot_by_category_core_seeds.csv: mean and SD over the CORE seeds of oot_by_category_run.csv.
- leaked_vs_fold_matched_seed42.csv: the leaked reference beside the fold-matched CodeBERT of seed 42, both variants,
  the technique folds and the Residual fold apart, with the escalated malicious rows and escalated fast-path detections.
- oot_false_positive_rows.csv: OOT benign rows flagged by the fast path or by the gate, per run.
- oot_summary_by_run.csv: per OOT run: malicious detected by the fast path / rows, false positives of fast path and
  gate, false positives added and removed.
- comparison_design.csv: protocol, seeds, aggregation and augmentation of both sides of every comparison.
- tiebreaker_provenance.csv: every tiebreaker file used, its checkpoint, meta.json fields and the training-row count check.
- input_prediction_md5.csv: md5 of every input prediction file of P06, P11 and P13 read by the stage.
- c6_labels.json: the tiebreaker-label check over every table that holds tiebreaker rows.
- fold_flags.csv: the flags designer_informed and augmentation_informed of attn_m_aug per fold, read from
  stages/P06/tables/flags_by_cell_fold.csv (prespecified before training); the by-fold tables carry them.
- false_positive_rows_by_seed.csv, false_positive_rows_core_seeds.csv: false-positive decisions summed over the
  technique folds, with the distinct benign rows and the distinct token keys behind them.
- residual_and_obfuscated_rows.csv: original Obfuscated and primary Residual rows by split.
- posthoc_missed_rows_profile_by_seed.csv (post hoc, descriptive): rows the fast path misses, by trigger and by
  tiebreaker alone.
- equivalence_coverage.csv: tiebreaker checkpoints in the live equivalence sample against all used.
- benign_test_rows_and_inputs.csv, and the literal count of rows whose family string differs."""
    by = pd.read_csv(T / "loao_by_run.csv")
    FOLDS = list(dict.fromkeys(by["fold"]))
    TECH = [f for f in FOLDS if f != "Residual"]
    SEEDS = sorted(int(s) for s in by.loc[by["tiebreaker"] != LEAK, "seed"].unique())
    GATES = list(dict.fromkeys(by["gate"]))
    TBS = [t for t in dict.fromkeys(by["tiebreaker"]) if t != LEAK]
    fl6 = pd.read_csv(FLAGS_FILE)
    fl6 = fl6[(fl6["labelling"] == "corrected") & (fl6["cell_id"] == "attn_m_aug")].set_index("fold")
    assert set(FOLDS) <= set(fl6.index)
    FLAG = {f: {"designer_informed": bool(fl6.loc[f, "designer_informed"]), "augmentation_informed": bool(fl6.loc[f, "augmentation_informed"])} for f in FOLDS}
    pd.DataFrame([{"fold": f, "fast_cell": "attn_m_aug", **FLAG[f], "source": PATHS.relative(FLAGS_FILE), "source_md5": md5(FLAGS_FILE)}
                  for f in FOLDS]).to_csv(T / "fold_flags.csv", index=False)
    mask = pd.read_parquet(PATHS.data / "labelling_corrected" / "eval_mask.parquet")
    mask = mask[mask["protocol"] == "LOAO"]
    feat = {}
    for fold in FOLDS:
        for s in SEEDS:
            f = pd.read_parquet(F / f"gate_features__loao__corrected__{fold}__seed{s}.parquet")
            f = f[f["part"] == "test"].reset_index(drop=True)
            m = mask[mask["fold"] == fold][["query_id", "primary_masked", "loao_input_disjoint"]]
            f = f.merge(m, on="query_id", how="left", validate="one_to_one")
            assert f["primary_masked"].notna().all()
            feat[(fold, s)] = f
    meta0 = json.loads((F / f"gate_features__loao__corrected__{TECH[0]}__seed{SEEDS[0]}.meta.json").read_text("utf-8"))
    LO = float(meta0["gate_defaults"]["uncertain_lo"])
    mp = []
    for s in SEEDS:
        for scope, folds in (("technique_folds", TECH), ("Residual", ["Residual"])):
            acc = {}
            for fo in folds:
                f = feat[(fo, s)]
                miss = ((f["label"] == 1) & (f["fast_prob"] < 0.5)).values
                fm = f[miss]
                parts = {"missed_by_fast": miss.sum(), "in_uncertain_band": fm["is_uncertain"].astype(bool).sum(), "below_band": (fm["fast_prob"] < LO).sum(),
                         "ood_fires": fm["is_ood"].astype(bool).sum(), "marker_contradiction_fires": fm["is_marker_escalate"].astype(bool).sum(),
                         "escalated_restricted": fm["escalated_restricted"].astype(bool).sum(), "escalated_unrestricted": fm["escalated_unrestricted"].astype(bool).sum(),
                         "below_band_and_no_trigger": ((fm["fast_prob"] < LO) & ~fm["is_ood"].astype(bool) & ~fm["is_marker_escalate"].astype(bool)).sum()}
                assert (fm["escalated_restricted"].astype(bool).values == fm["escalated_unrestricted"].astype(bool).values).all()
                for tb in TBS:
                    tp = tprob(f"loao__corrected__{fo}__{tb}__seed{s}.parquet", fm["query_id"]) >= 0.5
                    parts[f"detected_by_{tb}_alone"] = tp.sum()
                    parts[f"detected_by_{tb}_alone_not_escalated"] = (tp & ~fm["escalated_restricted"].astype(bool).values).sum()
                for k, v in parts.items():
                    acc[k] = acc.get(k, 0) + int(v)
            mp.append({"seed": s, "folds": scope, "n_folds": len(folds), **acc,
                       "escalation_flags_equal_restricted_unrestricted": True})
    pd.DataFrame(mp).to_csv(T / "posthoc_missed_rows_profile_by_seed.csv", index=False)
    ch = pd.read_csv(T / "loao_changed_rows.csv")
    ch = ch[ch["tiebreaker"].isin(TBS)]
    ck = []
    for gate in GATES:
        for tb in TBS:
            for fold in FOLDS:
                g = ch[(ch["gate"] == gate) & (ch["tiebreaker"] == tb) & (ch["fold"] == fold)]
                ck.append({"gate": gate, "tiebreaker": tb, "fold": fold, **{k: int((g["kind"] == k).sum()) for k in KINDS}, "n_seeds": len(SEEDS)})
    pd.DataFrame(ck).to_csv(T / "changed_rows_by_kind_core_seeds.csv", index=False)
