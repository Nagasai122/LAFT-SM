"""Residual Context Fusion on CSIC 2010."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import FastText
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier as SkMLP
from sklearn.preprocessing import StandardScaler

from laftsm import runtime
from laftsm.config import CSIC_CSV, GRAD_CLIP, WEIGHT_DECAY
from laftsm.data import splits
from laftsm.data.csic import FEATURE_NAMES as CONTEXT_FEATURE_NAMES, load_csic_with_context, make_zero_context
from laftsm.experiments.common import md5_file
from laftsm.gate.ood import extract_features, MahalanobisEstimator
from laftsm.models.dual_branch import ResidualContextModel
from laftsm.models.fasttext_embedder import build_padding_mask, get_sequence_matrix
from laftsm.models.marker_features import extract_marker_features, FEATURE_NAMES
from laftsm.models.mlp_classifier import ModelWrapper
from laftsm.models.tokeniser import tokenize_sql
from laftsm.runtime import PATHS
from laftsm.training import driver, trainer
from laftsm.training.trainer_dual import train_attention_fine_tune, train_dual
from laftsm.utils import set_seeds
import laftsm.config as cfg

CORE = [42, 123, 456]


def state(m):
    return {k: v.detach().cpu().clone() for k, v in {**{"p." + k: v for k, v in m.pooler.state_dict().items()},
                                                    **{"m." + k: v for k, v in m.v1_mlp.state_dict().items()}}.items()}


def same(s, t):
    return s.keys() == t.keys() and all(torch.equal(s[k], t[k]) for k in s)


KEY = ["scheme", "backbone", "model", "threshold_rule"]


def youden(y, p):
    f, t, th = roc_curve(y, p)
    return float(th[np.argmax(t - f)])


def rates(y, b):
    return {"detected": int(b[y == 1].sum()), "n_sqli": int((y == 1).sum()), "false_positives": int(b[y == 0].sum()), "n_benign": int((y == 0).sum()),
            "dr": float(b[y == 1].mean()), "fpr": float(b[y == 0].mean())}


Q = ["dr", "fpr", "auc_pr", "auc_roc"]
C = ["detected", "n_sqli", "false_positives", "n_benign"]


def core(d, key, qs):
    g = d.groupby(key, sort=False)[qs].agg(["mean", "std"])
    g.columns = [f"{a}_{'sd' if b == 'std' else 'mean'}" for a, b in g.columns]
    return g.reset_index()


STRINGS = ("'OR'a='a", "AND+1=1")


def run(argv: list[str]) -> None:
    """P16cf: context fusion on CSIC 2010 with the backbones trained here. Per-query predictions only.
usage: p16cf_run.py --seed 42 --cell attn --scheme rows [--folds 0,1] [--out DIR] [--device cuda]"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cell", required=True, choices=["attn", "attn_m_aug"])
    ap.add_argument("--scheme", required=True, choices=["rows", "input-disjoint"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default=str(PATHS.predictions_root / "P16cf"))
    ap.add_argument("--models", default=str(PATHS.models_root / "P16cf"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    assert a.seed in CORE
    seed, dev, out = a.seed, a.device, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    driver.setup(dev)
    ck_dir, pr = driver.paths("P06", a.cell, seed, "holdout", "corrected", "holdout")
    ck_file = ck_dir / "model.pt"
    meta = json.loads((ck_dir / "meta.json").read_text("utf-8"))
    assert meta["cell_id"] == a.cell and meta["seed"] == seed and md5_file(ck_file) == meta["checkpoint_md5"] and not meta["marker_feature_mask"]
    ft = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
    base = trainer.load_checkpoint(str(ck_file), device=dev)
    wrapper = ModelWrapper(base["pooler"].eval(), base["mlp"].eval(), device=dev)
    um = wrapper.uses_markers
    def embed(q):
        tk = [tokenize_sql(x) for x in q]
        return get_sequence_matrix(tk, ft).astype(np.float32), build_padding_mask(tk), (extract_marker_features(q) if um else None)
    csic, ctx = load_csic_with_context(CSIC_CSV)
    q = csic["query"].astype(str).tolist()
    y = csic["label"].values.astype(int)
    iid = np.array([hashlib.md5(x.encode("utf-8") + c.tobytes()).hexdigest() for x, c in zip(q, ctx)])
    X, M, K = embed(q)
    p0 = np.asarray(wrapper.predict_proba(X, M, markers_np=K), dtype=np.float64)
    split = splits.load_split("corrected")
    Xc, Mc, Kc = embed(split.test["query"].tolist())
    ids = pd.DataFrame({"row": np.arange(len(y)), "input_id": iid, "text_md5": [hashlib.md5(x.encode("utf-8")).hexdigest() for x in q], "label": y.astype(np.int8)})
    common = {"backbone_cell": a.cell, "scheme": a.scheme, "seed": seed, "backbone_checkpoint_md5": meta["checkpoint_md5"]}
    def write(d, name):
        tmp = out / (name + ".tmp")
        d.to_parquet(tmp, index=False)
        tmp.replace(out / name)
        print("wrote", name, len(d), md5_file(out / name), flush=True)
    # domain gate on z and h1 (attn only; needs no fold)
    if a.cell == "attn" and a.scheme == "rows":
        parts = {}
        for nm, qq in (("train", split.train["query"].tolist()), ("val", split.val["query"].tolist()), ("csic", None)):
            x, m = (X, M) if qq is None else embed(qq)[:2]
            f = extract_features(wrapper, x, m)
            parts[nm] = np.concatenate([f["z"], f["h1"]], axis=1)
        est = MahalanobisEstimator(reg=1e-4).fit(parts["train"], split.train["label"].values.astype(int))
        write(pd.concat([pd.DataFrame({"part": n, "row": np.arange(len(parts[n])), "mahal_zh1": est.score(parts[n]).astype(np.float64)}) for n in ("val", "csic")],
                        ignore_index=True).assign(**common), f"gate__{a.cell}__seed{seed}.parquet")
    if a.scheme == "rows":
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y))
    else:
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, iid))
    def sub(i):
        return {"X": X[i], "mask": M[i], "ctx": ctx[i], "y": y[i], "markers": None if K is None else K[i]}
    for f in [int(x) for x in a.folds.split(",")]:
        stem = f"{a.scheme}__{a.cell}__seed{seed}__fold{f}"
        if (out / f"cv__{stem}.parquet").exists():
            print("exists", stem)
            continue
        t0 = time.time()
        trv, te = folds[f]
        fs = seed * 100 + f
        if a.scheme == "rows":
            np.random.seed(seed + f)
            n_val = max(1, int(0.15 * len(trv)))
            p = np.random.permutation(len(trv))
            va, tr = trv[p[:n_val]], trv[p[n_val:]]
        else:
            i, j = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed + f).split(trv, groups=iid[trv]))
            tr, va = trv[i], trv[j]
            assert not set(iid[tr]) & set(iid[te]) and not set(iid[va]) & set(iid[te]) and not set(iid[tr]) & set(iid[va])
        ev = np.r_[te, va]
        P = {"unadapted": p0[ev]}
        sc = StandardScaler().fit(ctx[tr])
        lr = LogisticRegression(C=1.0, max_iter=500, random_state=fs, class_weight="balanced").fit(sc.transform(ctx[tr]), y[tr])
        ml = SkMLP(hidden_layer_sizes=(64,), activation="relu", max_iter=400, random_state=fs, early_stopping=True, n_iter_no_change=10).fit(sc.transform(ctx[tr]), y[tr])
        P["cf_lr"], P["cf_mlp"] = (m.predict_proba(sc.transform(ctx[ev]))[:, 1] for m in (lr, ml))
        d_tr, d_va, d_ev = sub(tr), sub(va), sub(ev)
        md = Path(a.models) / a.cell / a.scheme / f"seed{seed}" / f"fold{f}"
        cfg = {"SEED": fs, "device": dev, "LR": 3e-4, "WEIGHT_DECAY": WEIGHT_DECAY, "BATCH_SIZE": 128, "MAX_EPOCHS": 60, "PATIENCE": 8, "LR_PATIENCE": 4,
               "GRAD_CLIP": GRAD_CLIP, "POS_WEIGHT": float((y[tr] == 0).sum()) / max((y[tr] == 1).sum(), 1)}
        set_seeds(fs)
        net = ResidualContextModel.from_checkpoint(ck_file, device=dev)
        s0 = state(net)
        r1 = train_dual(net, d_tr, d_va, cfg, md / "cf_frozen")
        net.load_v2_checkpoint(md / "cf_frozen" / "best_v2_checkpoint.pt")
        P["cf_frozen"] = net.predict_proba(d_ev["X"], d_ev["mask"], d_ev["ctx"], markers_np=d_ev["markers"])[0]
        ok1 = same(s0, state(net))
        fb = net.predict_proba(Xc, Mc, make_zero_context(len(Xc)), markers_np=Kc)[0]
        if a.scheme == "rows":
            rng = np.random.default_rng(fs)
            b0 = average_precision_score(y[va], net.predict_proba(d_va["X"], d_va["mask"], d_va["ctx"], markers_np=d_va["markers"])[0])
            imp = []
            for j, nm in enumerate(CONTEXT_FEATURE_NAMES):
                for rep in range(5):
                    c = d_va["ctx"].copy()
                    c[:, j] = rng.permutation(c[:, j])
                    imp.append({"feature": nm, "repeat": rep, "auc_pr_unpermuted": b0, "auc_pr_permuted": average_precision_score(
                        y[va], net.predict_proba(d_va["X"], d_va["mask"], c, markers_np=d_va["markers"])[0])})
            write(pd.DataFrame(imp).assign(fold=f, **common), f"importance__{stem}.parquet")
        r2 = train_attention_fine_tune(net, d_tr, d_va, device=dev, seed=fs, save_dir=md / "cf_tuned")
        s = torch.load(md / "cf_tuned" / "best_e_checkpoint.pt", map_location="cpu")
        net.context_enc.load_state_dict(s["context_enc_state"])
        net.correction.load_state_dict(s["correction_state"])
        net.pooler.load_state_dict(s["pooler_state"])
        P["cf_tuned"] = net.predict_proba(d_ev["X"], d_ev["mask"], d_ev["ctx"], markers_np=d_ev["markers"])[0]
        ok2 = same(s0, state(net))
        assert ok1 and ok2, "backbone weights changed"
        d = ids.iloc[ev].assign(split=["test"] * len(te) + ["val"] * len(va), fold=f, **common)
        for k, v in P.items():
            d["prob_" + k] = np.asarray(v, dtype=np.float64)
        (md / "meta.json").write_text(json.dumps({**common, "stage": "P16cf", "fold": f, "generator_seed": fs, "config": cfg, "rows": [len(tr), len(va), len(te)],
            "train_rows_md5": hashlib.md5(np.sort(tr).tobytes()).hexdigest(), "backbone_unchanged": {"cf_frozen": ok1, "cf_tuned": ok2},
            "best_epoch": {"cf_frozen": r1["best_epoch"], "cf_tuned": r2["best_epoch"]}, "fasttext_file": meta["fasttext_file"],
            "checkpoint_md5": {"cf_frozen": md5_file(md / "cf_frozen" / "best_v2_checkpoint.pt"), "cf_tuned": md5_file(md / "cf_tuned" / "best_e_checkpoint.pt")},
            "git_head": driver.git_head(), "seconds": time.time() - t0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime": runtime.environment_metadata(dev)}, indent=1, default=str), encoding="utf-8")
        write(pd.DataFrame({"query_id": [splits.qid(x) for x in split.test["query"]], "label": split.test["label"].values.astype(np.int8),
                            "prob": np.asarray(fb, dtype=np.float64)}).assign(fold=f, **common), f"fallback__{stem}.parquet")
        write(d, f"cv__{stem}.parquet")
        print("done", stem, f"{time.time() - t0:.1f}s", flush=True)
    print("END", flush=True)


def tables() -> None:
    """P16cf tables from preds/P16cf. Unrounded; folds are averaged within a seed, SD is over the three seed means."""
    P, T = PATHS.predictions_root / "P16cf", PATHS.stages_root / "P16cf" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    SEEDS, MODELS = [42, 123, 456], ["unadapted", "cf_lr", "cf_mlp", "cf_frozen", "cf_tuned"]
    rows, two, imp = [], [], []
    for s in SEEDS:
        gate = pd.read_parquet(P / f"gate__attn__seed{s}.parquet")
        gv, gc = (gate[gate["part"] == x].sort_values("row")["mahal_zh1"].values for x in ("val", "csic"))
        for sch in ("rows", "input-disjoint"):
            for bb in ("attn", "attn_m_aug"):
                for f in range(5):
                    d = pd.read_parquet(P / f"cv__{sch}__{bb}__seed{s}__fold{f}.parquet")
                    va, te = d[d["split"] == "val"], d[d["split"] == "test"]
                    if sch == "input-disjoint":
                        va, te = va.drop_duplicates("input_id"), te.drop_duplicates("input_id")
                    y = te["label"].values
                    for m in MODELS:
                        p = te["prob_" + m].values
                        t = youden(va["label"].values, va["prob_" + m].values)
                        for rule, th in (("youden_validation", t), ("0.5", 0.5)):
                            rows.append({"scheme": sch, "backbone": bb, "model": m, "threshold_rule": rule, "seed": s, "fold": f, "threshold": th, **rates(y, p >= th),
                                         "auc_pr": float(average_precision_score(y, p)), "auc_roc": float(roc_auc_score(y, p))})
                        if m == "cf_frozen" and bb == "attn":
                            for c in (0.95, 0.99):
                                acc = gc[te["row"].values] >= float(np.percentile(gv, (1 - c) * 100))
                                r = {"scheme": sch, "coverage": c, "seed": s, "fold": f, **rates(y, acc & (p >= t)), "accepted_sqli": int(acc[y == 1].sum()),
                                     "accepted_benign": int(acc[y == 0].sum()), "false_positives_without_gate": int((p >= t)[y == 0].sum())}
                                two.append(r)
                    if sch == "rows":
                        imp.append(pd.read_parquet(P / f"importance__{sch}__{bb}__seed{s}__fold{f}.parquet"))
    r = pd.DataFrame(rows)
    r.to_csv(T / "cv_by_fold.csv", index=False)
    by = r.groupby(KEY + ["seed"], sort=False).agg({**{q: "mean" for q in Q}, **{c: "sum" for c in C}}).reset_index()
    # two input-disjoint folds hold one distinct benign input each, so rates over all rows of a seed stand beside the fold means
    by["dr_pooled"], by["fpr_pooled"] = by["detected"] / by["n_sqli"], by["false_positives"] / by["n_benign"]
    by.to_csv(T / "cv_by_seed.csv", index=False)
    core(by, KEY, Q + ["dr_pooled", "fpr_pooled"]).to_csv(T / "cv_core_seeds.csv", index=False)
    t = pd.DataFrame(two)
    t.to_csv(T / "two_stage_by_fold.csv", index=False)
    g = t.groupby(["scheme", "coverage", "seed"], sort=False)[C + ["accepted_sqli", "accepted_benign", "false_positives_without_gate"]].sum().reset_index()
    g["accepted_share"] = (g["accepted_sqli"] + g["accepted_benign"]) / (g["n_sqli"] + g["n_benign"])
    g["accepted_sqli_share"], g["accepted_benign_share"] = g["accepted_sqli"] / g["n_sqli"], g["accepted_benign"] / g["n_benign"]
    g["dr"], g["fpr"], g["fpr_without_gate"] = g["detected"] / g["n_sqli"], g["false_positives"] / g["n_benign"], g["false_positives_without_gate"] / g["n_benign"]
    g["fpr_accepted"] = g["false_positives"] / g["accepted_benign"].where(g["accepted_benign"] > 0)
    g.to_csv(T / "two_stage_by_seed.csv", index=False)
    core(g, ["scheme", "coverage"], ["accepted_share", "accepted_sqli_share", "accepted_benign_share", "dr", "fpr", "fpr_without_gate", "fpr_accepted"]).to_csv(T / "two_stage_core_seeds.csv", index=False)
    i = pd.concat(imp)
    i["value"] = i["auc_pr_unpermuted"] - i["auc_pr_permuted"]
    b = i.groupby(["backbone_cell", "feature", "seed"], sort=False)["value"].mean().reset_index()
    b.to_csv(T / "importance_by_seed.csv", index=False)
    core(b, ["backbone_cell", "feature"], ["value"]).sort_values(["backbone_cell", "value_mean"], ascending=[True, False]).to_csv(T / "importance_core_seeds.csv", index=False)
    # composition of the false positives of the rows scheme at the validation threshold
    comp = []
    for s in SEEDS:
        for bb in ("attn", "attn_m_aug"):
            for m in ("unadapted", "cf_frozen", "cf_tuned"):
                x = []
                for f in range(5):
                    d = pd.read_parquet(P / f"cv__rows__{bb}__seed{s}__fold{f}.parquet")
                    th = r[(r["scheme"] == "rows") & (r["backbone"] == bb) & (r["model"] == m) & (r["threshold_rule"] == "youden_validation") & (r["seed"] == s) & (r["fold"] == f)]["threshold"].iloc[0]
                    d = d[(d["split"] == "test") & (d["label"] == 0)]
                    x.append(d[d["prob_" + m] >= th])
                x = pd.concat(x)
                comp.append({"backbone": bb, "model": m, "seed": s, "false_positives": len(x), "distinct_inputs": x["input_id"].nunique(), "distinct_payloads": x["text_md5"].nunique(),
                             "rows_of_largest_payload": int(x["text_md5"].value_counts().iloc[0]) if len(x) else 0})
    pd.DataFrame(comp).to_csv(T / "false_positive_composition.csv", index=False)
    print("tables written", len(r), len(t), len(i))


def extra_tables() -> None:
    """Additional tables of P16cf (post hoc, descriptive): overlap of markers and label, payloads shared between training
and test, rates on unseen payloads, payloads of the LAFT-SM false positives, gate acceptance by payload, and the stored
v1 and v2 values beside the present ones. No training. Values are not rounded."""
    P, T = PATHS.predictions_root / "P16cf", PATHS.stages_root / "P16cf" / "tables"
    SEEDS, MODELS = (42, 123, 456), ("unadapted", "cf_lr", "cf_mlp", "cf_frozen", "cf_tuned")
    d, _ = load_csic_with_context(cfg.CSIC_CSV)
    q, y = d["query"].tolist(), d["label"].values
    m = extract_marker_features(q) > 0
    rows = [{"rule": n, "sqli_fired": int(m[y == 1, i].sum()), "benign_fired": int(m[y == 0, i].sum())} for i, n in enumerate(FEATURE_NAMES)]
    two = m[:, FEATURE_NAMES.index("quote_break")] | m[:, FEATURE_NAMES.index("tautology_pattern")]
    rows.append({"rule": "quote_break or tautology_pattern", "sqli_fired": int(two[y == 1].sum()), "benign_fired": int(two[y == 0].sum())})
    r = pd.DataFrame(rows).assign(n_sqli=int((y == 1).sum()), n_benign=int((y == 0).sum()))
    r["dr"], r["fpr"] = r["sqli_fired"] / r["n_sqli"], r["benign_fired"] / r["n_benign"]
    r.to_csv(T / "marker_label_overlap.csv", index=False)
    th = pd.read_csv(T / "cv_by_fold.csv", dtype={"threshold_rule": str})
    th = th[th["threshold_rule"] == "youden_validation"].set_index(["scheme", "backbone", "model", "seed", "fold"])["threshold"]
    inj = np.array([any(k in x for k in STRINGS) for x in q])
    ov, un, st = [], [], [{"requests": "all SQLi requests", "seed": "", "n": int((y == 1).sum()), **{k: sum(k in x for x, l in zip(q, y) if l) for k in STRINGS}, "either": int(inj[y == 1].sum())}]
    for sch in ("rows", "input-disjoint"):
        for bb in ("attn", "attn_m_aug"):
            for s in SEEDS:
                f5 = [pd.read_parquet(P / f"cv__{sch}__{bb}__seed{s}__fold{f}.parquet") for f in range(5)]
                full = pd.concat([x[x["split"] == "test"] for x in f5])[["row", "text_md5", "input_id", "label"]]
                te_all = []
                for f, x in enumerate(f5):
                    te, va = x[x["split"] == "test"], x[x["split"] == "val"]
                    tr = full[~full["row"].isin(set(te["row"]) | set(va["row"]))]
                    te = te.drop_duplicates("input_id") if sch == "input-disjoint" else te
                    te = te.assign(in_train=te["text_md5"].isin(set(tr["text_md5"])), in_val=te["text_md5"].isin(set(va["text_md5"])), fold=f)
                    for k in MODELS:
                        te["b_" + k] = te["prob_" + k].values >= th[sch, bb, k, s, f]
                    te_all.append(te)
                te = pd.concat(te_all)
                if bb == "attn":
                    for lab, n in ((1, "sqli"), (0, "benign")):
                        g = te[te["label"] == lab]
                        ov.append({"scheme": sch, "seed": s, "label": n, "test_inputs": len(g), "payload_in_training": int(g["in_train"].sum()), "distinct_payloads": g["text_md5"].nunique()})
                if sch == "input-disjoint":
                    new = ~(te["in_train"] | te["in_val"])
                    if bb == "attn":
                        g = te[new & (te["label"] == 1)]["row"].tolist()
                        st.append({"requests": "distinct SQLi inputs with an unseen payload", "seed": s, "n": len(g), **{k: sum(k in q[i] for i in g) for k in STRINGS}, "either": int(inj[g].sum())})
                    for k in MODELS:
                        for nm, sel in (("payload unseen", new), ("payload seen", ~new)):
                            a, b = te[sel & (te["label"] == 1)]["b_" + k], te[sel & (te["label"] == 0)]["b_" + k]
                            un.append({"backbone": bb, "model": k, "stratum": nm, "seed": s, "detected": int(a.sum()), "n_sqli": len(a), "false_positives": int(b.sum()), "n_benign": len(b), "dr": a.mean(), "fpr": b.mean()})
    pd.DataFrame(ov).to_csv(T / "payload_overlap.csv", index=False)
    pd.DataFrame(st).to_csv(T / "injected_strings.csv", index=False)
    u = pd.DataFrame(un)
    u.to_csv(T / "unseen_payload_by_seed.csv", index=False)
    g = u.groupby(["backbone", "model", "stratum"], sort=False)[["dr", "fpr"]].agg(["mean", "std"])
    g.columns = [f"{a}_{'sd' if b == 'std' else 'mean'}" for a, b in g.columns]
    g.reset_index().to_csv(T / "unseen_payload_core_seeds.csv", index=False)
    fp = []
    for s in SEEDS:
        x = pd.concat([pd.read_parquet(P / f"cv__rows__attn_m_aug__seed{s}__fold{f}.parquet").query("split == 'test' and label == 0").assign(t=th["rows", "attn_m_aug", "unadapted", s, f]) for f in range(5)])
        x = x[x["prob_unadapted"] >= x["t"]]
        c = pd.Series([q[i] for i in x["row"]]).value_counts()
        fp += [{"seed": s, "payload": k, "rows": int(v)} for k, v in c.items()]
    pd.DataFrame(fp).to_csv(T / "laftsm_false_positive_payloads.csv", index=False)
    empty = np.array([len(x) == 0 for x in q])
    ga = []
    for s in SEEDS:
        z = pd.read_parquet(P / f"gate__attn__seed{s}.parquet")
        v, c = z[z["part"] == "val"]["mahal_zh1"].values, z[z["part"] == "csic"].sort_values("row")["mahal_zh1"].values
        for cov in (0.95, 0.99):
            acc = c >= np.percentile(v, 100 * (1 - cov))
            for nm, sel in (("benign, empty payload", empty & (y == 0)), ("benign, payload present", ~empty & (y == 0)), ("sqli", y == 1)):
                ga.append({"seed": s, "coverage": cov, "requests": nm, "accepted": int(acc[sel].sum()), "n": int(sel.sum()), "share": acc[sel].mean()})
    pd.DataFrame(ga).to_csv(T / "gate_acceptance_by_payload.csv", index=False)
    for f in ("marker_label_overlap", "injected_strings", "payload_overlap", "unseen_payload_core_seeds", "laftsm_false_positive_payloads", "gate_acceptance_by_payload"):
        print(f, "\n", pd.read_csv(T / f"{f}.csv").round(4).to_string(), "\n")
