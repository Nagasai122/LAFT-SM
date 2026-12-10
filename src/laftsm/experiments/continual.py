"""Replay-based continual learning."""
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

from laftsm.config import CSIC_CSV
from laftsm.continual import adaptation_manager as am
from laftsm.continual.memory_buffer import ReplayBuffer
from laftsm.continual.update_strategies import apply_strategy, CONTINUAL_BATCH as CONTINUAL_BATCH_SIZE, CONTINUAL_EPOCHS
from laftsm.continual.window_builder import build_default_stream, StreamWindow
from laftsm.data import loader, splits
from laftsm.data.loader import load_csic_sqli_subset
from laftsm.experiments.common import md5_file
from laftsm.models.fasttext_embedder import build_padding_mask, get_sequence_matrix
from laftsm.models.mlp_classifier import MLPClassifier, ModelWrapper
from laftsm.models.tokeniser import tokenize_sql
from laftsm.runtime import PATHS
from laftsm.training import driver, trainer
from laftsm.utils import set_seeds
import laftsm.continual.update_strategies as us

NEW = "Union-Based"
STRATEGIES = {"static": "static", "finetune": "finetune", "replay": "replay", "replay_mix": "replay_mixup",
              "drift_replay": "ood_replay", "drift_replay_mix": "ood_replay_mixup"}
CFG = {"device": "cpu", "CONTINUAL_EPOCHS": 5, "CONTINUAL_LR": 1e-4, "CONTINUAL_BATCH": 64, "CONTINUAL_GRAD_CLIP": 1.0,
       "MIXUP_ALPHA": 0.4, "OOD_RATE_THRESHOLD": 0.05, "ABST_RATE_THRESHOLD": 0.20, "BUFFER_CAPACITY": 2000}
# window: (benign source, benign, known, obfuscated known, new family, labelled malicious, labelled benign)
SCHEDULE = {"W1": ("corpus", 200, 100, 0, 0, 100, 20), "W2": ("corpus", 200, 100, 0, 0, 100, 20),
            "W3": ("corpus", 200, 100, 0, 0, 100, 20), "W4": ("corpus", 200, 50, 0, 50, 5, 10),
            "W5": ("corpus", 200, 50, 0, 120, 50, 20), "W6": ("corpus", 200, 0, 150, 0, 150, 20),
            "W7": ("csic", 200, 50, 0, 0, 50, 10), "W8": ("corpus", 200, 50, 0, 50, 100, 20)}
BUDGETS = [1, 5, 10, 20, 50, 100, 170]
qid = splits.qid


def token_id(q):
    return hashlib.md5("\x1f".join(tokenize_sql(q)).encode("utf-8")).hexdigest()


STR = ["static", "finetune", "replay", "replay_mix", "drift_replay", "drift_replay_mix"]


def run(argv: list[str]) -> None:
    """P17: continual-learning runs. Adaptation code as in the original runs, backbones trained here, per-query predictions only.
usage: p17_run.py --seed 42 [--out DIR]"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=[42, 123, 456])
    ap.add_argument("--out", default=str(PATHS.predictions_root / "P17"))
    a = ap.parse_args(argv)
    seed, out = a.seed, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    driver.setup("cpu")
    torch.set_num_threads(1)
    # backbone of the seed
    ck_dir, pr = driver.paths("P06", "attn", seed, "loao", "corrected", NEW)
    meta = json.loads((ck_dir / "meta.json").read_text("utf-8"))
    assert meta["cell_id"] == "attn" and meta["seed"] == seed and meta["fold"] == NEW
    assert md5_file(ck_dir / "model.pt") == meta["checkpoint_md5"]
    ft = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
    ck = trainer.load_checkpoint(str(ck_dir / "model.pt"), device="cpu")
    pooler, mlp = ck["pooler"].eval(), ck["mlp"].eval()
    # pools
    split = splits.load_split("corrected")
    idx = pd.read_parquet(PATHS.data / "labelling_corrected" / "corpus_index.parquet",
                          columns=["query_id", "obf_any_excluding_multi_space"]).drop_duplicates("query_id")
    obf = dict(zip(idx["query_id"], idx["obf_any_excluding_multi_space"].astype(bool)))
    te = split.test[["query", "label", "attack_family"]].copy()
    te["source"] = "corpus"
    te["obf"] = [obf[qid(q)] for q in te["query"]]
    cs = load_csic_sqli_subset(str(CSIC_CSV))
    cs = cs[cs["label"] == 0].drop_duplicates("query")[["query", "label", "attack_family"]].assign(source="csic", obf=False)
    cs["attack_family"] = "Benign"
    seen = set(split.train["query"]) | set(split.val["query"]) | set(te["query"])
    cs = cs[~cs["query"].isin(seen)]
    rng = np.random.default_rng(seed)
    def perm(d):
        return d.iloc[rng.permutation(len(d))].reset_index(drop=True)
    known = te[(te["label"] == 1) & (te["attack_family"] != NEW)]
    p_obf = perm(known[known["obf"]])
    w6 = p_obf.iloc[:150]
    pools = {"corpus": perm(te[te["label"] == 0]), "csic": perm(cs), "known": perm(known[~known["query"].isin(set(w6["query"]))]),
             "obf": w6, "new": perm(te[te["attack_family"] == NEW])}
    pos = dict.fromkeys(pools, 0)
    def take(k, n):
        d = pools[k].iloc[pos[k]:pos[k] + n]
        assert len(d) == n, (k, n, len(d))
        pos[k] += n
        return d
    windows = []
    for w, (src, nb, nk, no, nn, lm, lb) in SCHEDULE.items():
        d = pd.concat([take(src, nb), take("known", nk), take("obf", no), take("new", nn)], ignore_index=True)
        windows.append(StreamWindow(w, w, d, n_labeled_malicious=lm, n_labeled_benign=lb))
    wd = pd.concat([w.df.assign(window_id=w.window_id) for w in windows], ignore_index=True)
    assert wd["query"].is_unique and not set(wd["query"]) & (set(split.train["query"]) | set(split.val["query"]))
    reserve = {k: pools[k].iloc[pos[k]:] for k in ("corpus", "known", "new")}
    _cache = {}
    def probs(wrapper, queries, key):
        if key not in _cache:
            tk = [tokenize_sql(q) for q in queries]
            _cache[key] = (get_sequence_matrix(tk, ft), build_padding_mask(tk))
        return np.asarray(wrapper.predict_proba(*_cache[key]), dtype=np.float64)
    common = {"seed": seed, "backbone_cell": "attn", "checkpoint": PATHS.relative(ck_dir / "model.pt"),
              "checkpoint_md5": meta["checkpoint_md5"], "fasttext_weights_md5": meta["fasttext_weights_md5"]}
    labelled, updates = {}, []
    def write(d, name):
        tmp = out / (name + ".tmp")
        d.to_parquet(tmp, index=False)
        tmp.replace(out / name)
        print("wrote", name, len(d), md5_file(out / name), flush=True)
    for sid, code in STRATEGIES.items():
        rows, state = [], {"n": 0}

        def rec_eval(wrapper, ft_model, df, window_id="W?", strategy="", seed=0):
            assert ft_model is ft
            first = window_id == f"W{state['n'] + 1}"
            if first:
                state["n"] += 1
            p = probs(wrapper, df["query"].tolist(), window_id)
            rows.append(pd.DataFrame({"query_id": [qid(q) for q in df["query"]], "window_id": window_id, "evaluated_at": f"W{state['n']}",
                                      "phase": "before_update" if first else "after_update", "label": df["label"].values.astype(np.int8),
                                      "family": df["attack_family"].values, "source": df["source"].values, "prob": p}))
            y, b = df["label"].values, p >= 0.5
            return {"window_id": window_id, "strategy": strategy, "seed": seed, "dr": float(b[y == 1].mean()), "fpr": float(b[y == 0].mean())}

        def rec_apply(pooler_, mlp_, ft_, new_df, replay_buffer, strategy, **kw):
            b = replay_buffer.to_dataframe()
            before = {k: v.clone() for k, v in mlp_.state_dict().items()}
            r = apply_strategy(pooler_, mlp_, ft_, new_df=new_df, replay_buffer=replay_buffer, strategy=strategy, **kw)
            w = f"W{state['n']}"
            labelled.setdefault(w, set()).update(qid(q) for q in new_df["query"])
            updates.append({"strategy": sid, "seed": seed, "window_id": w, "n_labelled": len(new_df), "n_labelled_malicious": int(new_df["label"].sum()),
                            "n_labelled_new_family": int((new_df["attack_family"] == NEW).sum()), "trigger_rate": kw["ood_rate"],
                            "updated": any(not torch.equal(before[k], v) for k, v in r[1].state_dict().items()),
                            "buffer_rows": len(b), "buffer_benign_rows": int((b["label"] == 0).sum()),
                            "pooler_unchanged": all(torch.equal(x, y) for x, y in zip(pooler.state_dict().values(), r[0].state_dict().values()))})
            return r

        am.eval_window, am.apply_strategy = rec_eval, rec_apply
        set_seeds(seed)
        t0 = time.time()
        am.run_adaptation_loop(pooler, mlp, ft, windows, code, adapt_level="head", new_family=NEW, seed=seed, config=dict(CFG))
        d = pd.concat(rows, ignore_index=True)
        d["pred"] = (d["prob"] >= 0.5).astype(np.int8)
        write(d.assign(strategy=sid, **common), f"stream__{sid}__seed{seed}.parquet")
        print("done", sid, seed, f"{time.time() - t0:.1f}s", flush=True)
    wd["query_id"] = [qid(q) for q in wd["query"]]
    wd["token_id"] = [token_id(q) for q in wd["query"]]
    wd["labelled"] = [q in labelled[w] for q, w in zip(wd["query_id"], wd["window_id"])]
    write(wd.drop(columns="query").assign(seed=seed), f"windows__seed{seed}.parquet")
    write(pd.DataFrame(updates), f"updates__seed{seed}.parquet")
    # few-shot analysis
    lab_q = {q for w in ("W1", "W2", "W3") for q in labelled[w]}
    buf_df = wd[wd["query_id"].isin(lab_q)]
    pool = wd[(wd["attack_family"] == NEW) & wd["window_id"].isin(["W4", "W5"])]
    ev = pd.concat([reserve["new"], wd[(wd["attack_family"] == NEW) & (wd["window_id"] == "W8")][reserve["new"].columns],
                    reserve["known"], reserve["corpus"]], ignore_index=True)
    order = np.random.default_rng(seed).permutation(len(pool))
    rows = []
    for sid in ("static", "finetune", "replay", "replay_mix"):
        for k in ([0] if sid == "static" else BUDGETS):
            set_seeds(seed)
            po, ml = pooler, mlp
            if k:
                b = ReplayBuffer(capacity=2000, benign_frac=0.5, strategy="family_balanced")
                if sid != "finetune":
                    b.add_batch(buf_df, "W1-W3")
                po, ml = apply_strategy(pooler, mlp, ft, new_df=pool.iloc[order[:k]], replay_buffer=b, strategy=STRATEGIES[sid],
                                        adapt_level="head", config=dict(CFG), ood_rate=1.0, abstention_rate=1.0)
            # the frozen update skips fewer than four rows; `updated` records it
            changed = any(not torch.equal(x, y) for x, y in zip(mlp.state_dict().values(), ml.state_dict().values()))
            p = probs(ModelWrapper(po, ml, device="cpu"), ev["query"].tolist(), "fewshot")
            rows.append(pd.DataFrame({"query_id": [qid(q) for q in ev["query"]], "label": ev["label"].values.astype(np.int8),
                                      "family": ev["attack_family"].values, "prob": p, "strategy": sid, "budget": k, "updated": changed}))
    d = pd.concat(rows, ignore_index=True)
    d["pred"] = (d["prob"] >= 0.5).astype(np.int8)
    write(d.assign(**common), f"fewshot__seed{seed}.parquet")
    print("END", flush=True)
    return dict(locals())


def diagnostics(argv: list[str]) -> None:
    """Post-hoc diagnostics of P17: the continual-learning run, unchanged, with one behaviour of the update patched in memory.

lr0: learning rate and weight decay 0, so that an update moves only the running statistics of BatchNorm. bn_frozen:
the BatchNorm layer stays in evaluation mode during an update, so that only the weights move. Also a few-shot replay
update with no new-family row.
Arguments: --variant lr0|bn_frozen|as_coded --seed <k>"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["as_coded", "lr0", "bn_frozen"])
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(argv)
    out = PATHS.predictions_root / "P17diag" / a.variant
    if a.variant == "lr0":
        adam = us.Adam
        us.Adam = lambda params, lr, weight_decay: adam(params, lr=0.0, weight_decay=0.0)
    if a.variant == "bn_frozen":
        train = MLPClassifier.train

        def keep(self, mode=True):
            train(self, mode)
            for m in self.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
            return self
        MLPClassifier.train = keep
    g = {**globals(), **run(["--seed", str(a.seed), "--out", str(out)])}
    # replay update without a new-family row: the buffer of W1 to W3 and one of its own rows as the labelled row
    b = g["ReplayBuffer"](capacity=2000, benign_frac=0.5, strategy="family_balanced")
    b.add_batch(g["buf_df"], "W1-W3")
    g["set_seeds"](a.seed)
    one = g["buf_df"][g["buf_df"]["label"] == 1].iloc[:1]
    po, ml = us.apply_strategy(g["pooler"], g["mlp"], g["ft"], new_df=one, replay_buffer=b, strategy="replay", adapt_level="head", config=dict(g["CFG"]), ood_rate=1.0, abstention_rate=1.0)
    ev = g["ev"]
    d = pd.DataFrame({"query_id": [g["qid"](q) for q in ev["query"]], "label": ev["label"].values, "family": ev["attack_family"].values,
                      "prob": g["probs"](g["ModelWrapper"](po, ml, device="cpu"), ev["query"].tolist(), "fewshot"), "strategy": "replay", "budget": 0, "seed": a.seed})
    g["write"](d, f"fewshot_control__seed{a.seed}.parquet")
    if a.variant == "lr0":
        us.Adam = adam
    if a.variant == "bn_frozen":
        MLPClassifier.train = train


def tables() -> None:
    """P17 tables from preds/P17. Unrounded values; SD = sample SD of the three seed values."""
    P, T = PATHS.predictions_root / "P17", PATHS.stages_root / "P17" / "tables"
    SEEDS, NEW = [42, 123, 456], "Union-Based"
    WIN = [f"W{i}" for i in range(1, 9)]
    rows, forget = [], []
    def add(s, sid, quantity, window, hits, n):
        rows.append({"strategy": sid, "seed": s, "quantity": quantity, "window": window, "k": hits, "n": n, "value": hits / n})
    for s in SEEDS:
        w = pd.read_parquet(P / f"windows__seed{s}.parquet")
        order = {x: i for i, x in enumerate(WIN)}
        lab = w[w["labelled"]].groupby("token_id")["window_id"].agg(lambda x: min(order[i] for i in x)).to_dict()
        unseen = {q for q, t, x in zip(w["query_id"], w["token_id"], w["window_id"]) if lab.get(t, 99) >= order[x]}
        for sid in STR:
            d = pd.read_parquet(P / f"stream__{sid}__seed{s}.parquet")
            b = d[d["phase"] == "before_update"]
            for x in WIN:
                g = b[b["window_id"] == x]
                m, n = g[g["label"] == 1], g[g["label"] == 0]
                add(s, sid, "DR", x, int(m["pred"].sum()), len(m))
                add(s, sid, "FPR", x, int(n["pred"].sum()), len(n))
                u = m[m["family"] == NEW]
                if len(u):
                    add(s, sid, "DR_union", x, int(u["pred"].sum()), len(u))
                    v = u[u["query_id"].isin(unseen)]
                    add(s, sid, "DR_union_unseen_tokens", x, int(v["pred"].sum()), len(v))
            r = d[(d["phase"] == "after_update") & (d["evaluated_at"] == "W8")] if sid != "static" else b[b["window_id"] != "W8"]
            for x in WIN[:-1]:
                f = b[(b["window_id"] == x) & (b["label"] == 1)]["pred"].mean()
                l8 = r[(r["window_id"] == x) & (r["label"] == 1)]["pred"].mean()
                fb, lb = (q[(q["window_id"] == x) & (q["label"] == 0)]["pred"].mean() for q in (b, r))
                forget.append({"strategy": sid, "seed": s, "window": x, "first_dr": f, "dr_after_w8": l8, "forgetting": f - l8,
                               "first_fpr": fb, "fpr_after_w8": lb})
    bw, fg = pd.DataFrame(rows), pd.DataFrame(forget)
    seed = [bw.assign(quantity=bw["quantity"] + "." + bw["window"])[["strategy", "seed", "quantity", "value", "k", "n"]]]
    for q in ("DR", "FPR"):
        seed.append(bw[bw["quantity"] == q].groupby(["strategy", "seed"])["value"].mean().reset_index().assign(quantity=q + ".mean_of_windows"))
    seed.append(fg.groupby(["strategy", "seed"])["forgetting"].mean().rename("value").reset_index().assign(quantity="forgetting.W8"))
    by_seed = pd.concat(seed, ignore_index=True)
    def summary(d, keys):
        g = d.groupby(keys, sort=False)
        r = g["value"].agg(mean="mean", sd="std", n_seeds="count").reset_index()
        for s in SEEDS:
            r = r.merge(d[d["seed"] == s][keys + ["value"]].rename(columns={"value": f"seed{s}"}), on=keys, how="left")
        return r
    fs = []
    for s in SEEDS:
        d = pd.read_parquet(P / f"fewshot__seed{s}.parquet")
        for (sid, k), g in d.groupby(["strategy", "budget"]):
            for q, m in (("DR_union", g["family"] == NEW), ("DR_known", (g["label"] == 1) & (g["family"] != NEW)), ("FPR", g["label"] == 0)):
                fs.append({"strategy": sid, "budget": k, "seed": s, "quantity": q, "k": int(g[m]["pred"].sum()), "n": int(m.sum()),
                           "value": float(g[m]["pred"].mean()), "updated": bool(g["updated"].iloc[0])})
    fs = pd.DataFrame(fs)
    fgw = fg.rename(columns={"forgetting": "value"})
    for name, d in {"by_window_seed": bw, "by_seed": by_seed, "core_seeds": summary(by_seed, ["strategy", "quantity"]),
                    "forgetting_by_window_seed": fg, "forgetting_core_seeds": summary(fgw, ["strategy", "window"]),
                    "fewshot_by_seed": fs, "fewshot_core_seeds": summary(fs, ["strategy", "budget", "quantity"]),
                    "updates": pd.concat([pd.read_parquet(P / f"updates__seed{s}.parquet") for s in SEEDS])}.items():
        d.to_csv(T / f"{name}.csv", index=False)
        print(name, len(d))


def diagnostic_tables() -> None:
    """Post-hoc, descriptive tables of P17: BatchNorm diagnostics, retention beside the static model, token-level overlap, distinct token sequences at window W7."""
    T, SEEDS, NEW = PATHS.stages_root / "P17" / "tables", [42, 123, 456], "Union-Based"
    rows = []
    for v in ("as_coded", "lr0", "bn_frozen"):
        P = PATHS.predictions_root / "P17diag" / v
        for s in SEEDS:
            for a in STR:
                d = pd.read_parquet(P / f"stream__{a}__seed{s}.parquet")
                b = d[d["phase"] == "before_update"]
                sel = {"FPR.W7": b[(b["window_id"] == "W7") & (b["label"] == 0)], "DR.W8": b[(b["window_id"] == "W8") & (b["label"] == 1)],
                       "FPR.W8": b[(b["window_id"] == "W8") & (b["label"] == 0)], "DR_union.W4": b[(b["window_id"] == "W4") & (b["family"] == NEW)],
                       "DR_union.W8": b[(b["window_id"] == "W8") & (b["family"] == NEW)]}
                r8 = d[(d["phase"] == "after_update") & (d["evaluated_at"] == "W8") & (d["label"] == 1)] if a != "static" else b[(b["window_id"] != "W8") & (b["label"] == 1)]
                f1 = b[(b["label"] == 1) & (b["window_id"] != "W8")].groupby("window_id")["prob"].agg(lambda p: (p >= .5).mean())
                rows.append({"variant": v, "strategy": a, "quantity": "forgetting.W8", "seed": s, "value": float((f1 - r8.groupby("window_id")["prob"].agg(lambda p: (p >= .5).mean())).mean())})
                sel["DR_union.W5"] = b[(b["window_id"] == "W5") & (b["family"] == NEW)]
                rows += [{"variant": v, "strategy": a, "quantity": q, "seed": s, "k": int((g["prob"] >= .5).sum()), "n": len(g), "value": float((g["prob"] >= .5).mean())} for q, g in sel.items()]
            f = pd.read_parquet(P / f"fewshot__seed{s}.parquet")
            c = pd.read_parquet(P / f"fewshot_control__seed{s}.parquet")
            for a, k in (("static", 0), ("finetune", 5), ("replay", 1), ("replay", 5)):
                g = f[(f["strategy"] == a) & (f["budget"] == k) & (f["family"] == NEW)]
                rows.append({"variant": v, "strategy": a, "quantity": f"fewshot_DR_union.k{k}", "seed": s, "k": int((g["prob"] >= .5).sum()), "n": len(g), "value": float((g["prob"] >= .5).mean())})
            g = c[c["family"] == NEW]
            rows.append({"variant": v, "strategy": "replay", "quantity": "fewshot_DR_union.no_new_family_row", "seed": s, "k": int((g["prob"] >= .5).sum()), "n": len(g), "value": float((g["prob"] >= .5).mean())})
    r = pd.DataFrame(rows)
    r.to_csv(T / "batchnorm_diagnostics_by_seed.csv", index=False)
    r.groupby(["variant", "strategy", "quantity"], sort=False)["value"].agg(mean="mean", sd="std").reset_index().to_csv(T / "batchnorm_diagnostics_core_seeds.csv", index=False)
    fg = pd.read_csv(T / "forgetting_by_window_seed.csv")
    st = fg[fg["strategy"] == "static"].set_index(["seed", "window"])["first_dr"]
    fg["static_dr"] = [st[k] for k in zip(fg["seed"], fg["window"])]
    lab = pd.concat([pd.read_parquet(PATHS.predictions_root / "P17" / f"windows__seed{s}.parquet") for s in SEEDS])
    share = lab[lab["label"] == 1].groupby("window_id")["labelled"].mean()
    g = fg.groupby(["strategy", "window"], sort=False)[["first_dr", "dr_after_w8", "static_dr"]].mean().reset_index()
    g["share_of_malicious_rows_labelled"] = g["window"].map(share)
    g.to_csv(T / "retention_beside_static.csv", index=False)
    tok = lambda q: hashlib.md5("\x1f".join(tokenize_sql(q)).encode("utf-8")).hexdigest()
    tr = loader.make_loao_splits(splits.load_split("corrected"), NEW)[0]
    tt = {tok(q) for q in tr["query"]}
    ov = []
    for s in SEEDS:
        w = pd.read_parquet(PATHS.predictions_root / "P17" / f"windows__seed{s}.parquet")
        w["seen"] = w["token_id"].isin(tt)
        for n, m in (("corpus benign", (w["label"] == 0) & (w["source"] == "corpus")), ("known-family malicious", (w["label"] == 1) & (w["attack_family"] != NEW)),
                     ("Union-Based", w["attack_family"] == NEW), ("CSIC benign (W7)", w["source"] == "csic")):
            ov.append({"seed": s, "rows": n, "n": int(m.sum()), "token_sequence_in_backbone_training": int(w[m]["seen"].sum()), "distinct_token_sequences": int(w[m]["token_id"].nunique())})
        z = w[w["source"] == "csic"].set_index("query_id")["token_id"]
        for a in STR:
            d = pd.read_parquet(PATHS.predictions_root / "P17" / f"stream__{a}__seed{s}.parquet")
            h = d[(d["phase"] == "before_update") & (d["source"] == "csic") & (d["pred"] == 1)]
            ov.append({"seed": s, "rows": f"W7 false positives, {a}", "n": len(h), "distinct_token_sequences": int(z[h["query_id"]].nunique())})
    pd.DataFrame(ov).to_csv(T / "token_overlap.csv", index=False)
    ov1, f1 = [], loader.make_loao_splits(splits.load_split("original"), NEW)
    for s in SEEDS:
        q = pd.concat([x.df for x in build_default_stream(seed=s)])["query"]
        ov1.append({"seed": s, "stream_rows": len(q), "in_backbone_training_rows": int(q.isin(set(f1[0]["query"])).sum()), "in_backbone_validation_rows": int(q.isin(set(f1[1]["query"])).sum())})
    pd.DataFrame(ov1).to_csv(T / "v1_stream_overlap.csv", index=False)
    up = pd.read_csv(T / "updates.csv")
    up["train_rows"] = up["n_labelled"] + up["strategy"].str.contains("replay") * up["buffer_rows"].clip(upper=500)
    up["steps"] = [0 if not u else CONTINUAL_EPOCHS * max(1, m // CONTINUAL_BATCH_SIZE) for u, m in zip(up["updated"], up["train_rows"])]
    up.groupby(["strategy", "seed"], sort=False)["steps"].sum().reset_index().to_csv(T / "optimiser_steps.csv", index=False)
    print(pd.DataFrame(ov1).to_string())
    print(up.groupby(["strategy", "seed"], sort=False)["steps"].sum().unstack())
    print(r.pivot_table(index=["quantity", "strategy"], columns=["variant", "seed"], values="value").to_string(float_format="%.3f"))
    print(g.pivot_table(index="window", columns="strategy", values=["first_dr", "dr_after_w8"]).to_string(float_format="%.3f"))
    print(pd.DataFrame(ov).to_string())
