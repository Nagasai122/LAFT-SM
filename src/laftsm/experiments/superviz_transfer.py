"""Transfer to Superviz25-SQL; leave-one-technique-out and leave-one-tamper-out."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from laftsm.data import splits, superviz as superviz_data
from laftsm.evaluation.scoring import threshold_1pct
from laftsm.evaluation.statistics import clopper_pearson
from laftsm.experiments.common import md5_file
from laftsm.models.marker_features import extract_marker_features, FEATURE_NAMES
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver, head_finetune
from laftsm.utils import set_seeds

F = PATHS.raw / "superviz25" / "dataset.csv"
T = PATHS.stages_root / "P12" / "tables"
SEED = 42
CAPS = {"b": (10_000, 3_000), "c": (5_000, 3_000)}
TECH = ["boolean", "error", "stacked", "time", "union"]


def md5s(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


cols = ["user_inputs", "label", "attack_stage", "tamper_method", "query_template_id", "attack_id", "attack_technique", "split"]


def sides(ids):
    o = sorted(ids, key=lambda x: md5s(f"{SEED}:{x}"))
    k = int(round(0.7 * len(o)))
    return {x: ("train" if i < k else "test") for i, x in enumerate(o)}


KS = [20, 40, 80, 200]
STRICT_EPOCHS = 30
LAFT = ["attn", "attn_aug", "attn_m", "attn_m_aug"]
TRANS = ["codebert", "minilm"]


class Head(nn.Module):
    """The linear classification layer of a transformer classifier, as a module from feature to logit."""

    def __init__(self, lin):
        super().__init__()
        self.lin = lin

    def forward(self, x):
        return self.lin(x).squeeze(-1)


def pointer(base_ck):
    def w(ck_dir):
        p = ck_dir / "model.pt"
        p.write_text(json.dumps({"zero_shot": True, "base_checkpoint": PATHS.relative(base_ck), "base_checkpoint_md5": md5_file(base_ck)}), encoding="utf-8")
        return p
    return w


def state(head):
    def w(ck_dir):
        p = ck_dir / "model.pt"
        torch.save({"adapted_state": head.state_dict()}, p)
        return p
    return w


LAB = "superviz"
PROTO = {"b": "lto", "c": "ltamper"}


def md5_ids(ids):
    return hashlib.md5("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


CORE = [42, 123, 456]


def cp_row(k, n):
    lo, hi = clopper_pearson(int(k), int(n))
    return lo, hi


def summ(df, by, cols):
    g = df.groupby(by, sort=False)
    return g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_sd")).join(g["seed"].nunique().rename("n_seeds")).reset_index()


def prepare_data() -> None:
    """Row sets of P12 (sections a, b and c of the protocol). No model and no score. Writes work/superviz/ and count
tables under stages/P12/tables/."""
    OUT = PATHS.output / "work" / "superviz"
    OUT.mkdir(parents=True, exist_ok=True)
    BEN_TRAIN, BEN_TEST = 30_000, 10_000
    df = pd.concat([ch for ch in pd.read_csv(F, usecols=cols, chunksize=500_000, low_memory=False)], ignore_index=True)
    n_all = len(df)
    counts = {"rows_in_file": n_all, "rows_without_user_inputs": int(df["user_inputs"].isna().sum()),
              "rows_without_user_inputs_by_technique": {str(k): int(v) for k, v in df[df["user_inputs"].isna()].groupby(df["attack_technique"].fillna("benign")).size().items()}}
    df = df.dropna(subset=["user_inputs"]).rename(columns={"user_inputs": "query"})
    df["query"] = df["query"].astype(str)
    # every technique and tamper method under which a text occurs anywhere in the file (a text retained under one value can occur under
    # another; found on the first version of the row sets, before any training)
    also = {}
    for _col in ("attack_technique", "tamper_method"):
        _u = df.loc[df["label"] == 1, ["query", _col]].dropna().drop_duplicates()
        also[_col] = _u.groupby(_col)["query"].agg(set).to_dict()
    # ---- a: the stored partition
    part = json.loads((superviz_data.partition_path()).read_text("utf-8"))
    test_texts = {lab: set(df.loc[(df["split"] == "test") & (df["label"] == lab), "query"]) for lab in (0, 1)}
    rows, found = [], {}
    for name, new in (("adapt", "adapt"), ("val", "val"), ("holdout", "report")):
        p = part[name]
        for q, tq in zip(p["mal_queries"], p["mal_techniques"]):
            rows.append({"part": new, "label": 1, "query": q, "technique": tq})
        for q in p["ben_queries"]:
            rows.append({"part": new, "label": 0, "query": q, "technique": "benign"})
        found[new] = {"malicious": len(p["mal_queries"]), "malicious_found_in_file": int(sum(q in test_texts[1] for q in p["mal_queries"])),
                      "benign": len(p["ben_queries"]), "benign_found_in_file": int(sum(q in test_texts[0] for q in p["ben_queries"]))}
    a = pd.DataFrame(rows)
    a["query_id"] = a["query"].map(md5s)
    assert a["query_id"].is_unique, "the stored partition repeats a text"
    a.to_parquet(OUT / "a_partition.parquet", index=False)
    counts["a_partition_rows_found_in_file"] = found
    del test_texts
    ts = sides(sorted(df["query_template_id"].dropna().unique()))
    cs = sides(sorted(df["attack_id"].dropna().unique()))
    df["side_template"] = df["query_template_id"].map(ts)
    mal = df[(df["label"] == 1) & (df["split"] == "test")].copy()
    mal["side_campaign"] = mal["attack_id"].map(cs)
    counts["malicious_test_split_rows_with_text"] = len(mal)
    counts["malicious_rows_dropped_template_side_differs_from_campaign_side"] = int((mal["side_template"] != mal["side_campaign"]).sum())
    mal = mal[mal["side_template"] == mal["side_campaign"]]
    ben = df[df["label"] == 0].copy()
    pool = pd.concat([mal, ben], ignore_index=True)
    pool["side"] = pool["side_template"]
    g = pool.groupby("query")
    conflict = (g["side"].nunique() > 1) | (g["label"].nunique() > 1)
    bad = set(conflict[conflict].index)
    counts["texts_on_both_sides_or_under_both_labels"] = len(bad)
    counts["rows_removed_for_such_texts"] = int(pool["query"].isin(bad).sum())
    pool = pool[~pool["query"].isin(bad)]
    counts["rows_before_exact_duplicate_removal"] = len(pool)
    pool = pool.drop_duplicates("query", keep="first").reset_index(drop=True)
    counts["rows_after_exact_duplicate_removal"] = len(pool)
    pool["query_id"] = pool["query"].map(md5s)
    pool = pool.sort_values("query_id").reset_index(drop=True)
    pool["attack_family"] = np.where(pool["label"] == 1, pool["attack_technique"].astype(str), "Benign")
    pool.groupby(["label", "side", "attack_family"]).size().rename("rows").reset_index().to_csv(T / "pool_by_side_technique.csv", index=False)
    pool[pool["label"] == 1].groupby(["side", "tamper_method"], dropna=False).size().rename("rows").reset_index().to_csv(T / "pool_by_side_tamper.csv", index=False)
    pd.DataFrame([{"query_template_id": k, "side": v} for k, v in ts.items()]).to_csv(T / "template_sides.csv", index=False)
    pd.DataFrame([{"attack_id": k, "side": v} for k, v in cs.items()]).to_csv(T / "campaign_sides.csv", index=False)
    rng = np.random.default_rng(SEED)
    def take(d, n):
        return d if len(d) <= n else d.iloc[np.sort(rng.choice(len(d), size=n, replace=False))]
    ben_tr = take(pool[(pool["label"] == 0) & (pool["side"] == "train")], BEN_TRAIN)
    ben_te = take(pool[(pool["label"] == 0) & (pool["side"] == "test")], BEN_TEST)
    counts["benign_rows_available"] = {"train_side": int(((pool["label"] == 0) & (pool["side"] == "train")).sum()), "test_side": int(((pool["label"] == 0) & (pool["side"] == "test")).sum())}
    malp = pool[pool["label"] == 1]
    fold_rows = []
    for kind, col in (("b", "attack_family"), ("c", "tamper_method")):
        cap_tr, cap_te = CAPS[kind]
        values = sorted(malp[col].dropna().unique())
        n_test = {v: int(((malp[col] == v) & (malp["side"] == "test")).sum()) for v in values}
        held = [v for v in values if (v in TECH or kind == "c" or n_test[v] >= 30) and n_test[v] >= 30]
        counts[f"{kind}_values"] = {v: {"test_side_rows": n_test[v], "train_side_rows": int(((malp[col] == v) & (malp["side"] == "train")).sum()), "held_out_fold": v in held} for v in values}
        src_col = "attack_technique" if kind == "b" else "tamper_method"
        excluded = {}
        te_samples = {v: take(malp[(malp[col] == v) & (malp["side"] == "test")], cap_te) for v in held}
        for v in held:
            # a training text must not occur anywhere in the file under the held-out value
            ok = ~malp["query"].isin(also[src_col].get(v, set()))
            excluded[v] = int(((malp[col] != v) & (malp["side"] == "train") & ~ok).sum())
            tr = pd.concat([take(malp[(malp[col] == o) & (malp["side"] == "train") & ok], cap_tr) for o in values if o != v] + [ben_tr], ignore_index=True)
            # validation part: one tenth of the training rows, stratified by label
            tr["part"] = "train"
            for lab in (0, 1):
                ix = tr.index[tr["label"] == lab].to_numpy()
                tr.loc[np.sort(rng.choice(ix, size=len(ix) // 10, replace=False)), "part"] = "val"
            te = pd.concat([te_samples[v], ben_te], ignore_index=True)
            te["part"] = "test"
            d = pd.concat([tr, te], ignore_index=True)[["query_id", "query", "label", "attack_family", "tamper_method", "attack_stage", "query_template_id", "attack_id", "side", "part"]]
            d["fold"] = v
            assert d["query_id"].is_unique
            d.to_parquet(OUT / f"{kind}__{v}.parquet", index=False)
            for (p_, lab, fam), n in d.groupby(["part", "label", "attack_family" if kind == "b" else d["tamper_method"].fillna("benign")]).size().items():
                fold_rows.append({"experiment": kind, "fold": v, "part": p_, "label": lab, "group": fam, "rows": int(n)})
        counts[f"{kind}_training_side_rows_excluded_because_the_text_occurs_under_the_held_out_value"] = excluded
    pd.DataFrame(fold_rows).to_csv(T / "fold_counts.csv", index=False)
    (T / "data_counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    md = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.parquet"))}
    (T / "row_set_md5.json").write_text(json.dumps(md, indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))
    print(json.dumps(md, indent=1))


def run_transfer(argv: list[str]) -> None:
    """P12a: transfer of the Holdout models of the corpus to the stored Superviz25-SQL partition, zero-shot
and k-shot (rationale section a). usage: p12a_transfer.py --cells attn,attn_m,... [--device cuda]

One prediction file per (cell, seed, k, variant): protocol "transfer", labelling "superviz",
fold "k<kkk>-<variant>", variant in zero | strict | stored | refit. Rows: the report set as split
"test", the target validation set as split "val"."""
    STAGE, LAB, PROTO = "P12a", "superviz", "transfer"
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    cells, seeds = args.cells.split(","), [int(s) for s in args.seeds.split(",")]
    assert all(c in LAFT + TRANS + ["tfidf_svm"] for c in cells)
    driver.setup(args.device)
    DEV = args.device
    A = pd.read_parquet(driver.PATHS.output / "work" / "superviz" / "a_partition.parquet")
    ref = json.loads((driver.PATHS.stages_root / "P12" / "tables" / "row_set_md5.json").read_text("utf-8"))
    assert md5_file(driver.PATHS.output / "work" / "superviz" / "a_partition.parquet") == ref["a_partition.parquet"]
    part = {k: A[A["part"] == k].reset_index(drop=True) for k in ("adapt", "val", "report")}
    consts = {"lr": float(head_finetune.FINETUNE_LR), "weight_decay": float(head_finetune.WEIGHT_DECAY), "stored_max_epochs": int(head_finetune.FINETUNE_EPOCHS),
              "stored_patience": int(head_finetune.EARLY_STOP_PATIENCE), "strict_epochs": STRICT_EPOCHS}
    print("constants", json.dumps(consts), flush=True)
    def k_rows(seed, k):
        """First k/2 rows of each class of the adaptation pool in a permutation seeded with the model seed (nested in k)."""
        rng = np.random.default_rng(seed)
        mal = part["adapt"].index[part["adapt"]["label"] == 1].to_numpy()
        ben = part["adapt"].index[part["adapt"]["label"] == 0].to_numpy()
        om, ob = rng.permutation(mal), rng.permutation(ben)
        return np.concatenate([om[:k // 2], ob[:k // 2]])
    def strict_finetune(head, Z, y, seed):
        """Adam at the frozen constants, fixed number of epochs, no early stopping, no target row beyond Z."""
        set_seeds(seed)
        m = copy.deepcopy(head)
        Zt, yt = torch.tensor(Z, dtype=torch.float32).to(DEV), torch.tensor(y, dtype=torch.float32).to(DEV)
        bs = max(4, min(32, len(y) // 4))
        loader = DataLoader(TensorDataset(Zt, yt), batch_size=bs, shuffle=True, drop_last=(len(y) % bs == 1))
        opt = torch.optim.Adam(m.parameters(), lr=consts["lr"], weight_decay=consts["weight_decay"])
        loss_f = nn.BCEWithLogitsLoss()
        for _ in range(STRICT_EPOCHS):
            m.train()
            for Zb, yb in loader:
                opt.zero_grad()
                loss_f(m(Zb), yb).backward()
                opt.step()
        return m
    def score(head, Z):
        head.eval()
        with torch.no_grad():
            return torch.sigmoid(head(torch.tensor(Z, dtype=torch.float32).to(DEV))).cpu().numpy().ravel().astype(np.float64)
    def write(cell, seed, k, variant, probs, ck_writer, extra, t0):
        fold = f"k{k:03d}-{variant}"
        ck_dir, pr_path = driver.paths(STAGE, cell, seed, PROTO, LAB, fold)
        ck_dir.mkdir(parents=True, exist_ok=True)
        ck = ck_writer(ck_dir)
        ck_md5 = md5_file(ck)
        frames = [pd.DataFrame({"query_id": part[p_]["query_id"].values, "split": s_, "label": part[p_]["label"].values.astype(np.int8),
                                "prob": np.asarray(probs[p_], dtype=np.float64)}) for p_, s_ in (("val", "val"), ("report", "test"))]
        df = pd.concat(frames, ignore_index=True)
        df["pred"] = (df["prob"] >= 0.5).astype(np.int8)
        for kk, v in (("stage", STAGE), ("protocol", PROTO), ("labelling", LAB), ("fold", fold), ("seed", seed), ("cell_id", cell),
                      ("checkpoint", PATHS.relative(ck)), ("checkpoint_md5", ck_md5), ("aug_obfuscation", cell.endswith("_aug")),
                      ("aug_prefix", cell.endswith("_aug")), ("use_markers", "_m" in cell), ("pool_type", "transfer"), ("n_train_rows", k)):
            df[kk] = v
        pr_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = pr_path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        ids = part["adapt"].loc[k_rows(seed, k), "query_id"].tolist() if k else []
        meta = {"cell_id": cell, "stage": STAGE, "seed": seed, "protocol": PROTO, "labelling": LAB, "fold": fold, "k": k, "variant": variant,
                "adaptation_rows_md5": hashlib.md5("\n".join(sorted(ids)).encode("utf-8")).hexdigest(), "adaptation_rows": len(ids),
                "constants": consts, "row_set_md5": ref["a_partition.parquet"], "checkpoint_md5": ck_md5,
                "predictions": PATHS.relative(pr_path), "seconds": time.time() - t0,
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
        (ck_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, pr_path)
        print(f"done {STAGE} {fold} {cell} seed {seed} {meta['seconds']:.1f}s", flush=True)
    def done(cell, seed, k, variant):
        ck_dir, pr_path = driver.paths(STAGE, cell, seed, PROTO, LAB, f"k{k:03d}-{variant}")
        return pr_path.exists() and (ck_dir / "meta.json").exists()
    for cell in cells:
        for seed in seeds:
            t0 = time.time()
            todo = [(k, v) for k, v in [(0, "zero")] + [(k, v) for k in KS for v in (("refit",) if cell == "tfidf_svm" else ("strict", "stored"))] if not done(cell, seed, k, v)]
            if not todo:
                continue
            if cell == "tfidf_svm":
                import joblib
                from laftsm.models.classical import TfidfLinearBaseline
                base_ck = PATHS.models_root / "P10" / cell / f"seed{seed}" / "holdout__corrected__holdout" / "model.joblib"
                base = joblib.load(base_ck)
                split = splits.load_split("corrected")
                for k, variant in todo:
                    t0 = time.time()
                    if k == 0:
                        probs = {p_: base.predict_proba(part[p_]["query"]) for p_ in ("val", "report")}
                        write(cell, seed, 0, "zero", probs, pointer(base_ck), {"base_checkpoint": PATHS.relative(base_ck)}, t0)
                        continue
                    rows = part["adapt"].loc[k_rows(seed, k)]
                    m = TfidfLinearBaseline(use_svc=True)
                    m.fit(pd.concat([split.train["query"], rows["query"]], ignore_index=True), np.concatenate([split.train["label"].values, rows["label"].values]))
                    probs = {p_: m.predict_proba(part[p_]["query"]) for p_ in ("val", "report")}

                    def wj(ck_dir, m=m):
                        p = ck_dir / "model.joblib"
                        joblib.dump(m, p)
                        return p
                    write(cell, seed, k, "refit", probs, wj, {"what_is_updated": "the model is fitted again on the corpus training rows with the k rows appended"}, t0)
                continue
            if cell in LAFT:
                from gensim.models import FastText
                from laftsm.models import fasttext_embedder as fte, tokeniser
                from laftsm.models.attention_pool import numpy_to_tensors
                from laftsm.models.marker_features import extract_marker_features
                from laftsm.training import trainer
                base_ck = PATHS.models_root / "P06" / cell / f"seed{seed}" / "holdout__corrected__holdout" / "model.pt"
                bm = json.loads((base_ck.parent / "meta.json").read_text("utf-8"))
                assert bm["cell_id"] == cell and int(bm["seed"]) == seed and bm["protocol"] == "holdout" and md5_file(base_ck) == bm["checkpoint_md5"]
                ft = FastText.load(str(PATHS.recorded(bm["fasttext_file"])))
                ck = trainer.load_checkpoint(str(base_ck), device=DEV)
                pooler, head = ck["pooler"].eval(), ck["mlp"]
                use_m = head.net[0].in_features > 100
                assert use_m == cell_registry.definition(cell)["use_markers"]
                Z = {}
                for p_ in ("adapt", "val", "report"):
                    q = part[p_]["query"].tolist()
                    tk = tokeniser.tokenize_dataframe(q)
                    X, M = fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk)
                    zs = []
                    with torch.no_grad():
                        for s in range(0, len(q), 1024):
                            xt, mt = numpy_to_tensors(X[s:s + 1024], M[s:s + 1024], device=DEV)
                            zs.append(pooler(xt, mt)[0].cpu().numpy())
                    z = np.concatenate(zs, 0)
                    Z[p_] = np.concatenate([z, extract_marker_features(q)], axis=1).astype(np.float32) if use_m else z.astype(np.float32)
                updated = "the MLP only; FastText, pooling and markers frozen"
            else:
                from laftsm.models.transformer_classifier import load_transformer
                base_ck = PATHS.models_root / "P11" / cell / f"seed{seed}" / "holdout__corrected__holdout" / "model.pt"
                bm = json.loads((base_ck.parent / "meta.json").read_text("utf-8"))
                assert bm["cell_id"] == cell and int(bm["seed"]) == seed and md5_file(base_ck) == bm["checkpoint_md5"]
                w = load_transformer(base_ck, device=DEV)
                w.model.eval()
                Z = {}
                for p_ in ("adapt", "val", "report"):
                    q = part[p_]["query"].tolist()
                    zs = []
                    with torch.no_grad():
                        for i in range(0, len(q), 64):
                            enc = w.tokenizer(q[i:i + 64], padding=True, truncation=True, max_length=w.max_len, return_tensors="pt")
                            enc = {k_: v_.to(DEV) for k_, v_ in enc.items()}
                            zs.append(w.model.encoder(**enc).last_hidden_state[:, 0, :].cpu().numpy())
                    Z[p_] = np.concatenate(zs, 0).astype(np.float32)
                head = Head(copy.deepcopy(w.model.classifier)).to(DEV)
                del w
                torch.cuda.empty_cache()
                updated = "the linear classification layer only, on the frozen [CLS] vector of the fine-tuned encoder (evaluation mode)"
            yv = part["val"]["label"].values.astype(np.float32)
            for k, variant in todo:
                t0 = time.time()
                if k == 0:
                    write(cell, seed, 0, "zero", {p_: score(head, Z[p_]) for p_ in ("val", "report")}, pointer(base_ck),
                          {"base_checkpoint": PATHS.relative(base_ck)}, t0)
                    continue
                ix = k_rows(seed, k)
                Zk, yk = Z["adapt"][ix], part["adapt"].loc[ix, "label"].values.astype(np.float32)
                if variant == "strict":
                    h = strict_finetune(head, Zk, yk, seed)
                else:
                    h = head_finetune.finetune_mlp(head, Zk, yk, Z["val"], yv, device=DEV, epochs=consts["stored_max_epochs"], patience=consts["stored_patience"],
                                          lr=consts["lr"], wd=consts["weight_decay"], seed=seed)
                write(cell, seed, k, variant, {p_: score(h, Z[p_]) for p_ in ("val", "report")}, state(h),
                      {"what_is_updated": updated, "base_checkpoint": PATHS.relative(base_ck),
                       "uses_target_validation_rows": variant == "stored"}, t0)
    print("END", flush=True)


def run_techniques(argv: list[str]) -> None:
    """Launcher of P12 b and c: leave-one-technique-out and leave-one-tamper-out on the Superviz25-SQL row sets of
prepare_data.
Arguments: <b|c> --folds f1,f2 --kind laft|classical|codebert [--stage NAME] [--limit N]; --stage and --limit exist
for smoke runs into a scratch stage only."""
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["b", "c"])
    ap.add_argument("--folds", required=True)
    ap.add_argument("--kind", required=True, choices=["laft", "classical", "codebert"])
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stage", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    STAGE = args.stage or f"P12{args.experiment}"
    assert args.limit == 0 or STAGE.endswith("smoke"), "--limit is for a scratch stage only"
    seeds = [int(s) for s in args.seeds.split(",")]
    driver.setup(args.device)
    SV = driver.PATHS.output / "work" / "superviz"
    md5_ref = json.loads((driver.PATHS.stages_root / "P12" / "tables" / "row_set_md5.json").read_text("utf-8"))
    def write(cell, seed, fold, proto, parts, probs, ck, extra, n_train, aug, t0):
        ck_dir, pr_path = driver.paths(STAGE, cell, seed, proto, LAB, fold)
        ck_md5 = md5_file(ck)
        frames = [pd.DataFrame({"query_id": parts[k]["query_id"].values, "split": k, "label": parts[k]["label"].values.astype(np.int8),
                                "prob": np.asarray(probs[k], dtype=np.float64)}) for k in ("val", "test")]
        df = pd.concat(frames, ignore_index=True)
        df["pred"] = (df["prob"] >= 0.5).astype(np.int8)
        for k, v in (("stage", STAGE), ("protocol", proto), ("labelling", LAB), ("fold", fold), ("seed", seed), ("cell_id", cell),
                     ("checkpoint", PATHS.relative(ck)), ("checkpoint_md5", ck_md5), ("aug_obfuscation", aug), ("aug_prefix", aug),
                     ("use_markers", "markers" in cell), ("pool_type", "none" if cell != "codebert" else "transformer"), ("n_train_rows", n_train)):
            df[k] = v
        pr_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = pr_path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        meta = {"cell_id": cell, "stage": STAGE, "seed": seed, "protocol": proto, "fold": fold, "labelling": LAB,
                "row_set": f"{args.experiment}__{fold}.parquet", "row_set_md5": md5_ref[f"{args.experiment}__{fold}.parquet"],
                "training_rows": n_train, "training_set_md5": md5_ids(parts["train"]["query_id"]), "validation_set_md5": md5_ids(parts["val"]["query_id"]),
                "test_set_md5": md5_ids(parts["test"]["query_id"]), "checkpoint_md5": ck_md5, "predictions": PATHS.relative(pr_path),
                "augmentation": {"obfuscation": aug, "prefix": aug, "seed": seed if aug else None},
                "seconds": time.time() - t0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
        (ck_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, pr_path)
        print(f"done {STAGE} {proto}__{LAB}__{fold} {cell} seed {seed} {meta['seconds']:.1f}s", flush=True)
    for fold in args.folds.split(","):
        f = SV / f"{args.experiment}__{fold}.parquet"
        assert md5_file(f) == md5_ref[f.name], "row set changed"
        d = pd.read_parquet(f)
        if args.limit:
            d = d.groupby(["part", "label"], group_keys=False).apply(lambda g: g.head(args.limit))
        parts = {k: d[d["part"] == k].reset_index(drop=True) for k in ("train", "val", "test")}
        held_col = "attack_family" if args.experiment == "b" else "tamper_method"
        # fold integrity, inline (check C2)
        tr_va = pd.concat([parts["train"], parts["val"]])
        checks = {"held-out value absent from training and validation rows": not (tr_va[held_col] == fold).any(),
                  "malicious test rows are of the held-out value only": set(parts["test"].loc[parts["test"]["label"] == 1, held_col]) == {fold},
                  "no text shared by training or validation rows and test rows": not (set(tr_va["query_id"]) & set(parts["test"]["query_id"])),
                  "no template shared": not (set(tr_va["query_template_id"]) & set(parts["test"]["query_template_id"])),
                  "no campaign shared": not (set(tr_va["attack_id"].dropna()) & set(parts["test"]["attack_id"].dropna()))}
        assert all(checks.values()), checks
        proto = PROTO[args.experiment]
        if args.kind == "laft":
            driver.run_unit(STAGE, LAB, proto, fold, parts["train"], parts["val"], parts["test"], seeds, cell_registry.PRIMARY, args.device,
                            extra_meta={"row_set": f.name, "row_set_md5": md5_ref[f.name], "fold_integrity_assertions_of_the_launcher": checks})
            continue
        for seed in seeds:
            for cell in (["markers_lr", "tfidf_svm"] if args.kind == "classical" else ["codebert"]):
                ck_dir, pr_path = driver.paths(STAGE, cell, seed, proto, LAB, fold)
                if pr_path.exists() and (ck_dir / "meta.json").exists():
                    continue
                t0 = time.time()
                ck_dir.mkdir(parents=True, exist_ok=True)
                tr = parts["train"]
                if cell == "codebert":
                    import torch
                    from laftsm.models.transformer_classifier import fine_tune_transformer, load_transformer, TRANSFORMER_MAX_LEN
                    budget = {"lr": 2e-5, "max_epochs": 5, "batch_size": 16, "patience": 3, "max_len": int(TRANSFORMER_MAX_LEN)}
                    res = fine_tune_transformer(model_name="microsoft/codebert-base", train_df=tr, val_df=parts["val"], checkpoint_dir=ck_dir, device=args.device,
                                                lr=budget["lr"], max_epochs=budget["max_epochs"], batch_size=budget["batch_size"], patience=budget["patience"],
                                                max_len=budget["max_len"], seed=seed, save_name="model.pt")
                    del res["model"]
                    torch.cuda.empty_cache()
                    ck = ck_dir / "model.pt"
                    w = load_transformer(ck, device=args.device)
                    probs = {k: w.predict_proba(parts[k]["query"].tolist()) for k in ("val", "test")}
                    del w
                    torch.cuda.empty_cache()
                    extra = {"budget": budget, "best_epoch": int(res["best_epoch"]), "best_val_auc": float(res["best_val_auc"]), "training_time_s": res["training_time_s"],
                             "fold_integrity_assertions": checks}
                else:
                    import joblib
                    from sklearn.linear_model import LogisticRegression
                    from laftsm.models.classical import TfidfLinearBaseline
                    from laftsm.models.marker_features import extract_marker_features
                    if cell == "markers_lr":
                        m = LogisticRegression(max_iter=1000).fit(extract_marker_features(tr["query"].tolist()), tr["label"].values.astype(int))
                        probs = {k: m.predict_proba(extract_marker_features(parts[k]["query"].tolist()))[:, 1] for k in ("val", "test")}
                    else:
                        m = TfidfLinearBaseline(use_svc=True)
                        m.fit(tr["query"], tr["label"].values)
                        probs = {k: m.predict_proba(parts[k]["query"]) for k in ("val", "test")}
                    ck = ck_dir / "model.joblib"
                    joblib.dump(m, ck)
                    extra = {"seed_has_no_effect": True, "fold_integrity_assertions": checks}
                write(cell, seed, fold, proto, parts, probs, ck, extra, int(len(tr)), False, t0)
    print("END", flush=True)


def tables(argv: list[str]) -> None:
    """P12 tables: a (transfer), b (leave-one-technique-out), c (leave-one-tamper-out). Reads the prediction
files and the row sets; every (cell, seed, k, variant) of a is listed, none selected."""
    SV = PATHS.output / "work" / "superviz"
    which = argv or ["a", "b", "c"]
    if "a" in which:
        A = pd.read_parquet(SV / "a_partition.parquet")
        tech = A.set_index("query_id")["technique"]
        rows, trow = [], []
        for f in sorted((PATHS.predictions_root / "P12a").glob("*.parquet")):
            d = pd.read_parquet(f)
            h = d.iloc[0]
            k, variant = int(h["fold"][1:4]), h["fold"][5:]
            te = d[d["split"] == "test"]
            mal, ben = te[te["label"] == 1], te[te["label"] == 0]
            lo, hi = cp_row(ben["pred"].sum(), len(ben))
            rows.append({"cell_id": h["cell_id"], "seed": int(h["seed"]), "k": k, "variant": variant, "n_malicious": len(mal), "detected": int(mal["pred"].sum()),
                         "dr": float(mal["pred"].mean()), "n_benign": len(ben), "false_positives": int(ben["pred"].sum()), "fpr": float(ben["pred"].mean()),
                         "fpr_lo": lo, "fpr_hi": hi, "auc_roc": float(roc_auc_score(te["label"], te["prob"])), "file": f.name})
            for tq, g in mal.groupby(mal["query_id"].map(tech)):
                trow.append({"cell_id": h["cell_id"], "seed": int(h["seed"]), "k": k, "variant": variant, "technique": tq, "rows": len(g), "detected": int(g["pred"].sum()),
                             "dr": float(g["pred"].mean())})
        a = pd.DataFrame(rows).sort_values(["cell_id", "variant", "k", "seed"])
        a.to_csv(T / "a_by_run.csv", index=False)
        summ(a, ["cell_id", "variant", "k"], ["dr", "fpr", "auc_roc"]).to_csv(T / "a_core_seeds.csv", index=False)
        at = pd.DataFrame(trow)
        at.to_csv(T / "a_by_technique_run.csv", index=False)
        summ(at, ["cell_id", "variant", "k", "technique", "rows"], ["dr"]).to_csv(T / "a_by_technique_core_seeds.csv", index=False)
        cells = ["attn", "attn_aug", "attn_m", "attn_m_aug", "codebert", "minilm", "tfidf_svm"]
        decl = {(c, s, 0, "zero") for c in cells for s in CORE} | {(c, s, k, v) for c in cells for s in CORE for k in (20, 40, 80, 200)
                                                                   for v in (("refit",) if c == "tfidf_svm" else ("strict", "stored"))}
        have = set(map(tuple, a[["cell_id", "seed", "k", "variant"]].itertuples(index=False, name=None)))
        (T / "a_completeness.json").write_text(json.dumps({"declared": len(decl), "present": len(decl & have), "extra": len(have - decl),
                                                           "missing": sorted(map(list, decl - have))[:50]}, indent=1), encoding="utf-8")
        print("a", len(a), "runs; declared", len(decl), "present", len(decl & have))
    for kind, stage, col in (("b", "P12b", "attack_family"), ("c", "P12c", "tamper_method")):
        if kind not in which:
            continue
        rows, fire = [], []
        sets = {}
        for f in sorted((PATHS.predictions_root / stage).glob("*.parquet")):
            d = pd.read_parquet(f)
            h = d.iloc[0]
            fold = h["fold"]
            if fold not in sets:
                sets[fold] = pd.read_parquet(SV / f"{kind}__{fold}.parquet").set_index("query_id")
            rs = sets[fold]
            te, va = d[d["split"] == "test"], d[d["split"] == "val"]
            assert set(te["query_id"]) == set(rs.index[rs["part"] == "test"]) and set(va["query_id"]) == set(rs.index[rs["part"] == "val"]), f.name
            mal, ben = te[te["label"] == 1], te[te["label"] == 0]
            lo, hi = cp_row(ben["pred"].sum(), len(ben))
            t1 = threshold_1pct(va)
            r = {"experiment": kind, "fold": fold, "cell_id": h["cell_id"], "seed": int(h["seed"]), "n_malicious": len(mal), "detected": int(mal["pred"].sum()),
                 "dr": float(mal["pred"].mean()), "n_benign": len(ben), "false_positives": int(ben["pred"].sum()), "fpr": float(ben["pred"].mean()),
                 "fpr_lo": lo, "fpr_hi": hi, "auc_roc": float(roc_auc_score(te["label"], te["prob"])), "threshold_1pct_fpr": t1,
                 "dr_at_1pct_fpr": float((mal["prob"] >= t1).mean()), "fpr_realised_at_threshold_1pct": float((ben["prob"] >= t1).mean()),
                 "n_train_rows": int(h["n_train_rows"]), "file": f.name}
            st = mal["query_id"].map(rs["attack_stage"])
            for sname in ("recon", "exploit"):
                g = mal[st == sname]
                r[f"n_{sname}"], r[f"dr_{sname}"] = len(g), (float(g["pred"].mean()) if len(g) else float("nan"))
            rows.append(r)
        b = pd.DataFrame(rows)
        b.to_csv(T / f"{kind}_by_run.csv", index=False)
        info = b.groupby(["fold", "cell_id"], sort=False)[["n_malicious", "n_benign", "n_recon", "n_exploit"]].first().reset_index()
        summ(b, ["fold", "cell_id"], ["dr", "fpr", "auc_roc", "dr_at_1pct_fpr", "fpr_realised_at_threshold_1pct", "dr_recon", "dr_exploit"]).merge(info, on=["fold", "cell_id"]).to_csv(
            T / f"{kind}_by_fold_core_seeds.csv", index=False)
        full = b.groupby(["cell_id", "seed"])["fold"].nunique()
        nf = b["fold"].nunique()
        ms = b.groupby(["cell_id", "seed"], sort=False)[["dr", "fpr", "auc_roc"]].mean().reset_index()
        ms["folds"] = full.values
        ms = ms[ms["folds"] == nf]
        ms.to_csv(T / f"{kind}_macro_by_seed.csv", index=False)
        summ(ms, ["cell_id"], ["dr", "fpr", "auc_roc"]).to_csv(T / f"{kind}_macro_core_seeds.csv", index=False)
        # firing rate of each marker on the test rows of the held-out value and on test benign rows (PM-7)
        for fold, rs in sets.items():
            te = rs[rs["part"] == "test"]
            Fm = extract_marker_features(te["query"].tolist())
            for name, sel in ((fold, (te["label"] == 1).values), ("benign", (te["label"] == 0).values)):
                for i, mk in enumerate(FEATURE_NAMES):
                    fire.append({"experiment": kind, "fold": fold, "group": name, "marker": mk, "rows": int(sel.sum()), "rows_firing": int((Fm[sel, i] != 0).sum()),
                                 "firing_rate": float((Fm[sel, i] != 0).mean())})
        pd.DataFrame(fire).to_csv(T / f"{kind}_marker_firing_test_rows.csv", index=False)
        cells = ["attn", "attn_m", "attn_aug", "attn_m_aug", "markers_lr", "tfidf_svm", "codebert"]
        folds = sorted(p.stem.split("__")[1] for p in SV.glob(f"{kind}__*.parquet"))
        decl = {(f_, c, s) for f_ in folds for c in cells for s in CORE}
        have = set(map(tuple, b[["fold", "cell_id", "seed"]].itertuples(index=False, name=None)))
        (T / f"{kind}_completeness.json").write_text(json.dumps({"declared": len(decl), "present": len(decl & have), "extra": len(have - decl), "folds": folds,
                                                                 "missing": sorted(map(list, decl - have))[:60]}, indent=1), encoding="utf-8")
        print(kind, len(b), "runs; declared", len(decl), "present", len(decl & have))
