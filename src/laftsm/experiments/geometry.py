"""Latent geometry."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from gensim.models import FastText
from scipy.spatial.distance import cdist
from scipy.stats import chi2, spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from laftsm.config import MAX_SEQ_LEN
from laftsm.data import loader, splits
from laftsm.evaluation.geometry import extract_latent
from laftsm.experiments import geometry as p18b_metrics
from laftsm.experiments.common import md5_file
from laftsm.models import fasttext_embedder as fte, tokeniser
from laftsm.models.marker_features import extract_marker_features
from laftsm.models.mlp_classifier import ModelWrapper
from laftsm.models.tokeniser import tokenize_sql
from laftsm.runtime import PATHS
from laftsm.training import driver, trainer

CORE = [42, 123, 456]


def nn1(A, B, exclude_self=False):
    k = 2 if exclude_self else 1
    _, ix = NearestNeighbors(n_neighbors=k).fit(A).kneighbors(B)
    # distance to the neighbour found, from the difference of the two vectors in double precision (deviation D-25:
    # the distances returned by the search carry rounding noise of about 1e-8, which is the whole value where two
    # rows have the same vector)
    return np.linalg.norm(B.astype(np.float64) - A[ix[:, k - 1]].astype(np.float64), axis=1)


def centroid_dist(Z):
    return float(np.linalg.norm(Z - Z.mean(axis=0), axis=1).astype(np.float64).mean())


FC = {"Benign": "#BBBBBB", "Union-Based": "#0072B2", "Time-Based": "#56B4E9", "Error-Based": "#009E73", "Tautology": "#F0E442", "Blind-Conditional": "#E69F00", "Residual": "#D55E00", "Piggy-Backed": "#000000"}
K = 10


def proportion_classes(queries):
    """integer class of each query by the proportions of its first MAX_SEQ_LEN tokens"""
    ids, out = {}, []
    for q in queries:
        c = Counter(tokenize_sql(q)[:MAX_SEQ_LEN])
        g = math.gcd(*c.values()) if c else 1
        out.append(ids.setdefault(tuple(sorted((t, n // g) for t, n in c.items())), len(ids)))
    return np.array(out)


def neighbour_share(Z, fam, cls):
    _, first = np.unique(cls, return_index=True)
    lab, F = np.unique(fam, return_inverse=True)
    N = np.zeros((len(first), len(lab)))
    np.add.at(N, (cls, F), 1)
    D = cdist(Z[first], Z[first])
    per = np.zeros(len(lab))
    for c, f in {(a, b) for a, b in zip(cls, F)}:
        n = N.copy()
        n[c, f] -= 1
        o = np.argsort(D[c], kind="stable")
        size, same = n[o].sum(1), n[o, f]
        before = np.r_[0, size.cumsum()[:-1]]
        take = np.clip(K - before, 0, size)
        per[f] += N[c, f] * (take * np.divide(same, size, out=np.zeros_like(same), where=size > 0)).sum() / K
    return per.sum() / len(cls), [{"family": a, "rows": int(b), "knn_same_family": c / b} for a, b, c in zip(lab, N.sum(0), per)]


def metrics(Z, y, fam, cls):
    d = {c: np.linalg.norm(Z[y == c] - Z[y == c].mean(0), axis=1).mean() for c in (0, 1)}
    share, by_family = neighbour_share(Z, fam, cls)
    spread = np.linalg.norm(Z - Z.mean(0), axis=1).mean()
    return {"malicious_centroid_distance": d[1], "benign_centroid_distance": d[0], "malicious_distance_ratio": d[1] / spread, "benign_distance_ratio": d[0] / spread,
            "silhouette": silhouette_score(Z, fam), "davies_bouldin": davies_bouldin_score(Z, fam), "knn_same_family": share, "by_family": by_family}


def run(argv: list[str]) -> None:
    """P18: latent geometry within each LOAO fold (rationale, design 1 to 3). usage: p18_run.py [--device cpu]"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    T = PATHS.stages_root / "P18" / "tables"
    CELLS = ["attn", "attn_m", "attn_aug", "attn_m_aug"]
    split = splits.load_split("corrected")
    rows = []
    # third run (post hoc): the share on the input-disjoint held-out rows of P06 and the ties of the share
    _mask = pd.read_parquet(PATHS.data / "labelling_corrected" / "eval_mask.parquet", columns=["protocol", "fold", "query_id", "loao_input_disjoint"])
    _mask = _mask[_mask["protocol"] == "LOAO"]
    for fold in splits.FOLDS["corrected"]:
        tr, va, te = loader.make_loao_splits(split, fold)
        _dj = _mask[_mask["fold"] == fold].set_index("query_id")["loao_input_disjoint"].astype("boolean").fillna(False).astype(bool)
        sets = {"train_mal": tr[tr["label"] == 1], "train_ben": tr[tr["label"] == 0], "held": te[te["label"] == 1], "test_ben": te[te["label"] == 0]}
        E = None
        for cell in CELLS:
            for seed in CORE:
                ck_dir, pr = driver.paths("P06", cell, seed, "loao", "corrected", fold)
                pf = pd.read_parquet(pr)
                h = pf.iloc[0]
                ck = PATHS.recorded(h["checkpoint"])
                meta = json.loads((ck.parent / "meta.json").read_text("utf-8"))
                md5 = md5_file(ck)
                assert md5 == h["checkpoint_md5"] == meta["checkpoint_md5"] and meta["fold"] == fold and int(meta["seed"]) == seed and meta["cell_id"] == cell
                if E is None:
                    ft = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
                    E = {}
                    for k, d in sets.items():
                        tk = tokeniser.tokenize_dataframe(d["query"].tolist())
                        E[k] = (fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk))
                    ft_file = meta["fasttext_file"]
                assert meta["fasttext_file"] == ft_file
                c = trainer.load_checkpoint(str(ck), device=args.device)
                w = ModelWrapper(c["pooler"], c["mlp"], device=args.device)
                Z = {k: extract_latent(w, X, M, device=args.device) for k, (X, M) in E.items()}
                a = nn1(Z["train_mal"], Z["held"])
                b = nn1(Z["train_mal"], Z["test_ben"])
                s = nn1(Z["train_mal"], Z["train_mal"], exclude_self=True)
                ben_nn = nn1(Z["train_ben"], Z["held"])
                near_mal = a <= ben_nn
                dj = _dj.loc[[splits.qid(q) for q in sets["held"]["query"]]].values
                _, cnt = np.unique(Z["train_mal"], axis=0, return_counts=True)
                t = pf[(pf["split"] == "test") & (pf["label"] == 1)]
                rows.append({"fold": fold, "cell_id": cell, "seed": seed, "n_held_out": len(a), "n_train_malicious": len(Z["train_mal"]), "n_train_benign": len(Z["train_ben"]),
                             "n_test_benign": len(b), "nn_held_out_to_train_malicious_mean": float(a.mean()), "nn_held_out_to_train_malicious_median": float(np.median(a)),
                             "nn_test_benign_to_train_malicious_mean": float(b.mean()), "nn_test_benign_to_train_malicious_median": float(np.median(b)),
                             "nn_within_train_malicious_median": float(np.median(s)), "ratio_held_out_median_to_within_median": float(np.median(a) / np.median(s)) if np.median(s) > 0 else float("nan"),
                             "share_held_out_nearest_training_row_malicious": float(near_mal.mean()),
                             "ties_nearest_malicious_equal_nearest_benign": int((a == ben_nn).sum()),
                             "n_held_out_input_disjoint": int(dj.sum()),
                             "share_held_out_nearest_training_row_malicious_input_disjoint": float(near_mal[dj].mean()) if dj.any() else float("nan"),
                             "diagnostic_share_train_malicious_rows_with_identical_vector_elsewhere": float(cnt[cnt > 1].sum() / cnt.sum()),
                             "diagnostic_distinct_train_malicious_vectors": int(len(cnt)), "diagnostic_share_held_out_rows_at_distance_zero": float((a == 0).mean()),
                             "centroid_distance_train_malicious": centroid_dist(Z["train_mal"]), "centroid_distance_held_out": centroid_dist(Z["held"]),
                             "centroid_distance_test_benign": centroid_dist(Z["test_ben"]),
                             "distance_between_training_centroids": float(np.linalg.norm(Z["train_mal"].mean(axis=0).astype(np.float64) - Z["train_ben"].mean(axis=0).astype(np.float64))),
                             "dr_p06": float(t["pred"].mean()), "checkpoint_md5": md5})
                print("done", fold, cell, seed, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(T / "geometry_by_run.csv", index=False)
    num = [c for c in r.columns if c not in ("fold", "cell_id", "seed", "checkpoint_md5", "diagnostic_distinct_train_malicious_vectors") and not c.startswith("n_")]
    g = r.groupby(["fold", "cell_id"], sort=False)
    g[num].mean().add_suffix("_mean").join(g[num].std(ddof=1).add_suffix("_sd")).join(g[[c for c in r.columns if c.startswith("n_")]].first()).reset_index().to_csv(T / "geometry_core_seeds.csv", index=False)
    Q = ["ratio_held_out_median_to_within_median", "share_held_out_nearest_training_row_malicious", "dr_p06", "share_held_out_nearest_training_row_malicious_input_disjoint"]
    out = []
    ix = r.set_index(["fold", "seed", "cell_id"])
    for name, a, b in (("markers given no augmentation", "attn_m", "attn"), ("markers given augmentation", "attn_m_aug", "attn_aug"),
                       ("augmentation given no markers", "attn_aug", "attn"), ("augmentation given markers", "attn_m_aug", "attn_m")):
        for fold in splits.FOLDS["corrected"]:
            d = {q: [ix.loc[(fold, s, a), q] - ix.loc[(fold, s, b), q] for s in CORE] for q in Q}
            out.append({"contrast": name, "cell_a": a, "cell_b": b, "fold": fold, **{f"difference_{q}_mean": float(np.mean(v)) for q, v in d.items()},
                        **{f"difference_{q}_sd": float(np.std(v, ddof=1)) for q, v in d.items()}, **{f"seeds_negative_{q}": int(sum(x < 0 for x in v)) for q, v in d.items()}, **{f"seeds_zero_{q}": int(sum(x == 0 for x in v)) for q, v in d.items()},
                        **{f"seeds_positive_{q}": int(sum(x > 0 for x in v)) for q, v in d.items()}})
    pd.DataFrame(out).to_csv(T / "matched_contrasts_by_fold.csv", index=False)
    QS = [Q[1], Q[3]]
    sp = [{"quantity": q, "scope": "all runs", "runs": len(r), "coefficients_defined": 1, "spearman_rho_with_dr": float(spearmanr(r[q], r["dr_p06"]).statistic)} for q in QS]
    for q in QS:
        co = [spearmanr(g_[q], g_["dr_p06"]).statistic if g_["dr_p06"].nunique() > 1 and g_[q].nunique() > 1 else float("nan") for _, g_ in r.groupby("fold")]
        sp.append({"quantity": q, "scope": "within fold, mean of the coefficients that are defined", "runs": len(r), "coefficients_defined": int(np.isfinite(co).sum()),
                   "spearman_rho_with_dr": float(np.nanmean(co))})
    pd.DataFrame(sp).to_csv(T / "rank_correlation_with_dr.csv", index=False)
    (T / "completeness.json").write_text(json.dumps({"runs": len(r), "declared": 72}, indent=1), encoding="utf-8")
    print("END", flush=True)


def run_holdout() -> None:
    """P18b: training curves, projections and cluster metrics of Holdout checkpoints."""
    matplotlib.use("Agg")
    T, OUT, Z_ = PATHS.stages_root / "P18b" / "tables", PATHS.output / "figures", PATHS.output / "work" / "p18b"
    Z_.mkdir(parents=True, exist_ok=True)
    CELLS = {"mean": "Mean", "attn": "Attn", "attn_m": "Attn+M", "attn_aug": "Attn+Aug", "attn_m_aug": "LAFT-SM"}
    driver.setup("cpu")
    split = splits.load_split("corrected")
    te, tr = split.test, split.train
    fam = te["attack_family"].values
    cls = p18b_metrics.proportion_classes(te["query"])
    sv = pd.read_parquet(PATHS.output / "work" / "superviz" / "a_partition.parquet")
    sv = sv[sv["label"] == 1]["query"].tolist()
    trm = tr[tr["label"] == 1]["query"].tolist()
    emb = {}
    def embed(name, q, ftp):
        if name not in emb:
            tk = [tokeniser.tokenize_sql(x) for x in q]
            ft = FastText.load(str(PATHS.recorded(ftp)))
            emb[name] = (fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk))
        return emb[name]
    rows, pc, files, lat = [], [], set(), {}
    for cell in CELLS:
        for s in (42, 123, 456):
            ck, pr = driver.paths("P06", cell, s, "holdout", "corrected", "holdout")
            meta, pf = json.loads((ck / "meta.json").read_text("utf-8")), pd.read_parquet(pr)
            md = md5_file(ck / "model.pt")
            assert md == meta["checkpoint_md5"] == pf["checkpoint_md5"].iloc[0]
            files.add(meta["fasttext_file"])
            assert len(files) == 1
            X, m = embed("test", te["query"].tolist(), meta["fasttext_file"])
            k = trainer.load_checkpoint(str(ck / "model.pt"), device="cpu")
            w = ModelWrapper(k["pooler"].eval(), k["mlp"].eval(), device="cpu")
            p = np.asarray(w.predict_proba(X, m, markers_np=extract_marker_features(te["query"].tolist()) if w.uses_markers else None))
            q = pf[pf["split"] == "test"]["prob"].values
            assert np.abs(p - q).max() <= 1e-5, (cell, s, np.abs(p - q).max())
            Z = extract_latent(w, X, m, device="cpu").astype(np.float64)
            np.save(Z_ / f"z__{cell}__seed{s}.npy", Z)
            lat[cell, s] = Z
            rows.append({"cell_id": cell, "seed": s, **p18b_metrics.metrics(Z, te["label"].values, fam, cls), "checkpoint_md5": md})
            if cell == "attn":
                A, B = (extract_latent(w, *embed(n, v, meta["fasttext_file"]), device="cpu").astype(np.float64) for n, v in (("train", trm), ("superviz", sv)))
                np.savez(Z_ / f"superviz__attn__seed{s}.npz", corpus=A, superviz=B)
                f = PCA(2, svd_solver="full").fit(np.r_[A, B])
                a, b = f.transform(A), f.transform(B)
                iv = np.linalg.inv(np.cov(a.T))
                dv = b - a.mean(0)
                pc.append({"cell_id": cell, "seed": s, "corpus_rows": len(a), "superviz_rows": len(b), "explained_variance": float(f.explained_variance_ratio_.sum()),
                           "superviz_inside_corpus_95_ellipse": float((np.einsum("ij,jk,ik->i", dv, iv, dv) <= chi2.ppf(0.95, 2)).mean())})
                if s == 42:
                    pca42 = (a, b)
            print("done", cell, s, flush=True)
    g = p18b_metrics.write(rows, T)
    pd.DataFrame(pc).to_csv(T / "superviz_pca_by_seed.csv", index=False)
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5, "axes.axisbelow": True})
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    cur = []
    for c, col, ls in (("mean", "#999999", "-"), ("attn", "#56B4E9", "--"), ("attn_m_aug", "#0072B2", "-.")):
        k = torch.load(driver.paths("P06", c, 42, "holdout", "corrected", "holdout")[0] / "model.pt", map_location="cpu", weights_only=False)
        L, A = k["train_losses"], k["val_aucs"]
        cur += [{"cell_id": c, "seed": 42, "epoch": i + 1, "train_loss": x, "val_auc_pr": z} for i, (x, z) in enumerate(zip(L, A))]
        ax[0].plot(range(1, len(L) + 1), L, ls, color=col, label=CELLS[c], lw=1.4)
        ax[1].plot(range(1, len(A) + 1), A, ls, color=col, lw=1.4)
        ax[1].plot(len(A), A[-1], "o", color=col, ms=5)
    pd.DataFrame(cur).to_csv(T / "training_curves_seed42.csv", index=False)
    ax[0].set(xlabel="Epoch", ylabel="Training loss (BCE)", yscale="log")
    ax[1].set(xlabel="Epoch", ylabel="Validation AUC-PR")
    ax[0].legend(frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "supp_convergence.pdf")
    plt.close(fig)
    ix = np.random.RandomState(42).choice(len(fam), 2000, replace=False)
    Y = TSNE(n_components=2, perplexity=40, random_state=42).fit_transform(np.r_[lat["attn", 42][ix], lat["attn_m_aug", 42][ix]])
    assert set(fam) <= set(FC)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.1), sharex=True, sharey=True)
    for a, y2, t in ((ax[0], Y[:2000], "Attn"), (ax[1], Y[2000:], "LAFT-SM")):
        for k, col in FC.items():
            q = fam[ix] == k
            if q.any():
                a.scatter(y2[q, 0], y2[q, 1], s=5, color=col, lw=0, alpha=0.75, label=k.replace("-Based", "-based").replace("-Cond", "-cond").replace("-Backed", "-backed"))
        a.set_title(t, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False, markerscale=2.5)
    fig.tight_layout(pad=0.4, rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "supp_tsne.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for q, col, lab, mk in ((pca42[0], "#0072B2", "Malicious training rows", "o"), (pca42[1], "#D55E00", "Superviz25-SQL malicious rows", "^")):
        ax.scatter(q[:, 0], q[:, 1], s=5, color=col, lw=0, alpha=0.35, marker=mk, label=lab)
        w_, v_ = np.linalg.eigh(np.cov(q.T))
        t = np.linspace(0, 2 * np.pi, 200)
        e = q.mean(0) + (np.sqrt(chi2.ppf(0.95, 2) * w_) * np.c_[np.cos(t), np.sin(t)]) @ v_.T
        ax.plot(e[:, 0], e[:, 1], color=col, lw=1.4)
    ax.set(xlabel="First principal component", ylabel="Second principal component")
    ax.legend(frameon=False, markerscale=2.5, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "supp_superviz_pca.png", dpi=300)
    print(g.round(4).T.to_string())
    print(pd.DataFrame(pc).to_string())


def holdout_metrics() -> None:
    """Cluster metrics of P18b from the pooled vectors under work/p18b. Rows with equal token proportions have equal pooled
vectors and form one class. The neighbour share is the expected share under a random order of tied rows: classes enter
in order of distance, and the class that passes the tenth place counts in part."""
    Q = ["malicious_centroid_distance", "benign_centroid_distance", "malicious_distance_ratio", "benign_distance_ratio", "silhouette", "davies_bouldin", "knn_same_family"]
    def write(rows, T):
        r = pd.DataFrame(rows)[["cell_id", "seed", *Q, "checkpoint_md5"]]
        r.to_csv(T / "cluster_metrics_by_seed.csv", index=False)
        f = pd.DataFrame([{"cell_id": x["cell_id"], "seed": x["seed"], **y} for x in rows for y in x["by_family"]])
        f.to_csv(T / "neighbour_share_by_family.csv", index=False)
        g = r.groupby("cell_id", sort=False)[Q].agg(["mean", "std"])
        g.columns = [f"{a}_{'sd' if b == 'std' else 'mean'}" for a, b in g.columns]
        g.reset_index().to_csv(T / "cluster_metrics_core_seeds.csv", index=False)
        return g
    T = PATHS.stages_root / "P18b" / "tables"
    te = splits.load_split("corrected").test
    y, fam, cls = te["label"].values, te["attack_family"].values, proportion_classes(te["query"])
    old = pd.read_csv(T / "cluster_metrics_by_seed.csv")
    rows = []
    for r in old.itertuples():
        Z = np.load(PATHS.output / "work" / "p18b" / f"z__{r.cell_id}__seed{r.seed}.npy")
        gap = max(np.abs(Z[cls == c] - Z[cls == c][0]).max() for c in np.unique(cls))
        rows.append({"cell_id": r.cell_id, "seed": r.seed, **metrics(Z, y, fam, cls), "checkpoint_md5": r.checkpoint_md5})
        print(r.cell_id, r.seed, "classes", cls.max() + 1, "largest difference within a class", gap, flush=True)
    print(write(rows, T).T.to_string())
