"""Out-of-time evaluation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from collections import Counter
from functools import reduce

import numpy as np
import pandas as pd

from laftsm.config import MAX_SEQ_LEN
from laftsm.data import corpus as A, splits
from laftsm.evaluation.statistics import clopper_pearson
from laftsm.experiments.common import md5_file
from laftsm.labelling import corrected_labeller as CL
from laftsm.models import classical_cells, marker_features as mf
from laftsm.models.marker_features import extract_marker_features
from laftsm.models.tokeniser import tokenize_sql
from laftsm.runtime import PATHS
import laftsm.config as config
import laftsm.data.obfuscation_augmentation as obf_mod
import laftsm.data.prefix_augmentation as pre_mod

CORE = [42, 123, 456]
T = PATHS.stages_root / "P13" / "tables"
CIRC = {"labelling_rules"}
CATS = ["oob", "json_nosql", "stored", "compound"]


def md5s(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def prop(t):
    cnt = Counter(t[:MAX_SEQ_LEN])
    g = reduce(math.gcd, cnt.values()) if cnt else 1
    return "\x1f".join(f"{k}\x1d{v // g}" for k, v in sorted(cnt.items()))


def keys_of(texts, toks=None, marks=None):
    """the input keys of a list of texts (definitions of P01 for n1, tok, prop, prop_markers)"""
    toks = [tokenize_sql(q) for q in texts] if toks is None else toks
    marks = mf.extract_marker_features(list(texts)) if marks is None else marks
    bits = ["".join(str(int(v)) for v in m) for m in marks]
    pr = [prop(t) for t in toks]
    return {"n1": [md5s("\x1f".join(t[:MAX_SEQ_LEN]) + "\x1e" + b) for t, b in zip(toks, bits)],
            "tok": [md5s("\x1f".join(t[:MAX_SEQ_LEN])) for t in toks],
            "markers": bits, "text": [md5s(q) for q in texts], "text_lower": [md5s(q.lower()) for q in texts],
            "prop": [md5s(x) for x in pr], "prop_markers": [md5s(x + "\x1e" + b) for x, b in zip(pr, bits)]}


KEYS = ["n1", "tok", "markers", "text", "prop", "prop_markers", "text_lower"]


def md5_ids(ids):
    return hashlib.md5("\n".join(sorted(set(ids))).encode("utf-8")).hexdigest()


NOT_TRAINED = {"libinjection", "labelling_rules", "crs_pl1", "crs_pl2", "crs_pl3", "crs_pl4"}


def key_of_cell(cell, h):
    if h["source_stage"] == "P06":
        return "prop_markers" if bool(h["use_markers"]) else "prop"
    if cell.startswith("markers_"):
        return "markers"
    return "text"


def scope_of(cell, seed, h):
    if cell in NOT_TRAINED:
        return "none"
    ob, pr_ = bool(h["aug_obfuscation"]), bool(h["aug_prefix"])
    return "corpus" if not (ob or pr_) else f"aug_obf{int(ob)}_pre{int(pr_)}_seed{seed}"


def run(argv: list[str]) -> None:
    """P13: score the 52 rows of the OOT set with the Holdout checkpoint of every cell (rationale, design 2 and 3).
usage: p13_score.py [--stages P06,P09,P10,P11] [--device cuda]. Existing prediction files are skipped."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="P06,P09,P10,P11")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--trusted-historical", action="store_true", help="load archived classical checkpoints (joblib) through laftsm.compat.historical")
    args = ap.parse_args(argv)
    OUT = PATHS.predictions_root / "P13"
    OUT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("oot", importlib.util.find_spec("laftsm.data.oot_items").origin)
    oot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oot)
    items = pd.read_csv(PATHS.stages_root / "P01" / "tables" / "T7a_oot_items.csv", keep_default_na=False)
    src_q = [q for _, q in oot.NOVEL_MALICIOUS] + list(oot.NOVEL_BENIGN)
    assert len(oot.NOVEL_MALICIOUS) == 40 and len(oot.NOVEL_BENIGN) == 12 and items["query"].tolist() == src_q, "items differ from the source file"
    assert items["label"].tolist() == [1] * 40 + [0] * 12 and items["oot_id"].is_unique
    Q, Y, IDS = src_q, items["label"].values.astype(np.int8), items["oot_id"].tolist()
    def write(cell, seed, prob, h, source_stage, extra):
        df = pd.DataFrame({"query_id": IDS, "split": "test", "label": Y, "prob": np.asarray(prob, dtype=np.float64)})
        df["pred"] = (df["prob"] >= 0.5).astype(np.int8)
        for k, v in (("stage", "P13"), ("protocol", "oot"), ("labelling", "corrected"), ("fold", "oot"), ("seed", seed), ("cell_id", cell),
                     ("checkpoint", h["checkpoint"]), ("checkpoint_md5", h["checkpoint_md5"]), ("aug_obfuscation", bool(h["aug_obfuscation"])),
                     ("aug_prefix", bool(h["aug_prefix"])), ("use_markers", bool(h["use_markers"])), ("pool_type", h["pool_type"]),
                     ("n_train_rows", int(h["n_train_rows"])), ("source_stage", source_stage)):
            df[k] = v
        p = OUT / f"oot__corrected__oot__{cell}__seed{seed}.parquet"
        df.to_parquet(p, index=False)
        (OUT / (p.stem + ".meta.json")).write_text(json.dumps({"cell_id": cell, "seed": seed, "source_stage": source_stage, "checkpoint": h["checkpoint"],
                                                               "checkpoint_md5": h["checkpoint_md5"], **extra,
                                                               "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1), encoding="utf-8")
        print("done", cell, seed, flush=True)
    ft_cache = {}
    for stage in args.stages.split(","):
        for f in sorted((PATHS.predictions_root / stage).glob("holdout__corrected__holdout__*.parquet")):
            h = pd.read_parquet(f).iloc[0]
            cell, seed = h["cell_id"], int(h["seed"])
            if seed not in CORE + [0] or (OUT / f"oot__corrected__oot__{cell}__seed{seed}.parquet").exists():
                continue
            ck = PATHS.recorded(h["checkpoint"])
            meta = json.loads((ck.parent / "meta.json").read_text("utf-8"))
            md5 = md5_file(ck)
            assert md5 == h["checkpoint_md5"] == meta["checkpoint_md5"], (f.name, "checkpoint md5")
            assert meta["cell_id"] == cell and int(meta["seed"]) == seed and meta["protocol"] == "holdout", (f.name, "meta")
            extra = {"checkpoint_md5_at_load": md5}
            if stage == "P06":
                from gensim.models import FastText
                from laftsm.models import fasttext_embedder as fte, tokeniser
                from laftsm.models.mlp_classifier import ModelWrapper
                from laftsm.training import trainer
                if meta["fasttext_file"] not in ft_cache:
                    ft_cache.clear()
                    ft_cache[meta["fasttext_file"]] = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
                tk = tokeniser.tokenize_dataframe(Q)
                X, M = fte.get_sequence_matrix(tk, ft_cache[meta["fasttext_file"]]), fte.build_padding_mask(tk)
                c = trainer.load_checkpoint(str(ck), device=args.device)
                w = ModelWrapper(c["pooler"], c["mlp"], device=args.device)
                mk = None
                if w.uses_markers:
                    mask = meta.get("marker_feature_mask")
                    mk = extract_marker_features(Q, feature_mask=list(mask)) if mask else extract_marker_features(Q)
                p = np.asarray(w.predict_proba(X, M, markers_np=mk), dtype=np.float64).reshape(-1)
                extra["fasttext_file"] = meta["fasttext_file"]
            elif stage in ("P09", "P10"):
                if meta.get("seed_free"):
                    m = classical_cells.build(cell, 0)
                else:
                    if ck.suffix == ".skops":
                        m = classical_cells.load(ck)
                    elif args.trusted_historical:
                        from laftsm.compat.historical import load_trusted
                        m = load_trusted(ck, h["checkpoint_md5"])
                    else:
                        raise SystemExit(f"{ck}: archived classical checkpoint; pass --trusted-historical to load it")
                p = np.asarray(m.predict_proba(pd.Series(Q)), dtype=np.float64)
            else:
                from laftsm.models.transformer_classifier import load_transformer
                w = load_transformer(ck, device=args.device)
                p = np.asarray(w.predict_proba(Q), dtype=np.float64)
                del w
            assert p.shape == (52,) and np.isfinite(p).all()
            write(cell, seed, p, h, stage, extra)
    # CRS: the stored statuses of P10
    if "P10" in args.stages.split(","):
        import hashlib
        for lvl in (1, 2, 3, 4):
            cell = f"crs_pl{lvl}"
            if (OUT / f"oot__corrected__oot__{cell}__seed0.parquet").exists():
                continue
            s = pd.read_parquet(PATHS.output / "work" / "crs" / f"crs_pl{lvl}_status.parquet")
            s = s[s["part"] == "oot"].set_index("query_id")
            key = [hashlib.md5(q.encode("utf-8")).hexdigest() for q in Q]
            assert len(s) == 52 and set(key) == set(s.index) and (s.loc[key, "label"].values == Y).all()
            h = pd.read_parquet(PATHS.predictions_root / "P10crs" / f"holdout__corrected__holdout__{cell}__seed0.parquet").iloc[0]
            write(cell, 0, (s.loc[key, "status"].values == 403).astype(np.float64), h, "P10crs", {"status_file": f"out/crs/crs_pl{lvl}_status.parquet"})
    print("END", flush=True)


def tables() -> None:
    """P13 tables from the prediction files of preds/P13 and the P01 item table."""
    it = pd.read_csv(PATHS.stages_root / "P01" / "tables" / "T7a_oot_items.csv", keep_default_na=False).set_index("oot_id")
    it["rule_unmatched"] = it["rule_unmatched"].astype(str).str.lower() == "true"
    MARK = lambda c: c in CIRC or c.startswith("markers_")
    runs = []
    P = {}
    for f in sorted((PATHS.predictions_root / "P13").glob("*.parquet")):
        d = pd.read_parquet(f).set_index("query_id").loc[it.index]
        cell, seed = d["cell_id"].iloc[0], int(d["seed"].iloc[0])
        P[(cell, seed)] = d
        hit = d["pred"].values == 1
        mal, ben = (it["label"] == 1).values, (it["label"] == 0).values
        un = it["rule_unmatched"].values
        r = {"cell_id": cell, "seed": seed, "source_stage": d["source_stage"].iloc[0], "seed_free": seed == 0,
             "defined_by_rules_or_markers_alone": MARK(cell)}
        for name, sel in (("all", mal), ("rule_matched", mal & ~un), ("rule_unmatched", mal & un)):
            k, n = int(hit[sel].sum()), int(sel.sum())
            lo, hi = clopper_pearson(k, n)
            r.update({f"n_{name}": n, f"detected_{name}": k, f"dr_{name}": k / n, f"dr_{name}_lo": lo, f"dr_{name}_hi": hi})
        for cat in ("oob", "json_nosql", "stored", "compound"):
            c = (it["category"] == cat).values
            for name, sel in (("", c), ("_rule_matched", c & ~un), ("_rule_unmatched", c & un)):
                r[f"n_{cat}{name}"], r[f"detected_{cat}{name}"] = int(sel.sum()), int(hit[sel].sum())
        r["n_hard_benign"], r["hard_benign_flagged"] = int(ben.sum()), int(hit[ben].sum())
        for name, sel in (("rule_matched", ben & ~un), ("rule_unmatched", ben & un)):
            r[f"n_hard_benign_{name}"], r[f"hard_benign_flagged_{name}"] = int(sel.sum()), int(hit[sel].sum())
        runs.append(r)
    by = pd.DataFrame(runs)
    by.to_csv(T / "oot_by_run.csv", index=False)
    num = [c for c in by.columns if c.startswith(("dr_", "detected_", "hard_benign_flagged")) and not c.endswith(("_lo", "_hi"))]
    g = by.groupby(["cell_id", "source_stage", "seed_free", "defined_by_rules_or_markers_alone"], sort=False)
    core = g[num].mean().add_suffix("_mean").join(g[num].std(ddof=1).add_suffix("_sd")).join(g["seed"].nunique().rename("n_seeds")).reset_index()
    for c in ("n_all", "n_rule_matched", "n_rule_unmatched", "n_hard_benign"):
        core[c] = int(by[c].iloc[0])
    core.to_csv(T / "oot_core_seeds.csv", index=False)
    cells = list(core["cell_id"])
    rows = []
    for oid, x in it.iterrows():
        r = {"oot_id": oid, "category": x["category"], "label": int(x["label"]), "rule_unmatched": bool(x["rule_unmatched"]), "markers_fired": x["markers_fired"]}
        for c in cells:
            r[c] = int(sum(int(P[k].loc[oid, "pred"]) for k in P if k[0] == c))
        rows.append(r)
    pi = pd.DataFrame(rows)
    pi.to_csv(T / "oot_items_seeds_flagging_by_cell.csv", index=False)
    nseed = {c: sum(1 for k in P if k[0] == c) for c in cells}
    hb = [{"oot_id": r["oot_id"], "rule_unmatched": r["rule_unmatched"], "query": it.loc[r["oot_id"], "query"],
           "cells_flagging_in_every_seed": "|".join(c for c in cells if r[c] == nseed[c]), "cells_flagging_in_some_seeds": "|".join(c for c in cells if 0 < r[c] < nseed[c]),
           "n_cells_flagging_in_any_seed": sum(r[c] > 0 for c in cells), "n_cells": len(cells)} for r in rows if r["label"] == 0]
    pd.DataFrame(hb).to_csv(T / "hard_benign_flagged_by.csv", index=False)
    sd = []
    for c in cells:
        ks = sorted(k[1] for k in P if k[0] == c)
        same = sum(bool(np.array_equal(P[(c, a)]["prob"].values, P[(c, b)]["prob"].values)) for i, a in enumerate(ks) for b in ks[i + 1:])
        sd.append({"cell_id": c, "seeds": len(ks), "pairs_with_identical_probabilities": same, "distinct_checkpoint_md5": len({P[(c, k)]["checkpoint_md5"].iloc[0] for k in ks})})
    pd.DataFrame(sd).to_csv(T / "seed_distinctness.csv", index=False)
    decl = set()
    for stage in ("P06", "P09", "P10", "P11"):
        for f in (PATHS.predictions_root / stage).glob("holdout__corrected__holdout__*.parquet"):
            cell, seed = f.stem.split("__")[3], int(f.stem.split("__")[4][4:])
            if seed in CORE + [0]:
                decl.add((cell, seed))
    decl |= {(f"crs_pl{i}", 0) for i in (1, 2, 3, 4)}
    (T / "completeness.json").write_text(json.dumps({"declared": len(decl), "present": len(decl & set(P)), "extra": len(set(P) - decl), "missing": sorted(map(list, decl - set(P))),
                                                     "cells": len(cells), "p11_holdout_files": len(list((PATHS.predictions_root / "P11").glob("holdout__*.parquet")))}, indent=1), encoding="utf-8")
    print("runs", len(by), "declared", len(decl))


def overlap_tables() -> None:
    """Supplementary tables of P13, from the prediction files of predictions/P13, the P01 item table, the corpus index of
the primary labelling, the corrected labeller and, for the augmented cells, the augmented training sets regenerated
with the same augmentation code (data only; no model is trained or scored). Writes, under stages/P13/tables/:
- oot_items_labelling_and_overlap.csv: per item, the original-rule columns of P01 beside the verdict of the corrected
  labeller (matches_no_rule_corrected: the corrected labeller falls through), markers fired, the token input of
  LAFT-SM (the first MAX_SEQ_LEN tokens), and per INPUT KEY the within-set group (within the label) and whether a
  corpus row (training split, or any split) has the same key. Input keys:
    prop_markers  token proportions after truncation and the eight markers (P01 prop_marker_key): LAFT cells with markers;
    prop          token proportions after truncation (P01 prop_key; the pooled-input class): LAFT cells without
                  markers (the pooling of LAFT-SM has no position term);
    markers       the eight marker bits: the marker-only cells;
    text          the exact text (md5, the query_id of the corpus): every other cell;
    n1, tok, text_lower: variants, post hoc, descriptive (the token sequence with and without the markers, P01 n1_key
                  and tok_key; MiniLM and the TF-IDF vectoriser lowercase the text);
  plus the largest Jaccard similarity (token 3-shingles of P01) to a training row;
- oot_overlap_by_category.csv: per label and category (n1 key);
- oot_labelling_crosstab.csv; corpus_rows_by_family.csv: malicious corpus rows per family, labelling and split;
- augmented_training_sets.csv: per augmentation recipe and seed, the training set regenerated from the corpus
  training rows with the same augmentation code and the seed of the run; its row count and the md5 of its sorted
  distinct ids against meta.json of a checkpoint trained on it;
- oot_items_in_training_by_scope.csv: per item, input key and training scope (corpus training rows, or those plus the
  augmented rows of a recipe and seed), whether a training row has the same key;
- oot_effective_sizes_by_input_type.csv: per input key and scope, items, distinct inputs and distinct inputs not in
  training, with the cells that read that input under that scope;
- oot_subsets_by_run.csv / oot_subsets_core_seeds.csv: per run (and per cell over seeds), k of n with a Clopper-Pearson
  95% interval for every subset of three schemes: original_rules (P01 column rule_unmatched; pre-registered),
  primary_labelling (defined before the results were seen, added to the tables afterwards) and posthoc_overlap
  (post hoc, descriptive; keyed on the input key and training scope of the cell);
- cell_agreement_posthoc.csv; inputs_md5.csv; package_versions.csv; scoring_runs.csv (with the device of the command
  and the environment line of each log); pred_metadata_values.csv."""
    it = pd.read_csv(PATHS.stages_root / "P01" / "tables" / "T7a_oot_items.csv", keep_default_na=False)
    it["rule_unmatched"] = it["rule_unmatched"].astype(str).str.lower() == "true"
    ix = pd.read_parquet(PATHS.data / "labelling_corrected" / "corpus_index.parquet")
    MK = list(mf.FEATURE_NAMES)
    o = it[["oot_id", "category", "label", "rules_matched", "rule_unmatched", "markers_fired"]].rename(
        columns={"rules_matched": "rules_matched_original", "rule_unmatched": "rule_unmatched_original"})
    o["rules_matched_original"] = o["rules_matched_original"].replace("", "none")
    o["matched_only_by_original_obfuscated_rule"] = it["rules_matched"] == "Obfuscated"
    fr = [CL.assign_with_rule(q) for q in it["query"]]
    o["family_primary"] = [f for f, _ in fr]
    o["rule_fired_primary"] = [r for _, r in fr]
    o["matches_no_rule_corrected"] = o["rule_fired_primary"] == "fall-through"
    marks = mf.extract_marker_features(it["query"].tolist())
    o["n_markers_fired"] = [int(np.asarray(m).astype(bool).sum()) for m in marks]
    assert (o["n_markers_fired"] == [len([x for x in s.split("|") if x]) for s in it["markers_fired"]]).all(), "markers differ from P01"
    toks = [tokenize_sql(q) for q in it["query"]]
    IK = keys_of(it["query"].tolist(), toks, marks)
    n1 = IK["n1"]
    assert n1 == it["n1_key"].tolist(), "n1 key differs from P01"
    tok = IK["tok"]
    o["n1_key"] = n1
    first = {}
    for oid, k in zip(o["oot_id"], n1):
        first.setdefault(k, oid)
    o["model_input_group"] = [first[k] for k in n1]
    o["model_input_duplicate_within_set"] = o["n1_key"].duplicated(keep=False)
    o["first_of_model_input_group"] = o["model_input_group"] == o["oot_id"]
    o["exact_text_duplicate_within_set"] = it["query"].duplicated(keep=False)
    cnt = ix.groupby(["n1_key", "split", "label"]).size()
    tcnt = ix.groupby(["tok_key", "split", "label"]).size()
    for sp in ("train", "val", "test"):
        for lab, ln in ((0, "benign"), (1, "malicious")):
            o[f"model_input_rows_{sp}_{ln}"] = [int(cnt.get((k, sp, lab), 0)) for k in n1]
    o["token_input_rows_train_benign"] = [int(tcnt.get((k, "train", 0), 0)) for k in tok]
    o["token_input_rows_train_malicious"] = [int(tcnt.get((k, "train", 1), 0)) for k in tok]
    o["model_input_in_training"] = (o["model_input_rows_train_benign"] + o["model_input_rows_train_malicious"]) > 0
    o["model_input_in_corpus"] = o[[c for c in o.columns if c.startswith("model_input_rows_")]].sum(axis=1) > 0
    for col, fam in (("family_primary", "family"), ("family_original", "family_original")):
        g = ix[(ix["split"] == "train") & (ix["label"] == 1)].groupby("n1_key")[fam].agg(lambda s: "|".join(sorted(set(s))))
        o[f"training_malicious_same_input_{col}"] = [g.get(k, "") for k in n1]
    tr = ix[ix["split"] == "train"].reset_index(drop=True)
    tr_toks = [tokenize_sql(q) for q in tr["query"]]
    best, arg = A.nearest_jaccard(toks, tr_toks)[:2]
    o["max_jaccard_to_training"] = best
    o["nearest_training_query_id"] = tr.loc[arg, "query_id"].to_numpy()
    o["nearest_training_label"] = tr.loc[arg, "label"].to_numpy()
    o["nearest_training_family_primary"] = tr.loc[arg, "family"].to_numpy()
    o["max_jaccard_to_corpus_p01"] = it["max_jaccard_to_corpus"].astype(float)
    o["n_laft_tokens"] = [len(t[:MAX_SEQ_LEN]) for t in toks]
    o["laft_token_input"] = [" ".join("".join(ch if ch.isprintable() else f"\\x{ord(ch):02x}" for ch in x) for x in t[:MAX_SEQ_LEN]) for t in toks]
    CK = {"n1": ix["n1_key"].tolist(), "tok": ix["tok_key"].tolist(),
          "markers": ["".join(str(int(v)) for v in r) for r in ix[[f"m_{n}" for n in MK]].to_numpy()],
          "text": ix["query_id"].tolist(), "text_lower": [md5s(q.lower()) for q in ix["query"]],
          "prop": ix["prop_key"].tolist(), "prop_markers": ix["prop_marker_key"].tolist()}
    assert CK["text"] == [md5s(q) for q in ix["query"]], "query_id is not the md5 of the text"
    ctr = (ix["split"] == "train").to_numpy()
    for K in KEYS:
        o[f"key_{K}"] = IK[K]
        fst = {}
        for oid, lab, k in zip(o["oot_id"], o["label"], IK[K]):
            fst.setdefault((lab, k), oid)
        o[f"group_{K}"] = [fst[(lab, k)] for lab, k in zip(o["label"], IK[K])]
        o[f"first_of_group_{K}"] = o[f"group_{K}"] == o["oot_id"]
        trk, alk = {k for k, t_ in zip(CK[K], ctr) if t_}, set(CK[K])
        o[f"in_training_{K}"] = [k in trk for k in IK[K]]
        o[f"in_corpus_{K}"] = [k in alk for k in IK[K]]
        if K == "markers":
            mc = Counter((k, int(lb)) for k, t_, lb in zip(CK[K], ctr, ix["label"]) if t_)
            o["marker_vector_rows_train_benign"] = [mc.get((k, 0), 0) for k in IK[K]]
            o["marker_vector_rows_train_malicious"] = [mc.get((k, 1), 0) for k in IK[K]]
        if K in ("prop", "prop_markers"):
            # the training rows in the pooled-input class of each item (positions in corpus_index.parquet, from 0)
            pos = {}
            for i_, (k, t_, lb) in enumerate(zip(CK[K], ctr, ix["label"])):
                if t_:
                    pos.setdefault((k, int(lb)), []).append(i_)
            o[f"{K}_rows_train_benign"] = [len(pos.get((k, 0), [])) for k in IK[K]]
            o[f"{K}_rows_train_malicious"] = [len(pos.get((k, 1), [])) for k in IK[K]]
            o[f"{K}_train_malicious_positions"] = ["|".join(str(x) for x in pos.get((k, 1), [])) for k in IK[K]]
    assert (o["first_of_group_n1"] == o["first_of_model_input_group"]).all() and (o["in_training_n1"] == o["model_input_in_training"]).all()
    o.to_csv(T / "oot_items_labelling_and_overlap.csv", index=False)
    split = splits.load_split("corrected")
    train0 = split.train
    id0 = [md5s(q) for q in train0["query"]]
    assert set(id0) == {q for q, t_ in zip(CK["text"], ctr) if t_}, "training rows of the split differ from the corpus index"
    pos = {q: i for i, q in enumerate(CK["text"])}
    metas = {}
    for mp in sorted((PATHS.models_root / "P06").glob("*/seed*/holdout__corrected__holdout/meta.json")):
        m = json.loads(mp.read_text("utf-8"))
        a = m["augmentation"]
        metas.setdefault((bool(a["obfuscation"]), bool(a["prefix"]), int(m["seed"])), (mp, m))
    SCOPE_KEYS, aug_rows = {}, []
    SCOPE_KEYS["corpus"] = {K: {CK[K][pos[q]] for q in id0} for K in KEYS}
    mp0, m0 = metas[(False, False, 42)]
    aug_rows.append({"scope": "corpus", "aug_obfuscation": False, "aug_prefix": False, "seed": "", "rows": len(id0), "distinct_ids": len(set(id0)),
                     "set_md5": md5_ids(id0), "meta_file": PATHS.relative(mp0).replace("\\", "/"), "meta_training_rows": m0["training_rows"],
                     "meta_training_set_md5": m0["training_set_md5"], "rows_not_in_corpus_training": 0})
    aug_rows[-1]["matches_meta"] = aug_rows[-1]["rows"] == m0["training_rows"] and aug_rows[-1]["set_md5"] == m0["training_set_md5"]
    for ob, pr_ in ((True, False), (False, True), (True, True)):
        for seed in CORE:
            d = train0
            if ob:
                d = obf_mod.augment_with_structural_obfuscation(d, fraction=float(config.AUG_OBFUSCATION_FRACTION), seed=seed)
            if pr_:
                d = pre_mod.augment_with_adversarial_prefix(d, fraction=float(config.AUG_PREFIX_FRACTION), seed=seed)
            q_ = d["query"].tolist()
            ids = [md5s(q) for q in q_]
            new = sorted({q for q, i in zip(q_, ids) if i not in pos or not ctr[pos[i]]})
            nk = keys_of(new) if new else {K: [] for K in KEYS}
            sc = f"aug_obf{int(ob)}_pre{int(pr_)}_seed{seed}"
            SCOPE_KEYS[sc] = {K: SCOPE_KEYS["corpus"][K] | set(nk[K]) for K in KEYS}
            mp, m = metas[(ob, pr_, seed)]
            r = {"scope": sc, "aug_obfuscation": ob, "aug_prefix": pr_, "seed": seed, "rows": len(ids), "distinct_ids": len(set(ids)), "set_md5": md5_ids(ids),
                 "meta_file": PATHS.relative(mp).replace("\\", "/"), "meta_training_rows": m["training_rows"], "meta_training_set_md5": m["training_set_md5"],
                 "rows_not_in_corpus_training": len(new)}
            r["matches_meta"] = r["rows"] == m["training_rows"] and r["set_md5"] == m["training_set_md5"]
            aug_rows.append(r)
            print(sc, r["rows"], r["matches_meta"], flush=True)
    SCOPE_KEYS["none"] = {K: set() for K in KEYS}
    sc_rows = []
    for sc, kk in SCOPE_KEYS.items():
        for K in KEYS:
            for oid, k in zip(o["oot_id"], IK[K]):
                sc_rows.append({"oot_id": oid, "input_key": K, "scope": sc, "in_training": k in kk[K]})
    pd.DataFrame(sc_rows).to_csv(T / "oot_items_in_training_by_scope.csv", index=False)
    INTR = {(r["input_key"], r["scope"], r["oot_id"]): r["in_training"] for r in sc_rows}
    P = {}
    for f in sorted((PATHS.predictions_root / "P13").glob("*.parquet")):
        d = pd.read_parquet(f).set_index("query_id").loc[o["oot_id"]]
        P[(d["cell_id"].iloc[0], int(d["seed"].iloc[0]))] = d
    RUNKEY = {k: (key_of_cell(k[0], d.iloc[0]), scope_of(k[0], k[1], d.iloc[0])) for k, d in P.items()}
    mal, ben = (o["label"] == 1).values, (o["label"] == 0).values
    uo, up = o["rule_unmatched_original"].values, o["matches_no_rule_corrected"].values
    cat = o["category"].values
    SUB = []
    for scheme, un in (("original_rules", uo), ("primary_labelling", up)):
        SUB += [(scheme, "all", 1, mal), (scheme, "rule_matched", 1, mal & ~un), (scheme, "rule_unmatched", 1, mal & un)]
        for c in CATS:
            SUB += [(scheme, c, 1, cat == c), (scheme, f"{c}_rule_matched", 1, (cat == c) & ~un), (scheme, f"{c}_rule_unmatched", 1, (cat == c) & un)]
        SUB += [(scheme, "hard_benign", 0, ben), (scheme, "hard_benign_rule_matched", 0, ben & ~un), (scheme, "hard_benign_rule_unmatched", 0, ben & un)]
    def posthoc_subs(K, sc):
        dist = o[f"first_of_group_{K}"].values
        intr = np.array([INTR[(K, sc, i)] for i in o["oot_id"]])
        incorp = o[f"in_corpus_{K}"].values
        return [("distinct_inputs", 1, mal & dist), ("input_not_in_training", 1, mal & ~intr), ("distinct_input_not_in_training", 1, mal & dist & ~intr),
                ("distinct_input_not_in_corpus", 1, mal & dist & ~incorp), ("rule_unmatched_original_distinct_not_in_training", 1, mal & uo & dist & ~intr),
                ("rule_unmatched_primary_distinct_not_in_training", 1, mal & up & dist & ~intr), ("hard_benign_distinct_inputs", 0, ben & dist),
                ("hard_benign_input_not_in_training", 0, ben & ~intr), ("hard_benign_distinct_input_not_in_training", 0, ben & dist & ~intr)]
    rows = []
    for (cell, seed), d in P.items():
        hit = d["pred"].values == 1
        K, sc = RUNKEY[(cell, seed)]
        for scheme, sub, lab, sel in SUB + [("posthoc_overlap", a, b, c) for a, b, c in posthoc_subs(K, sc)]:
            k, n = int(hit[sel].sum()), int(sel.sum())
            lo, hi = clopper_pearson(k, n)
            rows.append({"cell_id": cell, "seed": seed, "source_stage": d["source_stage"].iloc[0], "seed_free": seed == 0, "scheme": scheme, "subset": sub,
                         "label": lab, "posthoc_descriptive": scheme == "posthoc_overlap", "added_at_d4_after_results": scheme != "original_rules",
                         "definition_fixed_before_results": scheme != "posthoc_overlap",
                         "input_key": K if scheme == "posthoc_overlap" else "", "training_scope": sc if scheme == "posthoc_overlap" else "",
                         "n": n, "k": k, "rate": k / n if n else float("nan"), "ci_lo": lo, "ci_hi": hi})
    br = pd.DataFrame(rows)
    br.to_csv(T / "oot_subsets_by_run.csv", index=False)
