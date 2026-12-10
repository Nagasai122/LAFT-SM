"""Data audit of the merged corpus (stage P01): corpus index, evaluation masks and tables T1 to T7.

Reads the raw inputs and the merged corpus built from them. Writes the corpus index, the evaluation mask and the
audit tables. Trains nothing. configure() re-targets the audit at another family labelling (laftsm.labelling.relabel).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sqlglot

from laftsm import runtime
from laftsm.config import LOAO_FAMILIES, MAX_SEQ_LEN, SEED, SQLI_CSV
from laftsm.data import loader
from laftsm.models import marker_features as mf
from laftsm.models.tokeniser import tokenize_sql
from laftsm.runtime import PATHS

TAB = PATHS.tables("P01")
DATA = PATHS.data
RAW = PATHS.raw
SUMMARY: dict = {}
RULES = [name for name, _ in loader._FAMILY_PATTERNS]            # 7 rules
RULE_RE = dict(loader._COMPILED_PATTERNS)                         # IGNORECASE
MARKERS = list(mf.FEATURE_NAMES)                                  # 8 markers


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def qid(q: str) -> str:
    return hashlib.md5(q.encode("utf-8")).hexdigest()


def write(df: pd.DataFrame, name: str) -> None:
    assert len(df) > 0, f"{name} is empty"
    (TAB / name).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / name, index=False)
    print(f"  wrote {name}: {len(df)} rows")


# --------------------------------------------------------------- T1 / T2
def provenance_and_duplicates() -> pd.DataFrame:
    raw_mod = pd.read_csv(RAW / "Modified_SQL_Dataset.csv")
    sp_tr = pd.read_parquet(RAW / "spider_train.parquet")
    sp_va = pd.read_parquet(RAW / "spider_val.parquet")
    spider_all = pd.concat([sp_tr, sp_va], ignore_index=True)["query"].astype(str)
    merged = pd.read_csv(SQLI_CSV, encoding="utf-8")

    chain = {
        "raw_modified_sql_rows": len(raw_mod),
        "raw_modified_sql_benign": int((raw_mod["Label"] == 0).sum()),
        "raw_modified_sql_malicious": int((raw_mod["Label"] == 1).sum()),
        "raw_spider_train_rows": len(sp_tr),
        "raw_spider_val_rows": len(sp_va),
        "raw_spider_rows": len(spider_all),
        "spider_exact_duplicates_removed_by_build": int(len(spider_all) - spider_all.nunique()),
        "spider_unique": int(spider_all.nunique()),
        "merged_rows": len(merged),
        "merged_from_modified_sql": int((merged["benign_source"] == "modified_sql").sum()),
        "merged_from_spider": int((merged["benign_source"] == "spider").sum()),
    }
    chain["spider_removed_by_signature_guard"] = chain["spider_unique"] - chain["merged_from_spider"]
    chain["merged_query_is_nan_after_read_csv"] = int(merged["query"].isna().sum())

    # The cleaning steps of load_sqli_dataset(), counted one at a time (L4).
    df = merged[["query", "label", "benign_source"]].copy()
    df["query"] = df["query"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    n0 = len(df)
    df = df.dropna(subset=["query", "label"])
    chain["removed_null_query_or_label"] = n0 - len(df)
    n1 = len(df)
    df = df[df["query"].str.len() > 0]
    chain["removed_empty_query"] = n1 - len(df)
    n2 = len(df)
    df = df[df["label"].isin([0, 1])]
    chain["removed_label_not_0_1"] = n2 - len(df)
    df["label"] = df["label"].astype(int)
    chain["cleaned_rows"] = len(df)

    grp = df.groupby("query")
    sizes = grp.size()
    chain["distinct_cleaned_strings"] = int(len(sizes))
    chain["exact_duplicate_rows_removed"] = int(len(df) - len(sizes))
    chain["strings_occurring_more_than_once"] = int((sizes > 1).sum())
    nlab = grp["label"].nunique()
    conflict = nlab[nlab > 1].index
    chain["duplicate_strings_with_both_labels"] = int(len(conflict))
    nsrc = grp["benign_source"].nunique()
    chain["duplicate_strings_across_sources"] = int((nsrc > 1).sum())
    dedup = df.drop_duplicates(subset=["query"])
    chain["deduplicated_rows"] = len(dedup)
    chain["literal_nan_string_rows_after_dedup"] = int((dedup["query"] == "nan").sum())

    dup_rows = df[df["query"].isin(sizes[sizes > 1].index)].copy()
    dup_tab = (dup_rows.groupby("query")
               .agg(n=("label", "size"),
                    labels=("label", lambda s: "|".join(map(str, sorted(set(s))))),
                    sources=("benign_source", lambda s: "|".join(sorted(set(s)))),
                    first_label_kept=("label", "first"))
               .reset_index().sort_values(["labels", "n"], ascending=[False, False]))
    dup_summary = (dup_tab.groupby(["labels", "sources"])
                   .agg(distinct_strings=("n", "size"), rows=("n", "sum"))
                   .reset_index())
    write(dup_summary, "T2a_exact_duplicates_by_label_and_source.csv")
    conf = dup_tab[dup_tab["labels"] == "0|1"]
    write(conf if len(conf) else pd.DataFrame(
        [{"query": "(none)", "n": 0, "labels": "", "sources": "", "first_label_kept": ""}]),
        "T2b_conflicting_label_duplicates.csv")

    # The frozen loader, and reconciliation with the counted chain.
    split = loader.load_sqli_dataset(str(SQLI_CSV))
    parts = []
    for name in ("train", "val", "test"):
        d = getattr(split, name).copy()
        d["split"] = name
        parts.append(d)
    idx = pd.concat(parts, ignore_index=True)
    chain["loader_rows"] = len(idx)
    assert chain["loader_rows"] == chain["deduplicated_rows"], chain
    assert (chain["cleaned_rows"] == chain["merged_rows"]
            - chain["removed_null_query_or_label"] - chain["removed_empty_query"]
            - chain["removed_label_not_0_1"])
    assert chain["deduplicated_rows"] == chain["cleaned_rows"] - chain["exact_duplicate_rows_removed"]
    assert chain["merged_rows"] == chain["raw_modified_sql_rows"] + chain["merged_from_spider"]
    assert set(idx["query"]) == set(dedup["query"])

    idx["query_id"] = idx["query"].map(qid)
    assert idx["query_id"].is_unique
    idx = idx.rename(columns={"attack_family": "family"})
    SUMMARY["count_chain"] = chain
    SUMMARY["merged_csv_md5"] = md5_file(Path(SQLI_CSV))
    write(pd.DataFrame([{"step": k, "value": v} for k, v in chain.items()]),
          "T1a_count_chain.csv")

    t1b = (idx.groupby(["split", "label", "benign_source", "family"]).size()
           .rename("rows").reset_index())
    write(t1b, "T1b_rows_by_split_label_source_family.csv")
    SUMMARY["split_sizes_by_label"] = {
        s: {str(l): int(((idx["split"] == s) & (idx["label"] == l)).sum()) for l in (0, 1)}
        for s in ("train", "val", "test")}
    SUMMARY["family_by_split"] = {
        f: {s: int(((idx["split"] == s) & (idx["family"] == f)).sum())
            for s in ("train", "val", "test")}
        for f in sorted(idx.loc[idx["label"] == 1, "family"].unique())}
    return idx


# ------------------------------------------------------- N1 keys, mask
def model_input_keys(idx: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    toks = [tokenize_sql(q) for q in idx["query"]]
    marks = mf.extract_marker_features(idx["query"].tolist())
    keys = []
    for t, m in zip(toks, marks):
        s = "\x1f".join(t[:MAX_SEQ_LEN]) + "\x1e" + "".join(str(int(v)) for v in m)
        keys.append(hashlib.md5(s.encode("utf-8")).hexdigest())
    idx = idx.copy()
    idx["n1_key"] = keys
    # Token-only key: the complete model input of every cell without the
    # marker channel, and a superset condition for cells with a marker subset.
    idx["tok_key"] = [hashlib.md5("\x1f".join(t[:MAX_SEQ_LEN]).encode("utf-8")).hexdigest()
                      for t in toks]
    # Token-multiset key. Mean pooling and attention pooling have no
    # positional term, therefore the pooled vector depends on the multiset of
    # the first MAX_SEQ_LEN tokens and not on their order.
    idx["bag_key"] = [hashlib.md5("\x1f".join(sorted(t[:MAX_SEQ_LEN])).encode("utf-8")).hexdigest()
                      for t in toks]
    idx["bag_marker_key"] = [
        hashlib.md5(("\x1f".join(sorted(t[:MAX_SEQ_LEN])) + "\x1e"
                     + "".join(str(int(v)) for v in m)).encode("utf-8")).hexdigest()
        for t, m in zip(toks, marks)]
    # Token-proportion key. Both poolings are normalised sums over tokens, so
    # the pooled vector depends only on the relative frequency of each token:
    # the sequences (a, b) and (a, a, b, b) pool to the same vector. The key
    # is the multiset with every count divided by the gcd of the counts.
    import math
    from functools import reduce

    def prop(t):
        cnt = Counter(t[:MAX_SEQ_LEN])
        g = reduce(math.gcd, cnt.values()) if cnt else 1
        return "\x1f".join(f"{k}\x1d{v // g}" for k, v in sorted(cnt.items()))

    props = [prop(t) for t in toks]
    idx["prop_key"] = [hashlib.md5(x.encode("utf-8")).hexdigest() for x in props]
    idx["prop_marker_key"] = [
        hashlib.md5((x + "\x1e" + "".join(str(int(v)) for v in m)).encode("utf-8")).hexdigest()
        for x, m in zip(props, marks)]
    idx["n_tokens"] = [len(t) for t in toks]
    _long = [i for i, t in enumerate(toks) if len(t) > MAX_SEQ_LEN]
    _n_trunc = Counter(idx["prop_key"])

    def prop_untruncated(t):
        cnt = Counter(t)
        g = reduce(math.gcd, cnt.values()) if cnt else 1
        return "\x1f".join(f"{k}\x1d{v // g}" for k, v in sorted(cnt.items()))

    _full = [prop_untruncated(t) for t in toks]
    _n_full = Counter(_full)
    SUMMARY["long_rows"] = [
        {"query_id": hashlib.md5(idx["query"].iloc[i].encode("utf-8")).hexdigest(),
         "split": idx["split"].iloc[i], "label": int(idx["label"].iloc[i]),
         "n_tokens": len(toks[i]),
         "rows_in_class_truncated_key": int(_n_trunc[idx["prop_key"].iloc[i]]),
         "rows_in_class_untruncated_key": int(_n_full[_full[i]])}
        for i in _long]
    SUMMARY["token_length"] = {
        "max_seq_len": int(MAX_SEQ_LEN),
        "rows_longer_than_max_seq_len": int(sum(len(t) > MAX_SEQ_LEN for t in toks)),
        "max_tokens": int(max(len(t) for t in toks)),
        "rows_with_no_token": int(sum(len(t) == 0 for t in toks))}
    for j, name in enumerate(MARKERS):
        idx[f"m_{name}"] = marks[:, j].astype(np.int8)
    return idx, toks


def loao_parts(idx: pd.DataFrame, family: str):
    held = (idx["label"] == 1) & (idx["family"] == family)
    train = idx[(idx["split"] == "train") & ~held]
    val = idx[(idx["split"] == "val") & ~held]
    test = idx[(idx["split"] == "test") & (held | (idx["label"] == 0))]
    return train, val, test


def evaluation_mask(idx: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mixed_stats = {}
    folds = [("Holdout", "holdout")] + [("LOAO", f) for f in LOAO_FAMILIES]
    for protocol, fold in folds:
        if protocol == "Holdout":
            train = idx[idx["split"] == "train"]
            val = idx[idx["split"] == "val"]
            test = idx[idx["split"] == "test"]
        else:
            train, val, test = loao_parts(idx, fold)
        tr = set(zip(train["n1_key"], train["label"]))
        va = set(zip(val["n1_key"], val["label"]))
        tr_tok = set(zip(train["tok_key"], train["label"]))
        tr_bag = set(zip(train["bag_key"], train["label"]))
        tr_bagm = set(zip(train["bag_marker_key"], train["label"]))
        tr_prop = set(zip(train["prop_key"], train["label"]))
        tr_propm = set(zip(train["prop_marker_key"], train["label"]))
        tr_prop_mal = set(train.loc[train["label"] == 1, "prop_key"])
        tr_prop_ben = set(train.loc[train["label"] == 0, "prop_key"])
        va_prop_mal = set(val.loc[val["label"] == 1, "prop_key"])
        mixed = tr_prop_mal & tr_prop_ben
        in_mixed_tr = train["prop_key"].isin(mixed)
        mixed_stats[(protocol, fold)] = {
            "mixed_class_inputs": len(mixed),
            "training_rows_benign_in_them": int((in_mixed_tr & (train["label"] == 0)).sum()),
            "training_rows_malicious_in_them": int((in_mixed_tr & (train["label"] == 1)).sum()),
            "training_rows": int(len(train))}
        if protocol == "Holdout":
            ex_rows = []
            for key in sorted(mixed):
                g = train[train["prop_key"] == key]
                ben = sorted(g.loc[g["label"] == 0, "query"])
                mal_ = g[g["label"] == 1].sort_values("query")
                for i in range(min(8, len(ben), len(mal_))):
                    ex_rows.append({
                        "prop_key": key[:8],
                        "tokens": " ".join(tokenize_sql(ben[i])[:MAX_SEQ_LEN]),
                        "benign_training_rows_in_class": len(ben),
                        "malicious_training_rows_in_class": len(mal_),
                        "benign_raw_text": ben[i],
                        "malicious_raw_text": mal_["query"].iloc[i],
                        "malicious_family": mal_["family"].iloc[i]})
            # ten pairs: one per class first, then second pairs in key order
            noise = idx[(idx["label"] == 1) & idx["prop_key"].isin(mixed)].copy()
            noise["tokens"] = [" ".join(tokenize_sql(q)[:MAX_SEQ_LEN]) for q in noise["query"]]
            noise["benign_training_rows_in_class"] = noise["prop_key"].map(
                train[train["label"] == 0].groupby("prop_key").size()).astype(int)
            noise = noise.sort_values(["split", "tokens", "query"])
            write(noise[["split", "query_id", "family", "tokens",
                         "benign_training_rows_in_class", "query"]],
                  "T2p_malicious_rows_in_mixed_class_inputs.csv")
            SUMMARY["malicious_rows_in_mixed_class_inputs"] = {
                k: int(v) for k, v in noise["split"].value_counts().items()}
            # ten pairs: the i-th pair of every class before any (i+1)-th pair
            rank, seen = [], Counter()
            for r in ex_rows:
                rank.append((seen[r["prop_key"]], r["prop_key"]))
                seen[r["prop_key"]] += 1
            order = sorted(range(len(ex_rows)), key=lambda j: rank[j])
            write(pd.DataFrame([ex_rows[j] for j in order][:10]),
                  "T2n_mixed_class_example_pairs.csv")
        if protocol == "LOAO":
            assert not ((train["label"] == 1) & (train["family"] == fold)).any()
        for q, k, tk, bk, bmk, pk, pmk, l, fam, src in zip(
                test["query_id"], test["n1_key"], test["tok_key"], test["bag_key"],
                test["bag_marker_key"], test["prop_key"], test["prop_marker_key"],
                test["label"], test["family"], test["benign_source"]):
            rows.append({
                "protocol": protocol, "fold": fold, "query_id": q, "label": int(l),
                "family": fam, "benign_source": src,
                "dup_train_same_label": (k, l) in tr,
                "dup_train_opposite_label": (k, 1 - l) in tr,
                "dup_val_same_label": (k, l) in va,
                "dup_train_same_label_tokens_only": (tk, l) in tr_tok,
                "dup_train_opposite_label_tokens_only": (tk, 1 - l) in tr_tok,
                "dup_train_same_label_token_multiset": (bk, l) in tr_bag,
                "dup_train_same_label_multiset_and_markers": (bmk, l) in tr_bagm,
                "dup_train_same_label_token_proportions": (pk, l) in tr_prop,
                "dup_train_same_label_proportions_and_markers": (pmk, l) in tr_propm,
                "dup_train_opposite_label_token_multiset": (bk, 1 - l) in tr_bag,
                "dup_train_opposite_label_token_proportions": (pk, 1 - l) in tr_prop,
                # second route to the LOAO flag of author decision Q-06: the key
                # occurs among the malicious training rows of the fold
                "_prop_in_malicious_train": pk in tr_prop_mal,
                "_prop_in_malicious_val": pk in va_prop_mal,
                "in_mixed_class_input": pk in mixed,
            })
    mask = pd.DataFrame(rows)
    # masked: the rule of author decision Q-02 (tokens and marker vector).
    # masked_tokens_only: same-label match on the token sequence alone.
    mask["masked"] = mask["dup_train_same_label"]
    mask["masked_tokens_only"] = mask["dup_train_same_label_tokens_only"]
    assert not (mask["masked"] & ~mask["masked_tokens_only"]).any()
    # masked_token_multiset: same-label match on the token multiset alone. It
    # contains the two masks above and every multiset-and-marker match.
    mask["masked_token_multiset"] = mask["dup_train_same_label_token_multiset"]
    assert not (mask["masked_tokens_only"] & ~mask["masked_token_multiset"]).any()
    assert not (mask["dup_train_same_label_multiset_and_markers"]
                & ~mask["masked_token_multiset"]).any()
    assert not (mask["masked"] & ~mask["dup_train_same_label_multiset_and_markers"]).any()
    # masked_token_proportions: the widest identity mask; it contains every
    # other mask and match column of this file.
    mask["masked_token_proportions"] = mask["dup_train_same_label_token_proportions"]
    for col in ("masked_token_multiset", "dup_train_same_label_proportions_and_markers"):
        assert not (mask[col] & ~mask["masked_token_proportions"]).any(), col
    assert not (mask["dup_train_same_label_multiset_and_markers"]
                & ~mask["dup_train_same_label_proportions_and_markers"]).any()
    mask["proportions_and_markers_identical_not_masked"] = (
        mask["dup_train_same_label_proportions_and_markers"] & ~mask["masked"])
    mask["multiset_and_markers_identical_not_masked"] = (
        mask["dup_train_same_label_multiset_and_markers"] & ~mask["masked"])
    mask["multiset_identical_not_masked_tokens_only"] = (
        mask["masked_token_multiset"] & ~mask["masked_tokens_only"])
    mask["masked_and_opposite"] = mask["masked"] & mask["dup_train_opposite_label"]
    mask["opposite_only_retained"] = ~mask["masked"] & mask["dup_train_opposite_label"]

    # ---- primary mask and LOAO input-disjoint subset (author decisions Q-04 to Q-06, Q-12)
    mask["primary_masked"] = mask["masked_token_proportions"]
    held_out = (mask["protocol"] == "LOAO") & (mask["label"] == 1)
    assert (mask.loc[held_out, "family"] == mask.loc[held_out, "fold"]).all()
    assert (mask.loc[held_out, "_prop_in_malicious_train"]
            == mask.loc[held_out, "primary_masked"]).all()
    mask["loao_input_disjoint"] = pd.array(
        [(not m) if h else pd.NA for m, h in zip(mask["primary_masked"], held_out)],
        dtype="boolean")
    # Supplementary sensitivity check (author decision Q-18): the class holds no
    # training row of the fold, of either class.
    mask["loao_input_disjoint_strict"] = pd.array(
        [(not m and not o) if h else pd.NA for m, o, h in zip(
            mask["primary_masked"], mask["dup_train_opposite_label_token_proportions"], held_out)],
        dtype="boolean")
    mask["_disjoint_but_in_malicious_val"] = (
        held_out & ~mask["primary_masked"] & mask["_prop_in_malicious_val"])
    val_hits = mask[held_out].groupby("fold")["_disjoint_but_in_malicious_val"].sum()
    mask = mask.drop(columns=["_prop_in_malicious_train", "_prop_in_malicious_val",
                              "_disjoint_but_in_malicious_val"])
    mask["label_contradiction_retained"] = (
        ~mask["primary_masked"] & mask["dup_train_opposite_label_token_proportions"])
    opp_cols = {"masked": "dup_train_opposite_label",
                "masked_tokens_only": "dup_train_opposite_label_tokens_only",
                "masked_token_multiset": "dup_train_opposite_label_token_multiset",
                "masked_token_proportions": "dup_train_opposite_label_token_proportions"}
    rows_k = []
    for (protocol, fold, label), g in mask.groupby(["protocol", "fold", "label"]):
        for mcol, ocol in opp_cols.items():
            rows_k.append({
                "protocol": protocol, "fold": fold, "label": label, "mask": mcol,
                "primary": mcol == "masked_token_proportions",
                "test_rows": len(g), "flagged": int(g[mcol].sum()),
                "retained": int((~g[mcol]).sum()),
                "opposite_class_match": int(g[ocol].sum()),
                "opposite_class_match_and_flagged": int((g[ocol] & g[mcol]).sum()),
                "label_contradictions_retained": int((g[ocol] & ~g[mcol]).sum())})
    tk_ = pd.DataFrame(rows_k)
    write(tk_, "T2k_masks_and_label_contradictions.csv")
    nov = mask[held_out].groupby("fold").agg(
        held_out_malicious_rows=("primary_masked", "size"),
        flagged_class_holds_malicious_training_row=("primary_masked", "sum"),
        input_disjoint_retained=("loao_input_disjoint", "sum"),
        input_disjoint_strict_retained=("loao_input_disjoint_strict", "sum")).reset_index()
    assert (nov["flagged_class_holds_malicious_training_row"] + nov["input_disjoint_retained"]
            == nov["held_out_malicious_rows"]).all()
    nov["input_disjoint_rows_sharing_class_with_malicious_validation_row"] = (
        nov["fold"].map(val_hits).astype(int))
    write(nov, "T2l_loao_input_disjoint_subset.csv")
    SUMMARY["loao_input_disjoint"] = {
        r.fold: {"held_out": int(r.held_out_malicious_rows),
                 "flagged": int(r.flagged_class_holds_malicious_training_row),
                 "retained": int(r.input_disjoint_retained),
                 "retained_strict": int(r.input_disjoint_strict_retained)}
        for r in nov.itertuples()}

    # ---- flagged rows that are also identical on the full marker vector
    fm = (mask[mask["label"] == 1].groupby(["protocol", "fold"]).agg(
        malicious_test_rows=("primary_masked", "size"),
        flagged=("primary_masked", "sum"),
        flagged_and_same_marker_vector=(
            "dup_train_same_label_proportions_and_markers", "sum")).reset_index())
    assert (fm["flagged_and_same_marker_vector"] <= fm["flagged"]).all()
    write(fm, "T2q_flagged_rows_with_identical_marker_vector.csv")

    # ---- mixed-class inputs (author decision Q-13), report only
    rows_m = []
    for (protocol, fold), st in mixed_stats.items():
        g = mask[(mask["protocol"] == protocol) & (mask["fold"] == fold)]
        hit = g["in_mixed_class_input"]
        rows_m.append({"protocol": protocol, "fold": fold, **st,
                       "test_rows": len(g),
                       "test_rows_benign_in_them": int((hit & (g["label"] == 0)).sum()),
                       "test_rows_malicious_in_them": int((hit & (g["label"] == 1)).sum()),
                       "of_which_primary_masked": int((hit & g["primary_masked"]).sum())})
    tm = pd.DataFrame(rows_m)
    write(tm, "T2m_mixed_class_inputs_by_fold.csv")
    SUMMARY["mixed_class_inputs"] = {f"{r['protocol']}|{r['fold']}": {
        k: int(v) for k, v in r.items() if k not in ("protocol", "fold")} for r in rows_m}

    # ---- similarity of the input-disjoint rows to malicious training rows of the fold
    SUMMARY["_disjoint_ids"] = {
        f: mask.loc[held_out & (mask["fold"] == f) & ~mask["primary_masked"], "query_id"].tolist()
        for f in LOAO_FAMILIES}
    SUMMARY["primary_mask"] = {
        f"{r.protocol}|{r.fold}|{r.label}": {
            "test_rows": int(r.test_rows), "flagged": int(r.flagged),
            "retained": int(r.retained),
            "opposite_class_match": int(r.opposite_class_match),
            "label_contradictions_retained": int(r.label_contradictions_retained)}
        for r in tk_[tk_["primary"]].itertuples()}
    assert not mask.duplicated(["protocol", "fold", "query_id"]).any()
    DATA.mkdir(parents=True, exist_ok=True)
    mask.to_parquet(DATA / "eval_mask.parquet", index=False)
    t = (mask.groupby(["protocol", "fold", "label"])
         .agg(test_rows=("masked", "size"), masked=("masked", "sum"),
              masked_tokens_only=("masked_tokens_only", "sum"),
              masked_token_multiset=("masked_token_multiset", "sum"),
              masked_token_proportions=("masked_token_proportions", "sum"),
              proportions_and_markers_identical_not_masked=(
                  "proportions_and_markers_identical_not_masked", "sum"),
              multiset_and_markers_identical_not_masked=(
                  "multiset_and_markers_identical_not_masked", "sum"),
              multiset_identical_not_masked_tokens_only=(
                  "multiset_identical_not_masked_tokens_only", "sum"),
              opposite_label_match=("dup_train_opposite_label", "sum"),
              masked_and_opposite=("masked_and_opposite", "sum"),
              opposite_only_retained=("opposite_only_retained", "sum"),
              val_same_label_match=("dup_val_same_label", "sum")).reset_index())
    t["retained"] = t["test_rows"] - t["masked"]
    t["retained_tokens_only"] = t["test_rows"] - t["masked_tokens_only"]
    t["retained_token_multiset"] = t["test_rows"] - t["masked_token_multiset"]
    t["retained_token_proportions"] = t["test_rows"] - t["masked_token_proportions"]
    t["token_identical_not_masked"] = t["masked_tokens_only"] - t["masked"]
    write(t, "T2c_eval_mask_by_protocol_fold_label.csv")
    hb = mask[(mask["protocol"] == "Holdout")]
    t2 = (hb.groupby(["label", "family", "benign_source"])
          .agg(test_rows=("masked", "size"), masked=("masked", "sum"),
               masked_tokens_only=("masked_tokens_only", "sum"),
               masked_token_multiset=("masked_token_multiset", "sum"),
               masked_token_proportions=("masked_token_proportions", "sum")).reset_index())
    for c in ("masked", "masked_tokens_only", "masked_token_multiset",
              "masked_token_proportions"):
        t2["retained_under_" + c] = t2["test_rows"] - t2[c]
    write(t2, "T2d_eval_mask_holdout_by_family_source.csv")
    SUMMARY["eval_mask"] = {
        f"{r.protocol}|{r.fold}|{r.label}": {
            "test_rows": int(r.test_rows), "masked": int(r.masked),
            "masked_tokens_only": int(r.masked_tokens_only),
            "masked_token_multiset": int(r.masked_token_multiset),
            "masked_token_proportions": int(r.masked_token_proportions),
            "multiset_and_markers_identical_not_masked": int(
                r.multiset_and_markers_identical_not_masked),
            "val_same_label_match": int(r.val_same_label_match),
            "opposite_label_match": int(r.opposite_label_match),
            "opposite_only_retained": int(r.opposite_only_retained)}
        for r in t.itertuples()}
    SUMMARY["eval_mask_rows"] = int(len(mask))
    SUMMARY["eval_mask_md5"] = md5_file(DATA / "eval_mask.parquet")

    # Groups within the whole corpus, for the within-split picture.
    for name, col in (("n1", "n1_key"), ("tokens_only", "tok_key"),
                      ("token_multiset", "bag_key"),
                      ("token_multiset_and_markers", "bag_marker_key"),
                      ("token_proportions", "prop_key"),
                      ("token_proportions_and_markers", "prop_marker_key")):
        g = idx.groupby(col)
        size = g.size()
        both = g["label"].nunique() > 1
        SUMMARY[name] = {
            "distinct_model_inputs": int(len(size)),
            "rows": int(len(idx)),
            "rows_in_groups_larger_than_one": int(size[size > 1].sum()),
            "groups_with_both_labels": int(both.sum()),
            "rows_in_groups_with_both_labels": int(size[both].sum()),
            "benign_rows_in_groups_with_both_labels": int(
                (idx[col].isin(both[both].index) & (idx["label"] == 0)).sum()),
            "malicious_rows_in_groups_with_both_labels": int(
                (idx[col].isin(both[both].index) & (idx["label"] == 1)).sum()),
        }
    both_groups = idx[idx["n1_key"].isin(
        idx.groupby("n1_key")["label"].nunique().loc[lambda s: s > 1].index)]
    ex = (both_groups.groupby(["n1_key", "label", "family"])
          .agg(rows=("query", "size"),
               examples=("query", lambda s: " ;; ".join(sorted(s)[:8]))).reset_index())
    write(ex, "T2g_model_inputs_with_both_labels.csv")

    # Token identity across family boundaries (malicious rows): a cell without
    # markers receives such rows of different families as one input.
    mal = idx[idx["label"] == 1]
    rows_x = []
    for name, col in (("token_sequence", "tok_key"), ("token_multiset", "bag_key")):
        nfam = mal.groupby(col)["family"].nunique()
        cross = mal[col].isin(nfam[nfam > 1].index)
        for fam, g in mal.assign(cross=cross).groupby("family"):
            rows_x.append({"key": name, "family": fam, "malicious_rows": len(g),
                           "rows_sharing_input_with_another_family": int(g["cross"].sum())})
        SUMMARY[f"cross_family_{name}"] = {
            "malicious_rows": int(len(mal)),
            "rows_sharing_input_with_another_family": int(cross.sum())}
    write(pd.DataFrame(rows_x), "T2i_token_identity_across_families.csv")
    nfam = mal.groupby("tok_key")["family"].nunique()
    size = mal.groupby("tok_key").size()
    top = size[nfam > 1].sort_values(ascending=False).index[0]
    g = mal[mal["tok_key"] == top]
    ex2 = (g.groupby("family").agg(rows=("query", "size"),
                                   example=("query", lambda s: sorted(s)[0][:160])).reset_index())
    ex2.insert(0, "tokens", " ".join(tokenize_sql(g["query"].iloc[0])[:MAX_SEQ_LEN]))
    write(ex2, "T2j_largest_cross_family_token_sequence.csv")
    SUMMARY["largest_cross_family_token_sequence"] = {
        "rows": int(len(g)), "families": int(g["family"].nunique())}
    return mask


# ------------------------------------------------------- N2 (Jaccard)
def shingles(tokens: list[str]) -> set:
    if len(tokens) < 3:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)}


def shingle_matrix(token_lists, vocab: dict | None = None, grow: bool = True):
    vocab = {} if vocab is None else vocab
    r, c = [], []
    for i, t in enumerate(token_lists):
        for s in shingles(t):
            j = vocab.get(s)
            if j is None:
                if not grow:
                    continue
                j = vocab[s] = len(vocab)
            r.append(i)
            c.append(j)
    return r, c, vocab


def nearest_jaccard(q_tokens, ref_tokens, chunk: int = 400, q_labels=None, ref_labels=None):
    """Max Jaccard of each query row to any reference row; returns (max, argmax).

    With labels, returns a third array: whether any reference row at the
    maximum has a label other than that of the query row (independent of
    which tied row argmax returns).
    """
    other = np.zeros(len(q_tokens), dtype=bool)
    rr, rc, vocab = shingle_matrix(ref_tokens)
    qr, qc, vocab = shingle_matrix(q_tokens, vocab)
    n_v = len(vocab)
    R = sp.csr_matrix((np.ones(len(rr), dtype=np.int32), (rr, rc)), shape=(len(ref_tokens), n_v))
    Q = sp.csr_matrix((np.ones(len(qr), dtype=np.int32), (qr, qc)), shape=(len(q_tokens), n_v))
    r_sz = np.asarray(R.sum(axis=1)).ravel()
    q_sz = np.asarray(Q.sum(axis=1)).ravel()
    RT = R.T.tocsr()
    best = np.zeros(len(q_tokens))
    arg = np.zeros(len(q_tokens), dtype=np.int64)
    for a in range(0, len(q_tokens), chunk):
        inter = (Q[a:a + chunk] @ RT).toarray().astype(np.float64)
        union = q_sz[a:a + chunk, None] + r_sz[None, :] - inter
        jac = inter / union
        arg[a:a + chunk] = jac.argmax(axis=1)
        best[a:a + chunk] = jac.max(axis=1)
        if q_labels is not None:
            # A row whose maximum is zero has no nearest training row.
            at_max = (jac == jac.max(axis=1, keepdims=True)) & (jac > 0)
            diff = np.asarray(ref_labels)[None, :] != np.asarray(q_labels)[a:a + chunk, None]
            other[a:a + chunk] = (at_max & diff).any(axis=1)
    if q_labels is not None:
        return best, arg, other
    return best, arg


def fuzzy_duplicates(idx: pd.DataFrame, toks) -> pd.DataFrame:
    tr = np.flatnonzero((idx["split"] == "train").to_numpy())
    te = np.flatnonzero((idx["split"] == "test").to_numpy())
    best, arg, other = nearest_jaccard(
        [toks[i] for i in te], [toks[i] for i in tr],
        q_labels=idx["label"].to_numpy()[te], ref_labels=idx["label"].to_numpy()[tr])
    out = idx.iloc[te][["query_id", "label", "family", "benign_source"]].copy()
    out["n2_max_jaccard_to_train"] = best
    out["n2_any_train_row_at_max_has_other_label"] = other
    zero = best == 0.0
    out["n2_nearest_train_query_id"] = idx.iloc[tr[arg]]["query_id"].to_numpy()
    out["n2_nearest_train_label"] = idx.iloc[tr[arg]]["label"].to_numpy()
    out["n2_nearest_train_family"] = idx.iloc[tr[arg]]["family"].to_numpy()
    # A row with maximum zero has no nearest training row.
    out["n2_nearest_train_query_id"] = out["n2_nearest_train_query_id"].mask(zero)
    out["n2_nearest_train_family"] = out["n2_nearest_train_family"].mask(zero)
    out["n2_nearest_train_label"] = out["n2_nearest_train_label"].astype("Int64").mask(zero)
    assert len(out) > 0
    (TAB / "supplementary").mkdir(parents=True, exist_ok=True)
    out.to_parquet(TAB / "supplementary" / "T2e_test_nearest_train_jaccard.parquet", index=False)
    rows = []
    for (lab, fam), g in out.groupby(["label", "family"]):
        j = g["n2_max_jaccard_to_train"]
        rows.append({"label": lab, "family": fam, "test_rows": len(g),
                     "jaccard_eq_1": int((j == 1.0).sum()),
                     "jaccard_ge_0.9": int((j >= 0.9).sum()),
                     "jaccard_ge_0.8": int((j >= 0.8).sum()),
                     "max_jaccard_is_zero": int((j == 0.0).sum()),
                     "any_train_row_at_max_has_other_label": int(
                         g["n2_any_train_row_at_max_has_other_label"].sum()),
                     "first_nearest_has_other_family": int(
                         (g["n2_nearest_train_family"].notna()
                          & (g["n2_nearest_train_family"] != fam)).sum()),
                     "median_max_jaccard": float(j.median())})
    t = pd.DataFrame(rows)
    write(t, "supplementary/T2f_fuzzy_duplicates_test_vs_train.csv")
    SUMMARY["n2"] = {f"{r['label']}|{r['family']}": {k: r[k] for k in r if k not in ("label", "family")}
                     for r in rows}
    # Holdout only: N2 of the rows each mask retains. The reference set is
    # the full training split, therefore this table does not describe LOAO
    # folds, whose training rows exclude the held-out family.
    hm = pd.read_parquet(DATA / "eval_mask.parquet")
    hm = hm[hm["protocol"] == "Holdout"].merge(
        out[["query_id", "n2_max_jaccard_to_train"]], on="query_id", validate="one_to_one")
    rr = []
    for col in ("masked", "masked_tokens_only", "masked_token_multiset",
                "masked_token_proportions"):
        for lab, g in hm[~hm[col]].groupby("label"):
            j = g["n2_max_jaccard_to_train"]
            rr.append({"mask": col, "label": lab, "retained_rows": len(g),
                       "jaccard_eq_1": int((j == 1.0).sum()),
                       "jaccard_ge_0.9": int((j >= 0.9).sum()),
                       "jaccard_ge_0.8": int((j >= 0.8).sum())})
    write(pd.DataFrame(rr), "supplementary/T2h_holdout_retained_rows_fuzzy.csv")
    pos = {q: i for i, q in enumerate(idx["query_id"])}
    ro = []
    for fam_ in LOAO_FAMILIES:
        ids = SUMMARY["_disjoint_ids"][fam_]
        ref = np.flatnonzero(((idx["split"] == "train") & (idx["label"] == 1)
                              & (idx["family"] != fam_)).to_numpy())
        j, _ = nearest_jaccard([toks[pos[q]] for q in ids], [toks[i] for i in ref])
        ro.append({"fold": fam_, "input_disjoint_rows": len(ids),
                   "malicious_training_rows_of_fold": len(ref),
                   "jaccard_eq_1": int((j == 1.0).sum()),
                   "jaccard_ge_0.9": int((j >= 0.9).sum()),
                   "jaccard_ge_0.8": int((j >= 0.8).sum()),
                   "median_max_jaccard": float(np.median(j))})
    write(pd.DataFrame(ro), "supplementary/T2o_input_disjoint_rows_fuzzy_vs_fold_training.csv")
    del SUMMARY["_disjoint_ids"]
    return out


# ------------------------------------------------- T3 benign composition
_STMT_HEAD = re.compile(r"^\s*\(*\s*(SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|WITH)\b",
                        re.IGNORECASE)
_DIALECTS = ("mysql", "postgres", "tsql", "sqlite", "oracle")
_NL_FORBIDDEN = set("=()'\";*<>")


def parses(q: str) -> bool:
    for d in _DIALECTS:
        try:
            if sqlglot.parse_one(q, read=d, error_level=sqlglot.ErrorLevel.RAISE) is not None:
                return True
        except Exception:  # noqa: BLE001  (any parser failure means "does not parse")
            continue
    return False


def benign_class(q: str) -> str:
    if _STMT_HEAD.match(q) and parses(q):
        return "full_statement"
    toks = q.split()
    if len(toks) >= 2 and not (_NL_FORBIDDEN & set(q)):
        alpha = sum(1 for t in toks if t.rstrip(".,;:!?").isalpha())
        if alpha / len(toks) >= 0.8:
            return "natural_language"
    return "fragment"


def benign_composition(idx: pd.DataFrame) -> pd.DataFrame:
    import logging
    logging.getLogger("sqlglot").setLevel(logging.ERROR)
    ben = idx[idx["label"] == 0].copy()
    ben["benign_class"] = [benign_class(q) for q in ben["query"]]
    ben["single_token"] = [len(q.split()) == 1 for q in ben["query"]]
    n_select = [len(re.findall(r"\bSELECT\b", q, re.I)) for q in ben["query"]]
    kw = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|FROM|WHERE|UNION|DROP)\b", re.I)

    def sub(cls, q, single, nsel):
        if cls == "fragment":
            if single:
                return "fragment: single-token value"
            if _STMT_HEAD.match(q):
                return "fragment: statement keyword first, not parsed"
            return "fragment: other"
        if cls == "full_statement":
            return ("full_statement: two or more SELECT" if nsel >= 2
                    else "full_statement: at most one SELECT")
        return ("natural_language: contains a SQL keyword" if kw.search(q)
                else "natural_language: no SQL keyword")

    ben["benign_subclass"] = [sub(c, q, s1, n) for c, q, s1, n in zip(
        ben["benign_class"], ben["query"], ben["single_token"], n_select)]
    ts = (ben.groupby(["benign_source", "benign_class", "benign_subclass"]).size()
          .rename("rows").reset_index())
    write(ts, "T3c_benign_subclasses.csv")
    t = (ben.groupby(["benign_source", "split", "benign_class"])
         .agg(rows=("query", "size"), single_token=("single_token", "sum")).reset_index())
    tot = ben.groupby(["benign_source", "split"]).size().rename("source_split_rows").reset_index()
    t = t.merge(tot, on=["benign_source", "split"])
    t["fraction"] = t["rows"] / t["source_split_rows"]
    write(t, "T3a_benign_composition_by_source_split.csv")
    ex = (ben.groupby(["benign_source", "benign_class"], group_keys=False)
          .apply(lambda g: g.sample(n=min(20, len(g)), random_state=SEED))
          [["benign_source", "benign_class", "split", "query_id", "query"]])
    write(ex, "T3b_benign_examples.csv")
    SUMMARY["benign_composition"] = {
        f"{r.benign_source}|{r.split}|{r.benign_class}": {"rows": int(r.rows),
                                                          "of": int(r.source_split_rows)}
        for r in t.itertuples()}
    return ben[["query_id", "benign_class", "benign_subclass"]]


# ------------------------------------------------------ T4 labeller audit
_SEP = r"(?:\s|/\*.*?\*/|\+|%20|%09|%0a|%0d|%0b|%0c|%a0)"
_GEN_TAUT = re.compile(
    r"\b(?:OR|AND)" + _SEP + r"+(?:NOT" + _SEP + r"+)?\(*" + _SEP + r"*"
    r"(?:(\d+)" + _SEP + r"*=" + _SEP + r"*\1\b"
    r"|'([^']*)'" + _SEP + r"*=" + _SEP + r"*'\2'"
    r"|\"([^\"]*)\"" + _SEP + r"*=" + _SEP + r"*\"\3\")",
    re.IGNORECASE | re.DOTALL)
_ONE_TAUT = re.compile(
    r"\bOR" + _SEP + r"+\(*" + _SEP + r"*['\"]?1['\"]?" + _SEP + r"*=" + _SEP + r"*['\"]?1\b",
    re.IGNORECASE | re.DOTALL)
PROBES = [
    "' OR 1=1--", "' OR  1 = 1--", "' OR\t1=1--", "' OR\n1\n=\n1--", "' OR/**/1=1--",
    "'%20OR%201=1--", "' OR+1=1--", "' OR 1 =1", "' OR (1=1)--", "' or 1=1--",
    "' OR '1'='1", "' OR  '1' = '1", "' OR 2=2--", "' OR 'a'='a", "' OR TRUE--",
    "' AND 1=1", "' AND  1 = 1", "' AND 2=2", "') OR ('1'='1", "1 OR 1=1",
]


def rule_matches(q: str) -> tuple[list[str], list[str]]:
    """Rules matched under each implementation: (compiled IGNORECASE, flagless on upper)."""
    u = q.upper()
    a = [n for n in RULES if RULE_RE[n].search(u)]
    b = [n for n, pat in loader._FAMILY_PATTERNS if re.search(pat, u)]
    return a, b


def labeller_audit(idx: pd.DataFrame) -> pd.DataFrame:
    mal = idx[idx["label"] == 1].copy()
    mal["label_scalar"] = [loader.assign_attack_family(q) for q in mal["query"]]
    pairs = [rule_matches(q) for q in mal["query"]]
    mal["rules_matched"] = ["|".join(a) for a, _ in pairs]
    mal["rules_matched_series_impl"] = ["|".join(b) for _, b in pairs]
    mal["n_rules"] = [len(a) for a, _ in pairs]
    mal["fall_through"] = mal["n_rules"] == 0
    mal["fall_through_series_impl"] = [len(b) == 0 for _, b in pairs]
    mal["gen_tautology"] = [bool(_GEN_TAUT.search(q)) for q in mal["query"]]
    mal["one_tautology_padded"] = [bool(_ONE_TAUT.search(q)) for q in mal["query"]]
    mal["tautology_rule_hit"] = [bool(RULE_RE["Tautology"].search(q.upper())) for q in mal["query"]]

    dis = mal[mal["label_scalar"] != mal["family"]]
    per_rule_diff = Counter()
    for a, b in pairs:
        for n in set(a) ^ set(b):
            per_rule_diff[n] += 1
    combos = (mal.groupby(["rules_matched", "family"]).size().rename("rows").reset_index()
              .sort_values("rows", ascending=False))
    write(combos, "T4a_rule_match_combinations.csv")
    ft = (mal.groupby(["family", "split"])
          .agg(rows=("query", "size"), fall_through=("fall_through", "sum"),
               matches_2_or_more_rules=("n_rules", lambda s: int((s >= 2).sum()))).reset_index())
    write(ft, "T4b_fall_through_and_multi_rule_by_family_split.csv")
    taut = (mal.groupby("family")
            .agg(rows=("query", "size"), gen_tautology=("gen_tautology", "sum"),
                 gen_tautology_rule_missed=("gen_tautology",
                                            lambda s: int((s & ~mal.loc[s.index, "tautology_rule_hit"]).sum())),
                 one_tautology_padded=("one_tautology_padded", "sum"),
                 one_tautology_rule_missed=("one_tautology_padded",
                                            lambda s: int((s & ~mal.loc[s.index, "tautology_rule_hit"]).sum())))
            .reset_index())
    write(taut, "T4c_general_tautology_by_family.csv")
    missed = mal[mal["gen_tautology"] & ~mal["tautology_rule_hit"]]
    write(missed.groupby("family", group_keys=False)
          .apply(lambda g: g.sample(n=min(20, len(g)), random_state=SEED))
          [["family", "split", "query_id", "rules_matched", "query"]],
          "T4d_tautology_missed_examples.csv")
    padded_missed = mal[mal["one_tautology_padded"] & ~mal["tautology_rule_hit"]]
    write(padded_missed[["family", "split", "query_id", "query"]]
          if len(padded_missed) else pd.DataFrame([{"family": "(none)"}]),
          "T4g_or_1_eq_1_missed_by_rule.csv")
    # General tautology with whitespace as the only separator. The pattern is
    # _GEN_TAUT with its separator class replaced by whitespace; it is not a
    # labeller alternative (any operand, AND as well as OR).
    ws_gen = re.compile(_GEN_TAUT.pattern.replace(_SEP, r"\s"), re.IGNORECASE | re.DOTALL)
    assert ws_gen.pattern != _GEN_TAUT.pattern
    ws_rows = mal[[bool(ws_gen.search(q)) for q in mal["query"]]]
    ws_missed = ws_rows[~ws_rows["tautology_rule_hit"]]
    SUMMARY["general_tautology_whitespace_separators_only"] = {
        "rows": int(len(ws_rows)),
        "missed_by_tautology_rule": int(len(ws_missed)),
        "missed_by_family_label": {k: int(v) for k, v in
                                   ws_missed["family"].value_counts().items()}}
    write(ws_missed.groupby("family", group_keys=False)
          .apply(lambda g: g.sample(n=min(10, len(g)), random_state=SEED))
          [["family", "split", "query_id", "query"]],
          "T4h_whitespace_only_tautology_missed_examples.csv")
    probes = pd.DataFrame([{
        "probe": p, "label_scalar": loader.assign_attack_family(p),
        "label_series": loader._assign_families_series(pd.Series([p])).iloc[0],
        "rules_matched": "|".join(rule_matches(p)[0]),
        "tautology_rule_hit": bool(RULE_RE["Tautology"].search(p.upper())),
        "marker_tautology_pattern": int(mf.extract_marker_features([p])[0, 3])} for p in PROBES])
    write(probes, "T4e_tautology_probes.csv")
    prec = pd.DataFrame([{"priority": i + 1, "rule": n, "pattern": p}
                         for i, (n, p) in enumerate(loader._FAMILY_PATTERNS)])
    write(prec, "T4f_rule_precedence.csv")

    SUMMARY["labeller"] = {
        "malicious_rows": int(len(mal)),
        "implementation_label_disagreements": int(len(dis)),
        "rule_level_differences_between_implementations": dict(per_rule_diff),
        "rows_matching_2_or_more_rules": int((mal["n_rules"] >= 2).sum()),
        "fall_through_rows": int(mal["fall_through"].sum()),
        "fall_through_rows_series_impl": int(mal["fall_through_series_impl"].sum()),
        "fall_through_by_split": {s: int(mal.loc[mal["split"] == s, "fall_through"].sum())
                                  for s in ("train", "val", "test")},
        "fall_through_by_split_series_impl": {
            s: int(mal.loc[mal["split"] == s, "fall_through_series_impl"].sum())
            for s in ("train", "val", "test")},
        "obfuscated_label_rows_matching_rule7_series_impl": int(
            ((mal["family"] == "Obfuscated") & ~mal["fall_through_series_impl"]).sum()),
        "rows_where_fall_through_differs_between_implementations": int(
            (mal["fall_through"] != mal["fall_through_series_impl"]).sum()),
        "obfuscated_label_rows": int((mal["family"] == "Obfuscated").sum()),
        "obfuscated_label_rows_matching_rule7": int(((mal["family"] == "Obfuscated")
                                                     & ~mal["fall_through"]).sum()),
        "gen_tautology_rows": int(mal["gen_tautology"].sum()),
        "gen_tautology_rows_missed_by_rule": int(len(missed)),
        "gen_tautology_missed_labelled_obfuscated_fall_through": int(
            (missed["fall_through"]).sum()),
        "one_tautology_padded_rows": int(mal["one_tautology_padded"].sum()),
        "one_tautology_padded_missed_by_rule": int(
            (mal["one_tautology_padded"] & ~mal["tautology_rule_hit"]).sum()),
        "probes_total": len(PROBES),
        "probes_not_labelled_tautology": int((probes["label_scalar"] != "Tautology").sum()),
    }
    return mal


# ------------------------------------------- T5 fall-through composition
GROUPS = [  # ordered; first match wins
    ("encoding_hex_or_char", re.compile(r"0x[0-9a-f]{2,}|\bCHA?R\s*\(", re.I)),
    ("url_encoding", re.compile(r"%[0-9a-f]{2}", re.I)),
    ("inline_comment", re.compile(r"/\*.*?\*/", re.I | re.S)),
    ("concat_function", re.compile(r"\bCONCAT\s*\(", re.I)),
    ("general_tautology", _GEN_TAUT),
    ("boolean_condition", re.compile(
        r"\b(?:OR|AND)\b.{0,80}?(?:=|<|>|\bLIKE\b|\bIN\b|\bIS\b|\bBETWEEN\b)", re.I | re.S)),
    ("stacked_statement", re.compile(r";\s*\w+", re.I)),
    ("subquery_select", re.compile(r"\bSELECT\b.*\bFROM\b", re.I | re.S)),
    ("select_without_from", re.compile(r"\bSELECT\b", re.I)),
    ("order_group_having", re.compile(r"\b(?:ORDER|GROUP)\s+BY\b|\bHAVING\b", re.I)),
    ("function_call", re.compile(r"\b[A-Za-z_][\w.]*\s*\(", re.I)),
    ("comment_terminated", re.compile(r"--|#")),
    ("quote_fragment", re.compile(r"['\"]")),
]
_OBF_ATTR = {
    "obf_inline_comment": re.compile(r"/\*.*?\*/", re.S),
    "obf_encoding_hex_char": re.compile(r"0x[0-9a-f]{2,}|\bCHA?R\s*\(|%[0-9a-f]{2}", re.I),
    "obf_whitespace_control": re.compile(r"[\t\n\r\x0b\x0c]|%0[9a-d]", re.I),
    "obf_whitespace_multi_space": re.compile(r" {2,}"),
}


def technique_group(q: str) -> str:
    for name, rx in GROUPS:
        if rx.search(q):
            return name
    return "other"


def fall_through_composition(mal: pd.DataFrame) -> pd.DataFrame:
    ob = mal[mal["family"] == "Obfuscated"].copy()
    ob["technique_group"] = [technique_group(q) for q in ob["query"]]
    ob["matched_rule7"] = ~ob["fall_through"]
    t = (ob.groupby(["matched_rule7", "technique_group", "split"]).size().rename("rows")
         .reset_index())
    write(t, "T5a_obfuscated_label_by_group_split.csv")
    tt = ob.groupby(["matched_rule7", "technique_group"]).size().rename("rows").reset_index()
    tt["fraction_of_obfuscated_label"] = tt["rows"] / len(ob)
    write(tt, "T5b_obfuscated_label_by_group.csv")
    ex = (ob.groupby(["matched_rule7", "technique_group"], group_keys=False)
          .apply(lambda g: g.sample(n=min(20, len(g)), random_state=SEED))
          [["matched_rule7", "technique_group", "split", "query_id", "query"]])
    write(ex, "T5c_obfuscated_label_examples.csv")
    n_ex = ex.groupby(["matched_rule7", "technique_group"]).size()
    n_all = ob.groupby(["matched_rule7", "technique_group"]).size()
    assert all(n_ex[k] == min(20, n_all[k]) for k in n_all.index)

    attr = mal.copy()
    for name, rx in _OBF_ATTR.items():
        attr[name] = [bool(rx.search(q)) for q in attr["query"]]
    attr["obf_mixed_case"] = [bool(mf._mixed_case_keyword(q)) for q in attr["query"]]
    cols = list(_OBF_ATTR) + ["obf_mixed_case"]
    attr["obf_any_excluding_multi_space"] = attr[[c for c in cols
                                                  if c != "obf_whitespace_multi_space"]].any(axis=1)
    cols.append("obf_any_excluding_multi_space")
    a = attr.groupby(["family", "split"])[cols].sum().reset_index()
    a.insert(2, "rows", attr.groupby(["family", "split"]).size().to_numpy())
    write(a, "T5d_obfuscation_attributes_by_family_split.csv")
    SUMMARY["obfuscated_label_groups"] = {
        f"rule7={r.matched_rule7}|{r.technique_group}": int(r.rows) for r in tt.itertuples()}
    SUMMARY["obfuscation_attributes_all_malicious"] = {c: int(attr[c].sum()) for c in cols}
    return attr[["query_id"] + cols]


# ------------------------------------------------------- T6 overlap map
def split_top(pattern: str) -> list[str]:
    out, depth, brack, cur, i = [], 0, False, "", 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            cur += pattern[i:i + 2]
            i += 2
            continue
        if brack:
            brack = ch != "]"
        elif ch == "[":
            brack = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "|" and depth == 0:
            out.append(cur)
            cur = ""
            i += 1
            continue
        cur += ch
        i += 1
    out.append(cur)
    return out


def _find_inner_group(alt: str):
    """First non-capturing group with a top-level '|', no nested group and no
    quantifier after it. Escapes and character classes are skipped."""
    i = 0
    while i < len(alt):
        if alt[i] == "\\":
            i += 2
            continue
        if alt[i] == "[":
            j = i + 1
            while j < len(alt) and alt[j] != "]":
                j += 2 if alt[j] == "\\" else 1
            i = j + 1
            continue
        if alt.startswith("(?:", i):
            j, brack, nested, bar = i + 3, False, False, False
            while j < len(alt):
                ch = alt[j]
                if ch == "\\":
                    j += 2
                    continue
                if brack:
                    brack = ch != "]"
                elif ch == "[":
                    brack = True
                elif ch == "(":
                    nested = True
                    break
                elif ch == "|":
                    bar = True
                elif ch == ")":
                    break
                j += 1
            if not nested and bar and j < len(alt) \
                    and (j + 1 >= len(alt) or alt[j + 1] not in "?*+{"):
                return i, j
        i += 1
    return None


def expand(alt: str) -> list[str]:
    found = _find_inner_group(alt)
    if not found:
        return [alt]
    i, j = found
    res = []
    for piece in split_top(alt[i + 3:j]):
        res.extend(expand(alt[:i] + piece + alt[j + 1:]))
    return res


def core(alt: str) -> str:
    a = alt
    if a.startswith(r"\b"):
        a = a[2:]
    if a.endswith(r"\b"):
        a = a[:-2]
    return a


def alternatives(pattern: str) -> list[str]:
    out = [core(e) for a in split_top(pattern) for e in expand(a)]
    for a in out:
        # Every alternative must itself be a valid pattern. The one permitted
        # exception is an alternative with a back-reference, whose group
        # numbers refer to the whole pattern it was cut from.
        try:
            re.compile(a)
        except re.error as exc:
            assert "group reference" in str(exc), (a, exc)
    return out


MARKER_RE = {
    "comment_present": mf._COMMENT_RE, "quote_break": mf._QUOTE_BREAK_RE,
    "tautology_pattern": mf._TAUTOLOGY_RE, "stacked_query": mf._STACKED_QUERY_RE,
    "time_fn": mf._TIME_FN_RE, "error_fn": mf._ERROR_FN_RE, "hex_encoded": mf._HEX_RE,
}


def code_level() -> pd.DataFrame:
    rule_alts = {n: alternatives(p) for n, p in loader._FAMILY_PATTERNS}
    rows = []
    for m in MARKERS:
        kw = m == "mixed_case_keyword"
        m_alts = list(mf._SQL_KEYWORDS) if kw else alternatives(MARKER_RE[m].pattern)
        for r in RULES:
            ident, cont = [], []
            for ma, ra in itertools.product(m_alts, rule_alts[r]):
                if kw:
                    if re.search(r"(?<![A-Za-z_\\])" + re.escape(ma) + r"(?![A-Za-z_])", ra):
                        cont.append(f"{ma} IN {ra}")
                elif ma == ra:
                    ident.append(ma)
                elif ma in ra:
                    cont.append(f"{ma} IN {ra}")
                elif ra in ma:
                    cont.append(f"{ra} IN {ma}")
            rows.append({"marker": m, "rule": r, "n_identical": len(ident),
                         "n_contained": len(cont), "identical": " ;; ".join(ident),
                         "contained": " ;; ".join(cont)})
    t = pd.DataFrame(rows)
    assert len(t) == 56
    write(t, "T6a_overlap_code_level.csv")
    alts = [{"owner": f"rule {n}", "alternative": a} for n in RULES for a in rule_alts[n]]
    alts += [{"owner": f"marker {m}", "alternative": a} for m in MARKERS
             for a in (list(mf._SQL_KEYWORDS) if m == "mixed_case_keyword"
                       else alternatives(MARKER_RE[m].pattern))]
    write(pd.DataFrame(alts), "T6f_alternatives_used_at_code_level.csv")
    return t


def marker_spans(name: str, q: str) -> list[tuple[int, int]]:
    if name == "mixed_case_keyword":
        return [m.span() for m in mf._KEYWORD_RE.finditer(q)
                if m.group(0) != m.group(0).upper() and m.group(0) != m.group(0).lower()]
    return [m.span() for m in MARKER_RE[name].finditer(q)]


def data_level(train_mal: pd.DataFrame) -> pd.DataFrame:
    assert (train_mal["split"] == "train").all() and (train_mal["label"] == 1).all()
    rows = []
    for r in RULES:
        fam = train_mal[train_mal["family"] == r]
        counts = {m: [0, 0] for m in MARKERS}        # [fires, span-intersects]
        den = 0
        excluded = 0
        for q in fam["query"]:
            u = q.upper()
            if len(u) != len(q):
                excluded += 1
                continue
            den += 1
            rs = [m.span() for m in RULE_RE[r].finditer(u)]
            for m in MARKERS:
                ms = marker_spans(m, q)
                if ms:
                    counts[m][0] += 1
                    if any(a < d and c < b for a, b in ms for c, d in rs):
                        counts[m][1] += 1
        for m in MARKERS:
            rows.append({"marker": m, "rule": r, "train_rows_of_family": len(fam),
                         "excluded_length_change": excluded, "denominator": den,
                         "marker_fires": counts[m][0], "span_intersects": counts[m][1],
                         "firing_rate": counts[m][0] / den if den else float("nan"),
                         "intersection_rate": counts[m][1] / den if den else float("nan")})
    t = pd.DataFrame(rows)
    assert len(t) == 56
    write(t, "T6b_overlap_data_level_train_only.csv")
    return t


def overlap_map(idx: pd.DataFrame) -> None:
    code = code_level()
    data = data_level(idx[(idx["split"] == "train") & (idx["label"] == 1)])
    m = code.merge(data, on=["marker", "rule"])
    m["code_identical"] = m["n_identical"] > 0
    m["code_identical_or_contained"] = (m["n_identical"] + m["n_contained"]) > 0
    m["data_ge_1pct"] = m["intersection_rate"] >= 0.01
    m["remove_reading_A_identical_or_data"] = m["code_identical"] | m["data_ge_1pct"]
    m["remove_reading_B_identical_contained_or_data"] = (m["code_identical_or_contained"]
                                                         | m["data_ge_1pct"])
    write(m, "T6c_overlap_map_combined.csv")
    sets = []
    for r in RULES:
        g = m[m["rule"] == r]
        sets.append({"rule": r,
                     "reading_A": "|".join(g.loc[g["remove_reading_A_identical_or_data"], "marker"]),
                     "reading_B": "|".join(
                         g.loc[g["remove_reading_B_identical_contained_or_data"], "marker"])})
    s = pd.DataFrame(sets)
    s["readings_agree"] = s["reading_A"] == s["reading_B"]
    write(s, "T6d_removal_sets_by_held_out_family.csv")
    SUMMARY["overlap_map"] = {
        "data_cells": {f"{r.marker}|{r.rule}": {"num": int(r.span_intersects),
                                               "den": int(r.denominator),
                                               "fires": int(r.marker_fires)}
                       for r in data.itertuples()},
        "removal_sets": {r.rule: {"A": r.reading_A, "B": r.reading_B} for r in s.itertuples()},
    }
    SUMMARY["overlap_map"]["n_code_cells"] = int(len(code))
    SUMMARY["overlap_map"]["n_data_cells"] = int(len(data))
    fr = []
    for name in MARKERS:
        for (split, lab, fam), g in idx.groupby(["split", "label", "family"]):
            fr.append({"marker": name, "split": split, "label": lab, "family": fam,
                       "rows": len(g), "fires": int(g[f"m_{name}"].sum())})
    write(pd.DataFrame(fr), "T6e_marker_firing_by_split_family.csv")


# --------------------------------------------------------------- T7 OOT
def oot(idx: pd.DataFrame, toks) -> None:
    from laftsm.data.oot_items import NOVEL_BENIGN, NOVEL_MALICIOUS
    items = [{"oot_id": f"oot_m{i:02d}", "category": c, "label": 1, "query": q}
             for i, (c, q) in enumerate(NOVEL_MALICIOUS)]
    items += [{"oot_id": f"oot_b{i:02d}", "category": "hard_benign", "label": 0, "query": q}
              for i, q in enumerate(NOVEL_BENIGN)]
    o = pd.DataFrame(items)
    o["duplicate_within_set"] = o["query"].duplicated(keep=False)
    o["rules_matched"] = ["|".join(rule_matches(q)[0]) for q in o["query"]]
    o["rule_unmatched"] = o["rules_matched"] == ""
    o["labeller_would_assign"] = [loader.assign_attack_family(q) for q in o["query"]]
    marks = mf.extract_marker_features(o["query"].tolist())
    o["markers_fired"] = ["|".join(n for n, v in zip(MARKERS, row) if v) for row in marks]
    o_toks = [tokenize_sql(q) for q in o["query"]]
    o["n1_key"] = [hashlib.md5(("\x1f".join(t[:MAX_SEQ_LEN]) + "\x1e"
                                + "".join(str(int(v)) for v in m)).encode()).hexdigest()
                   for t, m in zip(o_toks, marks)]
    o["n1_duplicate_within_set"] = o["n1_key"].duplicated(keep=False)
    corpus_q = set(idx["query"])
    o["exact_in_corpus"] = [q.strip() in corpus_q for q in o["query"]]
    by_key = idx.groupby("n1_key")["label"].agg(lambda s: "|".join(map(str, sorted(set(s)))))
    o["n1_in_corpus_labels"] = [by_key.get(k, "") for k in o["n1_key"]]
    best, arg = nearest_jaccard(o_toks, toks)
    o["max_jaccard_to_corpus"] = best
    o["nearest_corpus_query_id"] = idx.iloc[arg]["query_id"].to_numpy()
    o["nearest_corpus_label"] = idx.iloc[arg]["label"].to_numpy()
    o["nearest_corpus_family"] = idx.iloc[arg]["family"].to_numpy()
    write(o, "T7a_oot_items.csv")
    t = (o.groupby(["label", "category"])
         .agg(items=("query", "size"), rule_unmatched=("rule_unmatched", "sum"),
              exact_in_corpus=("exact_in_corpus", "sum"),
              n1_in_corpus=("n1_in_corpus_labels", lambda s: int((s != "").sum())),
              jaccard_ge_0_8=("max_jaccard_to_corpus", lambda s: int((s >= 0.8).sum())))
         .reset_index())
    write(t, "T7b_oot_by_category.csv")
    mal = o[o["label"] == 1]
    SUMMARY["oot"] = {
        "malicious_items": int(len(mal)), "benign_items": int((o["label"] == 0).sum()),
        "exact_duplicates_within_set": int(o["duplicate_within_set"].sum()),
        "n1_duplicates_within_set": int(o["n1_duplicate_within_set"].sum()),
        "malicious_rule_unmatched": int(mal["rule_unmatched"].sum()),
        "malicious_rule_matched": int((~mal["rule_unmatched"]).sum()),
        "malicious_label_if_labelled": dict(Counter(mal["labeller_would_assign"])),
        "exact_in_corpus": int(o["exact_in_corpus"].sum()),
        "n1_in_corpus": int((o["n1_in_corpus_labels"] != "").sum()),
    }


def all_row_columns(idx: pd.DataFrame) -> pd.DataFrame:
    """Rule matches and obfuscation attributes for every row, benign included."""
    out = idx[["query_id"]].copy()
    pairs = [rule_matches(q) for q in idx["query"]]
    out["rules_matched_ignorecase"] = ["|".join(a) for a, _ in pairs]
    out["rules_matched_labelling_impl"] = ["|".join(b) for _, b in pairs]
    out["matches_no_rule_ignorecase"] = [len(a) == 0 for a, _ in pairs]
    out["matches_no_rule_labelling_impl"] = [len(b) == 0 for _, b in pairs]
    for name, rx in _OBF_ATTR.items():
        out[name] = [bool(rx.search(q)) for q in idx["query"]]
    out["obf_mixed_case"] = [bool(mf._mixed_case_keyword(q)) for q in idx["query"]]
    out["obf_any_excluding_multi_space"] = (
        out["obf_inline_comment"] | out["obf_encoding_hex_char"]
        | out["obf_whitespace_control"] | out["obf_mixed_case"])
    assert all(out[c].dtype == bool for c in out.columns
               if c.startswith(("obf_", "matches_no_rule")))
    t = (out.assign(label=idx["label"].to_numpy(), split=idx["split"].to_numpy())
         .groupby(["label", "split"])[[c for c in out.columns if c.startswith("obf_")]]
         .sum().reset_index())
    write(t, "T5e_obfuscation_attributes_all_rows_by_label_split.csv")
    SUMMARY["obfuscation_attributes_benign"] = {
        c: int(out.loc[idx["label"].to_numpy() == 0, c].sum())
        for c in out.columns if c.startswith("obf_")}
    return out


def configure(tab: Path, data: Path, families: list[str], rules: list[tuple[str, str]]) -> None:
    """Re-target the audit: write tables to `tab` and data to `data`, with LOAO folds `families` and the family
    rules `rules` ((name, pattern) in order of precedence) in place of the loader's. The summary starts empty."""
    global TAB, DATA, SUMMARY, LOAO_FAMILIES, RULES, RULE_RE, loader
    TAB, DATA, SUMMARY, LOAO_FAMILIES = tab, data, {}, list(families)
    RULES = [n for n, _ in rules]
    RULE_RE = {n: re.compile(p, re.IGNORECASE) for n, p in rules}
    loader = types.SimpleNamespace(_FAMILY_PATTERNS=rules, _COMPILED_PATTERNS=list(RULE_RE.items()),
                                   load_sqli_dataset=loader.load_sqli_dataset)


def build() -> None:
    """Run the whole audit and write the corpus index."""
    t0 = time.time()
    TAB.mkdir(parents=True, exist_ok=True)
    idx = provenance_and_duplicates()
    idx, toks = model_input_keys(idx)
    evaluation_mask(idx)
    fuzzy_duplicates(idx, toks)
    ben = benign_composition(idx)
    mal = labeller_audit(idx)
    attr = fall_through_composition(mal)
    overlap_map(idx)
    oot(idx, toks)

    del attr
    idx = idx.merge(ben, on="query_id", how="left").merge(
        all_row_columns(idx), on="query_id", how="left", validate="one_to_one")
    assert idx["query_id"].is_unique
    idx.to_parquet(DATA / "corpus_index.parquet", index=False)
    SUMMARY["corpus_index_md5"] = md5_file(DATA / "corpus_index.parquet")
    SUMMARY["corpus_index_rows"] = int(len(idx))
    SUMMARY["environment"] = runtime.environment_metadata("cpu")
    SUMMARY["split_seed"] = SEED
    SUMMARY["runtime_seconds"] = time.time() - t0
    (TAB / "p01_summary.json").write_text(json.dumps(SUMMARY, indent=1, default=str),
                                          encoding="utf-8")
    print(json.dumps({k: SUMMARY[k] for k in ("count_chain", "split_sizes_by_label",
                                              "family_by_split", "n1", "labeller", "oot")},
                     indent=1, default=str))
    print("runtime_seconds", SUMMARY["runtime_seconds"])

