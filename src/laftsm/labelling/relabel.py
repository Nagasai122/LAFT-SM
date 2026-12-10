"""Corrected family labelling (stage P03): both labellings of every malicious row, and the data audit artefacts that
depend on the family label, recomputed under the corrected labelling by the audit code (laftsm.data.corpus).

The original audit files are not touched: tables go to stages/P03/tables/p01_corrected/ and data to
<output root>/data/labelling_corrected/.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from laftsm.data import corpus as A
from laftsm.data import splits
from laftsm.labelling import corrected_labeller as CL
from laftsm.runtime import PATHS

HERE = Path(__file__).resolve().parent
P03 = PATHS.stage("P03")
T = P03 / "tables"


def md5(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build() -> None:
    """Write both labellings and the audit artefacts under the corrected labelling."""
    T.mkdir(parents=True, exist_ok=True)
    rec = json.loads((HERE / "corrected_labeller_frozen.json").read_text("utf-8"))
    assert md5(CL.__file__) == rec["md5"], "corrected labeller differs from the frozen one"
    dec = json.loads((HERE / "decision.json").read_text("utf-8"))
    print("primary labeller by decision.json:", dec["primary_labeller"])

    P01_DATA = A.DATA
    p01_idx = pd.read_parquet(P01_DATA / "corpus_index.parquet")
    p01_mask = pd.read_parquet(P01_DATA / "eval_mask.parquet")
    print("P01 corpus_index md5", md5(P01_DATA / "corpus_index.parquet"), "eval_mask md5",
          md5(P01_DATA / "eval_mask.parquet"))

    # ---- 1. both labellings, whole corpus
    mal = p01_idx["label"] == 1
    both = p01_idx.loc[mal, ["query_id", "split", "family"]].rename(columns={"family": "family_original"})
    both["family_corrected"] = [CL.assign_family(q) for q in p01_idx.loc[mal, "query"]]
    both["rule_fired"] = [CL.assign_with_rule(q)[1] for q in p01_idx.loc[mal, "query"]]
    both.to_parquet(A.DATA / "family_both_labellings.parquet", index=False)
    cnt = (both.groupby(["split", "family_original", "family_corrected"]).size().rename("rows").reset_index())
    cnt.to_csv(T / "family_change_by_split.csv", index=False)
    tot = pd.concat([
        both.groupby(["split", "family_original"]).size().rename("rows").reset_index()
            .rename(columns={"family_original": "family"}).assign(labelling="original"),
        both.groupby(["split", "family_corrected"]).size().rename("rows").reset_index()
            .rename(columns={"family_corrected": "family"}).assign(labelling="corrected")])
    tot.to_csv(T / "family_counts_both_labellings.csv", index=False)
    same = both["family_original"].replace({"Obfuscated": CL.RESIDUAL}) == both["family_corrected"]
    print("malicious rows", len(both), "family differs (fall-through names treated as one)", int((~same).sum()))
    print(pd.crosstab(both["family_original"], both["family_corrected"]).to_string())
    print(tot.pivot_table(index=["labelling", "family"], columns="split", values="rows", fill_value=0).to_string())
    both.groupby("rule_fired").size().rename("rows").reset_index().to_csv(T / "rows_by_rule_fired.csv", index=False)
    print(both.groupby("rule_fired").size().to_string())

    # ---- 2. P01 code path under the corrected labelling
    FOLDS = ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional", CL.RESIDUAL]
    assert [f if f != CL.RESIDUAL else "Obfuscated" for f in FOLDS] == list(A.LOAO_FAMILIES)
    fam_pat = {}
    for fam, _cid, pat in CL.RULES:
        fam_pat.setdefault(fam, []).append(pat)
    ordered = []
    for fam, _cid, _pat in CL.RULES:
        if fam not in [f for f, _ in ordered]:
            ordered.append((fam, "|".join(fam_pat[fam])))
    ordered.append((CL.RESIDUAL, r"(?!x)x"))        # the fall-through class has no pattern
    A.configure(T / "p01_corrected", P01_DATA / "labelling_corrected", FOLDS, ordered)
    A.DATA.mkdir(parents=True, exist_ok=True)

    idx = A.provenance_and_duplicates()
    corr = dict(zip(both["query_id"], both["family_corrected"]))
    idx["family_original"] = idx["family"]
    idx["family"] = [corr.get(q, f) for q, f in zip(idx["query_id"], idx["family"])]
    assert (idx.loc[idx["label"] == 0, "family"] == "Benign").all()
    # provenance_and_duplicates() wrote T1b and the summary key family_by_split before the family was replaced;
    # both are written again here under the corrected labelling.
    A.write(idx.groupby(["split", "label", "benign_source", "family"]).size().rename("rows").reset_index(),
            "T1b_rows_by_split_label_source_family.csv")
    A.SUMMARY["family_by_split"] = {
        f: {s: int(((idx["split"] == s) & (idx["family"] == f)).sum()) for s in ("train", "val", "test")}
        for f in sorted(idx.loc[idx["label"] == 1, "family"].unique())}
    idx, toks = A.model_input_keys(idx)
    A.evaluation_mask(idx)
    A.fuzzy_duplicates(idx, toks)
    overlap_status = "computed"
    try:
        A.overlap_map(idx)
    except Exception as e:  # the P01 parser of alternatives may not read the corrected patterns
        overlap_status = f"NOT COMPUTED: {type(e).__name__}: {e}"
    print("overlap map under the corrected labelling:", overlap_status)

    # corpus index under the corrected labelling: the P01 index with the family replaced
    # The columns that P01 computed from the original seven rules keep their content
    # under a name that says so; rule-unmatched under the corrected rules is the
    # fall-through of the corrected labeller.
    ORIG_RULE_COLS = ["rules_matched_ignorecase", "rules_matched_labelling_impl",
                      "matches_no_rule_ignorecase", "matches_no_rule_labelling_impl"]
    new_idx = p01_idx.rename(columns={"family": "family_original",
                                      **{c: c + "__original_rules" for c in ORIG_RULE_COLS}}).merge(
        idx[["query_id", "family"]], on="query_id", validate="one_to_one")
    rf = dict(zip(both["query_id"], both["rule_fired"]))
    new_idx["rule_fired_corrected"] = [rf.get(q, "") for q in new_idx["query_id"]]
    new_idx["matches_no_rule_corrected"] = new_idx["rule_fired_corrected"] == "fall-through"
    assert int(new_idx["matches_no_rule_corrected"].sum()) == int((new_idx["family"] == CL.RESIDUAL).sum())
    for c in ("n1_key", "tok_key", "bag_key", "prop_key", "split", "label"):
        chk = new_idx[["query_id", c]].merge(idx[["query_id", c]], on="query_id", suffixes=("", "_re"))
        assert (chk[c] == chk[c + "_re"]).all(), c
    new_idx.to_parquet(A.DATA / "corpus_index.parquet", index=False)
    new_mask = pd.read_parquet(A.DATA / "eval_mask.parquet")

    # ---- 3. what must not depend on the family label does not
    ho_old = p01_mask[p01_mask["protocol"] == "Holdout"].drop(columns=["family"]).reset_index(drop=True)
    ho_new = new_mask[new_mask["protocol"] == "Holdout"].drop(columns=["family"]).reset_index(drop=True)
    hold_same = ho_old.equals(ho_new)
    b_old = p01_mask[(p01_mask["label"] == 0)].replace({"fold": {"Obfuscated": CL.RESIDUAL}})
    b_new = new_mask[new_mask["label"] == 0]
    k = ["protocol", "fold", "query_id"]
    bm = b_old[k + ["primary_masked"]].merge(b_new[k + ["primary_masked"]], on=k, suffixes=("_p01", "_p03"),
                                             validate="one_to_one")
    benign_same = bool(len(bm) == len(b_old) == len(b_new) and (bm["primary_masked_p01"] == bm["primary_masked_p03"]).all())
    print("Holdout mask rows identical to P01 (all columns but family):", hold_same)
    print("primary_masked on benign rows of every fold identical to P01:", benign_same)
    assert hold_same and benign_same

    fold_tab = pd.read_csv(A.TAB / "T2l_loao_input_disjoint_subset.csv")
    members = []
    for f in FOLDS:
        tr, va, te = A.loao_parts(idx, f)
        members.append({"fold": f, "train_rows": len(tr), "train_malicious": int((tr["label"] == 1).sum()),
                        "val_rows": len(va), "val_malicious": int((va["label"] == 1).sum()),
                        "test_rows": len(te), "test_malicious": int((te["label"] == 1).sum()),
                        "test_benign": int((te["label"] == 0).sum())})
    pd.DataFrame(members).to_csv(T / "loao_membership_corrected.csv", index=False)
    print(pd.DataFrame(members).to_string())
    print(fold_tab.to_string())
    out = {"labelling": "corrected", "frozen": rec,
           "malicious_rows": int(len(both)), "rows_whose_family_differs": int((~same).sum()),
           "overlap_map": overlap_status,
           "holdout_mask_identical_to_p01": hold_same, "benign_primary_mask_identical_to_p01": benign_same,
           "md5": {"corpus_index_corrected": md5(A.DATA / "corpus_index.parquet"),
                   "eval_mask_corrected": md5(A.DATA / "eval_mask.parquet"),
                   "family_both_labellings": md5(P01_DATA / "family_both_labellings.parquet"),
                   "corpus_index_p01_original_labelling": md5(P01_DATA / "corpus_index.parquet"),
                   "eval_mask_p01_original_labelling": md5(P01_DATA / "eval_mask.parquet"),
                   "laftsm/data/splits.py": md5(splits.__file__),
                   **{f"tables/p01_corrected/{p.name}": md5(p) for p in sorted(A.TAB.glob("*.csv"))}},
           "p01_summary_recomputed": {k_: A.SUMMARY[k_] for k_ in ("loao_input_disjoint", "family_by_split")
                                      if k_ in A.SUMMARY}}
    (P03 / "relabel_summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out["md5"], indent=1))
