"""Counts behind the stated limits of the corrected labelling: residual composition, constructs by family, branches of rule K8."""
from __future__ import annotations


import pandas as pd

from laftsm.runtime import PATHS

T = PATHS.stages_root / "P03" / "tables"
DATA = PATHS.data
PROBES = [
    # (finding, description, regex on the upper-cased query)
    ("S1", "conditional product with a sub-select on a table other than INFORMATION_SCHEMA (sibling of K6)",
     r"\bELSE\s+\d+\s*\*\s*\(\s*SELECT\s+\d+\s+FROM\s+(?!INFORMATION_SCHEMA\.)"),
    ("S1", "conditional division by (SELECT 0 FROM ...) with a cast numerator (sibling of K6)",
     r"\bELSE\s+CAST\s*\(.*?\)\s*/\s*\(\s*SELECT\s+0\b"),
    ("S1", "RLIKE on a conditional sub-select (conditional error by an invalid pattern)",
     r"\bRLIKE\s*\(\s*SELECT\s*\(\s*CASE\b"),
    ("S1", "comparison with CONVERT(INT, ...) (conversion error; no change of the labeller covers it)",
     r"=\s*CONVERT\s*\(\s*INT\s*,"),
    ("S2", "OR with two unequal numbers", r"\bOR\s+(\d+)\s*=\s*(?!\1\b)\d+\b"),
    ("S2", "OR with a number equal to itself (K7)", r"\bOR\s+(\d+)\s*=\s*\1\b"),
    ("S2", "AND with a number equal to itself", r"\bAND\s+(\d+)\s*=\s*\1\b"),
    ("S2", "AND with two unequal numbers", r"\bAND\s+(\d+)\s*=\s*(?!\1\b)\d+\b"),
    ("S2", "AND with two quoted constants (single quotes; branch of K8)", r"\bAND\s+'[^']*'\s*=\s*'[^']*"),
    ("S2", "AND with two quoted constants (double quotes; branch of K8)", r"\bAND\s+\"[^\"]*\"\s*=\s*\"[^\"]*"),
    ("S3", "ends with WHERE N = N (boundary fragment)", r"\bWHERE\s+(\d+)\s*=\s*\1\s*$"),
    ("S3", "ORDER BY N followed by #", r"\bORDER\s+BY\s+\d+\s*#"),
    ("S3", "ORDER BY N followed by --", r"\bORDER\s+BY\s+\d+\s*--"),
    ("S3", "IIF(", r"\bIIF\s*\("),
]


def tables() -> None:
    """Counts behind the known limits of the corrected labelling. Read-only on the labeller, which is frozen."""
    idx = pd.read_parquet(DATA / "labelling_corrected" / "corpus_index.parquet")
    mal = idx[idx["label"] == 1].copy()
    U = mal["query"].str.upper()
    rows = []
    for finding, desc, pat in PROBES:
        hit = U.str.contains(pat, regex=True)
        g = mal[hit]
        for (fam, rule), h in g.groupby(["family", "rule_fired_corrected"]):
            rows.append({"finding": finding, "construct": desc, "family_corrected": fam, "rule_fired": rule,
                         "rows": len(h), "train": int((h["split"] == "train").sum()),
                         "val": int((h["split"] == "val").sum()), "test": int((h["split"] == "test").sum()),
                         "example_query_ids": ";".join(sorted(h["query_id"])[:2])})
    t = pd.DataFrame(rows)
    t.to_csv(T / "constructs_by_corrected_family.csv", index=False)
    k8 = mal[mal["rule_fired_corrected"] == "K8"]
    k8u = k8["query"].str.upper()
    num = k8u.str.contains(r"\bAND\s+\d+\s*=\s*\d+", regex=True)
    pd.DataFrame([{"k8_rows": len(k8), "numeric_branch": int(num.sum()), "quoted_branch_only": int((~num).sum()),
                   "quoted_branch_only_and_query_holds_OR": int((~num & k8u.str.contains(r"\bOR\b", regex=True)).sum())}]
                 ).to_csv(T / "k8_branches.csv", index=False)
    res = mal[mal["family"] == "Residual"]
    ru = res["query"].str.upper()
    comp = {"residual_rows": len(res),
            "ends_with_where_n_eq_n": int(ru.str.contains(r"\bWHERE\s+(\d+)\s*=\s*\1\s*$", regex=True).sum()),
            "or_two_unequal_numbers": int(ru.str.contains(r"\bOR\s+(\d+)\s*=\s*(?!\1\b)\d+\b", regex=True).sum()),
            "order_by_n_hash": int(ru.str.contains(r"\bORDER\s+BY\s+\d+\s*#", regex=True).sum()),
            "iif": int(ru.str.contains(r"\bIIF\s*\(", regex=True).sum()),
            "fewer_than_3_tokens": int((res["n_tokens"] < 3).sum())}
    pd.DataFrame([comp]).to_csv(T / "residual_composition.csv", index=False)
