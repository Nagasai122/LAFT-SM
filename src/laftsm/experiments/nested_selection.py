"""Nested model selection over the candidate cells."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from laftsm.data import loader, splits
from laftsm.experiments.common import SCORER
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver, provenance

OUTER = ["Union-Based", "Time-Based", "Error-Based", "Tautology", "Blind-Conditional"]
INNER_ALL = OUTER + ["Residual"]
PROD = "attn_m_aug"


def run(argv: list[str]) -> None:
    """Launcher of P06c: nested selection of the cell."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    driver.setup(args.device)
    split = splits.load_split("corrected")
    test_ids = {provenance.qid(q) for q in split.test["query"]}
    for F in args.outer.split(","):
        assert F in OUTER
        otr, ova, _ = loader.make_loao_splits(split, F)
        for G in [g for g in INNER_ALL if g != F]:
            is_g = lambda d: (d["label"] == 1) & (d["attack_family"] == G)  # noqa: E731
            itr, iva = otr[~is_g(otr)], ova[~is_g(ova)]
            iev = pd.concat([otr[is_g(otr)], ova[is_g(ova)]], ignore_index=True)
            for d in (itr, iva):
                assert not ((d["label"] == 1) & d["attack_family"].isin([F, G])).any()
            assert set(iev["attack_family"]) == {G} and (iev["label"] == 1).all()
            assert not ({provenance.qid(q) for d in (itr, iva, iev) for q in d["query"]} & test_ids), "test-split row at the inner level"
            print("outer", F, "inner", G, "train", len(itr), "val", len(iva), "evaluation", len(iev), flush=True)
            driver.run_unit("P06c", "corrected", "nested", f"{F}--{G}", itr, iva, iev, [42], cell_registry.NESTED_CANDIDATES, args.device,
                            extra_meta={"outer_fold": F, "inner_fold": G, "inner_evaluation_rows": int(len(iev))})
    print("END", flush=True)


def tables() -> None:
    """Tables of P06c: nested selection; the primary statistic is the mean DR over the technique inner folds."""
    T = PATHS.stages_root / "P06c" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    run = SCORER.per_run("P06c")
    run[["outer", "inner"]] = run["fold"].str.split("--", expand=True)
    run.to_csv(T / "per_run.csv", index=False)
    inner = run[["outer", "inner", "cell_id", "seed", "dr", "dr_k", "n_malicious"]].copy()
    inner.to_csv(T / "inner_detection_rates.csv", index=False)
    inner["rank_in_inner_fold"] = inner.groupby(["outer", "inner"])["dr"].rank(ascending=False, method="average")
    rows = []
    for (F, cell), g in inner.groupby(["outer", "cell_id"], sort=False):
        tech = g[g["inner"] != "Residual"]
        rows.append({"outer": F, "cell_id": cell, "inner_folds": len(g),
                     "mean_dr_technique_inner_folds": float(tech["dr"].mean()),          # primary statistic
                     "mean_dr_all_inner_folds": float(g["dr"].mean()),
                     "average_rank_all_inner_folds": float(g["rank_in_inner_fold"].mean()),
                     "worst_case_dr_all_inner_folds": float(g["dr"].min())})
    st = pd.DataFrame(rows)
    st.to_csv(T / "ranking_statistics.csv", index=False)
    p6 = pd.read_csv(PATHS.stages_root / "P06" / "tables" / "per_run.csv")
    p6 = p6[(p6["labelling"] == "corrected") & (p6["protocol"] == "loao")]
    def outer_dr(cell, F, seeds):
        v = p6[(p6["cell_id"] == cell) & (p6["fold"] == F) & (p6["seed"].isin(seeds))]["dr"]
        assert len(v) == len(seeds), (cell, F, seeds, len(v))
        return float(v.mean())
    sel = []
    for F, g in st.groupby("outer", sort=False):
        for name, col, best in (("primary: mean DR over technique inner folds", "mean_dr_technique_inner_folds", "max"),
                                ("mean DR over all inner folds", "mean_dr_all_inner_folds", "max"),
                                ("average rank", "average_rank_all_inner_folds", "min"),
                                ("worst case", "worst_case_dr_all_inner_folds", "max")):
            top = g[col].max() if best == "max" else g[col].min()
            chosen = sorted(g.loc[g[col] == top, "cell_id"])
            sel.append({"outer": F, "statistic": name, "selected": "|".join(chosen), "tie": len(chosen) > 1,
                        "value_of_selected": float(top), "value_of_attn_m_aug": float(g.loc[g["cell_id"] == PROD, col].iloc[0]),
                        "selected_is_attn_m_aug": chosen == [PROD],
                        "outer_dr_selected_seed42": "|".join(repr(outer_dr(c, F, [42])) for c in chosen),
                        "outer_dr_attn_m_aug_seed42": outer_dr(PROD, F, [42]),
                        "outer_dr_selected_core_mean": "|".join(repr(outer_dr(c, F, cell_registry.CORE_SEEDS)) for c in chosen),
                        "outer_dr_attn_m_aug_core_mean": outer_dr(PROD, F, cell_registry.CORE_SEEDS)})
    s = pd.DataFrame(sel)
    s.to_csv(T / "selection_by_outer_fold.csv", index=False)
    comp = {"prediction_files": len(run), "declared": 200,
            "units_present": len(set(map(tuple, run[["outer", "inner", "cell_id"]].itertuples(index=False, name=None)))),
            "seeds": sorted(int(x) for x in set(run["seed"])), "candidates": sorted(set(run["cell_id"])),
            "candidates_as_declared": sorted(set(run["cell_id"])) == sorted(cell_registry.NESTED_CANDIDATES),
            "outer_folds_where_primary_statistic_selects_attn_m_aug": int(s[(s["statistic"].str.startswith("primary")) & s["selected_is_attn_m_aug"]].shape[0])}
    (T / "completeness.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
    print(comp)
