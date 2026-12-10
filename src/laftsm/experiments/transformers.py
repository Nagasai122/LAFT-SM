"""CodeBERT and MiniLM classifiers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from laftsm import runtime
from laftsm.data import loader, splits
from laftsm.evaluation.scoring import FOLDS, loao_macro, MIN_ROWS, seed_summary
from laftsm.experiments.common import md5_file, SCORER
from laftsm.models.transformer_classifier import fine_tune_transformer, load_transformer, TRANSFORMER_MAX_LEN
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver
import laftsm.config as config
import laftsm.data.obfuscation_augmentation as obf_mod
import laftsm.data.prefix_augmentation as pre_mod

MODEL_ID = {"codebert": "microsoft/codebert-base", "minilm": "sentence-transformers/all-MiniLM-L6-v2"}
CELLS = ["minilm", "minilm_aug", "codebert", "codebert_aug"]
qid = splits.qid


def md5_ids(ids):
    return hashlib.md5("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


CORE = cell_registry.CORE_SEEDS
M = ["dr", "dr_input_disjoint", "fpr", "fpr_masked", "auc_roc", "auc_pr", "dr_at_1pct_fpr", "fpr_realised_at_threshold_1pct", "ece"]
HM = ["dr_macro_masked", "dr_micro_masked", "dr_macro_full", "dr_micro_full", "fpr", "fpr_masked", "auc_roc", "auc_pr", "dr_at_1pct_fpr",
      "fpr_realised_at_threshold_1pct", "ece"]


def run(argv: list[str]) -> None:
    """Launcher of P11: codebert and minilm, with and without augmentation; LOAO folds of the primary labelling and
Holdout; CORE seeds. Fine-tuning uses laftsm.models.transformer_classifier at its default budget; predictions are
scored from the checkpoint of the best validation epoch, reloaded from disk."""
    BUDGET = {"lr": 2e-5, "max_epochs": 5, "batch_size": 16, "patience": 3, "max_len": int(TRANSFORMER_MAX_LEN)}
    STAGE, LAB = "P11", "corrected"
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True, help="comma list of LOAO folds and/or 'holdout'")
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    cells, seeds = args.cells.split(","), [int(s) for s in args.seeds.split(",")]
    assert all(c in CELLS for c in cells) and all(s in cell_registry.CORE_SEEDS for s in seeds)
    driver.setup(args.device)
    print("budget", json.dumps(BUDGET), flush=True)
    split = splits.load_split(LAB)
    for unit in args.units.split(","):
        if unit == "holdout":
            proto, tr, va, te = "holdout", split.train, split.val, split.test
        else:
            assert unit in splits.FOLDS[LAB]
            proto = "loao"
            tr, va, te = loader.make_loao_splits(split, unit)
        ids = {k: [qid(q) for q in d["query"]] for k, d in (("train", tr), ("val", va), ("test", te))}
        for seed in seeds:
            for cell in cells:
                ck_dir, pr_path = driver.paths(STAGE, cell, seed, proto, LAB, unit)
                if pr_path.exists() and (ck_dir / "meta.json").exists():
                    continue
                t0 = time.time()
                aug = cell.endswith("_aug")
                d = tr
                if aug:
                    d = obf_mod.augment_with_structural_obfuscation(d, fraction=float(config.AUG_OBFUSCATION_FRACTION), seed=seed)
                    d = pre_mod.augment_with_adversarial_prefix(d, fraction=float(config.AUG_PREFIX_FRACTION), seed=seed)
                d = d.reset_index(drop=True)
                tr_ids = [qid(q) for q in d["query"]]
                # fold-integrity assertions, inline
                checks = {"no test row in the training rows": not (set(tr_ids) & set(ids["test"])),
                          "no test row in the validation rows": not (set(ids["val"]) & set(ids["test"])),
                          "corpus rows of the training set are the training rows of the unit": set(ids["train"]) <= set(tr_ids)}
                if proto == "loao":
                    checks["no malicious row of the held-out family in the corpus training rows"] = not ((tr["label"] == 1) & (tr["attack_family"] == unit)).any()
                    checks["no malicious row of the held-out family in the validation rows"] = not ((va["label"] == 1) & (va["attack_family"] == unit)).any()
                    checks["malicious test rows are of the held-out family only"] = set(te.loc[te["label"] == 1, "attack_family"]) == {unit}
                assert all(checks.values()), checks
                ck_dir.mkdir(parents=True, exist_ok=True)
                base = cell.replace("_aug", "")
                res = fine_tune_transformer(model_name=MODEL_ID[base], train_df=d, val_df=va, checkpoint_dir=ck_dir, device=args.device,
                                            lr=BUDGET["lr"], max_epochs=BUDGET["max_epochs"], batch_size=BUDGET["batch_size"],
                                            patience=BUDGET["patience"], max_len=BUDGET["max_len"], seed=seed, save_name="model.pt")
                del res["model"]
                if args.device == "cuda":
                    torch.cuda.empty_cache()
                ck = ck_dir / "model.pt"
                ck_md5 = md5_file(ck)
                w = load_transformer(ck, device=args.device)      # the checkpoint of the best validation epoch, as stored
                frames = []
                for part, dd in (("val", va), ("test", te)):
                    p = np.asarray(w.predict_proba(dd["query"].tolist()), dtype=np.float64)
                    frames.append(pd.DataFrame({"query_id": ids[part], "split": part, "label": dd["label"].values.astype(np.int8), "prob": p}))
                del w
                if args.device == "cuda":
                    torch.cuda.empty_cache()
                df = pd.concat(frames, ignore_index=True)
                df["pred"] = (df["prob"] >= 0.5).astype(np.int8)
                rel_ck = PATHS.relative(ck)
                for k, v in (("stage", STAGE), ("protocol", proto), ("labelling", LAB), ("fold", unit), ("seed", seed), ("cell_id", cell),
                             ("checkpoint", rel_ck), ("checkpoint_md5", ck_md5), ("aug_obfuscation", aug), ("aug_prefix", aug),
                             ("use_markers", False), ("pool_type", "transformer"), ("n_train_rows", int(len(d)))):
                    df[k] = v
                pr_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = pr_path.with_suffix(".tmp")
                df.to_parquet(tmp, index=False)
                meta = {**driver.constants(LAB), "cell_id": cell, "base": base, "model_id": res["model_id"], "stage": STAGE, "seed": seed,
                        "protocol": proto, "fold": unit, "budget": BUDGET, "best_epoch": int(res["best_epoch"]), "best_val_auc": float(res["best_val_auc"]),
                        "training_rows": int(len(d)), "training_rows_distinct_ids": len(set(tr_ids)), "training_set_md5": md5_ids(set(tr_ids)),
                        "validation_set_md5": md5_ids(set(ids["val"])), "test_set_md5": md5_ids(set(ids["test"])), "test_rows": int(len(te)),
                        "augmentation": {"obfuscation": aug, "prefix": aug, "seed": seed if aug else None,
                                         "fractions": [float(config.AUG_OBFUSCATION_FRACTION), float(config.AUG_PREFIX_FRACTION)]},
                        "fold_integrity_assertions": checks, "checkpoint_md5": ck_md5, "predictions": PATHS.relative(pr_path),
                        "training_time_s": res["training_time_s"], "training_peak_vram_mb": res["training_peak_vram_mb"],
                        "seconds": time.time() - t0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "runtime": runtime.environment_metadata(args.device)}
                (ck_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
                os.replace(tmp, pr_path)
                print(f"done {STAGE} {proto}__{LAB}__{unit} {cell} seed {seed} best epoch {meta['best_epoch']} {meta['seconds']:.1f}s", flush=True)
    print("END", flush=True)


def tables() -> None:
    """P11 tables: codebert and minilm, with and without augmentation; LOAO (primary labelling) and Holdout; CORE seeds."""
    T = PATHS.stages_root / "P11" / "tables"
    T.mkdir(parents=True, exist_ok=True)
    run = SCORER.per_run("P11")
    run.to_csv(T / "per_run.csv", index=False)
    decl = {("holdout" if u == "holdout" else "loao", u, s, c) for c in CELLS for s in CORE for u in FOLDS["corrected"] + ["holdout"]}
    have = set(map(tuple, run[["protocol", "fold", "seed", "cell_id"]].itertuples(index=False, name=None)))
    loao = run[run["protocol"] == "loao"]
    info = loao.groupby(["cell_id", "fold"], sort=False)[["n_malicious", "n_input_disjoint", "n_benign"]].first().reset_index()
    seed_summary(loao, ["cell_id", "fold"], M, CORE).merge(info, on=["cell_id", "fold"]).to_csv(T / "loao_by_fold_core_seeds.csv", index=False)
    loao.to_csv(T / "loao_by_fold_seed.csv", index=False)
    mac = loao_macro(run, "corrected")
    mac.to_csv(T / "loao_macro_by_seed.csv", index=False)
    mc = mac[mac["complete"]]
    MM = [c for c in mc.columns if c.startswith(("dr_macro", "dr_micro")) or c.endswith("_mean_over_folds")]
    seed_summary(mc, ["labelling", "cell_id"], MM, CORE).to_csv(T / "loao_macro_core_seeds.csv", index=False)
    ho = run[run["protocol"] == "holdout"].copy()
    rows = []
    for _, r in ho.iterrows():
        fam = {k: v for k, v in json.loads(r["holdout_family_counts"]).items()}
        for scope in ("full", "masked"):
            per = {k.split("|")[1]: v for k, v in fam.items() if k.startswith(scope + "|")}
            tech = [v[0] / v[1] for f, v in per.items() if f != "Residual" and v[1] >= MIN_ROWS]
            ho.loc[_, f"dr_macro_{scope}_without_residual"] = sum(tech) / len(tech)      # primary Holdout macro, Residual excluded
            for f, v in per.items():
                rows.append({"cell_id": r["cell_id"], "seed": r["seed"], "scope": scope, "family": f, "detected": v[0], "rows": v[1], "dr": v[0] / v[1]})
    ho.to_csv(T / "holdout_by_seed.csv", index=False)
    pd.DataFrame(rows).to_csv(T / "holdout_by_family_seed.csv", index=False)
    seed_summary(ho, ["labelling", "cell_id"], HM + ["dr_macro_full_without_residual", "dr_macro_masked_without_residual"], CORE).to_csv(
        T / "holdout_core_seeds.csv", index=False)
    # seed distinctness: no two seeds of a (protocol, fold, cell) with identical probabilities
    sd = []
    for (proto, fold, cell), g in run.groupby(["protocol", "fold", "cell_id"], sort=False):
        ps = {int(r["seed"]): pd.read_parquet(PATHS.predictions_root / "P11" / r["file"], columns=["query_id", "prob"]).sort_values("query_id")["prob"].values for _, r in g.iterrows()}
        ks = sorted(ps)
        same = sum(bool((ps[a] == ps[b]).all()) for i, a in enumerate(ks) for b in ks[i + 1:] if len(ps[a]) == len(ps[b]))
        sd.append({"protocol": proto, "fold": fold, "cell_id": cell, "seeds": len(ks), "pairs_with_identical_probabilities": same,
                   "distinct_checkpoint_md5": g["checkpoint_md5"].nunique()})
    pd.DataFrame(sd).to_csv(T / "seed_distinctness.csv", index=False)
    # best epoch and training time from meta.json
    mt = []
    for _, r in run.iterrows():
        m = json.loads(PATHS.recorded(r["checkpoint"]).parent.joinpath("meta.json").read_text("utf-8"))
        mt.append({"protocol": r["protocol"], "fold": r["fold"], "cell_id": r["cell_id"], "seed": r["seed"], "best_epoch": m["best_epoch"],
                   "best_val_auc": m["best_val_auc"], "training_rows": m["training_rows"], "training_time_s": m["training_time_s"],
                   "seconds": m["seconds"], "written_utc": m["written_utc"], "all_assertions_true": all(m["fold_integrity_assertions"].values()),
                   "n_assertions": len(m["fold_integrity_assertions"])})
    pd.DataFrame(mt).to_csv(T / "runs_meta.csv", index=False)
    comp = {"prediction_files": len(run), "declared": len(decl), "declared_present": len(decl & have), "extra": len(have - decl),
            "seed_groups_with_identical_probabilities": int(sum(x["pairs_with_identical_probabilities"] > 0 for x in sd))}
    (T / "completeness.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
    print(comp)
