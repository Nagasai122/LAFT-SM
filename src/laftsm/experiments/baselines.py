"""Classical baselines and the OWASP CRS baseline."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib.metadata as ilm
import importlib.util
import json
import os
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

from laftsm.data import loader, splits
from laftsm.evaluation.scoring import FOLDS, loao_macro, MIN_ROWS, seed_summary
from laftsm.experiments.common import md5_file, SCORER
from laftsm.models import classical_cells
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry, driver
import laftsm.config as config
import laftsm.data.obfuscation_augmentation as obf_mod
import laftsm.data.prefix_augmentation as pre_mod

LAB = "corrected"
P09 = classical_cells.MARKER_CELLS
P10 = classical_cells.TFIDF_CELLS
qid = splits.qid


def md5_ids(ids):
    return hashlib.md5("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


BACKEND_PORT = 18090


class _Ok(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


IMAGE = "owasp/modsecurity-crs@sha256:f48431235be64282e6120e1f0270e0d9233153b7354463ded5ba86b4dd6c3021"
TAG = "owasp/modsecurity-crs:nginx"
ANOMALY_INBOUND = 5


def sh(*a, check=True):
    r = subprocess.run(list(a), capture_output=True, text=True, timeout=300)
    if check and r.returncode != 0:
        raise RuntimeError(f"{a}: {r.stderr[:400]}")
    return r.stdout.strip()


def status_of(conn_box, port, q):
    path = "/search?q=" + urllib.parse.quote(q, safe="")
    for attempt in range(3):
        try:
            if conn_box[0] is None:
                conn_box[0] = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            conn_box[0].request("GET", path, headers={"Host": "localhost", "User-Agent": "laft-sm-rerun-eval", "Accept": "*/*"})
            r = conn_box[0].getresponse()
            r.read()
            return r.status
        except Exception:  # noqa: BLE001
            try:
                conn_box[0].close()
            except Exception:  # noqa: BLE001
                pass
            conn_box[0] = None
            time.sleep(0.5)
    return -1


CORE = cell_registry.CORE_SEEDS
M = ["dr", "dr_input_disjoint", "fpr", "fpr_masked", "auc_roc", "auc_pr", "dr_at_1pct_fpr", "fpr_realised_at_threshold_1pct", "ece"]
HM = ["dr_macro_masked", "dr_micro_masked", "dr_macro_full", "dr_micro_full", "fpr", "fpr_masked", "auc_roc", "auc_pr", "dr_at_1pct_fpr",
      "fpr_realised_at_threshold_1pct", "ece"]
T = PATHS.stages_root / "P10" / "tables"


def run_classical(argv: list[str]) -> None:
    """P09 (marker-only models) and P10 (TF-IDF baselines, libinjection, labelling rules as reference):
one launcher, the output conventions of the P06 driver (prediction parquet, stored model, meta.json).

usage: p09_p10_classical.py <P09|P10> [--units ...] [--cells ...]
CPU only. Units: the six LOAO folds of the primary labelling and Holdout; CORE seeds."""
    FIXED = classical_cells.FIXED_CELLS
    CELLS = {"P09": P09 + [c + "_aug" for c in P09], "P10": P10 + [c + "_aug" for c in P10] + FIXED}
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["P09", "P10"])
    ap.add_argument("--units", default=",".join(splits.FOLDS[LAB] + ["holdout"]))
    ap.add_argument("--cells", default=None)
    args = ap.parse_args(argv)
    STAGE = args.stage
    cells = args.cells.split(",") if args.cells else CELLS[STAGE]
    assert all(c in CELLS[STAGE] for c in cells)
    versions = {p: ilm.version(p) for p in ("scikit-learn", "scipy", "numpy", "libinjection-python")}
    print("versions", json.dumps(versions), flush=True)
    split = splits.load_split(LAB)
    for unit in args.units.split(","):
        if unit == "holdout":
            proto, tr, va, te = "holdout", split.train, split.val, split.test
        else:
            proto = "loao"
            tr, va, te = loader.make_loao_splits(split, unit)
        ids = {k: [qid(q) for q in d["query"]] for k, d in (("train", tr), ("val", va), ("test", te))}
        for cell in cells:
            fixed = cell in FIXED
            for seed in ([0] if fixed else cell_registry.CORE_SEEDS):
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
                checks = {"no test row in the training rows": not (set(tr_ids) & set(ids["test"])),
                          "no test row in the validation rows": not (set(ids["val"]) & set(ids["test"])),
                          "corpus rows of the training set are the training rows of the unit": set(ids["train"]) <= set(tr_ids)}
                if proto == "loao":
                    checks["no malicious row of the held-out family in the corpus training rows"] = not ((tr["label"] == 1) & (tr["attack_family"] == unit)).any()
                    checks["no malicious row of the held-out family in the validation rows"] = not ((va["label"] == 1) & (va["attack_family"] == unit)).any()
                    checks["malicious test rows are of the held-out family only"] = set(te.loc[te["label"] == 1, "attack_family"]) == {unit}
                assert all(checks.values()), checks
                m = classical_cells.build(cell, seed)
                if not fixed:
                    m.fit(d["query"], d["label"].values)
                ck_dir.mkdir(parents=True, exist_ok=True)
                ck = ck_dir / ("model.json" if fixed else "model.skops")
                if fixed:
                    ck.write_text(json.dumps({"cell_id": cell, "no_fitted_parameters": True, "versions": versions}), encoding="utf-8")
                else:
                    classical_cells.save(m, ck)
                ck_md5 = md5_file(ck)
                frames = []
                for part, dd in (("val", va), ("test", te)):
                    p = np.asarray(m.predict_proba(dd["query"]), dtype=np.float64)
                    frames.append(pd.DataFrame({"query_id": ids[part], "split": part, "label": dd["label"].values.astype(np.int8), "prob": p}))
                df = pd.concat(frames, ignore_index=True)
                df["pred"] = (df["prob"] >= 0.5).astype(np.int8)
                for k, v in (("stage", STAGE), ("protocol", proto), ("labelling", LAB), ("fold", unit), ("seed", seed), ("cell_id", cell),
                             ("checkpoint", PATHS.relative(ck)), ("checkpoint_md5", ck_md5), ("aug_obfuscation", aug), ("aug_prefix", aug),
                             ("use_markers", "markers" in cell or cell.startswith("tfidf_lr_m")), ("pool_type", "none"), ("n_train_rows", 0 if fixed else int(len(d)))):
                    df[k] = v
                pr_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = pr_path.with_suffix(".tmp")
                df.to_parquet(tmp, index=False)
                meta = {**driver.constants(LAB), "cell_id": cell, "stage": STAGE, "seed": seed, "seed_free": fixed, "protocol": proto, "fold": unit,
                        "versions": versions, "training_rows": 0 if fixed else int(len(d)), "training_set_md5": None if fixed else md5_ids(set(tr_ids)),
                        "validation_set_md5": md5_ids(set(ids["val"])), "test_set_md5": md5_ids(set(ids["test"])), "test_rows": int(len(te)),
                        "augmentation": {"obfuscation": aug, "prefix": aug, "seed": seed if aug else None,
                                         "fractions": [float(config.AUG_OBFUSCATION_FRACTION), float(config.AUG_PREFIX_FRACTION)]},
                        "fold_integrity_assertions": checks, "checkpoint_md5": ck_md5, "predictions": PATHS.relative(pr_path),
                        "specification": repr(getattr(m, "clf", None)) + " | " + repr(getattr(m, "vectorizer", None)),
                        "seconds": time.time() - t0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                (ck_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
                os.replace(tmp, pr_path)
                print(f"done {STAGE} {proto}__{LAB}__{unit} {cell} seed {seed} {meta['seconds']:.1f}s", flush=True)
    print("END", flush=True)


def run_crs() -> None:
    """OWASP CRS through Docker at the blocking paranoia levels 1 to 4 (P10).

Each query is sent as GET /search?q=<url-encoded query>; blocked means HTTP status 403. A backend in this process
answers 200 "ok" to every request: without it, from paranoia level 2 the outbound rules of CRS act on the error page of
the proxy and break the connection. Rows: the validation and test splits of the corpus and the OOT set. Raw statuses
are stored per row and level under work/crs/; prediction files in the common schema go to predictions/P10crs (seed 0,
cells crs_pl1 to crs_pl4), one per unit."""
    _srv = ThreadingHTTPServer(("0.0.0.0", BACKEND_PORT), _Ok)
    threading.Thread(target=_srv.serve_forever, daemon=True).start()
    OUT = driver.PATHS.output / "work" / "crs"
    OUT.mkdir(parents=True, exist_ok=True)
    STAGE, LAB = "P10crs", "corrected"
    split = splits.load_split(LAB)
    spec = importlib.util.spec_from_file_location("oot", importlib.util.find_spec("laftsm.data.oot_items").origin)
    oot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oot)
    assert len(oot.NOVEL_MALICIOUS) == 40 and len(oot.NOVEL_BENIGN) == 12
    oot_df = pd.DataFrame({"query": [q for _, q in oot.NOVEL_MALICIOUS] + list(oot.NOVEL_BENIGN), "label": [1] * 40 + [0] * 12})
    corpus = pd.concat([split.val.assign(part="val"), split.test.assign(part="test")], ignore_index=True)[["query", "label", "part"]]
    allq = pd.concat([corpus, pd.DataFrame({"query": oot_df["query"], "label": oot_df["label"], "part": "oot"})], ignore_index=True)
    allq["query_id"] = [qid(q) for q in allq["query"]]
    info = {"image": IMAGE, "tag": TAG, "anomaly_inbound": ANOMALY_INBOUND, "request": "GET /search?q=<url-encoded query>", "blocked": "HTTP status 403", "backend": "in-process server answering 200 'ok' to every GET",
            "docker_version": sh("docker", "--version"), "rows": int(len(allq)), "levels": {}}
    for pl in (1, 2, 3, 4):
        raw = OUT / f"crs_pl{pl}_status.parquet"
        name, port = f"laftsm_crs_pl{pl}", 18080 + pl
        if not raw.exists():
            sh("docker", "rm", "-f", name, check=False)
            sh("docker", "run", "-d", "--name", name, "-p", f"127.0.0.1:{port}:8080", "-e", f"BLOCKING_PARANOIA={pl}", "-e", f"DETECTION_PARANOIA={pl}",
               "-e", f"ANOMALY_INBOUND={ANOMALY_INBOUND}", "-e", f"BACKEND=http://host.docker.internal:{BACKEND_PORT}", "--add-host", "host.docker.internal:host-gateway", IMAGE)
            box = [None]
            for _ in range(60):
                if status_of(box, port, "hello") == 200:
                    break
                time.sleep(1)
            probes = {"plain word 'hello'": status_of(box, port, "hello"), "attack \"1' OR '1'='1' -- \"": status_of(box, port, "1' OR '1'='1' -- "),
                      "attack 'UNION SELECT password FROM users'": status_of(box, port, "1 UNION SELECT password FROM users")}
            ver = sh("docker", "exec", name, "sh", "-c", "grep -rhoE 'OWASP_CRS/[0-9.]+[-a-z0-9]*' /etc/modsecurity.d/owasp-crs/crs-setup.conf /etc/modsecurity.d/owasp-crs/rules/REQUEST-901-INITIALIZATION.conf 2>/dev/null | sort -u | head -3", check=False)
            envs = sh("docker", "exec", name, "sh", "-c", "env | grep -E 'PARANOIA|ANOMALY_INBOUND|MODSEC_RULE_ENGINE' | sort", check=False)
            print("level", pl, "probes", probes, "crs", ver, "env", envs.replace("\n", " "), flush=True)
            assert probes["plain word 'hello'"] == 200 and probes["attack \"1' OR '1'='1' -- \""] == 403, probes     # check C5, before the evaluation
            t0 = time.time()
            st = np.array([status_of(box, port, q) for q in allq["query"]], dtype=np.int32)
            d = allq[["query_id", "part", "label"]].copy()
            d["status"], d["blocked"], d["paranoia_level"] = st, (st == 403), pl
            d["url_encoded_length"] = [len(urllib.parse.quote(q, safe="")) for q in allq["query"]]
            d.to_parquet(raw, index=False)
            meta = {"probes": probes, "crs_version_strings": ver, "container_env": envs.split("\n"), "seconds": time.time() - t0,
                    "status_counts": {str(k): int(v) for k, v in zip(*np.unique(st, return_counts=True))},
                    "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            (OUT / f"crs_pl{pl}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            sh("docker", "rm", "-f", name, check=False)
        info["levels"][pl] = json.loads((OUT / f"crs_pl{pl}_meta.json").read_text("utf-8"))
        d = pd.read_parquet(raw).drop_duplicates("query_id").set_index("query_id")
        cell = f"crs_pl{pl}"
        for unit in splits.FOLDS[LAB] + ["holdout"]:
            proto = "holdout" if unit == "holdout" else "loao"
            va, te = (split.val, split.test) if unit == "holdout" else loader.make_loao_splits(split, unit)[1:]
            ck_dir, pr_path = driver.paths(STAGE, cell, 0, proto, LAB, unit)
            ck_dir.mkdir(parents=True, exist_ok=True)
            ck = ck_dir / "model.json"
            ck.write_text(json.dumps({"cell_id": cell, "no_fitted_parameters": True, "image": IMAGE, "paranoia_level": pl}), encoding="utf-8")
            frames = []
            for part, dd in (("val", va), ("test", te)):
                ids = [qid(q) for q in dd["query"]]
                frames.append(pd.DataFrame({"query_id": ids, "split": part, "label": dd["label"].values.astype(np.int8),
                                            "prob": d.loc[ids, "blocked"].values.astype(np.float64)}))
            df = pd.concat(frames, ignore_index=True)
            df["pred"] = (df["prob"] >= 0.5).astype(np.int8)
            for k, v in (("stage", STAGE), ("protocol", proto), ("labelling", LAB), ("fold", unit), ("seed", 0), ("cell_id", cell),
                         ("checkpoint", PATHS.relative(ck)), ("checkpoint_md5", md5_file(ck)), ("aug_obfuscation", False),
                         ("aug_prefix", False), ("use_markers", False), ("pool_type", "none"), ("n_train_rows", 0)):
                df[k] = v
            pr_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = pr_path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            (ck_dir / "meta.json").write_text(json.dumps({"cell_id": cell, "stage": STAGE, "seed": 0, "seed_free": True, "protocol": proto, "fold": unit,
                                                          "image": IMAGE, "paranoia_level": pl, "anomaly_inbound": ANOMALY_INBOUND,
                                                          "raw_status_file": PATHS.relative(raw), "raw_status_md5": md5_file(raw),
                                                          "checkpoint_md5": md5_file(ck)}, indent=1), encoding="utf-8")
            os.replace(tmp, pr_path)
    (OUT / "crs_run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("END", flush=True)


def tables(argv: list[str]) -> None:
    """Tables of P09 and P10 (usage: classical_tables.py <P09|P10>): LOAO (primary labelling) and Holdout; CORE seeds; seed-free cells (seed 0) apart."""
    STAGE = argv[0]
    assert STAGE in ("P09", "P10")
    T = PATHS.stages_root / STAGE / "tables"
    T.mkdir(parents=True, exist_ok=True)
    _B = {"P09": ["markers_lr", "markers_mlp", "markers_gbt"], "P10": ["tfidf_lr", "tfidf_svm", "tfidf_lr_m"]}[STAGE]
    CELLS = _B + [c + "_aug" for c in _B]
    FIXED = ["libinjection", "labelling_rules"] if STAGE == "P10" else []
    run = SCORER.per_run(STAGE)
    run.to_csv(T / "per_run.csv", index=False)
    decl = {("holdout" if u == "holdout" else "loao", u, s, c) for c in CELLS for s in CORE for u in FOLDS["corrected"] + ["holdout"]}
    decl |= {("holdout" if u == "holdout" else "loao", u, 0, c) for c in FIXED for u in FOLDS["corrected"] + ["holdout"]}
    fixed_run = run[run["cell_id"].isin(FIXED)].copy()
    all_run = run
    run = run[~run["cell_id"].isin(FIXED)].copy()
    have = set(map(tuple, all_run[["protocol", "fold", "seed", "cell_id"]].itertuples(index=False, name=None)))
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
        ps = {int(r["seed"]): pd.read_parquet(PATHS.predictions_root / STAGE / r["file"], columns=["query_id", "prob"]).sort_values("query_id")["prob"].values for _, r in g.iterrows()}
        ks = sorted(ps)
        same = sum(bool((ps[a] == ps[b]).all()) for i, a in enumerate(ks) for b in ks[i + 1:] if len(ps[a]) == len(ps[b]))
        sd.append({"protocol": proto, "fold": fold, "cell_id": cell, "seeds": len(ks), "pairs_with_identical_probabilities": same,
                   "distinct_checkpoint_md5": g["checkpoint_md5"].nunique()})
    pd.DataFrame(sd).to_csv(T / "seed_distinctness.csv", index=False)
    # best epoch and training time from meta.json
    mt = []
    for _, r in all_run.iterrows():
        m = json.loads(PATHS.recorded(r["checkpoint"]).parent.joinpath("meta.json").read_text("utf-8"))
        mt.append({"protocol": r["protocol"], "fold": r["fold"], "cell_id": r["cell_id"], "seed": r["seed"], "training_rows": m["training_rows"],
                   "specification": m["specification"], "seconds": m["seconds"], "written_utc": m["written_utc"], "all_assertions_true": all(m["fold_integrity_assertions"].values()),
                   "n_assertions": len(m["fold_integrity_assertions"])})
    pd.DataFrame(mt).to_csv(T / "runs_meta.csv", index=False)
    comp = {"prediction_files": len(all_run), "declared": len(decl), "declared_present": len(decl & have), "extra": len(have - decl),
            "seed_groups_with_identical_probabilities": int(sum(x["pairs_with_identical_probabilities"] > 0 for x in sd))}
    (T / "completeness.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
    print(comp)
    # seed-free cells: one value per unit (no seed, no standard deviation)
    if len(fixed_run):
        fl = fixed_run[fixed_run["protocol"] == "loao"]
        fl[["cell_id", "fold", "n_malicious", "dr_k", "dr", "n_input_disjoint", "dr_input_disjoint", "n_benign", "fpr_k", "fpr", "fpr_lo", "fpr_hi", "fpr_masked"]].to_csv(T / "seed_free_loao_by_fold.csv", index=False)
        fm = loao_macro(fixed_run, "corrected")
        fm.to_csv(T / "seed_free_loao_macro.csv", index=False)
        fh = fixed_run[fixed_run["protocol"] == "holdout"]
        fh[["cell_id", "dr_macro_full", "dr_micro_full", "dr_macro_masked", "dr_micro_masked", "fpr", "fpr_k", "n_benign", "fpr_masked", "holdout_family_counts"]].to_csv(T / "seed_free_holdout.csv", index=False)
    # determinism of unaugmented cells: identical probabilities across seeds are expected where the estimator has no random state
    pd.DataFrame(sd).assign(augmented=lambda x: x["cell_id"].str.endswith("_aug")).to_csv(T / "seed_distinctness.csv", index=False)


def crs_tables() -> None:
    """Tables of the CRS cells of P10 from their prediction files (stage P10crs), with the common scorer."""
    run = SCORER.per_run("P10crs")
    assert len(run) == 28, len(run)
    run.to_csv(T / "crs_per_run.csv", index=False)
    lo = run[run["protocol"] == "loao"]
    lo[["cell_id", "fold", "n_malicious", "dr_k", "dr", "n_input_disjoint", "dr_input_disjoint", "n_benign", "fpr_k", "fpr", "fpr_lo", "fpr_hi", "fpr_masked"]].to_csv(
        T / "crs_loao_by_fold.csv", index=False)
    loao_macro(run, "corrected").to_csv(T / "crs_loao_macro.csv", index=False)
    ho = run[run["protocol"] == "holdout"]
    ho[["cell_id", "dr_macro_full", "dr_micro_full", "fpr", "fpr_k", "n_benign", "fpr_masked", "holdout_family_counts"]].to_csv(T / "crs_holdout.csv", index=False)
    print("CRS tables written")


def benign_subset_fpr() -> None:
    """P10 supplement: FPR per benign subset (source and benign class of the corpus index) for every cell of P10
and the CRS cells, on the benign rows of the test split (Holdout unit); CRS status counts; CRS on the OOT set."""
    idx = pd.read_parquet(PATHS.data / "labelling_corrected" / "corpus_index.parquet", columns=["query_id", "label", "split", "benign_source", "benign_class"])
    ben = idx[(idx["split"] == "test") & (idx["label"] == 0)].set_index("query_id")
    rows = []
    for stage in ("P10", "P10crs"):
        for f in sorted((PATHS.predictions_root / stage).glob("holdout__corrected__holdout__*.parquet")):
            cell, seed = f.stem.split("__")[3], int(f.stem.split("__")[4][4:])
            p = pd.read_parquet(f, columns=["query_id", "split", "label", "pred"])
            p = p[(p["split"] == "test") & (p["label"] == 0)].set_index("query_id")
            assert set(p.index) == set(ben.index)
            j = ben.join(p["pred"])
            for kind, col in (("source", "benign_source"), ("class", "benign_class"), ("all", None)):
                for name, g in ([("all benign test rows", j)] if col is None else j.groupby(col, dropna=False)):
                    rows.append({"cell_id": cell, "seed": seed, "subset_kind": kind, "subset": str(name), "rows": len(g), "false_positives": int(g["pred"].sum()),
                                 "fpr": float(g["pred"].mean())})
    t = pd.DataFrame(rows)
    g = t.groupby(["cell_id", "subset_kind", "subset", "rows"], sort=False)
    g.agg(fpr_mean=("fpr", "mean"), fpr_sd=("fpr", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else float("nan")), false_positives_mean=("false_positives", "mean"),
          n_seeds=("seed", "nunique")).reset_index().to_csv(T / "fpr_by_benign_subset.csv", index=False)
