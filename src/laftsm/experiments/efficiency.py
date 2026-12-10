"""Latency."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psutil
import torch
from gensim.models import FastText
from threadpoolctl import threadpool_info, threadpool_limits

from laftsm.data import splits
from laftsm.experiments.common import md5_file
from laftsm.gate.escalation import ZeroDayGate
from laftsm.models import fasttext_embedder as fte, tokeniser
from laftsm.models.marker_features import extract_marker_features
from laftsm.models.mlp_classifier import ModelWrapper
from laftsm.models.transformer_classifier import load_transformer
from laftsm.preprocessing import normalize_query
from laftsm.runtime import PATHS
from laftsm.training import driver, trainer


def other_processes():
    me = os.getpid()
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
        except Exception:  # noqa: BLE001
            continue
        if p.info["pid"] != me and "python" in (p.info["name"] or "").lower() and ("laftsm" in cl or "src/" in cl or "scripts" in cl):
            out.append({"pid": p.info["pid"], "cmdline": cl[:300]})
    return out


def ck_of(stage, cell):
    ck_dir, pr = driver.paths(stage, cell, 42, "holdout", "corrected", "holdout")
    h = pd.read_parquet(pr).iloc[0]
    ck = PATHS.recorded(h["checkpoint"])
    assert md5_file(ck) == h["checkpoint_md5"]
    return ck, pr, json.loads((ck.parent / "meta.json").read_text("utf-8"))


L = PATHS.output / "work" / "latency"
T = PATHS.stages_root / "P20" / "tables"
CPU_PATHS = ["normalise", "markers", "tokenise_embed", "classify", "fast_path", "gate_decision", "codebert_forward", "minilm_forward"]
GPU_PATHS = ["fast_path", "codebert_forward", "minilm_forward"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def utc(p):
    return datetime.fromtimestamp(os.stat(p).st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def rel(p):
    return PATHS.relative(p)


def stats(a):
    q1, q3 = np.percentile(a, [25, 75])
    return {"n": int(a.size), "median_ms": float(np.median(a)), "q1_ms": float(q1), "q3_ms": float(q3), "iqr_ms": float(q3 - q1),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "sd_ms": float(a.std(ddof=1)),
            "min_ms": float(a.min()), "max_ms": float(a.max())}


def run(argv: list[str]) -> None:
    """P20: latency of the fast path, the gate decision and the tiebreakers (rationale, design 1 to 4).
usage: p20_latency.py [--smoke] (smoke: 2 x 20 timings after 5 warm-up calls, written to out/latency_smoke/)"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    OUT = PATHS.output / "work" / ("latency_smoke" if args.smoke else "latency")
    OUT.mkdir(parents=True, exist_ok=True)
    N_RUNS, N_TIMED, N_WARM = (2, 20, 5) if args.smoke else (5, 1000, 100)
    torch.set_num_threads(1)
    threadpool_limits(1)
    before = other_processes()
    assert not before, f"other experiment processes are alive: {before}"
    split = splits.load_split("corrected")
    te = split.test.reset_index(drop=True)
    rows = te.iloc[np.sort(np.random.default_rng(42).choice(len(te), size=1000, replace=False))].reset_index(drop=True)
    Q = rows["query"].tolist()
    IDS = [splits.qid(q) for q in Q]
    ck, pr, meta = ck_of("P06", "attn_m_aug")
    ft = FastText.load(str(PATHS.recorded(meta["fasttext_file"])))
    def fast_wrapper(device):
        c = trainer.load_checkpoint(str(ck), device=device)
        return ModelWrapper(c["pooler"], c["mlp"], device=device)
    w = fast_wrapper("cpu")
    tk_all = tokeniser.tokenize_dataframe(Q)
    X_all, M_all, MK_all = fte.get_sequence_matrix(tk_all, ft), fte.build_padding_mask(tk_all), extract_marker_features(Q)
    # gate fitted as in P14 (training and validation rows of the Holdout unit)
    gate = ZeroDayGate(w, codebert_wrapper=None, device="cpu", ood_restrict_benign=True)
    tr, va = split.train, split.val
    tktr, tkva = tokeniser.tokenize_dataframe(tr["query"].tolist()), tokeniser.tokenize_dataframe(va["query"].tolist())
    gate.fit(fte.get_sequence_matrix(tktr, ft), fte.build_padding_mask(tktr), extract_marker_features(tr["query"].tolist()), tr["label"].values.astype(np.float32),
             fte.get_sequence_matrix(tkva, ft), fte.build_padding_mask(tkva), extract_marker_features(va["query"].tolist()))
    del tktr, tkva
    def fast_path(q, wr):
        tk = tokeniser.tokenize_dataframe([q])
        return wr.predict_proba(fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk), markers_np=extract_marker_features([q]))
    def gate_decision(q):
        tk = tokeniser.tokenize_dataframe([q])
        return gate.decide_batch([q], fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk))[0]
    def time_path(name, fn, device):
        for i in range(N_WARM):
            fn(i % len(Q))
        if device == "cuda":
            torch.cuda.synchronize()
        runs = np.empty((N_RUNS, N_TIMED), dtype=np.float64)
        for r in range(N_RUNS):
            for i in range(N_TIMED):
                t0 = time.perf_counter()
                fn(i % len(Q))
                if device == "cuda":
                    torch.cuda.synchronize()
                runs[r, i] = (time.perf_counter() - t0) * 1000.0
            print(f"  {name} {device} run {r}: median {np.median(runs[r]):.4f} ms", flush=True)
        np.save(OUT / f"raw_ms__{name}__{device}.npy", runs)
        return runs
    pools_during = threadpool_info()
    paths = [("normalise", lambda i: normalize_query(Q[i]), "cpu"),
             ("markers", lambda i: extract_marker_features([Q[i]]), "cpu"),
             ("tokenise_embed", lambda i: (lambda tk: (fte.get_sequence_matrix(tk, ft), fte.build_padding_mask(tk)))(tokeniser.tokenize_dataframe([Q[i]])), "cpu"),
             ("classify", lambda i: w.predict_proba(X_all[i:i + 1], M_all[i:i + 1], markers_np=MK_all[i:i + 1]), "cpu"),
             ("fast_path", lambda i: fast_path(Q[i], w), "cpu"),
             ("gate_decision", lambda i: gate_decision(Q[i]), "cpu")]
    for name, fn, dev in paths:
        time_path(name, fn, dev)
    outputs = {"fast_path_cpu": np.array([float(fast_path(q, w)[0]) for q in Q]),
               "gate_escalated": np.array([bool(gate_decision(q).escalated) for q in Q])}
    for cell in ("codebert", "minilm"):
        tck, tpr, tmeta = ck_of("P11", cell)
        tw = load_transformer(tck, device="cpu")
        time_path(f"{cell}_forward", lambda i, tw=tw: tw.predict_proba([Q[i]]), "cpu")
        outputs[f"{cell}_cpu"] = np.array([float(tw.predict_proba([q])[0]) for q in Q])
        del tw
    if torch.cuda.is_available():
        wg = fast_wrapper("cuda")
        time_path("fast_path", lambda i: fast_path(Q[i], wg), "cuda")
        outputs["fast_path_cuda"] = np.array([float(fast_path(q, wg)[0]) for q in Q])
        for cell in ("codebert", "minilm"):
            tck, tpr, tmeta = ck_of("P11", cell)
            tw = load_transformer(tck, device="cuda")
            time_path(f"{cell}_forward", lambda i, tw=tw: tw.predict_proba([Q[i]]), "cuda")
            outputs[f"{cell}_cuda"] = np.array([float(tw.predict_proba([q])[0]) for q in Q])
            del tw
    pd.DataFrame({"query_id": IDS, "label": rows["label"].values, **outputs}).to_parquet(OUT / "timing_rows_outputs.parquet", index=False)
    after = other_processes()
    try:
        import subprocess
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        cpu = "UNKNOWN"
    (OUT / "machine.json").write_text(json.dumps({
        "cpu_model": cpu, "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(logical=True),
        "memory_gb": round(psutil.virtual_memory().total / 2**30, 1), "platform": platform.platform(), "python": sys.version.split()[0],
        "torch": torch.__version__, "numpy": np.__version__, "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_threads": torch.get_num_threads(), "threadpools_during_timing": pools_during, "rerun_processes_before": before, "rerun_processes_after": after,
        "protocol": {"runs": N_RUNS, "timed_calls_per_run": N_TIMED, "warm_up_calls": N_WARM, "batch_size": 1, "timing_rows": len(Q), "timing_rows_seed": 42},
        "checkpoints": {"attn_m_aug": PATHS.relative(ck), "fasttext": meta["fasttext_file"]},
        "gate": {"ood_threshold": gate.ood_threshold, "restricted": True},
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1, default=str), encoding="utf-8")
    print("END", flush=True)


def tables() -> None:
    """P20 tables: summaries of the raw timings and the expected mean latency."""
    rows = []
    for f in sorted(L.glob("raw_ms__*.npy")):
        _, name, dev = f.stem.split("__")
        r = np.load(f)
        a = r.ravel()
        q1, q3 = np.percentile(a, [25, 75])
        rows.append({"path": name, "device": dev, "n": a.size, "runs": r.shape[0], "median_ms": float(np.median(a)), "q1_ms": float(q1), "q3_ms": float(q3), "iqr_ms": float(q3 - q1),
                     "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "sd_ms": float(a.std(ddof=1)),
                     "min_ms": float(a.min()), "max_ms": float(a.max()), **{f"median_ms_run{i}": float(np.median(r[i])) for i in range(r.shape[0])}})
    s = pd.DataFrame(rows)
    s.to_csv(T / "latency_summary.csv", index=False)
    p14 = pd.read_csv(PATHS.stages_root / "P14" / "tables" / "loao_macro_core_seeds.csv")
    out = pd.read_parquet(L / "timing_rows_outputs.parquet")
    cpu = s[s["device"] == "cpu"].set_index("path")
    ex = []
    for _, r in p14.iterrows():
        tb = r["tiebreaker"]
        for src, rate in (("P14 LOAO, mean over five technique folds and CORE seeds", float(r["escalation_rate_mean_over_folds_mean"])),
                          ("1,000 timing rows of this stage (restricted gate)", float(out["gate_escalated"].mean()) if r["gate"] == "restricted" else float("nan"))):
            if rate != rate:
                continue
            ex.append({"gate": r["gate"], "tiebreaker": tb, "escalation_rate_source": src, "escalation_rate": rate, "gate_decision_mean_ms": float(cpu.loc["gate_decision", "mean_ms"]),
                       "tiebreaker_forward_mean_ms": float(cpu.loc[f"{tb}_forward", "mean_ms"]),
                       "expected_mean_ms": float(cpu.loc["gate_decision", "mean_ms"] + rate * cpu.loc[f"{tb}_forward", "mean_ms"]),
                       "tiebreaker_alone_mean_ms": float(cpu.loc[f"{tb}_forward", "mean_ms"])})
    pd.DataFrame(ex).to_csv(T / "expected_mean_latency_cpu.csv", index=False)
    m = json.loads((L / "machine.json").read_text("utf-8"))
    (T / "machine.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(s[["path", "device", "median_ms", "mean_ms", "p99_ms"]].to_string())


def supplementary_tables() -> None:
    """Supplementary tables of P20, so that every reported timing figure is read from a table file. Reads the raw
timings, machine.json, the outputs of the timed calls, the stage logs, the prediction files of P06, P11 and P14, the P14
tables and the stored v1 and v2 latency files (read only). Computes no timing and loads no model. Writes only under
stages/P20/tables/.
Tables:
- raw_timing_files.csv: every raw timing file, its shape, type, md5 and write time;
- per_run_summary.csv: the summary statistics of each run of each path;
- timing_rows_summary.csv: the 1,000 timing rows, their labels and the reproduction of their selection;
- checkpoints_used.csv: the checkpoints of the timed models, md5 on disk against the prediction files, meta.json fields;
- thread_settings.csv, threadpools_during_timing.csv: thread settings from the log and machine.json, with the columns
  what and architecture;
- process_lists.csv, machine_json_keys.csv: what the stage stored about other processes;
- timing_window.csv, timing_window_file_writes.csv: files of the repository whose last write lies between the end of
  the smoke run and the end of the timing run (post hoc, descriptive);
- c4_max_differences.csv, c4_gate_flags.csv: outputs of the timed functions against the stored predictions;
- escalation_rate_sources.csv, escalation_rate_timing_rows.csv: the escalation rates and their P14 source rows;
- comparison_v1_v2.csv, comparison_ratios.csv: the stored v1 and v2 latencies beside this stage;
- comparison_protocol.csv, comparison_protocol_evidence.csv: input set, checkpoint, thread setting, runs and calls,
  warm-up, dispersion, normalisation and machine of v1, v2 and this stage, each value with the file lines it is read
  from; comparison_v1_v2.csv carries five of them per row;
- runtime_from_file_times.csv: the span of the file writes of the smoke run and of the timing (a lower bound);
- row_variance.csv, per_row_mean_ms.csv, escalated_rows_tiebreaker_means.csv: decomposition of the timings by row and
  the tiebreaker means on the escalated rows against all rows (post hoc, descriptive)."""
    order = [(p, "cpu") for p in CPU_PATHS] + [(p, "cuda") for p in GPU_PATHS]
    raw, per_run = [], []
    for path, dev in order:
        f = L / f"raw_ms__{path}__{dev}.npy"
        a = np.load(f)
        raw.append({"path": path, "device": dev, "file": rel(f), "md5": md5(f), "runs": a.shape[0], "calls_per_run": a.shape[1], "dtype": str(a.dtype),
                    "all_finite": bool(np.isfinite(a).all()), "all_positive": bool((a > 0).all()), "written_utc": utc(f)})
        for r in range(a.shape[0]):
            per_run.append({"path": path, "device": dev, "run": r, **stats(a[r])})
    pd.DataFrame(raw).to_csv(T / "raw_timing_files.csv", index=False)
    summ = pd.read_csv(T / "latency_summary.csv")
    cmp_rows = []
    for path, dev in [(p, d) for d in ("cpu", "cuda") for p in GPU_PATHS]:
        r = summ[(summ["path"] == path) & (summ["device"] == dev)].iloc[0]
        cmp_rows.append({"source": "P20", "file": rel(T / "latency_summary.csv"), "source_data_row": int(r.name), "source_model": path, "source_device": dev, "path": path,
                         "device": dev, "mean_ms": float(r["mean_ms"]), "median_ms": float(r["median_ms"]), "p95_ms": float(r["p95_ms"]), "p99_ms": float(r["p99_ms"])})
    cmp = pd.DataFrame(cmp_rows)
    rat_rows = []
    for (s_, d_), g in cmp.groupby(["source", "device"], sort=False):
        g = g.set_index("path")
        rat_rows.append({"source": s_, "device": d_, "codebert_over_fast_path_mean": float(g.loc["codebert_forward", "mean_ms"] / g.loc["fast_path", "mean_ms"]),
                         "codebert_over_fast_path_median": float(g.loc["codebert_forward", "median_ms"] / g.loc["fast_path", "median_ms"]),
                         "minilm_over_fast_path_mean": float(g.loc["minilm_forward", "mean_ms"] / g.loc["fast_path", "mean_ms"]),
                         "minilm_over_fast_path_median": float(g.loc["minilm_forward", "median_ms"] / g.loc["fast_path", "median_ms"])})
    pd.DataFrame(rat_rows).to_csv(T / "comparison_ratios.csv", index=False)
