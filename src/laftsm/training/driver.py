"""Training driver: one unit (labelling, protocol, fold) at a time, all requested seeds and cells.

Writes one checkpoint with meta.json and one per-query prediction file per run. No metric is computed here; the scorer
reads the prediction files. Units are prepared by the caller as data frames (train, validation, test).

A run whose prediction file and meta.json exist is reused only if its recorded inputs, configuration and
implementation equal the present ones (reuse_status); otherwise the driver stops rather than overwrite it.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import laftsm.config as config
import laftsm.data.obfuscation_augmentation as obf_mod
import laftsm.data.prefix_augmentation as pre_mod
import laftsm.models.fasttext_embedder as fte
import laftsm.models.tokeniser as tokeniser
import laftsm.training.trainer as trainer
from laftsm import runtime
from laftsm.data import loader as _loader
from laftsm.labelling import corrected_labeller as _labeller
from laftsm.models.marker_features import extract_marker_features
from laftsm.models.mlp_classifier import ModelWrapper
from laftsm.runtime import PATHS
from laftsm.training import cells as cell_registry
from laftsm.training import provenance

REPO = runtime.REPOSITORY_ROOT
MODELS = PATHS.models_root
PREDS = PATHS.predictions_root
OUT = PATHS.output
# source files whose content determines a trained model; their joint md5 is the implementation identity of a run
IMPLEMENTATION_FILES = ["config.py", "data/loader.py", "data/obfuscation_augmentation.py", "data/prefix_augmentation.py",
                        "models/attention_pool.py", "models/fasttext_embedder.py", "models/marker_features.py",
                        "models/mlp_classifier.py", "models/tokeniser.py", "preprocessing.py", "training/cells.py",
                        "training/mixup.py", "training/trainer.py", "training/driver.py", "utils.py"]


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
    except Exception:  # noqa: BLE001
        return "UNKNOWN"


_CONST = {}


def constants(labelling: str) -> dict:
    if not _CONST:
        _CONST.update({
            "git_head": git_head(),
            "corpus_index_md5": md5_file(PATHS.data / "labelling_corrected" / "corpus_index.parquet"),
            "corrected_labeller_md5": md5_file(_labeller.__file__),
            "original_labeller_md5_src_data_loader": md5_file(_loader.__file__),
            "merged_corpus_md5": md5_file(PATHS.data / "Modified_SQL_Merged.csv"),
            "implementation_md5": implementation_md5(),
        })
    return dict(_CONST, labelling=labelling)


def implementation_md5() -> str:
    """md5 over the training-path source files (IMPLEMENTATION_FILES), in order."""
    pkg = Path(config.__file__).resolve().parent
    h = hashlib.md5()
    for rel in IMPLEMENTATION_FILES:
        h.update(rel.encode("utf-8") + b"\0" + (pkg / rel).read_bytes() + b"\0")
    return h.hexdigest()


# meta.json fields that a reused run must match; paths, timings and the git commit are not compared
REUSE_KEYS = ["corpus_index_md5", "corrected_labeller_md5", "original_labeller_md5_src_data_loader", "merged_corpus_md5",
              "implementation_md5", "labelling", "stage", "seed", "protocol", "fold", "cell_id", "marker_feature_mask"]


def _comparable_config(cfg: dict) -> dict:
    out = {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v)) for k, v in cfg.items()}
    out.pop("MODEL_DIR", None)
    return out


def reuse_status(ck_dir: Path, pr_path: Path, expected: dict, cfg: dict) -> str:
    """'absent' if the run has no outputs, 'valid' if its outputs match `expected` and `cfg`, else raise.

    A run is valid when every REUSE_KEYS field and the configuration (paths excluded) equal the present ones and
    the checkpoint has the recorded md5. A run that does not match is stale: the driver stops instead of reusing or
    overwriting it, and the caller chooses another output root or removes the run.
    """
    meta_p = ck_dir / "meta.json"
    if not (pr_path.exists() and meta_p.exists()):
        return "absent"
    meta = json.loads(meta_p.read_text("utf-8"))
    diff = [k for k in REUSE_KEYS if meta.get(k) != expected.get(k)]
    if _comparable_config(meta.get("config", {})) != _comparable_config(cfg):
        diff.append("config")
    if not (ck_dir / "model.pt").exists() or md5_file(ck_dir / "model.pt") != meta.get("checkpoint_md5"):
        diff.append("checkpoint_md5")
    if diff:
        raise RuntimeError(f"stale run {pr_path.name}: {', '.join(diff)} differ from the present inputs; "
                           "use another output root or remove the run")
    return "valid"


def unit_dir(protocol: str, labelling: str, fold: str) -> str:
    return f"{protocol}__{labelling}__{fold}"


def paths(stage, cell, seed, protocol, labelling, fold):
    ud = unit_dir(protocol, labelling, fold)
    ck = MODELS / stage / cell / f"seed{seed}" / ud
    pr = PREDS / stage / f"{ud}__{cell}__seed{seed}.parquet"
    return ck, pr


def run_unit(stage: str, labelling: str, protocol: str, fold: str, train_df, val_df, test_df, seeds, cells, device: str,
             marker_mask_of=None, extra_meta=None, log=print):
    """Train and score every (seed, cell) of one unit. `marker_mask_of(cell)` returns the list of active
    marker names for a cell with a mask, or None."""
    def expected(cell, seed):
        mask = marker_mask_of(cell) if marker_mask_of else None
        return ({**constants(labelling), "stage": stage, "seed": seed, "protocol": protocol, "fold": fold,
                 "cell_id": cell, "marker_feature_mask": mask},
                cell_registry.build_config(cell, seed, device, marker_feature_mask=mask))

    todo = [(s, c) for s in seeds for c in cells
            if reuse_status(*paths(stage, c, s, protocol, labelling, fold), *expected(c, s)) == "absent"]
    if not todo:
        log(f"unit {protocol} {labelling} {fold}: nothing to do")
        return
    qid = provenance.qid
    ud = unit_dir(protocol, labelling, fold)
    rec = provenance.Recorder(OUT / "fold_integrity_runs" / stage / ud, None, labelling, f"{stage}:{ud}")
    rec.fasttext_shared_across_seeds = True
    provenance.install_light(rec)
    ids = {k: [qid(q) for q in d["query"]] for k, d in (("train", train_df), ("val", val_df), ("test", test_df))}
    sets = {k: set(v) for k, v in ids.items()}
    assert not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"]) and not (sets["train"] & sets["val"]), \
        "parts of the unit overlap"
    rec.new_fold(fold)
    rec.fold_sets[fold] = sets
    for k in ("train", "val", "test"):
        rec.event(1, "unit parts", ids[k], part=k)

    q_tr, q_va, q_te = (d["query"].tolist() for d in (train_df, val_df, test_df))
    tok_tr, tok_va, tok_te = (tokeniser.tokenize_dataframe(q) for q in (q_tr, q_va, q_te))
    ft_dir = MODELS / "_fasttext" / stage
    ft_dir.mkdir(parents=True, exist_ok=True)
    fte.MODEL_DIR = ft_dir
    config.MODEL_DIR = ft_dir
    ft_name = f"fasttext__{ud}.bin"
    if (ft_dir / ft_name).exists():
        ft = fte.load_model(ft_name)            # refused by the wrapper unless fold, labelling and corpus match
    else:
        ft = fte.train_fasttext(tok_tr)
        fte.save_model(ft, ft_name)
    ft_md5 = hashlib.md5(ft.wv.vectors_vocab.tobytes() + ft.wv.vectors_ngrams.tobytes()
                         + "|".join(ft.wv.index_to_key).encode("utf-8")).hexdigest()
    X = {k: fte.get_sequence_matrix(t, ft) for k, t in (("train", tok_tr), ("val", tok_va), ("test", tok_te))}
    M = {k: fte.build_padding_mask(t) for k, t in (("train", tok_tr), ("val", tok_va), ("test", tok_te))}
    y = {k: d["label"].values.astype(np.float32) for k, d in (("train", train_df), ("val", val_df), ("test", test_df))}
    Q = {"train": q_tr, "val": q_va, "test": q_te}
    mk_cache = {}

    def markers(part, queries, mask):
        # an empty retained list must not fall through to the unmasked extractor
        assert mask is None or len(mask) > 0, "empty marker mask: a cell with no retained marker must not be trained as an unmasked cell"
        key = (part, None if mask is None else tuple(mask))
        if key not in mk_cache:
            mk_cache[key] = extract_marker_features(queries, feature_mask=list(mask)) if mask else extract_marker_features(queries)
        return mk_cache[key]

    groups = pd.Categorical(train_df["attack_family"]).codes.astype(np.int64)
    n_assert = n_fail = 0
    for seed in seeds:
        rec.seed = seed
        rec.derived[fold] = set()
        aug_cache = {}

        def augmented(recipe, seed=seed, aug_cache=aug_cache):
            if recipe not in aug_cache:
                d = train_df
                if recipe[0]:
                    d = obf_mod.augment_with_structural_obfuscation(d, fraction=float(config.AUG_OBFUSCATION_FRACTION), seed=seed)
                if recipe[1]:
                    d = pre_mod.augment_with_adversarial_prefix(d, fraction=float(config.AUG_PREFIX_FRACTION), seed=seed)
                tk = tokeniser.tokenize_dataframe(d["query"].tolist())
                aug_cache[recipe] = {"X": fte.get_sequence_matrix(tk, ft), "mask": fte.build_padding_mask(tk),
                                     "y": d["label"].values.astype(np.float32),
                                     "groups": pd.Categorical(d["attack_family"]).codes.astype(np.int64),
                                     "queries": d["query"].tolist()}
            return aug_cache[recipe]

        # cells are trained grouped by augmentation recipe, and the arrays of a recipe are released when
        # the group ends (memory); every training call reseeds, so the order does not affect any result
        def _recipe(c):
            d_ = cell_registry.definition(c)
            return (d_["aug_obfuscation"], d_["aug_prefix"])

        last_recipe = None
        for cell in sorted(cells, key=lambda c: (_recipe(c), cells.index(c))):
            ck_dir, pr_path = paths(stage, cell, seed, protocol, labelling, fold)
            if reuse_status(ck_dir, pr_path, *expected(cell, seed)) == "valid":
                continue
            if last_recipe is not None and _recipe(cell) != last_recipe:
                aug_cache.pop(last_recipe, None)
                for k_ in [k_ for k_ in mk_cache if isinstance(k_[0], tuple)]:
                    del mk_cache[k_]
                rec.prune([X["train"], X["val"], X["test"], tok_tr, tok_va, tok_te])
                gc.collect()
            last_recipe = _recipe(cell)
            t0 = time.time()
            mask = marker_mask_of(cell) if marker_mask_of else None
            cfg = cell_registry.build_config(cell, seed, device, marker_feature_mask=mask)
            recipe = (bool(cfg["AUG_OBFUSCATION"]), bool(cfg["AUG_PREFIX"]))
            if recipe == (False, False):
                data = {"X": X["train"], "mask": M["train"], "y": y["train"], "groups": groups,
                        "markers": markers("train", Q["train"], mask)}
            else:
                a = augmented(recipe)
                data = {k: a[k] for k in ("X", "mask", "y", "groups")}
                data["markers"] = markers(("train", recipe, seed), a["queries"], mask)
            val = {"X": X["val"], "mask": M["val"], "y": y["val"], "markers": markers("val", Q["val"], mask)}
            work = MODELS / "_work" / f"{os.getpid()}"
            if work.exists():
                shutil.rmtree(work)
            rec.cell = cell
            n_ev = len(rec.events)
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                res = trainer.run_loao_training(data, val, f"{fold}_{cell}", cfg, model_base_dir=str(work))
            det_warn = sorted({str(w.message)[:200] for w in wlist if "deterministic" in str(w.message).lower()})
            # fold integrity of this run (check C5)
            ev5 = [e for e in rec.events[n_ev:] if e["component"] == 5]
            ev6 = [e for e in rec.events[n_ev:] if e["component"] == 6]
            assert len(ev5) == 1 and len(ev6) == 1, "training call not recorded exactly once"
            tr_set = set(rec.reg_ids(data["X"]) or ["<untraced>"])
            va_set = set(rec.reg_ids(val["X"]) or ["<untraced>"])
            allowed = sets["train"] | (rec.derived[fold] if recipe != (False, False) else set())
            ok = tr_set <= allowed and va_set == sets["val"] and not (tr_set & sets["test"])
            n_assert += 1
            n_fail += 0 if ok else 1
            if not ok:
                rec.dump("events.json")
                raise RuntimeError(f"fold integrity violated: {stage} {ud} {cell} seed {seed}")
            wrapper = ModelWrapper(res["pooler"], res["mlp"], device=device)
            um = wrapper.uses_markers
            assert um == bool(cfg["USE_MARKERS"])
            p_te = wrapper.predict_proba(X["test"], M["test"], markers_np=markers("test", Q["test"], mask) if um else None)
            p_va = wrapper.predict_proba(X["val"], M["val"], markers_np=val["markers"] if um else None)
            best = Path(res["best_path"])
            ck_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(best), str(ck_dir / "model.pt"))
            shutil.rmtree(work, ignore_errors=True)
            ck_md5 = md5_file(ck_dir / "model.pt")
            rel_ck = PATHS.relative(ck_dir / "model.pt")
            d = cell_registry.definition(cell)
            frames = []
            for part, p in (("test", p_te), ("val", p_va)):
                frames.append(pd.DataFrame({"query_id": ids[part], "split": part, "label": y[part].astype(np.int8),
                                            "prob": np.asarray(p, dtype=np.float64)}))
            df = pd.concat(frames, ignore_index=True)
            df["pred"] = (df["prob"] >= 0.5).astype(np.int8)
            for k, v in (("stage", stage), ("protocol", protocol), ("labelling", labelling), ("fold", fold), ("seed", seed),
                         ("cell_id", cell), ("checkpoint", rel_ck), ("checkpoint_md5", ck_md5),
                         ("aug_obfuscation", recipe[0]), ("aug_prefix", recipe[1]), ("use_markers", um),
                         ("pool_type", d["pool_type"]), ("n_train_rows", int(len(data["y"])))):
                df[k] = v
            pr_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = pr_path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            meta = {**constants(labelling), **d, "stage": stage, "seed": seed, "protocol": protocol, "fold": fold,
                    "config": {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v)) for k, v in cfg.items()},
                    "marker_feature_mask": mask, "training_rows": int(len(data["y"])),
                    "training_rows_distinct_ids": len(tr_set), "training_set_md5": ev5[0]["set_md5"],
                    "validation_set_md5": ev6[0]["set_md5"], "test_rows": int(len(y["test"])),
                    "augmentation": {"obfuscation": recipe[0], "prefix": recipe[1], "seed": seed if recipe != (False, False) else None,
                                     "fractions": [float(config.AUG_OBFUSCATION_FRACTION), float(config.AUG_PREFIX_FRACTION)]},
                    "epochs_run": len(res.get("train_losses", [])), "checkpoint_md5": ck_md5,
                    "fasttext_file": PATHS.relative(ft_dir / ft_name), "fasttext_weights_md5": ft_md5,
                    "fasttext_shared_across_seeds": True, "predictions": PATHS.relative(pr_path),
                    "determinism_warnings": det_warn, "seconds": time.time() - t0,
                    "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "runtime": runtime.environment_metadata(device), **(extra_meta or {})}
            (ck_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
            os.replace(tmp, pr_path)
            log(f"done {stage} {ud} {cell} seed {seed} epochs {meta['epochs_run']} {meta['seconds']:.1f}s", flush=True)
        aug_cache.clear()
        for k_ in [k_ for k_ in mk_cache if isinstance(k_[0], tuple)]:
            del mk_cache[k_]
        rec.prune([X["train"], X["val"], X["test"], tok_tr, tok_va, tok_te])
    rec.event(0, "unit summary", None, assertions=n_assert, failures=n_fail)
    rec.dump(f"events__{int(time.time())}.json")
    provenance.uninstall()
    del X, M
    if device == "cuda":
        torch.cuda.empty_cache()


def setup(device: str):
    """Deterministic algorithms for the training process; the environment must already be the reproducible one."""
    missing = runtime.missing_environment()
    if missing:
        raise RuntimeError(f"environment variables not set to their reproducible values: {missing}")
    print("metadata", json.dumps(runtime.environment_metadata(device), default=str), flush=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("torch.use_deterministic_algorithms(True, warn_only=True)", flush=True)
