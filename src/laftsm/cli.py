"""Command-line interface of LAFT-SM.

    laftsm list [--order]                     experiments, operations, tags, dependencies and excluded parts
    laftsm prepare [--download] [--pretrained] merged corpus, corpus index, masks, corrected labelling
    laftsm run <name>... [--device D] [--seeds S] [--cells C]   training and inference (run operations)
    laftsm analyse <name>...                  tables from existing outputs; never trains
    laftsm ledger [--compare]                 recompute the ledger; compare it with results/reference
    laftsm all [--device D]                   every step of the supported workflow in dependency order

A name is an experiment (``baselines``) or one operation (``baselines.run_crs``). Every operation and every
invocation runs in its own Python process with the reproducible environment (laftsm.runtime), as the archived
tools did. The invocations of the run operations are those of the configuration in force (configs/reported.yaml,
or the file named by LAFTSM_CONFIG).

`laftsm prepare` and every run operation that completes write a record, ``<output>/runs/<step>.json``. It holds a
fingerprint of the package source, the scientific settings, the overrides (--device, --seeds, --cells), the
invocations, the raw files read and the records of the steps whose outputs are read, and the size and md5 of every
file in the step's output folders.

- A run with the same fingerprint reuses the outputs once the md5 of every recorded file has been recomputed and
  found unchanged. A different fingerprint is refused, as are outputs in a folder that only this operation writes
  but for which no record exists (an interrupted run, for instance).
- Before a run, an analysis or the ledger reads the outputs of `prepare` or of a run operation, that step must have
  a record. Its recorded files must be unchanged, and its own upstream records must be those in force. Each record
  is verified in full once per command.
- One output root holds one configuration: one set of scientific settings and one set of overrides. `prepare`,
  `run`, `analyse` and `ledger` refuse an output root that holds records of another one.
- `laftsm all` checks the prerequisites of every run operation before it starts.
- `laftsm ledger --compare` is an exact check for the reported configuration: a missing, new or changed key, or a
  stage without a reported ledger, makes it exit 1. Under an alternative configuration, it reports the
  differences and exits 0.

The scientific configuration and the reference results are files of the source tree and are not part of the
package. Every command except ``list`` reads them from the checkout of an editable installation
(``pip install -e .``) or from the tree named by LAFTSM_HOME (a clone or the extracted source archive).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from laftsm import runtime
from laftsm.experiments import registry
from laftsm.experiments.registry import ANALYSE, RUN, Operation
from laftsm.runtime import PATHS

PRIVATE_LEDGER_STAGES = ("P15", "P15b")


class WorkflowError(RuntimeError):
    """A step cannot run: a prerequisite is missing or existing outputs cannot be reused."""


# ── processes ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _environment() -> dict[str, str]:
    env = dict(os.environ, **runtime.REPRODUCIBLE_ENVIRONMENT, PYTHONIOENCODING="utf-8")
    env.setdefault(runtime.OUTPUT_ROOT_ENV_VAR, str(PATHS.output))
    return env


def _call(module: str, func: str, argv: list[str] | None, env: dict | None = None) -> None:
    """Run ``module.func(argv)`` (or ``module.func()`` when argv is None) in a new process; raise on failure."""
    call = f"{func}(sys.argv[1:])" if argv is not None else f"{func}()"
    cmd = [sys.executable, "-c", f"import sys; from {module} import {func}; {call}"] + (argv or [])
    shown = " ".join([f"{module}.{func}"] + (argv or []))
    print(f"\n>>> {shown}", flush=True)
    t0 = time.time()
    if subprocess.run(cmd, env=env or _environment()).returncode:
        raise WorkflowError(f"{shown} failed")
    print(f"<<< {shown} ({time.time() - t0:.0f} s)", flush=True)


def _module_of(op: Operation) -> tuple[str, str]:
    module, func = op.name.rsplit(".", 1)
    return ("laftsm.labelling." if module == "limits" else "laftsm.experiments.") + module, func


# ── prerequisites ─────────────────────────────────────────────────────────────────────────────────────────────────

def _sha256(path: Path, cache: dict = {}) -> str:   # noqa: B006 - one cache per process
    if path not in cache:
        from laftsm.data.download import sha256
        cache[path] = sha256(path)
    return cache[path]


def _missing_prerequisites(op: Operation, device: str | None) -> list[str]:
    missing = []
    for need in op.needs:
        kind, _, what = need.partition(":")
        if kind == "raw" and not (PATHS.raw / what).exists():
            missing.append(f"raw file {PATHS.raw / what} (data/README.md)")
        elif kind == "package" and importlib.util.find_spec(what) is None:
            missing.append(f"Python package {what} (pip install 'laftsm[baselines]'; in a container image, build it "
                           f"with --build-arg WITH_LIBINJECTION=1)")
        elif kind == "docker" and shutil.which("docker") is None:
            missing.append(f"Docker with the image {what}")
        elif kind == "model":
            from laftsm.data import download
            for m in (x.strip() for x in what.split(",")):
                state = download.pretrained_state(m)
                if state != "ok":
                    missing.append(f"pretrained model {m} at revision {download.PRETRAINED[m]} in the local cache "
                                   f"({state}; laftsm prepare --pretrained)")
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            missing.append("a CUDA device (or pass --device cpu, which departs from the reported runs)")
    return missing


# ── run records ───────────────────────────────────────────────────────────────────────────────────────────────────

def _record_path(step: str) -> Path:
    return PATHS.output / "runs" / f"{step}.json"


def _package_md5() -> str:
    pkg = Path(runtime.__file__).resolve().parent
    h = hashlib.md5()
    for f in sorted(pkg.rglob("*.py")):
        h.update(f.relative_to(pkg).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _settings_md5(settings: dict) -> str:
    return hashlib.md5(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _upstream(step: str) -> dict[str, str]:
    out = {}
    for p in registry.depends_on(step):
        f = _record_path(p)
        out[p] = json.loads(f.read_text("utf-8"))["fingerprint"] if f.exists() else "no record"
    return out


def _components(step: str, invocations: list, needs: tuple[str, ...], settings: dict,
                overrides: dict[str, str] | None = None) -> dict:
    raw = {n: _sha256(PATHS.raw / n.split(":", 1)[1]) for n in needs if n.startswith("raw:")
           and (PATHS.raw / n.split(":", 1)[1]).exists()}
    return {"step": step, "package_md5": _package_md5(), "settings_md5": _settings_md5(settings),
            "overrides": dict(overrides or {}), "invocations": invocations, "raw_sha256": raw,
            "upstream": _upstream(step)}


def _fingerprint(components: dict) -> str:
    return hashlib.md5(json.dumps(components, sort_keys=True).encode()).hexdigest()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _output_files(writes: tuple[str, ...]) -> dict[str, list]:
    """Every file under the output folders ``writes``: relative path -> [size, mtime_ns, md5]. The time is
    informative only; verification compares size and md5."""
    out = {}
    for w in writes:
        root = PATHS.output / w
        files = sorted(f for f in root.rglob("*") if f.is_file()) if root.is_dir() else []
        for f in files:
            st = f.stat()
            out[f.relative_to(PATHS.output).as_posix()] = [st.st_size, st.st_mtime_ns, _md5(f)]
    return out


def _changed_outputs(recorded: dict[str, list]) -> list[str]:
    """Recorded output files that are missing or whose content changed. The md5 of every file is recomputed; only a
    different size is taken as a change without reading the file."""
    changed = []
    for rel, (size, _mtime, md5) in recorded.items():
        f = PATHS.output / rel
        if not f.is_file() or f.stat().st_size != size or _md5(f) != md5:
            changed.append(rel)
    return changed


_VERIFIED: set[tuple[str, str]] = set()   # (record, fingerprint) verified in full by this command


def _verified_record(step: str) -> dict:
    """The record of ``step`` (``prepare`` or a run operation), with its recorded outputs verified unchanged."""
    rec = _record_path(step)
    if not rec.exists():
        raise WorkflowError(f"{step} has not completed in {PATHS.output}: no run record ({rec}); "
                            f"{'run laftsm prepare' if step == 'prepare' else f'run {step}'} first")
    data = json.loads(rec.read_text("utf-8"))
    key = (str(rec), data["fingerprint"])
    if key not in _VERIFIED:
        changed = _changed_outputs(data["output_files"])
        if changed:
            raise WorkflowError(f"{step}: {len(changed)} recorded output file(s) are missing or changed since {rec} "
                                f"was written ({', '.join(changed[:5])}); its outputs cannot be used")
        _VERIFIED.add(key)
    return data


def _recorded_steps() -> set[str]:
    return {"prepare"} | {op.name for op in registry.operations(RUN)}


def _check_upstream(step: str) -> None:
    """Every recorded step whose outputs ``step`` reads completed here, its outputs are unchanged, and the upstream
    records it was made from are still those in force."""
    recorded = _recorded_steps()
    for p in registry.depends_on(step):
        if p not in recorded:
            continue
        data = _verified_record(p)
        for q, fingerprint in data["components"].get("upstream", {}).items():
            if q in recorded and fingerprint != "no record":
                current = _record_path(q)
                now = json.loads(current.read_text("utf-8"))["fingerprint"] if current.exists() else "no record"
                if now != fingerprint:
                    raise WorkflowError(f"{p} was made from outputs of {q} that have since been replaced; run {p} "
                                        f"again (move its outputs and {_record_path(p)} away)")


def _complete(step: str, components: dict) -> bool:
    """True if ``step`` completed with the same fingerprint and its recorded outputs are unchanged."""
    rec = _record_path(step)
    if not rec.exists():
        return False
    old = json.loads(rec.read_text("utf-8"))
    if old["fingerprint"] != _fingerprint(components):
        return False
    changed = _changed_outputs(old["output_files"])
    if changed:
        raise WorkflowError(f"{step}: {len(changed)} recorded output file(s) are missing or changed since {rec} "
                            f"was written ({', '.join(changed[:5])}). They are not reused. Move the outputs and the "
                            f"record away to run the step again.")
    return True


def _records(steps: list[str] | None = None) -> dict[str, dict]:
    """Records in the output root (of ``steps``, default all)."""
    return {f.stem: json.loads(f.read_text("utf-8")) for f in sorted((PATHS.output / "runs").glob("*.json"))
            if steps is None or f.stem in steps}


def _describe(overrides: dict[str, str]) -> str:
    return " ".join(f"{k} {v}" for k, v in sorted(overrides.items())) or "no overrides"


def _check_configuration(steps: list[str] | None = None, overrides: dict[str, str] | None = None) -> None:
    """Refuse records (of ``steps``, default all) made under other scientific settings, or with other overrides
    than ``overrides`` (a run), or with overrides that differ among themselves. `prepare` takes no override."""
    from laftsm import config
    records = _records(steps)
    md5 = _settings_md5(config.load_settings())
    foreign = [s for s, r in records.items() if r["components"]["settings_md5"] != md5]
    if foreign:
        raise WorkflowError(f"the output root {PATHS.output} holds outputs of {', '.join(foreign)} made under other "
                            f"scientific settings than {config.config_path()}; use a separate output root "
                            f"({runtime.OUTPUT_ROOT_ENV_VAR}) for each configuration")
    used = {s: r["components"].get("overrides", {}) for s, r in records.items() if s != "prepare"}
    other = [s for s, o in used.items() if o != overrides] if overrides is not None else []
    if other:
        raise WorkflowError(f"the output root {PATHS.output} holds outputs of {', '.join(other)} made with "
                            f"{_describe(used[other[0]])}, and this command has {_describe(overrides)}; repeat the "
                            f"same overrides, or use a separate output root ({runtime.OUTPUT_ROOT_ENV_VAR})")
    if overrides is None and len({json.dumps(o, sort_keys=True) for o in used.values()}) > 1:
        raise WorkflowError(f"the output root {PATHS.output} holds outputs made with different overrides: "
                            + "; ".join(f"{s}: {_describe(o)}" for s, o in used.items()))


def _exclusive_outputs(step: str, writes: tuple[str, ...]) -> list[Path]:
    """Existing, non-empty output folders that no step other than ``step`` writes."""
    producers = registry.producers()
    out = []
    for w in writes:
        others = [p for f, ps in producers.items() if f == w or f.startswith(w + "/") or w.startswith(f + "/")
                  for p in ps if p != step]
        path = PATHS.output / w
        if not others and path.is_dir() and any(path.iterdir()):
            out.append(path)
    return out


def _guard(step: str, components: dict, writes: tuple[str, ...]) -> None:
    rec = _record_path(step)
    if rec.exists():
        old = json.loads(rec.read_text("utf-8"))
        if old["fingerprint"] != _fingerprint(components):
            changed = sorted(k for k in components if components[k] != old["components"].get(k))
            raise WorkflowError(
                f"{step}: its outputs were produced with a different {', '.join(changed)}. They are not reused. "
                f"Move them and {rec} away to run the step again.")
        return
    found = _exclusive_outputs(step, writes)
    if found:
        raise WorkflowError(f"{step}: outputs exist without a run record and are not reused: "
                            f"{', '.join(map(str, found))}. Move them away to run the step.")


def _write_record(step: str, components: dict, reported: bool, device: str | None,
                  writes: tuple[str, ...] = ()) -> None:
    rec = _record_path(step)
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps({
        "fingerprint": _fingerprint(components), "components": components, "output_files": _output_files(writes),
        "reported_configuration": reported,
        "device_override": device, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {"worker_variables": {k: _environment()[k] for k in runtime.REPRODUCIBLE_ENVIRONMENT},
                        "command_process": runtime.environment_metadata(device)}}, indent=1, default=str),
        encoding="utf-8")


# ── invocations ───────────────────────────────────────────────────────────────────────────────────────────────────

def _accepts(op: Operation, option: str) -> bool:
    return f'"{option}"' in inspect.getsource(op.function())


def _invocations(op: Operation, settings: dict, overrides: dict[str, str]) -> list[list[str]]:
    """The configured invocations of a run operation with the overrides applied."""
    out = []
    for argv in settings["experiments"][op.name]:
        argv = list(argv)
        for option, value in overrides.items():
            if option in argv:
                argv[argv.index(option) + 1] = value
            elif option == "--device" and _accepts(op, option):
                argv += [option, value]
        out.append(argv)
    for option in overrides:
        if option != "--device" and not any(option in a for a in settings["experiments"][op.name]):
            raise WorkflowError(f"{op.name} has no option {option}")
    return out


def _device_of(argv: list[str], default: str = "cuda") -> str | None:
    return argv[argv.index("--device") + 1] if "--device" in argv else None


# ── commands ──────────────────────────────────────────────────────────────────────────────────────────────────────

def _select(names: list[str], kind: str) -> list[Operation]:
    ops = registry.operations(kind)
    members = {e.name: e.operations for e in registry.EXPERIMENTS}
    chosen = []
    for n in names:
        match = [op for op in ops if op.name == n or op.experiment == n or op in members.get(n, ())]
        if not match:
            known = sorted({op.experiment for op in ops} | {op.name for op in ops})
            raise WorkflowError(f"no {kind} operation named {n!r}; known: {', '.join(known)}")
        chosen += [op for op in match if op not in chosen]
    rank = {s: i for i, s in enumerate(registry.order())}
    return sorted(chosen, key=lambda op: rank[op.name])


def cmd_list(args) -> None:
    for e in registry.EXPERIMENTS:
        print(f"\n{e.name}  [{', '.join(e.stages)}]\n  {e.question}")
        for op in e.operations:
            deps = registry.depends_on(op.name)
            print(f"  {op.kind:7s} {op.name:40s} {op.tag:12s} after: {', '.join(deps) or '-'}")
            if op.needs:
                print(f"  {'':48s} needs: {', '.join(op.needs)}")
            for table, tag in registry.TABLE_TAGS.get(op.name, {}).items():
                print(f"  {'':48s} {tag:12s} {table}")
    print("\nNot run by this repository:")
    for k, v in registry.EXCLUDED.items():
        print(f"  {k}: {v}")
    if args.order:
        print("\nOrder of `laftsm all`:")
        for i, s in enumerate(registry.order()):
            print(f"  {i:2d} {s}")


def cmd_prepare(args) -> None:
    from laftsm.data import download
    _check_configuration()
    states = download.check(superviz=True, download=args.download)
    for name, state in states.items():
        print(f"{PATHS.raw / name}: {state}")
    # prepare needs only the raw files its own steps read; a file read by later operations only (csic_database.csv)
    # is reported here and checked again by those operations before they start
    read = {r.removeprefix("raw:") for _, _, reads in registry.PREPARE for r in reads if r.startswith("raw:")}
    required = [n for n in download.FILES if n in read and states[n] != "ok"]
    if required:
        raise WorkflowError(f"raw files missing or changed: {', '.join(required)} (data/README.md)")
    for n in download.FILES:
        if n not in read and states[n] != "ok":
            users = [op.name for op in registry.operations() if f"raw:{n}" in op.needs]
            print(f"{n}: {states[n]}; needed only by {', '.join(users)}")
    if args.pretrained:
        for m, state in download.fetch_pretrained().items():
            print(f"{m}: {state}")
            if state != "ok":
                raise WorkflowError(f"{m}: the recorded revision {download.PRETRAINED[m]} is not in the local cache "
                                    f"after the download ({state})")
    from laftsm import config
    settings = config.load_settings()
    needs = tuple(sorted({need for _, _, reads in registry.PREPARE for need in reads}))
    components = _components("prepare", [], needs, settings)
    for module, func, _ in registry.PREPARE:
        _call(module, func, None)
    _check_prepared()
    if states["superviz25/dataset.csv"] == "ok":
        _call("laftsm.data.superviz", "build", None)
    else:
        print("Superviz25-SQL not available: superviz_transfer and geometry.run_holdout cannot run "
              "(laftsm prepare --download fetches it)")
    _write_record("prepare", components, config.is_reported_configuration(settings), None, registry.PREPARE_WRITES)


def _prepared_content() -> dict:
    """Content digests of the reported prepared artefacts, each bound to its md5 in prepared.md5."""
    from importlib import resources
    return json.loads(resources.files("laftsm.data").joinpath("prepared_content.json").read_text("utf-8"))["files"]


def _check_prepared() -> None:
    """Compare the prepared artefacts with the md5 values of the reported runs (results/reference/prepared.md5).
    An artefact whose bytes differ is equal if its content is: written on another platform, a CSV file has other
    row terminators and a parquet file another integer width, and nothing else (laftsm.utils.content_digest,
    data/prepared_content.json, whose entry must carry the md5 of prepared.md5)."""
    from laftsm import config
    from laftsm.utils import content_digest
    content = _prepared_content()
    differ, by_content = [], 0
    lines = (PATHS.reference / "prepared.md5").read_text(encoding="utf-8").splitlines()
    for line in lines:
        want, rel = line.split(" *", 1)
        f = PATHS.output / rel
        if f.exists() and hashlib.md5(f.read_bytes()).hexdigest() == want:
            continue
        known = content.get(rel, {})
        if f.exists() and known.get("md5") == want and content_digest(f) == known["content"]:
            by_content += 1
        else:
            differ.append(rel)
    print(f"prepared artefacts equal to the reported ones: {len(lines) - len(differ)} of {len(lines)}"
          + (f" ({by_content} equal in content, with the line ends or integer widths of this platform)"
             if by_content else ""))
    if differ and config.is_reported_configuration():
        raise WorkflowError(f"prepared artefacts differ from the reported ones: {', '.join(differ)}")


def _overrides(args) -> dict[str, str]:
    return {k: v for k, v in (("--device", getattr(args, "device", None)), ("--seeds", getattr(args, "seeds", None)),
                              ("--cells", getattr(args, "cells", None))) if v}


def _missing_for(op: Operation, invocations: list[list[str]]) -> list[str]:
    devices = {_device_of(a) for a in invocations} - {None}
    return list(dict.fromkeys(m for d in (devices or {None}) for m in _missing_prerequisites(op, d)))


def cmd_run(args, names: list[str] | None = None) -> None:
    from laftsm import config
    settings = config.load_settings()
    overrides = _overrides(args)
    _check_configuration(overrides=overrides)
    reported = config.is_reported_configuration(settings) and not overrides
    for op in _select(names or args.names, RUN):
        _check_upstream(op.name)
        invocations = _invocations(op, settings, overrides)
        components = _components(op.name, invocations, op.needs, settings, overrides)
        if _complete(op.name, components):
            print(f"{op.name}: complete with the same fingerprint; recorded outputs unchanged and reused")
            continue
        missing = _missing_for(op, invocations)
        if missing:
            raise WorkflowError(f"{op.name} cannot run; missing: {'; '.join(missing)}")
        _guard(op.name, components, op.writes)
        module, func = _module_of(op)
        for argv in invocations:
            _call(module, func, argv if op.takes_argv else None)
        _write_record(op.name, components, reported, args.device, op.writes)


def cmd_analyse(args, names: list[str] | None = None) -> None:
    for op in _select(names or args.names, ANALYSE):
        _check_configuration(registry.depends_on(op.name))
        absent = [r for r in op.reads if not r.startswith("reference:") and not (PATHS.output / r).exists()]
        if absent:
            raise WorkflowError(f"{op.name} needs {', '.join(absent)}; run "
                                f"{', '.join(registry.depends_on(op.name)) or 'laftsm prepare'} first")
        _check_upstream(op.name)
        for w in op.writes:                                   # a fresh output root has none of the folders
            (PATHS.output / w).parent.mkdir(parents=True, exist_ok=True)
        module, func = _module_of(op)
        for argv in op.analysis_argv:
            _call(module, func, list(argv) if op.takes_argv else None)


GRID_SECTIONS = ("seeds", "families", "cell_sets", "experiments")


def _grid_changes() -> list[str]:
    """What makes the experimental grid of the configuration in force, and of the recorded runs, differ from the
    reported grid: a changed section among GRID_SECTIONS, a changed set of cell names, or a --seeds or --cells
    override. Settings within the grid (model, training, cell definitions) may differ."""
    from laftsm import config
    now, ref = config.SETTINGS, config.load_settings(config.REPORTED_CONFIG)
    changes = [s for s in GRID_SECTIONS if now.get(s) != ref.get(s)]
    if set(now.get("cells", {})) != set(ref.get("cells", {})):
        changes.append("cells (names)")
    for step, record in _records().items():
        for flag in ("--seeds", "--cells"):
            if flag in record["components"].get("overrides", {}):
                changes.append(f"{flag} in the run of {step}")
    return changes


def cmd_ledger(args) -> int:
    from laftsm import config
    _check_configuration()
    absent = [r for r in registry.LEDGER_READS if not (PATHS.output / r).exists()]
    if absent:
        raise WorkflowError(f"the ledger reads the outputs of every supported experiment; missing: {', '.join(absent)}. "
                            f"Run the complete workflow (laftsm all) first")
    grid = _grid_changes()
    if grid:
        raise WorkflowError(f"the ledger needs the complete reported grid of units (seeds, cell sets, folds and run "
                            f"invocations); this output root differs in {', '.join(grid)}. Use the tables of "
                            f"the individual analyses (laftsm analyse) for a partial grid")
    _check_upstream("ledger")
    for module, func, argv in registry.LEDGER:
        _call(module, func, list(argv))
    if not args.compare:
        return 0
    from laftsm.ledger import compare
    stages = [f.stem.removeprefix("ledger_") for f in sorted(PATHS.reference.glob("ledger_*.csv"))]
    result, malformed = [], []
    for s in stages:
        if s in PRIVATE_LEDGER_STAGES:
            continue
        try:
            result += compare.compare([s])
        except (OSError, ValueError, KeyError) as e:          # absent, unreadable or with duplicate keys
            malformed.append(s)
            print(f"{s}: recomputed ledger unusable ({e})")
    for c in result:
        print(compare.describe(c))
    for s in PRIVATE_LEDGER_STAGES:
        print(f"{s}: private; neither recomputed nor part of the reference ledger")
    unreported = sorted(set(f.stem.removeprefix("ledger_") for f in (PATHS.output / "stages" / "P23").glob("ledger_*.csv"))
                        - set(stages) - set(PRIVATE_LEDGER_STAGES))
    if unreported:
        print(f"recomputed stages without a reported ledger: {', '.join(unreported)}")
    structural = malformed + [c.stage for c in result if c.structural] + unreported
    differ = [c.stage for c in result if c.counts_as_difference and not c.structural]
    if not differ and not structural:
        print("ledger equal to the reported one")
        return 0
    if structural:
        print(f"ledger incomplete or malformed in {', '.join(structural)}: keys missing, unexpected or without a "
              f"value, or a ledger file absent or unreadable; this fails under any configuration")
        return 1
    print(f"ledger differs in {', '.join(differ)}")
    reported = config.is_reported_configuration() and all(
        r["reported_configuration"] for s, r in _records().items() if s != "prepare")
    if reported:
        return 1
    print("alternative configuration: every key is present with a value; the values that differ from the reported "
          "ones are the expected effect of the changed settings")
    return 0


def _preflight(args) -> None:
    """Prerequisites of every run operation, checked before `laftsm all` starts any step."""
    from laftsm import config
    settings, overrides = config.load_settings(), _overrides(args)
    missing = [f"{op.name}: {m}" for op in registry.operations(RUN)
               for m in _missing_for(op, _invocations(op, settings, overrides))]
    if missing:
        raise WorkflowError("the workflow cannot complete; missing:\n  " + "\n  ".join(missing))


def cmd_all(args) -> int:
    _preflight(args)
    cmd_prepare(argparse.Namespace(download=False, pretrained=False))
    status = None
    for step in registry.order():
        if step == "prepare":
            continue
        if step == "ledger":                     # built and compared once, after every analysis it reads
            status = cmd_ledger(argparse.Namespace(compare=True))
        elif any(op.name == step for op in registry.operations(RUN)):
            cmd_run(args, [step])
        else:
            cmd_analyse(args, [step])
    assert status is not None, "the order of the workflow has no ledger step"
    return status


def build_parser() -> argparse.ArgumentParser:
    from laftsm import __version__
    ap = argparse.ArgumentParser(prog="laftsm", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=f"laftsm {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="experiments, operations, dependencies and excluded parts")
    p.add_argument("--order", action="store_true", help="also print the order of `laftsm all`")
    p = sub.add_parser("prepare", help="merged corpus, corpus index, masks and corrected labelling")
    p.add_argument("--download", action="store_true", help="download the raw files that have a direct link")
    p.add_argument("--pretrained", action="store_true", help="download CodeBERT and MiniLM into the local cache")
    p = sub.add_parser("run", help="training and inference of experiments or operations")
    p.add_argument("names", nargs="+")
    p.add_argument("--device", choices=["cpu", "cuda"], help="replaces the device of every invocation")
    p.add_argument("--seeds", help="replaces --seeds in the invocations that have it")
    p.add_argument("--cells", help="replaces --cells in the invocations that have it")
    p = sub.add_parser("analyse", help="tables from existing outputs (no training)")
    p.add_argument("names", nargs="+")
    p = sub.add_parser("ledger", help="recompute the ledger")
    p.add_argument("--compare", action="store_true",
                   help="compare with the reported ledger; exit 1 on a difference under the reported configuration")
    p = sub.add_parser("all", help="the supported workflow in dependency order")
    p.add_argument("--device", choices=["cpu", "cuda"], help="replaces the device of every invocation")
    return ap


def _checkout_missing() -> list[str]:
    """Files of the source tree that the interface reads and the package does not contain."""
    root = runtime.REPOSITORY_ROOT
    return [str(p) for p in (root / "configs" / "reported.yaml", root / "results" / "reference" / "MANIFEST.md5")
            if not p.is_file()]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    missing = _checkout_missing() if args.command != "list" else []   # `list` reads only the package
    if missing:
        print(f"laftsm {args.command}: the source tree was not found ({', '.join(missing)} not found). Install a "
              f"clone with `pip install -e .`, or set {runtime.HOME_ENV_VAR} to a clone or to the extracted source "
              f"archive; the package alone does not contain the configuration and the reference results",
              file=sys.stderr)
        return 2
    handler = {"list": cmd_list, "prepare": cmd_prepare, "run": cmd_run, "analyse": cmd_analyse,
               "ledger": cmd_ledger, "all": cmd_all}[args.command]
    try:
        return int(handler(args) or 0)
    except WorkflowError as e:
        print(f"laftsm {args.command}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
