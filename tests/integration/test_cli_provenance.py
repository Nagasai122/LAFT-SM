"""Provenance of outputs across operations: the overrides of an output root, the integrity of recorded files, the
records of upstream steps, the comparison status of the ledger and the source tree. Worker processes are
replaced by a stub that writes one file into the first output folder of the step; nothing is trained."""
import argparse
import json
import os
from pathlib import Path

import pytest

from laftsm import cli, runtime
from laftsm.experiments import registry
from laftsm.experiments.registry import ANALYSE

OPS = {op.name: op for op in registry.operations()}


@pytest.fixture
def ws(tmp_path, monkeypatch):
    paths = runtime.Paths(tmp_path / "raw", tmp_path / "out", tmp_path / "reference")
    paths.reference.mkdir()
    monkeypatch.setattr(cli, "PATHS", paths)
    calls = []
    by_module = {cli._module_of(op): op for op in registry.operations()}

    def fake_call(module, func, argv, env=None):
        calls.append((module, func, None if argv is None else list(argv)))
        op = by_module.get((module, func))
        folder = op.writes[0] if op else ("data" if module.startswith(("laftsm.data", "laftsm.labelling")) else None)
        if folder and "." not in folder.rsplit("/", 1)[-1]:
            f = paths.output / folder / f"{func}.out"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(argv), encoding="utf-8")
    monkeypatch.setattr(cli, "_call", fake_call)
    monkeypatch.setattr(cli, "_missing_prerequisites", lambda op, device: [])
    monkeypatch.setattr(cli, "_check_prepared", lambda: None)
    from laftsm.data import download
    names = {**download.FILES, **download.SUPERVIZ}
    monkeypatch.setattr(download, "check", lambda superviz=False, download=True, raw=None: {n: "ok" for n in names})
    return paths, calls


def _prepare():
    cli.cmd_prepare(argparse.Namespace(download=False, pretrained=False))


def _run(*argv):
    return cli.cmd_run(cli.build_parser().parse_args(["run", *argv]))


def _out(paths, op_name, func):
    return paths.output / OPS[op_name].writes[0] / f"{func}.out"


# ── R04: content verification of recorded outputs ────────────────────────────────────────────────────────────────

def test_a_changed_file_with_the_same_size_and_time_is_not_reused(ws):
    paths, calls = ws
    _prepare()
    _run("loao_factorial.run")
    f = _out(paths, "loao_factorial.run", "run")
    st = f.stat()
    text = f.read_text(encoding="utf-8")
    f.write_text(text.replace("4", "5") if "4" in text else text[::-1], encoding="utf-8")
    assert f.stat().st_size == st.st_size
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    with pytest.raises(cli.WorkflowError, match="missing or changed"):
        _run("loao_factorial.run")


# ── R03: overrides belong to the configuration of an output root ──────────────────────────────────────────────────

def test_runs_with_different_overrides_do_not_share_an_output_root(ws):
    paths, calls = ws
    _prepare()
    _run("loao_factorial.run", "--seeds", "42")                 # one seed only
    with pytest.raises(cli.WorkflowError, match="overrides"):
        _run("rule_disjoint.run")                              # would read the one-seed outputs as the reported ones
    with pytest.raises(cli.WorkflowError, match="overrides"):
        _run("loao_factorial.run")


def test_the_same_overrides_continue_an_output_root_and_mark_it_as_not_reported(ws):
    paths, calls = ws
    _prepare()
    _run("loao_factorial.run", "--device", "cpu")
    _run("rule_disjoint.run", "--device", "cpu")
    rec = json.loads((paths.output / "runs" / "rule_disjoint.run.json").read_text("utf-8"))
    assert rec["components"]["overrides"] == {"--device": "cpu"} and rec["reported_configuration"] is False


# ── R05: records of upstream steps ────────────────────────────────────────────────────────────────────────────────

def test_a_run_refuses_an_upstream_operation_without_a_record(ws):
    paths, calls = ws
    _prepare()
    for folder in OPS["loao_factorial.run"].writes:            # outputs present, but never completed by a run
        (paths.output / folder).mkdir(parents=True, exist_ok=True)
    with pytest.raises(cli.WorkflowError, match="loao_factorial.run.*no run record"):
        _run("rule_disjoint.run")


def test_a_run_refuses_upstream_outputs_changed_after_their_record(ws):
    paths, calls = ws
    _prepare()
    _run("loao_factorial.run")
    _out(paths, "loao_factorial.run", "run").write_text("changed later", encoding="utf-8")
    with pytest.raises(cli.WorkflowError, match="loao_factorial.run.*missing or changed"):
        _run("rule_disjoint.run")


def test_a_run_refuses_prepared_data_changed_after_prepare(ws):
    paths, calls = ws
    _prepare()
    next((paths.output / "data").glob("*.out")).write_text("edited", encoding="utf-8")
    with pytest.raises(cli.WorkflowError, match="prepare.*missing or changed"):
        _run("loao_factorial.run")


def test_a_run_refuses_an_output_root_never_prepared(ws):
    with pytest.raises(cli.WorkflowError, match="prepare.*no run record"):
        _run("loao_factorial.run")


def test_an_analysis_refuses_inputs_that_no_completed_run_produced(ws):
    paths, calls = ws
    _prepare()
    op = OPS["rule_disjoint.tables"]
    for folder in op.reads:
        if not folder.startswith("reference:"):
            (paths.output / folder).mkdir(parents=True, exist_ok=True)
    with pytest.raises(cli.WorkflowError, match="no run record"):
        cli.cmd_analyse(None, ["rule_disjoint.tables"])
    assert [c for c in calls if c[1] == "tables"] == []


def test_the_ledger_refuses_an_incomplete_output_root_before_building(ws):
    paths, calls = ws
    _prepare()
    _run("loao_factorial.run")                                   # the README sequence of RC2
    n = len(calls)
    with pytest.raises(cli.WorkflowError, match="ledger"):
        cli.cmd_ledger(argparse.Namespace(compare=True))
    assert len(calls) == n


# ── R06: comparison status of the ledger ──────────────────────────────────────────────────────────────────────────

VALUE_ONLY = ("P06", 2, 2, 1, ("changed_key",), (), (), 0.1)          # every key present, one value changed
NEW_KEY = ("P06", 1, 2, 1, (), (), ("new_key",), 0.0)                  # a key the reference does not have
LOST_KEY = ("P06", 2, 1, 1, (), ("lost_key",), (), 0.0)                # a reported key not recomputed
NO_VALUE = ("P06", 2, 2, 1, ("k",), (), (), 0.0, ("k",))               # a key without a value


@pytest.fixture
def complete_root(ws, monkeypatch):
    """`laftsm all` through the stub; the comparison result is set by `ledger_result`."""
    from laftsm.ledger import compare
    paths, calls = ws
    for op in registry.operations(ANALYSE):
        for folder in op.reads:
            if not folder.startswith("reference:"):
                (paths.output / folder).mkdir(parents=True, exist_ok=True)
    for folder in registry.LEDGER_READS:
        (paths.output / folder).mkdir(parents=True, exist_ok=True)
    (paths.reference / "ledger_P06.csv").write_text("key\n", encoding="utf-8")   # the reported stages
    result = {"P06": compare.StageComparison(*VALUE_ONLY)}

    def fake(stages):
        out = []
        for s in stages:
            r = result.get(s)
            if isinstance(r, Exception):
                raise r
            out += [r] if r is not None else []
        return out
    monkeypatch.setattr(compare, "compare", fake)
    return ws, result


def test_a_value_difference_fails_the_reported_configuration(complete_root, capsys):
    assert cli.main(["all"]) == 1
    assert "ledger differs in P06" in capsys.readouterr().out


def test_a_value_difference_is_expected_under_an_alternative_configuration(complete_root, capsys):
    assert cli.main(["all", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "ledger differs in P06" in out and "alternative configuration" in out


@pytest.mark.parametrize("shape", [NEW_KEY, LOST_KEY, NO_VALUE], ids=["new key", "lost key", "no value"])
def test_a_structural_difference_fails_an_alternative_configuration(complete_root, capsys, shape):
    from laftsm.ledger import compare
    complete_root[1]["P06"] = compare.StageComparison(*shape)
    assert cli.main(["all", "--device", "cpu"]) == 1
    out = capsys.readouterr().out
    assert "incomplete or malformed in P06" in out and "alternative configuration" not in out


@pytest.mark.parametrize("error", [FileNotFoundError("no ledger_P06.csv"), ValueError("duplicate ledger keys")])
def test_an_absent_or_malformed_ledger_file_fails_an_alternative_configuration(complete_root, capsys, error):
    complete_root[1]["P06"] = error
    assert cli.main(["all", "--device", "cpu"]) == 1
    assert "P06: recomputed ledger unusable" in capsys.readouterr().out


def test_the_ledger_refuses_a_partial_grid_of_units(complete_root, capsys):
    (paths, calls), _ = complete_root
    _prepare()
    assert cli.main(["run", "loao_factorial.run", "--seeds", "42"]) == 0
    assert cli.main(["ledger", "--compare"]) == 2
    assert "--seeds in the run of loao_factorial.run" in capsys.readouterr().err
    assert [c for c in calls if c[0] in {m for m, _, _ in registry.LEDGER}] == []


def test_the_grid_of_the_configuration_is_checked_section_by_section(ws, monkeypatch):
    import copy
    from laftsm import config
    assert cli._grid_changes() == []
    reported = copy.deepcopy(config.SETTINGS)
    for change, expected in ((lambda s: s["training"].update(lr=0.01), []),                 # within the grid
                             (lambda s: s["seeds"].update(core=[42]), ["seeds"]),
                             (lambda s: s["cell_sets"].update(primary=["attn"]), ["cell_sets"]),
                             (lambda s: s["cells"].pop("mean"), ["cells (names)"])):
        settings = copy.deepcopy(reported)
        change(settings)
        monkeypatch.setattr(config, "SETTINGS", settings)
        assert cli._grid_changes() == expected


def test_an_analysis_creates_the_folder_of_a_declared_output_file(ws, monkeypatch):
    paths, calls = ws
    _prepare()
    seen = []
    monkeypatch.setattr(cli, "_call", lambda module, func, argv, env=None: seen.append((paths.output / "gates").is_dir()))
    assert not (paths.output / "gates").exists()           # a fresh output root
    cli.cmd_analyse(None, ["loao_factorial.fold_flags"])   # writes gates/GATE1_flags_by_fold.csv
    assert seen == [True]


# ── R07: the source tree (a checkout, or LAFTSM_HOME) is required by every command except list ─────────────────────

def test_list_and_version_run_without_the_source_tree(monkeypatch, tmp_path, capsys):
    import laftsm
    monkeypatch.setattr(runtime, "REPOSITORY_ROOT", tmp_path)          # as for an installed wheel without LAFTSM_HOME
    assert cli.main(["list"]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out.strip() == f"laftsm {laftsm.__version__}"


@pytest.mark.parametrize("argv", [["prepare"], ["run", "loao_factorial"], ["analyse", "labelling"], ["ledger"], ["all"]])
def test_commands_that_read_the_source_tree_refuse_to_run_without_it(monkeypatch, tmp_path, capsys, argv):
    monkeypatch.setattr(runtime, "REPOSITORY_ROOT", tmp_path)
    assert cli.main(argv) == 2
    assert runtime.HOME_ENV_VAR in capsys.readouterr().err


def test_laftsm_home_names_the_source_tree(monkeypatch, tmp_path):
    monkeypatch.setenv(runtime.HOME_ENV_VAR, str(tmp_path))
    assert runtime._repository_root() == tmp_path.resolve()
    monkeypatch.delenv(runtime.HOME_ENV_VAR)
    assert runtime._repository_root() == Path(runtime.__file__).resolve().parents[2]   # the editable checkout
