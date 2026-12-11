"""The command-line interface end to end, with every worker process replaced by a recorder: argument parsing,
configuration resolution, selection, ordering, dispatch, missing inputs, output isolation, reuse and integrity of
run outputs, the absence of training in analyses, and the workflow of `laftsm all`. Nothing is trained."""
import ast
import inspect
import json
import os
import textwrap

import pytest

from laftsm import cli, config, runtime
from laftsm.experiments import registry
from laftsm.experiments.registry import ANALYSE, RUN

CHECK_UPSTREAM = cli._check_upstream
CHECK_PREREQUISITES = cli._missing_prerequisites


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A temporary output root, raw folder and reference folder; worker processes are recorded, not started."""
    paths = runtime.Paths(tmp_path / "raw", tmp_path / "out", tmp_path / "reference")
    paths.reference.mkdir()
    monkeypatch.setattr(cli, "PATHS", paths)
    calls = []

    def record(module, func, argv, env=None):
        calls.append((module, func, None if argv is None else list(argv)))
    monkeypatch.setattr(cli, "_call", record)
    monkeypatch.setattr(cli, "_missing_prerequisites", lambda op, device: [])
    # single operations run here without their upstream steps; tests/integration/test_cli_provenance.py covers the
    # upstream records, and the `laftsm all` tests below restore the check
    monkeypatch.setattr(cli, "_check_upstream", lambda step: None)
    return paths, calls


def _run_ops(calls):
    run_modules = {cli._module_of(op) for op in registry.operations(RUN)}
    return [c for c in calls if (c[0], c[1]) in run_modules]


# ── argument parsing ──────────────────────────────────────────────────────────────────────────────────────────────

def test_every_command_parses_its_documented_arguments():
    p = cli.build_parser()
    assert p.parse_args(["list", "--order"]).order
    a = p.parse_args(["prepare", "--download", "--pretrained"])
    assert a.download and a.pretrained
    a = p.parse_args(["run", "loao_factorial", "baselines.run_crs", "--device", "cpu", "--seeds", "42", "--cells", "attn"])
    assert (a.names, a.device, a.seeds, a.cells) == (["loao_factorial", "baselines.run_crs"], "cpu", "42", "attn")
    assert p.parse_args(["analyse", "continual"]).names == ["continual"]
    assert p.parse_args(["ledger", "--compare"]).compare
    assert p.parse_args(["all", "--device", "cuda"]).device == "cuda"


@pytest.mark.parametrize("argv", [[], ["run"], ["analyse"], ["run", "x", "--device", "tpu"], ["unknown"]])
def test_invalid_arguments_exit_with_status_2(argv):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(argv)
    assert e.value.code == 2


def test_a_workflow_error_is_reported_with_status_2(workspace, capsys):
    assert cli.main(["analyse", "no_such_experiment"]) == 2
    assert "no analyse operation named 'no_such_experiment'" in capsys.readouterr().err


# ── configuration resolution ──────────────────────────────────────────────────────────────────────────────────────

def test_local_settings_resolve_paths_and_the_output_root_override(tmp_path, monkeypatch):
    local = tmp_path / "local.yaml"
    local.write_text("paths:\n  raw_data: raw_here\n  output_root: out_here\n", encoding="utf-8")
    monkeypatch.setenv(runtime.LOCAL_CONFIG_ENV_VAR, str(local))
    monkeypatch.delenv(runtime.OUTPUT_ROOT_ENV_VAR, raising=False)
    s = runtime.load_local_settings()
    assert s["paths"]["raw_data"] == "raw_here" and s["paths"]["output_root"] == "out_here"
    assert s["paths"]["reference_results"] == runtime.DEFAULTS["paths"]["reference_results"]
    monkeypatch.setenv(runtime.OUTPUT_ROOT_ENV_VAR, str(tmp_path / "elsewhere"))
    assert runtime.load_local_settings()["paths"]["output_root"] == str(tmp_path / "elsewhere")


@pytest.mark.parametrize("content", ["device: cuda\n", "paths:\n  outputs: x\n"])
def test_unknown_local_settings_are_refused(tmp_path, monkeypatch, content):
    local = tmp_path / "local.yaml"
    local.write_text(content, encoding="utf-8")
    monkeypatch.setenv(runtime.LOCAL_CONFIG_ENV_VAR, str(local))
    with pytest.raises(ValueError, match="unknown runtime settings"):
        runtime.load_local_settings()


def test_a_missing_local_settings_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(runtime.LOCAL_CONFIG_ENV_VAR, str(tmp_path / "absent.yaml"))
    with pytest.raises(FileNotFoundError):
        runtime.load_local_settings()


def test_an_alternative_scientific_configuration_is_resolved_and_recognised_as_such(tmp_path, monkeypatch):
    alt = tmp_path / "alternative.yaml"
    alt.write_text(config.REPORTED_CONFIG.read_text(encoding="utf-8").replace("val_size: 0.15", "val_size: 0.2"),
                   encoding="utf-8")
    monkeypatch.setenv(config.CONFIG_ENV_VAR, str(alt))
    assert config.config_path() == alt.resolve()
    settings = config.load_settings()
    assert settings["split"]["val_size"] == 0.2
    assert not config.is_reported_configuration(settings)
    monkeypatch.delenv(config.CONFIG_ENV_VAR)
    assert config.config_path() == config.REPORTED_CONFIG and config.is_reported_configuration(config.load_settings())


# ── selection, ordering and dispatch ──────────────────────────────────────────────────────────────────────────────

def test_an_experiment_name_selects_its_operations_of_the_kind_in_dependency_order():
    ops = cli._select(["superviz_transfer"], RUN)
    assert [o.name for o in ops][0] == "superviz_transfer.prepare_data"
    assert {o.name for o in ops} == {o.name for o in registry.operations(RUN) if o.experiment == "superviz_transfer"}
    rank = {s: i for i, s in enumerate(registry.order())}
    assert [rank[o.name] for o in ops] == sorted(rank[o.name] for o in ops)
    with pytest.raises(cli.WorkflowError, match="no analyse operation"):
        cli._select(["baselines.run_crs"], ANALYSE)


def test_every_listed_experiment_name_selects_its_operations():
    for e in registry.EXPERIMENTS:
        for kind in (RUN, ANALYSE):
            own = [op for op in e.operations if op.kind == kind]
            if own:
                assert {op.name for op in cli._select([e.name], kind)} >= {op.name for op in own}, (e.name, kind)
    assert [op.name for op in cli._select(["labelling"], ANALYSE)] == ["limits.tables"]


def test_run_dispatches_the_configured_invocations_with_the_device_override(workspace):
    _, calls = workspace
    cli.cmd_run(cli.build_parser().parse_args(["run", "rule_disjoint", "--device", "cpu"]))
    configured = config.load_settings()["experiments"]["rule_disjoint.run"]
    assert len(calls) == len(configured)
    for (module, func, argv), conf in zip(calls, configured):
        assert (module, func) == ("laftsm.experiments.rule_disjoint", "run")
        assert argv[argv.index("--device") + 1] == "cpu" and len(argv) == len(conf)


def test_analyse_dispatches_operations_of_other_packages(workspace):
    paths, calls = workspace
    for r in registry.operations(ANALYSE):
        if r.name == "limits.tables":
            for folder in r.reads:
                if not folder.startswith("reference:"):
                    (paths.output / folder).mkdir(parents=True, exist_ok=True)
    cli.cmd_analyse(None, ["limits.tables"])
    assert calls == [("laftsm.labelling.limits", "tables", None)]


def test_an_override_the_operation_does_not_take_is_refused(workspace):
    with pytest.raises(cli.WorkflowError, match="has no option --seeds"):
        cli.cmd_run(cli.build_parser().parse_args(["run", "baselines.run_crs", "--seeds", "42"]))


# ── missing inputs ────────────────────────────────────────────────────────────────────────────────────────────────

def test_run_refuses_missing_prerequisites_before_any_process(workspace, monkeypatch):
    _, calls = workspace
    monkeypatch.setattr(cli, "_missing_prerequisites", lambda op, device: ["Docker with the image x"])
    with pytest.raises(cli.WorkflowError, match="cannot run; missing: Docker"):
        cli.cmd_run(cli.build_parser().parse_args(["run", "baselines.run_crs"]))
    assert calls == []


def test_raw_file_needs_are_reported_with_their_path(workspace, monkeypatch):
    monkeypatch.undo()          # the real prerequisite check, on an empty raw folder
    paths = runtime.Paths(workspace[0].raw, workspace[0].output, workspace[0].reference)
    monkeypatch.setattr(cli, "PATHS", paths)
    op = {o.name: o for o in registry.operations(RUN)}["continual.run"]
    assert any("csic_database.csv" in m for m in cli._missing_prerequisites(op, None))


# ── reuse, integrity and isolation ────────────────────────────────────────────────────────────────────────────────

def _fake_run_writing(paths, monkeypatch, calls, rel="stages/P18/x.csv", text="a"):
    def record(module, func, argv, env=None):
        calls.append((module, func, argv))
        f = paths.output / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
    monkeypatch.setattr(cli, "_call", record)


def test_a_complete_operation_is_reused_only_while_its_outputs_are_unchanged(workspace, monkeypatch):
    paths, calls = workspace
    _fake_run_writing(paths, monkeypatch, calls)
    args = cli.build_parser().parse_args(["run", "geometry.run"])
    cli.cmd_run(args)
    n = len(calls)
    assert n >= 1 and (paths.output / "runs" / "geometry.run.json").exists()
    cli.cmd_run(args)                                   # same fingerprint, outputs unchanged: not invoked again
    assert len(calls) == n
    f = paths.output / "stages" / "P18" / "x.csv"
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    cli.cmd_run(args)                                   # newer time, same content: md5 confirms, still reused
    assert len(calls) == n
    f.write_text("b", encoding="utf-8")
    with pytest.raises(cli.WorkflowError, match="missing or changed"):
        cli.cmd_run(args)
    f.unlink()
    with pytest.raises(cli.WorkflowError, match="missing or changed"):
        cli.cmd_run(args)
    assert len(calls) == n


def test_outputs_of_another_configuration_are_not_mixed(workspace, monkeypatch, tmp_path):
    paths, calls = workspace
    cli.cmd_run(cli.build_parser().parse_args(["run", "geometry.run"]))
    n_before = len(calls)
    alt = tmp_path / "alternative.yaml"
    alt.write_text(config.REPORTED_CONFIG.read_text(encoding="utf-8").replace("val_size: 0.15", "val_size: 0.2"),
                   encoding="utf-8")
    monkeypatch.setenv(config.CONFIG_ENV_VAR, str(alt))
    for folder in {"stages/P18", "predictions/P06", "data"}:
        (paths.output / folder).mkdir(parents=True, exist_ok=True)
    with pytest.raises(cli.WorkflowError, match="separate output root"):
        cli.cmd_prepare(cli.build_parser().parse_args(["prepare"]))
    with pytest.raises(cli.WorkflowError, match="separate output root"):
        cli.cmd_ledger(cli.build_parser().parse_args(["ledger"]))
    with pytest.raises(cli.WorkflowError, match="separate output root"):
        cli.cmd_run(cli.build_parser().parse_args(["run", "geometry.run"]))
    with pytest.raises(cli.WorkflowError, match="separate output root"):     # also an operation that never ran here
        cli.cmd_run(cli.build_parser().parse_args(["run", "rule_disjoint.run"]))
    assert len(calls) == n_before
    dependent = [op.name for op in registry.operations(ANALYSE) if "geometry.run" in registry.depends_on(op.name)]
    if dependent:
        with pytest.raises(cli.WorkflowError, match="separate output root"):
            cli.cmd_analyse(None, dependent[:1])


# ── analyses never train ──────────────────────────────────────────────────────────────────────────────────────────

TRAINING_ENTRY_POINTS = {"run_unit", "train", "train_dual", "train_attention_fine_tune", "finetune_mlp",
                         "fine_tune", "train_transformer", "run_window", "apply_update"}


def test_no_analysis_calls_a_training_entry_point_or_writes_outside_its_table_folders():
    for op in registry.operations(ANALYSE):
        tree = ast.parse(textwrap.dedent(inspect.getsource(op.function())))
        called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                  for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert not called & TRAINING_ENTRY_POINTS, (op.name, called & TRAINING_ENTRY_POINTS)
        assert all(w.startswith(("stages/", "gates/")) for w in op.writes), (op.name, op.writes)


# ── laftsm prepare ────────────────────────────────────────────────────────────────────────────────────────────────

def _prepare_states(monkeypatch, missing):
    from laftsm.data import download
    states = {n: "ok" for n in {**download.FILES, **download.SUPERVIZ}}
    states[missing] = "missing"
    monkeypatch.setattr(download, "check", lambda superviz=False, download=True, raw=None: dict(states))
    monkeypatch.setattr(cli, "_check_prepared", lambda: None)


def test_prepare_needs_only_the_raw_files_its_steps_read(workspace, monkeypatch, capsys):
    paths, calls = workspace
    _prepare_states(monkeypatch, "csic_database.csv")       # read by the CSIC operations only, not by prepare
    assert cli.main(["prepare"]) == 0
    out = capsys.readouterr().out
    assert "csic_database.csv: missing; needed only by" in out and "domain_shift.run" in out
    assert [(m, f) for m, f, _ in calls][:len(registry.PREPARE)] == [(m, f) for m, f, _ in registry.PREPARE]


def test_prepare_refuses_a_missing_raw_file_that_its_steps_read(workspace, monkeypatch, capsys):
    paths, calls = workspace
    _prepare_states(monkeypatch, "Modified_SQL_Dataset.csv")
    assert cli.main(["prepare"]) == 2
    assert "Modified_SQL_Dataset.csv" in capsys.readouterr().err and calls == []


def test_an_operation_that_reads_a_raw_file_refuses_to_start_without_it(workspace, monkeypatch):
    monkeypatch.setattr(cli, "_missing_prerequisites", CHECK_PREREQUISITES)
    op = next(op for op in registry.operations(RUN) if "raw:csic_database.csv" in op.needs)
    paths, calls = workspace
    assert any("csic_database.csv" in m for m in cli._missing_prerequisites(op, "cpu"))


# ── laftsm all ────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def all_workflow(workspace, monkeypatch):
    from laftsm.data import download
    from laftsm.ledger import compare
    names = {**download.FILES, **download.SUPERVIZ}
    monkeypatch.setattr(download, "check", lambda superviz=False, download=True, raw=None: {n: "ok" for n in names})
    monkeypatch.setattr(cli, "_check_prepared", lambda: None)
    monkeypatch.setattr(compare, "compare", lambda stages: [])
    monkeypatch.setattr(cli, "_check_upstream", CHECK_UPSTREAM)
    paths, calls = workspace
    for op in registry.operations(ANALYSE):       # analyses check that the folders they read exist
        for folder in op.reads:
            if not folder.startswith("reference:"):
                (paths.output / folder).mkdir(parents=True, exist_ok=True)
    for folder in registry.LEDGER_READS:          # the ledger checks that every folder it reads exists
        (paths.output / folder).mkdir(parents=True, exist_ok=True)
    return workspace


def test_all_runs_every_step_once_in_dependency_order_and_compares_the_ledger(all_workflow):
    paths, calls = all_workflow
    assert cli.main(["all", "--device", "cpu"]) == 0
    dispatched = [f"{m.rsplit('.', 1)[-1]}.{f}" for m, f, _ in calls]
    prepare = [f"{m.rsplit('.', 1)[-1]}.{f}" for m, f, _ in registry.PREPARE]
    assert dispatched[:len(prepare)] == prepare
    steps = [s for s in registry.order() if s not in ("prepare", "ledger")]
    seen = [d for d in dispatched if d in steps]
    assert list(dict.fromkeys(seen)) == steps            # every operation, in the order of `laftsm list --order`
    ledger = [f"{m.rsplit('.', 1)[-1]}.{f}" for m, f, _ in registry.LEDGER]
    at = dispatched.index(ledger[0])                     # the ledger is built once, at its place in the order
    assert dispatched[at:at + len(ledger)] == ledger and all(dispatched.count(b) == 1 for b in ledger)
    after = registry.order()[registry.order().index("ledger") + 1:]
    assert set(dispatched[at + len(ledger):]) == set(after)   # only the tables that read the ledger follow it
    assert all("--device" not in a or a[a.index("--device") + 1] == "cpu" for _, _, a in _run_ops(calls) if a)
    assert all((paths.output / "runs" / f"{op.name}.json").exists() for op in registry.operations(RUN))


def test_a_repeated_all_reuses_every_complete_run_operation(all_workflow):
    paths, calls = all_workflow
    assert cli.main(["all", "--device", "cpu"]) == 0
    calls.clear()
    assert cli.main(["all", "--device", "cpu"]) == 0
    assert _run_ops(calls) == []                         # no training or inference process the second time


def test_all_checks_every_prerequisite_before_the_first_step(all_workflow, monkeypatch, capsys):
    paths, calls = all_workflow
    monkeypatch.setattr(cli, "_missing_prerequisites",
                        lambda op, device: ["Docker with the image x"] if op.name == "baselines.run_crs" else [])
    assert cli.main(["all"]) == 2
    assert calls == [] and "baselines.run_crs: Docker" in capsys.readouterr().err


def test_records_are_json_with_the_documented_fields(all_workflow):
    paths, _ = all_workflow
    assert cli.main(["all", "--device", "cpu"]) == 0
    rec = json.loads((paths.output / "runs" / "geometry.run.json").read_text("utf-8"))
    assert {"fingerprint", "components", "output_files", "reported_configuration", "device_override",
            "environment"} <= set(rec)
    assert rec["components"]["overrides"] == {"--device": "cpu"}
    assert rec["environment"]["worker_variables"] == runtime.REPRODUCIBLE_ENVIRONMENT   # what the workers ran with
    assert "torch_num_threads" in rec["environment"]["command_process"]
    assert rec["reported_configuration"] is False         # an override departs from the reported runs
    assert (paths.output / "runs" / "prepare.json").exists()
