"""The experiment registry, the configured invocations, the reuse guard of the command-line interface and the
ledger comparison."""
import inspect
import json

import pandas as pd
import pytest

from laftsm import cli, config, runtime
from laftsm.experiments import registry
from laftsm.experiments.registry import ANALYSE, MIXED, RUN
from laftsm.ledger import compare


def test_every_operation_resolves_to_a_function_with_the_declared_signature():
    for op in registry.operations():
        params = inspect.signature(op.function()).parameters
        assert (len(params) == 1) == op.takes_argv, op.name


def test_order_respects_every_dependency():
    order = registry.order()
    assert order[0] == "prepare" and len(order) == len(set(order))
    rank = {s: i for i, s in enumerate(order)}
    for step in order:
        for dep in registry.depends_on(step):
            assert rank[dep] < rank[step], (dep, step)


def test_crs_runs_before_the_steps_that_read_its_output():
    order = registry.order()
    for reader in ("out_of_taxonomy.run", "baselines.benign_subset_fpr", "out_of_taxonomy.overlap_tables"):
        assert order.index("baselines.run_crs") < order.index(reader)


def test_the_ledger_follows_every_step_that_writes_what_it_reads():
    order = registry.order()
    late = [(read, folder, step) for read in registry.LEDGER_READS for folder, steps in registry.producers().items()
            if folder == read or folder.startswith(read + "/") or read.startswith(folder + "/")
            for step in steps if step != "ledger" and order.index(step) > order.index("ledger")]
    assert late == []


def test_tables_that_read_the_ledger_follow_it():
    order = registry.order()
    for step in ("domain_shift.scorer_tables", "domain_shift.coverage_sweep"):
        assert "ledger" in registry.depends_on(step)
        assert order.index("ledger") < order.index(step)


def test_every_folder_read_has_a_producer_or_is_an_input():
    producers = registry.producers()
    inputs = {"fold_integrity_runs"}
    for op in registry.operations():
        for r in op.reads:
            if r.startswith("reference:"):
                continue
            assert any(f == r or f.startswith(r + "/") for f in producers) or r in inputs, (op.name, r)


def test_table_tags_cover_exactly_the_mixed_operations():
    mixed = {op.name for op in registry.operations(ANALYSE) if op.tag == MIXED}
    assert set(registry.TABLE_TAGS) == mixed


def test_reported_configuration_lists_every_run_operation():
    settings = config.load_settings(config.REPORTED_CONFIG)
    assert set(settings["experiments"]) == {op.name for op in registry.operations(RUN)}


def test_unknown_operation_in_the_configuration_is_an_error():
    settings = config.load_settings(config.REPORTED_CONFIG)
    settings["experiments"]["no_such.run"] = [[]]
    with pytest.raises(config.ConfigError, match="unknown operations"):
        config.validate(settings)


def test_device_override_replaces_or_adds_the_option():
    settings = config.load_settings(config.REPORTED_CONFIG)
    op = next(o for o in registry.operations(RUN) if o.name == "capacity_sensitivity.run")
    assert all("--device" not in a for a in settings["experiments"][op.name])
    assert all(a[-2:] == ["--device", "cpu"] for a in cli._invocations(op, settings, {"--device": "cpu"}))
    op = next(o for o in registry.operations(RUN) if o.name == "loao_factorial.run")
    for a in cli._invocations(op, settings, {"--device": "cpu"}):
        assert a[a.index("--device") + 1] == "cpu" and a.count("--device") == 1


def test_override_of_an_absent_option_is_an_error():
    settings = config.load_settings(config.REPORTED_CONFIG)
    op = next(o for o in registry.operations(RUN) if o.name == "geometry.run")
    with pytest.raises(cli.WorkflowError, match="no option --seeds"):
        cli._invocations(op, settings, {"--seeds": "42"})


@pytest.fixture
def output(tmp_path, monkeypatch):
    paths = runtime.Paths(tmp_path / "raw", tmp_path / "out", tmp_path / "reference")
    monkeypatch.setattr(cli, "PATHS", paths)
    return paths


def test_guard_refuses_outputs_of_a_different_fingerprint(output):
    components = {"step": "geometry.run", "package_md5": "a", "settings_md5": "b", "invocations": [[]],
                  "raw_sha256": {}, "upstream": {}}
    cli._write_record("geometry.run", components, reported=True, device=None)
    cli._guard("geometry.run", components, ("stages/P18",))           # same fingerprint: reuse allowed
    with pytest.raises(cli.WorkflowError, match="package_md5"):
        cli._guard("geometry.run", {**components, "package_md5": "changed"}, ("stages/P18",))


def test_guard_refuses_exclusive_outputs_without_a_record(output):
    (output.output / "stages" / "P18").mkdir(parents=True)
    (output.output / "stages" / "P18" / "x.csv").write_text("x", encoding="utf-8")
    with pytest.raises(cli.WorkflowError, match="without a run record"):
        cli._guard("geometry.run", {"step": "geometry.run"}, ("stages/P18",))


def test_guard_ignores_folders_shared_with_other_steps(output):
    (output.output / "predictions" / "P16").mkdir(parents=True)
    (output.output / "predictions" / "P16" / "x.parquet").write_text("x", encoding="utf-8")
    cli._guard("domain_shift.gate_scores", {"step": "domain_shift.gate_scores"}, ("predictions/P16",))


def test_analyse_refuses_missing_inputs(output):
    with pytest.raises(cli.WorkflowError, match="needs predictions/P17"):
        cli.cmd_analyse(None, ["continual.tables"])


def _ledger(path, rows):
    pd.DataFrame(rows, columns=["key", "value", "k", "n", "sd_across_seeds"]).to_csv(path, index=False)


def test_ledger_comparison_is_exact_and_lists_missing_keys(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    new.mkdir(), old.mkdir()
    _ledger(old / "ledger_P06.csv", [["a", 0.5, 1, 2, None], ["b", 0.25, None, None, 0.1]])
    _ledger(new / "ledger_P06.csv", [["a", 0.5, 1, 2, None], ["b", 0.25 + 1e-12, None, None, 0.1]])
    c = compare.compare_stage("P06", new, old)
    assert c.equal_keys == 1 and c.differing_keys == ("b",) and c.counts_as_difference
    _ledger(new / "ledger_P06.csv", [["a", 0.5, 1, 2, None]])
    c = compare.compare_stage("P06", new, old)
    assert c.not_recomputed == ("b",) and c.counts_as_difference


def test_latencies_are_reported_but_not_counted(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    new.mkdir(), old.mkdir()
    _ledger(old / "ledger_P20.csv", [["t", 1.0, None, None, None]])
    _ledger(new / "ledger_P20.csv", [["t", 1.2, None, None, None]])
    c = compare.compare_stage("P20", new, old)
    assert c.differing_keys == ("t",) and not c.counts_as_difference


def test_list_command_runs(capsys):
    assert cli.main(["list", "--order"]) == 0
    out = capsys.readouterr().out
    assert "Not run by this repository" in out and "adversarial (P15, P15b)" in out


def test_registry_records_the_reported_invocations_file_unchanged():
    data = json.loads(json.dumps(config.load_settings(config.REPORTED_CONFIG)["experiments"]))
    assert data["baselines.run_classical"] == [["P09"], ["P10"]]


def test_an_absent_optional_package_is_reported_before_a_run(monkeypatch):
    ops = {o.name: o for o in registry.operations(RUN)}
    assert "package:libinjection" in ops["out_of_taxonomy.run"].needs
    op = ops["baselines.run_classical"]
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert any("libinjection" in m and "laftsm[baselines]" in m for m in cli._missing_prerequisites(op, None))


def test_a_pretrained_model_missing_at_its_recorded_revision_is_reported_before_a_run(monkeypatch):
    import huggingface_hub
    from laftsm.data import download
    other = "0" * 40               # the cache holds only another revision
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, filename, revision=None: f"/cache/models--x/snapshots/{other}/{filename}"
                        if revision == other else None)
    op = {o.name: o for o in registry.operations(RUN)}["transformers.run"]
    missing = cli._missing_prerequisites(op, None)
    assert len(missing) == len(download.PRETRAINED)
    assert all("at revision" in m and "(missing; laftsm prepare --pretrained)" in m for m in missing)


def test_prepared_artefacts_are_checked_against_the_reference(output, capsys):
    import hashlib
    (output.output / "data").mkdir(parents=True)
    (output.output / "data" / "a.csv").write_bytes(b"a")
    output.reference.mkdir()
    (output.reference / "prepared.md5").write_text(
        f"{hashlib.md5(b'a').hexdigest()} *data/a.csv\n{hashlib.md5(b'b').hexdigest()} *data/b.csv\n", encoding="utf-8")
    with pytest.raises(cli.WorkflowError, match="data/b.csv"):
        cli._check_prepared()
    assert "1 of 2" in capsys.readouterr().out
    (output.output / "data" / "b.csv").write_bytes(b"b")
    cli._check_prepared()
    assert "2 of 2" in capsys.readouterr().out
