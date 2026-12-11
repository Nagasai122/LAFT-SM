"""The distribution files: one version number, the CPU lock against the research lock, the processor name of the
latency records on every platform, container files that copy no data and mount no Docker socket, and the content
comparison of prepared artefacts written on another platform."""
import re
import sys
from pathlib import Path

import pytest
import yaml

import laftsm
from laftsm import utils

ROOT = Path(__file__).resolve().parents[2]


def test_the_citation_carries_the_package_version():
    assert yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))["version"] == laftsm.__version__
    assert 'version = {attr = "laftsm.__version__"}' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def _pins(name):
    lines = (ROOT / "requirements" / name).read_text(encoding="utf-8").splitlines()
    return [x for x in lines if x and not x.startswith(("#", "--"))]


def test_the_cpu_lock_pins_the_research_lock_with_the_cpu_build_of_the_same_torch():
    cuda, cpu = _pins("research-lock-cu128.txt"), _pins("research-lock-cpu.txt")
    assert "torch==2.11.0+cu128" in cuda
    assert cpu == [("torch==2.11.0+cpu" if x == "torch==2.11.0+cu128" else x) for x in cuda]


def test_the_linux_constraints_pin_only_packages_the_locks_leave_open():
    locked = {re.split("[=<>]", x)[0].lower() for x in _pins("research-lock-cu128.txt") + _pins("release-additions.txt")}
    extra = [x.split("==")[0].lower() for x in _pins("linux-constraints.txt")]
    assert extra and all("==" in x for x in _pins("linux-constraints.txt")) and not set(extra) & locked


def test_cpu_model_reads_the_processor_name_from_cpuinfo(monkeypatch, tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Example CPU @ 2.00GHz\n", encoding="utf-8")
    monkeypatch.setattr(sys, "platform", "linux")
    assert utils.cpu_model(str(info)) == "Example CPU @ 2.00GHz"
    monkeypatch.setattr("platform.processor", lambda: "")
    assert utils.cpu_model(str(tmp_path / "absent")) == "UNKNOWN"


def test_cpu_model_names_the_processor_of_this_machine():
    assert utils.cpu_model().strip()


def test_the_container_build_copies_no_raw_data_outputs_or_models():
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert [x for x in ignore if not x.startswith("#")][0] == "*"        # an allowlist: everything else is out
    allowed = [x[1:] for x in ignore if x.startswith("!")]
    assert not [a for a in allowed if a.startswith(("data/raw", "outputs", "models", "."))]
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY . " not in docker and "USER laftsm" in docker


def test_compose_mounts_no_docker_socket_and_persists_every_output():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    for name, service in compose["services"].items():
        mounts = [v.rsplit(":", 1)[-1] for v in service["volumes"]]
        assert "docker.sock" not in str(service["volumes"]), name
        assert {"/opt/laftsm/data/raw", "/outputs", "/cache/huggingface"} <= set(mounts), name


# ── prepared artefacts written on another platform ────────────────────────────────────────────────────────────────

def _prepared(label_dtype="int32"):
    """A small prepared table: identities, a query with a line break, labels, folds, a family with a missing
    value, a score with a missing value and a flag."""
    import numpy as np
    import pandas as pd
    return pd.DataFrame({"query_id": np.array([10, 11, 12], dtype="int64"),
                         "query": ["SELECT 1", "a' OR '1'='1", "x\ny"],
                         "label": np.array([0, 1, 1], dtype=label_dtype),
                         "fold": ["train", "val", "test"],
                         "family": ["Tautology", None, "Union-Based"],
                         "score": [0.1, float("nan"), 0.30000000000000004],
                         "masked": [False, True, False]})


def _changed(df, change):
    import numpy as np
    import pandas as pd
    df = df.copy()
    if change == "query text":
        df.loc[0, "query"] = "SELECT 2"
    elif change == "missing row":
        df = df.iloc[:-1]
    elif change == "duplicate row":
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    elif change == "row order":
        df = df.iloc[[1, 0, 2]].reset_index(drop=True)
    elif change == "sample identity":
        df.loc[2, "query_id"] = 13
    elif change == "label":
        df.loc[0, "label"] = 1
    elif change == "fold":
        df.loc[1, "fold"] = "train"
    elif change == "value by one ulp":
        df.loc[0, "score"] = np.nextafter(0.1, 1.0)
    elif change == "missing value filled":
        df.loc[1, "score"] = 0.0
    elif change == "value made missing":
        df.loc[0, "score"] = np.nan
    elif change == "missing text made empty":
        df.loc[1, "family"] = ""
    elif change == "flag":
        df.loc[0, "masked"] = True
    elif change == "column renamed":
        df = df.rename(columns={"fold": "split"})
    elif change == "columns reordered":
        df = df[["query", "query_id", *df.columns[2:]]]
    elif change == "column dropped":
        df = df.drop(columns="masked")
    elif change == "column added":
        df["extra"] = 0
    elif change == "integer label stored as float":
        df["label"] = df["label"].astype("float64")
    elif change == "identity stored as text":
        df["query_id"] = df["query_id"].astype(str)
    elif change == "other integer width":
        df["label"] = df["label"].astype("int16")
    return df


CHANGES = ["query text", "missing row", "duplicate row", "row order", "sample identity", "label", "fold",
           "value by one ulp", "missing value filled", "value made missing", "missing text made empty", "flag",
           "column renamed", "columns reordered", "column dropped", "column added", "integer label stored as float",
           "identity stored as text", "other integer width"]


def test_content_digest_admits_the_integer_width_of_a_parquet_file(tmp_path):
    _prepared("int32").to_parquet(tmp_path / "windows.parquet")
    _prepared("int64").to_parquet(tmp_path / "linux.parquet")
    assert (tmp_path / "windows.parquet").read_bytes() != (tmp_path / "linux.parquet").read_bytes()
    assert utils.content_digest(tmp_path / "windows.parquet") == utils.content_digest(tmp_path / "linux.parquet")


@pytest.mark.parametrize("change", CHANGES)
def test_content_digest_rejects_any_other_change_of_a_parquet_file(tmp_path, change):
    _prepared("int32").to_parquet(tmp_path / "windows.parquet")
    _changed(_prepared("int64"), change).to_parquet(tmp_path / "linux.parquet")
    assert utils.content_digest(tmp_path / "windows.parquet") != utils.content_digest(tmp_path / "linux.parquet")


def test_content_digest_admits_the_row_terminator_of_a_csv_file(tmp_path):
    _prepared("int32").to_csv(tmp_path / "windows.csv", index=False, lineterminator="\r\n")
    _prepared("int64").to_csv(tmp_path / "linux.csv", index=False, lineterminator="\n")
    assert b"\r\n" in (tmp_path / "windows.csv").read_bytes()
    assert utils.content_digest(tmp_path / "windows.csv") == utils.content_digest(tmp_path / "linux.csv")


# A CSV file holds text only: these three changes leave its text as it is.
CSV_CHANGES = [c for c in CHANGES if c not in {"missing text made empty", "identity stored as text",
                                               "other integer width"}]


@pytest.mark.parametrize("change", CSV_CHANGES)
def test_content_digest_rejects_any_change_of_the_text_of_a_csv_file(tmp_path, change):
    _prepared("int32").to_csv(tmp_path / "windows.csv", index=False, lineterminator="\r\n")
    _prepared("int64").to_csv(tmp_path / "same.csv", index=False, lineterminator="\n")
    _changed(_prepared("int64"), change).to_csv(tmp_path / "linux.csv", index=False, lineterminator="\n")
    assert (tmp_path / "linux.csv").read_bytes() != (tmp_path / "same.csv").read_bytes()
    assert utils.content_digest(tmp_path / "windows.csv") != utils.content_digest(tmp_path / "linux.csv")


@pytest.mark.parametrize("linux", [b'id,query\n1,"a\nb"\n', b'id,query\n1,"a\r\nb" \n', b'id,query\n1,a\r\nb\n'],
                         ids=["line break inside a quoted field", "trailing space", "quoting"])
def test_content_digest_admits_no_csv_difference_beyond_the_row_terminator(tmp_path, linux):
    (tmp_path / "windows.csv").write_bytes(b'id,query\r\n1,"a\r\nb"\r\n')
    (tmp_path / "linux.csv").write_bytes(linux)
    assert utils.content_digest(tmp_path / "windows.csv") != utils.content_digest(tmp_path / "linux.csv")


@pytest.fixture
def prepared_check(tmp_path, monkeypatch):
    """A reported prepared.md5 written from Windows-form artefacts, and the content manifest that binds them."""
    import hashlib

    from laftsm import cli, runtime
    paths = runtime.Paths(tmp_path / "raw", tmp_path / "out", tmp_path / "reference")
    monkeypatch.setattr(cli, "PATHS", paths)
    windows = tmp_path / "windows"
    (windows / "data").mkdir(parents=True)
    _prepared("int32").to_parquet(windows / "data" / "t.parquet")
    _prepared("int32").to_csv(windows / "data" / "t.csv", index=False, lineterminator="\r\n")
    paths.reference.mkdir()
    rels = ["data/t.parquet", "data/t.csv"]
    md5 = {r: hashlib.md5((windows / r).read_bytes()).hexdigest() for r in rels}
    (paths.reference / "prepared.md5").write_text("".join(f"{md5[r]} *{r}\n" for r in rels), encoding="utf-8")
    manifest = {r: {"md5": md5[r], "content": utils.content_digest(windows / r)} for r in rels}
    monkeypatch.setattr(cli, "_prepared_content", lambda: manifest)
    (paths.output / "data").mkdir(parents=True)
    return cli, paths, manifest


def _write_linux(paths, change=None):
    df = _prepared("int64") if change is None else _changed(_prepared("int64"), change)
    df.to_parquet(paths.output / "data" / "t.parquet")
    _prepared("int64").to_csv(paths.output / "data" / "t.csv", index=False, lineterminator="\n")


def test_prepared_check_accepts_the_artefacts_of_another_platform(prepared_check, capsys):
    cli, paths, _ = prepared_check
    _write_linux(paths)
    cli._check_prepared()
    assert "2 of 2 (2 equal in content" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["missing row", "duplicate row", "label", "value by one ulp", "query text"])
def test_prepared_check_refuses_changed_artefacts(prepared_check, change):
    cli, paths, _ = prepared_check
    _write_linux(paths, change)
    with pytest.raises(cli.WorkflowError, match="data/t.parquet"):
        cli._check_prepared()


def test_prepared_check_uses_no_content_digest_bound_to_another_md5(prepared_check):
    cli, paths, manifest = prepared_check
    _write_linux(paths)
    manifest["data/t.parquet"]["md5"] = "0" * 32
    with pytest.raises(cli.WorkflowError, match="data/t.parquet"):
        cli._check_prepared()


def test_the_content_digests_belong_to_exactly_the_reported_prepared_artefacts():
    import json
    content = json.loads((ROOT / "src/laftsm/data/prepared_content.json").read_text(encoding="utf-8"))["files"]
    lines = (ROOT / "results/reference/prepared.md5").read_text(encoding="utf-8").splitlines()
    assert {rel: entry["md5"] for rel, entry in content.items()} == {l.split(" *", 1)[1]: l.split(" *", 1)[0] for l in lines}
