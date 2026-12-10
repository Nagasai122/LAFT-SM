"""The scientific configuration: schema validation, the reported file, and alternative configurations."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from laftsm import config
from laftsm.training import cells

REPO = Path(__file__).resolve().parents[2]


def _reported() -> dict:
    with open(config.REPORTED_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_reported_configuration_is_loaded_by_default(monkeypatch):
    monkeypatch.delenv(config.CONFIG_ENV_VAR, raising=False)
    assert config.config_path() == config.REPORTED_CONFIG
    assert config.is_reported_configuration(config.load_settings())


def test_constants_are_derived_from_the_file():
    s = _reported()
    assert config.SEED == s["split"]["seed"]
    assert config.FASTTEXT_DIM == s["model"]["fasttext"]["dim"]
    assert config.MLP_DROPOUT == s["model"]["mlp"]["dropout"]
    assert config.PATIENCE == s["training"]["patience"]
    assert config.AUG_PREFIX_FRACTION == s["training"]["augmentation"]["prefix_fraction"]
    assert config.LOAO_FAMILIES == s["families"]["original_labelling"]


@pytest.mark.parametrize("mutate, message", [
    (lambda s: s["training"].pop("lr"), "missing keys ['lr']"),
    (lambda s: s["training"].update(lr_typo=0.1), "unknown keys ['lr_typo']"),
    (lambda s: s["model"]["mlp"].update(hidden_1="128"), "config.model.mlp.hidden_1"),
    (lambda s: s["training"].update(max_epochs=True), "got a boolean"),
    (lambda s: s["cells"]["attn"].update(pooling="max"), "config.cells.attn.pooling"),
    (lambda s: s["cells"]["attn"].update(mixup=["random"]), "config.cells.attn.mixup"),
    (lambda s: s["cell_sets"]["primary"].append("no_such_cell"), "unknown cells ['no_such_cell']"),
    (lambda s: s["markers"]["m5"].append("no_such_marker"), "unknown markers ['no_such_marker']"),
])
def test_invalid_configurations_are_rejected(mutate, message):
    s = copy.deepcopy(_reported())
    mutate(s)
    with pytest.raises(config.ConfigError, match=message.replace("[", r"\[").replace("]", r"\]")):
        config.validate(s)


def test_integer_is_accepted_for_a_float_setting():
    s = copy.deepcopy(_reported())
    s["training"]["grad_clip"] = 1
    config.validate(s)


def test_every_cell_builds_a_consistent_training_configuration():
    for cell in list(cells.BASE) + list(cells.DERIVED):
        cfg = cells.build_config(cell, seed=42, device="cpu")
        d = cells.definition(cell)
        assert cfg["POOL_TYPE"] == d["pool_type"] and cfg["USE_MARKERS"] == d["use_markers"]


def test_alternative_configuration_changes_the_constants_and_is_identified(tmp_path):
    s = copy.deepcopy(_reported())
    s["model"]["mlp"]["dropout"] = 0.45
    alt = tmp_path / "alt.yaml"
    alt.write_text(yaml.safe_dump(s), encoding="utf-8")
    code = ("import json, laftsm.config as c; "
            "print(json.dumps([c.MLP_DROPOUT, c.build_train_config()['MLP_DROPOUT'], c.is_reported_configuration()]))")
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), **{config.CONFIG_ENV_VAR: str(alt)})
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == [0.45, 0.45, False]
