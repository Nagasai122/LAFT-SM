"""The P06 and P19 tables need the complete declared grid of units: a partial grid is refused with a message, so that
an incomplete output is never written as if it were a table of the study."""
import json

import pandas as pd
import pytest

from laftsm import runtime
from laftsm.experiments import loao_factorial as lf
from laftsm.training import cells as cell_registry

ONE_UNIT = {"labelling": "corrected", "protocol": "holdout", "fold": "holdout", "seed": 42, "cell_id": "attn_m_aug",
            "checkpoint": "models/P06/attn_m_aug/seed42/holdout__corrected__holdout/model.pt", "checkpoint_md5": "x",
            "file": "holdout__corrected__holdout__attn_m_aug__seed42.parquet"}


@pytest.fixture
def paths(tmp_path, monkeypatch):
    p = runtime.Paths(tmp_path / "raw", tmp_path / "out", tmp_path / "reference")
    monkeypatch.setattr(lf, "PATHS", p)
    return p


def test_the_p06_tables_refuse_a_partial_grid(paths, monkeypatch):
    monkeypatch.setattr(lf.SCORER, "per_run", lambda stage: pd.DataFrame([ONE_UNIT]))
    with pytest.raises(SystemExit, match="exactly the units declared"):
        lf.tables()
    comp = json.loads((paths.stages_root / "P06" / "tables" / "completeness.json").read_text("utf-8"))
    assert comp["declared_and_present"] == 1 and len(comp["missing"]) == comp["declared"] - 1


def test_the_p19_tables_refuse_a_partial_grid(paths, monkeypatch):
    monkeypatch.setattr(lf.SCORER, "mask_of", lambda lab: pd.DataFrame(columns=["protocol", "query_id", "family"]))
    (paths.predictions_root / "P06").mkdir(parents=True)
    (paths.predictions_root / "P06" / ONE_UNIT["file"]).write_bytes(b"")
    (paths.stages_root / "P19" / "tables").mkdir(parents=True)
    with pytest.raises(SystemExit, match="every cell of the factorial at every CORE seed: "
                                         f"{len(cell_registry.FACTORIAL) * len(lf.CORE) - 1} missing"):
        lf.holdout_tables()
    assert list((paths.stages_root / "P19" / "tables").iterdir()) == []


def test_the_supplementary_p06_tables_refuse_a_partial_grid(paths):
    T = paths.stages_root / "P06" / "tables"
    T.mkdir(parents=True)
    (T / "completeness.json").write_text(json.dumps({"missing": ["a", "b"], "extra": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="complete declared grid of units: 2 missing, 0 unexpected"):
        lf.supplementary_tables()
