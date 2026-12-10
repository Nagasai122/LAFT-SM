"""The recorded environment describes the process as it started, whatever set_seeds writes afterwards."""
import os

from laftsm import runtime
from laftsm.utils import set_seeds


def test_set_seeds_does_not_change_the_recorded_hash_seed(monkeypatch):
    monkeypatch.setitem(runtime.ENVIRONMENT_AT_START, "PYTHONHASHSEED", "0")
    before = os.environ.get("PYTHONHASHSEED")
    try:
        set_seeds(42)
        assert os.environ["PYTHONHASHSEED"] == "42"
        assert runtime.environment_metadata()["PYTHONHASHSEED"] == "0"
        assert "PYTHONHASHSEED" not in runtime.missing_environment()
    finally:
        if before is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = before
