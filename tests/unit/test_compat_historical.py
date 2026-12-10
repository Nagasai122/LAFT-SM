"""The loader for archived classical checkpoints reads only files with the recorded md5 and resolves only allowed globals."""
import hashlib
import os
import pickle

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from laftsm.compat.historical import _RestrictedUnpickler, load_trusted


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


class _CallsGetcwd:
    """Pickles as a call of os.getcwd, a global outside the allow-list."""

    def __reduce__(self):
        return os.getcwd, ()


def test_scikit_learn_model_round_trips(tmp_path):
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    model = LogisticRegression().fit(x, [0, 0, 1, 1])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = load_trusted(path, _md5(path))
    assert np.array_equal(loaded.predict_proba(x), model.predict_proba(x))


def test_wrong_md5_is_refused_before_reading(tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"a": 1}, path)
    with pytest.raises(ValueError, match="differs from the recorded"):
        load_trusted(path, "0" * 32)


def test_global_outside_the_allow_list_is_refused(tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"payload": _CallsGetcwd()}, path)
    with pytest.raises(pickle.UnpicklingError, match="os.getcwd|nt.getcwd|posix.getcwd"):
        load_trusted(path, _md5(path))


@pytest.mark.parametrize("module, name", [("numpyx", "f"), ("sklearnx", "f"), ("scipy", "f"), ("builtins", "eval")])
def test_module_names_are_matched_exactly_or_by_dotted_prefix(module, name):
    unpickler = _RestrictedUnpickler.__new__(_RestrictedUnpickler)
    with pytest.raises(pickle.UnpicklingError):
        unpickler.find_class(module, name)
