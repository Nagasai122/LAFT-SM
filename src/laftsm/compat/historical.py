"""Loader for the historical classical-cell checkpoints (joblib pickles of the archived runs).

Use only on trusted local files whose md5 is recorded beside the run (the prediction file or meta.json).
load_trusted() verifies that md5 before reading, and its unpickler resolves only the globals in ALLOWED (after
REMAP, which maps the module names under which the archived runs pickled their classes to the present ones).
Any other global stops the load. New checkpoints use laftsm.models.classical_cells.save/load (skops) instead.

The md5 check ties a load to a file recorded by the reported runs, and the restricted unpickler narrows what that file
can reference. Neither makes an untrusted pickle safe to load: the allowed scikit-learn and numpy globals can still be
used for code execution by a crafted file. Use this loader only for the archived checkpoints of the reported runs.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

from joblib.numpy_pickle import NumpyUnpickler
from joblib.numpy_pickle_utils import _validate_fileobject_and_memmap

# module names recorded in the archived pickles -> present modules
REMAP = {
    ("__main__", "MarkerModel"): ("laftsm.models.classical_cells", "MarkerModel"),
    ("__main__", "TfidfLrMarkers"): ("laftsm.models.classical_cells", "TfidfLrMarkers"),
    ("src.evaluation.baselines", "TfidfLinearBaseline"): ("laftsm.models.classical", "TfidfLinearBaseline"),
    ("_loss", "CyHalfBinomialLoss"): ("sklearn._loss._loss", "CyHalfBinomialLoss"),   # compiled loss, pickled by bare module name
}
# whole modules (exact name or a dotted prefix) whose globals an archived classifier may reference
ALLOWED_MODULES = ("sklearn", "numpy", "scipy.sparse", "scipy._lib", "joblib.numpy_pickle")
ALLOWED = {
    ("laftsm.models.classical_cells", "MarkerModel"), ("laftsm.models.classical_cells", "TfidfLrMarkers"),
    ("laftsm.models.classical", "TfidfLinearBaseline"),
    ("builtins", "slice"), ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "dict"), ("builtins", "list"),
    ("builtins", "tuple"), ("builtins", "float"), ("builtins", "int"), ("builtins", "str"), ("builtins", "bytearray"),
    ("builtins", "complex"), ("builtins", "object"), ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("copyreg", "_reconstructor"), ("_codecs", "encode"),
}


class _RestrictedUnpickler(NumpyUnpickler):
    def find_class(self, module, name):
        module, name = REMAP.get((module, name), (module, name))
        if (module, name) in ALLOWED or any(module == m or module.startswith(m + ".") for m in ALLOWED_MODULES):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"global {module}.{name} is not allowed in a historical checkpoint")


def load_trusted(path: str | Path, expected_md5: str):
    """Load an archived classical checkpoint after checking its md5 against the recorded value."""
    path = Path(path)
    got = hashlib.md5(path.read_bytes()).hexdigest()
    if got != expected_md5:
        raise ValueError(f"{path}: md5 {got} differs from the recorded {expected_md5}")
    with open(path, "rb") as fh, _validate_fileobject_and_memmap(fh, str(path), None) as (fobj, _):
        if isinstance(fobj, str):
            raise ValueError(f"{path}: joblib format before 0.10 is not supported")
        return _RestrictedUnpickler(str(path), fobj, ensure_native_byte_order=True).load()
