"""Test configuration.

Without LAFTSM_OUTPUT_ROOT, the suite writes into a temporary output root and the tests that need prepared data
are skipped. With LAFTSM_OUTPUT_ROOT naming a prepared output root (`python -m laftsm prepare`), those tests read
it. In both cases the session fails if a test changes the named output root or the default one (`outputs/`).
"""
import hashlib
import os
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Set before any test module imports laftsm: laftsm.config binds its output paths at import.
_USER_OUTPUT_ROOT = os.environ.get("LAFTSM_OUTPUT_ROOT")
os.environ.setdefault("LAFTSM_OUTPUT_ROOT", tempfile.mkdtemp(prefix="laftsm-pytest-out-"))
GUARDED = [REPO / "outputs"] + ([Path(_USER_OUTPUT_ROOT)] if _USER_OUTPUT_ROOT else [])


def _snapshot() -> dict[str, str]:
    out: dict[str, str] = {}
    for root in GUARDED:
        if root.exists():
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    out[p.as_posix()] = hashlib.md5(p.read_bytes()).hexdigest()
    return out


# Taken before collection imports any test module, so a write at import time is also caught.
_AT_START = _snapshot()


@pytest.fixture(scope="session", autouse=True)
def output_roots_stay_unchanged():
    """Fail the session if any test adds, changes or removes a file under a guarded output root."""
    yield
    after = _snapshot()
    changed = sorted(k for k in set(_AT_START) & set(after) if _AT_START[k] != after[k])
    added = sorted(set(after) - set(_AT_START))
    removed = sorted(set(_AT_START) - set(after))
    if changed or added or removed:
        raise AssertionError(f"the test suite modified a guarded output root: changed={changed[:5]} "
                             f"added={added[:5]} removed={removed[:5]}")
