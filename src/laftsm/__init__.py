"""LAFT-SM: SQL-injection detection with SQL-aware FastText, attention pooling and binary markers."""
# laftsm.runtime records the reproducible environment as it is when the package is first imported, before any
# code of the package can change it (laftsm.utils.set_seeds writes PYTHONHASHSEED for child processes).
from laftsm import runtime as _runtime  # noqa: F401

__version__ = "1.2.0"
