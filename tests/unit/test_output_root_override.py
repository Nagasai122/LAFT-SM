"""The output root of the runtime settings redirects every generated path and leaves the inputs in place.

Each check imports laftsm in a fresh subprocess, because the paths are resolved once at import.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"

# Every module-level Path constant of laftsm.config, and the runtime paths, as posix strings.
_DUMP = r"""
import json
from pathlib import Path
import laftsm.config as c
from laftsm.runtime import PATHS
print(json.dumps({"root": c.ROOT.as_posix(), "output": PATHS.output.as_posix(), "raw": PATHS.raw.as_posix(),
                  "paths": {k: v.as_posix() for k, v in vars(c).items() if not k.startswith("_") and isinstance(v, Path)}}))
"""


def _paths(output_root: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("LAFTSM_OUTPUT_ROOT", "LAFTSM_LOCAL_CONFIG")}
    if output_root is not None:
        env["LAFTSM_OUTPUT_ROOT"] = output_root
    env["PYTHONPATH"] = str(SRC)
    proc = subprocess.run([sys.executable, "-c", _DUMP], cwd=str(REPO), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


def test_default_output_root_is_outputs():
    d = _paths(None)
    assert d["output"] == f"{d['root']}/outputs"
    assert d["raw"] == f"{d['root']}/data/raw"


def test_relative_override_moves_every_output_path_and_no_input():
    default, moved = _paths(None), _paths("work/_pathtest")
    assert moved["output"] == f"{moved['root']}/work/_pathtest"
    was_output = {k for k, p in default["paths"].items() if _under(p, default["output"])}
    assert {"OUTPUT_DIR", "MODEL_DIR", "SQLI_CSV"} <= was_output
    assert was_output == {k for k, p in moved["paths"].items() if _under(p, moved["output"])}
    assert not [p for p in moved["paths"].values() if _under(p, default["output"])]
    for k in ("DATA_DIR", "CSIC_CSV", "SQLI_CSV_ORIGINAL"):
        assert moved["paths"][k] == default["paths"][k]
    assert moved["raw"] == default["raw"]


def test_absolute_override_is_used_as_given(tmp_path):
    assert _paths(tmp_path.as_posix())["output"] == tmp_path.as_posix()


# ---- static scan: no code literal builds a path into the default output tree --------------------------------

def _docstrings(tree: ast.AST) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                out.add(id(body[0].value))
    return out


def _looks_like_path(v: str) -> bool:
    """Prose that mentions outputs/ (a message) is not path construction."""
    if any(c in v for c in " \n\t"):
        return False
    return v == "outputs" or "outputs/" in v or "outputs\\" in v


def _scan(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _docstrings(tree)
    return [(n.lineno, n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip
            and _looks_like_path(n.value)]


def test_scan_finds_a_literal_output_path_and_ignores_docstrings(tmp_path):
    f = tmp_path / "m.py"
    f.write_text('"""Writes outputs/x.csv."""\nP = "outputs/results/x.csv"\nprint("see outputs/ for results")\n',
                 encoding="utf-8")
    assert _scan(f) == [(2, "outputs/results/x.csv")]


def test_no_code_literal_points_into_the_default_output_tree():
    # laftsm.runtime defines the default output root itself
    files = [f for f in sorted((SRC / "laftsm").rglob("*.py")) if f.name != "runtime.py"]
    assert len(files) >= 40
    hits = [f"{f.relative_to(REPO).as_posix()}:{line}: {v!r}" for f in files for line, v in _scan(f)]
    assert not hits, "literal output paths:\n" + "\n".join(hits)
