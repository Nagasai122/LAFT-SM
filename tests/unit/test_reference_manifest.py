"""The reference results match their manifest: every listed file is present with the listed md5, and none is unlisted."""
import hashlib
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[2] / "results" / "reference"


def test_reference_files_match_the_manifest():
    listed = {}
    for line in (REFERENCE / "MANIFEST.md5").read_text(encoding="utf-8").splitlines():
        md5, rel = line.split(" *", 1)
        listed[rel.removeprefix("./")] = md5
    present = {p.relative_to(REFERENCE).as_posix() for p in REFERENCE.rglob("*") if p.is_file()} - {"MANIFEST.md5"}
    assert present == set(listed)
    for rel, md5 in listed.items():
        assert hashlib.md5((REFERENCE / rel).read_bytes()).hexdigest() == md5, rel
