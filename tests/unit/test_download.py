"""Raw-file acquisition and pretrained-model revisions, against a local HTTP server and a stub of the model hub."""
import hashlib
import http.server
import threading
import urllib.error

from pathlib import Path

import pytest

from laftsm.data import download

BODY = b"query,label\nselect 1,0\n"


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/short":            # announces more bytes than it sends: an interrupted transfer
            self.send_response(200)
            self.send_header("Content-Length", str(len(BODY) + 100))
            self.end_headers()
            self.wfile.write(BODY)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_a_missing_file_is_downloaded_and_checked(server, tmp_path, monkeypatch):
    good = hashlib.sha256(BODY).hexdigest()
    monkeypatch.setattr(download, "FILES", {"a.csv": (server + "/a", good), "b.csv": (server + "/b", "0" * 64),
                                            "manual.csv": (None, good)})
    assert download.check(download=False, raw=tmp_path) == {"a.csv": "missing", "b.csv": "missing",
                                                            "manual.csv": "missing"}
    states = download.check(download=True, raw=tmp_path)
    assert states == {"a.csv": "ok", "b.csv": "sha256 differs", "manual.csv": "missing"}
    assert (tmp_path / "a.csv").read_bytes() == BODY


def test_an_existing_file_is_not_downloaded_again(server, tmp_path, monkeypatch):
    (tmp_path / "a.csv").write_bytes(b"local copy")
    monkeypatch.setattr(download, "FILES", {"a.csv": (server + "/a", hashlib.sha256(BODY).hexdigest())})
    assert download.check(download=True, raw=tmp_path) == {"a.csv": "sha256 differs"}
    assert (tmp_path / "a.csv").read_bytes() == b"local copy"


def test_an_interrupted_download_leaves_no_file_under_the_final_name(server, tmp_path, monkeypatch):
    monkeypatch.setattr(download, "FILES", {"a.csv": (server + "/short", hashlib.sha256(BODY).hexdigest())})
    with pytest.raises(urllib.error.ContentTooShortError):
        download.check(download=True, raw=tmp_path)
    assert not (tmp_path / "a.csv").exists()
    monkeypatch.setattr(download, "FILES", {"a.csv": (server + "/a", hashlib.sha256(BODY).hexdigest())})
    assert download.check(download=True, raw=tmp_path) == {"a.csv": "ok"}     # the next attempt completes


def test_superviz_is_checked_only_when_asked(tmp_path):
    assert set(download.check(download=False, raw=tmp_path)) == set(download.FILES)
    assert set(download.check(superviz=True, download=False, raw=tmp_path)) == set(download.FILES) | set(download.SUPERVIZ)


def _cache_holding(revisions, files=("config.json", "pytorch_model.bin")):
    """A stub of try_to_load_from_cache for a cache holding the given revisions; ``main`` is never consulted."""
    def look(repo, filename, revision=None):
        if revision in revisions.get(repo, ()) and filename in files:
            return f"/cache/models--{repo.replace('/', '--')}/snapshots/{revision}/{filename}"
        return None
    return look


def test_fetch_pretrained_requests_only_the_recorded_revisions(monkeypatch):
    import huggingface_hub
    requested = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo, revision=None: requested.append((repo, revision)))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        _cache_holding({m: {r} for m, r in download.PRETRAINED.items()}))
    assert download.fetch_pretrained() == {m: "ok" for m in download.PRETRAINED}
    assert requested == list(download.PRETRAINED.items())


def test_the_recorded_revision_is_found_whatever_main_points_to(monkeypatch):
    import huggingface_hub
    newer = "f" * 40               # the hub's main moved on: the cache holds a newer snapshot as well
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        _cache_holding({m: {r, newer} for m, r in download.PRETRAINED.items()}))
    assert all(download.pretrained_state(m) == "ok" for m in download.PRETRAINED)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        _cache_holding({m: {newer} for m in download.PRETRAINED}))
    assert all(download.pretrained_state(m) == "missing" for m in download.PRETRAINED)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",     # configuration without weights
                        _cache_holding({m: {r} for m, r in download.PRETRAINED.items()}, files=("config.json",)))
    assert all(download.pretrained_state(m) == "missing" for m in download.PRETRAINED)


def test_the_transformer_loaders_name_the_recorded_revision(monkeypatch):
    from laftsm.models import transformer_classifier as tc
    seen = []

    class _Stop(Exception):
        pass

    def fake(model_id, revision=None, **kw):
        seen.append((model_id, revision))
        raise _Stop
    monkeypatch.setattr(tc.AutoModel, "from_pretrained", fake)
    for model_id in download.PRETRAINED:
        with pytest.raises(_Stop):
            tc.TransformerSQLiClassifier(model_id)
    assert seen == list(download.PRETRAINED.items())
    src = Path(tc.__file__).read_text(encoding="utf-8")
    assert src.count("from_pretrained(model_id, revision=pretrained_revision(model_id))") == 3


def test_prepare_passes_the_download_flag_and_stops_on_missing_files(tmp_path, monkeypatch):
    from laftsm import cli, runtime
    monkeypatch.setattr(cli, "PATHS", runtime.Paths(tmp_path / "raw", tmp_path / "out", tmp_path / "ref"))
    seen, names = [], {**download.FILES, **download.SUPERVIZ}
    monkeypatch.setattr(download, "check", lambda superviz=False, download=True, raw=None:
                        seen.append(download) or {n: "missing" for n in names})
    with pytest.raises(cli.WorkflowError, match="raw files missing or changed"):
        cli.cmd_prepare(cli.build_parser().parse_args(["prepare", "--download"]))
    assert seen == [True]
