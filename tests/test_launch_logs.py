"""Launch-log diagnosis: per-launch rotation + readback endpoints.

Motivation (2026-11-21 cutover #3): the fixed .llama-server.log was overwritten
by the next launch, erasing the inkling crash trace. Rotations must be kept per
launch and be readable remotely (model logs / /api/logs)."""

import os
import sys

import pytest

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


# -- open_launch_log ----------------------------------------------------------

def _launch(tmp_path, name, text):
    with mm.open_launch_log(tmp_path / ".llama-server.log", tmp_path / "logs", name) as f:
        f.write(text)


def test_every_launch_keeps_its_own_log(tmp_path):
    _launch(tmp_path, "crashed-model", "crash trace\n")
    _launch(tmp_path, "next model", "ok\n")
    old, new = sorted((tmp_path / "logs").glob("launch-*.log"))
    assert old.name.endswith("-crashed-model.log") and old.read_text() == "crash trace\n"
    assert new.name.endswith("-next-model.log")
    assert (tmp_path / ".llama-server.log").read_text() == "ok\n"  # link to the current one


def test_plain_log_from_an_older_version_is_kept(tmp_path):
    (tmp_path / ".llama-server.log").write_text("OLD CRASH TRACE\n")
    _launch(tmp_path, "p", "new\n")
    kept = [f.read_text() for f in (tmp_path / "logs").glob("*-previous.log")]
    assert kept == ["OLD CRASH TRACE\n"]


def test_prunes_to_newest_but_never_a_log_in_use(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    for i in range(35):
        (logs / f"launch-2020{i:04d}-p.log").write_text("x")
    (tmp_path / ".llama-server-second.log").symlink_to(logs / "launch-20200000-p.log")
    _launch(tmp_path, "p", "new\n")
    kept = {f.name for f in logs.glob("launch-*.log")}
    assert len(kept) == 31 and "launch-20200000-p.log" in kept
    assert (tmp_path / ".llama-server.log").read_text() == "new\n"


# -- tail helpers on ModelManager ----------------------------------------------

def test_tail_log_reads_last_lines(tmp_path):
    mgr = mm.ModelManager()
    mgr.log_file = tmp_path / "cur.log"
    mgr.log_dir = tmp_path / "logs"
    mgr.log_file.write_text("".join(f"line{i}\n" for i in range(100)))
    out = mgr.tail_log(3)
    assert out["exists"] and out["lines"] == ["line97", "line98", "line99"]
    mgr2 = mm.ModelManager()
    mgr2.log_file = tmp_path / "missing.log"
    mgr2.log_dir = tmp_path / "logs"
    assert mgr2.tail_log(3)["exists"] is False


# -- HTTP endpoints -------------------------------------------------------------

@pytest.fixture()
def logclient(monkeypatch):
    import model_manager_server as srv
    import tempfile
    root = tempfile.mkdtemp()
    log_file = os.path.join(root, "cur.log")
    log_dir = os.path.join(root, "logs")
    os.makedirs(log_dir)
    with open(log_file, "w") as f:
        for i in range(100):
            f.write(f"logline-{i}\n")
    with open(os.path.join(log_dir, "launch-2026-older-p.log"), "w") as f:
        f.write("old launch died here\n")
    monkeypatch.setattr(srv.mm, "log_file", log_file)
    monkeypatch.setattr(srv.mm, "log_dir", log_dir)
    from fastapi.testclient import TestClient
    with TestClient(srv.app) as c:
        yield c


def test_api_logs_tail(logclient):
    data = logclient.get("/api/logs", params={"lines": 5}).json()
    assert data["exists"] is True
    assert data["lines"][-1] == "logline-99"
    assert len(data["lines"]) == 5


def test_api_logs_history_and_named_tail(logclient):
    hist = logclient.get("/api/logs/history").json()
    names = [h["name"] for h in hist["logs"]]
    assert names == ["launch-2026-older-p.log"]
    tail = logclient.get("/api/logs/history/launch-2026-older-p.log").json()
    assert tail["lines"] == ["old launch died here"]


def test_api_logs_history_rejects_traversal(logclient):
    assert logclient.get("/api/logs/history/..%2Fcur.log").status_code in (400, 404)
    assert logclient.get("/api/logs/history/nope.log").status_code == 404
