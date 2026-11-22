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


# -- rotate_launch_log unit ---------------------------------------------------

def test_rotate_moves_nonempty_log(tmp_path):
    log = tmp_path / "cur.log"
    log.write_text("crash trace\n")
    dest = mm.rotate_launch_log(log, tmp_path / "logs", "inkling-2-mini-q4kxl")
    assert dest is not None and dest.exists()
    assert dest.read_text() == "crash trace\n"
    assert not log.exists()
    assert "inkling-2-mini-q4kxl" in dest.name


def test_rotate_noop_on_missing_or_empty(tmp_path):
    assert mm.rotate_launch_log(tmp_path / "nope.log", tmp_path / "logs", "p") is None
    empty = tmp_path / "cur.log"
    empty.write_text("")
    assert mm.rotate_launch_log(empty, tmp_path / "logs", "p") is None
    assert empty.exists()  # untouched


def test_rotate_prunes_to_keep(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    for i in range(35):
        (log_dir / f"launch-2026{i:04d}-p.log").write_text("x")
    log = tmp_path / "cur.log"
    log.write_text("new\n")
    dest = mm.rotate_launch_log(log, log_dir, "p", keep=30)
    kept = list(log_dir.glob("launch-*.log"))
    assert len(kept) == 30
    assert dest in kept  # newest survives


# -- _spawn rotation integration ----------------------------------------------

class _FakeProfile:
    name = "test-profile"
    model = "some/model"
    params = {}
    cuda_devices = []


def test_spawn_rotates_previous_log(tmp_path, monkeypatch):
    mgr = mm.ModelManager()
    monkeypatch.setattr(mgr, "pid_file", tmp_path / "pid")
    monkeypatch.setattr(mgr, "state_file", tmp_path / "state.json")
    mgr.log_file = tmp_path / "cur.log"
    mgr.log_dir = tmp_path / "logs"
    mgr.log_file.write_text("OLD CRASH TRACE\n")
    proc = mgr._spawn(_FakeProfile(), None,
                      [sys.executable, "-c", "print('hi')"], dict(os.environ))
    proc.wait(timeout=10)
    assert mgr.log_file.read_text() != "OLD CRASH TRACE\n"  # fresh file for new run
    rotated = list(mgr.log_dir.glob("launch-*.log"))
    assert len(rotated) == 1
    assert rotated[0].read_text() == "OLD CRASH TRACE\n"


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
