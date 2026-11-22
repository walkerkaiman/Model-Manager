"""Port-quiescence in stop()/switch(): two models must never load on one slot.

Reproduces the 2026-11-22 double-load incident: a `model switch` POSTed
/api/stop, stop() saw a missing PID file, reported "nothing running", and the
launch landed on top of a still-live serve holding :8080 — two models loading
onto the same port. stop() now adopts, reaps, sweeps strays and only returns
once the port can be rebound; launch() refuses outright on a bound port.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _quiesce_mgr(tmp_path, port: int) -> mm.ModelManager:
    """Manager with REAL external-scan + REAL port probe (conftest stubs both
    off for dev-box isolation; these tests are about exactly that behaviour)."""
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    mgr._config["port"] = port
    scan = mm.ModelManager.__dict__["_orig_find_external_llama_server"]
    free = mm.ModelManager.__dict__["_orig_port_is_free"]
    mgr._find_external_llama_server = scan.__get__(mgr, type(mgr))
    mgr._port_is_free = free.__get__(mgr, type(mgr))
    return mgr


def fake_serve(port: int, *, listen: bool, ignore_term: bool = False) -> subprocess.Popen:
    """Long-lived process whose /proc cmdline is the llama-server shape
    (argv[0]=llama-server, --port N) — optionally LISTENING on the port.
    Same executable-override trick as test_external_adoption."""
    lines = ["import time, signal"]
    if ignore_term:
        lines.append("signal.signal(signal.SIGTERM, signal.SIG_IGN)")
    if listen:
        lines.append(
            "import socket as _sk; s=_sk.socket(); "
            "s.setsockopt(_sk.SOL_SOCKET, _sk.SO_REUSEADDR, 1); "
            "s.bind(('127.0.0.1', %d)); s.listen(1)" % port
        )
    lines.append("time.sleep(3600)")
    script = Path(tempfile.gettempdir()) / f"_fake_quiesce_{os.getpid()}_{port}.py"
    script.write_text("\n".join(lines))
    proc = subprocess.Popen(
        ["llama-server", str(script), "--host", "127.0.0.1", "--port", str(port)],
        executable=sys.executable,
        start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # wait until the cmdline lands (adoption scans by argv)
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            with open(f"/proc/{proc.pid}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            if args and "llama-server" in os.path.basename(args[0]):
                return proc
        except OSError:
            pass
        time.sleep(0.05)
    proc.kill()
    raise RuntimeError(f"fake serve {proc.pid} never presented llama-server argv")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"  # zombie == dead for port/VRAM purposes


# -- the incident itself -------------------------------------------------------

def test_stop_kills_live_serve_even_with_missing_pid_file(tmp_path, monkeypatch):
    """THE regression: no PID file, live serve on the port -> stop() must find
    and kill it (adoption/stray sweep), not answer 'nothing running'."""
    port = _free_port()
    mgr = _quiesce_mgr(tmp_path, port)
    ext = fake_serve(port, listen=True)
    try:
        assert mgr.pid_file.exists() is False       # nothing we manage
        assert mgr.stop() is True                   # old code returned False here
        deadline = time.time() + 5
        while _alive(ext.pid) and time.time() < deadline:
            time.sleep(0.1)
        assert not _alive(ext.pid), "external serve survived stop()"
        assert mgr._port_is_free(), "port still bound after stop() returned"
    finally:
        if _alive(ext.pid):
            os.killpg(os.getpgid(ext.pid), signal.SIGKILL)


def test_stop_waits_for_sigterm_ignorer_then_reaps(tmp_path, monkeypatch):
    """stop() returns only after the kill actually landed — the old code
    returned the instant SIGKILL was SENT, so the switch launched while the
    dying server still held its VRAM."""
    port = _free_port()
    mgr = _quiesce_mgr(tmp_path, port)
    monkeypatch.setattr(mm, "STOP_GRACE_S", 0.3)    # don't burn 5s in CI
    ext = fake_serve(port, listen=True, ignore_term=True)
    mgr._write_pid(ext.pid)
    mgr._write_state({"pid": ext.pid})              # engine absent == llama
    try:
        assert mgr.stop() is True
        assert not _alive(ext.pid), (
            "stop() returned while the SIGTERM-ignoring serve was still alive")
        assert mgr._port_is_free()
    finally:
        if _alive(ext.pid):
            os.killpg(os.getpgid(ext.pid), signal.SIGKILL)


# -- launch refuses a bound port ----------------------------------------------

def test_launch_refuses_when_port_busy(tmp_path, monkeypatch):
    """Real listener (unknown to adoption) holds the port -> PortBusyError,
    never a silent second server."""
    port = _free_port()
    listener = socket.socket()
    listener.bind(("127.0.0.1", port))
    listener.listen(1)
    try:
        mgr = _quiesce_mgr(tmp_path, port)
        mgr.save_profile(mm.ModelProfile(name="p", model="org/repo"))
        monkeypatch.setattr(mm.subprocess, "Popen",
                            lambda *a, **k: pytest.fail("Popen ran on a busy port"))
        monkeypatch.setattr(mm, "estimate_model_vram", lambda *a, **k: -1.0)
        with pytest.raises(mm.PortBusyError):
            mgr.launch(profile_name="p", background=True)
    finally:
        listener.close()


# -- switch(): validate first, stop fully, then launch -------------------------

def test_switch_validates_task_before_touching_running_server(tmp_path, monkeypatch):
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    mgr.save_profile(mm.ModelProfile(
        name="t", model="org/repo", tasks={"coding": {}, "chat": {}}))
    calls = []
    monkeypatch.setattr(mgr, "stop", lambda force=False: calls.append("stop") or True)
    with pytest.raises(ValueError):
        mgr.switch(profile_name="t", task="bogus")
    assert calls == [], "a bad task must never stop the running server first"


def test_switch_stops_quietly_then_launches(tmp_path, monkeypatch):
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    mgr.save_profile(mm.ModelProfile(
        name="t", model="org/repo", tasks={"coding": {}, "chat": {}}))
    order = []

    class FakeProc:
        pid = 5150

    def fake_stop(force=False):
        order.append("stop")
        return True

    def fake_launch(**kw):
        order.append("launch")
        assert kw["task"] == "chat"
        return FakeProc()

    monkeypatch.setattr(mgr, "stop", fake_stop)
    monkeypatch.setattr(mgr, "launch", fake_launch)
    stopped, proc = mgr.switch(profile_name="t", task="chat")
    assert order == ["stop", "launch"]
    assert stopped is True and proc.pid == 5150


# -- API surface ---------------------------------------------------------------

class _StubMgr:
    auto_download = False  # startup prefetch hook reads this on TestClient boot

    def __init__(self):
        self.calls = []

    def is_running(self):
        return False

    def _read_pid(self):
        return None

    def switch(self, **kw):
        self.calls.append(("switch", kw))
        if not kw.get("profile_name") and not kw.get("model"):
            raise ValueError("Either profile_name or model must be specified")
        if kw.get("task") == "bogus":
            raise ValueError("unknown task 'bogus'")
        if kw.get("profile_name") == "busy":
            raise mm.PortBusyError("port 8080 is still bound by a live process")
        return True, type("P", (), {"pid": 99})()


def test_api_switch_endpoint(tmp_path, monkeypatch):
    import model_manager_server as srv
    stub = _StubMgr()
    monkeypatch.setattr(srv, "mm", stub)
    with TestClient(srv.app) as c:
        r = c.post("/api/switch", json={"profile": "t", "task": "chat"})
        assert r.status_code == 200, r.text
        assert r.json() == {"status": "launched", "pid": 99, "stopped_previous": True}

        r = c.post("/api/switch", json={"profile": "t", "task": "bogus"})
        assert r.status_code == 400 and "unknown task" in r.json()["detail"]

        r = c.post("/api/switch", json={"profile": "busy"})
        assert r.status_code == 409 and "still bound" in r.json()["detail"]

        # empty body: real switch() refuses before touching anything
        # (no target to launch).
        r = c.post("/api/switch", json={})
        assert r.status_code == 400 and "profile_name or model" in r.json()["detail"]


def test_api_launch_maps_port_busy_to_409(tmp_path, monkeypatch):
    import model_manager_server as srv

    class Stub:
        auto_download = False

        def is_running(self):
            return False

        def _read_pid(self):
            return None

        def launch(self, **kw):
            raise mm.PortBusyError("port 8080 is still bound by a live process")

    monkeypatch.setattr(srv, "mm", Stub())
    with TestClient(srv.app) as c:
        r = c.post("/api/launch", json={"profile": "p"})
        assert r.status_code == 409 and "still bound" in r.json()["detail"]
