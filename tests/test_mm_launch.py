"""Tests for mm-launch's zero-LLM command core (whatsapp_plugin/mm-launch/mm_client.py)."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent / "whatsapp_plugin" / "mm-launch"),
)

import mm_client  # noqa: E402


# ---- parser ----------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("model status", ("status", None)),
    ("Model LIST", ("list", None)),
    ("  model stop  ", ("stop", None)),
    ("model help", ("help", None)),
    ("model launch qwen3.8-27b-swift", ("launch", "qwen3.8-27b-swift")),
    ("model switch inkling-2-mini-iq4nl", ("switch", "inkling-2-mini-iq4nl")),
    ("model launch", ("usage", "launch")),
    ("model switch a b", ("usage", "switch")),
    ("hello there", None),
    ("model the data differently", None),   # unknown verb → normal LLM turn
    ("please model status for me", None),   # prefix must be the first token
])
def test_parse_command(text, expected):
    assert mm_client.parse_command(text) == expected


# ---- stub Model Manager server ----------------------------------------------

class _Stub(BaseHTTPRequestHandler):
    routes = {}   # (METHOD, path) -> (status_code, payload)   (set by tests)
    seen = []     # captured (method, path, body)

    def _handle_any(self):
        body = None
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            body = json.loads(self.rfile.read(length).decode())
        _Stub.seen.append((self.command, self.path, body))
        code, payload = _Stub.routes.get(
            (self.command, self.path), (404, {"detail": "no stub route"}))
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = _handle_any
    do_POST = _handle_any

    def log_message(self, *args):  # silence stderr
        pass


@pytest.fixture
def stub():
    _Stub.routes = {}
    _Stub.seen = []
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture
def client(stub):
    return mm_client.MMClient(f"http://127.0.0.1:{stub.server_address[1]}")


STATUS_RUNNING = {
    "running": True, "pid": 30393, "port": 8080, "healthy": True,
    "profile": "qwen3.8-flash-next-strata-iq3s", "task": None, "engine": "strata",
}


def test_status_running(client):
    _Stub.routes[("GET", "/api/status")] = (200, STATUS_RUNNING)
    out = mm_client.execute_command(client, "status", None)
    assert out.startswith("running:")
    assert "qwen3.8-flash-next-strata-iq3s" in out and "pid 30393" in out


def test_status_stopped(client):
    _Stub.routes[("GET", "/api/status")] = (200, {"running": False, "pid": None,
        "port": 8080, "healthy": False, "profile": None})
    assert mm_client.execute_command(client, "status", None) == "stopped: nothing running"


def test_list(client):
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [
        {"name": "b-profile"}, {"name": "a-profile"}]})
    out = mm_client.execute_command(client, "list", None)
    assert out.index("a-profile") < out.index("b-profile")


def test_unreachable_api():
    dead = mm_client.MMClient("http://127.0.0.1:1")  # port 1: nothing there
    out = mm_client.execute_command(dead, "status", None)
    assert "unreachable" in out


def test_launch_unknown_profile_suggests(client):
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "qwen3.8-27b-swift"}]})
    out = mm_client.execute_command(client, "launch", "qwen3.8-27b")
    assert "unknown profile" in out and "qwen3.8-27b-swift" in out


def test_launch_blocked_when_running(client):
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "inkling-2-mini-iq4nl"}]})
    _Stub.routes[("GET", "/api/profiles/inkling-2-mini-iq4nl")] = (
        200, {"name": "inkling-2-mini-iq4nl", "tasks": {}})
    _Stub.routes[("GET", "/api/status")] = (200, STATUS_RUNNING)
    out = mm_client.execute_command(client, "launch", "inkling-2-mini-iq4nl")
    assert "already running" in out
    assert not [s for s in _Stub.seen if s[0] == "POST"]  # no stop/launch POSTs


def test_switch_stops_then_launches_with_default_task(client):
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "inkling-2-mini-iq4nl"}]})
    _Stub.routes[("GET", "/api/profiles/inkling-2-mini-iq4nl")] = (
        200, {"name": "inkling-2-mini-iq4nl", "tasks": {"coding": {}, "chat": {}}})
    _Stub.routes[("GET", "/api/status")] = (200, STATUS_RUNNING)
    _Stub.routes[("POST", "/api/stop")] = (200, {"status": "stopped"})
    _Stub.routes[("POST", "/api/launch")] = (200, {"status": "launched", "pid": 99})
    out = mm_client.execute_command(client, "switch", "inkling-2-mini-iq4nl")
    posts = [(m, p, b) for m, p, b in _Stub.seen if m == "POST"]
    assert posts[0][:2] == ("POST", "/api/stop")
    assert posts[1][:2] == ("POST", "/api/launch")
    assert posts[1][2] == {"profile": "inkling-2-mini-iq4nl", "task": "chat"}  # first sorted task
    assert "launching inkling-2-mini-iq4nl" in out and "[task chat]" in out


def test_launch_http_error_surfaces_detail(client):
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "p"}]})
    _Stub.routes[("GET", "/api/profiles/p")] = (200, {"name": "p", "tasks": {}})
    _Stub.routes[("GET", "/api/status")] = (200, {"running": False})
    _Stub.routes[("POST", "/api/launch")] = (503, {"detail": "engine not installed"})
    out = mm_client.execute_command(client, "launch", "p")
    assert "launch failed" in out and "engine not installed" in out


def test_stop(client):
    _Stub.routes[("POST", "/api/stop")] = (200, {"status": "stopped"})
    assert mm_client.execute_command(client, "stop", None) == "stopped"


def test_help_is_static_text():
    assert "model switch <profile>" in mm_client.execute_command(None, "help", None)


# ---- Task 7: watch_load — proactive load outcome notification ----

def _seq(payloads):
    """status_fn replaying a scripted sequence of (payload, err) tuples."""
    it = iter(payloads)
    return lambda: next(it)


def _clock(step=5.0):
    """fake monotonic() advancing `step` seconds per call."""
    t = [0.0]

    def f():
        t[0] += step
        return t[0]
    return f


def test_watch_load_success():
    notes = []
    ok = {"running": True, "healthy": False, "profile": "x", "pid": 1, "port": 8080}
    good = {"running": True, "healthy": True, "profile": "x", "pid": 1, "port": 8080}
    outcome = mm_client.watch_load(_seq([(ok, None), (good, None)]), "x", notes.append,
                            interval=0, timeout=100, sleep=lambda s: None,
                            monotonic=_clock(step=0.0))
    assert outcome == "loaded"
    assert len(notes) == 1 and notes[0].startswith("✅") and "x" in notes[0]


def test_watch_load_process_dies():
    notes = []
    seq = _seq([({"running": True, "healthy": False, "profile": "x"}, None),
                ({"running": False, "healthy": False, "profile": "x"}, None)])
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0))
    assert outcome == "process_died"
    assert notes == [mm_client.LOAD_MSG_FAILED % "x"]


def test_watch_load_superseded():
    notes = []
    seq = _seq([({"running": True, "healthy": True, "profile": "other"}, None)])
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0))
    assert outcome == "superseded"
    assert "other" in notes[0]


def test_watch_load_timeout():
    notes = []
    seq = _seq([({"running": True, "healthy": False, "profile": "x"}, None)] * 99)
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=5, timeout=20,
                            sleep=lambda s: None, monotonic=_clock(step=5.0))
    assert outcome == "timeout"
    assert "not healthy" in notes[0]


def test_watch_load_api_unreachable_after_3_errors():
    notes = []
    seq = _seq([(None, "err1"), (None, "err2"), (None, "err3")])
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0))
    assert outcome == "api_unreachable"
    assert notes[0].startswith("❌")


def test_watch_load_transient_error_recovers():
    notes = []
    good = {"running": True, "healthy": True, "profile": "x", "pid": 9, "port": 8080}
    seq = _seq([(None, "blip"), ((good), None)])
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0))
    assert outcome == "loaded"


def test_watch_load_cancelled():
    notes = []
    seq = _seq([({"running": True, "healthy": False, "profile": "x"}, None)] * 99)
    calls = iter([False, True])  # cancelled on second poll
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0),
                            cancelled=lambda: next(calls))
    assert outcome == "cancelled"
    assert notes == []


def test_launch_reply_uses_launching_prefix(stub):
    """The hook sniffs this exact prefix to arm the watcher — pin the contract."""
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "p"}]})
    _Stub.routes[("GET", "/api/profiles/p")] = (200, {"name": "p"})
    _Stub.routes[("GET", "/api/status")] = (200, {"running": False})
    _Stub.routes[("POST", "/api/launch")] = (200, {"status": "launched", "pid": 5})
    c = mm_client.MMClient(f"http://127.0.0.1:{stub.server_address[1]}")
    reply = mm_client.execute_command(c, "launch", "p")
    assert reply.startswith(mm_client.LAUNCHING_PREFIX)
