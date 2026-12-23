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


@pytest.fixture(autouse=True)
def _isolate_alias_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mm_client, "ALIAS_FILE", tmp_path / "aliases.json")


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
    out = mm_client.execute_command(client, "launch", "qw3.8-27b-swift")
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
    """Switch is ONE atomic /api/switch call now — the old stop()+launch()
    pair could stack two models on the port when stop() no-op'd (2026-11-22)."""
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "inkling-2-mini-iq4nl"}]})
    _Stub.routes[("GET", "/api/profiles/inkling-2-mini-iq4nl")] = (
        200, {"name": "inkling-2-mini-iq4nl", "tasks": {"coding": {}, "chat": {}}})
    _Stub.routes[("GET", "/api/status")] = (200, STATUS_RUNNING)
    _Stub.routes[("POST", "/api/switch")] = (
        200, {"status": "launched", "pid": 99, "stopped_previous": True})
    out = mm_client.execute_command(client, "switch", "inkling-2-mini-iq4nl")
    posts = [(m, p, b) for m, p, b in _Stub.seen if m == "POST"]
    assert len(posts) == 1, f"expected exactly one switch POST, got {posts}"
    assert posts[0][:2] == ("POST", "/api/switch")
    assert posts[0][2] == {"profile": "inkling-2-mini-iq4nl", "task": "chat"}  # first sorted task
    assert "launching inkling-2-mini-iq4nl" in out and "[task chat]" in out
    assert "stopped previous serve" in out


def test_switch_http_409_surfaces(client):
    """Server refuses to launch onto a busy port — the error must reach WhatsApp."""
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "p"}]})
    _Stub.routes[("GET", "/api/profiles/p")] = (200, {"name": "p", "tasks": {}})
    _Stub.routes[("POST", "/api/switch")] = (409, {"detail": "port still bound"})
    out = mm_client.execute_command(client, "switch", "p")
    assert out.startswith("switch failed") and "port still bound" in out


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
    seq = _seq([({"running": False, "healthy": False, "profile": "x"}, None)] * 2)
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0))
    assert outcome == "process_died"
    assert notes == [mm_client.LOAD_MSG_FAILED % "x"]


def test_watch_load_healthy_any_profile_is_success():
    """Label may be an alias/query; success keys on running+healthy and names
    the REAL profile from the payload."""
    notes = []
    seq = _seq([({"running": True, "healthy": True, "profile": "other", "pid": 7, "port": 8080}, None)])
    outcome = mm_client.watch_load(seq, "shortlabel", notes.append, interval=0,
                            timeout=100, sleep=lambda s: None, monotonic=_clock(step=0.0))
    assert outcome == "loaded"
    assert "other" in notes[0] and "shortlabel" not in notes[0]


def test_watch_load_needs_two_not_running_samples():
    """A momentary running=false blip right after launch must not alert."""
    notes = []
    seq = _seq([({"running": False}, None),
                ({"running": True, "healthy": True, "profile": "x", "pid": 1, "port": 8080}, None)])
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0))
    assert outcome == "loaded" and notes[0].startswith("✅")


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


# ---- Task 8: short names — aliases + substring resolution ----

def test_parse_alias_verbs():
    assert mm_client.parse_command("model aliases") == ("aliases", None)
    assert mm_client.parse_command("model alias main qwen3.8-27b-swift") == (
        "alias", "main qwen3.8-27b-swift")
    assert mm_client.parse_command("model unalias main") == ("unalias", "main")
    assert mm_client.parse_command("model alias") == ("usage", "alias")


def test_resolve_exact_beats_all():
    names = ["qwen3.8-27b-swift", "qwen3-vl-8b"]
    got, err = mm_client.resolve_profile("qwen3-vl-8b", names, {})
    assert (got, err) == ("qwen3-vl-8b", None)


def test_resolve_alias():
    names = ["qwen3.8-flash-next-strata-iq3s"]
    got, err = mm_client.resolve_profile("main", names, {"main": names[0]})
    assert (got, err) == (names[0], None)


def test_resolve_unique_substring_case_insensitive():
    names = ["inkling-2-mini-q4kxl", "ornith-1.5-35b-a3b", "qwen3.8-27b-swift"]
    for q, want in [("inkling", names[0]), ("ORNITH", names[1]), ("27b", names[2])]:
        got, err = mm_client.resolve_profile(q, names, {})
        assert (got, err) == (want, None)


def test_resolve_ambiguous_lists_candidates():
    names = ["qwen3-vl-8b", "qwen3.8-27b-swift", "qwen3.8-flash-next-strata-iq3s"]
    got, err = mm_client.resolve_profile("qwen", names, {})
    assert got is None and "ambiguous" in err
    assert all(n in err for n in names)


def test_resolve_unknown_with_did_you_mean():
    names = ["qwen3.8-27b-swift"]
    got, err = mm_client.resolve_profile("qwen2.8", names, {"main": names[0]})
    assert got is None and "unknown" in err and "qwen3.8-27b-swift" in err


def test_alias_roundtrip_on_disk(tmp_path):
    f = tmp_path / "aliases.json"
    assert mm_client.load_aliases(f) == {}
    mm_client.save_aliases({"main": "qwen3.8-27b-swift"}, f)
    assert mm_client.load_aliases(f) == {"main": "qwen3.8-27b-swift"}


def test_execute_alias_and_aliases_and_unalias(stub, tmp_path, monkeypatch):
    monkeypatch.setattr(mm_client, "ALIAS_FILE", tmp_path / "aliases.json")
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "qwen3.8-27b-swift"}]})
    c = mm_client.MMClient(f"http://127.0.0.1:{stub.server_address[1]}")
    r = mm_client.execute_command(c, "alias", "main qwen3.8-27b")
    assert "main" in r and "qwen3.8-27b-swift" in r  # profile matched by substring
    assert mm_client.execute_command(c, "aliases", None).count("\u2192") == 1
    assert mm_client.execute_command(c, "unalias", "main") == "unaliased 'main'"
    assert mm_client.load_aliases(tmp_path / "aliases.json") == {}


def test_execute_switch_by_alias_before_stop(stub, tmp_path, monkeypatch):
    """switch resolves the alias BEFORE touching the running serve."""
    monkeypatch.setattr(mm_client, "ALIAS_FILE", tmp_path / "aliases.json")
    mm_client.save_aliases({"main": "qwen3.8-27b-swift"}, tmp_path / "aliases.json")
    _Stub.routes[("GET", "/api/profiles")] = (200, {"profiles": [{"name": "qwen3.8-27b-swift"}]})
    _Stub.routes[("GET", "/api/profiles/qwen3.8-27b-swift")] = (200, {"name": "qwen3.8-27b-swift"})
    _Stub.routes[("POST", "/api/switch")] = (
        200, {"status": "launched", "pid": 3, "stopped_previous": True})
    _Stub.seen.clear()
    c = mm_client.MMClient(f"http://127.0.0.1:{stub.server_address[1]}")
    reply = mm_client.execute_command(c, "switch", "main")
    assert reply.startswith(mm_client.LAUNCHING_PREFIX) and "qwen3.8-27b-swift" in reply
    # switch body carries the RESOLVED profile
    switch_bodies = [b for m, path, b in _Stub.seen
                     if m == "POST" and path == "/api/switch"]
    assert switch_bodies and switch_bodies[0]["profile"] == "qwen3.8-27b-swift"


# ---- log readback (model logs) + failure-push diagnosis attach ----------------

def test_parse_logs():
    assert mm_client.parse_command("model logs") == ("logs", None)
    assert mm_client.parse_command("model logs 40") == ("logs", "40")
    assert mm_client.parse_command("model logs a b") is None


def test_logs_command_returns_tail(client):
    _Stub.routes[("GET", "/api/logs?lines=40")] = (
        200, {"exists": True, "path": "/x/cur.log", "lines": ["a", "b"]})
    out = mm_client.execute_command(client, "logs", "40")
    assert "a" in out and "b" in out and "/x/cur.log" in out


def test_logs_command_no_log_yet(client):
    _Stub.routes[("GET", "/api/logs?lines=60")] = (
        200, {"exists": False, "path": "/x/cur.log", "lines": []})
    out = mm_client.execute_command(client, "logs", None)
    assert "no serve log" in out


def test_logs_command_caps_long_tails(client):
    lines = [f"l{i}" for i in range(500)]
    _Stub.routes[("GET", "/api/logs?lines=60")] = (
        200, {"exists": True, "path": "/x/cur.log", "lines": lines})
    out = mm_client.execute_command(client, "logs", None)
    assert len(out) < 2000 and out.rstrip().endswith("l499")


def test_watch_load_failure_attaches_log_tail():
    notes = []
    seq = _seq([({"running": False, "healthy": False, "profile": "x"}, None)] * 2)
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
        sleep=lambda s: None, monotonic=_clock(step=0.0),
        log_fn=lambda: ["CUDA out of memory", "abort"])
    assert outcome == "process_died"
    assert "CUDA out of memory" in notes[0] and "abort" in notes[0]


def test_watch_load_failure_survives_broken_log_fn():
    notes = []
    seq = _seq([({"running": False}, None)] * 2)
    def boom():
        raise RuntimeError("no api")
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
        sleep=lambda s: None, monotonic=_clock(step=0.0), log_fn=boom)
    assert outcome == "process_died" and notes


# ---- on_fail: clear a stuck serve when a load never resolves -----------------

def test_watch_load_timeout_invokes_on_fail_exactly_once():
    notes, fails = [], []
    seq = _seq([({"running": True, "healthy": False, "profile": "x"}, None)] * 99)
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=5, timeout=20,
                            sleep=lambda s: None, monotonic=_clock(step=5.0),
                            on_fail=lambda: fails.append(1))
    assert outcome == "timeout"
    assert fails == [1]                      # stuck serve cleared once
    assert "not healthy" in notes[0] and "retry" in notes[0]


def test_watch_load_died_invokes_on_fail():
    notes, fails = [], []
    seq = _seq([({"running": False}, None)] * 2)
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0),
                            on_fail=lambda: fails.append(1))
    assert outcome == "process_died"
    assert fails == [1]


def test_watch_load_loaded_never_invokes_on_fail():
    good = {"running": True, "healthy": True, "profile": "x", "pid": 9, "port": 8080}
    seq = _seq([(good, None)])
    def boom():
        raise AssertionError("must not run on success")
    outcome = mm_client.watch_load(seq, "x", lambda t: None, interval=0, timeout=100,
                            sleep=lambda s: None, monotonic=_clock(step=0.0),
                            on_fail=boom)
    assert outcome == "loaded"


def test_watch_load_on_fail_crash_does_not_break_outcome():
    notes = []
    seq = _seq([({"running": True, "healthy": False, "profile": "x"}, None)] * 99)
    def boom():
        raise RuntimeError("boom")
    outcome = mm_client.watch_load(seq, "x", notes.append, interval=5, timeout=20,
                            sleep=lambda s: None, monotonic=_clock(step=5.0),
                            on_fail=boom)
    assert outcome == "timeout"
    assert notes


def test_watch_load_reports_the_reason_and_the_model_brought_back():
    """Model Manager restores the old model itself: don't call that "loaded", don't stop it."""
    notes, stops = [], []
    st = {"running": True, "healthy": True, "profile": "qwen35b", "pid": 2, "port": 8080,
          "failure": {"profile": "glimmer-q8", "reason": "Unknown option --x", "recovered": "qwen35b"}}
    outcome = mm_client.watch_load(_seq([(st, None)]), "glimmer", notes.append, interval=0, timeout=100,
                                   sleep=lambda s: None, on_fail=lambda: stops.append(1))
    assert outcome == "process_died" and not stops
    assert "glimmer-q8" in notes[0] and "Unknown option --x" in notes[0] and "qwen35b" in notes[0]


def test_launch_uses_the_saved_default_task():
    sent = []

    class Client:
        def profiles(self): return [{"name": "q"}], None
        def profile(self, n): return {"tasks": {"high": {}, "low": {}}, "default_task": "low"}, None
        def status(self): return {"running": False}, None
        def launch(self, p, task=None): sent.append((p, task)); return {"status": "launched", "pid": 1}, None

    mm_client.execute_command(Client(), "launch", "q")
    assert sent == [("q", "low")]
