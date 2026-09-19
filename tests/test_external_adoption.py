"""Tests for external (out-of-band) llama-server adoption.

Regression background: a llama-server launched outside Model Manager (manual
shell script, another terminal) can occupy the configured port and VRAM while
the PID file points at a dead launch attempt. The dashboard then reports
"stopped" with kv_cache_gb = 0 on every GPU card even though a model is
clearly running. Adoption must:

  * detect an external llama-server bound to OUR port (never another's)
  * rebuild the launch snapshot from its cmdline so KV allocation is derived
  * surface as running in status() with accurate pid/model/kv
  * refuse double-launch while the external server holds the port
  * leave a genuinely stopped state untouched (no false adoption)

External servers are simulated with `bash -c 'exec -a llama-server ...'`
subprocesses, which present argv[0] == "llama-server" in /proc — exactly the
shape of a real manual launch.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm


# -- fixtures ------------------------------------------------------------------

@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Point ModelManager's pid/state files at a temp dir; give it a port.

    Returns the manager with its state paths redirected so tests never touch
    (or corrupt) the live .llama-server-pid / .llama-server-state.json.

    Also RE-ENABLES real external detection: the autouse conftest fixture pins
    _find_external_llama_server to "none found" for isolation from dev boxes;
    these tests need the actual implementation, so an instance-level patch is
    applied here (instance attributes take precedence over the class stub).
    """
    m = mm.ModelManager()
    monkeypatch.setattr(m, "pid_file", tmp_path / ".llama-server-pid")
    monkeypatch.setattr(m, "state_file", tmp_path / ".llama-server-state.json")
    # Pick a port nothing else is likely to use; fake processes bind it in argv.
    monkeypatch.setattr(
        type(m), "port", property(lambda self: 18973)
    )
    # Re-enable REAL external detection for this instance: the autouse conftest
    # stub pins _find_external_llama_server to "none found"; an instance-level
    # binding of the preserved original takes precedence over the class stub.
    orig = getattr(mm.ModelManager, "_orig_find_external_llama_server", None)
    assert orig is not None, (
        "conftest must preserve _orig_find_external_llama_server before stubbing"
    )
    m._find_external_llama_server = orig.__get__(m, type(m))
    return m


def start_fake_server(port: int, extra_args=(), model="-hf", model_id="bartowski/Qwen3.8-27B-GGUF:Q5_K_L") -> subprocess.Popen:
    """Spawn a long-lived process whose /proc cmdline is EXACTLY the shape of a
    manually launched llama-server (argv[0]=binary name, then flags).

    The real binary is python running a sleep script; argv[1] must be that
    file's path (python refuses to treat it as an option), and `executable`
    overrides what /proc/cmdline shows as argv[0]. Detection only needs the
    binary name + our --port flag, so the extra script token is harmless.
    """
    import tempfile
    sleep_path = os.path.join(tempfile.gettempdir(), f"_fake_llama_sleep_{os.getpid()}.py")
    with open(sleep_path, "w") as f:
        f.write("import time\ntime.sleep(3600)\n")
    argv = ["llama-server", sleep_path, "--host", "127.0.0.1", "--port", str(port)] + list(extra_args)
    if model is not None and model_id != "":   # opt-out: some tests need an ID-less cmdline (live /v1/models must fill it in)
        argv += [model, model_id]
    proc = subprocess.Popen(
        argv,
        executable=sys.executable,  # /proc shows argv[0]='llama-server', real binary is python
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    proc._fake_sleep_script = sleep_path  # cleanup in kill()
    # Give the process table a moment; verify argv landed as expected.
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            with open(f"/proc/{proc.pid}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            if args and "llama-server" in os.path.basename(args[0]):
                return proc
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"fake server {proc.pid} never presented llama-server argv")


def kill(proc: subprocess.Popen) -> None:
    try:
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        pass


# -- adoption core -------------------------------------------------------------

def test_adopts_external_server_on_own_port(sandbox):
    ext = start_fake_server(18973)
    try:
        assert sandbox._adopt_external_if_present() is True
        assert sandbox.is_running() is True
        assert sandbox._read_pid() == ext.pid

        state = json.loads((sandbox.state_file).read_text())
        assert state["pid"] == ext.pid
        assert state["model"] == "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"
    finally:
        kill(ext)


def test_adoption_parses_short_flags_to_canonical(sandbox):
    """A manually launched server uses short flags (-c 262144); the snapshot must
    keep them readable by running_kv_allocation (which reads -c/--ctx-size)."""
    ext = start_fake_server(18973, extra_args=("-c", "262144"))
    try:
        assert sandbox._adopt_external_if_present() is True
        state = json.loads((sandbox.state_file).read_text())
        params = state["params"]
        assert params.get("-c") == "262144" or params.get("--ctx-size") == "262144", (
            f"expected -c/--ctx-size in persisted params, got: {params}"
        )
    finally:
        kill(ext)


def test_does_not_adopt_server_on_other_port(sandbox):
    ext = start_fake_server(18974)  # NOT our port
    try:
        assert sandbox._find_external_llama_server() is None
        assert sandbox._adopt_external_if_present() is False
    finally:
        kill(ext)


def test_no_external_and_stale_pid_yields_clean_stop(sandbox):
    """Stale pidfile (dead PID), no live external server → nothing running."""
    # Simulate the real-world stale state: dead pid in file, stale snapshot.
    sandbox._write_pid(999_999)  # almost certainly not alive
    sandbox.state_file.write_text(json.dumps({"pid": 999_999, "model": "x", "params": {}}))

    assert sandbox._adopt_external_if_present() is False
    assert sandbox.is_running() is False


def test_status_reports_external_as_running_with_kv(sandbox):
    ext = start_fake_server(18973, extra_args=("-c", "262144"))
    try:
        st = sandbox.status()  # status() must trigger adoption itself
        assert st["running"] is True
        assert st["pid"] == ext.pid
        kv = sandbox.running_kv_allocation()
        assert kv is not None, "KV allocation must be derived from adopted snapshot"
        assert kv["model"] == "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"
        assert kv["ctx_size"] == 262144
        assert kv["kv_total_gb"] > 0, "27B @ 262144 ctx must estimate a nonzero KV cache"
        assert isinstance(kv.get("per_gpu_gb"), dict) and len(kv["per_gpu_gb"]) >= 1
    finally:
        kill(ext)


def test_launch_refuses_while_external_holds_port(sandbox):
    ext = start_fake_server(18973, extra_args=("-c", "65536"))
    try:
        # launch() must see the adopted server as running and NOT spawn a second one.
        proc = sandbox.launch(profile_name=None, model="bartowski/Qwen3.8-27B-GGUF:Q5_K_L")
        assert proc is None, "launch must no-op while an external server holds the port"
        # And we're now tracking THAT server (ours or adopted — same thing here).
        assert sandbox.is_running() is True
    finally:
        kill(ext)


def test_repeated_adoption_is_idempotent(sandbox):
    ext = start_fake_server(18973)
    try:
        assert sandbox._adopt_external_if_present() is True
        # Second call: managed pid now points at the live external server, so
        # it must be a no-op (no re-write loop, returns False).
        assert sandbox._adopt_external_if_present() is False
        assert sandbox._read_pid() == ext.pid
    finally:
        kill(ext)


def test_gpu_endpoint_shape_includes_kv(sandbox):
    """The server-side /api/gpus contract: every GPU dict carries kv_cache_gb,
    and with a running external model the adopted per-GPU slice is non-trivial
    (>=0, float) — this is exactly what the dashboard renders on the cards."""
    ext = start_fake_server(18973, extra_args=("-c", "65536"))
    try:
        kv = sandbox.running_kv_allocation()  # status-level adoption path
        assert kv is not None
        per_gpu = kv.get("per_gpu_gb") or {}
        for idx in ("0", "1"):
            assert isinstance(per_gpu.get(idx), (int, float)), f"gpu {idx} missing numeric kv slice: {per_gpu}"
    finally:
        kill(ext)




# -- model-id fallback to the live server ---------------------------------------
#
# An externally launched llama-server is adopted from its cmdline; a manual launch
# that omits -hf gives us no way to know what's running. The LIVE server knows, via
# /v1/models — status() must fall back to it when there's nothing in the snapshot and
# persist whatever ID resolves so subsequent polls (and page refreshes) keep showing it.



def _live_models_handler(model_id):
    """Tiny local endpoint answering /v1/models with a fixed ID (and bare-OK for health)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 — send_response MUST come before send_header; stdlib buffers headers until end_headers, and -w writes into _headers_buffer which only exists after start-response sent its head line (previously any headered path → ConnectionError/BadStatusLine)
            if urlparse(self.path).path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": model_id, "object": "model"}]}).encode()
                content_type = "application/json"
            else:  # /health and friends — liveness probes only
                body = b""
                content_type = None
            self.send_response(200)
            if content_type:   # must come AFTER send_response (its status line sets _headers_buffer) and BEFORE end_headers flushes the block
                self.send_header("Content-Type", content_type)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def log_message(self, format=None, *args):  # noqa: A002 - stdlib signature; silence request logs in tests
            pass

    return Handler


def _sandbox_on_port(tmp_path, monkeypatch, port):
    """Adoption-sandbox manager whose own port is ``port`` — same shape as the real server."""
    class M(mm.ModelManager):  # noqa: N801 - test-local type
        port = property(lambda self: port)

    m = M()
    monkeypatch.setattr(m, "pid_file", tmp_path / ".llama-server-pid")
    monkeypatch.setattr(m, "state_file", tmp_path / ".llama-server-state.json")
    orig = getattr(mm.ModelManager, "_orig_find_external_llama_server", None)
    assert orig is not None
    m._find_external_llama_server = orig.__get__(m, type(m))
    return m


def test_status_resolves_model_from_live_v1_models(tmp_path, monkeypatch):
    """When adoption gives us no model ID (no -hf on cmdline), status() must ask the live server and surface it."""

    port = 18976
    expected = "ukisai/Swift-Qwen3.8-27B-GGUF:Q8_0"
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _live_models_handler(expected))

    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()   # required: BaseServer.shutdown() deadlocks if serve_forever never ran (documented in socketserver.BaseServer.shutdown)
    try:
        ext = start_fake_server(port, model=None, model_id="")  # argv deliberately carries no model flags at all — the live endpoint must tell us
        m = _sandbox_on_port(tmp_path, monkeypatch, port)
        st = m.status()
        assert st["running"] is True
        # Live self-ID wins over an ID-less snapshot — persistent display name.
        assert st.get("model") == expected

        # ...and the resolved ID sticks in the state file for later polls / page refreshes.
        persisted = json.loads(m.state_file.read_text()) if m.state_file.exists() else None
        assert persisted is not None and persisted.get("model") == expected,             f"resolved model id must be persisted to state; got: {persisted}"
    finally:
        kill(ext)
        httpd.shutdown()


def test_status_keeps_cmdline_model_over_v1_models(tmp_path, monkeypatch):
    """When the snapshot already knows the model (adopted -hf or managed launch), status must not re-query."""

    port = 18977
    cmdline_id = "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"   # what argv says — trusted source of truth here
    live_lies_id = "other-org/Some-Fake-Model-Q4.gguf"

    httpd = ThreadingHTTPServer(("127.0.0.1", port), _live_models_handler(live_lies_id))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()   # required: BaseServer.shutdown() deadlocks if serve_forever never ran (documented in socketserver.BaseServer.shutdown)
    try:
        ext = start_fake_server(port, model="-hf", model_id=cmdline_id)  # cmdline carries -hf
    except Exception:
        httpd.shutdown()
        raise
    try:
        m = _sandbox_on_port(tmp_path, monkeypatch, port)
        st = m.status()
        assert st["running"] is True
        assert st.get("model") == cmdline_id  # cmdline beats the (lying) live endpoint — don't clobber a known ID

    finally:
        kill(ext)
        httpd.shutdown()
