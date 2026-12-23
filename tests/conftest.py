"""Shared fixtures for Model Manager backend tests.

Adoption isolation: `launch()` now probes /proc for a real llama-server
holding our port (external-adoption feature). A dev box with a live server
would therefore leak machine state into launch-path tests, so every test
gets `_find_external_llama_server` pinned to "none found" by default.

The ORIGINAL implementation is preserved on the class under
`_orig_find_external_llama_server` so adoption-specific tests can opt back
in per-instance (see the `sandbox` fixture in test_external_adoption.py).
"""

import os
import sys

import pytest

# Startup prefetch isolation: model_manager_server's startup hook downloads every
# UNCACHED profile model (real HF traffic, GBs). Any TestClient(app) boot would
# kick it off — the suite hung on a live 18 GB pull the first time a shipped
# profile wasn't in the local cache. Set before any test imports the server.
os.environ.setdefault("MODEL_MANAGER_NO_PREFETCH", "1")
os.environ.setdefault("MODEL_MANAGER_NO_MONITOR", "1")  # tests call check() themselves
# TestClient sends "Host: testserver"; the server only answers to known names.
os.environ.setdefault("MODEL_MANAGER_ALLOWED_HOSTS", "testserver")
# Hosted Mesh Studio mounts at server import: keep its session store off the
# live runs/studio folder (its restart-recovery would touch real sessions).
import tempfile  # noqa: E402
os.environ.setdefault("SCULPT_STUDIO_ROOT", tempfile.mkdtemp(prefix="mm-sculpt-test-"))


@pytest.fixture(autouse=True)
def _isolate_runtime_files(tmp_path, monkeypatch):
    """Never let a test touch the LIVE .llama-server-{pid,state.json,log}.

    Launch-path tests used to write pid 99999 / profile 'test-single' into the
    real state file, making the running dashboard mis-report the live server.
    Redirect the module constants (read by every new ModelManager) AND the
    already-built server singleton, if the server module has been imported.
    """
    import model_manager as mm_mod
    rt = tmp_path / "_runtime"
    rt.mkdir()
    monkeypatch.setattr(mm_mod, "LOG_DIR", rt / "logs")
    mm_mod._smi_cache.clear()  # GPU readings are shared for 2 s; not between tests
    paths = {"log_dir": rt / "logs",
             "pid_file": rt / ".llama-server-pid",
             "state_file": rt / ".llama-server-state.json",
             "log_file": rt / ".llama-server.log"}
    monkeypatch.setattr(mm_mod, "PID_FILE", paths["pid_file"])
    monkeypatch.setattr(mm_mod, "STATE_FILE", paths["state_file"])
    monkeypatch.setattr(mm_mod, "LOG_FILE", paths["log_file"])
    srv = sys.modules.get("model_manager_server")
    if srv is not None:
        for attr, p in paths.items():
            monkeypatch.setattr(srv.mm, attr, p)
    yield


@pytest.fixture(autouse=True)
def _no_external_servers(monkeypatch):
    from model_manager import ModelManager

    # Preserve the real implementation once, before stubbing it out.
    if "_orig_find_external_llama_server" not in ModelManager.__dict__:
        setattr(
            ModelManager,
            "_orig_find_external_llama_server",
            ModelManager.__dict__["_find_external_llama_server"],
        )

    def _none(self):
        return None

    monkeypatch.setattr(ModelManager, "_find_external_llama_server", _none)
    yield


@pytest.fixture(autouse=True)
def _no_systemd_scopes(monkeypatch):
    """Launch tests spawn plain children, not units in the user's systemd."""
    from model_manager import ModelManager

    if "_orig_scope_prefix" not in ModelManager.__dict__:
        setattr(ModelManager, "_orig_scope_prefix", ModelManager.__dict__["_scope_prefix"])
    monkeypatch.setattr(ModelManager, "_scope_prefix", lambda self: [])
    yield


@pytest.fixture(autouse=True)
def _no_port_probes(monkeypatch):
    """Keep stop()/launch() port-quiescence hermetic.

    stop() now waits for the serve port to rebind and launch() refuses while
    it's bound — on a dev box with a live model serving :8080 that machine
    state would leak into every launch/stop test (same reasoning as the
    external-server stub above). Port-quiescence tests opt the real probe
    back in per-instance (see tests/test_stop_quiescence.py).
    """
    from model_manager import ModelManager

    if "_orig_port_is_free" not in ModelManager.__dict__:
        setattr(
            ModelManager,
            "_orig_port_is_free",
            ModelManager.__dict__["_port_is_free"],
        )

    def _free(self):
        return True

    monkeypatch.setattr(ModelManager, "_port_is_free", _free)
    yield
