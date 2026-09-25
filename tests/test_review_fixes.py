"""Regression tests for the 2026-09-24 code-review fixes.

1. Adoption reads the adopted process's CUDA_VISIBLE_DEVICES (was: assumed every
   GPU -> dashboard showed a GPU0-only server pinned to both cards).
2. Adoption persists long-form flags as typed (was: every '--' key dropped, so
   '--ctx-size 262144' was recorded as the 8192 default).
3. Profile names are validated (was: '../../x' wrote outside config/profiles).
4. restart() carries the task (was: launch() without a task -> ValueError on
   every tasks-profile after the old server was already force-killed).
5. launch() reads ctx from -c/--ctx-size (was: --ctx-size or --n-gpu-layers)
   and never auto-pins --tensor-split (disables llama's memory fitter).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


# -- adoption helpers (same /proc shape as test_external_adoption) ------------

@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    m = mm.ModelManager()
    monkeypatch.setattr(m, "pid_file", tmp_path / ".llama-server-pid")
    monkeypatch.setattr(m, "state_file", tmp_path / ".llama-server-state.json")
    monkeypatch.setattr(type(m), "port", property(lambda self: 18975))
    orig = getattr(mm.ModelManager, "_orig_find_external_llama_server")
    m._find_external_llama_server = orig.__get__(m, type(m))
    # Two fake cards so "assume all GPUs" is distinguishable from the env pin.
    monkeypatch.setattr(mm, "query_gpus", lambda: [
        {"index": 0, "free_gb": 20.0, "total_gb": 24.0},
        {"index": 1, "free_gb": 20.0, "total_gb": 24.0},
    ])
    return m


def _fake_server(port, extra_args=(), env_extra=None):
    sleep_path = os.path.join(tempfile.gettempdir(), f"_fake_llama_rf_{os.getpid()}.py")
    with open(sleep_path, "w") as f:
        f.write("import time\ntime.sleep(3600)\n")
    argv = ["llama-server", sleep_path, "--host", "127.0.0.1", "--port", str(port),
            *extra_args, "-hf", "bartowski/Ornith-1.5-35B-A3B-GGUF:IQ4_XS"]
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(env_extra or {})
    proc = subprocess.Popen(argv, executable=sys.executable, env=env,
                            start_new_session=True, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            with open(f"/proc/{proc.pid}/cmdline", "rb") as f:
                if b"llama-server" in f.read().split(b"\0")[0]:
                    return proc
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError("fake server never presented llama-server argv")


def _kill(proc):
    try:
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        pass


def test_adoption_uses_process_cuda_visible_devices(sandbox):
    ext = _fake_server(18975, env_extra={"CUDA_VISIBLE_DEVICES": "0"})
    try:
        assert sandbox._adopt_external_if_present() is True
        state = json.loads(sandbox.state_file.read_text())
        assert state["cuda_devices"] == ["0"], state["cuda_devices"]
        kv = sandbox.running_kv_allocation()
        assert kv["pinned_gpus"] == ["0"]
        assert set(kv["per_gpu_gb"]) == {"0"}
    finally:
        _kill(ext)


def test_adoption_without_env_pin_still_falls_back_to_visible_gpus(sandbox):
    ext = _fake_server(18975)
    try:
        assert sandbox._adopt_external_if_present() is True
        state = json.loads(sandbox.state_file.read_text())
        assert state["cuda_devices"] == ["0", "1"]
    finally:
        _kill(ext)


def test_adoption_keeps_long_form_flags(sandbox):
    ext = _fake_server(18975, extra_args=("--ctx-size", "262144", "--temp", "0.6"))
    try:
        assert sandbox._adopt_external_if_present() is True
        params = json.loads(sandbox.state_file.read_text())["params"]
        assert params.get("--ctx-size") == "262144", params
        assert params.get("--temp") == "0.6", params
        assert sandbox.running_kv_allocation()["ctx_size"] == 262144
    finally:
        _kill(ext)


# -- profile name validation --------------------------------------------------

@pytest.mark.parametrize("bad", ["../../escaped", "../x", "a/b", "", ".hidden", "x\\y", "..", "a b"])
def test_profile_names_rejected(tmp_path, bad):
    m = mm.ModelManager(config_dir=tmp_path)
    p = mm.ModelProfile(name=bad, model="x/y:Q4")
    with pytest.raises(ValueError):
        m.save_profile(p)
    with pytest.raises(ValueError):
        m.load_profile(bad)
    with pytest.raises(ValueError):
        m.delete_profile(bad)
    assert not any(tmp_path.parent.glob("escaped.yaml"))


def test_valid_profile_names_roundtrip(tmp_path):
    m = mm.ModelManager(config_dir=tmp_path)
    for name in ("ornith-1.5-35b-a3b", "qwen3.8-27b-swift", "A_b.c-1"):
        m.save_profile(mm.ModelProfile(name=name, model="x/y:Q4"))
        assert m.load_profile(name).model == "x/y:Q4"
        m.delete_profile(name)


def test_api_rejects_traversal_profile_name(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import model_manager_server as srv
    monkeypatch.setattr(srv.mm, "profiles_dir", tmp_path / "profiles")
    client = TestClient(srv.app)
    r = client.post("/api/profiles", json={"name": "../../escaped", "model": "x/y:Q4"})
    assert r.status_code == 400, r.text
    assert not (tmp_path / "escaped.yaml").exists()
    assert client.delete("/api/profiles/..%2F..%2Fescaped").status_code in (400, 404)


# -- restart carries task -----------------------------------------------------

def _isolated(tmp_path, monkeypatch):
    obj = mm.ModelManager()
    monkeypatch.setattr(obj, "pid_file", tmp_path / "pid")
    monkeypatch.setattr(obj, "state_file", tmp_path / "state.json")
    monkeypatch.setattr(obj, "log_file", tmp_path / "server.log")
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: 11.0)

    class FakeProc:
        pid = 4242
    monkeypatch.setattr(mm.subprocess, "Popen", lambda *a, **kw: FakeProc())
    return obj


def _tasks_profile(self, name):
    return mm.ModelProfile(name=name, model="x/y:Q4", cuda_devices=["0"],
                           params={"--temp": "1.0"},
                           tasks={"coding": {"--temp": "0.7"}, "philosophy": {"--temp": "1.0"}})


def test_restart_reuses_running_profile_and_task(tmp_path, monkeypatch):
    obj = _isolated(tmp_path, monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", _tasks_profile)
    monkeypatch.setattr(mm.ModelManager, "stop", lambda self, force=False: True)
    monkeypatch.setattr(mm.time, "sleep", lambda s: None)
    obj._write_state({"pid": 1, "profile": "p", "task": "philosophy", "model": "x/y:Q4"})
    proc = obj.restart()
    assert proc is not None
    state = json.loads(obj.state_file.read_text())
    assert state["profile"] == "p" and state["task"] == "philosophy"


def test_restart_accepts_explicit_task(tmp_path, monkeypatch):
    obj = _isolated(tmp_path, monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", _tasks_profile)
    monkeypatch.setattr(mm.ModelManager, "stop", lambda self, force=False: True)
    monkeypatch.setattr(mm.time, "sleep", lambda s: None)
    obj.restart(profile_name="p", task="coding")
    assert json.loads(obj.state_file.read_text())["task"] == "coding"


def test_restart_validates_task_before_killing_server(tmp_path, monkeypatch):
    """A bad task must fail BEFORE stop(): never leave :8080 down on a typo."""
    obj = _isolated(tmp_path, monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", _tasks_profile)
    stopped = []
    monkeypatch.setattr(mm.ModelManager, "stop", lambda self, force=False: stopped.append(1) or True)
    with pytest.raises(ValueError):
        obj.restart(profile_name="p", task="nope")
    assert not stopped


# -- launch: ctx lookup + no auto tensor-split --------------------------------

def test_launch_reads_ctx_from_short_flag(tmp_path, monkeypatch):
    obj = _isolated(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: seen.append(ctx_size) or 11.0)
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0"], None))
    obj.launch(model="x/y:Q4", extra_params={"-c": "65536", "--n-gpu-layers": "auto"})
    assert seen == [65536]


def test_launch_non_numeric_ctx_falls_back(tmp_path, monkeypatch):
    obj = _isolated(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: seen.append(ctx_size) or 11.0)
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0"], None))
    obj.launch(model="x/y:Q4", extra_params={"--n-gpu-layers": "auto"})
    assert seen == [8192]


def test_launch_auto_dual_does_not_pin_tensor_split(tmp_path, monkeypatch):
    obj = _isolated(tmp_path, monkeypatch)
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0", "1"], "1,1"))
    cmds = []
    orig = mm.ModelProfile.to_command

    def cap(self, *a, **k):
        cmd, env = orig(self, *a, **k)
        cmds.append((cmd, env))
        return cmd, env
    monkeypatch.setattr(mm.ModelProfile, "to_command", cap)
    obj.launch(model="x/y:Q4")
    cmd, env = cmds[0]
    assert "--tensor-split" not in cmd and "-ts" not in cmd, cmd
    assert env.get("CUDA_VISIBLE_DEVICES") == "0,1"
