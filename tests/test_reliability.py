"""Process safety, switch pre-checks, request guards and polling cost."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import threading
import time

import pytest
from fastapi.testclient import TestClient

import model_manager as mm
import model_manager_server as srv


@pytest.fixture()
def mgr(tmp_path):
    m = mm.ModelManager(config_dir=tmp_path / "cfg")
    m.save_profile(mm.ModelProfile(name="p", model="x/y:Q4", cuda_devices=["1"]))
    return m


@pytest.fixture()
def api(mgr, monkeypatch):
    monkeypatch.setattr(srv, "mm", mgr)
    with TestClient(srv.app) as c:
        yield c


@pytest.fixture()
def sleeper():
    p = subprocess.Popen(["sleep", "60"])
    yield p
    p.kill()
    p.wait()


# -- never signal a process that isn't ours ------------------------------------

def test_reused_pid_is_not_ours(mgr, sleeper):
    """After a reboot the PID file can name any program."""
    mgr._write_pid(sleeper.pid)
    assert not mgr.is_running() and mgr.stop() is False
    mgr._write_state({"pid": sleeper.pid, "start_ticks": 1})  # same pid, other start time
    mgr._write_pid(sleeper.pid)
    assert not mgr.is_running() and mgr.stop() is False
    assert sleeper.poll() is None


def test_recorded_process_is_ours(mgr, sleeper):
    mgr._write_state({"pid": sleeper.pid, "start_ticks": mm._start_ticks(sleeper.pid)})
    mgr._write_pid(sleeper.pid)
    assert mgr.is_running()


def test_dead_launch_is_not_running(mgr, tmp_path):
    p = subprocess.Popen(["true"])
    time.sleep(0.2)  # exited, not reaped: a zombie still answers signal 0
    mgr._write_state({"pid": p.pid, "start_ticks": mm._start_ticks(p.pid)})
    mgr._write_pid(p.pid)
    assert not mgr.is_running()
    p.wait()


# -- switch checks the target before stopping anything -------------------------

def test_switch_to_missing_engine_keeps_the_running_model(mgr, monkeypatch):
    mgr.save_profile(mm.ModelProfile(name="bad", model="x/y:Q4", bin_override="/nope/llama-server"))
    monkeypatch.setattr(mgr, "stop", lambda force=False: pytest.fail("stopped the running model"))
    with pytest.raises(FileNotFoundError, match="/nope/llama-server"):
        mgr.switch(profile_name="bad")


# -- the model outlives the dashboard ------------------------------------------

def test_model_runs_in_its_own_scope(mgr, monkeypatch, tmp_path):
    (tmp_path / "bus").touch()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(mm.shutil, "which", lambda n, *a, **k: f"/usr/bin/{n}")
    prefix = mm.ModelManager._orig_scope_prefix(mgr)
    assert prefix[1:3] == ["--user", "--scope"] and prefix[-1] == "--"
    (tmp_path / "bus").unlink()
    assert mm.ModelManager._orig_scope_prefix(mgr) == []  # no user systemd: launch plainly


# -- logs ----------------------------------------------------------------------

def test_each_log_is_named_after_its_own_model(mgr):
    env = dict(os.environ)
    for name in ("first", "second"):
        prof = mm.ModelProfile(name=name, model="m")
        mgr._spawn(prof, None, ["echo", f"hello from {name}"], env).wait(5)
        assert mgr.tail_log()["lines"] == [f"hello from {name}"]
    logs = {f.name.split("-", 3)[-1]: f.read_text().strip() for f in mgr.log_dir.glob("launch-*.log")}
    assert logs == {"first.log": "hello from first", "second.log": "hello from second"}


# -- one operation at a time, without freezing the page ------------------------

def test_slow_endpoints_run_off_the_event_loop():
    for path in ("/api/launch", "/api/switch", "/api/stop", "/api/profiles"):
        for r in srv.app.routes:
            if getattr(r, "path", "") == path:
                assert not inspect.iscoroutinefunction(r.endpoint), path


def test_simultaneous_launches_start_one_model(mgr, monkeypatch):
    started = []

    def popen(cmd, **kw):
        started.append(cmd)
        time.sleep(0.2)
        return type("P", (), {"pid": os.getpid()})()

    monkeypatch.setattr(mm.subprocess, "Popen", popen)
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: bool(started))
    ts = [threading.Thread(target=mgr.launch, kwargs={"profile_name": "p"}) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(started) == 1


def test_status_does_not_adopt_during_a_launch(mgr, monkeypatch):
    """A poll landing mid-launch used to be able to relabel our model "external"."""
    monkeypatch.setattr(mm.ModelManager, "_find_external_llama_server", lambda self: os.getpid())
    got = []
    with mm.op_lock(mgr.pid_file.parent) as held:
        assert held
        t = threading.Thread(target=lambda: got.append(mgr._adopt_external_if_present()))
        t.start()
        t.join(5)
    assert got == [False] and not mgr.pid_file.exists()


# -- settings editor -----------------------------------------------------------

def test_turning_a_flag_off_saves_and_launches_without_it(api, mgr):
    mgr.save_profile(mm.ModelProfile(name="b", model="x/y:Q4", params={"--no-mmproj": True, "--mlock": True}))
    r = api.post("/api/profiles/b/params", json={"updated": {"--no-mmproj": False, "--mlock": False}})
    assert r.status_code == 200, r.text
    p = mgr.load_profile("b")
    assert p.params["--no-mmproj"] is False
    cmd, _ = p.to_command("llama", "127.0.0.1", 8080)
    assert not [a for a in cmd if "mmproj" in a or "mlock" in a]


# -- who may call the API ------------------------------------------------------

@pytest.mark.parametrize("headers,ok", [
    ({}, True),                                                   # curl, scripts, WhatsApp plugin
    ({"Host": "localhost:8081", "Origin": "http://localhost:8081"}, True),
    ({"Host": "192.168.0.5:8081", "Origin": "http://192.168.0.5:8081"}, True),
    ({"Host": "localhost:8081", "Origin": "https://evil.example"}, False),
    ({"Host": "localhost:8081", "Origin": "null"}, False),
    ({"Host": "evil.example:8081", "Origin": "http://evil.example:8081"}, False),  # DNS rebinding
])
def test_other_websites_cannot_control_the_server(api, mgr, monkeypatch, headers, ok):
    calls = []
    monkeypatch.setattr(mgr, "stop", lambda force=False: calls.append(1) or True)
    r = api.post("/api/stop", headers=headers)
    assert (r.status_code == 200, bool(calls)) == (ok, ok)


def test_listens_on_this_machine_only_by_default(monkeypatch):
    monkeypatch.delenv("MODEL_MANAGER_HOST", raising=False)
    assert srv.resolve_host() == "127.0.0.1"
    monkeypatch.setenv("MODEL_MANAGER_HOST", "0.0.0.0")
    assert srv.resolve_host() == "0.0.0.0"


def test_create_profile_takes_flags_only_and_never_overwrites(api, mgr):
    evil = {"name": "e", "model": "x/y", "params": {"engine": "strata", "strata": {"script": "/usr/bin/python3"}}}
    assert api.post("/api/profiles", json=evil).status_code == 400
    assert api.post("/api/profiles", json={"name": "e", "model": "x/y", "params": {"bin": "/bin/sh"}}).status_code == 400
    assert "e" not in mgr.list_profiles()
    assert api.post("/api/profiles", json={"name": "p", "model": "other/z"}).status_code == 409
    assert mgr.load_profile("p").model == "x/y:Q4"
    assert api.post("/api/profiles", json={"name": "ok", "model": "x/y", "params": {"-c": "8192"}}).status_code == 200


# -- polling cost --------------------------------------------------------------

def test_one_dashboard_refresh_shares_gpu_readings(api, monkeypatch):
    calls = []

    def smi(cmd, **kw):
        calls.append(cmd)
        return b""

    monkeypatch.setattr(mm.subprocess, "check_output", smi)
    mm.gpu_shutdown_temps()
    api.get("/api/gpus")
    calls.clear()
    for _ in range(3):  # three tabs
        for path in ("/api/gpus", "/api/status"):
            api.get(path)
    assert len(calls) <= 2


# -- memory shown for the running model ----------------------------------------

def test_running_kv_is_checked_against_measured_memory(mgr, monkeypatch):
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: True)
    monkeypatch.setattr(mm, "profile_kv_gb", lambda model, params: 2.0)
    monkeypatch.setattr(mm, "profile_weights_gb", lambda model, params: 16.0)
    mgr._write_state({"pid": 1, "model": "x/y:Q4", "params": {"-c": "131072"}, "cuda_devices": ["0"]})
    monkeypatch.setattr(mgr, "gpu_memory", lambda: {"0": 19.6})
    kv = mgr.running_kv_allocation()
    assert (kv["kv_total_gb"], kv["kv_on_gpu_gb"], kv["kv_ram_gb"]) == (2.0, 2.0, 0.0)
    monkeypatch.setattr(mgr, "gpu_memory", lambda: {"0": 9.0})  # half the layers are on the CPU
    kv = mgr.running_kv_allocation()
    assert kv["kv_on_gpu_gb"] == pytest.approx(1.0) and kv["kv_ram_gb"] == pytest.approx(1.0)
