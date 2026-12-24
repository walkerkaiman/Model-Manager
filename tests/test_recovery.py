"""Why a model died, bringing the last working one back, saved defaults, fit check."""
from __future__ import annotations

import json
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

import launch_failures as lf
import model_manager as mm
import model_manager_server as srv

BREW = "/home/linuxbrew/.linuxbrew/bin/llama"


# -- plain-English reasons (from real logs) ------------------------------------

@pytest.mark.parametrize("lines,code,want", [
    (["error: invalid argument: --reasoning-effort"], 1, ["--reasoning-effort", BREW]),
    (["0.01.1 W common_fit_params: failed to fit params to free device memory: already set by user, abort",
      "0.23.767.257 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 16134.19 MiB on device 0: cudaMalloc failed: out of memory",
      "0.24.197.101 E srv  server_run_i: exiting due to model loading error"], 1, ["GPU 1", "15.8 GB", "memory"]),
    (["0.1 E llama_model_load: error loading model: unknown model architecture: 'qwen4exp'"], 1, ["qwen4exp", "too old"]),
    (["0.02.1 E llama_init_from_model: failed to initialize: dflash requires ctx_other (this warning is normal during memory fitting)",
      "0.03.1 E srv load_model: tensor blk.24 not found"], 1, ["tensor blk.24 not found"]),
    (["0.1 E common_chat_templates_init: error: parser: Parser Error: Expected %} (Got false)",
      "0.2 E srv init: init: chat template parsing error: std::exception",
      "0.3 I srv operator(): cleaning up before exit..."], 1, ["chat template", BREW]),
    (["loading"], -9, ["Killed", "memory"]),
    (["loading"], -11, ["SIGSEGV"]),
    ([], None, ["without an error message"]),
])
def test_reason(lines, code, want):
    text = lf.explain(lines, code, engine=BREW, cards=["1"])
    assert all(w in text for w in want), text


# -- a manager whose models are real processes we can kill ---------------------

@pytest.fixture()
def rig(tmp_path, monkeypatch):
    m = mm.ModelManager(config_dir=tmp_path / "cfg")
    for name in ("good", "bad", "other"):
        m.save_profile(mm.ModelProfile(name=name, model=f"x/{name}:Q4", cuda_devices=["0"]))
    m.procs, m.broken, m.vram = {}, set(), 10.0
    real = subprocess.Popen

    def popen(cmd, env=None, stdout=None, **kw):
        name = next(n for n in ("good", "bad", "other") if f"x/{n}:Q4" in cmd)
        script = "echo 'error: invalid argument: --nope'; exit 1" if name in m.broken else "exec sleep 60"
        m.procs[name] = real(["bash", "-c", script], stdout=stdout, start_new_session=True)
        return m.procs[name]

    alive = lambda: [p for p in m.procs.values() if p.poll() is None]  # noqa: E731
    monkeypatch.setattr(mm.subprocess, "Popen", popen)
    monkeypatch.setattr(mm.ModelManager, "_check_port_responds", lambda self, timeout=2.0: self.is_running())
    monkeypatch.setattr(mm, "_gpu_processes", lambda: [("0", p.pid, m.vram) for p in alive()])
    monkeypatch.setattr(mm, "_query_gpu_vram", lambda: [(0, 24.0 - m.vram * len(alive())), (1, 24.0)])
    monkeypatch.setattr(mm, "query_gpus", lambda: [{"index": 0}, {"index": 1}])
    monkeypatch.setattr(mm, "estimate_profile_vram", lambda p: 12.0)
    yield m
    for p in m.procs.values():
        p.kill()
        p.wait()


def _die(m, name, sig=9):
    m.procs[name].send_signal(sig)
    m.procs[name].wait()


def _exited(m, name):
    m.procs[name].wait(5)


def test_failed_switch_says_why_and_brings_the_old_model_back(rig):
    rig.launch(profile_name="good")
    rig.check()
    rig.broken.add("bad")
    rig.switch(profile_name="bad")
    _exited(rig, "bad")
    rig.check()
    st = rig.status()
    assert (st["running"], st["profile"]) == (True, "good")
    f = st["failure"]
    assert (f["profile"], f["phase"], f["recovered"]) == ("bad", "loading", "good")
    assert "--nope" in f["reason"]
    assert "--nope" in "".join(rig.tail_log_history(f["log"])["lines"])


def test_a_failed_load_that_tidies_up_is_still_a_failure(rig, monkeypatch):
    rig.broken.add("bad")
    rig.launch(profile_name="bad")
    _exited(rig, "bad")
    rig.log_file.write_text("0.1 E tensor missing\n0.2 I srv operator(): cleaning up before exit...\n")
    assert "tensor missing" in rig.status()["failure"]["reason"]


def test_a_status_poll_before_the_check_loses_nothing(rig):
    rig.launch(profile_name="good")
    rig.check()
    rig.broken.add("bad")
    rig.switch(profile_name="bad")
    _exited(rig, "bad")
    assert rig.status()["failure"]["profile"] == "bad"
    rig.check()
    assert rig.status()["profile"] == "good"


def test_failed_first_launch_reports_and_starts_nothing(rig):
    rig.broken.add("bad")
    rig.launch(profile_name="bad")
    _exited(rig, "bad")
    rig.check()
    st = rig.status()
    assert not st["running"] and st["failure"]["profile"] == "bad" and not st["failure"].get("recovered")


def test_crash_is_restarted_once_not_forever(rig):
    rig.launch(profile_name="good")
    rig.check()
    _die(rig, "good")
    rig.check()
    st = rig.status()
    assert st["running"] and st["failure"]["phase"] == "running" and st["failure"]["recovered"] == "good"
    rig.check()  # healthy again
    _die(rig, "good")
    rig.check()
    rig.check()
    assert not rig.status()["running"]


def test_a_model_restored_after_anothers_failure_keeps_its_own_restart(rig):
    rig.launch(profile_name="good")
    rig.check()
    rig.broken.add("bad")
    rig.switch(profile_name="bad")
    _exited(rig, "bad")
    rig.check()  # good is back, through no fault of its own
    rig.check()
    _die(rig, "good")
    rig.check()
    assert rig.status()["running"]


def test_exit_code_of_a_slowly_dying_model_is_waited_for(rig):
    """A killed engine is a zombie for a moment while its threads free GPU memory."""
    rig.launch(profile_name="good")
    rig.check()
    proc = rig.procs["good"]
    real_wait = proc.wait
    proc.poll = lambda: None
    proc.wait = lambda timeout=None: real_wait(timeout)
    proc.send_signal(9)
    time.sleep(0.2)
    rig._bury()
    del proc.poll, proc.wait
    assert "Killed" in rig.failure()["reason"]


def test_model_that_cannot_be_brought_back_stops_there(rig):
    rig.launch(profile_name="good")
    rig.check()
    rig.broken |= {"bad", "good"}
    rig.switch(profile_name="bad")
    _exited(rig, "bad")
    rig.check()
    _exited(rig, "good")
    for _ in range(3):
        rig.check()
    assert not rig.status()["running"] and rig.status()["failure"]["profile"] == "good"


@pytest.mark.parametrize("stop", [lambda m: m.stop(), lambda m: _die(m, "good", 15)])
def test_deliberate_stops_stay_stopped(rig, stop):
    rig.launch(profile_name="good")
    rig.check()
    stop(rig)
    rig.check()
    rig.check()
    assert not rig.status()["running"]


def test_stop_cancels_a_pending_bring_back(rig):
    rig.launch(profile_name="good")
    rig.check()
    _die(rig, "good")
    rig.status()
    rig.stop()
    rig.check()
    assert not rig.status()["running"] and rig.status()["failure"] is None


def test_reboot_is_not_a_crash(rig, monkeypatch):
    rig.launch(profile_name="good")
    rig.check()
    _die(rig, "good")
    monkeypatch.setattr(mm, "_boot_id", lambda: "another boot")
    rig.check()
    assert not rig.status()["running"] and rig.status()["failure"] is None


def test_auto_recover_can_be_switched_off(rig):
    rig._config["auto_recover"] = False
    rig.launch(profile_name="good")
    rig.check()
    _die(rig, "good")
    rig.check()
    assert not rig.status()["running"] and rig.status()["failure"]["profile"] == "good"


def test_next_launch_or_dismiss_clears_the_message(rig):
    rig.broken.add("bad")
    for clear in (lambda: rig.launch(profile_name="other"), rig.dismiss_failure):
        rig.stop()
        rig.launch(profile_name="bad")
        _exited(rig, "bad")
        assert rig.status()["failure"]
        clear()
        assert rig.status()["failure"] is None


@pytest.mark.parametrize("end", [lambda m: m.stop(), lambda m: (_die(m, "good"), m.check())])
def test_leftover_processes_are_gone_before_anything_else_starts(rig, monkeypatch, end):
    """Strata's engine frees GPU memory after its front end is gone; the next model
    measures free memory when it starts."""
    order = []
    monkeypatch.setattr(mm.ModelManager, "_scope_prefix", lambda self: ["--unit=model-x"])
    monkeypatch.setattr(mm.subprocess, "run", lambda cmd, **kw: order.append(cmd))
    popen = mm.subprocess.Popen
    monkeypatch.setattr(mm.subprocess, "Popen", lambda cmd, **kw: (order.append("start"), popen(cmd, **kw))[1])
    rig.launch(profile_name="good")
    rig.check()
    order.clear()
    end(rig)
    assert order[0] == ["systemctl", "--user", "stop", "model-x.scope"]


# -- fit check uses what the model really used last time -----------------------

def test_measured_memory_replaces_the_estimate(rig):
    p = rig.load_profile("good")
    assert rig.vram_needed(p) == (12.0, False)
    rig.vram = 11.0
    rig.launch(profile_name="good")
    rig.check()
    rig.check()
    need, measured = rig.vram_needed(p)
    assert measured and need == pytest.approx(11.0, rel=0.05)
    p.params["--temp"] = "0.2"
    assert rig.vram_needed(p)[1]  # sampling doesn't change memory
    p.params["-c"] = "262144"
    assert rig.vram_needed(p) == (12.0, False)  # context does


def test_partly_offloaded_run_is_not_a_measurement(rig):
    rig.vram = 5.0  # well below weights + KV: llama.cpp left layers in RAM
    rig.launch(profile_name="good")
    rig.check()
    rig.check()
    assert rig.vram_needed(rig.load_profile("good")) == (12.0, False)


def test_fit(rig, monkeypatch):
    monkeypatch.setattr(mm, "_query_gpu_vram", lambda: [(0, 5.0), (1, 24.0)])
    f = rig.fit(profile_name="good")
    assert (f["fits"], f["blocked"], f["need_gb"], f["gpus"]) == (False, False, 12.0, ["0"])
    assert rig.fit(profile_name="good", cuda_devices="1")["fits"] is True
    rig.launch(profile_name="good")  # a warning, not a refusal: nothing of ours is in the way
    assert rig.fit(profile_name="other")["fits"] is True  # 10 GB comes back when it replaces "good"


# -- saved defaults ------------------------------------------------------------

YAML = """# keep me
model: x/y:Q4
cuda_devices:
- '0'
# about the tasks
tasks:
  high:
    --temp: '1.0'  # hot
  low:
    --temp: '0.3'
-c: '4096'
"""


@pytest.fixture()
def tasky(rig):
    (rig.profiles_dir / "t.yaml").write_text(YAML)
    return rig


def test_save_defaults_touches_only_its_lines(tasky):
    f = tasky.profiles_dir / "t.yaml"
    tasky.save_defaults("t", task="low", cuda_devices="1")
    p = tasky.load_profile("t")
    assert (p.default_task, p.cuda_devices, p.params) == ("low", ["1"], {"-c": "4096"})
    assert p.task_params(None)["--temp"] == "0.3"
    kept = [ln for ln in YAML.splitlines() if ln not in ("cuda_devices:", "- '0'")]
    assert [ln for ln in f.read_text().splitlines() if ln in kept] == kept
    tasky.save_defaults("t", task="high", cuda_devices="0,1")
    p = tasky.load_profile("t")
    assert (p.default_task, p.cuda_devices) == ("high", ["0", "1"])
    tasky.save_defaults("t", task="", cuda_devices="")
    p = tasky.load_profile("t")
    assert (p.default_task, p.cuda_devices) == (None, None)
    with pytest.raises(ValueError):
        tasky.save_defaults("t", task="nope", cuda_devices="")
    with pytest.raises(ValueError):
        tasky.save_defaults("t", task="low", cuda_devices="7")


def test_default_survives_a_full_save(tasky):
    tasky.save_defaults("t", task="low", cuda_devices="0")
    tasky.save_profile(tasky.load_profile("t"))
    assert tasky.load_profile("t").default_task == "low"


def test_api(tasky, monkeypatch):
    monkeypatch.setattr(srv, "mm", tasky)
    with TestClient(srv.app) as c:
        assert c.post("/api/profiles/t/defaults", json={"task": "low", "cuda_devices": "1"}).status_code == 200
        assert c.post("/api/profiles/t/defaults", json={"task": "x", "cuda_devices": ""}).status_code == 400
        assert c.get("/api/profiles/t").json()["default_task"] == "low"
        row = next(p for p in c.get("/api/profiles").json()["profiles"] if p["name"] == "t")
        assert row["default_task"] == "low"
        r = c.get("/api/fit", params={"profile": "good"}).json()
        assert r["fits"] is True and r["measured"] is False
        assert c.get("/api/fit", params={"profile": "missing"}).status_code == 404
        tasky.broken.add("bad")
        c.post("/api/launch", json={"profile": "bad"})
        _exited(tasky, "bad")
        assert "--nope" in c.get("/api/status").json()["failure"]["reason"]
        assert c.post("/api/failure/dismiss").status_code == 200
        assert c.get("/api/status").json()["failure"] is None


def test_default_task_is_recorded_for_the_running_model(tasky, monkeypatch):
    real = tasky.procs
    monkeypatch.setattr(mm.subprocess, "Popen", lambda cmd, **kw: real.setdefault("t", subprocess_sleep()))
    tasky.save_defaults("t", task="low", cuda_devices="0")
    tasky.launch(profile_name="t")
    assert tasky.status()["task"] == "low"


_Popen = subprocess.Popen


def subprocess_sleep():
    return _Popen(["sleep", "60"], start_new_session=True)
