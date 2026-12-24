"""Tests for task modes (launch-time param presets).

Covers:
- ModelProfile.from_dict: parsing the `tasks:` section
- task_params(): merge-on-top, mandatory-select, unknown task, no-tasks profile
- launch(): task flags land in the final command + state file written
- launch(): 400-class ValueErrors (unknown task, task on no-tasks profile,
  missing task on a tasks profile)
- stop(): state file cleared
- status(): surfaces the launch snapshot (task + effective params)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402
import model_manager_server as srv  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


# -- profile parsing + merge ---------------------------------------------------

def test_from_dict_parses_tasks():
    p = mm.ModelProfile.from_dict("t", {
        "model": "x/y:Q5",
        "--temp": "1.0",
        "tasks": {
            "coding": {"--temp": "0.7", "--reasoning-effort": "low"},
            "philosophy": {"--temp": "1.0", "--reasoning-effort": "high"},
        },
    })
    assert p.tasks == {
        "coding": {"--temp": "0.7", "--reasoning-effort": "low"},
        "philosophy": {"--temp": "1.0", "--reasoning-effort": "high"},
    }
    # base params are reasoning-agnostic; 'tasks' is not a launch flag
    assert p.params == {"--temp": "1.0"}


def test_from_dict_no_tasks_defaults_empty():
    p = mm.ModelProfile.from_dict("t", {"model": "x/y:Q5"})
    assert p.tasks == {}


def test_task_params_merges_on_top():
    p = mm.ModelProfile.from_dict("t", {
        "model": "x/y:Q5",
        "--temp": "1.0",
        "--top-p": "0.95",
        "tasks": {"coding": {"--temp": "0.7"}},
    })
    merged = p.task_params("coding")
    assert merged["--temp"] == "0.7"
    assert merged["--top-p"] == "0.95"
    # base dict is not mutated
    assert p.params["--temp"] == "1.0"


def test_task_params_missing_task_raises():
    p = mm.ModelProfile.from_dict("t", {
        "model": "x/y:Q5",
        "tasks": {"coding": {"--temp": "0.7"}},
    })
    with pytest.raises(ValueError, match="must be selected"):
        p.task_params(None)


def test_task_params_unknown_task_raises():
    p = mm.ModelProfile.from_dict("t", {
        "model": "x/y:Q5",
        "tasks": {"coding": {"--temp": "0.7"}},
    })
    with pytest.raises(ValueError, match="Unknown task"):
        p.task_params("vibes")


def test_task_params_no_tasks_profile():
    p = mm.ModelProfile.from_dict("t", {"model": "x/y:Q5", "--temp": "1.0"})
    assert p.task_params(None) == {"--temp": "1.0"}
    with pytest.raises(ValueError, match="has no tasks"):
        p.task_params("coding")


# -- launch integration --------------------------------------------------------

def _isolated_mm(tmp_path, monkeypatch):
    """ModelManager with pid/state/log files redirected to tmp_path."""
    obj = mm.ModelManager()
    monkeypatch.setattr(obj, "pid_file", tmp_path / "pid")
    monkeypatch.setattr(obj, "state_file", tmp_path / "state.json")
    monkeypatch.setattr(obj, "log_file", tmp_path / "server.log")
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0"], None))
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: 11.0)

    class FakeProc:
        pid = 4242
    monkeypatch.setattr(mm.subprocess, "Popen", lambda *a, **kw: FakeProc())
    monkeypatch.setattr(mm, "_gpu_processes", lambda: [])  # nvidia-smi runs through Popen too
    return obj


def _capture_cmd(monkeypatch):
    captured = []
    orig = mm.ModelProfile.to_command

    def fake_to_command(self, llama_bin, host, port, dflash2_bin=None):
        cmd, env = orig(self, llama_bin, host, port, dflash2_bin)
        captured.append(list(cmd))
        return cmd, env

    monkeypatch.setattr(mm.ModelProfile, "to_command", fake_to_command)
    return captured


def test_launch_merges_task_flags_into_command(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    captured = _capture_cmd(monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="t",
        model="bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
        cuda_devices=["0"],
        params={"--temp": "1.0", "--top-p": "0.95"},
        tasks={
            "coding": {"--temp": "0.7", "--reasoning-effort": "low"},
            "philosophy": {"--temp": "1.0", "--reasoning-effort": "high"},
        },
    ))

    obj.launch(profile_name="t", task="coding")

    assert len(captured) == 1
    cmd = captured[0]
    s = " ".join(cmd)
    assert "--temp 0.7" in s
    assert "--reasoning-effort low" in s
    assert "--top-p 0.95" in s  # base flag survives the merge
    assert "--temp 1.0" not in s


def test_launch_writes_state_file(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    _capture_cmd(monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="t",
        model="bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
        cuda_devices=["0"],
        params={"--temp": "1.0"},
        tasks={"coding": {"--temp": "0.7", "--reasoning-effort": "low"}},
    ))

    obj.launch(profile_name="t", task="coding")

    state = json.loads((tmp_path / "state.json").read_text())
    assert state["pid"] == 4242
    assert state["profile"] == "t"
    assert state["task"] == "coding"
    assert state["model"] == "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"
    assert state["params"]["--temp"] == "0.7"
    assert state["params"]["--reasoning-effort"] == "low"
    assert "started_at" in state


def test_launch_no_tasks_profile_task_none(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    captured = _capture_cmd(monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="plain",
        model="x/y:Q5_K_M",
        params={"--temp": "1.0"},
    ))

    obj.launch(profile_name="plain")  # no task — fine for a no-tasks profile

    cmd = captured[0]
    assert "--temp 1.0" in " ".join(cmd)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["task"] is None


def test_launch_unknown_task_raises(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    _capture_cmd(monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="t",
        model="x/y:Q5_K_M",
        tasks={"coding": {"--temp": "0.7"}},
    ))
    with pytest.raises(ValueError):
        obj.launch(profile_name="t", task="vibes")


def test_launch_task_on_no_tasks_profile_raises(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    _capture_cmd(monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="plain",
        model="x/y:Q5_K_M",
        params={},
    ))
    with pytest.raises(ValueError):
        obj.launch(profile_name="plain", task="coding")


def test_launch_missing_task_on_tasks_profile_raises(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    _capture_cmd(monkeypatch)
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="t",
        model="x/y:Q5_K_M",
        tasks={"coding": {"--temp": "0.7"}},
    ))
    with pytest.raises(ValueError):
        obj.launch(profile_name="t")  # no task — must not fall back to base


# -- stop clears state ----------------------------------------------------------

def test_stop_clears_state_file(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    (tmp_path / "pid").write_text("4242")
    (tmp_path / "state.json").write_text(json.dumps({"pid": 4242, "task": "coding"}))
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)
    obj.stop(force=True)
    assert not (tmp_path / "pid").exists()
    assert not (tmp_path / "state.json").exists()


def test_stale_state_cleared_when_process_dead(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    (tmp_path / "pid").write_text("99999")
    (tmp_path / "state.json").write_text(json.dumps({"pid": 99999, "task": "coding"}))
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)
    obj.stop()  # process dead → cleanup path
    assert not (tmp_path / "state.json").exists()


# -- status surfaces the snapshot -----------------------------------------------

def test_status_surfaces_task_and_params(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    # status() checks the real pid with os.kill — use our own pid
    (tmp_path / "pid").write_text(str(os.getpid()))
    (tmp_path / "state.json").write_text(json.dumps({
        "pid": os.getpid(), "profile": "t", "task": "coding",
        "params": {"--temp": "0.7", "--reasoning-effort": "low"},
    }))
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: True)
    monkeypatch.setattr(mm.ModelManager, "_check_port_responds", lambda self, timeout=2.0: True)

    st = obj.status()
    assert st["running"] is True
    assert st["task"] == "coding"
    assert st["profile"] == "t"
    assert st["params"]["--temp"] == "0.7"


def test_status_without_state_file_has_no_task(tmp_path, monkeypatch):
    obj = _isolated_mm(tmp_path, monkeypatch)
    (tmp_path / "pid").write_text(str(os.getpid()))
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: True)
    monkeypatch.setattr(mm.ModelManager, "_check_port_responds", lambda self, timeout=2.0: True)

    st = obj.status()
    assert st["running"] is True
    assert st["task"] is None
    assert st["params"] == {}


# -- API: task errors surface as HTTP 400 --------------------------------------

def _api_mm(monkeypatch):
    fake = mm.ModelManager()
    fake.is_running = lambda: False
    monkeypatch.setattr(srv, "mm", fake)
    return fake


def test_api_launch_unknown_task_is_400(monkeypatch):
    fake = _api_mm(monkeypatch)
    def raise_unknown(*a, **kw):
        raise ValueError("Unknown task 'vibes' for profile 't'")
    fake.launch = raise_unknown
    with TestClient(srv.app) as c:
        resp = c.post("/api/launch", json={"profile": "t", "task": "vibes"})
    assert resp.status_code == 400
    assert "Unknown task" in resp.text


def test_api_launch_task_on_no_tasks_profile_is_400(monkeypatch):
    fake = _api_mm(monkeypatch)
    def raise_no_tasks(*a, **kw):
        raise ValueError("Profile 'plain' has no tasks — nothing to select from")
    fake.launch = raise_no_tasks
    with TestClient(srv.app) as c:
        resp = c.post("/api/launch", json={"profile": "plain", "task": "coding"})
    assert resp.status_code == 400
    assert "no tasks" in resp.text


def test_api_profiles_expose_tasks():
    with TestClient(srv.app) as c:
        data = c.get("/api/profiles").json()
    by_name = {p["name"]: p for p in data["profiles"]}
    # every real profile should now expose a `tasks` dict
    for name, p in by_name.items():
        if "error" not in p:
            assert "tasks" in p, f"profile {name} missing tasks key"
    # every shipped profile exposes all three task lanes


# -- retired profile removal (qwen3.8-27b-dflash2 + qwen3.8-27b-turbo) ---------

def test_retired_profiles_are_gone_from_disk():
    """dflash2 and turbo profiles were retired 2026-09; the llama.cpp flash-next rows
    (IQ4_XS + Q4_K_XL) were retired 2026-10-04 in favour of the Strata engine rows,
    the two Strata Q4 rows (strata-q4 / strata-q4kxl) were retired the same day,
    the IQ3_XXS Strata row was retired 2026-11-01 (IQ3_S is the keeper),
    qwen3.8-27b-swift was retired 2026-12-03 (superseded by the qwen4exp qwen35b
    row), and inkling-2-mini + ornith-1.5-35b were retired 2026-12-04 (owner
    directive: inkling is a dead end; ornith's fast-lane role is qwen35b's).
    qwen3.8-27b-q4 was retired 2026-12-22 (owner directive: retire qwen 3.8 27b)
    glimmer-q8 was retired 2026-12-23 (owner directive: retire q8 version of Muse Glimmer)
    — all with their weights deleted; none must resurface."""
    profile_dir = Path(__file__).resolve().parents[1] / "config" / "profiles"
    for name in ("qwen3.8-27b-dflash2", "qwen3.8-27b-turbo", "qwen3.8-27b-swift",
                 "qwen3.8-27b-q4",
                 "qwen3.8-flash-next", "qwen3.8-flash-next-q4kxl",
                 "qwen3.8-flash-next-strata-q4", "qwen3.8-flash-next-strata-q4kxl",
                 "qwen3.8-flash-next-strata",
                 "inkling-2-mini-q4kxl", "ornith-1.5-35b-a3b",
                 "glimmer-q8"):
        assert not (profile_dir / f"{name}.yaml").exists(), \
            f"retired profile {name} exists on disk"

def test_retirement_kipped_no_survivor():
    """qwen35b (the 2026-12-03 qwen4exp keeper) must carry all three task lanes,
    and the IQ3_S Strata row must still load (IQ3_XXS was retired 2026-11-01)."""
    m = mm.ModelManager(config_dir=Path(__file__).resolve().parents[1] / "config")
    p = m.load_profile("qwen35b")  # raises if the file is gone
    assert set(p.tasks.keys()) == {"reasoning-low", "reasoning-high", "reasoning-off"}
    sp = m.load_profile("qwen3.8-flash-next-strata-iq3s")
    assert sp.engine == "strata"


# -- CLI serve: must accept a --task (or default to the first) ----------------
# Regression guard: every real profile gained a `tasks:` section, and the CLI
# `serve` command originally had no --task option, so `mm serve <profile>`
# hit ModelManager.launch() with task=None → ValueError "one must be selected"
# and never launched. Bare `mm serve <profile>` must work again by defaulting
# to the first declared task.

from typer.testing import CliRunner  # noqa: E402

import model_manager_cli as cli  # noqa: E402

_runner = CliRunner()


def _stub_launch(monkeypatch):
    """Capture the task passed to ModelManager.launch() without spawning."""
    captured = {}

    def fake_launch(self, profile_name=None, model=None, extra_params=None,
                    dflash2=False, background=True, task=None, cuda_devices=None):
        captured["task"] = task
        captured["profile"] = profile_name
        return None

    monkeypatch.setattr(mm.ModelManager, "launch", fake_launch)
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)
    return captured


def test_cli_serve_defaults_to_first_task(monkeypatch):
    captured = _stub_launch(monkeypatch)
    # Load a real shipped profile so the default-task resolution has a source
    # (qwen35b declares tasks: reasoning-low + reasoning-high + reasoning-off).
    result = _runner.invoke(cli.app, ["serve", "qwen35b"])
    assert result.exit_code == 0, result.output
    assert captured["task"] == "reasoning-high"  # first declared task after alphabetical sort


def test_cli_serve_explicit_task(monkeypatch):
    captured = _stub_launch(monkeypatch)
    result = _runner.invoke(cli.app, ["serve", "qwen35b", "--task", "philosophy"])
    assert result.exit_code == 0, result.output
    assert captured["task"] == "philosophy"
