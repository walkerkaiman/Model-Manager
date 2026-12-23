"""Engine field tests — strata launch path."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


def _write(tmp_path, name, data):
    p = tmp_path / "profiles"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{name}.yaml").write_text(yaml.safe_dump(data))
    return mm.ModelManager(config_dir=tmp_path)


def test_engine_defaults_to_llama(tmp_path):
    mgr = _write(tmp_path, "plain", {"model": "org/repo"})
    p = mgr.load_profile("plain")
    assert p.engine == "llama"
    # unchanged serialization: default engine never appears in the YAML dict
    assert "engine" not in p.to_dict()
    assert "strata" not in p.to_dict()


def test_strata_fields_round_trip(tmp_path):
    mgr = _write(tmp_path, "s", {
        "model": "Qwen/Qwen3.8-Flash-Next (IQ2_XS via Strata)",
        "engine": "strata",
        "description": "d",
        "strata": {"dir": "/opt/Strata"},
    })
    p = mgr.load_profile("s")
    assert p.engine == "strata" and p.strata["dir"] == "/opt/Strata"
    out = p.to_dict()
    assert out["engine"] == "strata" and out["strata"]["dir"] == "/opt/Strata"


# -- script resolver ----------------------------------------------------------

def test_resolve_strata_script(tmp_path):
    sdir = tmp_path / "Strata"
    (sdir / ".venv").mkdir(parents=True)          # install marker — a bare dir is not an install
    assert mm._resolve_strata_script(str(sdir)) is None   # installed but no run script yet → None
    (sdir / "run-iq2_xs.sh").write_text("#!/bin/sh\n")
    assert mm._resolve_strata_script(str(sdir)).name == "run-iq2_xs.sh"


def test_resolve_strata_script_not_installed(tmp_path):
    # dir exists but no .venv marker → never installed here, even with a stray script
    sdir = tmp_path / "Strata"
    sdir.mkdir()
    (sdir / "run-x.sh").write_text("#!/bin/sh\n")
    assert mm._resolve_strata_script(str(sdir)) is None


def test_resolve_strata_script_explicit(tmp_path):
    s = tmp_path / "custom-run.sh"; s.write_text("#!/bin/sh\n")
    assert mm._resolve_strata_script(None, script=str(s)) == s.resolve()


def test_resolve_strata_script_ambiguous(tmp_path):
    # two run scripts and no explicit choice → the candidate list (caller raises; never silently pick)
    sdir = tmp_path / "Strata"
    (sdir / ".venv").mkdir(parents=True)
    names = {"run-iq2_xs.sh", "run-iq3_xxs.sh"}
    for n in names:
        (sdir / n).write_text("#!/bin/sh\n")
    got = mm._resolve_strata_script(str(sdir))
    assert isinstance(got, list) and {c.name for c in got} == names


# -- to_command strata branch ---------------------------------------------------

def _strata_profile(tmp_path, **kw):
    sdir = tmp_path / "Strata"
    (sdir / ".venv").mkdir(parents=True)
    run = sdir / "run-iq2_xs.sh"; run.write_text("#!/bin/sh\n")
    base = dict(name="s", model="m", engine="strata", strata={"dir": str(sdir)})
    return mm.ModelProfile(**{**base, **kw})


def test_strata_command_is_the_run_script(tmp_path):
    p = _strata_profile(tmp_path)
    cmd, env = p.to_command("/usr/bin/llama", "127.0.0.1", 8080)   # llama args must be IGNORED
    assert cmd == [str((tmp_path / "Strata/run-iq2_xs.sh").resolve())]


def test_strata_never_emits_llama_flags_but_passes_extra_args(tmp_path):
    p = _strata_profile(tmp_path, params={"-c": "131072"},   # llama-style base params must NOT leak through the registry
                        strata={"dir": str(tmp_path / "Strata"), "extra_args": ["--vram-reserve-mib", "2048"]})
    cmd, env = p.to_command("/usr/bin/llama", "127.0.0.1", 8080)
    assert "-hf" not in cmd and "--kv-offload" not in cmd and "serve" not in cmd and "-c" not in cmd
    assert cmd[-2:] == ["--vram-reserve-mib", "2048"]        # verbatim passthrough only


def test_strata_uninstalled_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_DIR", raising=False)
    p = mm.ModelProfile(name="s", model="m", engine="strata")  # no dir; resolver must find nothing (tmp HOME below keeps the real install out of it)
    monkeypatch.setattr(mm.Path, "home", lambda: tmp_path)     # discovery guess is home-relative — sandbox it
    import pytest
    with pytest.raises(FileNotFoundError, match="[Ss]trata"):
        p.to_command("/usr/bin/llama", "127.0.0.1", 8080)


def test_shipped_iq3s_profile_pins_its_script():
    """The IQ3_S Strata row (added 2026-10-04) must pin strata.script: the repo holds
    several run-*.sh and the resolver raises on ambiguity. Read the REAL shipped YAML.
    The pinned script may not exist yet while setup's download is still running —
    then only the pin itself is checked; once installed the resolver must land on it."""
    mgr = mm.ModelManager(config_dir=Path(__file__).resolve().parents[1] / "config")
    p = mgr.load_profile("qwen3.8-flash-next-strata-iq3s")
    assert p.engine == "strata"
    script = p.strata.get("script")
    assert script and Path(script).name == "run-iq3_s.sh"
    assert Path(script).is_absolute()
    if Path(script).is_file():  # installed: the resolver must land on exactly the pinned script
        resolved = mm._resolve_strata_script(p.strata.get("dir"), script)
        assert resolved == Path(script).resolve()


def test_strata_ambiguous_scripts_raise(tmp_path):
    sdir = tmp_path / "Strata"
    (sdir / ".venv").mkdir(parents=True)
    for n in ("run-iq2_xs.sh", "run-iq3_xxs.sh"):
        (sdir / n).write_text("#!/bin/sh\n")
    p = mm.ModelProfile(name="s", model="m", engine="strata", strata={"dir": str(sdir)})
    import pytest
    with pytest.raises(ValueError, match="strata.script"):
        p.to_command("/usr/bin/llama", "127.0.0.1", 8080)


# -- launch() strata branch ------------------------------------------------------

def test_launch_strata_skips_gpu_kv_and_vram(tmp_path, monkeypatch):
    import json
    # profile on disk (conftest redirects pid/state/log files into tmp)
    p = _strata_profile(tmp_path)
    cfg = tmp_path / "cfg"
    mgr = mm.ModelManager(config_dir=cfg)
    mgr.save_profile(p)

    captured = {}

    class FakeProc:  # minimal Popen stand-in
        pid = 4242

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["session"] = kw.get("start_new_session")
        return FakeProc()

    monkeypatch.setattr(mm.subprocess, "Popen", fake_popen)

    def boom(*a, **k):
        raise AssertionError("VRAM estimate must not run for strata")
    monkeypatch.setattr(mm, "estimate_model_vram", boom)

    proc = mgr.launch(profile_name="s", background=True)
    assert proc is not None and proc.pid == 4242
    # exactly the run script — no llama flags, no port juggling (:8080 shared by design)
    assert captured["cmd"][0].endswith("run-iq2_xs.sh") and len(captured["cmd"]) == 1
    assert captured["session"] is True                       # process-group kill contract (B5)

    state = json.loads(mm.Path(mgr.state_file).read_text())
    assert state["engine"] == "strata" and state["pid"] == 4242
    assert mm.Path(mgr.pid_file).read_text().strip() == "4242"


def test_launch_llama_state_gets_engine_key(tmp_path, monkeypatch):
    # the shared _spawn stamps engine on llama states too; old behaviour (everything else) unchanged
    cfg = tmp_path / "cfg"
    mgr = mm.ModelManager(config_dir=cfg)
    mgr.save_profile(mm.ModelProfile(name="l", model="org/repo"))

    class FakeProc:
        pid = 4343

    monkeypatch.setattr(mm.subprocess, "Popen", lambda cmd, **kw: FakeProc())
    monkeypatch.setattr(mm, "estimate_model_vram", lambda *a, **k: -1.0)
    import json
    mgr.launch(profile_name="l", background=True)
    state = json.loads(mm.Path(mgr.state_file).read_text())
    assert state["engine"] == "llama"


# -- stop() process-group escalation for strata ---------------------------------

def test_stop_strata_kills_child(tmp_path):
    # A run-script stand-in whose CHILD lives in the same session. stop() must
    # signal the whole group (killpg) or the sleep outlives the "server".
    script = tmp_path / "s.sh"
    child_pid_file = tmp_path / "child.pid"
    script.write_text(f'#!/bin/sh\nsleep 30 & echo $! > "{child_pid_file}"\nwait\n')
    proc = subprocess.Popen(["/bin/sh", str(script)], start_new_session=True)

    # Let the script register its child before we stop it (avoids a race where
    # TERM lands before echo writes the pid file).
    deadline = time.time() + 5
    while not child_pid_file.exists() and time.time() < deadline:
        time.sleep(0.05)

    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")   # conftest isolates pid/state files
    mgr._write_pid(proc.pid)
    mgr._write_state({"pid": proc.pid, "start_ticks": mm._start_ticks(proc.pid), "engine": "strata"})

    ok = mgr.stop()
    assert ok is True
    time.sleep(0.4)
    child_pid = int(child_pid_file.read_text())
    try:
        os.kill(child_pid, 0); alive = True
    except ProcessLookupError:
        alive = False
    assert not alive, "orphaned grandchild — stop() must signal the process group for strata"


def test_stop_llama_state_unchanged(tmp_path):
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    mgr._write_pid(proc.pid); mgr._write_state({"pid": proc.pid, "start_ticks": mm._start_ticks(proc.pid)})   # no engine key == llama (old states)
    assert mgr.stop() is True                                         # old path untouched


# -- graceful degradation: status / KV estimate ---------------------------------

def _live_pid():
    """A pid guaranteed alive right now (this pytest process)."""
    return os.getpid()


def test_status_reports_engine(tmp_path, monkeypatch):
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    live = _live_pid()
    monkeypatch.setattr(mm.ModelManager, "_has_live_managed", lambda self: True)  # skip external-adoption probe
    monkeypatch.setattr(mm.ModelManager, "_check_port_responds", lambda self: True)

    mgr._write_pid(live)
    mgr._write_state({"pid": live, "start_ticks": mm._start_ticks(live), "model": "m", "engine": "strata"})
    st = mgr.status()
    assert st["running"] and st["engine"] == "strata"
    # llama.cpp KV arch estimation must not run for strata — None, never a wrong number
    assert st["kv"] is None

    old_state = {"pid": live, "start_ticks": mm._start_ticks(live), "model": "org/repo"}   # pre-engine state file → llama
    mgr._write_state(old_state)
    monkeypatch.setattr(mm.ModelManager, "running_kv_allocation", lambda self: None)
    assert mgr.status()["engine"] == "llama"


def test_running_kv_allocation_none_for_strata(tmp_path, monkeypatch):
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    live = _live_pid()
    mgr._write_pid(live)
    mgr._write_state({"pid": live, "start_ticks": mm._start_ticks(live), "model": "m", "engine": "strata"})
    assert mgr.running_kv_allocation() is None


def test_prefetch_skips_strata_profiles(tmp_path, monkeypatch):
    import model_manager_server as srv
    cfg = tmp_path / "cfg"
    mgr = mm.ModelManager(config_dir=cfg)
    mgr.save_profile(mm.ModelProfile(name="s", model="strata-owned-model", engine="strata"))
    mgr.save_profile(mm.ModelProfile(name="l", model="org/repo"))

    monkeypatch.setattr(srv, "mm", mgr)
    pulled = []
    monkeypatch.setattr(mgr, "is_model_cached", lambda m: pulled.append(m) or False)
    started = []
    monkeypatch.setattr(srv.download_mgr, "start_download", lambda model: started.append(model))

    srv._prefetch_uncached_models()
    assert started == ["org/repo"], "strata models are setup.sh's job — MM must never HF-pull them"







# -- strata config params editor (strata-<model>.json as the launch surface) --

def _strata_install(tmp_path):
    """Fake installed Strata: .venv marker, run script with --config, and a config."""
    sdir = tmp_path / "Strata"
    (sdir / ".venv").mkdir(parents=True)
    cfg = {
        "exe": "/x/strata",
        "args": ["--pack", "/p", "--max-context", "131072", "--kv", "int8",
                 "--mmap-experts", "--remote-expert-opt"],
        "cwd": str(sdir),
        "port": 8080,
        "gpu": [0],
        "layer_split": "auto",
    }
    cfg_path = sdir / "strata-test.json"
    cfg_path.write_text(__import__("json").dumps(cfg, indent=2))
    script = sdir / "run-test.sh"
    script.write_text('#!/bin/sh\nexec python serve/server.py --engine strata --config "%s" --port 8080\n' % cfg_path)
    script.chmod(0o755)
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    mgr.save_profile(mm.ModelProfile(
        name="s", model="info", engine="strata",
        strata={"dir": str(sdir), "script": str(script)}))
    return mgr, cfg_path


def test_strata_config_params_maps_args_and_gpu(tmp_path):
    mgr, _ = _strata_install(tmp_path)
    p = mgr.load_profile("s")
    params = mm.strata_config_params(p)
    assert params["--max-context"] == "131072"
    assert params["--kv"] == "int8"
    assert params["--mmap-experts"] is True          # valueless → bool, not DELETE sentinel
    assert params["--gpu"] == "0"
    assert params["--layer-split"] == "auto"


def test_strata_config_params_empty_when_not_installed(tmp_path):
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    mgr.save_profile(mm.ModelProfile(name="s", engine="strata",
                                     strata={"dir": str(tmp_path / "nope")}))
    assert mm.strata_config_params(mgr.load_profile("s")) == {}


def test_update_strata_config_params_edits_json_not_yaml(tmp_path):
    mgr, cfg_path = _strata_install(tmp_path)
    yaml_path = mgr._profile_path("s")
    before_yaml = yaml_path.read_text()

    changed, after = mgr.update_strata_config_params("s", {"--max-context": "65536", "--gpu": "0,1"})
    assert changed
    cfg = __import__("json").loads(cfg_path.read_text())
    assert "--max-context" in cfg["args"] and cfg["args"][cfg["args"].index("--max-context") + 1] == "65536"
    assert cfg["gpu"] == [0, 1]
    assert after["--max-context"] == "65536" and after["--gpu"] == "0,1"
    assert yaml_path.read_text() == before_yaml, "strata edits must not touch the profile YAML"


def test_update_strata_config_params_add_remove_bool_flags(tmp_path):
    mgr, cfg_path = _strata_install(tmp_path)
    changed, after = mgr.update_strata_config_params(
        "s", {"--spec": "4", "--remote-expert-opt": ""}, removed=["--kv"])
    assert changed
    cfg = __import__("json").loads(cfg_path.read_text())
    assert cfg["args"] == ["--pack", "/p", "--max-context", "131072", "--mmap-experts",
                           "--spec", "4"]
    assert "--kv" not in after and "--spec" in after


def test_update_strata_config_params_noop_does_not_rewrite(tmp_path):
    mgr, cfg_path = _strata_install(tmp_path)
    before = cfg_path.read_text()
    changed, _ = mgr.update_strata_config_params("s", {"--max-context": "131072"})
    assert changed is False
    assert cfg_path.read_text() == before


def test_update_strata_config_params_rejects_llama_profile(tmp_path):
    mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
    mgr.save_profile(mm.ModelProfile(name="l", model="org/repo"))
    try:
        mgr.update_strata_config_params("l", {"-c": "1"})
        assert False, "expected ValueError"
    except ValueError as e:
        assert "not a Strata" in str(e)
