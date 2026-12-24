"""Backend tests for the Model Manager web dashboard.

Covers:
- model_manager.query_gpus(): nvidia-smi parsing + graceful fallback
- GET /api/gpus: JSON shape + server-side history accumulation
- GET /: serves the dashboard HTML (references static assets)
- static file serving: /static/app.js, /static/styles.css
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager  # noqa: E402
from model_manager_server import app  # noqa: E402


# -- query_gpus() -------------------------------------------------------------

FAKE_SMI = b"""0, NVIDIA GeForce RTX 3090, 24576 MiB, 4824 MiB, 22 %, 76, 00000000:02:00.0
1, NVIDIA GeForce RTX 3090, 24576 MiB, 1976 MiB, 43 %, 62, 00000000:03:00.0
"""

# `nvidia-smi -q -d TEMPERATURE` reply for the two cards above. Shutdown
# temp is the programmed ceiling the dashboard temp meter scales against.
FAKE_SMI_TEMP = b"""
============== NVML Statistics ==============

GPU 00000000:02:00.0
    Temperature
        GPU Current Temp                               : 76 C
        GPU Shutdown Temp                              : 98 C
        GPU Slowdown Temp                              : 95 C

GPU 00000000:03:00.0
    Temperature
        GPU Current Temp                               : 62 C
        GPU Shutdown Temp                              : 98 C
        GPU Slowdown Temp                              : 95 C
"""


def _fake_check_output(cmd, **kw):
    assert "nvidia-smi" in cmd[0] or cmd[0].endswith("nvidia-smi")
    if "-d" in cmd and "TEMPERATURE" in cmd:
        return FAKE_SMI_TEMP
    return FAKE_SMI


def test_query_gpus_parses_nvidia_smi(monkeypatch):
    monkeypatch.setattr(model_manager, "_SHUTDOWN_TEMP_CACHE", None)
    monkeypatch.setattr(
        model_manager.subprocess, "check_output", _fake_check_output
    )
    gpus = model_manager.query_gpus()
    assert len(gpus) == 2
    g0, g1 = gpus
    assert g0["index"] == 0
    assert g0["name"] == "NVIDIA GeForce RTX 3090"
    assert g0["total_gb"] == pytest.approx(24576 / 1024)
    assert g0["free_gb"] == pytest.approx(4824 / 1024)
    assert g0["util_pct"] == 22
    assert g0["temp_c"] == 76
    # Static scale ceiling for the dashboard temp meter, matched by PCI bus id.
    assert g0["shutdown_c"] == 98
    assert g1["index"] == 1
    assert g1["free_gb"] == pytest.approx(1976 / 1024)
    assert g1["util_pct"] == 43
    assert g1["shutdown_c"] == 98


def test_query_gpus_returns_empty_on_missing_nvidia_smi(monkeypatch):
    def boom(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(model_manager.subprocess, "check_output", boom)
    assert model_manager.query_gpus() == []


def test_query_gpus_returns_empty_on_timeout(monkeypatch):
    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr(model_manager.subprocess, "check_output", boom)
    assert model_manager.query_gpus() == []


# -- /api/gpus endpoint -------------------------------------------------------

@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(model_manager, "_SHUTDOWN_TEMP_CACHE", None)
    monkeypatch.setattr(
        model_manager.subprocess, "check_output", _fake_check_output
    )
    # Reset server-side history between tests
    import model_manager_server as srv
    srv.GPU_HISTORY.clear()
    with TestClient(app) as c:
        yield c


def test_api_gpus_shape(client):
    resp = client.get("/api/gpus")
    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) == {"gpus", "history", "kv_summary"}
    assert len(data["gpus"]) == 2
    g = data["gpus"][0]
    for key in ("index", "name", "total_gb", "free_gb", "util_pct", "temp_c",
                "kv_cache_gb", "shutdown_c"):
        assert key in g, f"missing key {key}"
    assert g["shutdown_c"] == 98


def test_api_gpus_history_accumulates(client):
    first = client.get("/api/gpus").json()
    assert len(first["history"]) == 1
    second = client.get("/api/gpus").json()
    assert len(second["history"]) == 2
    # history entries carry timestamp + per-GPU free GB
    entry = second["history"][1]
    assert "ts" in entry
    assert entry["free_gb"] == [pytest.approx(4824 / 1024, abs=0.01), pytest.approx(1976 / 1024, abs=0.01)]


def test_api_gpus_history_capped(client):
    import model_manager_server as srv
    for _ in range(srv.HISTORY_CAP + 5):
        client.get("/api/gpus")
    data = client.get("/api/gpus").json()
    assert len(data["history"]) <= srv.HISTORY_CAP


# -- /api/cpu endpoint (CPU + RAM telemetry) ----------------------------------

def test_api_cpu_shape(client):
    resp = client.get("/api/cpu")
    assert resp.status_code == 200
    d = resp.json()
    assert set(d.keys()) == {"cpu_pct", "cores", "load_avg", "mem"}
    assert isinstance(d["cpu_pct"], (int, float)) and 0 <= d["cpu_pct"] <= 100
    assert isinstance(d["cores"], int) and d["cores"] >= 1
    assert len(d["load_avg"]) == 3 and all(isinstance(x, (int, float)) for x in d["load_avg"])
    m = d["mem"]
    for key in ("total_gb", "used_gb", "pct"):
        assert key in m, f"missing mem key {key}"


def test_api_cpu_mem_used_leaves_total(client):
    # used can't exceed total; pct must match used/total within rounding.
    m = client.get("/api/cpu").json()["mem"]
    if m.get("total_gb", 0) > 0:
        assert m["used_gb"] <= m["total_gb"] + 0.1
        assert abs(m["pct"] - (100.0 * m["used_gb"] / m["total_gb"])) < 1.0


# -- Resources row wiring ------------------------------------------------------

def test_index_has_cpu_row(client):
    # The Resources card now carries the CPU/RAM row; served HTML must contain it.
    html = client.get("/").text
    assert 'id="cpu-row"' in html
    for id_ in ("cpu-pct", "cpu-fill", "cpu-load", "cpu-cores", "cpu-mem", "cpu-mem-fill", "cpu-mem-sub"):
        assert f'id="{id_}"' in html


# -- dashboard page + static files --------------------------------------------

def test_index_serves_dashboard(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "<!DOCTYPE html>" in html
    # The new dashboard is served from static/ assets
    assert "static/app.js" in html
    assert "static/styles.css" in html


def test_index_matches_static_file(client):
    """Served HTML is index.html with ?v=<mtime+size> tokens added to the asset
    tags — content identical otherwise, and the tokens must be present so a
    browser edit-then-reload always fetches fresh CSS/JS."""
    from model_manager_server import STATIC_DIR, TOOLS, _asset_ver
    served = client.get("/").text
    on_disk = (STATIC_DIR / "index.html").read_text()
    for name in ("styles.css", "app.js"):
        assert f"/static/{name}?v={_asset_ver(name)}" in served
        assert f"/static/{name}?" not in on_disk  # disk file stays unversioned
    # Strip the version tokens and it must equal the on-disk source byte-for-byte,
    # except that unavailable hosted-tool marker blocks are removed from the
    # served page.
    import re as _re
    stripped = _re.sub(r"\?v=\d+", "", served)
    expected = on_disk
    if not any(t["id"] == "sculpt" and t["available"] for t in TOOLS):
        expected = _re.sub(
            r"<!-- tool:sculpt -->.*?<!-- /tool:sculpt -->",
            "",
            expected,
            flags=_re.S,
        )
    assert stripped == expected


@pytest.mark.parametrize("path", ["app.js", "styles.css"])
def test_static_files_served(client, path):
    resp = client.get(f"/static/{path}")
    assert resp.status_code == 200
    if path.endswith(".js"):
        assert "javascript" in resp.headers["content-type"]
    else:
        assert "css" in resp.headers["content-type"]


def test_existing_api_still_works(client):
    # Regression: the redesign must not break the existing endpoints
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/profiles").status_code == 200
    assert client.get("/api/config").status_code == 200
    assert client.get("/api/categories").status_code == 200


# -- KV cache allocation ------------------------------------------------------

def test_api_gpus_carries_kv_summary_and_per_gpu(client, monkeypatch):
    # Fake a running state so running_kv_allocation() has something to read.
    import json
    import model_manager as mm_mod
    import model_manager_server as srv

    state = {
        "pid": 999,
        "profile": "kvtest",
        "task": None,
        "model": "bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
        "cuda_devices": ["0", "1"],
        "params": {"-c": "131072"},
        "started_at": "2026-08-24T00:00:00Z",
    }
    # conftest redirects srv.mm's runtime files to tmp — NEVER the live ones.
    srv.mm.state_file.write_text(json.dumps(state))
    srv.mm.pid_file.write_text("999")
    # The PID isn't a real process; pretend it's running for the allocation math.
    monkeypatch.setattr(srv.mm, "is_running", lambda: True)

    try:
        data = client.get("/api/gpus").json()
        assert "kv_summary" in data
        kv = data["kv_summary"]
        assert kv is not None
        assert kv["model"] == "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"
        assert kv["ctx_size"] == 131072
        # Per-GPU KV should be written onto each card.
        assert data["gpus"][0]["kv_cache_gb"] >= 0
        assert data["gpus"][1]["kv_cache_gb"] >= 0
        # Total allocated > 0 and the spill math holds (on-GPU + RAM = total).
        assert kv["kv_total_gb"] > 0
        assert kv["kv_on_gpu_gb"] + kv["kv_ram_gb"] == pytest.approx(kv["kv_total_gb"])
    finally:
        srv.mm.state_file.unlink(missing_ok=True)
        srv.mm.pid_file.unlink(missing_ok=True)


def test_profile_endpoints_carry_kv_cache_gb(client, tmp_path, monkeypatch):
    import yaml
    import model_manager_server as srv

    # Temp profiles dir — a real config/profiles/kvprof.yaml would flash onto
    # the live dashboard mid-run.
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(srv.mm, "profiles_dir", profile_dir)
    (profile_dir / "kvprof.yaml").write_text(yaml.safe_dump({
        "name": "kvprof",
        "model": "bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
        "cuda_devices": ["0"],
        "--ctx-size": "131072",
    }))
    try:
        profiles = client.get("/api/profiles").json()["profiles"]
        kvprof = next(p for p in profiles if p["name"] == "kvprof")
        assert kvprof["kv_cache_gb"] > 0  # on the GPU by default
        assert kvprof["vram_est_gb_per_gpu"] > kvprof["kv_cache_gb"]
    finally:
        (profile_dir / "kvprof.yaml").unlink(missing_ok=True)


# -- profile launch-settings editor (POST /api/profiles/{name}/params) --------

import yaml  # noqa: E402


@pytest.fixture()
def profiles_api(tmp_path, monkeypatch):
    """Server pointed at an isolated temp profiles dir with one task-bearing test
    profile — never touches config/profiles/ live. Yields (client, path, read)."""
    import model_manager_server as srv

    from fastapi.testclient import TestClient  # noqa: F401

    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(srv.mm, "profiles_dir", profile_dir)
    (profile_dir / "editme.yaml").write_text(yaml.safe_dump({
        "-c": "262144",
        "--temp": "0.9",
        "--top-k": 50,               # int on purpose — quoting churn is the regression to guard
        "model": "org/Test-Model-GGUF:Q8_0",
        "tasks": {
            "coding": {"--temp": "0.7"},
        },
    }))

    with TestClient(srv.app) as c:
        yield c, profile_dir / "editme.yaml"


def _read_yaml(path):
    return yaml.safe_load(path.read_text()) or {}


def test_update_profile_params_base_and_task(profiles_api):
    client, path = profiles_api

    r = client.post("/api/profiles/editme/params", json={"updated": {"--temp": "0.5"}})
    assert r.status_code == 200, r.text
    data = _read_yaml(path)
    assert str(data["--temp"]).strip() == "0.5"

    # Task-targeted edit adds a new flag into one task's map only.
    r2 = client.post("/api/profiles/editme/params", json={"task": "coding", "updated": {"--top-p": "0.8"}})
    assert r2.status_code == 200, r2.text
    data = _read_yaml(path)
    assert str(data["tasks"]["coding"].get("--top-p")).strip() == "0.8"


def test_update_profile_params_remove_flag(profiles_api):
    client, path = profiles_api

    # Empty string value means "remove that flag".
    r = client.post("/api/profiles/editme/params", json={"updated": {"--temp": ""}})
    assert r.status_code == 200, r.text
    data = _read_yaml(path)
    assert "--temp" not in data


def test_update_profile_params_noop_does_not_rewrite_file(profiles_api):
    """Click-in-and-out with no edit must NOT rewrite the YAML: status is
    'unchanged' AND --top-k keeps its int form (string-normalized comparison)."""
    client, path = profiles_api

    before_text = path.read_text()
    r = client.post("/api/profiles/editme/params", json={
        # identical values as on disk; '--top-k': '50' vs YAML int 50 must be a no-op
        "updated": {"-c": "262144", "--temp": "0.9", "--top-k": "50"},
    })
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "unchanged"
    # File byte-for-byte untouched — no re-dump, so quote style can't churn.
    assert path.read_text() == before_text


def test_update_profile_params_changes_only_the_requested_yaml_line(profiles_api):
    client, path = profiles_api
    before = (
        "-c: '262144'\n"
        "--temp: '0.9'\n"
        "--top-k: 50  # keep this comment\n"
        "# model note stays attached\n"
        "model: org/Test-Model-GGUF:Q8_0\n"
        "tasks:\n"
        "  # lane note stays too\n"
        "  coding:\n"
        "    --temp: '0.7'\n"
    )
    path.write_text(before)

    r = client.post("/api/profiles/editme/params", json={"updated": {"-c": "32768"}})
    assert r.status_code == 200, r.text
    after = path.read_text()
    changed = [(old, new) for old, new in zip(before.splitlines(), after.splitlines()) if old != new]
    assert len(changed) == 1
    assert after.splitlines()[0].startswith("-c:")
    assert "# model note stays attached" in after
    assert "# lane note stays too" in after


def test_update_profile_params_rejects_non_flag_keys(profiles_api):
    client, path = profiles_api

    r = client.post("/api/profiles/editme/params", json={
        "updated": {"model_ref_garbage": "x", "-": "y"},  # no leading '-', or bare '-'
    })
    assert r.status_code == 200, r.text
    data = _read_yaml(path)
    assert "model_ref_garbage" not in data and "-" not in data


def test_update_profile_params_unknown_task_404(profiles_api):
    client, path = profiles_api

    r = client.post("/api/profiles/editme/params", json={"task": "nope-task", "updated": {"--temp": "1"}})
    assert r.status_code == 404


def test_update_profile_params_unknown_profile_404(profiles_api):
    client, path = profiles_api

    r = client.post("/api/profiles/does-not-exist-xyz/params", json={"updated": {"--temp": "1"}})
    assert r.status_code == 404


def test_update_profile_params_path_traversal_rejected(profiles_api):
    """The LAN-safety gate: '..' in the name must never reach the filesystem."""
    client, path = profiles_api

    for evil in ("..%2Fevil", "a/../../x"):  # urlencoded traversal + literal slash-sep attempt
        r = client.post(f"/api/profiles/{evil}/params", json={"updated": {"--temp": "1"}})
        assert r.status_code in (400, 307, 404), f"{evil!r} → {r.status_code}"

# -- strata engine API surfaces --------------------------------------------------

def test_launch_strata_uninstalled_returns_503(tmp_path, monkeypatch):
    import model_manager as mm
    """A strata profile whose repo isn't installed → 503 naming setup (not a 500 crash)."""
    import model_manager_server as srv
    from fastapi.testclient import TestClient

    cfg = tmp_path / "cfg"
    mgr = mm.ModelManager(config_dir=cfg)
    mgr.save_profile(mm.ModelProfile(
        name="strata-x", model="some/model", engine="strata",
        strata={"dir": str(tmp_path / "not-installed")},
    ))
    monkeypatch.setattr(srv, "mm", mgr)

    with TestClient(srv.app) as c:
        r = c.post("/api/launch", json={"profile": "strata-x"})
        assert r.status_code == 503, r.text
        assert "setup.sh" in r.json()["detail"]


def test_profiles_rows_carry_engine_and_null_estimates(tmp_path, monkeypatch):
    import model_manager as mm
    import model_manager_server as srv
    from fastapi.testclient import TestClient

    cfg = tmp_path / "cfg"
    mgr = mm.ModelManager(config_dir=cfg)
    mgr.save_profile(mm.ModelProfile(
        name="strata-x", model="some/model", engine="strata", strata={"dir": "/opt/Strata"}))
    monkeypatch.setattr(srv, "mm", mgr)

    with TestClient(srv.app) as c:
        rows = c.get("/api/profiles").json()["profiles"]
        row = next(r for r in rows if r["name"] == "strata-x")
        assert row["engine"] == "strata"
        assert row["vram_est_gb_per_gpu"] is None
        assert row["kv_cache_gb"] is None


def test_strata_row_never_carries_hf_download_state(tmp_path, monkeypatch):
    """Strata owns its files (setup.sh → Strata-data). The HF download registry must not
    attach to a strata profile — an informational model string produced a repo-id ERROR +
    Retry button and poisoned `cached`, which read as 'launch blocked' in the dashboard."""
    import model_manager as mm
    import model_manager_server as srv
    from fastapi.testclient import TestClient

    cfg = tmp_path / "cfg"
    mgr = mm.ModelManager(config_dir=cfg)
    info_ref = "Qwen/Qwen3.8-Flash-Next-GGUF (IQ3_XXS via Strata setup v0.1.39)"  # not a valid repo id — on purpose
    mgr.save_profile(mm.ModelProfile(
        name="strata-x", model=info_ref, engine="strata", strata={"dir": "/opt/Strata"}))
    monkeypatch.setattr(srv, "mm", mgr)

    class DeadDL:  # every llama lookup says 'not cached'; get_all_states returns a stale error entry
        def is_model_cached(self, ref): return False
        def get_all_states(self):
            return {info_ref: {"status": "error", "error": "Repo id must use alphanumeric chars..."}}

    monkeypatch.setattr(srv, "download_mgr", DeadDL())
    with TestClient(srv.app) as c:
        for url in ("/api/profiles", "/api/profiles/strata-x"):
            body = c.get(url).json()
            row = body["profiles"][0] if "profiles" in body else body
            assert row["cached"] is True, f"{url}: strata rows must read ready, not download-error"
            assert row["download"].get("status") != "error", url

        # llama profiles keep the old semantics: uncached + error entry surfaces unchanged
        mgr.save_profile(mm.ModelProfile(name="llama-y", model=info_ref))
        r = c.get("/api/profiles/llama-y").json()
        assert r["cached"] is False and r["download"]["status"] == "error"


def test_cmdline_is_strata_server():
    """Matcher must hit the real run-script shape (exec .venv/bin/python serve/server.py)
    and reject unrelated python — same narrowness bar as _cmdline_is_llama_server."""
    import model_manager as mm
    M = mm.ModelManager
    assert M._cmdline_is_strata_server(
        ["/home/u/Strata/.venv/bin/python", "/home/u/Strata/serve/server.py",
         "--engine", "strata", "--config", "/home/u/Strata/strata-iq3_xxs.json", "--port", "8080"])
    assert M._cmdline_is_strata_server(["strata", "--pack", "/x/pack"])   # native exe, bare
    assert not M._cmdline_is_strata_server(["python", "-m", "http.server"])
    assert not M._cmdline_is_strata_server([])


def test_adopts_external_strata_with_engine_key(tmp_path, monkeypatch):
    """An out-of-band Strata serve on our port must be adopted AND stamped engine:strata —
    otherwise stop() gives it llama SIGTERM semantics and KV math runs on nonsense."""
    import json as _json
    import model_manager as mm
    sleep_script = tmp_path / "sleeper.py"
    sleep_script.write_text("import time\ntime.sleep(360)\n")
    argv = [sys.executable, str(sleep_script), "/opt/Strata/serve/server.py",
            "--engine", "strata", "--port", "18975"]
    proc = subprocess.Popen(argv, start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
        monkeypatch.setattr(mgr, "pid_file", tmp_path / ".pid")
        monkeypatch.setattr(mgr, "state_file", tmp_path / ".state.json")
        monkeypatch.setattr(type(mgr), "port", property(lambda self: 18975))
        # conftest pins _find_external_llama_server to None for isolation — opt back in (adoption tests' pattern)
        orig = mm.ModelManager._orig_find_external_llama_server
        mgr._find_external_llama_server = orig.__get__(mgr, type(mgr))

        assert mgr._adopt_external_if_present() is True
        state = _json.loads((tmp_path / ".state.json").read_text())
        assert state["pid"] == proc.pid
        assert state["engine"] == "strata"
    finally:
        try:
            os.kill(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            pass


def test_strata_launch_after_adoption_reports_already_running(tmp_path, monkeypatch):
    """Double-launch guard must cover strata too (single PID slot == engine exclusivity)."""
    import model_manager as mm
    sleep_script = tmp_path / "sleeper.py"
    sleep_script.write_text("import time\ntime.sleep(360)\n")
    argv = [sys.executable, str(sleep_script), "/opt/Strata/serve/server.py", "--port", "18976"]
    proc = subprocess.Popen(argv, start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        mgr = mm.ModelManager(config_dir=tmp_path / "cfg")
        monkeypatch.setattr(mgr, "pid_file", tmp_path / ".pid")
        monkeypatch.setattr(mgr, "state_file", tmp_path / ".state.json")
        monkeypatch.setattr(type(mgr), "port", property(lambda self: 18976))
        orig = mm.ModelManager._orig_find_external_llama_server
        mgr._find_external_llama_server = orig.__get__(mgr, type(mgr))

        sdir = tmp_path / "Strata"
        (sdir / ".venv").mkdir(parents=True)
        run = sdir / "run-iq3_xxs.sh"; run.write_text("#!/bin/sh\n")
        mgr.save_profile(mm.ModelProfile(name="st", model="m", engine="strata", strata={"dir": str(sdir)}))

        assert mgr._adopt_external_if_present() is True   # port holder visible to MM first

        spawned: list = []
        real_popen = subprocess.Popen                    # recording passthrough — adoption's own check_output still works
        monkeypatch.setattr(mm.subprocess, "Popen", lambda *a, **k: (spawned.append(a), real_popen(*a, **k))[1])
        assert mgr.launch(profile_name="st") is None     # adopted external holds the port → refuse
        assert not spawned                                # nothing was Popen'd
    finally:
        try:
            os.kill(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            pass


def test_params_endpoint_routes_strata_profile_to_engine_config(tmp_path, monkeypatch):
    """POST /params on a strata row must edit strata-<model>.json, not the YAML."""
    import json

    import model_manager as mm_mod
    import model_manager_server as srv
    from fastapi.testclient import TestClient

    sdir = tmp_path / "Strata"
    (sdir / ".venv").mkdir(parents=True)
    cfg_path = sdir / "strata-x.json"
    cfg_path.write_text(json.dumps({
        "exe": "/x/strata", "args": ["--max-context", "131072", "--kv", "int8"],
        "port": 8080, "gpu": [0], "layer_split": "auto",
    }))
    script = sdir / "run-x.sh"
    script.write_text('#!/bin/sh\nexec python serve/server.py --engine strata --config "%s"\n' % cfg_path)
    script.chmod(0o755)

    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    monkeypatch.setattr(srv.mm, "profiles_dir", profile_dir)
    yaml_path = profile_dir / "strx.yaml"
    yaml_path.write_text(yaml.safe_dump({"engine": "strata", "model": "info",
                                         "strata": {"dir": str(sdir), "script": str(script)}}))
    before_yaml = yaml_path.read_text()

    with TestClient(srv.app) as c:
        # GET surfaces the engine args as params (editor fills in)
        row = c.get("/api/profiles/strx").json()
        assert row["engine"] == "strata"
        assert row["params"]["--max-context"] == "131072"
        assert row["params"]["--gpu"] == "0"
        assert row["strata_script"].endswith("run-x.sh")

        r = c.post("/api/profiles/strx/params", json={"updated": {"--gpu": "0,1"}, "removed": []})
        assert r.status_code == 200
        assert r.json()["params"]["--gpu"] == "0,1"
        assert json.loads(cfg_path.read_text())["gpu"] == [0, 1]
        assert yaml_path.read_text() == before_yaml

        # task lanes are llama-only
        r = c.post("/api/profiles/strx/params", json={"updated": {}, "task": "coding"})
        assert r.status_code == 400
