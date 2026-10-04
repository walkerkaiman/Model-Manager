"""Backend tests for the Model Manager web dashboard.

Covers:
- model_manager.query_gpus(): nvidia-smi parsing + graceful fallback
- GET /api/gpus: JSON shape + server-side history accumulation
- GET /: serves the dashboard HTML (references static assets)
- static file serving: /static/app.js, /static/styles.css
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager  # noqa: E402
from model_manager_server import app  # noqa: E402


# -- query_gpus() -------------------------------------------------------------

FAKE_SMI = b"""0, NVIDIA GeForce RTX 3090, 24576 MiB, 4824 MiB, 22 %, 76
1, NVIDIA GeForce RTX 3090, 24576 MiB, 1976 MiB, 43 %, 62
"""


def _fake_check_output(cmd, **kw):
    assert "nvidia-smi" in cmd[0] or cmd[0].endswith("nvidia-smi")
    return FAKE_SMI


def test_query_gpus_parses_nvidia_smi(monkeypatch):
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
    assert g1["index"] == 1
    assert g1["free_gb"] == pytest.approx(1976 / 1024)
    assert g1["util_pct"] == 43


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
    for key in ("index", "name", "total_gb", "free_gb", "util_pct", "temp_c", "kv_cache_gb"):
        assert key in g, f"missing key {key}"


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
    from model_manager_server import STATIC_DIR, _asset_ver
    served = client.get("/").text
    on_disk = (STATIC_DIR / "index.html").read_text()
    for name in ("styles.css", "app.js"):
        assert f"/static/{name}?v={_asset_ver(name)}" in served
        assert f"/static/{name}?" not in on_disk  # disk file stays unversioned
    # Strip the version tokens and it must equal the on-disk source byte-for-byte.
    import re as _re
    stripped = _re.sub(r"\?v=\d+", "", served)
    assert stripped == on_disk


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
        "params": {"--ctx-size": "131072"},  # kv-offload default → 0 (RAM)
    }))
    try:
        profiles = client.get("/api/profiles").json()["profiles"]
        kvprof = next(p for p in profiles if p["name"] == "kvprof")
        assert "kv_cache_gb" in kvprof
        # default kv-offload → KV spills to RAM → reported as 0
        assert kvprof["kv_cache_gb"] == 0
    finally:
        (profile_dir / "kvprof.yaml").unlink(missing_ok=True)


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
