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
    assert set(data.keys()) == {"gpus", "history"}
    assert len(data["gpus"]) == 2
    g = data["gpus"][0]
    for key in ("index", "name", "total_gb", "free_gb", "util_pct", "temp_c"):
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
    from model_manager_server import STATIC_DIR
    served = client.get("/").text
    on_disk = (STATIC_DIR / "index.html").read_text()
    assert served == on_disk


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
