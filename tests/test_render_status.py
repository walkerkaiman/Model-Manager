"""Tests for the local render dashboard status plumbing."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager_server  # noqa: E402
from render_status import read_status, update_section  # noqa: E402


def test_render_status_update_merges_and_caps_events(tmp_path: Path) -> None:
    p = tmp_path / "render-status.json"

    update_section("mesh", {"stage": "mesh"}, path=p, events=["start"])
    doc = read_status(p)
    assert doc["mesh"]["stage"] == "mesh"
    assert doc["mesh"]["events"][-1]["message"] == "start"

    update_section(
        "clip",
        {"state": "running"},
        path=p,
        events=["one", "two", "three", "four", "five", "six"],
    )
    update_section("mesh", {"stage": "rigging"}, path=p, events=["done"])

    doc = read_status(p)
    assert doc["clip"]["state"] == "running"
    assert len(doc["clip"]["events"]) == 5
    assert doc["clip"]["events"][-1]["message"] == "six"
    assert doc["mesh"]["stage"] == "rigging"
    assert [e["message"] for e in doc["mesh"]["events"]] == ["start", "done"]


def test_render_monitor_refresh_aggregates_fake_services(monkeypatch, tmp_path: Path) -> None:
    import render_monitor
    import render_status

    status_file = tmp_path / "render-status.json"
    monkeypatch.setenv("RENDER_STATUS_PATH", str(status_file))
    monkeypatch.setattr(render_monitor, "COMFYUI_BASE", "http://comfy.test")
    monkeypatch.setattr(render_monitor, "KREA2_STUDIO_BASE", "http://krea2.test")
    monkeypatch.setattr(render_monitor, "CLIP_MAKER_BASE", "http://clip.test")
    monkeypatch.setattr(render_monitor, "query_gpus", lambda: [
        {"name": "fake-gpu", "util": 77, "vram_total": 24 * 1024**3, "vram_free": 4 * 1024**3},
    ])
    monkeypatch.setattr(render_monitor, "_spacewalk_state", lambda healthy: {
        "active": True, "payload": "bash /tmp/render.sh", "log_path": "/tmp/latest.log",
        "last_done": False, "llm_healthy": healthy, "updated_at": "now",
    })

    payloads = {
        "http://comfy.test/system_stats": {
            "devices": [{"name": "comfy-gpu", "util": 88, "vram_total": 24 * 1024**3, "vram_free": 6 * 1024**3}],
        },
        "http://comfy.test/queue": {"queue_running": [[1]], "queue_remaining": 2},
        "http://comfy.test/history?max_items=1": {
            "job": {"outputs": [{"images": [{"subfolder": "output", "filename": "frame.png"}]}]},
        },
        "http://krea2.test/api/status": {
            "comfy_up": True, "expanded": False, "expander_up": False,
            "vram_ok": True, "free_gi": 20, "used_gi": 2,
        },
        "http://krea2.test/api/jobs": [
            {
                "id": "render", "state": "rendering", "lora": "dotmatrix",
                "variants": [
                    {"state": "done", "image": "/renders/render_0.png"},
                    {"state": "rendering", "image": None},
                ],
            },
            {"id": "old", "state": "done", "lora": "old", "variants": [{"image": "/renders/old.png"}]},
        ],
        "http://krea2.test/api/loras": [{"name": "dotmatrix"}],
        "http://clip.test/api/render/requests": [
            {
                "id": "clip",
                "state": "video_running",
                "updated_at": "2026-12-19T00:00:00+00:00",
                "active_video_run_id": "video-run",
                "video_progress": {"percent": 42},
            }
        ],
    }

    def fake_fetch_json(url, timeout=0.0):
        if url in payloads:
            return True, payloads[url], None
        return False, None, f"missing {url}"

    monkeypatch.setattr(render_monitor, "_fetch_json", fake_fetch_json)

    class FakeMM:
        def status(self):
            return {
                "running": True, "healthy": True, "profile": "strata",
                "model": "model.gguf", "task": "chat", "engine": "strata", "pid": 123,
            }

    doc = render_monitor.refresh_render_status(FakeMM())

    assert doc["llm"]["profile"] == "strata"
    assert doc["llm"]["gpu_util_pct"] == 77
    assert doc["comfy"]["server_up"] is True
    assert doc["comfy"]["queue_running"] == 1
    assert doc["comfy"]["queue_remaining"] == 2
    assert doc["comfy"]["last_artifact"] == "output/frame.png"
    assert doc["krea2"]["server_up"] is True
    assert doc["krea2"]["comfy_up"] is True
    assert doc["krea2"]["active_job_id"] == "render"
    assert doc["krea2"]["queue_len"] == 2
    assert doc["krea2"]["last_artifact"] == "/renders/render_0.png"
    assert doc["krea2"]["lora_used"] == "dotmatrix"
    assert doc["krea2"]["registry_size"] == 1
    assert doc["clip"]["active_request_id"] == "clip"
    assert doc["clip"]["state"] == "video_running"
    assert doc["clip"]["video_progress_pct"] == 42
    assert doc["spacewalk"]["active"] is True
    assert doc["spacewalk"]["payload"] == "bash /tmp/render.sh"
    assert read_status(status_file)["comfy"]["last_artifact"] == "output/frame.png"


def test_api_render_status_is_read_only_aggregate(monkeypatch) -> None:
    seen = {}

    def fake_refresh(mm):
        seen["mm"] = mm
        return {
            "updated_at": "now",
            "spacewalk": {"active": True, "payload": "render"},
            "llm": {"healthy": False},
            "comfy": {"server_up": True},
            "krea2": {"server_up": True},
            "mesh": {},
            "clip": {},
        }

    monkeypatch.setattr(model_manager_server, "refresh_render_status", fake_refresh)
    with TestClient(model_manager_server.app) as client:
        r = client.get("/api/render-status")

    assert r.status_code == 200
    assert seen["mm"] is model_manager_server.mm
    assert r.json()["spacewalk"]["active"] is True
    assert r.json()["comfy"]["server_up"] is True


def test_unchanged_status_is_not_rewritten(tmp_path: Path) -> None:
    """The dashboard refreshes every 5 s; that must not mean a disk write every 5 s."""
    import os

    p = tmp_path / "render-status.json"
    update_section("llm", {"profile": "a", "gpu_util_pct": 1, "updated_at": "t1"}, path=p)
    first = p.stat().st_ino  # every write replaces the file
    doc = update_section("llm", {"profile": "a", "gpu_util_pct": 90, "updated_at": "t2"}, path=p)
    assert p.stat().st_ino == first
    assert doc["llm"]["gpu_util_pct"] == 90  # the caller still gets live numbers
    update_section("llm", {"profile": "b"}, path=p)
    assert read_status(p)["llm"]["profile"] == "b"
    second = p.stat().st_ino
    os.utime(p, (0, 0))  # old file: refresh it so readers can tell we are alive
    update_section("llm", {"profile": "b"}, path=p)
    assert p.stat().st_ino != second


def test_spacewalk_is_the_script_running_not_any_mention_of_it(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    import render_monitor

    monkeypatch.setattr(render_monitor, "SPACEWALK_LOG_DIR", tmp_path)
    script = tmp_path / "gpu-spacewalk.sh"
    script.write_text("sleep 30; :\n")
    mention = subprocess.Popen(["bash", "-c", "sleep 30; : gpu-spacewalk.sh"])
    try:
        assert render_monitor._spacewalk_state(True)["active"] is False
        real = subprocess.Popen(["bash", str(script)])
        try:
            assert render_monitor._spacewalk_state(True)["active"] is True
        finally:
            real.kill()
            real.wait()
    finally:
        mention.kill()
        mention.wait()
