"""Poll the local render stack and build the dashboard render-status payload."""
from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import render_status
from model_manager import _cmdline, query_gpus

COMFYUI_BASE = os.environ.get("COMFYUI_BASE", "http://127.0.0.1:8188")
KREA2_STUDIO_BASE = os.environ.get("KREA2_STUDIO_BASE", "http://127.0.0.1:8768")
CLIP_MAKER_BASE = os.environ.get("CLIP_MAKER_BASE", "http://127.0.0.1:8193")
HTTP_TIMEOUT = float(os.environ.get("RENDER_MONITOR_TIMEOUT", "1.5"))
SPACEWALK_LOG_DIR = Path(os.environ.get("GPU_SPACEWALK_LOG_DIR") or (Path.home() / ".local/state/gpu-spacewalk"))
_PAYLOAD_RE = re.compile(r"payload:\s*(.+)")
_DONE_RE = re.compile(r"^=== spacewalk done")

_cache: dict[str, tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _cached_json(url: str, ttl: float) -> tuple[bool, Any, str | None]:
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(url)
        if hit and now - hit[0] < ttl:
            return True, hit[1], None
    ok, data, err = _fetch_json(url)
    if ok:
        with _cache_lock:
            _cache[url] = (now, data)
    return ok, data, err


def _fetch_json(url: str, timeout: float = HTTP_TIMEOUT) -> tuple[bool, Any, str | None]:
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        return True, json.loads(raw.decode("utf-8", errors="replace")), None
    except (urllib.error.URLError, TimeoutError, socket.timeout, ValueError, OSError) as exc:
        return False, None, str(exc)


def _bytes_to_gib(value: Any) -> float:
    try:
        return round(float(value) / (1024**3), 2)
    except (TypeError, ValueError):
        return 0.0


def _device_totals(devices: list[dict]) -> dict:
    util = 0
    used_gib = 0.0
    total_gib = 0.0
    for dev in devices or []:
        util = max(util, int(dev.get("util") or 0))
        total_gib += _bytes_to_gib(dev.get("vram_total"))
        used_gib += _bytes_to_gib((dev.get("vram_total") or 0) - (dev.get("vram_free") or 0))
    return {"gpu_util_pct": util, "gpu_mem_used_gb": round(used_gib, 2), "gpu_mem_total_gb": round(total_gib, 2)}


def _last_comfy_artifact(history: Any) -> str | None:
    if not isinstance(history, dict):
        return None
    for entry in reversed(list(history.values())):
        if not isinstance(entry, dict):
            continue
        for output in entry.get("outputs") or []:
            if not isinstance(output, dict):
                continue
            for img in output.get("images") or []:
                if not isinstance(img, dict):
                    continue
                parts = [str(img.get(k) or "") for k in ("subfolder", "filename")]
                path = "/".join(p for p in parts if p)
                if path:
                    return path
    return None


def _spacewalk_state(llm_healthy: bool) -> dict:
    active = False
    payload = None
    log_path = SPACEWALK_LOG_DIR / "latest.log"
    # The script itself as program or as bash's first argument; a command line
    # that only mentions its name (an editor, a grep) is not a spacewalk.
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if any(os.path.basename(a) == "gpu-spacewalk.sh" for a in _cmdline(int(pid))[:2]):
            active = True
            break

    try:
        for line in log_path.read_text(errors="replace").splitlines()[-200:]:
            m = _PAYLOAD_RE.search(line)
            if m:
                payload = m.group(1).strip()
    except OSError:
        pass

    last_done = False
    try:
        last_done = any(_DONE_RE.match(line) for line in log_path.read_text(errors="replace").splitlines()[-5:])
    except OSError:
        pass

    return {
        "active": bool(active),
        "payload": payload,
        "log_path": str(log_path),
        "last_done": last_done and not active,
        "llm_healthy": bool(llm_healthy),
        "updated_at": _now(),
    }


def _llm_section(status: dict, gpus: list[dict]) -> dict:
    return {
        "profile": status.get("profile"),
        "model": status.get("model"),
        "task": status.get("task"),
        "engine": status.get("engine"),
        "running": bool(status.get("running")),
        "healthy": bool(status.get("healthy")),
        "pid": status.get("pid"),
        **_device_totals(gpus),
        "updated_at": _now(),
    }


def _comfy_section() -> tuple[dict, list[dict]]:
    stats_ok, stats, _ = _cached_json(f"{COMFYUI_BASE}/system_stats", 5.0)
    queue_ok, queue, _ = _cached_json(f"{COMFYUI_BASE}/queue", 5.0)
    hist_ok, history, _ = _cached_json(f"{COMFYUI_BASE}/history?max_items=1", 5.0)
    server_up = stats_ok or queue_ok or hist_ok
    devices = stats.get("devices", []) if isinstance(stats, dict) else []
    queue_remaining = queue.get("queue_remaining") if isinstance(queue, dict) else None
    queue_running = queue.get("queue_running") if isinstance(queue, dict) else []
    section = {
        "server_up": server_up,
        "base_url": COMFYUI_BASE,
        "queue_remaining": queue_remaining if isinstance(queue_remaining, int) else (len(queue_running) if queue_ok else 0),
        "queue_running": len(queue_running or []),
        "last_artifact": _last_comfy_artifact(history),
        **_device_totals(devices),
        "updated_at": _now(),
    }
    return section, []


def _krea2_section() -> tuple[dict, list[dict]]:
    ok, status, err = _cached_json(f"{KREA2_STUDIO_BASE}/api/status", 10.0)
    jobs_ok, jobs, _ = _cached_json(f"{KREA2_STUDIO_BASE}/api/jobs", 10.0)
    lora_ok, loras, _ = _cached_json(f"{KREA2_STUDIO_BASE}/api/loras", 30.0)
    registry_size = None
    if isinstance(loras, list):
        registry_size = len(loras)
    elif isinstance(loras, dict):
        registry_size = len(loras.get("loras") or [])

    active_job = None
    active_variant = 0
    last_job = None
    if isinstance(jobs, list):
        for job in jobs:
            if not isinstance(job, dict):
                continue
            state = str(job.get("state") or "")
            variants = job.get("variants") or []
            if state in {"queued", "expanding", "rendering"} and active_job is None:
                active_job = job
                active_variant = sum(
                    1 for v in variants
                    if isinstance(v, dict) and str(v.get("state") or "") == "rendering"
                )
            if last_job is None:
                last_job = job

    last_artifact = None
    lora_used = None
    if isinstance(last_job, dict):
        lora_used = last_job.get("lora")
        for variant in reversed(last_job.get("variants") or []):
            if isinstance(variant, dict) and variant.get("image"):
                last_artifact = variant["image"]
                break

    section = {
        "server_up": ok,
        "base_url": KREA2_STUDIO_BASE,
        "comfy_up": bool(status.get("comfy_up")) if isinstance(status, dict) else False,
        "expanded": bool(status.get("expanded")) if isinstance(status, dict) else False,
        "expander_up": bool(status.get("expander_up")) if isinstance(status, dict) else False,
        "vram_ok": bool(status.get("vram_ok")) if isinstance(status, dict) else False,
        "free_gi": status.get("free_gi") if isinstance(status, dict) else None,
        "used_gi": status.get("used_gi") if isinstance(status, dict) else None,
        "active_job_id": active_job.get("id") if isinstance(active_job, dict) else None,
        "active_state": active_job.get("state") if isinstance(active_job, dict) else None,
        "queue_len": (1 if active_job else 0) + active_variant,
        "last_job_id": last_job.get("id") if isinstance(last_job, dict) else None,
        "last_state": last_job.get("state") if isinstance(last_job, dict) else None,
        "last_artifact": last_artifact,
        "lora_used": lora_used,
        "registry_size": registry_size,
        "jobs_ok": jobs_ok,
        "error": None if ok else err,
        "updated_at": _now(),
    }
    return section, []


_CLIP_ACTIVE_STATES = {
    "frames_queued",
    "frames_running",
    "video_queued",
    "video_running",
    "beat_rerender_queued",
    "beat_rerender_running",
}


def _clip_section() -> tuple[dict, list[dict]]:
    ok, requests, err = _cached_json(f"{CLIP_MAKER_BASE}/api/render/requests", 5.0)
    active = None
    latest = None
    latest_updated = ""
    if isinstance(requests, list):
        for request in requests:
            if not isinstance(request, dict):
                continue
            updated = str(request.get("updated_at") or "")
            if not latest or updated >= latest_updated:
                latest, latest_updated = request, updated
            if not active and str(request.get("state") or "") in _CLIP_ACTIVE_STATES:
                active = request

    progress = active.get("video_progress") if isinstance(active, dict) else None
    percent = progress.get("percent") if isinstance(progress, dict) else None
    section = {
        "server_up": ok,
        "base_url": CLIP_MAKER_BASE,
        "active_request_id": active.get("id") if isinstance(active, dict) else None,
        "last_request_id": latest.get("id") if isinstance(latest, dict) else None,
        "state": (active or latest or {}).get("state"),
        "video_progress_pct": int(percent) if isinstance(percent, (int, float)) else None,
        "active_video_run_id": active.get("active_video_run_id") if isinstance(active, dict) else None,
        "error": None if ok else err,
        "updated_at": _now(),
    }
    return section, []


def _changed_event(old: dict | None, new: dict, keys: list[str], label: str) -> list[dict]:
    if old is None:
        return []
    changes = [k for k in keys if old.get(k) != new.get(k)]
    if not changes:
        return []
    return [render_status.event(label, **{k: new.get(k) for k in changes})]


def refresh_render_status(mm) -> dict:
    gpus = query_gpus()
    llm = _llm_section(mm.status(), gpus)
    spacewalk = _spacewalk_state(llm["healthy"])

    doc = render_status.read_status()
    old_comfy = doc.get("comfy") if isinstance(doc.get("comfy"), dict) else None
    old_krea2 = doc.get("krea2") if isinstance(doc.get("krea2"), dict) else None
    old_clip = doc.get("clip") if isinstance(doc.get("clip"), dict) else None
    comfy, comfy_events = _comfy_section()
    krea2, krea2_events = _krea2_section()
    clip, clip_events = _clip_section()
    comfy_events = _changed_event(old_comfy, comfy, ["server_up", "queue_remaining", "queue_running", "last_artifact"], "comfy state") + comfy_events
    krea2_events = _changed_event(old_krea2, krea2, ["server_up", "queue_len", "vram_ok", "free_gi"], "krea2 state") + krea2_events
    clip_events = _changed_event(old_clip, clip, ["server_up", "active_request_id", "state", "video_progress_pct"], "clip state") + clip_events

    return render_status.update_sections(
        {
            "llm": llm,
            "comfy": comfy,
            "krea2": krea2,
            "clip": clip,
            "spacewalk": spacewalk,
        },
        events={
            "comfy": comfy_events[-5:],
            "krea2": krea2_events[-5:],
            "clip": clip_events[-5:],
            "spacewalk": [render_status.event("spacewalk active", payload=spacewalk.get("payload"))] if spacewalk["active"] else [],
        },
    )
