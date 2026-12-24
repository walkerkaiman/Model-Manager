"""Web frontend for the llama.cpp Model Manager.

Serves the dashboard (static/) and its JSON API.

Run:
    python3 model_manager_server.py
Then open: http://localhost:8081
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
import threading
import time
from typing import Any, Optional, Union
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from pydantic import BaseModel, Field

from model_manager import (
    ModelManager,
    ModelProfile,
    BusyError,
    PROJECT_ROOT,
    estimate_profile_vram,
    find_dflash_addon,
    parse_cuda_devices,
    profile_kv_gb,
    query_gpus,
    query_gpu_memory_breakdown,
    _explicit_kv_offload,
    strata_config_params,
    _resolve_strata_script,
    strata_dir,
)
from render_monitor import refresh_render_status
from model_downloader import DownloadManager
from llama_params import param_registry
from tools_integration import mount_tools

app = FastAPI(title="Model Manager")
mm = ModelManager()
download_mgr = DownloadManager(mm)


def _prefetch_uncached_models() -> None:
    """Start background downloads for every profile model that isn't cached.

    Called once on server startup when ``auto_download`` is enabled in the
    global config.  Each ``start_download`` returns immediately (work runs
    in a daemon thread), so this loop is effectively instantaneous.
    """
    try:
        for name in mm.list_profiles():
            try:
                p = mm.load_profile(name)
                if getattr(p, "engine", "llama") == "strata":
                    continue  # Strata models are installed by ./setup.sh into Strata-data, not the HF cache; MM must never pull them with huggingface_hub.
                model = p.model
                if model and not mm.is_model_cached(model):
                    download_mgr.start_download(model)
            except Exception:
                continue  # skip profiles that fail to load
    except Exception:
        pass  # never block server startup on prefetch


@app.on_event("startup")
async def _startup_prefetch() -> None:
    """Pre-download uncached profile models on server startup."""
    if mm.auto_download and not os.environ.get("MODEL_MANAGER_NO_PREFETCH"):
        await asyncio.to_thread(_prefetch_uncached_models)

MONITOR_INTERVAL_S = 3.0
_monitor_stop = threading.Event()


def _monitor() -> None:
    """Watch both models, whether or not a tab is open (see ModelManager.check)."""
    while not _monitor_stop.wait(MONITOR_INTERVAL_S):
        for m in mm.slots():
            try:
                m.check()
            except Exception as e:  # noqa: BLE001 — one bad look must not end the watch
                print(f"  warning: checking the {m.slot} model failed: {e}")


@app.on_event("startup")
async def _start_monitor() -> None:
    if not os.environ.get("MODEL_MANAGER_NO_MONITOR"):
        _monitor_stop.clear()
        threading.Thread(target=_monitor, name="model-monitor", daemon=True).start()


@app.on_event("shutdown")
async def _stop_monitor() -> None:
    _monitor_stop.set()


# -- Static dashboard assets --------------------------------------------------

STATIC_DIR = PROJECT_ROOT / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _llm_url() -> str:
    """Where tools reach the model this manager serves (0.0.0.0 → loopback)."""
    host = mm.host if mm.host not in (None, "", "0.0.0.0") else "127.0.0.1"
    return f"http://{host}:{mm.port}"


# Hosted tools (Mesh Studio at /sculpt/) — discovered at runtime, optional.
TOOLS = mount_tools(app, mm._config, PROJECT_ROOT, _llm_url)


def _known_host(name: Optional[str]) -> bool:
    """Names that really mean this machine. An IP literal can't be faked by DNS;
    any other name could be a website pointed at 127.0.0.1 (DNS rebinding)."""
    if not name:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    own = socket.gethostname().lower()
    extra = os.environ.get("MODEL_MANAGER_ALLOWED_HOSTS", "").lower().split(",")
    return name.lower() in {"localhost", own, f"{own}.local", *(e.strip() for e in extra if e.strip())}


@app.middleware("http")
async def refuse_other_websites(request, call_next):
    """A page on any website can send requests to localhost. Browsers attach
    Origin to those, so changes are only taken from our own page or from
    non-browser clients (scripts, the WhatsApp plugin), which send none."""
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    changes = request.method not in ("GET", "HEAD", "OPTIONS")
    if not _known_host(urlsplit(f"//{host}").hostname) or (
            changes and origin is not None and urlsplit(origin).netloc != host):
        return JSONResponse({"detail": "Request refused: not from this dashboard"}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def no_store_static(request, call_next):
    """Development dashboard (one user, localhost) — never let the browser hold
    a copy of an asset between reloads. The versioned tags below do most of the
    work; this is belt and suspenders."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _asset_ver(name: str) -> int:
    """Version token for a static asset from (mtime, size) — changes on every
    edit so the versioned tag in index.html busts stale browser copies."""
    st = (STATIC_DIR / name).stat()
    return st.st_mtime_ns ^ (st.st_size << 32) & ((1 << 48) - 1)

# Server-side GPU history (free GB per card) — lets the dashboard chart VRAM
# over time without the browser keeping state across reloads.
HISTORY_CAP = 720  # at 5s polling ≈ 1 hour of samples
GPU_HISTORY: list[dict] = []

# -- Pydantic models ----------------------------------------------------------

class LaunchRequest(BaseModel):
    profile: Optional[str] = None
    model: Optional[str] = None
    extra_params: Optional[dict[str, Any]] = None
    dflash2: bool = False
    # Task mode name (e.g. "coding") — resolved against the profile's
    # `tasks:` section. Required when the profile declares tasks.
    task: Optional[str] = None
    # GPU choice for this launch: "1" / "0,1"; "" = auto-assign; omitted = profile pin.
    cuda_devices: Optional[str] = None
    # Which of the two models this is: "main" (default) or "second".
    slot: Optional[str] = None


def _slot(name: Optional[str]) -> ModelManager:
    if name in (None, "", "main"):
        return mm
    try:
        return mm.in_slot(name)
    except ValueError as e:
        raise HTTPException(400, str(e))


class CreateProfileRequest(BaseModel):
    name: str
    model: str
    description: str = ""
    cuda_devices: Optional[str] = None
    params: dict[str, Any] = {}
    dflash2: bool = False


class DownloadRequest(BaseModel):
    model: str
    cache_dir: Optional[str] = None


# -- API endpoints ------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve index.html with mtime/size version tokens on the asset tags so a
    browser edit-then-reload always picks up fresh CSS/JS (no stale-cache bugs)."""
    html = (STATIC_DIR / "index.html").read_text()
    if not any(t["id"] == "sculpt" and t["available"] for t in TOOLS):
        html = re.sub(r"<!-- tool:sculpt -->.*?<!-- /tool:sculpt -->", "", html, flags=re.S)
    for name in ("styles.css", "app.js"):
        old, new = f"/static/{name}", f"/static/{name}?v={_asset_ver(name)}"
        assert old in html, f"asset tag missing from index.html: {old}"
        html = html.replace(old, new)
    return HTMLResponse(html)


@app.get("/api/gpus")
def get_gpus():
    """Live GPU stats + server-side free-VRAM history for the dashboard.

    Sync (not async) because it shells out to nvidia-smi — a blocking
    subprocess call. FastAPI runs sync handlers in a worker thread so
    the event loop stays responsive.
    """
    gpus = query_gpus()

    # Per running model: KV cache by card, measured memory by card, and its name.
    # `kv` stays the main model's summary for existing callers.
    kv = mm.running_kv_allocation()
    kv_by_gpu: dict[str, float] = {}
    models_on: dict[str, list[dict]] = {}
    for m in mm.slots():
        if not m.is_running():
            continue
        alloc = kv if m is mm else m.running_kv_allocation()
        for idx, gb in ((alloc or {}).get("per_gpu_gb") or {}).items():
            kv_by_gpu[idx] = kv_by_gpu.get(idx, 0.0) + gb
        state = m._read_state() or {}
        name = state.get("profile")
        if name in (None, "external", "inline"):
            name = state.get("model") or "model"
        for idx, gb in m.gpu_memory().items():
            models_on.setdefault(idx, []).append({"slot": m.slot, "name": name, "vram_gb": round(gb, 2)})

    # Per-card split of what actually holds VRAM: llama-server processes vs
    # everything else (desktop, browser, other apps) — from nvidia-smi's
    # compute-apps table. Drives the stacked breakdown on each card's bar.
    mem_split = query_gpu_memory_breakdown()

    if gpus:
        for g in gpus:
            idx = str(g["index"])
            split = mem_split.get(idx) or {}
            g["models"] = models_on.get(idx, [])
            # Our own models if any run here (Strata too), else whatever llama-server holds.
            model_gb = sum(m["vram_gb"] for m in g["models"]) or float(split.get("model_gb", 0.0))
            # KV (from the ctx estimate) is a slice of what llama-server holds;
            # clamp so it can't exceed measured process memory, then derive
            # weights and overhead as residuals — every bar segment below is
            # guaranteed to sum to exactly "used" GB on this card.
            used = max(0.0, g["total_gb"] - g["free_gb"])
            kv_gb = min(float(kv_by_gpu.get(idx, 0.0)), model_gb) if model_gb > 0 else float(kv_by_gpu.get(idx, 0.0))
            weights_gb = max(0.0, model_gb - kv_gb)
            overhead_gb = max(0.0, used - model_gb)
            # nvidia-smi rounds per-app memory to MiB; clamp so segments can't
            # exceed the measured total even under rounding drift.
            seg_total = weights_gb + kv_gb + overhead_gb
            if seg_total > used and used > 0:
                f = used / seg_total
                weights_gb *= f
                kv_gb *= f
                overhead_gb *= f
            g["kv_cache_gb"] = round(kv_gb, 2)
            g["weights_gb"] = round(weights_gb, 2)
            g["overhead_gb"] = round(overhead_gb, 2)
        GPU_HISTORY.append({
            "ts": time.time(),
            "free_gb": [round(g["free_gb"], 2) for g in sorted(gpus, key=lambda g: g["index"])],
        })
        del GPU_HISTORY[:-HISTORY_CAP]
    return {"gpus": gpus, "history": GPU_HISTORY, "kv_summary": kv}


def _cpu_stats():
    """Live CPU utilization + load average + RAM, read straight from /proc.

    No psutil dependency: utilization is a 1-second delta over /proc/stat
    (idle vs total jiffies). Load avg from /proc/loadavg, RAM from /proc/meminfo.
    Sync handler runs in a worker thread so the event loop stays responsive —
    same model as the blocking nvidia-smi call in /api/gpus.
    """
    try:
        def _read_stat():
            with open("/proc/stat") as f:
                parts = f.readline().split()
            vals = [int(x) for x in parts[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle + iowait
            return idle, sum(vals)

        idle1, total1 = _read_stat()
        time.sleep(1.0)
        idle2, total2 = _read_stat()
        dt = total2 - total1
        didle = idle2 - idle1
        cpu_pct = round(100.0 * (dt - didle) / dt, 1) if dt else 0.0

        load_avg = [1.0, 1.0, 1.0]
        try:
            with open("/proc/loadavg") as f:
                la = f.read().split()[:3]
            load_avg = [float(x) for x in la]
        except Exception:
            pass

        cores = os.cpu_count() or 1

        mem = {}
        try:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, _, rest = line.partition(":")
                    bits = rest.strip().split()
                    if bits:
                        info[k] = int(bits[0]) * 1024  # KiB -> bytes
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            used = max(0, total - avail)
            mem = {
                "total_gb": round(total / 1e9, 1),
                "used_gb": round(used / 1e9, 1),
                "pct": round(100.0 * used / total, 1) if total else 0.0,
            }
        except Exception:
            pass

        return {"cpu_pct": cpu_pct, "cores": cores, "load_avg": load_avg, "mem": mem}
    except Exception:
        return {"cpu_pct": 0.0, "cores": os.cpu_count() or 1,
                "load_avg": [0.0, 0.0, 0.0], "mem": {}}


@app.get("/api/cpu")
def get_cpu():
    """Live CPU utilization + load average + RAM for the Resources card."""
    return _cpu_stats()


@app.get("/api/categories")
async def get_categories():
    return {"categories": param_registry.categories, "total": param_registry.total}


@app.get("/api/categories/{category}/params")
async def get_category_params(category: str):
    if category not in param_registry.categories:
        raise HTTPException(404, f"Category not found: {category}")
    return {"category": category, "params": [
        {
            "name": p.primary_name,
            "long_flags": list(p.long_flags),
            "short_flags": list(p.short_flags),
            "arg_type": p.arg_type,
            "is_boolean": p.is_boolean,
            "takes_value": p.takes_value,
            "description": p.description,
            "default": p.default,
            "env_var": p.env_var,
        }
        for p in param_registry.in_category(category)
    ]}


@app.get("/api/profiles")
def get_profiles():
    profiles = mm.list_profiles()
    dl_states = download_mgr.get_all_states()
    result = []
    for name in profiles:
        try:
            p = mm.load_profile(name)
            is_strata = getattr(p, "engine", "llama") == "strata"
            result.append({
                "name": name,
                "model": p.model,
                "engine": getattr(p, "engine", "llama"),
                "cuda_devices": p.cuda_devices,
                "description": p.description,
                # Strata rows expose the engine config's args as `params` — the
                # settings editor edits strata-<model>.json, not the YAML.
                "params": strata_config_params(p) if is_strata else p.params,
                "strata_script": (str(_resolve_strata_script(p.strata.get("dir") or strata_dir(), p.strata.get("script")) or "") if is_strata else ""),
                "dflash2": bool(p.dflash2),
                "bin_override": getattr(p, "bin_override", None) or "",
                "tasks": p.tasks,
                "default_task": p.default_task,
                "vram_est_gb_per_gpu": vram_estimate(p),
                "kv_cache_gb": profile_kv_cache_gb(p),
                **_cache_fields(p, dl_states),
            })
        except Exception as e:
            result.append({"name": name, "error": str(e)})
    return {"profiles": result}


def _cache_fields(p: "ModelProfile", dl_states: dict) -> dict:
    """cached + download keys for a profile row.

    Strata owns its model files (./setup.sh → Strata-data), so the HF cache and
    the download registry never apply — an informational 'model' string would
    otherwise surface as a bogus repo-id error with a Retry button, and readiness
    is really launch-time script resolution (503 from /api/launch). llama rows
    keep the existing semantics byte-for-byte.
    """
    if getattr(p, "engine", "llama") == "strata":
        return {"cached": True, "download": {}}
    dl = dl_states.get(p.model) or {}
    return {"cached": mm.is_model_cached(p.model) or dl.get("status") == "cached", "download": dl}


@app.get("/api/profiles/{name}")
def get_profile(name: str):
    try:
        p = mm.load_profile(name)
        is_strata = getattr(p, "engine", "llama") == "strata"
        dl_states = download_mgr.get_all_states()
        return {
            "name": p.name,
            "model": p.model,
            "engine": getattr(p, "engine", "llama"),
            "cuda_devices": p.cuda_devices,
            "description": p.description,
            "params": strata_config_params(p) if is_strata else p.params,
            "strata_script": (str(_resolve_strata_script(p.strata.get("dir") or strata_dir(), p.strata.get("script")) or "") if is_strata else ""),
            "dflash2": bool(p.dflash2),
            "tasks": p.tasks,
            "default_task": p.default_task,
            "vram_est_gb_per_gpu": vram_estimate(p),
            "kv_cache_gb": profile_kv_cache_gb(p),
            **_cache_fields(p, dl_states),
        }
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:  # invalid profile name
        raise HTTPException(400, str(e))


def profile_kv_cache_gb(p: "ModelProfile") -> Optional[float]:
    """KV cache (GB) this profile puts on the GPU; 0 when --no-kv-offload keeps it in RAM."""
    if getattr(p, "engine", "llama") == "strata":
        return None  # Strata lays out its own memory
    if _explicit_kv_offload(p.params) is False:
        return 0.0
    return round(profile_kv_gb(p.model, p.params), 2) or None


def vram_estimate(p: "ModelProfile") -> Optional[float]:
    """Estimated VRAM (GB) per card for a profile, or None when it can't be told."""
    if getattr(p, "engine", "llama") == "strata":
        return None
    total = estimate_profile_vram(p)
    return round(total / max(1, len(p.cuda_devices or [])), 2) if total > 0 else None


@app.post("/api/profiles")
def create_profile(req: CreateProfileRequest):
    not_flags = [k for k in req.params if not k.startswith("-")]
    if not_flags:  # e.g. "bin" or "engine" would become profile fields that choose what to run
        raise HTTPException(400, f"params takes llama.cpp flags only, not: {', '.join(not_flags)}")
    if req.name in mm.list_profiles():
        raise HTTPException(409, f"Profile already exists: {req.name}")
    try:
        devices = parse_cuda_devices(req.cuda_devices)
    except ValueError as e:
        raise HTTPException(400, str(e))
    p = ModelProfile(
        name=req.name,
        model=req.model,
        description=req.description,
        cuda_devices=devices,
        params=req.params,
        dflash2=req.dflash2,
    )
    try:
        mm.save_profile(p)
    except ValueError as e:  # invalid profile name (path traversal guard)
        raise HTTPException(400, str(e))
    return {"status": "created", "name": req.name}


@app.delete("/api/profiles/{name}")
def delete_profile(name: str):
    try:
        mm.delete_profile(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"status": "deleted", "name": name}


class UpdateProfileParamsRequest(BaseModel):
    # Delta semantics: `updated` sets/overwrites flags (empty-string value removes),
    # `removed` deletes listed flags; applied to the base params or one task lane.
    updated: dict[str, Union[bool, int, float, str, None]] = Field(default_factory=dict)
    removed: Optional[list[str]] = None
    task: Optional[str] = None


@app.post("/api/profiles/{name}/params")
def update_profile_params(name: str, req: UpdateProfileParamsRequest):
    """Apply flag deltas to the base profile or one task lane. Strata rows are
    the exception: their launch parameters live in strata-<model>.json (the run
    script's --config), so their deltas go there instead of the YAML."""
    try:
        engine = getattr(mm.load_profile(name), "engine", "llama")
    except FileNotFoundError:
        raise HTTPException(404, f"Profile not found: {name}")
    except ValueError as e:
        raise HTTPException(400, str(e))
    if engine == "strata":
        if req.task is not None:
            raise HTTPException(400, "Strata profiles have no task lanes")
        try:
            changed, params = mm.update_strata_config_params(name, req.updated, req.removed)
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {
            "status": "updated" if changed else "unchanged",
            "name": name,
            "task": None,
            "params": params,
        }
    try:
        changed, profile = mm.update_profile_params_lines(
            name, req.updated, req.removed, req.task
        )
    except FileNotFoundError:
        raise HTTPException(404, f"Profile not found: {name}")
    except KeyError as e:
        raise HTTPException(404, f"Task {str(e.args[0])!r} not found on profile {name!r}")
    except ValueError as e:
        raise HTTPException(400, str(e))

    target = profile.params if req.task is None else profile.tasks[req.task]
    return {
        "status": "updated" if changed else "unchanged",
        "name": name,
        "task": req.task,
        "params": dict(target),
    }


class DefaultsRequest(BaseModel):
    task: Optional[str] = None
    cuda_devices: Optional[str] = None


@app.post("/api/profiles/{name}/defaults")
def save_defaults(name: str, req: DefaultsRequest):
    """Save the task and GPUs this profile launches with when none are named."""
    try:
        p = mm.save_defaults(name, req.task, req.cuda_devices)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"status": "saved", "default_task": p.default_task, "cuda_devices": p.cuda_devices}


@app.get("/api/fit")
def get_fit(profile: str, task: Optional[str] = None, slot: Optional[str] = None,
            cuda_devices: Optional[str] = None):
    """Would this launch fit in GPU memory right now?"""
    try:
        return _slot(slot).fit(profile, task or None, cuda_devices)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/failure/dismiss")
def dismiss_failure(slot: Optional[str] = None):
    _slot(slot).dismiss_failure()
    return {"status": "dismissed"}


@app.get("/api/downloads")
async def get_downloads():
    return download_mgr.get_all_states()


@app.post("/api/download")
async def start_download(req: DownloadRequest):
    """Start pre-downloading a model's GGUF file(s) to the HF cache."""
    if not req.model or "/" not in req.model:
        raise HTTPException(400, f"Expected a HuggingFace repo ref (org/repo[:file]), got: {req.model!r}")
    try:
        state = download_mgr.start_download(req.model)
    except Exception as e:
        raise HTTPException(500, f"Failed to start download: {e}")
    return state.to_dict()


@app.post("/api/download/cancel")
async def cancel_download(req: DownloadRequest):
    """Request cancellation of an in-progress download."""
    ok = download_mgr.cancel_download(req.model)
    if ok:
        return {"status": "canceled", "model": req.model}
    raise HTTPException(404, f"No active download for: {req.model}")


@app.get("/api/status")
def get_status():
    """The main model at the top level (what single-model callers expect), both under `slots`."""
    slots = [m.status() for m in mm.slots()]
    return {**slots[0], "slots": slots}


@app.post("/api/launch")
def launch(req: LaunchRequest):
    target = _slot(req.slot)
    if target.is_running():
        return {"status": "already_running", "pid": target._read_pid()}
    try:
        proc = target.launch(
            profile_name=req.profile,
            model=req.model,
            extra_params=req.extra_params,
            dflash2=req.dflash2,
            task=req.task,
            cuda_devices=req.cuda_devices,
        )
        if proc is None:  # someone else's launch got there first
            return {"status": "already_running", "pid": target._read_pid()}
        return {"status": "launched", "pid": proc.pid}
    except ValueError as e:
        # Task resolution errors (unknown task, task on a no-tasks profile,
        # missing task on a tasks profile) — client error, not a crash.
        raise HTTPException(400, str(e))
    except BusyError as e:
        # Port held by a live process we can't manage — double-loading would
        # load two models onto one slot. Refuse loudly (see 2026-11-22).
        raise HTTPException(409, str(e))
    except FileNotFoundError as e:  # engine not installed yet — actionable, client-side fixable
        raise HTTPException(503, str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/switch")
def switch(req: LaunchRequest):
    """Stop whatever holds the serve port, then launch the target — atomically.

    The stop-first contract lives in ModelManager.switch(): it validates the
    target BEFORE touching the running server, quiesces the port fully (kill
    lands, strays swept, port rebindable) and only then launches. Clients get
    409 if the port somehow stays busy — never two models on one slot.
    """
    try:
        stopped, proc = _slot(req.slot).switch(
            profile_name=req.profile,
            model=req.model,
            extra_params=req.extra_params,
            dflash2=req.dflash2,
            task=req.task,
            cuda_devices=req.cuda_devices,
        )
        pid = proc.pid if proc else None
        return {"status": "launched", "pid": pid, "stopped_previous": stopped}
    except ValueError as e:
        raise HTTPException(400, str(e))
    except BusyError as e:
        raise HTTPException(409, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/dflash")
async def get_dflash(model: Optional[str] = None):
    """Report whether the given model has a registered DFlash2 draft addon."""
    addon = find_dflash_addon(model or "")
    if addon is None:
        return {"dflash2_available": False}
    return {
        "dflash2_available": True,
        "draft_repo": addon["draft_repo"],
        "draft_quant": addon.get("draft_quant"),
        "draft_hf": addon["draft_hf"],
    }


@app.post("/api/stop")
def stop(force: bool = False, slot: Optional[str] = None):
    result = _slot(slot).stop(force=force)
    return {"status": "stopped" if result else "not_running"}


@app.get("/api/logs")
def get_logs(lines: int = 60, slot: Optional[str] = None):
    """Tail of the CURRENT launch log — what to read when a load dies."""
    return _slot(slot).tail_log(max(1, min(lines, 500)))


@app.get("/api/logs/history")
def get_logs_history():
    """Rotated per-launch logs (newest first)."""
    return {"logs": mm.list_log_history()}


@app.get("/api/logs/history/{name}")
def get_logs_history_tail(name: str, lines: int = 200):
    try:
        return mm.tail_log_history(name, max(1, min(lines, 2000)))
    except ValueError:
        raise HTTPException(400, "invalid log name")
    except FileNotFoundError:
        raise HTTPException(404, "no such log")


@app.get("/api/tools")
async def get_tools():
    """Tools hosted in this dashboard and whether each one mounted."""
    return TOOLS


_render_lock = threading.Lock()


@app.get("/api/render-status")
async def get_render_status():
    """Aggregated, read-only render-stack status."""
    def _run() -> dict:
        with _render_lock:
            return refresh_render_status(mm)

    return await asyncio.to_thread(_run)


@app.get("/api/config")
async def get_config():
    return {
        "llama_bin": mm.llama_bin,
        "dflash2_bin": mm.dflash2_bin,
        "host": mm.host,
        "port": mm.port,
    }


def resolve_port() -> int:
    """Server port from MODEL_MANAGER_PORT, defaulting to 8081."""
    return int(os.environ.get("MODEL_MANAGER_PORT", "8081"))


def resolve_host() -> str:
    """Address to listen on. This machine only, unless MODEL_MANAGER_HOST opens it
    up (0.0.0.0 = whole network): there is no login, and launching runs programs."""
    return os.environ.get("MODEL_MANAGER_HOST", "127.0.0.1")


def main() -> None:
    uvicorn.run(app, host=resolve_host(), port=resolve_port())


if __name__ == "__main__":
    main()
