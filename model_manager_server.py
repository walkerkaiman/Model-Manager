"""Web frontend for the llama.cpp Model Manager.

Serves a single-page app where users can:
- Select a profile or enter a custom model name
- Browse all 255 llama serve parameters by category
- Toggle/edit parameters in a UI before launching
- Launch/stop the server and see status in real time

Run:
    python3 model_manager_server.py
Then open: http://localhost:8081
"""

from __future__ import annotations

import json
import os
import re
import asyncio
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from pydantic import BaseModel, Field

from model_manager import (
    ModelManager,
    ModelProfile,
    PortBusyError,
    PROJECT_ROOT,
    DownloadState,
    is_model_cached,
    find_dflash_addon,
    query_gpus,
    query_gpu_memory_breakdown,
    _estimate_kv_cache_gb,
    _explicit_kv_offload,
    strata_config_params,
    _resolve_strata_script,
    strata_dir,
)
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

# -- Static dashboard assets --------------------------------------------------

STATIC_DIR = PROJECT_ROOT / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _llm_url() -> str:
    """Where tools reach the model this manager serves (0.0.0.0 → loopback)."""
    host = mm.host if mm.host not in (None, "", "0.0.0.0") else "127.0.0.1"
    return f"http://{host}:{mm.port}"


# Hosted tools (Mesh Studio at /sculpt/) — discovered at runtime, optional.
TOOLS = mount_tools(app, mm._config, PROJECT_ROOT, _llm_url)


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

# Pre-render the params JSON for the frontend to consume
PARAMS_JSON = json.dumps({
    "categories": param_registry.categories,
    "total": param_registry.total,
    "by_category": {
        cat: [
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
            for p in param_registry.in_category(cat)
        ]
        for cat in param_registry.categories
    },
}, indent=2)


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

    # KV cache currently allocated by the running model, sliced per GPU.
    # running_kv_allocation() returns None when nothing is running, so the
    # dashboard sees kv_cache_gb = 0 / no spill on idle cards.
    kv = mm.running_kv_allocation()
    kv_by_gpu = (kv or {}).get("per_gpu_gb") or {}

    # Per-card split of what actually holds VRAM: llama-server processes vs
    # everything else (desktop, browser, other apps) — from nvidia-smi's
    # compute-apps table. Drives the stacked breakdown on each card's bar.
    mem_split = query_gpu_memory_breakdown()

    if gpus:
        for g in gpus:
            idx = str(g["index"])
            split = mem_split.get(idx) or {}
            model_gb = float(split.get("model_gb", 0.0))
            system_gb = float(split.get("system_gb", 0.0))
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
async def get_profiles():
    profiles = mm.list_profiles()
    dl_states = download_mgr.get_all_states()
    result = []
    for name in profiles:
        try:
            p = mm.load_profile(name)
            is_strata = getattr(p, "engine", "llama") == "strata"
            est_vram = None if is_strata else vram_estimate(p.model, dict(p.params or {}), p.cuda_devices)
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
                "vram_est_gb_per_gpu": est_vram,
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
async def get_profile(name: str):
    try:
        p = mm.load_profile(name)
        is_strata = getattr(p, "engine", "llama") == "strata"
        est_vram = None if is_strata else vram_estimate(p.model, dict(p.params or {}), p.cuda_devices)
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
            "vram_est_gb_per_gpu": est_vram,
            "kv_cache_gb": profile_kv_cache_gb(p),
            **_cache_fields(p, dl_states),
        }
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:  # invalid profile name
        raise HTTPException(400, str(e))


def profile_kv_cache_gb(p: "ModelProfile") -> Optional[float]:
    """Estimated KV-cache size for a profile's model at its requested ctx size.

    Mirrors the launch-time KV strategy: KV spills to RAM by default (so the
    figure only drops to 0 when --no-kv-offload pins it to GPU). Returns None
    when the KV cache can't be estimated (unknown model name).
    """
    if getattr(p, "engine", "llama") == "strata":
        return None  # llama.cpp arch-table math doesn't describe Strata's layout
    params = dict(p.params or {})
    raw_ctx = str(params.get("--ctx-size") or params.get("-c") or "").strip()
    ctx_size = int(raw_ctx) if raw_ctx.isdigit() else 8192
    kv_gb = _estimate_kv_cache_gb(p.model, ctx_size=ctx_size)
    if not isinstance(kv_gb, (int, float)) or kv_gb <= 0:
        return None
    # Launch default is kv-offload ON (spill to RAM); only an explicit
    # --no-kv-offload pins KV to the GPUs. Mirror that resolution here.
    kv_offload = _explicit_kv_offload(params)
    if kv_offload is None:
        kv_offload = True
    if kv_offload:
        # Spills to RAM — doesn't count against per-GPU VRAM on the cards.
        return 0.0
    # --no-kv-offload: pinned to GPU (still split across pinned cards, but
    # the dashboard shows the total KV footprint that must fit on the GPUs).
    return round(kv_gb, 2)


def vram_estimate(model_id: str, params: dict, cuda_devices=None) -> Optional[float]:
    """Per-GPU VRAM estimate (GB) for a profile's model at its own ctx size.

    Weights come from the actual GGUF file in the HF cache when available —
    shared across GPUs via tensor split; KV is estimated with the same GQA-
    derived per-token cost, and both are sized at the context length actually
    requested by the profile's params (`--ctx-size` or `-c`) instead of an 8k
    default. Returns None when nothing can be determined (unknown model name).
    """
    import model_manager as mm_mod

    raw_ctx = str(params.get("--ctx-size") or params.get("-c") or "").strip()
    ctx_size = int(raw_ctx) if raw_ctx.isdigit() else 8192
    est_total = mm_mod.estimate_model_vram(model_id, ctx_size=ctx_size)
    if not isinstance(est_total, (int, float)) or est_total <= 0:
        return None

    # KV strategy mirrors ModelProfile.to_launch_command(): this build spills
    # KV to RAM by default; only an explicit --no-kv-offload pins it to GPUs.
    kv_offload = mm_mod._explicit_kv_offload(params or {})
    if kv_offload is None:
        kv_offload = True
    elif not isinstance(kv_offload, bool):  # YAML/JSON may hand us a truthy scalar
        kv_offload = True

    # When KV spills to RAM it stops counting against VRAM — subtract the KV
    # cache (and its floor) so the figure is what actually lands on each card.
    if kv_offload:
        kv_gb = mm_mod._estimate_kv_cache_gb(model_id, ctx_size=ctx_size)
        est_total = max(0.0, est_total - max(kv_gb, mm_mod.GPU_OVERHEAD_GB))

    # Number of shares the weights spread across. Prefer an explicit tensor-
    # split string; otherwise fall back to how many devices this profile pins.
    n_shares = 1
    split_w = str(params.get("--tensor-split") or "").strip().replace(" ", "")
    if split_w:
        try:
            weights = [float(w) for w in split_w.split(",") if float(w) > 0]
        except ValueError:
            weights = []
        n_shares = len(weights) or n_shares
    elif cuda_devices:
        n_shares = max(1, len(cuda_devices))

    per_gpu = est_total / n_shares
    return round(per_gpu, 2) if per_gpu > 0 else None


@app.post("/api/profiles")
async def create_profile(req: CreateProfileRequest):
    p = ModelProfile(
        name=req.name,
        model=req.model,
        description=req.description,
        cuda_devices=[c.strip() for c in req.cuda_devices.split(",")] if req.cuda_devices else None,
        params=req.params,
        dflash2=req.dflash2,
    )
    try:
        mm.save_profile(p)
    except ValueError as e:  # invalid profile name (path traversal guard)
        raise HTTPException(400, str(e))
    return {"status": "created", "name": req.name}


@app.delete("/api/profiles/{name}")
async def delete_profile(name: str):
    try:
        mm.delete_profile(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"status": "deleted", "name": name}


class UpdateProfileParamsRequest(BaseModel):
    # Delta semantics: `updated` sets/overwrites flags (empty-string value removes),
    # `removed` deletes listed flags; applied to the base params or one task lane.
    updated: dict[str, str] = Field(default_factory=dict)
    removed: Optional[list[str]] = None
    task: Optional[str] = None


@app.post("/api/profiles/{name}/params")
async def update_profile_params(name: str, req: UpdateProfileParamsRequest):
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
    return mm.status()


@app.post("/api/launch")
async def launch(req: LaunchRequest):
    if mm.is_running():
        return {"status": "already_running", "pid": mm._read_pid()}
    try:
        proc = mm.launch(
            profile_name=req.profile,
            model=req.model,
            extra_params=req.extra_params,
            dflash2=req.dflash2,
            task=req.task,
            cuda_devices=req.cuda_devices,
        )
        pid = proc.pid if proc else None
        return {"status": "launched", "pid": pid}
    except ValueError as e:
        # Task resolution errors (unknown task, task on a no-tasks profile,
        # missing task on a tasks profile) — client error, not a crash.
        raise HTTPException(400, str(e))
    except PortBusyError as e:
        # Port held by a live process we can't manage — double-loading would
        # load two models onto one slot. Refuse loudly (see 2026-11-22).
        raise HTTPException(409, str(e))
    except FileNotFoundError as e:  # engine not installed yet — actionable, client-side fixable
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/switch")
async def switch(req: LaunchRequest):
    """Stop whatever holds the serve port, then launch the target — atomically.

    The stop-first contract lives in ModelManager.switch(): it validates the
    target BEFORE touching the running server, quiesces the port fully (kill
    lands, strays swept, port rebindable) and only then launches. Clients get
    409 if the port somehow stays busy — never two models on one slot.
    """
    try:
        stopped, proc = mm.switch(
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
    except PortBusyError as e:
        raise HTTPException(409, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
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
async def stop(force: bool = False):
    result = mm.stop(force=force)
    return {"status": "stopped" if result else "not_running"}


@app.get("/api/logs")
def get_logs(lines: int = 60):
    """Tail of the CURRENT launch log — what to read when a load dies."""
    return mm.tail_log(max(1, min(lines, 500)))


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


@app.get("/api/params-static")
async def get_params_static():
    """Return the static params JSON for the frontend."""
    return JSONResponse(content=json.loads(PARAMS_JSON))


@app.get("/api/tools")
async def get_tools():
    """Tools hosted in this dashboard and whether each one mounted."""
    return TOOLS


@app.get("/api/config")
async def get_config():
    return {
        "llama_bin": mm.llama_bin,
        "dflash2_bin": mm.dflash2_bin,
        "host": mm.host,
        "port": mm.port,
    }


# -- HTML Page (mobile-first, vanilla JS) -------------------------------------

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Model Manager</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0a0a12; color: #e0e0e0; padding: 16px; }
h1 { font-size: 1.5rem; margin-bottom: 4px; }
.subtitle { color: #888; font-size: 0.85rem; margin-bottom: 16px; }
.card { background: #1a1a24; border: 1px solid #2a2a3a; border-radius: 10px; padding: 14px; margin-bottom: 14px; }
.card h2 { font-size: 1.1rem; margin-bottom: 10px; color: #fff; }
button { background: #3a7eff; color: #fff; border: none; border-radius: 8px; padding: 10px 18px; font-size: 0.95rem; cursor: pointer; margin-right: 8px; }
button.secondary { background: #333; }
button.danger { background: #ff4466; }
button:disabled { opacity: 0.4; cursor: not-allowed; }
input, select { background: #222; color: #fff; border: 1px solid #444; border-radius: 6px; padding: 8px 12px; font-size: 0.9rem; width: 100%; }
.status-badge { display: inline-block; padding: 4px 12px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; }
.status-running { background: #1a4430; color: #4ade80; }
.status-stopped { background: #4a2a2a; color: #f87171; }
.toggle-switch { position: relative; display: inline-block; width: 42px; height: 22px; }
.toggle-switch input { opacity: 0; width: 0; height: 0; }
.toggle-slider { position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0; background: #444; border-radius: 22px; transition: .2s; }
.toggle-slider:before { position: absolute; content: ""; height: 16px; width: 16px; left: 3px; bottom: 3px; background: #fff; border-radius: 50%; transition: .2s; }
input:checked + .toggle-slider { background: #3a7eff; }
input:checked + .toggle-slider:before { transform: translateX(20px); }
.section { margin-bottom: 10px; }
.section-label { font-size: 0.8rem; color: #888; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.5px; }
.param-row { display: grid; grid-template-columns: 1fr auto; gap: 6px 12px; align-items: center; padding: 8px 0; border-bottom: 1px solid #1a1a24; }
.param-row:last-child { border-bottom: none; }
.param-name { font-family: 'Monaco', monospace; font-size: 0.85rem; color: #9ec7ff; }
.param-desc { font-size: 0.75rem; color: #888; margin-top: 2px; }
.param-value { text-align: right; }
.param-value input { width: 120px; text-align: right; }
.tabs { display: flex; overflow-x: auto; gap: 4px; margin-bottom: 8px; padding-bottom: 4px; border-bottom: 1px solid #2a2a3a; }
.tab { padding: 8px 16px; font-size: 0.85rem; white-space: nowrap; cursor: pointer; border-radius: 6px; }
.tab.active { background: #3a7eff; color: #fff; }
.tab.inactive { background: transparent; color: #888; }
.tab-content { display: none; }
.tab-content.active { display: block; }
.profile-select { margin-bottom: 12px; }
.profile-select select { padding: 12px; font-size: 1rem; }
.hidden { display: none; }
.btn-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
@media (max-width: 600px) {
  .param-row { grid-template-columns: 1fr; text-align: left; }
  .param-value { text-align: left; }
}
</style>
</head>
<body>
<h1>Model Manager</h1>
<p class="subtitle">llama.cpp serve — profile & parameter management</p>

<!-- Status -->
<div id="status-card" class="card">
  <h2>Server Status</h2>
  <div id="status-indicator">
    <span class="status-badge status-stopped" id="status-badge">Stopped</span>
    <span id="status-pid" style="margin-left: 10px; color: #888; font-size: 0.85rem;"></span>
  </div>
</div>

<!-- Profile Selection + Model Input -->
<div class="card">
  <h2>Select Model</h2>
  <div class="profile-select">
    <label class="section-label" for="profile-select">Or pick a profile:</label>
    <select id="profile-select" onchange="onProfileChange()">
      <option value="">— None (use custom model) —</option>
    </select>
  </div>
  <div class="section">
    <label class="section-label" for="model-input">HuggingFace repo or model path:</label>
    <input type="text" id="model-input" placeholder="e.g. peculiar-ragdoll/Dagger-Qwen3.6-27B-GGUF:Q6_K_L">
  </div>
  <div class="section">
    <label class="section-label" for="cuda-input">CUDA devices:</label>
    <input type="text" id="cuda-input" placeholder="e.g. 0  or  0,1" value="0,1">
  </div>
  <div class="section hidden" id="dflash-section">
    <label for="dflash-checkbox" style="display: flex; align-items: center; gap: 8px; cursor: pointer;">
      <input type="checkbox" id="dflash-checkbox" style="width: auto; transform: scale(1.2); margin-right: 4px;">
      <span style="font-size: 0.9rem;">DFlash2 spec-draft (speculative decoding)</span>
    </label>
    <div class="param-desc" id="dflash-hint"></div>
  </div>
  <div class="btn-row">
    <button onclick="launchServer()">Launch</button>
    <button class="secondary" onclick="stopServer()">Stop</button>
    <button class="secondary" onclick="refreshStatus()">Refresh Status</button>
  </div>
</div>

<!-- Parameters by Category -->
<div class="card">
  <h2>Parameters</h2>
  <div class="tabs" id="category-tabs"></div>
  <div id="param-content"></div>
</div>

<!-- Selected Params Summary -->
<div class="card">
  <h2>Launch Command</h2>
  <pre id="cmd-preview" style="color: #9ec7ff; font-size: 0.85rem; white-space: pre-wrap; word-break: break-all;"></pre>
</div>

<script>
let activeTab = null;
let selectedParams = {};
let dflashAddon = null;  // last DFlash2 addon lookup result for the current model
let cfg = { llama_bin: 'llama', dflash2_bin: '' };  // binary routing from /api/config

// Initialize on load
async function init() {
  await loadConfig();
  await refreshStatus();
  await loadProfiles();
  await loadCategories();
  updateCmdPreview();
}

async function loadConfig() {
  try {
    const resp = await fetch('/api/config');
    cfg = await resp.json();
  } catch (e) { /* keep defaults */ }
}

async function checkDflash(model) {
  const section = document.getElementById('dflash-section');
  const hint = document.getElementById('dflash-hint');
  dflashAddon = null;
  try {
    const resp = await fetch('/api/dflash?model=' + encodeURIComponent(model || ''));
    if (resp.ok) {
      const data = await resp.json();
      if (data.dflash2_available) {
        dflashAddon = data;
        section.classList.remove('hidden');
        hint.textContent = 'draft: ' + data.draft_hf;
        return;
      }
    }
  } catch (e) { /* API down — hide checkbox */ }
  const cb = document.getElementById('dflash-checkbox');
  if (cb.checked) cb.checked = false;
  section.classList.add('hidden');
}

async function refreshStatus() {
  const resp = await fetch('/api/status');
  const status = await resp.json();
  const badge = document.getElementById('status-badge');
  const pidSpan = document.getElementById('status-pid');
  if (status.running) {
    badge.textContent = 'Running';
    badge.className = 'status-badge status-running';
    pidSpan.textContent = `PID: ${status.pid || '?'} `;
    pidSpan.innerHTML += status.healthy ? '● healthy' : '● not responding';
    pidSpan.style.color = status.healthy ? '#4ade80' : '#f87171';
  } else {
    badge.textContent = 'Stopped';
    badge.className = 'status-badge status-stopped';
    pidSpan.textContent = '';
  }
}

async function loadProfiles() {
  const resp = await fetch('/api/profiles');
  const data = await resp.json();
  const select = document.getElementById('profile-select');
  select.innerHTML = '<option value="">— None (use custom model) —</option>';
  for (const prof of data.profiles) {
    if (prof.error) continue;
    const opt = document.createElement('option');
    opt.value = prof.name;
    opt.textContent = prof.name + (prof.description ? ' — ' + prof.description : '');
    select.appendChild(opt);
  }
}

async function onProfileChange() {
  const select = document.getElementById('profile-select');
  const modelInput = document.getElementById('model-input');
  const cudaInput = document.getElementById('cuda-input');
  const val = select.value;
  if (!val) {
    modelInput.value = '';
    cudaInput.value = '0,1';
    await checkDflash('');
    // Reset params to defaults from registry
    resetParams();
    return;
  }
  const resp = await fetch('/api/profiles/' + encodeURIComponent(val));
  const prof = await resp.json();
  modelInput.value = prof.model || '';
  cudaInput.value = (prof.cuda_devices || ['0','1']).join(',');
  // Reflect the profile's DFlash2 flag on the checkbox (binary routing depends on it)
  const dcb = document.getElementById('dflash-checkbox');
  if (dcb) dcb.checked = !!prof.dflash2;
  await checkDflash(modelInput.value);
  // Apply profile params
  resetParams();
  Object.assign(selectedParams, prof.params || {});
  initParamWidgets();
  updateCmdPreview();
}

async function loadCategories() {
  const resp = await fetch('/api/categories');
  const data = await resp.json();
  const tabs = document.getElementById('category-tabs');
  const content = document.getElementById('param-content');
  tabs.innerHTML = '';
  content.innerHTML = '';

  for (const cat of data.categories) {
    // Tab button
    const tab = document.createElement('div');
    tab.className = 'tab ' + (activeTab === cat ? 'active' : 'inactive');
    tab.textContent = cat;
    tab.dataset.cat = cat;
    tab.onclick = () => switchTab(cat);
    tabs.appendChild(tab);

    // Tab content
    const panel = document.createElement('div');
    panel.className = 'tab-content ' + (activeTab === cat ? 'active' : '');
    panel.id = 'tab-' + cat;
    panel.dataset.catPanel = cat;
    content.appendChild(panel);

    // Load params for this category
    const paramsResp = await fetch(`/api/categories/${encodeURIComponent(cat)}/params`);
    const catData = await paramsResp.json();
    const panelEl = document.getElementById('tab-' + cat);

    // Summary header
    const header = document.createElement('div');
    header.className = 'section-label';
    header.textContent = `${catData.params.length} parameters`;
    panelEl.appendChild(header);

    // Build param rows
    for (const p of catData.params) {
      const row = document.createElement('div');
      row.className = 'param-row';
      row.dataset.param = p.name;
      row.dataset.flag = p.long_flags[0] || p.short_flags[0];
      row.dataset.isBoolean = p.is_boolean;
      row.dataset.argType = p.arg_type;

      const left = document.createElement('div');
      const nameEl = document.createElement('div');
      nameEl.className = 'param-name';
      nameEl.textContent = p.long_flags[0] || p.short_flags[0] || p.name;
      left.appendChild(nameEl);
      if (p.description) {
        const descEl = document.createElement('div');
        descEl.className = 'param-desc';
        descEl.textContent = p.description.substring(0, 120);
        if (p.description.length > 120) descEl.textContent += '…';
        left.appendChild(descEl);
      }
      row.appendChild(left);

      // Value widget
      const right = document.createElement('div');
      right.className = 'param-value';
      if (p.is_boolean) {
        // Toggle switch + value selector (on/off/auto)
        const wrapper = document.createElement('div');
        wrapper.style.display = 'flex';
        wrapper.style.alignItems = 'center';
        wrapper.style.gap = '8px';
        const label = document.createElement('span');
        label.style.fontSize = '0.8rem';
        label.style.color = '#888';
        label.textContent = 'off';
        const toggle = document.createElement('label');
        toggle.className = 'toggle-switch';
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.dataset.param = p.name;
        checkbox.dataset.flag = p.long_flags[0];
        checkbox.onchange = function() {
          const val = this.checked ? 'true' : 'false';
          label.textContent = this.checked ? 'on' : 'off';
          selectedParams[this.dataset.flag] = val;
          updateCmdPreview();
        };
        const slider = document.createElement('span');
        slider.className = 'toggle-slider';
        toggle.appendChild(checkbox);
        toggle.appendChild(slider);
        wrapper.appendChild(label);
        wrapper.appendChild(toggle);
        right.appendChild(wrapper);
      } else if (p.arg_type && p.arg_type.startsWith('{')) {
        // Enum type — dropdown
        const vals = p.arg_type.match(/\{([^}]+)\}/);
        if (vals) {
          const options = vals[1].split(',').map(v => v.trim());
          const select = document.createElement('select');
          select.dataset.param = p.name;
          select.dataset.flag = p.long_flags[0];
          select.style.width = 'auto';
          options.forEach(v => {
            const opt = document.createElement('option');
            opt.value = v;
            opt.textContent = v;
            select.appendChild(opt);
          });
          select.onchange = function() {
            selectedParams[this.dataset.flag] = this.value;
            updateCmdPreview();
          };
          right.appendChild(select);
        }
      } else {
        // Text input with default
        const input = document.createElement('input');
        input.type = 'text';
        input.placeholder = p.default || p.arg_type || '';
        input.dataset.param = p.name;
        input.dataset.flag = p.long_flags[0];
        input.style.width = '140px';
        input.onchange = function() {
          if (this.value) {
            selectedParams[this.dataset.flag] = this.value;
          } else {
            delete selectedParams[this.dataset.flag];
          }
          updateCmdPreview();
        };
        right.appendChild(input);
      }

      row.appendChild(right);
      panelEl.appendChild(row);
    }
  }

  // Set initial tab
  if (!activeTab) {
    switchTab(data.categories[0]);
  }
}

function switchTab(cat) {
  activeTab = cat;
  document.querySelectorAll('.tab').forEach(t => t.className = 'tab inactive');
  document.querySelectorAll('.tab-content').forEach(c => c.className = 'tab-content');
  // Activate the matching tab and panel
  const tabs = document.querySelectorAll('[data-cat]');
  const panels = document.querySelectorAll('[data-cat-panel]');
  tabs.forEach(t => {
    if (t.getAttribute('data-cat') === cat) {
      t.className = 'tab active';
    }
  });
  panels.forEach(p => {
    if (p.getAttribute('data-cat-panel') === cat) {
      p.className = 'tab-content active';
    }
  });
}

function resetParams() {
  selectedParams = {};
}

function initParamWidgets() {
  // Sync UI widgets to selectedParams values
  document.querySelectorAll('.param-row').forEach(row => {
    const flag = row.dataset.flag;
    if (!flag) return;
    const val = selectedParams[flag];
    if (!val) return;
    const checkbox = row.querySelector('input[type="checkbox"]');
    const select = row.querySelector('select');
    const input = row.querySelector('input[type="text"]');
    if (checkbox) {
      checkbox.checked = val === 'true';
      checkbox.nextElementSibling.textContent = val === 'true' ? 'on' : 'off';
    } else if (select && val) {
      select.value = val;
    } else if (input) {
      input.value = val;
    }
  });
}

function updateCmdPreview() {
  const profile = document.getElementById('profile-select').value;
  const model = document.getElementById('model-input').value;
  const cuda = document.getElementById('cuda-input').value;
  // Binary routing: DFlash2 models run under the standalone build binary
  // (no 'serve' subcommand); everything else uses the system llama serve.
  const dflashOn = document.getElementById('dflash-checkbox').checked && dflashAddon;
  const useDflashBin = dflashOn && cfg.dflash2_bin;
  let bin = useDflashBin ? cfg.dflash2_bin : (cfg.llama_bin || '/home/linuxbrew/.linuxbrew/bin/llama');
  let cmd = useDflashBin ? bin : (bin + ' serve');
  if (model) cmd += ' -hf ' + model;
  // DFlash2 spec flags when checkbox is on and an addon was found
  if (dflashOn) {
    cmd += ' --spec-type draft-dflash';
    if (!selectedParams['--spec-draft-n-max']) cmd += ' --spec-draft-n-max 7';
    cmd += ' -hfd ' + dflashAddon.draft_hf;
  }
  cmd += ' --host 127.0.0.1 --port 8080';
  if (cuda) cmd += '  # CUDA_VISIBLE_DEVICES=' + cuda;
  const paramStr = [];
  for (const [flag, val] of Object.entries(selectedParams)) {
    if (val === 'true') paramStr.push(flag);
    else if (val !== 'false') paramStr.push(flag + ' ' + val);
  }
  if (paramStr.length > 0) cmd += ' \\\\n  ' + paramStr.join(' \\\\n  ');
  document.getElementById('cmd-preview').textContent = cmd;
}

async function launchServer() {
  const profile = document.getElementById('profile-select').value;
  const model = document.getElementById('model-input').value;
  if (!profile && !model) {
    alert('Select a profile or enter a model name.');
    return;
  }
  const resp = await fetch('/api/launch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      profile: profile || undefined,
      model: model || undefined,
      extra_params: selectedParams,
      dflash2: document.getElementById('dflash-checkbox').checked && !!dflashAddon,
    })
  });
  const result = await resp.json();
  if (resp.ok) {
    alert(result.status === 'launched' ? `Launched PID ${result.pid}` : result.status);
    setTimeout(refreshStatus, 2000);
  } else {
    alert('Error: ' + (result.detail || result));
  }
}

async function stopServer() {
  const force = confirm('Force kill? (OK = SIGKILL, Cancel = SIGTERM)');
  const resp = await fetch('/api/stop' + (force ? '?force=true' : ''), { method: 'POST' });
  const result = await resp.json();
  alert(result.status === 'stopped' ? 'Stopped' : 'Nothing to stop');
  refreshStatus();
}

// Wire up input listeners for cmd preview
let dflashDebounce = null;
document.addEventListener('input', function(e) {
  if (e.target.id === 'model-input' || e.target.id === 'cuda-input') {
    updateCmdPreview();
    if (e.target.id === 'model-input') {
      // Re-check DFlash2 availability as the model name is edited (debounced)
      clearTimeout(dflashDebounce);
      const val = e.target.value;
      dflashDebounce = setTimeout(() => checkDflash(val), 400);
    }
  }
});

// DFlash2 checkbox — refresh cmd preview when toggled
document.getElementById('dflash-checkbox').addEventListener('change', function() {
  if (!this.checked) dflashAddon = null;
  updateCmdPreview();
});

// Init
init();
</script>
</body>
</html>
"""


def resolve_port() -> int:
    """Server port from MODEL_MANAGER_PORT, defaulting to 8081."""
    return int(os.environ.get("MODEL_MANAGER_PORT", "8081"))


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=resolve_port())


if __name__ == "__main__":
    main()
