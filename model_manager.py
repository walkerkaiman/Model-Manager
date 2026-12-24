"""Model Manager for llama.cpp serve.

Provides profile-based model serving: launch, stop, list, and manage
llama.cpp serve instances with structured YAML profile configurations.

Architecture:
    model_manager.py (this file) — core logic
    model_manager_cli.py — CLI frontend (Typer)
    llama_params.py — parameter registry (from llama_serve_params.json)
    config/profiles/<name>.yaml — model profiles
    config/model_manager.yaml — global settings

Usage:
    from model_manager import ModelManager

    mm = ModelManager()
    mm.launch("dagger-27b-q6")   # launch from profile
    mm.stop()                          # stop running instance
    mm.status()                        # check running state
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any, Callable

import yaml

try:  # huggingface_hub is needed for model downloads but optional at runtime
    from huggingface_hub import HfApi, hf_hub_download
    import tqdm as tqdm_lib
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False
    HfApi: Any = None  # type: ignore[assignment]
    hf_hub_download: Any = None  # type: ignore[assignment]
    tqdm_lib: Any = None  # type: ignore[assignment]

import launch_failures
import model_files
from llama_params import param_registry


# -- VRAM estimation ----------------------------------------------------------

# Bits per weight by quantization level (GGUF spec values)
QUANT_BITS_PER_WEIGHT: dict[str, float] = {
    "Q2_K": 5.0,
    "Q3_K_S": 4.5, "Q3_K_M": 4.875, "Q3_K_L": 5.125,
    "Q4_0": 4.0,
    "Q4_1": 5.0,
    "Q4_K_S": 4.5, "Q4_K_M": 5.0,
    "Q5_0": 5.5,
    "Q5_1": 6.5,
    "Q5_K_S": 5.75, "Q5_K_M": 6.25,
    "Q6_K": 6.5625,
    "Q8_0": 8.5,
}

# Additional VRAM per GPU session (compute buffers + flash-attn scratch).
# This is the fixed overhead that does NOT scale with context size.
GPU_OVERHEAD_GB = 2.0

# Profile names become filenames under config/profiles/ — letters, digits,
# '.', '_', '-' only, starting alphanumeric (ModelManager._profile_path).
_PROFILE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# KV cache memory scales with context size.  For GQA models the KV cache is:
#   2 * n_layers * n_ctx * n_kv_heads * head_dim * bytes_per_element
# We don't have the exact architecture for every model, so we use a
# conservative per-billion-parameter KV cost derived from Qwen3.8-27B:
#   64 layers, 8 KV heads, 128 head_dim, fp16 → ~0.244 MB/token →
#   ~8 GB at 32768 ctx, ~16 GB at 65536 ctx.
# Per billion params: 8 GB / 27B / 32768 = ~9.06e-6 GB/(token·B)
KV_CACHE_PER_TOKEN_PER_B = 9.06e-6  # GB per token per billion parameters


def _estimate_kv_cache_gb(model_id: str, ctx_size: int) -> float:
    """Estimate KV cache VRAM (GB) for *model_id* at *ctx_size* tokens.

    The constant already accounts for both K and V tensors (2 * n_layers *
    n_ctx * n_kv_heads * head_dim * bytes_per_element), so no extra 2x.
    """
    param_match = re.search(r'(\d+)\s*B', model_id, re.IGNORECASE)
    if not param_match:
        # Unknown param count — return a conservative flat estimate
        return GPU_OVERHEAD_GB
    params_b = float(param_match.group(1))
    return params_b * KV_CACHE_PER_TOKEN_PER_B * ctx_size

# Threshold: models estimated above this VRAM use dual-GPU tensor split
DUAL_GPU_THRESHOLD_GB: float = 23.0


def _hub_dir(cache_dir: Optional[Path] = None) -> Path:
    """The HF ``hub`` directory for a cache root (default ``~/.cache/huggingface``)."""
    root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "huggingface"
    return root if root.name == "hub" else root / "hub"


def _cached_model_files(model_ref: str, cache_dir: Optional[Path] = None) -> list[Path]:
    """Every local file *model_ref* needs (all shards), or [] unless complete."""
    repo_id, filename, tag = parse_model_ref(model_ref)
    if repo_id is None:
        path = Path(model_ref)
        return [path] if path.is_file() else []
    return model_files.cached_files(repo_id, _hub_dir(cache_dir), filename, tag)


def _find_model_file(model_id: str, cache_dir: Optional[Path] = None) -> Optional[Path]:
    """The largest local GGUF belonging to *model_id*, or None."""
    return max(_cached_model_files(model_id, cache_dir), key=lambda p: p.stat().st_size, default=None)


def _ctx_size(params: dict) -> int:
    raw = str(params.get("--ctx-size") or params.get("-c") or "").strip()
    return int(raw) if raw.isdigit() else 8192


def _param(params: dict, *flags: str, default=None):
    return next((params[f] for f in flags if params.get(f) not in (None, "")), default)


def profile_kv_gb(model: str, params: dict) -> float:
    """KV cache size (GB): from the model file's layer layout, else guessed from its name."""
    files = _cached_model_files(model)
    header = model_files.read_header(files[0]) if files else None
    kv = model_files.kv_cache_gb(
        header[0], _ctx_size(params),
        _param(params, "-ctk", "--cache-type-k", default="f16"),
        _param(params, "-ctv", "--cache-type-v", default="f16"),
    ) if header else None
    return _estimate_kv_cache_gb(model, _ctx_size(params)) if kv is None else kv


def profile_weights_gb(model: str, params: dict) -> Optional[float]:
    """Weights that land on the GPU (GB), or None when the files aren't on disk."""
    files = _cached_model_files(model)
    return model_files.gpu_weights_gb(files, _param(params, "-ot", "--override-tensor")) if files else None


def estimate_profile_vram(profile: "ModelProfile") -> float:
    """VRAM (GB) a profile needs with its own flags; -1 when it can't be told."""
    params = profile.params
    weights = profile_weights_gb(profile.model, params)
    if weights is None:
        return estimate_model_vram(profile.model, ctx_size=_ctx_size(params))
    vision_off = (params.get("--no-mmproj") or params.get("--no-mmproj-offload")
                  or str(params.get("--mmproj-device")).lower() == "none")
    if not vision_off:
        weights += model_files.mmproj_gb(_cached_model_files(profile.model))
    addon = find_dflash_addon(profile.model) if profile.dflash2 else None
    if addon:
        weights += model_files.gpu_weights_gb(_cached_model_files(addon["draft_hf"]))
    kv = 0.0 if _explicit_kv_offload(params) is False else profile_kv_gb(profile.model, params)
    return weights + kv + GPU_OVERHEAD_GB


def estimate_model_vram(model_id: str, ctx_size: int = 8192) -> float:
    """Estimate VRAM (GB) needed to run *model_id* at *ctx_size* context.

    Weights are from the actual GGUF file size on disk when available,
    or a bits-per-weight heuristic from the model name.  KV cache is
    estimated from context size and parameter count.  Returns -1 if
    nothing can be determined.
    """
    kv_gb = _estimate_kv_cache_gb(model_id, ctx_size)

    # --- Real file size (preferred) -----------------------------------------
    fpath = _find_model_file(model_id)
    if fpath and fpath.stat().st_size > 1_000:
        weights_gb = fpath.stat().st_size / (1024 ** 3)
        return weights_gb + kv_gb + GPU_OVERHEAD_GB

    # --- Fallback: parse name for param count + quant -----------------------
    quant_match = re.search(r':(Q\d+[A-Z0-9_]*|F16|BF16)', model_id)
    if not quant_match:
        quant_match = re.search(r'(Q\d+[A-Z0-9_]*|F16|BF16)(?:\.gguf|$|\b)', model_id, re.IGNORECASE)

    bits_per_weight = 5.0
    if quant_match:
        bpw = QUANT_BITS_PER_WEIGHT.get(quant_match.group(1))
        if bpw is not None:
            bits_per_weight = bpw

    param_match = re.search(r'(\d+)\s*B', model_id, re.IGNORECASE)
    if not param_match:
        return -1

    params_billions = float(param_match.group(1))
    vram_gb = (params_billions * 1e9 * bits_per_weight / 8.0) / (1024 ** 3)
    return vram_gb + kv_gb + GPU_OVERHEAD_GB


_SMI_TTL_S = 2.0
_smi_cache: dict[tuple, tuple[float, bytes]] = {}
_smi_lock = threading.Lock()


def _smi(*args: str, ttl: float = _SMI_TTL_S) -> bytes:
    """nvidia-smi output, shared by everything that asks within *ttl* seconds.

    One dashboard refresh hits several endpoints at once; without this each
    starts its own nvidia-smi, per tab.
    """
    with _smi_lock:
        hit = _smi_cache.get(args)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1]
        out = subprocess.check_output(["nvidia-smi", *args], stderr=subprocess.DEVNULL, timeout=10)
        _smi_cache[args] = (time.monotonic(), out)
        return out


def _query_gpu_vram() -> list[tuple[int, float]]:
    """Return [(gpu_index, free_vram_gb)] for each available GPU."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, timeout=10,
        )
        result = []
        for line in out.decode().strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                idx = int(parts[0])
                free_mb = float(parts[1].replace("MiB", "").strip())
                result.append((idx, free_mb / 1024))
        return result
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        # Fallback: assume two RTX 3090s with threshold-based free estimate
        return [(0, DUAL_GPU_THRESHOLD_GB), (1, DUAL_GPU_THRESHOLD_GB)]


def _gpu_processes() -> list[tuple[str, int, float]]:
    """[(card index, pid, GB)] for every compute process. Raises if nvidia-smi fails."""
    index_of = {}
    # Card <-> UUID never changes while we run.
    for line in _smi("--query-gpu=index,uuid", "--format=csv,noheader", ttl=3600).decode().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            index_of[parts[1]] = parts[0]
    rows = []
    for line in _smi("--query-compute-apps=gpu_uuid,pid,used_memory",
                     "--format=csv,noheader,nounits").decode().splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            rows.append((index_of[parts[0]], int(parts[1]), float(parts[2]) / 1024.0))
        except (KeyError, ValueError, IndexError):
            continue
    return rows


def query_gpu_memory_breakdown() -> dict:
    """Per-GPU VRAM split from nvidia-smi compute-apps, by card index.

    Returns {gpu_index_str: {"model_gb": float, "system_gb": float}} where
    model_gb is memory held by llama-server processes and system_gb is
    everything else on that card (desktop, browsers, other apps).

    Returns {} when nvidia-smi / the compute-apps query fails.
    """
    def _pid_is_llama(pid: int) -> bool:
        # direct exec (argv[0] is the binary), and bash -c scripts that invoke it by name
        return any("llama-server" in os.path.basename(a) or "llama-server --port" in a
                   for a in _cmdline(pid))

    try:
        processes = _gpu_processes()
    except (subprocess.SubprocessError, FileNotFoundError):
        return {}
    result: dict = {}
    for card, pid, gb in processes:
        slot = result.setdefault(card, {"model_gb": 0.0, "system_gb": 0.0})
        slot["model_gb" if _pid_is_llama(pid) else "system_gb"] += gb
    return result


# -- /proc helpers -------------------------------------------------------------

def _cmdline(pid: int) -> list[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
    except OSError:
        return []


def _proc_stat(pid: int) -> list[str]:
    """/proc/<pid>/stat fields from `state` on ([] if gone). comm may hold spaces/parens."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return []


def _start_ticks(pid: int) -> Optional[int]:
    """When the process started, in ticks since boot. With the PID this names one
    process for good; PIDs alone get reused."""
    stat = _proc_stat(pid)
    return int(stat[19]) if len(stat) > 19 else None


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def _in_tree(pid: int, root: int) -> bool:
    """True when *pid* is *root* or one of its descendants."""
    while pid > 1:
        if pid == root:
            return True
        stat = _proc_stat(pid)
        pid = int(stat[1]) if len(stat) > 1 else 0
    return False


# -- one start/stop at a time --------------------------------------------------

_op_rlock = threading.RLock()
_op_depth = 0
_op_file = None


@contextlib.contextmanager
def op_lock(directory: Path, blocking: bool = True):
    """Hold the start/stop lock, across threads and across processes (CLI + dashboard).

    Yields whether it was acquired (always True when blocking). Re-entrant.
    """
    global _op_depth, _op_file
    if not _op_rlock.acquire(blocking=blocking):
        yield False
        return
    try:
        if _op_depth == 0:
            handle = open(Path(directory) / ".model-manager.lock", "a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError:
                handle.close()
                yield False
                return
            _op_file = handle
        _op_depth += 1
        try:
            yield True
        finally:
            _op_depth -= 1
            if _op_depth == 0:
                _op_file.close()  # closing drops the flock
                _op_file = None
    finally:
        _op_rlock.release()


# Programmed thermal-shutdown temperature (nvidia-smi "GPU Shutdown Temp")
# is burned into each card's VBIOS — it is a static, per-model constant
# (98 C on the RTX 3090s), so we read it ONCE and cache it forever. The
# dashboard's temp meter scales 0 -> this value, which keeps the bar
# readable and identical across cards instead of rescaling with load.
# Keyed by upper-cased PCI bus id (matches -q's "GPU <busid>" headers).
_SHUTDOWN_TEMP_CACHE: Optional[dict] = None


def gpu_shutdown_temps() -> dict:
    """Return {pci_bus_id: shutdown_temp_c} from `nvidia-smi -q -d TEMPERATURE`.

    Cached after the first read (the value never changes at runtime, and the
    dashboard polls /api/gpus every cycle — don't shell out to -q every time).
    Returns {} when the query is unavailable; callers must handle absence.
    """
    global _SHUTDOWN_TEMP_CACHE
    if _SHUTDOWN_TEMP_CACHE is not None:
        return _SHUTDOWN_TEMP_CACHE
    temps: dict = {}
    try:
        out = _smi("-q", "-d", "TEMPERATURE").decode()
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        out = ""
    bus = None
    for line in out.splitlines():
        s = line.strip()
        # "GPU 00000000:02:00.0" opens a per-card block. Note the field rows
        # ("GPU Shutdown Temp      : 98 C") also start with "GPU " and contain
        # a colon — only a real PCI bus id (8hex:2hex:2hex.digit) opens one.
        m_bus = re.match(r"GPU\s+([0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9])$", s)
        if m_bus:
            bus = m_bus.group(1).upper()
        elif bus and s.startswith("GPU Shutdown Temp"):
            m = re.search(r"(\d+)\s*C", s)
            if m:
                temps[bus] = int(m.group(1))
    _SHUTDOWN_TEMP_CACHE = temps
    return temps


def query_gpus() -> list[dict]:
    """Return live per-GPU stats from nvidia-smi.

    Each entry: {index, name, total_gb, free_gb, util_pct, temp_c, shutdown_c}.
    shutdown_c is the card's programmed thermal-shutdown temp (static scale
    ceiling for the dashboard temp meter); None when nvidia-smi didn't report it.
    Returns [] when nvidia-smi is unavailable (headless / no driver) so the
    dashboard can render a degraded state instead of crashing.
    """
    try:
        out = _smi("--query-gpu=index,name,memory.total,memory.free,utilization.gpu,temperature.gpu,pci.bus_id",
                   "--format=csv,noheader")
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        return []

    shutdown_temps = gpu_shutdown_temps()
    gpus = []
    for line in out.decode().strip().split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 7:
            continue
        try:
            bus_id = parts[6].upper()
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "total_gb": float(parts[2].replace(" MiB", "")) / 1024,
                "free_gb": float(parts[3].replace(" MiB", "")) / 1024,
                "util_pct": int(parts[4].replace(" %", "")),
                "temp_c": int(parts[5].replace(" °C", "")),
                "shutdown_c": shutdown_temps.get(bus_id),
            })
        except ValueError:
            continue
    return gpus


def auto_assign_gpu(vram_gb: float) -> tuple[list[str], Optional[str]]:
    """Return (cuda_devices_list, tensor_split_str or None) based on VRAM estimate.

    Checks actual free VRAM per GPU via nvidia-smi. A model fits on a single
    GPU when its estimated VRAM <= that GPU's *free* memory. Only splits when
    no single card has enough headroom.
    """
    if vram_gb < 0:
        return ["0"], None

    gpus = _query_gpu_vram()
    if not gpus:
        return ["0"], None

    # Find the GPU with the most free memory
    best_idx, best_free = max(gpus, key=lambda g: g[1])
    if vram_gb <= best_free:
        return [str(best_idx)], None

    # Doesn't fit on one card — try dual-GPU split
    available = sorted([str(g[0]) for g in gpus if g[1] > 2], key=lambda i: int(i))[:2]
    if len(available) >= 2:
        return available, "1,1"

    # Fallback to GPU 0 only (let llama handle it)
    return [str(best_idx)], None


def parse_cuda_devices(value) -> Optional[list[str]]:
    """Normalize "1" / "0,1" / ["1"] to a card list; blank -> None (auto-assign).

    Raises ValueError for anything that isn't an installed card: CUDA silently
    hides unknown indices, so a typo would load the whole model on the CPU.
    """
    parts = value.split(",") if isinstance(value, str) else list(value or [])
    devices = [str(p).strip() for p in parts if str(p).strip()]
    if not devices:
        return None
    if not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        raise ValueError(f"Invalid GPU selection {value!r}: use card numbers like '1' or '0,1'")
    installed = [str(g["index"]) for g in query_gpus()]
    missing = [d for d in devices if d not in installed]
    if installed and missing:  # nvidia-smi unavailable -> can't check, trust the caller
        raise ValueError(f"No such GPU: {', '.join(missing)} (installed: {', '.join(installed)})")
    return devices


def apply_cuda_override(profile: "ModelProfile", value) -> None:
    """Apply a per-launch GPU choice: None keeps the profile's pin, blank means auto."""
    if value is None:
        return
    devices = parse_cuda_devices(value)
    if profile.engine == "strata":
        if devices:
            raise ValueError("Strata profiles take their GPUs from the Strata config, not the GPU field")
        return
    profile.cuda_devices = devices


# -- KV cache strategy --------------------------------------------------------
# Flags that control KV-cache offloading to host RAM. Handled out-of-band in
# to_command (emitted as bare flags) because this llama build rejects the
# registry's boolean value form ('--kv-offload false').
KV_OFFLOAD_FLAGS = {"--kv-offload", "--no-kv-offload", "-kvo", "-nkvo"}


def _explicit_kv_offload(params: dict) -> Optional[bool]:
    """Return KV-offload intent from explicit user flags, or None if absent.

    --kv-offload (the default) puts the KV cache on the GPU with its layers;
    --no-kv-offload keeps it in RAM."""
    for flag, value in params.items():
        if flag in ("--no-kv-offload", "-nkvo"):
            return False
        if flag in ("--kv-offload", "-kvo"):
            return True  # bare flag — this build rejects '--kv-offload false'
    return None


# -- DFlash2 spec-draft addons ------------------------------------------------

def load_dflash_addons(config_dir: Optional[Path] = None) -> dict[str, Any]:
    """Load the DFlash2 addon registry from config/dflash2_addons.yaml.

    Returns a dict with keys 'addons' (list of {match, draft_repo, draft_quant}),
    'spec_defaults' (dict of flags to inject) and 'spec_env' (dict of env vars
    to export into the launch process). Missing file → empty structure.
    """
    path = Path(config_dir or CONFIG_DIR) / "dflash2_addons.yaml"
    if not path.exists():
        return {"addons": [], "spec_defaults": {}, "spec_env": {}}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {
        "addons": list(data.get("addons") or []),
        "spec_defaults": dict(data.get("spec_defaults") or {}),
        "spec_env": {str(k): str(v) for k, v in (data.get("spec_env") or {}).items()},
    }


def find_dflash_addon(model_id: str, config_dir: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Find the DFlash2 draft addon registered for *model_id* (if any).

    The manager is aware of which base models have a DFlash2 companion in the
    HF cache — this is that lookup. *model_id* may be an 'owner/repo[:quant]'
    string, a bare repo name, or a local .gguf path; matching is a case-
    insensitive substring test against each registry entry's `match` pattern,
    first match wins (registry order = specificity).

    Returns the addon dict ({match, draft_repo, draft_quant, draft_hf}) or None.
    """
    if not model_id:
        return None
    needle = Path(model_id).name  # strip dir path → file name keeps quant + base name
    haystack = f"{model_id} {needle}"
    for entry in load_dflash_addons(config_dir)["addons"]:
        match_pat = (entry.get("match") or "").strip()
        if match_pat and match_pat.lower() in haystack.lower():
            addon = dict(entry)
            addon["draft_hf"] = f"{addon['draft_repo']}:{addon.get('draft_quant', '')}" if addon.get("draft_quant") else addon["draft_repo"]
            return addon
    return None


def dflash_spec_params(config_dir: Optional[Path] = None) -> dict[str, str]:
    """Default spec flags injected when DFlash2 is enabled (from the registry)."""
    return dict(load_dflash_addons(config_dir)["spec_defaults"])


def dflash_spec_env(config_dir: Optional[Path] = None) -> dict[str, str]:
    """Env vars exported into the launch process when DFlash2 is enabled."""
    return dict(load_dflash_addons(config_dir)["spec_env"])


# -- Model download -----------------------------------------------------------

# Devnull sink for tqdm — we only care about the update() calls, not stderr output
# (the server runs headless; tqdm would otherwise spam server logs on every chunk).
_DEVNULL = open(os.devnull, "w")


@dataclass
class DownloadState:
    """Mutable progress state for a single model download.

    Updated by the download thread as chunks arrive; read by the API/UI
    on every /api/downloads poll.
    """
    model_ref: str          # the llama.cpp -hf ref (repo:filename or repo:QUANT)
    download_id: str        # uuid4 — stable across cancel/retry
    repo_id: str = ""
    filename: str = ""      # current file being fetched
    files: list = field(default_factory=list)   # all files in this download
    status: str = "pending"  # pending → downloading → cached / error / canceled
    progress: float = 0.0    # 0–100
    downloaded_bytes: int = 0
    total_bytes: int = 0
    started_at: float = 0.0
    completed_at: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "model_ref": self.model_ref,
            "download_id": self.download_id,
            "repo_id": self.repo_id,
            "filename": self.filename,
            "files": self.files,
            "status": self.status,
            "progress": round(self.progress, 1),
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }


def parse_model_ref(model_ref: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse an llama.cpp -hf model reference.

    Handles three forms:
      ``org/repo:filename.gguf`` → (repo_id, 'filename.gguf', None)
      ``org/repo:QUANT``          → (repo_id, None, 'QUANT')   # quant tag, resolve at download
      ``org/repo``                → (repo_id, None, None)     # bare repo — grab all GGUF
      ``/local/path/file.gguf``   → (None, None, None)        # local file, nothing to download

    Returns ``(repo_id, filename, quant_tag)``.
    """
    if "/" not in model_ref or model_ref.startswith("/") or model_ref.startswith("."):
        return None, None, None  # local path or bare name
    if ":" in model_ref:
        repo_id, _, rest = model_ref.partition(":")
        if ".gguf" in rest:
            return repo_id, rest, None
        return repo_id, None, rest  # quant tag (e.g. "Q8_0")
    return model_ref, None, None  # bare repo


def resolve_download_files(model_ref: str) -> list[str]:
    """Resolve the GGUF file path(s) to download for a model ref.

    Makes one network call to the Hugging Face API to list the repo's files.
    Raises ``ValueError`` for local paths (nothing to download) and
    ``RuntimeError`` when the repo has no matching ``.gguf`` files.
    """
    if not _HF_AVAILABLE:
        raise ImportError("huggingface_hub is required for model downloads")

    repo_id, filename, quant_tag = parse_model_ref(model_ref)
    if repo_id is None:
        raise ValueError(f"Not an HF reference (no repo path): {model_ref}")

    api = HfApi()

    if filename and not re.search(r"-\d{5}-of-\d{5}\.gguf$", filename):
        return [filename]
    names = api.list_repo_files(repo_id, repo_type="model")
    # No quant given: llama.cpp takes Q4_K_M, else the first build. Same here.
    files = (model_files.select_gguf(names, filename, quant_tag) if filename or quant_tag
             else model_files.select_gguf(names, tag="Q4_K_M") or model_files.select_gguf(names))
    if files:
        return files
    builds = sorted({re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", n.split("/")[-1])
                     for n in names if n.endswith(".gguf") and "mmproj" not in n.lower()})
    if not builds:
        raise RuntimeError(f"No GGUF files found in repo: {repo_id}")
    raise RuntimeError(f"{repo_id} has no {filename or quant_tag}. Available: {', '.join(builds)}")


def _file_size_from_api(repo_id: str, filename: str) -> int:
    """Best-effort file size (bytes) via HF metadata — 0 if unknown."""
    if not _HF_AVAILABLE:
        return 0
    api = HfApi()
    try:
        info = api.model_info(repo_id, repo_type="model", files_metadata=True)
        for sib in info.siblings or []:
            if sib.rfilename == filename:
                return getattr(sib, "size", 0) or 0
    except Exception:
        return 0
    return 0


def _make_progress_tqdm(on_progress: Callable[[int, int], None]):
    """Build a tqdm subclass that reports ``(downloaded_bytes, total_bytes)``
    via *on_progress* on every ``update()`` call.

    The class inherits from ``tqdm.std.tqdm`` (which is NOT HF's internal
    ``hf_tqdm``), so huggingface_hub's ``_create_progress_bar`` treats it
    as an external class: it calls ``cls(**kwargs)`` without injecting
    ``disable``/``name``. We force ``disable=True`` to suppress stderr output
    in the server, then override ``update`` to always fire the callback —
    even when the bar is disabled, unlike vanilla tqdm which skips ``self.n``.
    """
    cb = on_progress

    class _FileProgressTqdm(tqdm_lib.std.tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            kwargs.setdefault("file", _DEVNULL)
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            # tqdm skips self.n when disabled, so we track it ourselves.
            self.n += n
            total = self.total if self.total else 0
            cb(self.n, total)

    return _FileProgressTqdm


def is_model_cached(model_ref: str, cache_dir: Optional[Path] = None) -> bool:
    """True when every file *model_ref* needs (this quant, all shards) is on disk. No network."""
    return bool(_cached_model_files(model_ref, cache_dir))


def download_model(
    model_ref: str,
    on_progress: Optional[Callable[[int, int, str, int, int], None]] = None,
    cache_dir: Optional[Path] = None,
) -> list[str]:
    """Download a model's GGUF file(s) to the HF cache.

    ``on_progress(downloaded_bytes, total_bytes, filename, file_num, total_files)``
    is called as chunks arrive. ``total_bytes`` is the aggregate size across all
    files so the callback always has a consistent denominator.

    Returns the list of paths to the downloaded file(s).
    """
    if not _HF_AVAILABLE:
        raise ImportError("huggingface_hub is required — install with: pip install huggingface-hub")

    repo_id, filename, _ = parse_model_ref(model_ref)
    files = resolve_download_files(model_ref)
    if not files:
        raise ValueError(f"Cannot download — not an HF reference: {model_ref}")

    # Normalise cache_dir → HF hub dir (hf_hub_download stores under cache_dir/models– –org–repo)
    hub_dir = _hub_dir(cache_dir)

    # Fetch per-file sizes for aggregate progress
    api = HfApi()
    file_sizes: dict[str, int] = {}
    try:
        info = api.model_info(repo_id, files_metadata=True)
        for sib in info.siblings or []:
            if sib.rfilename in files:
                file_sizes[sib.rfilename] = getattr(sib, "size", 0) or 0
    except Exception:
        pass
    total_bytes = sum(file_sizes.get(f, 0) for f in files)

    existing = next(p for p in (hub_dir, *hub_dir.parents) if p.exists())
    free = shutil.disk_usage(existing).free
    if total_bytes + DOWNLOAD_RESERVE_BYTES > free:
        raise RuntimeError(f"Not enough disk space for {model_ref}: needs {total_bytes / 1e9:.0f} GB, "
                           f"{free / 1e9:.0f} GB free (10 GB is kept spare)")

    downloaded_so_far = 0
    results: list[str] = []

    for idx, fname in enumerate(files, 1):
        fsize = file_sizes.get(fname, 0)

        def _cb(d: int, t: int):
            if on_progress is not None:
                on_progress(downloaded_so_far + d, total_bytes if total_bytes else t, fname, idx, len(files))

        path = hf_hub_download(
            repo_id, fname,
            cache_dir=str(hub_dir),
            repo_type="model",
            force_download=False,  # let hf_hub resume .incomplete partials
            tqdm_class=_make_progress_tqdm(_cb),  # type: ignore[arg-type]
        )
        results.append(str(path))
        downloaded_so_far += fsize

    # Final 100%
    if on_progress is not None and total_bytes:
        on_progress(total_bytes, total_bytes, "", len(files), len(files))
    return results


# -- Constants ----------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent
CONFIG_DIR = PROJECT_ROOT / "config"
PROFILES_DIR = CONFIG_DIR / "profiles"
GLOBAL_CONFIG_PATH = CONFIG_DIR / "model_manager.yaml"
PID_FILE = PROJECT_ROOT / ".llama-server-pid"
STATE_FILE = PROJECT_ROOT / ".llama-server-state.json"
LOG_FILE = PROJECT_ROOT / ".llama-server.log"
LOG_DIR = PROJECT_ROOT / "logs"  # per-launch rotated logs (newest 30 kept)

# Two models can run at once. Each slot has its own port and runtime files; "main"
# keeps the original names, so everything that only knows one model still works.
SLOTS = ("main", "second")


def _slot_file(path: Path, slot: str) -> Path:
    return path if slot == "main" else path.with_name(f"{path.stem}-{slot}{path.suffix}")


# stop() quiescence budget. The 2026-11-22 double-load incident: a switch's
# stop() saw a missing PID file, reported "nothing running", and the switch
# launched a SECOND server onto the port the first one still held. stop() must
# therefore actually reap the process and wait for the port to rebind cleanly.
RECOVER_AGAIN_S = 600    # a model that dies this soon after being brought back stays down
STOP_GRACE_S = 5.0       # SIGTERM window before escalating to SIGKILL
STOP_KILL_WAIT_S = 10.0  # wait after SIGKILL (kernel teardown of a 20 GiB serve)
STRAY_SWEEP_S = 10.0     # cap for killing surviving serve processes on the port
PORT_FREE_WAIT_S = 10.0  # wait for the port to stop accepting connections


DOWNLOAD_RESERVE_BYTES = 10 * 10 ** 9  # never fill the disk with a model


def _write_atomic(path: Path, text: str) -> None:
    """Replace *path* in one step: readers never see a half-written file."""
    tmp = Path(f"{path}.tmp{os.getpid()}-{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


class BusyError(RuntimeError):
    """Launching now would collide with a running model. The API answers 409."""


class GpuBusyError(BusyError):
    """The other model leaves too little room on the chosen card."""


class PortBusyError(BusyError):
    """The serve port is held by a live process — launching would stack a
    second server onto it (the double-load failure mode). Raised by
    launch(); the API maps it to 409 so no caller can race past it."""


def open_launch_log(log_file, log_dir, profile_name: str, keep: int = 30):
    """Open this launch's own log, named after its profile, and point *log_file* at it.

    Every launch keeps its log (a crash trace must survive the next launch);
    the newest *keep* stay in *log_dir*. *log_file* is a link to the current one.
    """
    log_file, log_dir = Path(log_file), Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    def path_for(name: str, at: float) -> Path:
        safe = "".join(c if c.isalnum() or c in "-._" else "-" for c in str(name))
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(at))
        return log_dir / f"launch-{stamp}-{int(at * 1e6) % 1_000_000:06d}-{safe}.log"

    if log_file.exists() and not log_file.is_symlink() and log_file.stat().st_size:
        # A plain file from before logs were links: keep it, but we can't name its model.
        log_file.replace(path_for("previous", log_file.stat().st_mtime))
    dest = path_for(profile_name, time.time())
    handle = open(dest, "w", encoding="utf-8")
    link = Path(f"{log_file}.new")
    link.unlink(missing_ok=True)
    link.symlink_to(dest)
    os.replace(link, log_file)
    # A second model may still be writing to an old log: never prune linked ones.
    in_use = {p.resolve() for p in log_file.parent.glob(".llama-server*.log")} | {dest.resolve()}
    for old in sorted(log_dir.glob("launch-*.log"))[:-keep]:
        if old.resolve() not in in_use:
            old.unlink(missing_ok=True)
    return handle


# -- Default config -----------------------------------------------------------

DEFAULT_GLOBAL_CONFIG: dict[str, Any] = {
    "llama_bin": "/home/linuxbrew/.linuxbrew/bin/llama",
    # Standalone llama-server from the local DFlash2 build. Anything using the
    # Qwen3.8 DFlash2 spec-draft addon MUST run under this binary (it is
    # invoked directly, with NO 'serve' subcommand, unlike the system llama).
    "dflash2_bin": "/home/kaiman/Documents/Llama.cpp/llama-server",
    "host": "127.0.0.1",
    "port": 8080,
    "second_port": 8090,  # where the second model answers (see SLOTS)
    "hf_cache_dir": str(Path.home() / ".cache" / "huggingface"),
    "auto_recover": True,  # relaunch the last working model after a crash or failed switch
    "auto_download": True,  # pre-fetch uncached models on server startup
}


# -- Data classes -------------------------------------------------------------

# -- Strata engine launch surface ---------------------------------------------

def strata_dir(config: Optional[dict] = None) -> Optional[str]:
    """Strata repo dir. Order: caller override (profile), STRATA_DIR env, model_manager.yaml `strata_dir`, ~/Documents/Software-Repos/Strata if it looks installed."""
    for cand in ((config or {}).get("strata_dir"), os.environ.get("STRATA_DIR")):
        if cand and Path(cand).is_dir():
            return str(Path(cand))
    guess = Path.home() / "Documents/Software-Repos/Strata"
    return str(guess) if (guess / ".venv").is_dir() else None


def _resolve_strata_script(base_dir: Optional[str], script: Optional[str] = None):
    """The run-*.sh launcher Strata's setup wrote — that IS the engine command line. Glob picks it when exactly one exists; ambiguity returns the candidate list (the caller raises), never a silent guess."""
    if script:
        p = Path(script).expanduser()
        return (p.resolve() if p.is_file() else None)
    if not base_dir or not (Path(base_dir) / ".venv").is_dir():
        return None  # .venv is setup's install marker; without it Strata was never installed here
    cands = sorted(Path(base_dir).glob("run-*.sh"))
    if len(cands) == 1:
        return cands[0].resolve()
    return cands or None


def _strata_config_path(profile: "ModelProfile"):
    """The strata-<model>.json that the profile's run script passes as --config.
    That JSON IS the launch-parameter surface for a Strata row (setup owns it;
    the engine reads it at every start). None when the install isn't there yet."""
    script = _resolve_strata_script(
        profile.strata.get("dir") or strata_dir(), profile.strata.get("script")
    )
    if isinstance(script, list) or not script:
        return None
    try:
        toks = shlex.split(script.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if "--config" in toks:
        i = toks.index("--config")
        if i + 1 < len(toks):
            p = Path(toks[i + 1])
            if p.is_file():
                return p
    return None


def strata_config_params(profile: "ModelProfile") -> dict:
    """The Strata engine's launch args as a flag→value map — the `args` array of
    strata-<model>.json, plus the config's gpu/layer_split keys surfaced as
    --gpu / --layer-split lines so the dashboard's settings editor can reach the
    GPU layout too (that is what decides one card vs both). Valueless engine
    flags (--mmap-experts) map to True so the editor round-trips them as
    `--flag true` instead of the llama DELETE convention. {} when the config
    does not exist yet (setup not run) — the row still lists, Launch stays gated."""
    path = _strata_config_path(profile)
    if path is None:
        return {}
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    out: dict = {}
    args = cfg.get("args") or []
    i = 0
    while i < len(args):
        tok = str(args[i])
        if tok.startswith("--"):
            if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                out[tok] = str(args[i + 1])
                i += 2
            else:
                out[tok] = True
                i += 1
        else:
            i += 1  # stray positional — keep it in the file, out of the editor
    if cfg.get("gpu") is not None:
        g = cfg["gpu"]
        out["--gpu"] = ",".join(str(x) for x in g) if isinstance(g, list) else str(g)
    if cfg.get("layer_split") is not None:
        ls = cfg["layer_split"]
        out["--layer-split"] = (
            "auto" if ls == "auto"
            else ",".join(str(x) for x in ls) if isinstance(ls, list)
            else str(ls)
        )
    return out


def _parse_gpu_value(value):
    """'0,1' / '0' / 'auto' → the config's gpu shape (list of ints, or the raw string)."""
    s = str(value).strip()
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if parts and all(p.isdigit() for p in parts):
        return [int(p) for p in parts]
    return s


@dataclass
class ModelProfile:
    """A model launch profile — maps to a llama serve invocation."""
    name: str
    model: str = ""
    cuda_devices: Optional[list[str]] = None
    port: Optional[int] = None
    host: Optional[str] = None
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    dflash2: bool = False  # enable DFlash2 spec-draft addon if one exists for this model
    bin_override: Optional[str] = None  # per-profile launch binary (absolute path), standalone llama-server form
    kv_offload: Optional[bool] = None  # None = auto (single→spill, dual→pin)
    engine: str = "llama"  # launch backend: "llama" | "strata". Everything below is llama-only unless engine=="strata".
    strata: dict[str, Any] = field(default_factory=dict)  # Strata knobs: dir (repo), script (explicit run-*.sh), extra_args (verbatim CLI args). Never fed to the llama flag registry.
    # Task modes: {task_name: {flag: value}}. Each task maps raw llama.cpp
    # flags that merge on top of the base params at launch time. The profile
    # stays reasoning-agnostic — reasoning flags live only in task maps.
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    default_task: Optional[str] = None  # used when a launch names no task

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "ModelProfile":
        """Create a profile from a YAML dict (with optional 'model'/'params' keys)."""
        # Support both flat key=value format and structured format
        raw = dict(data)  # copy

        # Extract known fields
        model = raw.pop("model", raw.pop("hf_repo", ""))
        cuda_devices = raw.pop("cuda_devices", None)
        if cuda_devices is None:
            cuda = raw.pop("cuda", None)
            if cuda is not None:
                cuda_devices = [cuda] if isinstance(cuda, str) else list(cuda)
        port = raw.pop("port", None)
        host = raw.pop("host", None)
        description = raw.pop("description", "")
        dflash2 = bool(raw.pop("dflash2", False))
        bin_override_raw = raw.pop("bin", None) or ""
        kv_offload_raw = raw.pop("kv_offload", None)
        kv_offload = None if kv_offload_raw is None else bool(kv_offload_raw)
        engine = str(raw.pop("engine", "llama") or "llama").lower()
        raw_strata = raw.pop("strata", None) or {}
        strata_cfg = {str(k): v for k, v in raw_strata.items()} if isinstance(raw_strata, dict) else {}
        # Task modes — {name: {raw_flag: value}}. Keys keep their raw form
        # (e.g. '--temp', '--reasoning-effort'); no whitelist.
        raw_tasks = raw.pop("tasks", None) or {}
        tasks: dict[str, dict[str, Any]] = {}
        if isinstance(raw_tasks, dict):
            for tname, tparams in raw_tasks.items():
                if not isinstance(tparams, dict):
                    continue  # malformed task map — skip, base params govern
                tasks[str(tname)] = {str(k): v for k, v in tparams.items() if v is not None}

        default_task = raw.pop("default_task", None)

        # Remaining keys are llama serve parameters
        params: dict[str, Any] = {}
        for k, v in raw.items():
            if v is not None:
                params[k] = v

        return cls(
            name=name,
            model=model,
            cuda_devices=cuda_devices,
            port=port,
            host=host,
            params=params,
            description=description,
            dflash2=dflash2,
            bin_override=(bin_override_raw or None),
            kv_offload=kv_offload,
            engine=engine,
            strata=strata_cfg,
            tasks=tasks,
            default_task=str(default_task) if default_task else None,
        )

    def task_params(self, task: Optional[str]) -> dict[str, Any]:
        """Return the merged params for *task* (task map on top of base).

        task=None → base params only (profiles without a tasks: section).
        Raises ValueError if the profile has tasks but *task* is missing,
        or *task* is not one of the declared task names.
        """
        if not self.tasks:
            if task:
                raise ValueError(f"Profile '{self.name}' has no tasks — nothing to select from")
            return dict(self.params)
        task = task or self.default_task
        if not task:
            raise ValueError(f"Profile '{self.name}' has tasks {sorted(self.tasks)} — one must be selected")
        if task not in self.tasks:
            raise ValueError(f"Unknown task '{task}' for profile '{self.name}' — available: {sorted(self.tasks)}")
        merged = dict(self.params)
        merged.update(self.tasks[task])
        return merged

    def to_dict(self) -> dict:
        """Serialize to a dict for YAML output."""
        data: dict[str, Any] = {
            "model": self.model,
            "description": self.description,
        }
        if self.dflash2:
            data["dflash2"] = True
        if self.bin_override:
            data["bin"] = self.bin_override
        if self.kv_offload is not None:
            data["kv_offload"] = self.kv_offload
        if self.engine != "llama":
            data["engine"] = self.engine
        if self.strata:
            data["strata"] = self.strata
        if self.cuda_devices:
            data["cuda_devices"] = self.cuda_devices
        if self.host:
            data["host"] = self.host
        if self.port:
            data["port"] = self.port
        if self.tasks:
            data["tasks"] = self.tasks
        if self.default_task:
            data["default_task"] = self.default_task
        # Merge params
        data.update(self.params)
        return data

    def to_command(
        self,
        llama_bin: str,
        default_host: str,
        default_port: int,
        dflash2_bin: Optional[str] = None,
    ) -> tuple[list[str], dict[str, str]]:
        """Build the llama serve command + env vars from this profile.

        Binary routing (in precedence order): per-profile `bin:` override →
        DFlash2 addon build → system llama binary with 'serve' subcommand.
        Anything invoked as a standalone llama-server gets NO 'serve' arg.

        Returns: (cmd_list, env_dict)
        """
        if self.engine == "strata":
            return self._strata_command()
        # Choose binary + whether the 'serve' subcommand is required.
        use_dflash = self.dflash2 and bool(find_dflash_addon(self.model))
        if self.bin_override:  # explicit per-profile standalone llama-server
            cmd = [self.bin_override]
        elif use_dflash and dflash2_bin:
            cmd = [dflash2_bin]  # standalone llama-server — no 'serve'
        else:
            cmd = [llama_bin, "serve"]

        # Add model via -hf (HuggingFace). Refs whose quant files sit in a
        # SUBFOLDER of the repo ("repo:subdir/file.gguf" — e.g. unsloth) can't
        # resolve with `-hf repo:QUANT`, so split them into bare `--hf-repo` +
        # `--hf-file`. Shards download automatically from -hff's first shard.
        model = self.model
        if "/" in model and ":" in model:
            ref_repo, _, tag = model.partition(":")
            if "/" in tag or tag.lower().endswith(".gguf"):  # subfolder path OR exact filename — needs explicit --hf-file
                cmd.extend(["-hf", ref_repo])
                cmd.extend(["-hff", tag.lstrip("/")])
            else:
                cmd.extend(["-hf", model])
        else:  # local path or other ref form (incl. "repo" without a tag)
            cmd.extend(["-m", model] if os.path.exists(model) else ["-hff", model])

        # Host and port (use profile value or defaults)
        host = self.host or default_host
        port = self.port or default_port
        cmd.extend(["--host", str(host)])
        cmd.extend(["--port", str(port)])

        # DFlash2 spec-draft addon — append --spec-type/--spec-draft-n-max/
        # -ngld/--spec-draft-device/--spec-draft-hf when the addon engages
        # (profile enables it AND a draft repo is registered for this model).
        # Explicit params (profile or user-set) win over the registry defaults.
        if use_dflash:
            addon = find_dflash_addon(self.model)
            if addon is not None:
                inject = dict(dflash_spec_params())
                inject["--spec-draft-hf"] = addon["draft_hf"]
                # The registry assumes two cards. A single visible card is
                # always CUDA0 to the process, whichever physical card it is.
                if len(self.cuda_devices or []) == 1 and "--spec-draft-device" in inject:
                    inject["--spec-draft-device"] = "CUDA0"
                for flag, value in inject.items():
                    if flag not in self.params:
                        cmd.extend([flag, str(value)])

        # Add all params (validated through the registry)
        # --- KV cache strategy ---------------------------------------------
        # Emitted as a BARE flag. The registry boolean path would emit
        # '--kv-offload false', which this llama build rejects, so KV is
        # handled out-of-band. Default: KV on the GPU next to its layers;
        # --no-kv-offload keeps the KV cache in RAM.
        kv = self.kv_offload
        if kv is None:
            kv = _explicit_kv_offload(self.params)
        if kv is None:
            kv = True
        cmd.append("--no-kv-offload" if not kv else "--kv-offload")

        for flag, value in self.params.items():
            if flag in KV_OFFLOAD_FLAGS:
                continue  # already emitted above as a bare flag
            param = param_registry.lookup(flag)
            if param is None:
                # Unknown flag — pass through anyway (llama may support it).
                # A bare boolean (True) becomes the flag; False is omitted.
                if isinstance(value, bool):
                    if value:
                        cmd.append(flag)
                else:
                    cmd.extend([flag, str(value)])
            elif param.takes_value:
                cmd.extend([flag, str(value)])
            elif param.is_boolean:
                # llama.cpp booleans are BARE flags: `--flag` enables,
                # `--no-flag` disables. There is NO `--flag true`/`--flag false`
                # form (the binary rejects it: "invalid argument: true").
                # `--reasoning` is the one hybrid: its value is 'on'/'off'/'auto',
                # so it takes a value even though the registry marks it boolean.
                if flag == "--reasoning":
                    cmd.extend([flag, str(value)])
                else:
                    enabled = (value is True) or (isinstance(value, str) and value.lower() not in ("false", "off", "no", "0"))
                    negated = flag.replace("--", "--no-", 1)
                    if enabled:
                        cmd.append(flag)
                    elif negated in param.long_flags:
                        cmd.append(negated)
                    # else: no off form ("--no-mmproj: false") — leaving it out is off

        # Build env vars — start from a clean base: inherited shell profiles can
        # carry LD_LIBRARY_PATH entries that resolve this repo's libs to OLDER
        # versions (e.g. brew llama.cpp before qwen4exp), silently downgrading
        # any binary we spawn ("unknown model architecture" on newer models).
        env = {k: v for k, v in os.environ.items() if not str(k).startswith("LD_LIBRARY")}
        if self.cuda_devices:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(self.cuda_devices)
            # Number cards like nvidia-smi (and the dashboard) does; CUDA's
            # default order is fastest-first.
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if use_dflash:
            # DFlash2 launch env (flash-attention enablement etc.) — registry-driven.
            env.update(dflash_spec_env())

        return cmd, env

    def _strata_command(self) -> tuple[list[str], dict[str, str]]:
        """Strata launch line. Strata serves its own OpenAI/Anthropic API on the same :8080 llama uses — the engines are mutually exclusive by design (MM's single PID slot enforces it), so no port juggling and Hermes' provider config survives an engine swap. setup's run-<size>.sh is the canonical command; model/GPU/KV layout lives in strata-<model>.json written by ./setup.sh."""
        script = _resolve_strata_script(self.strata.get("dir") or strata_dir(), self.strata.get("script"))
        if isinstance(script, list):  # ambiguous glob (resolver returns candidates — never silently pick)
            raise ValueError(f"Several Strata run scripts — set strata.script: {', '.join(str(c.name) for c in script)}")
        if not script:
            raise FileNotFoundError(
                "Strata is not installed. Clone https://github.com/Niko1221/Strata and run "
                "./setup.sh --yes (see plan .hermes/plans/*strata*). Model Manager only starts an installed engine.")
        cmd = [str(script)]
        for a in (self.strata.get("extra_args") or []):
            cmd.append(str(a))                       # verbatim passthrough; NO llama flag registry here
        env = {k: v for k, v in os.environ.items() if not str(k).startswith("LD_LIBRARY")}  # same downgrade guard as the llama path
        return cmd, env

    def to_shell_script(
        self,
        llama_bin: str,
        default_host: str,
        default_port: int,
        dflash2_bin: Optional[str] = None,
    ) -> str:
        """Render this profile as a bash script (backwards compat with existing .sh scripts)."""
        cmd, env = self.to_command(llama_bin, default_host, default_port, dflash2_bin)

        lines = [
            "#!/usr/bin/env bash",
            "",
        ]

        # Env vars
        for k, v in sorted(env.items()):
            if k == "CUDA_VISIBLE_DEVICES":
                lines.append(f'export {k}="{v}"')

        # Command (group flag+value pairs on same line)
        cmd_parts = []
        i = 0
        while i < len(cmd):
            token = cmd[i]
            # Check if this is a flag that takes a value (next token is its value)
            if token.startswith('-') and i + 1 < len(cmd):
                # Look ahead — if next token doesn't start with '-', it's a value
                if not cmd[i + 1].startswith('-'):
                    cmd_parts.append(f"{token} {cmd[i + 1]}")
                    i += 2
                    continue
            cmd_parts.append(token)
            i += 1

        cmd_str = f"{cmd[0]} \\\n  " + " \\\n  ".join(cmd_parts[1:])
        lines.append(cmd_str)

        script = "\n".join(lines) + "\n"
        return script


# -- Core manager -------------------------------------------------------------

class ModelManager:
    """Manages llama.cpp serve instances via profiles.

    Handles:
    - Profile loading/saving (YAML)
    - Launching/stopping llama serve
    - Checking running status
    - Generating shell scripts from profiles (backwards compat)
    """

    def __init__(self, config_dir: Optional[Path] = None, slot: str = "main"):
        self.slot = slot
        self._other: Optional["ModelManager"] = None  # the other slot, see in_slot()
        self._proc: Any = None  # the model we started last, if this process did
        self.config_dir = config_dir or CONFIG_DIR
        self.profiles_dir = self.config_dir / "profiles"
        self.global_config_path = self.config_dir / "model_manager.yaml"
        self.pid_file = _slot_file(PID_FILE, slot)
        self.state_file = _slot_file(STATE_FILE, slot)
        self.log_file = _slot_file(LOG_FILE, slot)
        self.log_dir = LOG_DIR

        # Load global config
        self._config = self._load_global_config()

    # -- Slots ----------------------------------------------------------------

    def in_slot(self, slot: Optional[str]) -> "ModelManager":
        """The manager for *slot* (None = main). ValueError for unknown names."""
        slot = slot or "main"
        if slot not in SLOTS:
            raise ValueError(f"Unknown slot {slot!r}: use {' or '.join(SLOTS)}")
        if slot == self.slot:
            return self
        if self._other is None:
            other = ModelManager(self.config_dir, slot=slot)
            other.profiles_dir, other.log_dir, other._config = self.profiles_dir, self.log_dir, self._config
            other._other, self._other = self, other
        return self._other

    def slots(self) -> list["ModelManager"]:
        return [self.in_slot(name) for name in SLOTS]

    @staticmethod
    def _strata_cards(profile: ModelProfile) -> list[str]:
        cards = str(strata_config_params(profile).get("--gpu", "")).split(",")
        return [c.strip() for c in cards if c.strip().isdigit()] or [str(g["index"]) for g in query_gpus()]

    def cards_in_use(self) -> list[str]:
        """Cards the running model was given or holds memory on."""
        if not self.is_running():
            return []
        state = self._read_state() or {}
        cards = [str(c) for c in state.get("cuda_devices") or []]
        if not cards and state.get("engine") == "strata":
            try:
                cards = self._strata_cards(self.load_profile(state.get("profile") or ""))
            except (FileNotFoundError, ValueError):
                pass  # adopted or since deleted: measured memory has to do
        return sorted({*cards, *self.gpu_memory()})

    # -- Memory a profile needs --------------------------------------------------

    @property
    def _memory_file(self) -> Path:
        return self.state_file.with_name(".llama-server-memory.json")

    @staticmethod
    def _memory_key(profile: ModelProfile) -> str:
        """Everything that changes how much memory a launch takes; sampling doesn't."""
        sampling = ("--temp", "--top-", "--min-p", "--presence-", "--repeat-", "--frequency-", "--reasoning")
        params = {k: str(v) for k, v in profile.params.items() if not k.startswith(sampling)}
        return json.dumps([profile.model, profile.dflash2, profile.bin_override, params], sort_keys=True)

    def vram_needed(self, profile: ModelProfile) -> tuple[float, bool]:
        """(GB, measured?): what this setup really took last time, else the estimate."""
        used = _read_json(self._memory_file).get(self._memory_key(profile))
        return (float(used), True) if used else (estimate_profile_vram(profile), False)

    def _room(self, profile: ModelProfile, reclaim: Optional[dict[str, float]] = None) -> dict:
        """Does *profile* fit on its cards right now?

        *reclaim* is memory (by card) a switch frees before launching. `blocked`
        means the other slot's model is in the way: that launch is refused,
        because llama.cpp would not fail but quietly run layers on the CPU.
        Too little room for any other reason is only worth a warning.
        """
        other = next(s for s in self.slots() if s is not self)
        taken = set(other.cards_in_use())
        name = (other._read_state() or {}).get("profile") or "another model"
        strata = profile.engine == "strata"
        cards = self._strata_cards(profile) if strata else profile.cuda_devices
        where = f"GPU {', '.join(cards)}" if cards else "No GPU"
        in_the_way = bool(taken and (not cards or taken & set(cards)))
        result = {"need_gb": None, "measured": False, "gpus": cards or [], "free_gb": None,
                  "fits": None, "blocked": False, "message": ""}
        if strata:
            if in_the_way:
                result.update(fits=False, blocked=True, message=f"{where}: {name} is running there and Strata "
                              f"needs the whole card. Stop {name} first.")
            return result
        need, measured = self.vram_needed(profile)
        if need <= 0:
            return result
        free = {str(i): gb + (reclaim or {}).get(str(i), 0.0) for i, gb in _query_gpu_vram()}
        # No card chosen yet: one card, or split over all of them.
        room = sum(free.get(c, 0.0) for c in cards) if cards else sum(free.values())
        fits = need <= room
        result.update(need_gb=round(need, 1), measured=measured, free_gb=round(room, 1), fits=fits,
                      blocked=not fits and in_the_way)
        if not fits:
            has = f"has {room:.1f} GB free" if cards else f"has room ({room:.1f} GB free in total)"
            result["message"] = f"{where} {has}{f' while {name} is running' if in_the_way else ''}; " \
                                f"{profile.name} needs about {need:.1f} GB."
            if in_the_way:
                result["message"] += f" Choose another GPU or stop {name} first."
        return result

    def _check_room(self, profile: ModelProfile, reclaim: Optional[dict[str, float]] = None) -> None:
        if not any(s.is_running() for s in self.slots() if s is not self):
            return
        room = self._room(profile, reclaim)
        if room["blocked"]:
            raise GpuBusyError(room["message"])

    def fit(self, profile_name: str, task: Optional[str] = None, cuda_devices=None) -> dict:
        """What a launch into this slot would find, counting what it replaces as free."""
        return self._room(self._resolve(profile_name, None, None, False, task, cuda_devices), self.gpu_memory())

    def _load_global_config(self) -> dict[str, Any]:
        """Load or create the global config file."""
        if self.global_config_path.exists():
            with open(self.global_config_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                return {**DEFAULT_GLOBAL_CONFIG, **data}
        return dict(DEFAULT_GLOBAL_CONFIG)

    def _save_global_config(self, config: dict[str, Any]) -> None:
        """Save global config to disk."""
        self.global_config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.global_config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=True)

    # -- Profile management ---------------------------------------------------

    def list_profiles(self) -> list[str]:
        """List all available profile names (sorted)."""
        if not self.profiles_dir.exists():
            return []
        profiles = []
        for f in self.profiles_dir.glob("*.yaml"):
            name = f.stem
            if not name.startswith("."):
                profiles.append(name)
        return sorted(profiles)

    def _profile_path(self, name: str) -> Path:
        """Resolve a profile NAME to its YAML path, rejecting anything that could
        escape profiles_dir. The API is LAN-reachable (phone control), so a name
        like '../../x' must never become a filesystem path."""
        if not isinstance(name, str) or not _PROFILE_NAME_RE.fullmatch(name) or ".." in name:
            raise ValueError(
                f"Invalid profile name {name!r}: use letters, digits, '.', '_', '-' "
                "(must start with a letter or digit, no '..')"
            )
        return self.profiles_dir / f"{name}.yaml"

    def load_profile(self, name: str) -> ModelProfile:
        """Load a profile by name from the profiles directory."""
        path = self._profile_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Profile not found: {name}")
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return ModelProfile.from_dict(name, data)

    def save_profile(self, profile: ModelProfile) -> None:
        """Save a profile to the profiles directory."""
        path = self._profile_path(profile.name)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(profile.to_dict(), f, default_flow_style=False, sort_keys=True)

    def update_profile_params_lines(
        self, name: str, updated: dict[str, Any], removed=None, task: Optional[str] = None
    ) -> tuple[bool, ModelProfile]:
        """Apply launch-flag deltas while preserving every untouched YAML line."""
        path = self._profile_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Profile not found: {name}")
        source = path.read_text(encoding="utf-8")
        data = yaml.safe_load(source) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Profile {name!r} must contain a YAML mapping")
        profile = ModelProfile.from_dict(name, data)
        if task is not None and task not in profile.tasks:
            raise KeyError(task)
        target = profile.params if task is None else profile.tasks[task]

        changes: dict[str, Any] = {}
        for raw_key, value in (updated or {}).items():
            key = str(raw_key).strip()
            if not key.startswith("-") or len(key) < 2:
                continue
            if value is None:
                changes[key] = None
            elif isinstance(value, bool):
                changes[key] = value
            else:
                normalized = str(value).strip()
                changes[key] = normalized if normalized else None
        for raw_key in (removed or []):
            key = str(raw_key).strip()
            if key.startswith("-") and len(key) >= 2:
                changes[key] = None

        effective: dict[str, Any] = {}
        for key, value in changes.items():
            if value is None:
                if key in target:
                    effective[key] = None
            elif key not in target or not (
                isinstance(value, str) and str(target[key]).strip() == value
            ) and target.get(key) != value:
                effective[key] = value
        if not effective:
            return False, profile

        def mapping_pair(node, key):
            if not isinstance(node, yaml.MappingNode):
                return None
            for key_node, value_node in node.value:
                if isinstance(key_node, yaml.ScalarNode) and key_node.value == key:
                    return key_node, value_node
            return None

        def target_node_for(text):
            root = yaml.compose(text)
            if not isinstance(root, yaml.MappingNode):
                raise ValueError(f"Profile {name!r} must contain a YAML mapping")
            if task is None:
                return root, None
            tasks_pair = mapping_pair(root, "tasks")
            if not tasks_pair:
                raise KeyError(task)
            task_pair = mapping_pair(tasks_pair[1], task)
            if not task_pair:
                raise KeyError(task)
            return task_pair[1], task_pair[0]

        target_node, task_key_node = target_node_for(source)
        pairs = {
            key_node.value: (key_node, value_node)
            for key_node, value_node in target_node.value
            if isinstance(key_node, yaml.ScalarNode)
        }
        edits = []
        additions = {}
        newline = "\r\n" if "\r\n" in source else "\n"
        for key, value in effective.items():
            if value is None:
                pair = pairs.get(key)
                if pair:
                    key_node, value_node = pair
                    start = source.rfind("\n", 0, key_node.start_mark.index) + 1
                    end = source.find("\n", value_node.end_mark.index)
                    edits.append((start, len(source) if end < 0 else end + 1, ""))
                continue
            pair = pairs.get(key)
            if not pair:
                additions[key] = value
                continue
            value_node = pair[1]
            if not isinstance(value_node, yaml.ScalarNode):
                raise ValueError(f"Profile flag {key!r} must have a scalar value")
            encoded = json.dumps(value, ensure_ascii=False) if isinstance(value, str) else ("true" if value else "false")
            edits.append((value_node.start_mark.index, value_node.end_mark.index, encoded))

        text = source
        for start, end, replacement in sorted(edits, key=lambda item: item[0], reverse=True):
            text = text[:start] + replacement + text[end:]

        if additions:
            new_target, new_task_key = target_node_for(text)
            new_pairs = [
                (key_node, value_node)
                for key_node, value_node in new_target.value
                if isinstance(key_node, yaml.ScalarNode)
            ]
            flag_pairs = [pair for pair in new_pairs if pair[0].value.startswith("-")]
            if flag_pairs:
                anchor_node = flag_pairs[-1][1]
                end = text.find("\n", anchor_node.end_mark.index)
                insert_at = len(text) if end < 0 else end + 1
                indent = flag_pairs[-1][0].start_mark.column
            elif task is not None and new_task_key is not None:
                end = text.find("\n", new_task_key.end_mark.index)
                insert_at = len(text) if end < 0 else end + 1
                sibling_indents = []
                tasks_pair = mapping_pair(yaml.compose(text), "tasks")
                if tasks_pair:
                    for sibling_key, sibling_value in tasks_pair[1].value:
                        if isinstance(sibling_value, yaml.MappingNode) and sibling_value.value:
                            sibling_indents.append(sibling_value.value[0][0].start_mark.column)
                indent = sibling_indents[0] if sibling_indents else new_task_key.start_mark.column + 2
            elif new_pairs:
                first_key = new_pairs[0][0]
                insert_at = text.rfind("\n", 0, first_key.start_mark.index) + 1
                indent = first_key.start_mark.column
            else:
                insert_at = len(text)
                indent = 0

            prefix = "" if insert_at == 0 or text[:insert_at].endswith("\n") else newline
            rows = "".join(
                " " * indent + key + ": " + (json.dumps(value, ensure_ascii=False) if isinstance(value, str) else ("true" if value else "false")) + newline
                for key, value in sorted(additions.items())
            )
            text = text[:insert_at] + prefix + rows + text[insert_at:]

        updated_data = yaml.safe_load(text) or {}
        saved_profile = ModelProfile.from_dict(name, updated_data)
        saved_target = saved_profile.params if task is None else saved_profile.tasks[task]
        for key, value in effective.items():
            if value is None:
                if key in saved_target:
                    raise ValueError(f"Failed to remove profile flag {key!r}")
            elif saved_target.get(key) != value:
                raise ValueError(f"Failed to persist profile flag {key!r}")
        _write_atomic(path, text)
        return True, saved_profile

    def save_defaults(self, name: str, task: Optional[str], cuda_devices) -> ModelProfile:
        """Save the task and GPUs a launch uses when it names none. Blank = no default / auto.

        Edits those two YAML keys in place; comments and everything else stay.
        """
        profile = self.load_profile(name)
        task = task or None
        if task and task not in profile.tasks:
            raise ValueError(f"Unknown task '{task}' for profile '{name}' — available: {sorted(profile.tasks)}")
        wanted = {"default_task": task}
        if profile.engine != "strata":  # Strata's GPUs are in its own config
            wanted["cuda_devices"] = parse_cuda_devices(cuda_devices)

        path = self._profile_path(name)
        text = path.read_text(encoding="utf-8")
        for key, value in wanted.items():
            line = f"{key}: {json.dumps(value)}\n" if value else ""
            pair = next((p for p in yaml.compose(text).value if p[0].value == key), None)
            if pair is None:
                text = text + ("" if text.endswith("\n") else "\n") + line if line else text
                continue
            last = pair[1]
            while isinstance(last, yaml.CollectionNode) and not last.flow_style and last.value:
                last = last.value[-1]  # a block list's own end mark runs on into later comments
            end = text.find("\n", last.end_mark.index)
            text = text[:pair[0].start_mark.index] + line + (text[end + 1:] if end >= 0 else "")

        saved = ModelProfile.from_dict(name, yaml.safe_load(text))
        expected = {**vars(profile), **wanted}
        if vars(saved) != expected:
            raise ValueError(f"Could not save defaults in {path.name}: edit it by hand")
        _write_atomic(path, text)
        return saved

    def update_strata_config_params(self, name: str, updated: dict, removed=None) -> tuple[bool, dict]:
        """Apply flag deltas to the Strata engine config (strata-<model>.json) that the
        profile's run script passes as --config — the Strata counterpart of
        update_profile_params_lines. `--gpu`/`--layer-split` edit the config's gpu /
        layer_split keys; every other flag edits the engine `args` array in place
        (empty-string value removes the flag; a bool value adds it valueless). Returns
        (changed, params_after). setup's own re-runs carry unknown keys over (#629),
        so hand edits survive a re-install."""
        profile = self.load_profile(name)
        if profile.engine != "strata":
            raise ValueError(f"Profile {name!r} is not a Strata profile")
        path = _strata_config_path(profile)
        if path is None:
            raise FileNotFoundError(
                f"Strata config for profile {name!r} not found — run ./setup.sh first")
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError(f"Strata config {path} must be a JSON object")

        # args array → ordered (flag, value|None) pairs
        args = cfg.get("args") or []
        pairs: list[list] = []
        i = 0
        while i < len(args):
            tok = str(args[i])
            if tok.startswith("--") and i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                pairs.append([tok, str(args[i + 1])])
                i += 2
            else:
                pairs.append([tok, None])
                i += 1

        changes: dict[str, object] = {}
        for raw_key, value in (updated or {}).items():
            key = str(raw_key).strip()
            if not key.startswith("-") or len(key) < 2:
                continue
            if isinstance(value, bool):
                changes[key] = None if value is False else True   # False = remove
            else:
                s = str(value).strip() if value is not None else ""
                changes[key] = s or None                          # empty = remove
        for raw_key in (removed or []):
            key = str(raw_key).strip()
            if key.startswith("-") and len(key) >= 2:
                changes[key] = None

        changed = False
        for key, value in changes.items():
            if key == "--gpu":
                new = _parse_gpu_value(value) if value not in (None, True) else None
                if cfg.get("gpu") != new:
                    cfg["gpu"] = new
                    changed = True
                continue
            if key == "--layer-split":
                new = str(value).strip() if value not in (None, True) else None
                if new is not None and new != "auto":
                    parts = [p.strip() for p in new.split(",") if p.strip()]
                    new = [int(p) for p in parts] if parts and all(p.isdigit() for p in parts) else new
                if cfg.get("layer_split") != new:
                    cfg["layer_split"] = new
                    changed = True
                continue
            existing = next((p for p in pairs if p[0] == key), None)
            if value is None:
                if existing is not None:
                    pairs.remove(existing)
                    changed = True
            elif isinstance(value, bool):
                if existing is None:
                    pairs.append([key, None])
                    changed = True
                elif existing[1] is not None:
                    existing[1] = None
                    changed = True
            else:
                if existing is None:
                    pairs.append([key, str(value)])
                    changed = True
                elif existing[1] != str(value):
                    existing[1] = str(value)
                    changed = True

        if changed:
            cfg["args"] = [tok for pair in pairs for tok in (pair[0], pair[1]) if tok is not None]
            _write_atomic(path, json.dumps(cfg, indent=2) + "\n")
        return changed, strata_config_params(profile)

    def delete_profile(self, name: str) -> None:
        """Delete a profile by name."""
        path = self._profile_path(name)
        if path.exists():
            path.unlink()

    # -- Serve management -----------------------------------------------------

    @property
    def llama_bin(self) -> str:
        return self._config.get("llama_bin", DEFAULT_GLOBAL_CONFIG["llama_bin"])

    @property
    def dflash2_bin(self) -> str:
        """Standalone llama-server from the local DFlash2 build (spec-draft addon)."""
        return self._config.get("dflash2_bin", DEFAULT_GLOBAL_CONFIG["dflash2_bin"])

    @property
    def host(self) -> str:
        return self._config.get("host", DEFAULT_GLOBAL_CONFIG["host"])

    @property
    def port(self) -> int:
        key = "port" if self.slot == "main" else f"{self.slot}_port"
        return int(self._config.get(key, DEFAULT_GLOBAL_CONFIG[key]))

    def _read_pid(self) -> Optional[int]:
        """Read the PID from the PID file."""
        if not self.pid_file.exists():
            return None
        try:
            return int(self.pid_file.read_text().strip())
        except (ValueError, IOError):
            return None

    def _write_pid(self, pid: int) -> None:
        """Write the PID to the PID file."""
        _write_atomic(self.pid_file, str(pid))

    def _clear_pid(self) -> None:
        """Remove the PID file."""
        if self.pid_file.exists():
            self.pid_file.unlink()

    # -- Launch state snapshot ------------------------------------------------
    # Written at launch with the effective launch configuration (the dashboard's
    # source of truth for "what is running right now"); cleared on stop. check()
    # adds when it became healthy and the memory it took.

    def _read_state(self) -> Optional[dict]:
        """Read the launch snapshot, or None if absent/invalid."""
        if not self.state_file.exists():
            return None
        try:
            data = json.loads(self.state_file.read_text())
            return data if isinstance(data, dict) else None
        except (ValueError, IOError):
            return None

    def _write_state(self, state: dict) -> None:
        """Write the launch snapshot (write-once semantics at launch time)."""
        try:
            _write_atomic(self.state_file, json.dumps(state, indent=2))
        except IOError as e:
            print(f"  warning: could not write state file: {e}")

    def _clear_state(self) -> None:
        if self.state_file.exists():
            try:
                self.state_file.unlink()
            except IOError:
                pass

    # -- When a model dies ------------------------------------------------------

    @property
    def _failure_file(self) -> Path:
        return self.state_file.with_name(self.state_file.name.replace("state", "failure"))

    def failure(self) -> Optional[dict]:
        """The last model that died on its own, until the next launch, stop or dismissal."""
        f = _read_json(self._failure_file)
        return {k: v for k, v in f.items() if k != "recover"} or None

    def dismiss_failure(self) -> None:
        with op_lock(self.pid_file.parent):
            self._failure_file.unlink(missing_ok=True)

    def _bury(self) -> None:
        """Our model is gone and nobody stopped it: record why, and what to bring back."""
        state = self._read_state() or {}
        pid = self._read_pid()
        self._clear_pid()
        self._clear_state()
        # Nothing to explain for a server we didn't start, or one a reboot ended.
        if not state.get("request") or state.get("pid") != pid or state.get("boot_id") != _boot_id():
            return
        code = None
        if self._proc is not None and self._proc.pid == pid:
            # It counts as dead while its threads still let go of GPU memory; the
            # exit code only exists after that.
            with contextlib.suppress(subprocess.TimeoutExpired):
                code = self._proc.wait(timeout=STOP_KILL_WAIT_S)
        self._end_scope(state)
        lines = self.tail_log(200)["lines"]
        ran = state.get("healthy_at")
        if launch_failures.was_asked_to_stop(lines, code, bool(ran)):
            return
        if not ran:
            recover = state.get("fallback")
        elif state.get("recovered") and time.time() - ran < RECOVER_AGAIN_S:
            recover = None  # it was brought back moments ago and died again
        else:
            recover = state["request"]
        _write_atomic(self._failure_file, json.dumps({
            "profile": state.get("profile"),
            "task": state.get("task"),
            "phase": "running" if ran else "loading",
            # Hours of chat log hold old, survived errors; the end is what killed it.
            "reason": launch_failures.explain(lines[-40:] if ran else lines, code, state.get("engine_bin") or "",
                                              state.get("cuda_devices")),
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "log": Path(self.log_file).resolve().name,
            "recover": recover if self._config.get("auto_recover", True) else None,
        }, indent=2))

    def check(self) -> None:
        """One look at this slot; the dashboard calls it every few seconds.

        Notes when a model becomes healthy and what it uses, notices when it
        dies, and brings the last working one back: once, never in a loop.
        """
        state = self._read_state()
        pid = self._read_pid()
        ready = bool(state and not state.get("healthy_at") and self.is_running() and self._check_port_responds())
        with op_lock(self.pid_file.parent, blocking=False) as held:
            if not held or self._read_pid() != pid:
                return  # a launch or stop is under way
            if pid is not None and not self.is_running():
                self._bury()
            elif ready:
                self._write_state({**state, "healthy_at": time.time()})
            elif state and state.get("healthy_at") and "vram_gb" not in state:
                self._note_memory(state)
            self._bring_back()

    def _note_memory(self, state: dict) -> None:
        used = sum(self.gpu_memory().values())
        self._write_state({**state, "vram_gb": round(used, 2)})
        # Less than weights + KV means layers were left in RAM: not what it needs.
        if state.get("memory_key") and state.get("vram_floor_gb", 0) > 0 and used >= state["vram_floor_gb"]:
            _write_atomic(self._memory_file, json.dumps(
                {**_read_json(self._memory_file), state["memory_key"]: round(used, 2)}, indent=2))

    def _bring_back(self) -> None:
        failure = _read_json(self._failure_file)
        request = failure.pop("recover", None)
        if not request or self.is_running():
            return
        self._wait_port_free(PORT_FREE_WAIT_S)
        try:
            self.launch(**request)
            # Only a restart after its own crash counts against the once-only rule.
            self._write_state({**(self._read_state() or {}), "recovered": failure.get("phase") == "running"})
            failure["recovered"] = request.get("profile_name") or request.get("model")
        except Exception as e:  # noqa: BLE001 — shown to the user; must not be retried
            failure["recover_error"] = str(e)
        _write_atomic(self._failure_file, json.dumps(failure, indent=2))

    # -- External (out-of-band) llama-server adoption --------------------------
    # A server can serve our port without us launching it — e.g. a manual
    # shell script from ~/Desktop or another terminal. Until we adopt it, the
    # dashboard reports "stopped" and no KV allocation even though the model
    # is clearly occupying VRAM.

    def _has_live_managed(self) -> bool:
        """True if our PID file names a process that is actually alive."""
        pid = self._read_pid()
        return pid is not None and self.is_running()

    @staticmethod
    def _cmdline_is_llama_server(args: list[str]) -> bool:
        """Heuristic: does this /proc cmdline belong to a llama-server process?

        The llama-server binary is argv[0] in every launch shape we care about —
        direct exec, `bash -c 'exec llama-server ...'`, or a wrapper script's
        child (which appears as its own /proc entry). Wrapper scripts that
        merely spawn+wait show up as the child, so no script-content probing.
        """
        return bool(args) and "llama-server" in os.path.basename(args[0])

    @staticmethod
    def _cmdline_is_strata_server(args: list[str]) -> bool:
        """Heuristic: does this /proc cmdline belong to a Strata serve process?

        Shapes we care about (run-<size>.sh execs .venv/bin/python):
          python .../serve/server.py --engine strata --config strata-*.json [--port N]
          strata <pack args>            — the native engine exe, if ever run bare
        Narrow on purpose: a path ending in serve/server.py (or argv[0]==strata)
        is what holds our HTTP port; unrelated python processes never match.
        """
        if not args:
            return False
        return any(a.endswith("serve/server.py") for a in args) or os.path.basename(args[0]) == "strata"

    def _find_external_llama_server(self) -> Optional[int]:
        """Return the PID of an out-of-band engine server serving OUR port, or None.

        Matches llama-server AND Strata's serve process — both are engines MM
        can manage on this single :8080 slot (mutually exclusive by design), and
        adoption must see either one so a manual launch is neither double-
        launched over nor left invisible to status()/stop().

        A server on any other port (e.g. one launched before we knew about it,
        or a different tool's instance) is deliberately NOT adopted — adopting
        it would let us manage/stop a process we have no business touching.
        """
        target_pid = self._read_pid()
        try:
            pids = [p for p in os.listdir("/proc") if p.isdigit()]
        except OSError:
            return None
        want_port = str(self.port)
        for pid_s in sorted(pids, key=int):
            pid = int(pid_s)
            if pid == target_pid or pid == os.getpid():
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            except (OSError, IOError):
                continue  # process vanished — /proc entry is gone
            if not (self._cmdline_is_llama_server(args) or self._cmdline_is_strata_server(args)):
                continue
            # Find "--port" anywhere AFTER the binary token: argv may carry an
            # incidental positional (a script path in some launch shapes) before
            # the real flags begin.
            for i, a in enumerate(args[1:], start=1):
                if a == "--port":
                    port_val = args[i + 1] if i + 1 < len(args) else ""
                    if port_val == want_port:
                        return pid
                    break  # first --port wins; it's the server's listen port
        return None

    def _live_model_id(self) -> Optional[str]:
        """Ask this server's own /v1/models for its loaded model id (best-effort)."""
        import urllib.request
        url = f"http://{self.host}:{self.port}/v1/models"
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                data = json.loads(resp.read().decode() or "{}")
            ids = [m.get("id") for m in (data.get("data") or []) if m.get("id")]
            return ids[0] if ids else None
        except Exception:
            return None

    def _adopt_external_if_present(self) -> bool:
        """Adopt an out-of-band llama-server serving our port, best-effort.

        Rewrites the PID file to it and (re)builds the launch snapshot from
        its cmdline so status()/running_kv_allocation() stay accurate.
        Returns True when a new server was adopted; False otherwise. Safe to
        call repeatedly — once adopted, _has_live_managed() is True.
        """
        if self._has_live_managed():
            return False
        # Mid-launch the files are half-written and the new server is already
        # visible in /proc; a poll must not adopt it as "external".
        with op_lock(self.pid_file.parent, blocking=False) as held:
            return held and self._adopt_external_locked()

    def _adopt_external_locked(self) -> bool:
        if self._has_live_managed():
            return False

        # Clear the stale trail of whatever we stopped tracking (dead PID left
        # behind by a launch that died, e.g. port already occupied).
        if self.pid_file.exists() and not self.is_running():
            self._bury()

        pid = self._find_external_llama_server()
        if pid is None:
            return False

        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except (OSError, IOError):
            return False

        strata_serve = self._cmdline_is_strata_server(args)  # engine stamped into state below

        # Identify the server's flag region in its cmdline:
        #   bash -c '... llama-server ...'  → flags begin after "bash","-c"
        #   bash <script.sh>                → first token that looks like a flag
        #                                     (scripts may have VAR=... lines first)
        #   direct exec                     → argv[0] is the binary path, flags from 1
        parse_from = 1
        if os.path.basename(args[0]) in ("bash", "sh") and len(args) > 2:
            # `bash -c '...'` → flags are embedded in the command string; but a
            # real launch execs the binary, so its child is what we adopt. If we
            # DO land on a bash entry (rare), start after "-c" and look for the
            # first real flag token inside the string.
            parse_from = 3
            for j, tok in enumerate(args):
                if tok == "-hf" or (tok.startswith("--")) \
                        or (tok.startswith("-") and len(tok) > 1 and not tok[1].isdigit()):
                    parse_from = j
                    break

        params: dict[str, Any] = {}
        raw_keys: set[str] = set()   # flags exactly as typed on the cmdline
        model_id: Optional[str] = None
        i = parse_from
        while i < len(args):
            a = args[i]
            if a == "-hf" and i + 1 < len(args):
                model_id = args[i + 1]
                i += 2
                continue
            # llama-server positional model path (GGUF file argument)
            if not a.startswith("-") and a.endswith(".gguf"):
                if model_id is None:
                    model_id = os.path.basename(a)
                i += 1
                continue
            # --key value / -c 262144 style flags. Store under BOTH the raw
            # form (e.g. "-c") and canonical long form ("--ctx-size" when the
            # registry knows it), so consumers reading either shape hit.
            if a.startswith("-"):
                flag = a[2:] if a.startswith("--") else a[1:]
                nxt = args[i + 1] if i + 1 < len(args) else None
                val: Any = True
                consumed = i + 1
                if nxt is not None and not nxt.startswith("-"):
                    val, consumed = nxt, i + 2
                params.setdefault(a, val)          # raw form (-c / --tensor-split)
                raw_keys.add(a)
                long_form = "--" + flag if a.startswith("--") else None
                if long_form is None:              # short form: resolve canonical
                    pdef = param_registry.by_short(f"-{flag}") \
                        if hasattr(param_registry, "by_short") else None
                    plf = getattr(pdef, "primary_long_flag", "") or ""
                    long_form = plf if plf.startswith("--") else "--" + flag
                params.setdefault(long_form, val)  # canonical --long form
                i = consumed
            else:
                i += 1

        if model_id is None:
            # No -hf/--model on cmdline (manual launch): ask the live server what it's running — /v1/models knows regardless of how we started. Best-effort; a probe failure just means "not adopted".
            model_id = self._live_model_id()
        if model_id is None and strata_serve:
            # Strata serve carries no llama-style ref on its cmdline; the per-model
            # config JSON (run script's --config) names it. If even that misses,
            # adopt anyway — KV math reports N/A for strata states regardless, so a
            # missing name is cosmetic here but blocking adoption would not be.
            cfg_arg = next((args[i + 1] for i, a in enumerate(args) if a == "--config" and i + 1 < len(args)), None)
            if cfg_arg:
                try:
                    with open(cfg_arg, "r", encoding="utf-8") as f:
                        model_id = (json.load(f) or {}).get("model_name") or None
                except Exception:
                    pass
        if model_id is None and not strata_serve:
            return False  # can't estimate KV without a model — don't adopt blindly

        # Reconstruct cuda_devices. Ground truth is the adopted process's own
        # CUDA_VISIBLE_DEVICES (manual/MM launches pin cards that way). Only
        # when it is unset: split entry COUNT = number of pinned cards, else
        # every visible GPU.
        cuda_devices = self._process_cuda_devices(pid)
        ts = params.get("tensor-split") or params.get("--tensor-split")
        if cuda_devices:
            pass  # the process's own CUDA_VISIBLE_DEVICES is ground truth
        elif ts and "," in str(ts):
            n_split = len([s for s in str(ts).split(",") if s.strip()])
            cuda_devices = [str(g["index"]) for g in query_gpus()][:n_split] or None
        else:
            cuda_devices = None
        if not cuda_devices:
            cuda_devices = [str(g["index"]) for g in query_gpus()] or ["0"]

        self._write_state({
            "pid": pid,
            "start_ticks": _start_ticks(pid),
            "profile": "external",
            "task": None,
            "model": model_id,
            # Which engine this is: stop()/KV math branch on it. Absent in old
            # states == llama; a strata serve adopted without the key would get
            # llama SIGTERM semantics and bogus KV estimates.
            "engine": "strata" if strata_serve else "llama",
            "cuda_devices": [str(d) for d in cuda_devices],
            # Persist flags AS TYPED (short or long) — dropping every '--' key
            # lost long-form launches (--ctx-size 262144 read back as 8192).
            "params": {k: v for k, v in params.items() if k in raw_keys},
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        self._write_pid(pid)
        print(f"  Adopted externally launched llama-server (PID: {pid}, model: {model_id})")
        return True

    @staticmethod
    def _process_cuda_devices(pid: int) -> Optional[list[str]]:
        """CUDA_VISIBLE_DEVICES of a live process as a card list, or None when
        unset/unreadable. Empty string means 'no GPUs' -> also None (callers
        fall back to their heuristics rather than report zero cards)."""
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                env = f.read().split(b"\0")
        except OSError:
            return None
        for entry in env:
            if entry.startswith(b"CUDA_VISIBLE_DEVICES="):
                val = entry.split(b"=", 1)[1].decode(errors="replace")
                cards = [c.strip() for c in val.split(",") if c.strip()]
                return cards or None
        return None

    def is_running(self) -> bool:
        """True while the process we launched (or adopted) is alive.

        The PID file outlives a reboot and PIDs get reused, so the PID alone
        proves nothing: the start time has to match, or, for launches recorded
        without one, the process has to look like an engine.
        """
        pid = self._read_pid()
        if pid is None or not self._pid_alive(pid):
            return False
        state = self._read_state() or {}
        if state.get("pid") == pid and state.get("start_ticks"):
            return state["start_ticks"] == _start_ticks(pid)
        args = _cmdline(pid)
        return self._cmdline_is_llama_server(args) or self._cmdline_is_strata_server(args)

    def status(self) -> dict:
        """Get the current status of the running instance.

        Returns:
            Dict with keys: running, pid, port, healthy, profile
        """
        # If nothing we manage is alive but a llama-server serves our port
        # from outside (manual script launch), adopt it so task/KV state
        # stays accurate instead of silently reporting "stopped".
        if not self._has_live_managed():
            self._adopt_external_if_present()

        pid = self._read_pid()
        running = pid is not None and self.is_running()
        healthy = running and self._check_port_responds()

        # Launch snapshot — what the running server was started with.
        # Present only while the process it describes is alive; a PID
        # without a state file (e.g. launched before tasks existed) is
        # just running, with no task badge.
        state = self._read_state() if running else None
        if state:
            state = {"task": state.get("task"),
                     "profile": state.get("profile"),
                     "model": state.get("model"),
                     "engine": str(state.get("engine") or "llama"),  # absent in pre-engine states == llama
                     "params": state.get("params") or {}}

        return {
            "slot": self.slot,
            "running": running,
            "pid": pid if running else None,
            "port": self.port,
            "url": f"http://{self.host}:{self.port}/v1",
            "gpus": self.cards_in_use() if running else [],
            "healthy": healthy,
            "model": (state or {}).get("model"),
            "task": (state or {}).get("task"),
            "profile": (state or {}).get("profile"),
            "engine": str(state["engine"]) if state else None,
            "params": (state or {}).get("params") or {},
            "kv": self.running_kv_allocation() if running else None,
            "failure": self.failure(),
        }

    def gpu_memory(self) -> dict[str, float]:
        """Measured VRAM (GB) this model holds, by card index. {} when unknown."""
        pid = self._read_pid()
        used: dict[str, float] = {}
        if pid is None or not self.is_running():
            return used
        try:
            processes = _gpu_processes()
        except (subprocess.SubprocessError, FileNotFoundError):
            return used
        for card, proc, gb in processes:
            if _in_tree(proc, pid):
                used[card] = used.get(card, 0.0) + gb
        return used

    def running_kv_allocation(self) -> Optional[dict]:
        """KV-cache memory of the running model, by card.

        Size comes from the model file (see profile_kv_gb), then gets checked
        against the VRAM the process really holds: when that is less than
        weights + KV, llama.cpp left part of the model in RAM, and the KV
        cache is split in the same proportion. None when nothing is running or
        for Strata, which lays out its own memory.
        """
        # An external server on our port counts too, so /api/gpus sees it.
        if not self.is_running():
            self._adopt_external_if_present()
        if not self.is_running():
            return None
        state = self._read_state()
        if not state or str(state.get("engine") or "llama") == "strata" or not state.get("model"):
            return None

        params, model = state.get("params") or {}, state["model"]
        kv_total = profile_kv_gb(model, params)
        weights = profile_weights_gb(model, params) or 0.0
        cards = [str(d) for d in (state.get("cuda_devices") or [])] \
            or [str(g["index"]) for g in query_gpus()] or ["0"]
        measured = self.gpu_memory()
        held = sum(measured.values())

        if _explicit_kv_offload(params) is False:
            on_gpu = 0.0
        elif held and kv_total + weights:
            on_gpu = kv_total * min(1.0, held / (kv_total + weights))
        else:
            on_gpu = kv_total
        per_gpu = {c: on_gpu * (measured.get(c, 0.0) / held if held else 1 / len(cards))
                   for c in dict.fromkeys([*cards, *measured])}
        total, shown = round(kv_total, 2), round(on_gpu, 2)
        return {
            "model": model,
            "ctx_size": _ctx_size(params),
            "kv_total_gb": total,
            "kv_on_gpu_gb": shown,
            "kv_ram_gb": round(total - shown, 2),
            "per_gpu_gb": {c: round(gb, 2) for c, gb in per_gpu.items()},
            "pinned_gpus": cards,
        }

    def _check_port_responds(self, timeout: float = 2.0) -> bool:
        """Check if the server port is responding to HTTP requests."""
        import urllib.request
        url = f"http://{self.host}:{self.port}/health"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            # /health might not exist, try /v1/models
            try:
                url = f"http://{self.host}:{self.port}/v1/models"
                with urllib.request.urlopen(url, timeout=timeout) as resp:
                    return resp.status == 200
            except Exception:
                return False

    # -- Port quiescence primitives (stop/launch race guard) -------------------

    def _port_is_free(self) -> bool:
        """True when nothing is listening on host:port (bind probe).

        SO_REUSEADDR only relaxes TIME_WAIT — an active listener on the same
        port (wildcard or same address) still fails the bind with EADDRINUSE,
        so a successful bind proves the slot is genuinely free.
        """
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((self.host, self.port))
                return True
            except OSError:
                return False

    def _wait_port_free(self, timeout: float) -> bool:
        """Poll _port_is_free() until it holds or the budget runs out."""
        deadline = time.monotonic() + timeout
        while True:
            if self._port_is_free():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)

    def _pid_alive(self, pid: int) -> bool:
        """signal-0 liveness that treats a ZOMBIE as dead.

        A killed-but-unreaped child answers signal-0 successfully forever
        (only its parent's wait() reaps it), which would wedge stop()'s
        reap-wait on a process that is functionally gone — it holds no port
        and no VRAM. /proc state 'Z' is the honest no.
        """
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        return _proc_stat(pid)[:1] not in ([], ["Z"])

    def _wait_pid_gone(self, pid: int, timeout: float) -> bool:
        """Poll until the process dies (or is reaped) or the budget runs out.

        Fixes the old behaviour of returning from stop() the instant a signal
        was SENT: the switch then launched a new serve while the dying one was
        still holding its VRAM and (until close()) the port.
        """
        deadline = time.monotonic() + timeout
        while True:
            if not self._pid_alive(pid):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)

    def launch(
        self,
        profile_name: Optional[str] = None,
        model: Optional[str] = None,
        extra_params: Optional[dict[str, Any]] = None,
        dflash2: bool = False,
        background: bool = True,
        task: Optional[str] = None,
        cuda_devices: "str | list[str] | None" = None,
    ) -> Optional[subprocess.Popen]:
        """Launch a llama serve instance.

        GPU assignment is automatic based on estimated VRAM (unless the profile
        pins cuda_devices): fits one card's free VRAM → that card; otherwise
        both cards via CUDA_VISIBLE_DEVICES, with NO --tensor-split (llama's
        memory fitter places layers; a pinned split disables it).
        *cuda_devices* overrides the pin for this launch only ("1", "0,1");
        "" ignores the pin and auto-assigns, None keeps it.

        *task* selects a task mode from the profile's `tasks:` section —
        its raw llama.cpp flags merge on top of the base params. Profiles
        with a tasks: section REQUIRE a task (ValueError otherwise); a task
        on a profile without one is also a ValueError (symmetric contract).
        """
        with op_lock(self.pid_file.parent):
            return self._launch_locked(profile_name, model, extra_params, dflash2, background, task, cuda_devices)

    def _resolve(self, profile_name, model, extra_params, dflash2, task, cuda_devices) -> ModelProfile:
        """The effective profile for a launch request. ValueError if it makes no sense."""
        # Build profile
        if profile_name:
            profile = self.load_profile(profile_name)
        elif model:
            profile = ModelProfile(
                name="inline",
                model=model,
                params=extra_params or {},
            )
        else:
            raise ValueError("Either profile_name or model must be specified")

        apply_cuda_override(profile, cuda_devices)

        # Task mode: resolve + merge the task's raw flags on top of base
        # params. Raises ValueError on unknown/missing task (→ HTTP 400).
        profile.params = profile.task_params(task)

        # Apply extra params (explicit overrides win over the task map)
        if extra_params:
            profile.params.update(extra_params)

        # DFlash2 addon — enable when requested via API/CLI or saved on the profile
        if dflash2:
            profile.dflash2 = True

        if self.slot != "main":
            if profile.engine == "strata":
                raise ValueError("Strata profiles only run as the main model: their port is set in the Strata config")
            profile.port = None  # a port saved on the profile belongs to the main slot
        return profile

    @staticmethod
    def _require_engine(cmd: list[str]) -> None:
        """The engine is started through systemd-run, which would hide a missing file."""
        if not (shutil.which(cmd[0]) or Path(cmd[0]).is_file()):
            raise FileNotFoundError(f"Engine not found: {cmd[0]}")

    def _launch_locked(self, profile_name, model, extra_params, dflash2, background, task, cuda_devices):
        # Adopt an out-of-band server first — otherwise we'd report "not
        # running" and double-launch on top of the port it already holds.
        self._adopt_external_if_present()
        if self.is_running():
            pid = self._read_pid()
            print(f"llama serve is already running (PID: {pid})")
            return None

        profile = self._resolve(profile_name, model, extra_params, dflash2, task, cuda_devices)
        task = task or (profile.default_task if profile.tasks else None)
        # Kept with the running model, so it can be brought back exactly like this.
        request = {"profile_name": profile_name, "model": model, "extra_params": extra_params,
                   "dflash2": dflash2, "task": task, "cuda_devices": cuda_devices}

        # --- Strata engine branch -------------------------------------------------
        # Everything below is llama.cpp launch strategy: VRAM estimation from HF GGUFs,
        # CUDA device auto-assignment, KV-offload policy — none of it applies to Strata,
        # which manages its own GPU/RAM layout (experts across cards) and serves the same
        # OpenAI API. Hand off to setup's run script; reuse Popen/PID/state via _spawn.
        if profile.engine == "strata":
            self._check_room(profile)
            cmd, env = profile.to_command(self.llama_bin, self.host, self.port, self.dflash2_bin)
            if not background:
                os.execvpe(cmd[0], cmd, env)
                return None  # not reached
            return self._spawn(profile, task, cmd, env, request)

        # Auto GPU assignment based on model VRAM estimate.
        # If the profile explicitly sets cuda_devices, respect it — the user
        # knows which card(s) they want.  Only auto-assign when unset.
        vram_gb, measured = self.vram_needed(profile)

        if profile.cuda_devices:
            cuda_list = profile.cuda_devices
            if len(cuda_list) < 2:
                profile.params.pop("--tensor-split", None)
        else:
            cuda_list, _split = auto_assign_gpu(vram_gb)
            profile.cuda_devices = cuda_list
            # Never auto-pin --tensor-split: a user-set split makes llama's
            # memory fitter abort ("tensor_split already set by user") and OOM
            # under VRAM pressure. Dual GPU comes from CUDA_VISIBLE_DEVICES; the
            # fitter balances layers itself. Single-card: drop any stale split.
            if len(cuda_list) < 2:
                profile.params.pop("--tensor-split", None)

        self._check_room(profile)

        # KV cache goes on the GPU unless the profile says --no-kv-offload.
        profile.kv_offload = _explicit_kv_offload(profile.params)
        if profile.kv_offload is None:
            profile.kv_offload = True

        if vram_gb > 0:
            print(f"  Estimated VRAM: {vram_gb:.1f} GB → GPU{'s' if len(cuda_list) > 1 else ''}: {','.join(cuda_list)}")
        print(f"  KV cache: {'GPU' if profile.kv_offload else 'RAM'}")

        if profile.dflash2 and find_dflash_addon(profile.model):
            print("  DFlash2 spec-draft addon: enabled")
        elif profile.dflash2:
            print("  DFlash2 requested but no draft repo registered for this model — launching without spec flags.")

        # Build command
        cmd, env = profile.to_command(
            self.llama_bin, self.host, self.port, self.dflash2_bin
        )

        if not background:
            # Foreground — run directly
            if not self._port_is_free():
                raise PortBusyError(
                    f"port {self.port} is already held by a live process — "
                    "refusing to stack a second server onto it")
            os.execvpe(cmd[0], cmd, env)
            return None  # not reached

        # Background — spawn and write PID
        return self._spawn(profile, task, cmd, env, request, 0 if measured else vram_gb - GPU_OVERHEAD_GB)

    def _scope_prefix(self) -> list[str]:
        """Run the model in its own systemd scope instead of the dashboard's service.

        Inside the service, restarting the dashboard kills the model, and when
        systemd-oomd picks the model it takes the dashboard with it. With
        --scope systemd-run execs the command, so the PID stays the engine's.
        [] when there is no user systemd: launch plainly.
        """
        runtime = os.environ.get("XDG_RUNTIME_DIR")
        if not runtime or not (Path(runtime) / "bus").exists() or not shutil.which("systemd-run"):
            return []
        return ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                "--property=TimeoutStopSec=5",  # then SIGKILL; see _end_scope
                f"--unit=model-{self.slot}-{time.time_ns()}", "--"]

    @staticmethod
    def _end_scope(state: dict) -> None:
        """Wait until every process of a finished model is gone, helpers included.

        They hold GPU memory for a moment longer, and the next model decides how
        much to put on the GPU from what is free when it starts. Stopping the
        scope ends stragglers and returns when it is empty; already gone is fine.
        """
        if state.get("unit"):
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(["systemctl", "--user", "stop", state["unit"]], timeout=30,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _spawn(self, profile: "ModelProfile", task: Optional[str], cmd: list[str], env: dict[str, str],
               request: Optional[dict] = None, vram_floor_gb: float = 0):
        """Spawn the launch command in its own session (killpg-safe stop) and record PID + state snapshot."""
        # Last gate before the port is touched: adoption already ran in
        # launch(), so a bound port here means the holder is invisible to us
        # (exotic cmdline, stop that raced). Never double-load — refuse loudly.
        if not self._port_is_free():
            raise PortBusyError(
                f"port {self.port} is still bound by a live process — "
                "refusing to launch a second server onto it")
        self._require_engine(cmd)
        scope = self._scope_prefix()
        with open_launch_log(self.log_file, self.log_dir, profile.name) as log_f:
            proc = subprocess.Popen(
                scope + cmd,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,  # detach from parent
            )

        self._proc = proc  # for its exit code
        self._failure_file.unlink(missing_ok=True)
        self._write_state({
            "pid": proc.pid,
            "start_ticks": _start_ticks(proc.pid),
            "boot_id": _boot_id(),
            "unit": next((a.split("=", 1)[1] + ".scope" for a in scope if a.startswith("--unit=")), None),
            "engine_bin": cmd[0],
            "memory_key": self._memory_key(profile),
            "vram_floor_gb": vram_floor_gb,  # weights + KV; 0 = memory use already known
            "request": request,
            "profile": profile.name,
            "task": task,
            "model": profile.model,
            "engine": getattr(profile, "engine", "llama"),  # stop()/status() branch on this; absent in old states == llama
            "cuda_devices": profile.cuda_devices or [],
            "params": {str(k): v for k, v in profile.params.items()},
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        self._write_pid(proc.pid)
        print(f"{getattr(profile, 'engine', 'llama')} server launched (PID: {proc.pid})")
        print(f"  Model: {profile.model}")
        print(f"  Host:  {self.host}")
        print(f"  Port:  {self.port}")
        if task:
            print(f"  Task:  {task}")
        if profile.cuda_devices:
            print(f"  CUDA:  {','.join(profile.cuda_devices)}")
        print(f"  Log:   {self.log_file}")
        return proc

    # -- launch-log readback (model logs / /api/logs) --------------------------

    _LOG_TAIL_WINDOW = 262_144  # bytes scanned from the end; logs can be MBs

    def tail_log(self, lines: int = 60) -> dict:
        """Tail the CURRENT launch log (the live serve's stdout/stderr)."""
        log_file = Path(self.log_file)
        path = str(log_file)
        try:
            size = log_file.stat().st_size
            with open(log_file, "rb") as f:
                if size > self._LOG_TAIL_WINDOW:
                    f.seek(size - self._LOG_TAIL_WINDOW)
                data = f.read()
        except OSError:
            return {"path": path, "exists": False, "lines": []}
        return {"path": path, "exists": True,
                "lines": data.decode("utf-8", "replace").splitlines()[-lines:]}

    def list_log_history(self) -> list[dict]:
        """Rotated per-launch logs, newest first."""
        out = []
        try:
            files = list(Path(self.log_dir).glob("launch-*.log"))
        except OSError:
            return out
        for f in files:
            try:
                st = f.stat()
            except OSError:
                continue
            out.append({"name": f.name, "size": st.st_size,
                        "modified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime))})
        return sorted(out, key=lambda e: e["name"], reverse=True)

    def tail_log_history(self, name: str, lines: int = 200) -> dict:
        """Tail one rotated log by name (no path separators allowed)."""
        if name != Path(name).name:
            raise ValueError("invalid log name")
        f = Path(self.log_dir) / name
        try:
            size = f.stat().st_size
            with open(f, "rb") as fh:
                if size > self._LOG_TAIL_WINDOW:
                    fh.seek(size - self._LOG_TAIL_WINDOW)
                data = fh.read()
        except FileNotFoundError:
            raise
        except OSError:
            raise FileNotFoundError(name)
        return {"name": name, "size": size,
                "lines": data.decode("utf-8", "replace").splitlines()[-lines:]}

    def stop(self, force: bool = False) -> bool:
        """Stop the running serve and guarantee the port goes quiet.

        Double-load incident (2026-11-22): `model switch` POSTed /api/stop,
        stop() saw a missing PID file, reported "nothing running", and the
        switch launched a second server onto the port the still-live first
        server held. stop() is now a real quiesce:

        1. adopt an out-of-band server first — stop must kill whatever holds
           our port, not only what our PID file happens to name;
        2. wait for the process to actually die (SIGTERM grace → SIGKILL →
           reap-wait), instead of returning the instant a signal was sent;
        3. sweep surviving serve processes on the port (strata's native
           engine / vision children, or a previously double-loaded instance);
        4. return only once the port can be bound again.

        Returns:
            True if a process was stopped, False if nothing was running.
        """
        with op_lock(self.pid_file.parent):
            stopped = self._stop_locked(force)
            self._failure_file.unlink(missing_ok=True)  # also drops a pending bring-back
            return stopped

    def _stop_locked(self, force: bool) -> bool:
        self._adopt_external_if_present()

        pid = self._read_pid()
        if pid is None or not self.is_running():
            if pid is not None:
                print(f"Process {pid} not running. Cleaning up PID file.")
            else:
                print("No running instance found (PID file missing).")
            # A dead/absent PID file does NOT prove the port is free: a live
            # serve whose PID file was lost (or an adoption that couldn't
            # name its model) is exactly the double-load setup. Sweep it here
            # so a switch's stop() takes it down before the next launch.
            stray = self._find_external_llama_server()
            if stray is None:
                self._clear_pid()
                self._clear_state()
                return False
            print(f"  Sweeping live serve not in PID file (PID: {stray})")
            pid = stray

        # Read the engine BEFORE clearing state: strata launches a run script whose
        # python-serve child only dies with us if we signal the whole process group
        # (launch spawns with start_new_session=True → pid is the group leader).
        engine = (self._read_state() or {}).get("engine") or "llama"

        def _kill(sig, target_pid):
            """Signal strata's process GROUP; fall back to a plain per-pid kill."""
            if engine == "strata":
                try:
                    os.killpg(os.getpgid(target_pid), sig)
                    return
                except (ProcessLookupError, PermissionError):
                    pass  # group gone / not ours — fall through to the direct kill
            try:
                os.kill(target_pid, sig)
            except ProcessLookupError:
                pass

        if force:
            _kill(signal.SIGKILL, pid)
            print(f"Sent SIGKILL to PID {pid}")
            if not self._wait_pid_gone(pid, STOP_KILL_WAIT_S):
                print(f"  warning: PID {pid} still alive {STOP_KILL_WAIT_S}s after SIGKILL")
        else:
            _kill(signal.SIGTERM, pid)
            print(f"Sent SIGTERM to PID {pid}")
            if not self._wait_pid_gone(pid, STOP_GRACE_S):
                # Still running — force kill, then WAIT for the kill to land.
                _kill(signal.SIGKILL, pid)
                print(f"Process {pid} did not exit, sent SIGKILL")
                if not self._wait_pid_gone(pid, STOP_KILL_WAIT_S):
                    print(f"  warning: PID {pid} still alive {STOP_KILL_WAIT_S}s after SIGKILL")

        # Surviving serve processes on our port: group children that escaped
        # the signal, engine helpers, or a second instance from an earlier
        # double-launch. Kill each whole group; cap the loop so a process we
        # can't reap can't wedge stop() forever.
        sweep_deadline = time.monotonic() + STRAY_SWEEP_S
        while True:
            stray = self._find_external_llama_server()
            if stray is None:
                break
            print(f"  Sweeping surviving serve process (PID: {stray})")
            try:
                os.killpg(os.getpgid(stray), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    os.kill(stray, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if not self._wait_pid_gone(stray, 2.0) or time.monotonic() >= sweep_deadline:
                break

        self._end_scope(self._read_state() or {})

        # Quiescence contract: only call it stopped when the launch port is
        # actually free — a switch's next launch depends on this.
        if not self._wait_port_free(PORT_FREE_WAIT_S):
            print(f"  warning: port {self.port} still bound after stop; "
                  "launch() will refuse until it frees")

        self._clear_pid()
        self._clear_state()
        print("Stopped.")
        return True

    def switch(
        self,
        profile_name: Optional[str] = None,
        model: Optional[str] = None,
        extra_params: Optional[dict[str, Any]] = None,
        dflash2: bool = False,
        task: Optional[str] = None,
        cuda_devices: "str | list[str] | None" = None,
    ) -> tuple[bool, Optional[subprocess.Popen]]:
        """Atomically stop whatever holds the port, then launch the target.

        Same stop-first guarantee as restart(), for a DIFFERENT profile. The
        profile/task pair is validated BEFORE the running server is touched,
        so a bad task never leaves the port down. stop() has the quiesce
        contract, and launch() re-checks the port, so a switch can never end
        up with two models loading onto the same slot.

        Returns (stopped_previous, proc).
        """
        with op_lock(self.pid_file.parent):
            # Everything that can be wrong with the target is checked while the
            # running model is still up.
            target = self._resolve(profile_name, model, extra_params, dflash2, task, cuda_devices)
            self._require_engine(target.to_command(self.llama_bin, self.host, self.port, self.dflash2_bin)[0])
            self._check_room(target, reclaim=self.gpu_memory())
            # If the new model fails, go back to the last one that worked.
            old = self._read_state() or {}
            fallback = old.get("fallback")
            if old.get("request") and (old.get("healthy_at") or (self.is_running() and self._check_port_responds())):
                fallback = old["request"]
            stopped = self.stop()
            try:
                proc = self.launch(
                    profile_name=profile_name,
                    model=model,
                    extra_params=extra_params,
                    dflash2=dflash2,
                    task=task,
                    cuda_devices=cuda_devices,
                )
            except Exception:
                if fallback and self._config.get("auto_recover", True):
                    self.launch(**fallback)
                raise
            if fallback and self._read_state():
                self._write_state({**self._read_state(), "fallback": fallback})
            return stopped, proc

    def restart(
        self,
        profile_name: Optional[str] = None,
        model: Optional[str] = None,
        extra_params: Optional[dict[str, Any]] = None,
        task: Optional[str] = None,
    ) -> Optional[subprocess.Popen]:
        """Restart the running instance.

        With no profile/model given, relaunches what is running now (profile,
        task and GPUs from the launch snapshot). The profile/task pair is validated
        BEFORE the old server is killed, so a bad task never leaves the port
        down (every shipped profile declares tasks and requires one).
        """
        cuda_devices = None
        if not profile_name and not model:
            state = self._read_state() or {}
            if state.get("engine") != "strata":
                cuda_devices = state.get("cuda_devices") or None
            prev = state.get("profile")
            if prev and prev not in ("external", "inline"):
                profile_name = prev
                task = task or state.get("task")
            elif state.get("model"):
                model = state["model"]
            else:
                raise ValueError("Nothing to restart: no profile/model given and no launch snapshot")
        if profile_name:
            self.load_profile(profile_name).task_params(task)  # raises ValueError early
        self.stop(force=True)
        time.sleep(1)
        return self.launch(
            profile_name=profile_name,
            model=model,
            extra_params=extra_params,
            task=task,
            cuda_devices=cuda_devices,
        )

    # -- Shell script generation ------------------------------------------------

    def generate_shell_script(
        self,
        profile_name: str,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Generate a per-model launch script from a profile.

        Each model gets one canonical script (its fixed launch recipe), so the
        same model always comes up the same way. Binary routing is applied:
        DFlash2 profiles render against the standalone DFlash2 build binary.

        Args:
            profile_name: Profile to generate from
            output_path: Where to write the script (defaults to scripts/<name>.sh)

        Returns:
            Path to the generated script
        """
        profile = self.load_profile(profile_name)
        script = profile.to_shell_script(
            self.llama_bin, self.host, self.port, self.dflash2_bin
        )

        if output_path is None:
            scripts_dir = PROJECT_ROOT / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            output_path = scripts_dir / f"{profile_name}.sh"

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(script)
        output_path.chmod(0o755)
        print(f"Generated script: {output_path}")
        return output_path

    # -- Model download --------------------------------------------------------

    @property
    def cache_dir(self) -> str:
        """HF cache root directory (from config or default)."""
        return self._config.get("hf_cache_dir", str(Path.home() / ".cache" / "huggingface"))

    @property
    def auto_download(self) -> bool:
        """Whether the server should pre-fetch uncached models on startup."""
        return self._config.get("auto_download", True)

    def is_model_cached(self, model_ref: str) -> bool:
        """Check if *model_ref* is already downloaded to the HF cache (no network)."""
        return is_model_cached(model_ref, Path(self.cache_dir))

    def download_model(
        self,
        model_ref: str,
        on_progress: Optional[Callable[[int, int, str, int, int], None]] = None,
    ) -> list[str]:
        """Download a model's GGUF file(s) to the HF cache.

        ``on_progress(downloaded_bytes, total_bytes, filename, file_num, total_files)``
        is called as chunks arrive. After the call completes the model is
        ready for instant launch — llama.cpp will find the cached file(s).
        """
        return download_model(model_ref, on_progress, Path(self.cache_dir))

    # -- Config helpers --------------------------------------------------------

    def update_global_config(self, **kwargs: Any) -> None:
        """Update global config settings."""
        self._config.update(kwargs)
        self._save_global_config(self._config)
        print("Config updated.")
