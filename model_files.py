"""Model files on disk: which GGUFs a model ref means, and what they need in memory.

Shared by the download, "Cached" and VRAM-estimate paths so all three agree on
which files `org/repo:QUANT` refers to.
"""
from __future__ import annotations

import functools
import os
import re
import struct
from pathlib import Path
from typing import Any, Optional

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

# Bytes per element for the KV cache types llama.cpp accepts (block overhead included).
_KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32,
             "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32}
_UBATCH = 512  # llama.cpp default; sliding-window layers keep window + one ubatch
GIB = 1024 ** 3


# -- picking files -------------------------------------------------------------

def select_gguf(names: list[str], filename: Optional[str] = None, tag: Optional[str] = None) -> list[str]:
    """The file set (all shards) a ref means, out of a repo's file names.

    A quant tag must match a whole name part ("Q4_K_M" is not "IQ4_K_M"). When
    several builds match, the first by name wins, as in llama.cpp. [] = no match.
    """
    weights = sorted(n for n in names if n.endswith(".gguf") and "mmproj" not in n.lower())
    base = lambda n: _SHARD_RE.sub("", n)  # noqa: E731
    if filename:
        if not _SHARD_RE.search(filename):
            return [n for n in weights if n == filename]
        return [n for n in weights if _SHARD_RE.search(n) and base(n) == base(filename)]
    if tag:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tag)}(?=[-./]|$)", re.IGNORECASE)
        weights = [n for n in weights if pat.search(n)]
    return [n for n in weights if base(n) == base(weights[0])]


def _complete(names: list[str]) -> bool:
    m = _SHARD_RE.search(names[0]) if names else None
    return bool(names) and (m is None or len(names) == int(m.group(2)))


def snapshots(repo_id: str, hub: Path) -> list[Path]:
    """Cached revisions of a repo: the current one first, then newest."""
    root = hub / f"models--{repo_id.replace('/', '--')}"
    try:
        revs = sorted((d for d in (root / "snapshots").iterdir() if d.is_dir()),
                      key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return []
    try:
        current = (root / "refs" / "main").read_text().strip()
    except OSError:
        current = ""
    return sorted(revs, key=lambda d: d.name != current)


def cached_files(repo_id: str, hub: Path, filename: Optional[str] = None,
                 tag: Optional[str] = None) -> list[Path]:
    """Complete local file set for a ref, or [] if any part is missing."""
    for snap in snapshots(repo_id, hub):
        # exists() also drops links whose blob was deleted
        names = [str(p.relative_to(snap)) for p in snap.rglob("*.gguf") if p.exists()]
        if filename is None and tag is None:  # bare repo: any build counts, biggest first
            names.sort(key=lambda n: -(snap / n).stat().st_size)
            pick = next((n for n in names if "mmproj" not in n.lower()), None)
            files = select_gguf(names, filename=pick) if pick else []
        else:
            files = select_gguf(names, filename, tag)
        if _complete(files):
            return [snap / n for n in files]
    return []


# -- reading GGUF headers ------------------------------------------------------

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


@functools.lru_cache(maxsize=64)
def _read_header(path: str, size: int, mtime_ns: int) -> tuple[dict[str, Any], dict[str, int]]:
    """(metadata, {tensor name: bytes}). Token tables are skipped, not kept."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def string():
            return f.read(rd("Q")[0]).decode("utf-8", "replace")

        def value(t):
            if t in _SCALAR:
                return rd(_SCALAR[t])[0]
            if t == 8:
                return string()
            if t != 9:
                raise ValueError(f"unknown GGUF value type {t}")
            et, n = rd("IQ")
            if et in _SCALAR:
                raw = f.read(n * struct.calcsize("<" + _SCALAR[et]))
                return list(struct.unpack(f"<{n}{_SCALAR[et]}", raw)) if n <= 4096 else None
            for _ in range(n):
                value(et)
            return None

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        rd("I")
        n_tensors, n_kv = rd("QQ")
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = string()
            meta[key] = value(rd("I")[0])
        offsets = []
        for _ in range(n_tensors):
            name = string()
            rd(f"{rd('I')[0]}Q")
            offsets.append((rd("IQ")[1], name))
        align = int(meta.get("general.alignment") or 32)
        data = size - (f.tell() + align - 1) // align * align
    offsets.sort()
    ends = [o for o, _ in offsets[1:]] + [data]
    return meta, {name: end - start for (start, name), end in zip(offsets, ends)}


def read_header(path: Path) -> Optional[tuple[dict[str, Any], dict[str, int]]]:
    """Cached GGUF header, or None when the file can't be parsed."""
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        return _read_header(real, st.st_size, st.st_mtime_ns)
    except (OSError, ValueError, struct.error, MemoryError):
        return None


# -- memory needs --------------------------------------------------------------

def kv_cache_gb(meta: dict[str, Any], ctx_size: int, type_k: str = "f16", type_v: str = "f16") -> Optional[float]:
    """KV cache size from the model's own layer layout, or None if it isn't described."""
    arch = meta.get("general.architecture")
    get = lambda k: meta.get(f"{arch}.{k}")  # noqa: E731
    layers, heads = get("block_count"), get("attention.head_count")
    if not layers or not heads:
        return None
    per_layer = lambda v, i: v[i] if isinstance(v, list) else v  # noqa: E731
    kv_heads = get("attention.head_count_kv")
    kv_heads = heads if kv_heads is None else kv_heads
    head_dim = (get("embedding_length") or 0) // (per_layer(heads, 0) or 1)
    k_dim, v_dim = get("attention.key_length") or head_dim, get("attention.value_length") or head_dim
    window, pattern = get("attention.sliding_window"), get("attention.sliding_window_pattern")
    recurrent = get("attention.recurrent_layers")
    bytes_k, bytes_v = _KV_BYTES.get(str(type_k).lower(), 2.0), _KV_BYTES.get(str(type_v).lower(), 2.0)
    total = 0.0
    try:
        for i in range(int(layers)):
            if isinstance(recurrent, list) and recurrent[i]:
                continue  # state-space layer: small fixed state, no KV
            if isinstance(pattern, list):
                sliding = bool(pattern[i])
            else:  # "every Nth layer is full attention"; window without pattern = all sliding
                sliding = not pattern or (i + 1) % int(pattern) != 0
            tokens = min(ctx_size, int(window) + _UBATCH) if window and sliding else ctx_size
            total += tokens * per_layer(kv_heads, i) * (k_dim * bytes_k + v_dim * bytes_v)
    except (IndexError, TypeError):
        return None
    return total / GIB


def gpu_weights_gb(files: list[Path], cpu_override: Optional[str] = None) -> float:
    """Weight bytes that go to the GPU: file sizes minus tensors `-ot REGEX=CPU` keeps in RAM."""
    patterns = [p.rsplit("=", 1)[0] for p in str(cpu_override or "").split(",")
                if p.rsplit("=", 1)[-1].strip().upper() == "CPU"]
    total = 0
    for path in files:
        total += path.stat().st_size
        header = read_header(path) if patterns else None
        for name, size in (header[1].items() if header else ()):
            if any(re.search(p, name) for p in patterns):
                total -= size
    return total / GIB


def mmproj_gb(files: list[Path]) -> float:
    """Size of the vision file llama.cpp loads alongside *files* (0 if there is none)."""
    for path in files[:1]:
        snap = next((p for p in path.parents if p.parent.name == "snapshots"), None)
        for extra in sorted(snap.rglob("*mmproj*.gguf")) if snap else ():
            if extra.exists():
                return extra.stat().st_size / GIB
    return 0.0
