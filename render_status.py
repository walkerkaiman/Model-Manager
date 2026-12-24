"""Shared, read-only render status file helpers.

The dashboard and the rendering services share one JSON file:
``~/.local/state/render-status.json`` by default. Services own their section;
the dashboard owns LLM/ComfyUI/Krea2 polling sections and the global view.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

try:  # POSIX desktop only; still importable elsewhere for tests.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore

DEFAULT_STATUS_PATH = Path.home() / ".local" / "state" / "render-status.json"
EVENT_CAP = 5
MAX_AGE_S = 60.0
READINGS = {"updated_at", "gpu_util_pct", "gpu_mem_used_gb", "free_gi", "used_gi"}
SECTIONS = ("llm", "comfy", "krea2", "mesh", "clip", "spacewalk")


def status_path() -> Path:
    return Path(os.environ.get("RENDER_STATUS_PATH") or DEFAULT_STATUS_PATH)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def event(message: str, **fields: Any) -> dict:
    out = {"at": now_iso(), "message": message}
    out.update(fields)
    return out


def read_status(path: Path | None = None) -> dict:
    p = Path(path or status_path())
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError, OSError):
        return {}


def _without_readings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_readings(v) for k, v in value.items() if k not in READINGS}
    return value


def _write_atomic(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class _lock:
    def __init__(self, path: Path) -> None:
        self.path = Path(str(path) + ".lock")
        self.fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.fh is None:
            return
        if fcntl is not None:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        self.fh.close()
        self.fh = None


def _merge_events(old: list[Any], new: list[Any] | None, replace: bool) -> list[dict]:
    events = list(new or []) if replace else (list(old) + list(new or []))
    out: list[dict] = []
    for ev in events:
        if isinstance(ev, dict):
            out.append(dict(ev))
        else:
            out.append(event(str(ev)))
    return out[-EVENT_CAP:]


def update_sections(
    updates: Mapping[str, Mapping[str, Any]],
    *,
    path: Path | None = None,
    events: Mapping[str, Any] | None = None,
    replace_events: Mapping[str, bool] | None = None,
) -> dict:
    """Merge top-level sections under a file lock and return the saved doc."""
    p = Path(path or status_path())
    with _lock(p):
        data = read_status(p)
        before = _without_readings(data)
        for name, section in updates.items():
            old = data.get(name) if isinstance(data.get(name), dict) else {}
            merged = dict(old)
            merged.update(dict(section))
            evs = _merge_events(
                old.get("events") or [],
                (events or {}).get(name),
                bool((replace_events or {}).get(name)),
            )
            merged["events"] = evs
            data[name] = merged
        data.setdefault("sections", list(SECTIONS))
        data["updated_at"] = now_iso()
        # Live readings change on every poll; only real changes, or a file
        # going stale, are worth a disk write.
        if _without_readings(data) != before or time.time() - p.stat().st_mtime > MAX_AGE_S:
            _write_atomic(data, p)
        return data


def update_section(
    name: str,
    section: Mapping[str, Any],
    *,
    path: Path | None = None,
    events: Iterable[Any] | None = None,
    replace_events: bool = False,
) -> dict:
    return update_sections(
        {name: section},
        path=path,
        events={name: events},
        replace_events={name: replace_events},
    )
