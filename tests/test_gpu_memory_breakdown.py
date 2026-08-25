"""Tests for query_gpu_memory_breakdown().

The dashboard's per-card stacked bar needs a split of what physically holds
each GPU's VRAM: memory held by llama-server processes (weights + KV) vs.
everything else on that card (desktop, browser, other apps). That split comes
from nvidia-smi's compute-apps table joined to cards by UUID, with the process
kind decided from /proc/<pid>/cmdline.

These tests feed a fake compute-apps CSV through monkeypatched subprocess and
use REAL child processes for the PIDs so the /proc cmdline classification is
exercised against actual kernel state (the crux of the feature).
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm


def _spawn(argv0: str) -> subprocess.Popen:
    """Spawn a long-lived python process whose /proc cmdline argv[0] is argv0."""
    import tempfile
    sleep_path = os.path.join(tempfile.gettempdir(), f"_fake_breakdown_{os.getpid()}_{argv0}.py")
    with open(sleep_path, "w") as f:
        f.write("import time\ntime.sleep(3600)\n")
    proc = subprocess.Popen(
        [argv0, sleep_path],
        executable=sys.executable,          # argv[0] becomes the passed name
        start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            with open(f"/proc/{proc.pid}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            if args and argv0 == os.path.basename(args[0]):
                return proc
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"fake process never presented argv0={argv0}")


def _kill(proc):
    try:
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        pass


# -- breakdown core ------------------------------------------------------------

def test_splits_llama_vs_other_by_card(monkeypatch):
    llama = _spawn("llama-server")          # classified as model memory
    other = _spawn("nautilus-desktop")      # classified as system/other memory
    try:
        # Two compute-apps on the SAME card (UUID-A, card 0). MiB values.
        gpu_csv = "0,UUID-A\n1,UUID-B"
        apps_csv = f"UUID-A,{llama.pid},20480\nUUID-A,{other.pid},512"

        calls = iter([gpu_csv.encode(), apps_csv.encode()])
        monkeypatch.setattr(
            mm.subprocess, "check_output", lambda *a, **k: next(calls)
        )
        out = mm.query_gpu_memory_breakdown()
    finally:
        _kill(llama); _kill(other)

    assert "0" in out, f"expected card 0 in breakdown, got {out}"
    c0 = out["0"]
    # 20480 MiB llama → model_gb == 20.0 ; 512 MiB other → system_gb == 0.5
    assert c0["model_gb"] == pytest.approx(20.0, abs=1e-6)
    assert c0["system_gb"] == pytest.approx(0.5, abs=1e-6)


def test_multi_card_app_isolation(monkeypatch):
    llama = _spawn("llama-server")
    other = _spawn("gnome-shell")           # also non-llama (desktop)
    try:
        gpu_csv = "0,UUID-A\n1,UUID-B"
        # llama on card 0 only; a desktop process on card 1 only.
        apps_csv = f"UUID-A,{llama.pid},32768\nUUID-B,{other.pid},1024"
        calls = iter([gpu_csv.encode(), apps_csv.encode()])
        monkeypatch.setattr(mm.subprocess, "check_output", lambda *a, **k: next(calls))
        out = mm.query_gpu_memory_breakdown()
    finally:
        _kill(llama); _kill(other)

    assert out["0"]["model_gb"] == pytest.approx(32.0, abs=1e-6)
    assert out["0"].get("system_gb", 0.0) == pytest.approx(0.0, abs=1e-6)
    assert out["1"]["system_gb"] == pytest.approx(1.0, abs=1e-6)
    assert out["1"].get("model_gb", 0.0) == pytest.approx(0.0, abs=1e-6)


def test_unknown_uuid_is_skipped(monkeypatch):
    llama = _spawn("llama-server")
    try:
        gpu_csv = "0,UUID-A"                # card table knows only UUID-A
        apps_csv = f"UUID-ZZ,{llama.pid},999\nUUID-A,{llama.pid},4096"
        calls = iter([gpu_csv.encode(), apps_csv.encode()])
        monkeypatch.setattr(mm.subprocess, "check_output", lambda *a, **k: next(calls))
        out = mm.query_gpu_memory_breakdown()
    finally:
        _kill(llama)

    # Only the line whose UUID maps to a real card is counted.
    assert out["0"]["model_gb"] == pytest.approx(4.0, abs=1e-6)


def test_degrades_to_empty_when_nvidia_smi_fails(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi not found")
    monkeypatch.setattr(mm.subprocess, "check_output", boom)
    assert mm.query_gpu_memory_breakdown() == {}
