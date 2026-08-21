"""Tests for KV cache offload strategy.

Dual-GPU models should allow KV spill to RAM (--kv-offload) so llama.cpp
keeps KV on GPU when there's room and spills when there isn't, rather than
OOMing with --no-kv-offload.  An explicit --no-kv-offload in the profile
params still wins.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm


def test_dual_gpu_allows_kv_spill(monkeypatch, tmp_path):
    """Dual-GPU launch must emit --kv-offload (GPU-first, spill when needed)."""
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0", "1"], "1,1"))
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: 36.0)
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)

    captured = []
    orig_to_command = mm.ModelProfile.to_command

    def fake_to_command(self, llama_bin, host, port, dflash2_bin=None):
        cmd, env = orig_to_command(self, llama_bin, host, port, dflash2_bin)
        captured.append(list(cmd))
        return cmd, env

    monkeypatch.setattr(mm.ModelProfile, "to_command", fake_to_command)

    class FakeProc:
        pid = 99999
    monkeypatch.setattr(mm.subprocess, "Popen", lambda *a, **kw: FakeProc())

    real_open = open
    log_path = str(tmp_path / "fake.log")
    def fake_open(path, *a, **kw):
        if "llama-server.log" in str(path):
            return real_open(log_path, "w", encoding="utf-8")
        return real_open(path, *a, **kw)
    monkeypatch.setattr("builtins.open", fake_open)

    mm_obj = mm.ModelManager()
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="test-dual",
        model="bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
        cuda_devices=None,  # let auto-assign pick dual
        params={"--ctx-size": "65536", "--flash-attn": "on"},
    ))

    mm_obj.launch(profile_name="test-dual")

    assert len(captured) == 1
    cmd = captured[0]
    assert "--kv-offload" in cmd, "Dual-GPU must emit --kv-offload (GPU-first, spill when needed)"
    assert "--no-kv-offload" not in cmd, "Dual-GPU must NOT emit --no-kv-offload (would OOM)"


def test_explicit_no_kv_offload_wins(monkeypatch, tmp_path):
    """If profile explicitly sets --no-kv-offload, launch must respect it."""
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0", "1"], "1,1"))
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: 36.0)
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)

    captured = []
    orig_to_command = mm.ModelProfile.to_command

    def fake_to_command(self, llama_bin, host, port, dflash2_bin=None):
        cmd, env = orig_to_command(self, llama_bin, host, port, dflash2_bin)
        captured.append(list(cmd))
        return cmd, env

    monkeypatch.setattr(mm.ModelProfile, "to_command", fake_to_command)

    class FakeProc:
        pid = 99999
    monkeypatch.setattr(mm.subprocess, "Popen", lambda *a, **kw: FakeProc())

    real_open = open
    log_path = str(tmp_path / "fake.log")
    def fake_open(path, *a, **kw):
        if "llama-server.log" in str(path):
            return real_open(log_path, "w", encoding="utf-8")
        return real_open(path, *a, **kw)
    monkeypatch.setattr("builtins.open", fake_open)

    mm_obj = mm.ModelManager()
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="test-pinned",
        model="bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
        cuda_devices=["0", "1"],
        params={"--ctx-size": "65536", "--flash-attn": "on", "--no-kv-offload": "on"},
    ))

    mm_obj.launch(profile_name="test-pinned")

    assert len(captured) == 1
    cmd = captured[0]
    assert "--no-kv-offload" in cmd, "Explicit --no-kv-offload must be respected"
    assert "--kv-offload" not in cmd, "Must not emit --kv-offload when --no-kv-offload is explicit"


def test_single_gpu_allows_kv_spill(monkeypatch, tmp_path):
    """Single-GPU launch must emit --kv-offload (spill to RAM)."""
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0"], None))
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: 11.0)
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)

    captured = []
    orig_to_command = mm.ModelProfile.to_command

    def fake_to_command(self, llama_bin, host, port, dflash2_bin=None):
        cmd, env = orig_to_command(self, llama_bin, host, port, dflash2_bin)
        captured.append(list(cmd))
        return cmd, env

    monkeypatch.setattr(mm.ModelProfile, "to_command", fake_to_command)

    class FakeProc:
        pid = 99999
    monkeypatch.setattr(mm.subprocess, "Popen", lambda *a, **kw: FakeProc())

    real_open = open
    log_path = str(tmp_path / "fake.log")
    def fake_open(path, *a, **kw):
        if "llama-server.log" in str(path):
            return real_open(log_path, "w", encoding="utf-8")
        return real_open(path, *a, **kw)
    monkeypatch.setattr("builtins.open", fake_open)

    mm_obj = mm.ModelManager()
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="test-single",
        model="Qwen/Qwen2.5-7B-Instruct-GGUF:Q5_K_M",
        cuda_devices=None,
        params={"--ctx-size": "65536", "--flash-attn": "on"},
    ))

    mm_obj.launch(profile_name="test-single")

    assert len(captured) == 1
    cmd = captured[0]
    assert "--kv-offload" in cmd, "Single-GPU must emit --kv-offload"
    assert "--no-kv-offload" not in cmd, "Single-GPU must NOT emit --no-kv-offload"
