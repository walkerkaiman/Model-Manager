"""Tests for ctx-aware VRAM estimation and GPU assignment strategy.

The KV cache grows with context size.  estimate_model_vram() must account
for this so auto_assign_gpu() routes large models at large context to dual
GPU when the KV cache + weights exceed a single card.

Strategy under test:
  - estimate_model_vram() scales with ctx_size (not a flat 4 GB overhead)
  - auto_assign_gpu() sends a 27B model at 65K ctx to dual GPU
  - launch() respects explicit cuda_devices in a profile (no auto-override)
  - KV offload auto-decision: dual GPU → --no-kv-offload (pinned),
    single GPU → --kv-offload (spill to RAM)
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm


# -- ctx-aware VRAM estimate --------------------------------------------------

def test_vram_estimate_scales_with_ctx_size():
    """A 27B Q5 model at 65K ctx must estimate higher than at 8K ctx."""
    model = "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"
    small_ctx = mm.estimate_model_vram(model, ctx_size=8192)
    large_ctx = mm.estimate_model_vram(model, ctx_size=65536)
    assert small_ctx > 0, "estimate must succeed"
    assert large_ctx > small_ctx, "65K ctx must cost more VRAM than 8K"


def test_vram_estimate_27b_65k_exceeds_single_gpu():
    """A 27B model at 65K ctx must exceed 24 GB (single RTX 3090 capacity)."""
    model = "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"
    vram = mm.estimate_model_vram(model, ctx_size=65536)
    assert vram > 24.0, f"27B at 65K ctx should exceed 24 GB, got {vram:.1f}"


def test_vram_estimate_small_model_fits_single_gpu():
    """A 7B Q5 model at 65K ctx should fit on a single 24 GB card."""
    model = "Qwen/Qwen2.5-7B-Instruct-GGUF:Q5_K_M"
    vram = mm.estimate_model_vram(model, ctx_size=65536)
    assert vram <= 24.0, f"7B at 65K ctx should fit in 24 GB, got {vram:.1f}"


# -- auto_assign_gpu with ctx-aware estimate ----------------------------------

def test_auto_assign_27b_65k_goes_dual(monkeypatch):
    """27B at 65K ctx must auto-assign to dual GPU (two cards, tensor-split)."""
    # Simulate two RTX 3090s with ~12 GB free each (model already loaded)
    fake_gpus = [(0, 12.0), (1, 12.0)]
    monkeypatch.setattr(mm, "_query_gpu_vram", lambda: fake_gpus)
    model = "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"
    vram = mm.estimate_model_vram(model, ctx_size=65536)
    cuda_list, tensor_split = mm.auto_assign_gpu(vram)
    assert len(cuda_list) == 2, "27B at 65K must use dual GPU"
    assert tensor_split == "1,1"


def test_auto_assign_7b_65k_goes_single(monkeypatch):
    """7B at 65K ctx should auto-assign to a single GPU."""
    fake_gpus = [(0, 20.0), (1, 20.0)]
    monkeypatch.setattr(mm, "_query_gpu_vram", lambda: fake_gpus)
    model = "Qwen/Qwen2.5-7B-Instruct-GGUF:Q5_K_M"
    vram = mm.estimate_model_vram(model, ctx_size=65536)
    cuda_list, tensor_split = mm.auto_assign_gpu(vram)
    assert len(cuda_list) == 1, "7B at 65K must use single GPU"
    assert tensor_split is None


# -- launch() respects explicit cuda_devices ----------------------------------

def test_launch_respects_explicit_cuda_devices(monkeypatch, tmp_path):
    """When a profile explicitly sets cuda_devices, launch() must not override it."""
    # Patch auto_assign_gpu to return dual (it would do this if the model
    # were large) — launch() should IGNORE this and keep the profile's
    # explicit single-GPU choice.
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["0", "1"], "1,1"))
    monkeypatch.setattr(mm, "estimate_model_vram", lambda m, ctx_size=8192: 5.0)
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)

    # Capture the command built by launch()
    captured = []
    orig_to_command = mm.ModelProfile.to_command

    def fake_to_command(self, llama_bin, host, port, dflash2_bin=None):
        cmd, env = orig_to_command(self, llama_bin, host, port, dflash2_bin)
        captured.append((list(cmd), dict(env), self.cuda_devices, self.kv_offload))
        return cmd, env

    monkeypatch.setattr(mm.ModelProfile, "to_command", fake_to_command)

    # Also patch subprocess.Popen to not actually launch anything
    class FakeProc:
        pid = 99999
    monkeypatch.setattr(mm.subprocess, "Popen", lambda *a, **kw: FakeProc())

    # Patch open only for the log file (not config loading)
    real_open = open
    log_path = str(tmp_path / "fake.log")
    def fake_open(path, *a, **kw):
        if "llama-server.log" in str(path):
            return real_open(log_path, "w", encoding="utf-8")
        return real_open(path, *a, **kw)
    monkeypatch.setattr("builtins.open", fake_open)

    mm_obj = mm.ModelManager()

    # Build a profile that explicitly requests single GPU 0
    monkeypatch.setattr(mm.ModelManager, "load_profile", lambda self, name: mm.ModelProfile(
        name="test-single",
        model="Qwen/Qwen2.5-7B-Instruct-GGUF:Q5_K_M",
        cuda_devices=["0"],
        params={"--ctx-size": "65536", "--flash-attn": "on"},
    ))

    mm_obj.launch(profile_name="test-single")

    assert len(captured) == 1
    _, _, cuda_devices, kv_offload = captured[0]
    # When profile explicitly sets cuda_devices to single GPU, launch must
    # respect it (not override with auto-assign dual).
    assert cuda_devices == ["0"], f"Expected single GPU, got {cuda_devices}"
    assert kv_offload is True or kv_offload is None, "Single GPU should allow KV spill"
