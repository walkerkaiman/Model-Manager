"""Tests for the DFlash2 spec-draft launch recipe.

Verifies that when a profile enables DFlash2 and a draft addon is registered
for its model, to_command() injects the registry's spec defaults (n-max,
-ngld, --spec-draft-device, --spec-type, --spec-draft-hf) and the registry's
launch env (GGML_CUDA_ENABLE_FLASH_ATTENTION), and that explicit profile
params win over the registry defaults.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    """Point the addon registry at a temp config dir."""
    addons = tmp_path / "dflash2_addons.yaml"
    addons.write_text(
        """
addons:
  - match: "Qwen3.8-27B"
    draft_repo: "incoai/Qwen3.8-27B-DFlash2-GGUF"
    draft_quant: "Q4_K_M"
spec_defaults:
  --spec-type: "draft-dflash"
  --spec-draft-n-max: "4"
  -ngld: "99"
  --spec-draft-device: "CUDA1"
spec_env:
  GGML_CUDA_ENABLE_FLASH_ATTENTION: "1"
"""
    )
    monkeypatch.setattr(mm, "CONFIG_DIR", tmp_path)
    return tmp_path


def _profile(**kw):
    base = dict(
        name="test",
        model="bartowski/Qwen3.8-27B-GGUF:Q5_K_L",
        dflash2=True,
        cuda_devices=["0", "1"],
        params={},
    )
    base.update(kw)  # type: ignore[arg-type]
    return mm.ModelProfile(**base)  # type: ignore[arg-type]


def test_spec_defaults_injected(cfg):
    p = _profile()
    cmd, env = p.to_command("llama", "127.0.0.1", 8080, "dflash-bin")
    s = " ".join(cmd)
    # runs under the DFlash2 binary, no 'serve'
    assert cmd[0] == "dflash-bin"
    assert "serve" not in cmd
    for frag in (
        "--spec-type draft-dflash",
        "--spec-draft-n-max 4",
        "-ngld 99",
        "--spec-draft-device CUDA1",
        "--spec-draft-hf incoai/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M",
    ):
        assert frag in s, f"missing {frag} in: {s}"


def test_spec_env_injected(cfg):
    p = _profile()
    _, env = p.to_command("llama", "127.0.0.1", 8080, "dflash-bin")
    assert env["GGML_CUDA_ENABLE_FLASH_ATTENTION"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_no_dflash_no_env(cfg):
    p = _profile(dflash2=False)
    _, env = p.to_command("llama", "127.0.0.1", 8080, "dflash-bin")
    assert "GGML_CUDA_ENABLE_FLASH_ATTENTION" not in env
    s = " ".join(p.to_command("llama", "127.0.0.1", 8080, "dflash-bin")[0])
    assert "spec-draft-n-max" not in s


def test_explicit_params_win_over_defaults(cfg):
    p = _profile(params={"--spec-draft-n-max": "7", "-ngld": "50"})
    cmd, _ = p.to_command("llama", "127.0.0.1", 8080, "dflash-bin")
    s = " ".join(cmd)
    # explicit n-max 7 must be present; default 4 must NOT be injected
    assert "--spec-draft-n-max 7" in s
    assert "--spec-draft-n-max 4" not in s
    assert "-ngld 50" in s
    assert "-ngld 99" not in s
    # non-overridden defaults still injected
    assert "--spec-draft-device CUDA1" in s


def test_no_registered_addon_no_injection(cfg):
    # model with no matching addon → no spec flags, no env
    p = _profile(model="other/Org-27B-GGUF:Q5_K_L")
    cmd, env = p.to_command("llama", "127.0.0.1", 8080, "dflash-bin")
    # falls back to system llama 'serve' (no dflash binary)
    assert cmd[0] == "llama"
    assert cmd[1] == "serve"
    s = " ".join(cmd)
    assert "spec-draft-n-max" not in s
    assert "GGML_CUDA_ENABLE_FLASH_ATTENTION" not in env


def test_registry_loader_returns_env(cfg):
    reg = mm.load_dflash_addons()
    assert reg["spec_env"]["GGML_CUDA_ENABLE_FLASH_ATTENTION"] == "1"
    assert reg["spec_defaults"]["--spec-draft-n-max"] == "4"
    assert mm.dflash_spec_env()["GGML_CUDA_ENABLE_FLASH_ATTENTION"] == "1"
