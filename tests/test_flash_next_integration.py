"""Integration for qwen3.8-flash-next: shipped YAML -> real loader -> real command.

No stubs, no network — only pure paths the manager itself runs at launch time:
ModelManager.load_profile() reads config/profiles/qwen3.8-flash-next.yaml from disk;
to_command() renders argv with the binary routing this profile should use
(bin: override → standalone llama-server, NO 'serve' subcommand, and NOT the
system llama binary that lacks the qwen4exp arch).

Real filenames from the repo tree — UD-IQ4_XS shards ship under a subfolder:
  -hf <repo> + -hff "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


PROFILE_NAME = "qwen3.8-flash-next"   # shipped file under config/profiles/ — tests read the REAL one off disk
QWEN4EXP_BIN = "/home/kaiman/Documents/llama.cpp-qwen4exp/llama-server"
REPO_BARE = "unsloth/Qwen3.8-Flash-Next-GGUF"   # root level, no subfolder in this string: -hf must see ONLY this
HFF_SHARD_01 = "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"   # shards 2–3 auto-follow; names verified against the repo tree API, not invented


def _manager() -> mm.ModelManager:
    return mm.ModelManager(config_dir=Path(__file__).resolve().parents[1] / "config")


def _command():
    """Same call launch() makes internally — load + render. No Popen in this path."""
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    return p.to_command(m.llama_bin, m.host, m.port, m.dflash2_bin)


def test_profile_loads_from_disk():
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    assert p.model.startswith(REPO_BARE)
    assert p.bin_override == QWEN4EXP_BIN, "profile must pin the qwen4exp build (arch unsupported in system llama)"
    assert p.cuda_devices == ["0", "1"], "dual-GPU profile"
    assert p.kv_offload is True, "KV spills to RAM GPU-first"


def test_command_uses_qwen4exp_binary_without_serve():
    cmd, _env = _command()
    assert cmd[0] == QWEN4EXP_BIN, f"must launch the standalone llama-server build, got {cmd[0]}"
    assert "serve" not in cmd[:3], "standalone llama-server takes NO 'serve' subcommand"
    assert not cmd[0].startswith("/home/linuxbrew"), "brew llama lacks the qwen4exp arch"


def test_command_carries_split_hf_ref():
    cmd, _env = _command()
    pairs = [cmd[i : i + 2] for i in range(len(cmd))]
    assert ["-hf", REPO_BARE] in pairs, "-hf must carry the bare repo (no subfolder)"
    assert ["-hff", HFF_SHARD_01] in pairs, "-hff must carry the subfolder shard-01 file"
    assert [f"{REPO_BARE}:UD-IQ4_XS"] not in [p[1] for p in pairs if p and len(p) > 1], \
        "repo:quant tag form 404s on subfolder repos — must not appear anywhere"


def test_command_carries_kv_offload_and_ctx():
    cmd, _env = _command()
    assert "--kv-offload" in cmd, "KV cache must spill GPU-first"
    pairs = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1)}
    assert pairs.get("-c") == "131072", "128k context"
    assert pairs.get("-ngl") == "auto", "auto lets --fit place layers; a pinned 99 OOMs"
    assert pairs.get("-fa") == "on", "FlashAttention on"
    assert pairs.get("-ctk") == "q8_0" and pairs.get("-ctv") == "q8_0", "Q8 KV cache"
    assert "--no-reasoning-preserve" in cmd, "reasoning-preserve off (matches Qwen 3.8 profile)"


def test_env_pins_both_gpus_and_scrubs_ld_library_path():
    _cmd, env = _command()
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert all(not str(k).startswith("LD_LIBRARY") for k in env), \
        "inherited LD_LIBRARY_PATH can silently downgrade the spawned binary's libs"
