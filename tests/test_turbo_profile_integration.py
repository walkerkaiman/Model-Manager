"""Integration for qwen3.8-27b-turbo: shipped YAML -> real loader -> real command.

Covers the exact-filename HF ref form introduced for this profile: repos that
ship MULTIPLE variants per quant tag (regular vs MTP here) can't be addressed
by `-hf repo:QUANT` — the model string carries the full .gguf filename and
to_command() must split it into bare -hf <repo> + -hff <file.gguf>.

Filenames verified against the HF tree API for
DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF,
not invented. Settings parity with qwen3.8-27b-dflash2 (same task lanes) is
asserted against the REAL shipped YAMLs off disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


PROFILE_NAME = "qwen3.8-27b-turbo"   # shipped file under config/profiles/ — read the REAL one off disk
REPO_BARE = "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF"
HFF_FILE = "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q5_K_M.gguf"


def _manager() -> mm.ModelManager:
    return mm.ModelManager(config_dir=Path(__file__).resolve().parents[1] / "config")


def _command(task_params_from: str | None = None):
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    if task_params_from:
        p.params = p.task_params(task_params_from)
    return p, p.to_command(m.llama_bin, m.host, m.port, m.dflash2_bin)


def test_profile_loads_from_disk():
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    assert p.model.startswith(REPO_BARE + ":")
    assert p.cuda_devices == ["0", "1"], "dual-GPU profile"
    assert p.kv_offload is True, "KV GPU-first with RAM spill"
    assert p.dflash2 is True


def test_exact_filename_ref_splits_to_hf_plus_hff():
    """`repo:<file>.gguf` must render as bare -hf <repo> + -hff <file.gguf>.

    Regression guard: this llama build's `-hf repo:<filename>` form fails with
    'no GGUF files found' — only the split ref resolves.
    """
    _p, (cmd, _env) = _command()
    pairs = [cmd[i : i + 2] for i in range(len(cmd))]
    assert ["-hf", REPO_BARE] in pairs, "-hf must carry the bare repo"
    assert ["-hff", HFF_FILE] in pairs, "-hff must carry the exact quant filename"
    joined = " ".join(cmd)
    assert f"{REPO_BARE}:" not in joined, "no concatenated repo:file may reach llama"


def test_task_lanes_match_dflash2_profile():
    """Same task set + same merged flag values as qwen3.8-27b-dflash2."""
    m = _manager()
    turbo = m.load_profile(PROFILE_NAME)
    dflash = m.load_profile("qwen3.8-27b-dflash2")

    assert set(turbo.tasks) == {"coding", "philosophy", "toolcall"}
    for task in ("coding", "philosophy", "toolcall"):
        t, d = turbo.task_params(task), dflash.task_params(task)
        diff_keys = {k for k in set(t) | set(d) if str(t.get(k)) != str(d.get(k))}
        assert not diff_keys, f"task '{task}' diverges from dflash2 on: {diff_keys}"


def test_toolcall_lane_reasoning_off_low_temp():
    _p, (cmd, _env) = _command(task_params_from="toolcall")
    s = " ".join(cmd)
    assert "--reasoning off" in s
    assert "--temp 0.3" in s
