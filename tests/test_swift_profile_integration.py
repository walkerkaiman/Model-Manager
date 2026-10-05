"""Integration for qwen3.8-27b-swift: shipped YAML -> real loader -> real command.

Swift-Qwen3.8-27B (ukisai) is a reasoning-efficient Qwen3.8-27B tune; the profile
must carry the standard task lanes/values (pinned inline below since the llama.cpp
qwen3.8-flash-next reference profile was retired 2026-10-04), with two deliberate
differences pinned here:
  - standard quant-tag ref `repo:Q8_0` (single file at repo root) → single `-hf` arg,
    NO -hff split (that form is only for exact-filename/subfolder refs);
  - `-ngl auto`, not the base profile's pinned '99': Q8_0 weights are 29.1 GB and a
    pinned ngl defeats --fit's placement on this build (see qwen3.8-27b-swift.yaml).

Filename verified against the HF tree API: Swift-Qwen3.8-27B-Q8_0.gguf, single file.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


PROFILE_NAME = "qwen3.8-27b-swift"   # shipped file under config/profiles/ — read the REAL one off disk
REPO_BARE = "ukisai/Swift-Qwen3.8-27B-GGUF"
QUANT_REF = f"{REPO_BARE}:Q8_0"


def _manager() -> mm.ModelManager:
    return mm.ModelManager(config_dir=Path(__file__).resolve().parents[1] / "config")


def test_profile_loads_from_disk():
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    assert p.model == QUANT_REF
    assert p.cuda_devices == ["0", "1"], "dual-GPU profile"
    assert p.kv_offload is True, "KV GPU-first with RAM spill (Q8 KV at full ctx exceeds VRAM)"


def test_command_uses_single_hf_quant_tag_ref():
    """repo:QUANT tags resolve natively — must render ONE -hf arg and never -hff."""
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    cmd, env = p.to_command(m.llama_bin, m.host, m.port, m.dflash2_bin)
    assert "-hf" in cmd and QUANT_REF in cmd, f"-hf must carry repo:Q8_0 verbatim, got {cmd}"
    joined = " ".join(cmd)
    assert "-hff" not in joined, "no --hf-file for a plain quant-tag ref"


def test_ngl_auto_not_pinned():
    """29.1 GB Q8_0 on dual 3090s: fit must place layers (pinned -ngl aborts it)."""
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    cmd, _env = p.to_command(m.llama_bin, m.host, m.port, m.dflash2_bin)
    i = cmd.index("-ngl") if "-ngl" in cmd else None
    assert i is not None and cmd[i + 1] == "auto", f"-ngl must be auto, got {cmd}"


def test_task_lanes_match_lane_policy():
    """Lane-policy pin (was: cross-check against the qwen3.8-flash-next llama profile,
    retired 2026-10-04 in favour of the Strata rows — the values are pinned inline now).

    Base-param differences are excluded — they're per-model-size, not lane
    policy: -c/-ngl/ctx, attention flags, GPU split (-sm/-ts), KV depth."""
    m = _manager()
    swift = m.load_profile(PROFILE_NAME)

    # --reasoning-effort values are per-MODEL, not lane policy: each chat template
    # supports a different level set. Every profile pins its own lanes in the effort tests below.
    LANE_POLICY = {
        "coding": {"--temp": "0.7", "--top-p": "0.8", "--top-k": "20",
                   "--min-p": "0.0", "--presence-penalty": "1.5", "--repeat-penalty": "1.1"},
        "philosophy": {"--temp": "1.0", "--top-p": ".95", "--top-k": "20",
                       "--min-p": "0.0", "--presence-penalty": "0.0", "--repeat-penalty": "1.1"},
        "toolcall": {"-np": "8", "--temp": "0", "--top-p": "0.8", "--top-k": "20",
                     "--min-p": "0.0", "--presence-penalty": "0.0", "--repeat-penalty": "1.0",
                     "--reasoning": "off"},
    }
    assert set(swift.tasks) == {"coding", "philosophy", "toolcall"}
    for task, policy in LANE_POLICY.items():
        s = swift.task_params(task)   # merged base+task params — base-only keys are not lane policy
        diff_keys = {k for k in policy if str(s.get(k)) != str(policy[k])}
        assert not diff_keys, f"task '{task}' diverges from lane policy on: {diff_keys}"


def test_coding_and_philosophy_reasoning_effort_lanes():
    """Policy (user spec 2026-10): coding = low effort, philosophy = medium effort —
    soft template instructions only. The HARD cap (--reasoning-budget) stays banned
    on every lane; toolcall thinking is switched off via --reasoning off."""
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    expect = {"coding": "low", "philosophy": "medium"}
    for task, effort in expect.items():
        tp = p.task_params(task)
        assert str(tp.get("--reasoning-effort")) == effort, (task, tp)
        assert "--reasoning-budget" not in tp, (task, tp)


def test_no_lane_sets_reasoning_budget():
    """--reasoning-budget is a hard token cap — never on any lane of this profile."""
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    assert "--reasoning-budget" not in p.params
    for task in p.tasks:
        tp = p.task_params(task)
        assert "--reasoning-budget" not in tp, (task, tp)


def test_dual_gpu_without_pinned_tensor_split():
    """Dual GPU via CUDA_VISIBLE_DEVICES; NO -ts (it disables llama's memory fitter)."""
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    cmd, env = p.to_command(m.llama_bin, m.host, m.port, m.dflash2_bin)
    assert env.get("CUDA_VISIBLE_DEVICES") == "0,1"
    s = " ".join(cmd)
    assert "-sm layer" in s
    assert "-ts" not in cmd and "--tensor-split" not in cmd


def test_flash_attn_set_once():
    m = _manager()
    p = m.load_profile(PROFILE_NAME)
    cmd, _env = p.to_command(m.llama_bin, m.host, m.port, m.dflash2_bin)
    assert (cmd.count("-fa") + cmd.count("--flash-attn")) == 1, cmd
