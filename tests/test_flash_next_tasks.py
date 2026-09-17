"""Task-mode sampling for qwen3.8-flash-next (TDD cycle A) vs Qwen's official runbook."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402   project dep — model_manager itself parses YAML with it

import model_manager as mm  # noqa: E402


PROFILE_NAME = "qwen3.8-flash-next"
SHIPPED_YAML = Path(__file__).resolve().parents[1] / "config" / "profiles" / f"{PROFILE_NAME}.yaml"

THINKING_TEMP, THINKING_TOP_P = 1.0, 0.95   # Qwen thinking mode (unsloth + AtomicChat runbooks)
INSTRUCT_TEMP, INSTRUCT_TOP_P = 0.7, 0.8    # Qwen instruct / non-thinking mode


def _profile() -> mm.ModelProfile:
    data = yaml.safe_load(SHIPPED_YAML.read_text(encoding="utf-8")) or {}
    return mm.ModelProfile.from_dict(PROFILE_NAME, dict(data))


def test_philosophy_task_carries_thinking_mode_sampling():
    p = _profile()

    assert "philosophy" in p.tasks, f"profile lost its philosophy task; has={sorted(p.tasks)}"
    params = p.task_params("philosophy")   # merged view — what the launch command actually carries
    t = float(str(params["--temp"]))       # str-coercion: YAML hands int/float/'0.7' alike
    tp = float(str(params["--top-p"]))

    assert abs(t - THINKING_TEMP) < 0.1, f"philosophy temp {t} — thinking mode wants {THINKING_TEMP}"
    assert abs(tp - THINKING_TOP_P) < 0.02, f"philosophy top_p {tp} — thinking mode wants {THINKING_TOP_P}"


def test_coding_task_carries_instruct_mode_sampling():
    p = _profile()

    assert "coding" in p.tasks, f"profile lost its coding task; has={sorted(p.tasks)}"
    params = p.task_params("coding")
    t = float(str(params["--temp"]))
    tp = float(str(params["--top-p"]))

    assert abs(t - INSTRUCT_TEMP) < 0.05, f"coding temp {t} — instruct mode wants {INSTRUCT_TEMP}"
    assert abs(tp - INSTRUCT_TOP_P) < 0.02, f"coding top_p {tp} — instruct mode wants {INSTRUCT_TOP_P}"


def test_task_selection_is_enforced():
    p = _profile()
    # No task on a profile WITH tasks → ValueError (launch() must not silently pick)
    try:
        p.task_params(None)
        raise AssertionError("task_params(None) must raise on a profile with tasks")
    except ValueError:
        pass
    # Unknown task → ValueError
    try:
        p.task_params("nonexistent")
        raise AssertionError("task_params('nonexistent') must raise")
    except ValueError:
        pass
