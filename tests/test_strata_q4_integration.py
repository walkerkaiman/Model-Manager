"""Integration for qwen3.8-flash-next-strata-q4: shipped YAML -> real loader -> real Strata command.

Reads config/profiles/qwen3.8-flash-next-strata-q4.yaml from disk (the SSOT) and asserts the
launch line Model Manager would spawn: the explicit run-unsloth-ud-iq4_xs.sh (two run-*.sh now
exist in the Strata repo — the resolver raises on ambiguity, so the profile MUST pin its script),
no llama flags, no HF download registry for strata rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402

PROFILE_NAME = "qwen3.8-flash-next-strata-q4"   # shipped file under config/profiles/
STRATA_DIR = Path("/home/kaiman/Documents/Software-Repos/Strata")


def _profile():
    mgr = mm.ModelManager()
    return mgr, mgr.load_profile(PROFILE_NAME)


def test_profile_loads_with_strata_engine():
    _, p = _profile()
    assert p.engine == "strata"
    assert p.strata.get("script", "").endswith("run-unsloth-ud-iq4_xs.sh")


def test_command_is_the_setup_run_script_only():
    _, p = _profile()
    cmd, env = p.to_command(mm.ModelManager().llama_bin, "127.0.0.1", 8080)
    assert cmd == [str(STRATA_DIR / "run-unsloth-ud-iq4_xs.sh")]
    # engine-agnostic env scrub: LD_LIBRARY* stripped, same guard as the llama path
    assert not any(k.startswith("LD_LIBRARY") for k in env)


def test_weights_exist_on_disk_no_download_expected():
    # The whole point of this profile: it consumes the HF-cache shards already on this machine
    # (snapshot 38bb39e) via setup --gguf-dir; the pack setup wrote must exist.
    snap = Path("/home/kaiman/.cache/huggingface/hub/models--unsloth--Qwen3.8-Flash-Next-GGUF"
                "/snapshots/38bb39ee97821de2c9009abb7e93950eec396e66/UD-IQ4_XS")
    shards = sorted(snap.glob("Qwen3.8-Flash-Next-UD-IQ4_XS-0000*-of-00003.gguf"))
    assert len(shards) == 3 and all(s.stat().st_size > 10_000_000 for s in shards)
    pack = Path("/home/kaiman/Documents/Software-Repos/Strata-data/packs/unsloth-ud-iq4_xs")
    assert (pack / "index.txt").is_file() and (pack / "dense.bin").is_file()
    cfg = STRATA_DIR / "strata-unsloth-ud-iq4_xs.json"
    assert cfg.is_file()
    import json
    conf = json.loads(cfg.read_text())
    args = conf["args"]
    assert "--resident-budget-gib" in args
    assert args[args.index("--max-context") + 1] == "32768"
    assert args[args.index("--native") + 1].endswith("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf")


def test_strata_profile_has_no_tasks_launch_gate_stays_open():
    _, p = _profile()
    # tasks:{} (empty) — needsTaskSelection gates on Object.keys(p.tasks).length; a declared-but-empty
    # map would disable Launch in the dashboard (the shipped strata row has no tasks key at all).
    assert p.tasks == {}


# -- UD-Q4_K_XL sibling (best-quality Q4, same zero-download route) --------------------------------

def test_q4kxl_profile_loads_and_pins_script():
    mgr = mm.ModelManager()
    p = mgr.load_profile("qwen3.8-flash-next-strata-q4kxl")
    assert p.engine == "strata"
    assert p.strata.get("script", "").endswith("run-unsloth-ud-q4_k_xl.sh")
    cmd, _ = p.to_command(mgr.llama_bin, "127.0.0.1", 8080)
    assert cmd == [str(STRATA_DIR / "run-unsloth-ud-q4_k_xl.sh")]


def test_q4kxl_weights_exist_on_disk_no_download_expected():
    snap = Path("/home/kaiman/.cache/huggingface/hub/models--unsloth--Qwen3.8-Flash-Next-GGUF"
                "/snapshots/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL")
    shards = sorted(snap.glob("Qwen3.8-Flash-Next-UD-Q4_K_XL-0000*-of-00004.gguf"))
    assert len(shards) == 4 and all(s.stat().st_size > 10_000_000 for s in shards)
    pack = Path("/home/kaiman/Documents/Software-Repos/Strata-data/packs/unsloth-ud-q4_k_xl")
    assert (pack / "index.txt").is_file() and (pack / "dense.bin").is_file()
    cfg = STRATA_DIR / "strata-unsloth-ud-q4_k_xl.json"
    assert cfg.is_file()
    import json
    conf = json.loads(cfg.read_text())
    args = conf["args"]
    assert "--resident-budget-gib" in args
    assert args[args.index("--max-context") + 1] == "32768"
    assert args[args.index("--native") + 1].endswith("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf")
    # single-GPU mapped mode (dual needs ~135 GB RAM this box doesn't have)
    assert conf["gpu"] == 0


def test_ambiguity_guard_shipped_profiles_pin_scripts():
    # Every shipped strata row must pin its script now that the repo holds three run-*.sh.
    mgr = mm.ModelManager()
    for name in ("qwen3.8-flash-next-strata", PROFILE_NAME, "qwen3.8-flash-next-strata-q4kxl"):
        p = mgr.load_profile(name)
        assert p.strata.get("script"), f"{name} must pin strata.script (repo has 3 run scripts)"
    scripts = sorted(STRATA_DIR.glob("run-*.sh"))
    assert len(scripts) == 3
