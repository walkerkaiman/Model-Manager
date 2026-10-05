"""Tests: HF model refs whose quant files live in a SUBFOLDER of the repo.

Some publishers (e.g. unsloth Qwen3.8-Flash-Next) store each quant under its
own subfolder, so "repo:QUANT" cannot resolve them — llama.cpp's -hf treats
the third segment as an in-root file name and 404s. These repos instead want

    --hf-repo <repo>  --hf-file <subdir>/file.gguf   (i.e. "-hf", "-hff")

ModelProfile.to_command() must split such refs (see FLASH_NEXT_REF below, using exact filenames verified against this repo's HF tree API) so that the command carries both -hf (bare repo) and -hff (subfolder file). Refs without a slash in the tag keep emitting plain "-hf repo:QUANT".
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


def _profile(model):
    return mm.ModelProfile(name="t", model=model, cuda_devices=["0", "1"], params={})


# Subfolder ref verified against the HF tree API (real repo, real quant folder, real shard-01 filename; shards 2–3 auto-follow). The llama.cpp flash-next profile that used this exact ref was retired 2026-10-04 (Strata rows own Flash-Next now) — the -hf/-hff split stays a live capability for any subfolder-quant llama profile.
FLASH_NEXT_REF = "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"


def test_repo_root_quant_emits_plain_hf():
    p = _profile("bartowski/Qwen3.8-27B-GGUF:Q5_K_L")
    cmd, _env = p.to_command("llama", "127.0.0.1", 8080)
    assert ["-hf", "bartowski/Qwen3.8-27B-GGUF:Q5_K_L"] in [cmd[i : i + 2] for i in range(len(cmd))]
    assert "-hff" not in cmd


def test_subfolder_file_ref_splits_hf_and_hff():
    p = _profile(FLASH_NEXT_REF)   # exact ref the shipped YAML will carry (real filenames, not invented ones)
    cmd, _env = p.to_command("llama", "127.0.0.1", 8080)
    assert ["-hf", "unsloth/Qwen3.8-Flash-Next-GGUF"] in [cmd[i : i + 2] for i in range(len(cmd))]
    assert [
        "-hff",
        "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf",
    ] in [cmd[i : i + 2] for i in range(len(cmd))]
