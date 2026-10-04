"""Engine field tests — strata launch path."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402


def _write(tmp_path, name, data):
    p = tmp_path / "profiles"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{name}.yaml").write_text(yaml.safe_dump(data))
    return mm.ModelManager(config_dir=tmp_path)


def test_engine_defaults_to_llama(tmp_path):
    mgr = _write(tmp_path, "plain", {"model": "org/repo"})
    p = mgr.load_profile("plain")
    assert p.engine == "llama"
    # unchanged serialization: default engine never appears in the YAML dict
    assert "engine" not in p.to_dict()
    assert "strata" not in p.to_dict()


def test_strata_fields_round_trip(tmp_path):
    mgr = _write(tmp_path, "s", {
        "model": "Qwen/Qwen3.8-Flash-Next (IQ2_XS via Strata)",
        "engine": "strata",
        "description": "d",
        "strata": {"dir": "/opt/Strata"},
    })
    p = mgr.load_profile("s")
    assert p.engine == "strata" and p.strata["dir"] == "/opt/Strata"
    out = p.to_dict()
    assert out["engine"] == "strata" and out["strata"]["dir"] == "/opt/Strata"
