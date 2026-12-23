"""GPU assignment: the dashboard field / --cuda must decide where a model loads.

Regression: the field only changed the command preview. app.js never posted it,
/api/launch had no such key, and the CLI parsed --cuda then dropped it, so every
launch used the profile's saved cuda_devices.

Contract: None = profile pin, "" = auto-assign, "1" / "0,1" = those cards.
"""
from __future__ import annotations

import json

import pytest

import model_manager as mm


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    """Manager with a GPU0-pinned profile, two fake cards, and a captured spawn."""
    m = mm.ModelManager(config_dir=tmp_path / "cfg")
    m.log_dir = tmp_path / "logs"
    m.save_profile(mm.ModelProfile(name="pinned", model="x/y:Q4", cuda_devices=["0"]))
    m.save_profile(mm.ModelProfile(name="strata-x", model="x/y", engine="strata"))
    monkeypatch.setattr(mm, "query_gpus", lambda: [{"index": 0}, {"index": 1}])
    monkeypatch.setattr(mm, "estimate_model_vram", lambda model, ctx_size=8192: 5.0)
    monkeypatch.setattr(mm, "auto_assign_gpu", lambda vram: (["1"], None))
    monkeypatch.setattr(mm.ModelManager, "is_running", lambda self: False)
    m.spawned = []

    class FakeProc:
        wait = staticmethod(lambda timeout=None: None)
        pid = 4242

    def popen(cmd, env=None, **kw):
        m.spawned.append((cmd, env))
        return FakeProc()

    monkeypatch.setattr(mm.subprocess, "Popen", popen)
    return m


@pytest.mark.parametrize("value,visible", [
    (None, "0"),        # not given: profile pin
    ("1", "1"),         # the reported bug
    ("0,1", "0,1"),
    (" 1 , 0 ", "1,0"),
    (["1"], "1"),
    ("", "1"),          # cleared field: auto-assign (stubbed to card 1)
])
def test_override_reaches_process_env_and_state(rig, value, visible):
    rig.launch(profile_name="pinned", cuda_devices=value)
    _, env = rig.spawned[0]
    assert env["CUDA_VISIBLE_DEVICES"] == visible
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"  # same numbering as nvidia-smi
    assert json.loads(rig.state_file.read_text())["cuda_devices"] == visible.split(",")


def test_override_does_not_rewrite_the_profile(rig):
    rig.launch(profile_name="pinned", cuda_devices="1")
    assert rig.load_profile("pinned").cuda_devices == ["0"]


def test_override_applies_to_inline_model(rig):
    rig.launch(model="x/y:Q4", cuda_devices="0")
    assert rig.spawned[0][1]["CUDA_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize("bad", ["7", "gpu1", "-1", "1,1", "0;1"])
def test_bad_value_is_refused_before_the_running_server_is_stopped(rig, monkeypatch, bad):
    """CUDA silently hides unknown cards (model would load on CPU): refuse instead."""
    stopped = []
    monkeypatch.setattr(mm.ModelManager, "stop", lambda self, force=False: stopped.append(1) or True)
    with pytest.raises(ValueError):
        rig.launch(profile_name="pinned", cuda_devices=bad)
    with pytest.raises(ValueError):
        rig.switch(profile_name="pinned", cuda_devices=bad)
    assert not rig.spawned and not stopped


def test_strata_refuses_override_but_accepts_blank_field(rig):
    p = rig.load_profile("strata-x")
    mm.apply_cuda_override(p, "")
    with pytest.raises(ValueError, match="Strata"):
        mm.apply_cuda_override(p, "1")


def test_restart_keeps_the_running_gpu(rig, monkeypatch):
    monkeypatch.setattr(mm.ModelManager, "stop", lambda self, force=False: True)
    monkeypatch.setattr(mm.time, "sleep", lambda s: None)
    rig.launch(profile_name="pinned", cuda_devices="1")
    rig.restart()
    assert rig.spawned[-1][1]["CUDA_VISIBLE_DEVICES"] == "1"


@pytest.mark.parametrize("cards,draft", [(["1"], "CUDA0"), (["0", "1"], "CUDA1")])
def test_registry_draft_device_stays_within_visible_cards(monkeypatch, cards, draft):
    """One visible card is always CUDA0; the registry's CUDA1 would not exist."""
    monkeypatch.setattr(mm, "find_dflash_addon", lambda model: {"draft_hf": "d/r:Q4"})
    monkeypatch.setattr(mm, "dflash_spec_params", lambda: {"--spec-draft-device": "CUDA1"})
    p = mm.ModelProfile(name="t", model="x/y:Q4", dflash2=True, cuda_devices=cards)
    cmd, _ = p.to_command("llama", "127.0.0.1", 8080)
    assert cmd[cmd.index("--spec-draft-device") + 1] == draft


@pytest.mark.parametrize("path", ["/api/launch", "/api/switch"])
def test_api_forwards_field_and_rejects_bad_card(rig, monkeypatch, path):
    import model_manager_server as srv
    from fastapi.testclient import TestClient
    monkeypatch.setattr(srv, "mm", rig)
    monkeypatch.setattr(mm.ModelManager, "stop", lambda self, force=False: True)
    with TestClient(srv.app) as c:
        assert c.post(path, json={"profile": "pinned", "cuda_devices": "9"}).status_code == 400
        r = c.post(path, json={"profile": "pinned", "cuda_devices": "1"})
    assert r.status_code == 200, r.text
    assert rig.spawned[0][1]["CUDA_VISIBLE_DEVICES"] == "1"


def test_cli_serve_forwards_cuda(rig, monkeypatch):
    import model_manager_cli as cli
    from typer.testing import CliRunner
    monkeypatch.setattr(cli, "get_mm", lambda: rig)
    r = CliRunner().invoke(cli.app, ["serve", "pinned", "--cuda", "1"])
    assert r.exit_code == 0, r.output
    assert rig.spawned[0][1]["CUDA_VISIBLE_DEVICES"] == "1"
