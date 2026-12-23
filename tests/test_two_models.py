"""Two models at once: a main and a second slot, each with its own port and files."""
from __future__ import annotations

import json
import os
import subprocess

import pytest
from fastapi.testclient import TestClient

import model_manager as mm
import model_manager_server as srv


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    """Two 24 GB cards. Spawns are real sleepers, so running/stopping is real."""
    m = mm.ModelManager(config_dir=tmp_path / "cfg")
    for name, card in (("a", "0"), ("b", "1"), ("big", "0")):
        m.save_profile(mm.ModelProfile(name=name, model=f"x/{name}:Q4", cuda_devices=[card]))
    m.save_profile(mm.ModelProfile(name="auto", model="x/auto:Q4"))
    m.save_profile(mm.ModelProfile(name="strata", model="x/s", engine="strata"))
    monkeypatch.setattr(mm, "strata_config_params", lambda p: {"--gpu": "0,1"})
    monkeypatch.setattr(mm, "query_gpus", lambda: [{"index": 0}, {"index": 1}])
    size = {"a": 20.0, "b": 19.0, "big": 22.0, "auto": 10.0}
    monkeypatch.setattr(mm, "estimate_profile_vram", lambda p: size[p.name])
    m.procs, m.envs = [], []
    real = subprocess.Popen

    def held():
        """VRAM by (card, pid) for every live fake model."""
        return [(e["CUDA_VISIBLE_DEVICES"], p.pid, size[n]) for n, p, e in m.procs if p.poll() is None]

    monkeypatch.setattr(mm, "_gpu_processes", held)
    monkeypatch.setattr(mm, "_query_gpu_vram", lambda: [
        (i, 24.0 - sum(gb for card, _, gb in held() if card == str(i))) for i in (0, 1)])

    def popen(cmd, env=None, **kw):
        p = real(["sleep", "60"], start_new_session=True)
        name = next(n for n in size if f"x/{n}:Q4" in cmd)
        m.procs.append((name, p, {**env, "PORT": cmd[cmd.index("--port") + 1]}))
        return p

    monkeypatch.setattr(mm.subprocess, "Popen", popen)
    monkeypatch.setattr(mm.ModelManager, "_check_port_responds", lambda self, timeout=2.0: True)
    yield m
    for _, p, _ in m.procs:
        p.kill()
        p.wait()


def _running(m):
    return {s["slot"]: s["profile"] for s in (x.status() for x in m.slots()) if s["running"]}


def test_two_models_run_and_stop_independently(rig):
    rig.launch(profile_name="a")
    rig.in_slot("second").launch(profile_name="b")
    assert _running(rig) == {"main": "a", "second": "b"}
    main, second = (e for _, _, e in rig.procs)
    assert main["PORT"] != second["PORT"]
    assert (main["CUDA_VISIBLE_DEVICES"], second["CUDA_VISIBLE_DEVICES"]) == ("0", "1")
    rig.stop()
    assert _running(rig) == {"second": "b"}
    rig.in_slot("second").stop()
    assert _running(rig) == {}


def test_a_new_manager_sees_both(rig, tmp_path):
    """Dashboard restart, or the CLI next to the dashboard."""
    rig.launch(profile_name="a")
    rig.in_slot("second").launch(profile_name="b")
    assert _running(mm.ModelManager(config_dir=tmp_path / "cfg")) == {"main": "a", "second": "b"}


def test_refuses_a_card_the_other_model_fills(rig):
    rig.launch(profile_name="a")
    with pytest.raises(mm.GpuBusyError, match="GPU 0.*a"):
        rig.in_slot("second").launch(profile_name="big")
    assert _running(rig) == {"main": "a"}


def test_shares_a_card_when_both_fit(rig):
    rig.launch(profile_name="auto", cuda_devices="0")
    rig.in_slot("second").launch(profile_name="auto", cuda_devices="0")
    assert _running(rig) == {"main": "auto", "second": "auto"}


def test_blank_gpu_picks_the_free_card(rig):
    rig.launch(profile_name="a")
    rig.in_slot("second").launch(profile_name="auto")
    assert rig.procs[-1][2]["CUDA_VISIBLE_DEVICES"] == "1"


def test_switch_that_cannot_fit_leaves_both_running(rig):
    rig.launch(profile_name="a")
    rig.in_slot("second").launch(profile_name="b")
    with pytest.raises(mm.GpuBusyError):
        rig.in_slot("second").switch(profile_name="big")
    assert _running(rig) == {"main": "a", "second": "b"}


def test_switch_counts_the_memory_it_is_about_to_free(rig):
    rig.launch(profile_name="a")
    rig.in_slot("second").launch(profile_name="b")
    rig.in_slot("second").switch(profile_name="auto", cuda_devices="1")
    assert _running(rig) == {"main": "a", "second": "auto"}


def test_strata_needs_both_cards_and_the_main_port(rig):
    with pytest.raises(ValueError, match="main"):
        rig.in_slot("second").launch(profile_name="strata")
    rig.in_slot("second").launch(profile_name="b")
    with pytest.raises(mm.GpuBusyError, match="b"):
        rig.launch(profile_name="strata")


def test_api_addresses_slots(rig, monkeypatch):
    monkeypatch.setattr(srv, "mm", rig)
    monkeypatch.setattr(srv, "query_gpus", lambda: [
        {"index": i, "total_gb": 24.0, "free_gb": 24.0 - used} for i, used in ((0, 20.5), (1, 19.0))])
    with TestClient(srv.app) as c:
        assert c.post("/api/launch", json={"profile": "a"}).status_code == 200
        assert c.post("/api/launch", json={"profile": "b", "slot": "second"}).status_code == 200
        r = c.post("/api/switch", json={"profile": "big", "slot": "second"})
        assert r.status_code == 409 and "GPU 0" in r.json()["detail"]
        assert c.post("/api/launch", json={"profile": "b", "slot": "third"}).status_code == 400

        st = c.get("/api/status").json()
        assert st["profile"] == "a"  # top level stays the main model for existing callers
        assert [(s["slot"], s["profile"], s["gpus"]) for s in st["slots"]] == [
            ("main", "a", ["0"]), ("second", "b", ["1"])]
        assert st["slots"][1]["url"].endswith(f":{rig.in_slot('second').port}/v1")

        cards = c.get("/api/gpus").json()["gpus"]
        assert [[x["name"] for x in g["models"]] for g in cards] == [["a"], ["b"]]
        assert cards[0]["overhead_gb"] == pytest.approx(0.5)

        c.post("/api/stop", params={"slot": "second"})
        assert _running(rig) == {"main": "a"}


def test_cli_addresses_slots(rig, monkeypatch):
    import model_manager_cli as cli
    from typer.testing import CliRunner
    monkeypatch.setattr(cli, "get_mm", lambda: rig)
    run = lambda *a: CliRunner().invoke(cli.app, list(a))  # noqa: E731
    assert run("serve", "a").exit_code == 0
    assert run("serve", "b", "--slot", "second").exit_code == 0
    out = run("status").output
    assert "a" in out and "b" in out and "second" in out
    assert run("switch", "big", "--slot", "second").exit_code == 1
    assert run("stop", "--slot", "second").exit_code == 0
    assert _running(rig) == {"main": "a"}
