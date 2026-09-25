"""Hosted tools: Sculpt Studio discovery + mounting under /sculpt/."""
from pathlib import Path

import pytest

import tools_integration as ti
from model_manager import PROJECT_ROOT


def _fake_repo(p: Path) -> Path:
    (p / "studio").mkdir(parents=True)
    (p / "sculpt_run.py").write_text("")
    (p / "studio" / "router.py").write_text("")
    return p


def test_env_then_config_then_discovery(tmp_path, monkeypatch):
    env_repo = _fake_repo(tmp_path / "env")
    cfg_repo = _fake_repo(tmp_path / "cfg")
    monkeypatch.setenv("SCULPT_STUDIO_REPO", str(env_repo))
    assert ti.find_sculpt_repo({"sculpt_repo": str(cfg_repo)}, PROJECT_ROOT) == env_repo
    monkeypatch.delenv("SCULPT_STUDIO_REPO")
    assert ti.find_sculpt_repo({"sculpt_repo": str(cfg_repo)}, PROJECT_ROOT) == cfg_repo
    # an explicit but wrong path is NOT silently replaced by discovery
    assert ti.find_sculpt_repo({"sculpt_repo": str(tmp_path / "nope")}, PROJECT_ROOT) is None
    # discovery: sibling of an ancestor
    proj = tmp_path / "repos" / "Model Manager" / "Model-Manager"
    proj.mkdir(parents=True)
    sib = _fake_repo(tmp_path / "repos" / "blender-image-sculpt")
    assert ti.find_sculpt_repo({}, proj) == sib


def test_missing_repo_reports_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("SCULPT_STUDIO_REPO", str(tmp_path / "missing"))
    tools = ti.mount_tools(object(), {}, PROJECT_ROOT, lambda: "http://x")
    assert tools[0]["id"] == "sculpt" and tools[0]["available"] is False
    assert "SCULPT_STUDIO_REPO" in tools[0]["reason"]


def test_server_mounts_sculpt_and_links_it():
    import model_manager_server as srv
    from fastapi.testclient import TestClient
    c = TestClient(srv.app)
    tools = c.get("/api/tools").json()
    sculpt = next(t for t in tools if t["id"] == "sculpt")
    page = c.get("/").text
    if not sculpt["available"]:
        assert 'id="tool-sculpt"' not in page      # dead link stripped
        pytest.skip("blender-image-sculpt not present: " + sculpt.get("reason", ""))
    assert 'id="tool-sculpt"' in page and 'href="/sculpt/"' in page
    assert "Sculpt Studio" in c.get("/sculpt/").text
    info = c.get("/sculpt/api/info").json()
    assert "stroke" in info["vocab"]["ops"] and "llm" in info
    assert srv._llm_url().startswith("http://127.0.0.1:")
