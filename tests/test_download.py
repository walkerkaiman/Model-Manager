"""Tests for model pre-download functionality.

Covers:
  - parse_model_ref: ref parsing for all llama.cpp -hf forms
  - is_model_cached: local-only cache checks (no network)
  - download_model: hf_hub_download delegation + progress aggregation
  - DownloadManager: thread-safe start/cancel/state, background execution
  - Server endpoints: /api/download, /api/downloads, /api/download/cancel
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager as mm  # noqa: E402
from model_manager import (  # noqa: E402
    parse_model_ref,
    resolve_download_files,
    is_model_cached,
    download_model,
    DownloadState,
    _find_model_file,
    _make_progress_tqdm,
)
from model_downloader import DownloadManager, DownloadCanceled  # noqa: E402


# ── parse_model_ref ────────────────────────────────────────────────────────────

def test_parse_specific_filename():
    repo, fn, quant = parse_model_ref("org/repo:file.gguf")
    assert repo == "org/repo"
    assert fn == "file.gguf"
    assert quant is None


def test_parse_subfolder_filename():
    repo, fn, quant = parse_model_ref("org/repo:sub/file.gguf")
    assert repo == "org/repo"
    assert fn == "sub/file.gguf"
    assert quant is None


def test_parse_quant_tag():
    repo, fn, quant = parse_model_ref("org/repo:Q8_0")
    assert repo == "org/repo"
    assert fn is None
    assert quant == "Q8_0"


def test_parse_bare_repo():
    repo, fn, quant = parse_model_ref("org/repo")
    assert repo == "org/repo"
    assert fn is None
    assert quant is None


def test_parse_local_path():
    repo, fn, quant = parse_model_ref("/local/path/model.gguf")
    assert repo is None
    assert fn is None
    assert quant is None


def test_parse_bare_name():
    repo, fn, quant = parse_model_ref("model.gguf")
    assert repo is None
    assert fn is None
    assert quant is None


# ── is_model_cached (local, no network) ────────────────────────────────────────

def test_is_model_cached_local_path_exists(tmp_path):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"x" * 2000)
    assert is_model_cached(str(f)) is True


def test_is_model_cached_local_path_missing():
    assert is_model_cached("/nonexistent/path/model.gguf") is False


def test_is_model_cached_local_hf_ref_with_fake_cache(tmp_path, monkeypatch):
    """A repo with a real GGUF file in the fake HF hub cache is 'cached'."""
    cache_root = tmp_path / "hf_cache"
    hub = cache_root / "hub"
    repo_dir = hub / "models--org--repo"
    snapshots = repo_dir / "snapshots" / "abc123"
    snapshots.mkdir(parents=True)
    (snapshots / "model-Q4_K_M.gguf").write_bytes(b"x" * 5000)

    # try_to_load_from_cache needs real HF cache metadata; with a fake cache
    # it will raise EntryNotFoundError, so mock it to return the path.
    monkeypatch.setattr(mm, "_HF_AVAILABLE", True, raising=False)
    monkeypatch.setattr(
        mm, "try_to_load_from_cache",
        lambda repo, fn, cache_dir=None, repo_type=None, **kw: str(snapshots / fn) if (snapshots / fn).exists() else None,
    )

    assert is_model_cached("org/repo:model-Q4_K_M.gguf", cache_root) is True
    # quant-tag ref → falls back to _find_model_file which scans the dir
    assert is_model_cached("org/repo:Q4_K_M", cache_root) is True
    # Different filename → not cached
    assert is_model_cached("org/repo:other-model-Q4_K_M.gguf", cache_root) is False


def test_is_model_cached_missing_file_in_hf_cache(tmp_path):
    cache_root = tmp_path / "hf_cache"
    hub = cache_root / "hub"
    repo_dir = hub / "models--org--repo"
    snapshots = repo_dir / "snapshots" / "abc123"
    snapshots.mkdir(parents=True)
    (snapshots / "model-Q4_K_M.gguf").write_bytes(b"x" * 5000)

    # Different filename than what's in the cache
    assert is_model_cached("org/repo:other-model-Q4_K_M.gguf", cache_root) is False


# ── _find_model_file ───────────────────────────────────────────────────────────

def test_find_model_file_finds_largest_gguf(tmp_path):
    cache_root = tmp_path / "cache"
    hub = cache_root / "hub"
    repo_dir = hub / "models--org--repo" / "snapshots" / "rev1"
    repo_dir.mkdir(parents=True)
    (repo_dir / "small.gguf").write_bytes(b"x" * 1000)
    (repo_dir / "big.gguf").write_bytes(b"x" * 9000)
    (repo_dir / "mmproj.gguf").write_bytes(b"x" * 500)

    found = _find_model_file("org/repo", cache_root)
    assert found is not None
    assert found.name == "big.gguf"


def test_find_model_file_skips_mmproj(tmp_path):
    cache_root = tmp_path / "cache"
    hub = cache_root / "hub"
    repo_dir = hub / "models--org--repo" / "snapshots" / "rev1"
    repo_dir.mkdir(parents=True)
    (repo_dir / "mmproj.gguf").write_bytes(b"x" * 9000)

    found = _find_model_file("org/repo", cache_root)
    assert found is None  # only mmproj, no real weights


def test_find_model_file_no_repo_dir(tmp_path):
    assert _find_model_file("org/nonexistent", tmp_path) is None


# ── resolve_download_files (mocked API) ────────────────────────────────────────

def _fake_siblings(*names):
    """Build fake repo file list from name strings."""
    return names


def test_resolve_single_file(monkeypatch):
    """A specific filename ref returns just that file."""
    monkeypatch.setattr(mm, "HfApi", lambda: _FakeApi(["model-Q4_K_M.gguf"]))
    files = resolve_download_files("org/repo:model-Q4_K_M.gguf")
    assert files == ["model-Q4_K_M.gguf"]


def test_resolve_subfolder_file(monkeypatch):
    """Subfolder paths are preserved as-is."""
    monkeypatch.setattr(mm, "HfApi", lambda: _FakeApi(["sub/model.gguf", "sub/model-00002-of-00003.gguf"]))
    files = resolve_download_files("org/repo:sub/model.gguf")
    assert files == ["sub/model.gguf"]


def test_resolve_sharded_expands_all_shards(monkeypatch):
    """A shard file ref expands to all shards in the repo."""
    fake_files = [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ]
    monkeypatch.setattr(mm, "HfApi", lambda: _FakeApi(fake_files))
    files = resolve_download_files("org/repo:model-00001-of-00003.gguf")
    assert len(files) == 3
    assert "model-00001-of-00003.gguf" in files
    assert "model-00003-of-00003.gguf" in files


def test_resolve_quant_tag(monkeypatch):
    """A quant tag ref resolves to files matching that quant."""
    fake_files = [
        "model-Q4_K_M.gguf",
        "model-Q8_0.gguf",
        "model-Q5_K_M.gguf",
    ]
    monkeypatch.setattr(mm, "HfApi", lambda: _FakeApi(fake_files))
    files = resolve_download_files("org/repo:Q8_0")
    assert files == ["model-Q8_0.gguf"]


def test_resolve_bare_repo(monkeypatch):
    """A bare repo ref downloads all GGUF files."""
    fake_files = [
        "model-Q4_K_M.gguf",
        "model-Q8_0.gguf",
        "mmproj-Q4_K_M.gguf",
        "README.md",
    ]
    monkeypatch.setattr(mm, "HfApi", lambda: _FakeApi(fake_files))
    files = resolve_download_files("org/repo")
    assert "model-Q4_K_M.gguf" in files
    assert "model-Q8_0.gguf" in files
    assert "mmproj-Q4_K_M.gguf" not in files  # skipped
    assert "README.md" not in files


def test_resolve_local_path_raises():
    with pytest.raises(ValueError):
        resolve_download_files("/local/path/model.gguf")


class _FakeApi:
    """Minimal fake for HfApi used by resolve_download_files."""

    def __init__(self, files):
        self._files = files

    def list_repo_files(self, repo_id, repo_type=None):
        return list(self._files)


# ── download_model (mocked hf_hub_download) ─────────────────────────────────────

def test_download_model_calls_hf_hub_download(monkeypatch):
    """download_model delegates to hf_hub_download with the right args."""
    captured = {}

    def fake_hf_hub_download(repo_id, filename, cache_dir=None, repo_type=None,
                             force_download=True, tqdm_class=None):
        captured["repo_id"] = repo_id
        captured["filename"] = filename
        captured["cache_dir"] = cache_dir
        captured["repo_type"] = repo_type
        # Simulate the tqdm class being instantiated and called
        if tqdm_class:
            bar = tqdm_class(total=1000, desc=filename)
            bar.update(1000)
        return f"/fake/cache/{filename}"

    monkeypatch.setattr(mm, "HfApi", lambda: _FakeMetaApi({"file.gguf": 1000}))
    monkeypatch.setattr(mm, "hf_hub_download", fake_hf_hub_download)

    progress_events = []

    def on_progress(d, t, fn, num, total):
        progress_events.append((d, t, fn, num, total))

    results = download_model("org/repo:file.gguf", on_progress=on_progress)
    assert results == ["/fake/cache/file.gguf"]
    assert captured["repo_id"] == "org/repo"
    assert captured["filename"] == "file.gguf"
    assert captured["repo_type"] == "model"
    # Progress was reported
    assert len(progress_events) > 0
    assert progress_events[-1][0] == 1000  # downloaded = total at completion


def test_download_model_aggregates_multi_file_progress(monkeypatch):
    """Multi-file downloads aggregate progress across files."""
    fake_files = {
        "shard1.gguf": 500,
        "shard2.gguf": 500,
    }

    call_count = [0]

    def fake_hf_hub_download(repo_id, filename, cache_dir=None, repo_type=None,
                             force_download=True, tqdm_class=None):
        call_count[0] += 1
        if tqdm_class:
            bar = tqdm_class(total=fake_files[filename], desc=filename)
            bar.update(fake_files[filename])
        return f"/fake/cache/{filename}"

    monkeypatch.setattr(mm, "HfApi", lambda: _FakeMetaApi(fake_files))
    monkeypatch.setattr(mm, "hf_hub_download", fake_hf_hub_download)

    # Force single-file download by mocking resolve_download_files
    monkeypatch.setattr(mm, "resolve_download_files", lambda ref: list(fake_files.keys()))

    events = []
    def on_progress(d, t, fn, num, tot):
        events.append((d, t))

    download_model("org/repo:shard1.gguf", on_progress=on_progress)
    # Two files, total 1000 bytes
    assert events[-1] == (1000, 1000)  # final: 100%


def test_download_model_without_hf_raises():
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(mm, "_HF_AVAILABLE", False, raising=False)
    with pytest.raises(ImportError):
        download_model("org/repo:file.gguf")
    monkeypatch.undo()


class _FakeMetaApi:
    """Fake HfApi that returns file sizes via model_info."""
    def __init__(self, files: dict[str, int]):
        self._files = files

    def model_info(self, repo_id, repo_type="model", files_metadata=True):
        siblings = [
            _FakeSibling(name, size) for name, size in self._files.items()
        ]
        info = MagicMock()
        info.siblings = siblings
        return info


class _FakeSibling:
    def __init__(self, name, size):
        self.rfilename = name
        self.size = size


# ── DownloadManager ─────────────────────────────────────────────────────────────

def test_download_manager_start_and_track(tmp_path, monkeypatch):
    """DownloadManager starts a background download and tracks progress.

    Uses a real threading.Event so the background thread pauses after
    reporting partial progress — this eliminates the race where the mock
    finishes before start_download returns.
    """
    import threading as _threading
    mm_inst = mm.ModelManager()
    mgr = DownloadManager(mm_inst)

    started = _threading.Event()
    can_finish = _threading.Event()

    def fake_download(model_ref, on_progress=None, cache_dir=None):
        started.set()
        if on_progress:
            on_progress(500, 1000, "model.gguf", 1, 1)
        # Block until the test has read the "downloading" state
        can_finish.wait(timeout=2)
        if on_progress:
            on_progress(1000, 1000, "model.gguf", 1, 1)
        return ["/fake/cache/model.gguf"]

    import model_downloader
    monkeypatch.setattr(model_downloader, "download_model", fake_download)

    state = mgr.start_download("org/repo:model.gguf")

    # Wait for the download thread to start and report partial progress
    for _ in range(20):
        s = mgr.get_state("org/repo:model.gguf")
        if s and s["status"] == "downloading":
            break
        time.sleep(0.05)

    s = mgr.get_state("org/repo:model.gguf")
    assert s is not None
    assert s["status"] == "downloading"
    assert s["progress"] == 50.0
    assert s["downloaded_bytes"] == 500
    assert s["total_bytes"] == 1000

    # Let it finish
    can_finish.set()
    for _ in range(20):
        s = mgr.get_state("org/repo:model.gguf")
        if s and s["status"] == "cached":
            break
        time.sleep(0.05)

    s = mgr.get_state("org/repo:model.gguf")
    assert s is not None
    assert s["status"] == "cached"
    assert s["progress"] == 100.0
    assert "org/repo" in s["repo_id"]


def test_download_manager_cancel(tmp_path, monkeypatch):
    """cancel_download marks the state as 'canceled'."""
    mm_inst = mm.ModelManager()
    mgr = DownloadManager(mm_inst)

    cancel_evt = threading.Event()  # noqa: F841

    def fake_download(model_ref, on_progress=None, cache_dir=None):
        # Simulate a slow download — check cancel between progress calls
        if on_progress:
            on_progress(0, 100, "model.gguf", 1, 1)
            # Sleep so we can cancel
            time.sleep(0.3)
            on_progress(100, 100, "model.gguf", 1, 1)
        return ["/fake/cache/model.gguf"]

    import model_downloader
    monkeypatch.setattr(model_downloader, "download_model", fake_download)

    mgr.start_download("org/repo:model.gguf")
    time.sleep(0.05)  # let it start
    assert mgr.cancel_download("org/repo:model.gguf") is True

    time.sleep(0.5)  # let cancel take effect
    s = mgr.get_state("org/repo:model.gguf")
    assert s["status"] == "canceled"


def test_download_manager_dedupes_pending_state(tmp_path, monkeypatch):
    """A second start while the first download is still 'pending' (no
    progress callback fired yet) must not queue a duplicate thread — two
    threads on the same ref deadlock on the HF repo file lock."""
    mm_inst = mm.ModelManager()
    mgr = DownloadManager(mm_inst)

    call_count = [0]
    release = threading.Event()

    def fake_download(model_ref, on_progress=None, cache_dir=None):
        call_count[0] += 1
        # Stay 'pending': never fire on_progress until released.
        release.wait(timeout=5)
        return ["/fake/cache/model.gguf"]

    import model_downloader
    monkeypatch.setattr(model_downloader, "download_model", fake_download)

    state1 = mgr.start_download("org/repo:model.gguf")
    time.sleep(0.1)  # let the thread start but remain 'pending'
    state2 = mgr.start_download("org/repo:model.gguf")

    assert state1 is state2
    release.set()
    time.sleep(0.2)
    assert call_count[0] == 1


def test_download_manager_returns_existing_state(tmp_path, monkeypatch):
    """Starting a download for an already-downloading ref returns the same state."""
    mm_inst = mm.ModelManager()
    mgr = DownloadManager(mm_inst)

    call_count = [0]

    def fake_download(model_ref, on_progress=None, cache_dir=None):
        call_count[0] += 1
        if on_progress:
            on_progress(1000, 1000, "model.gguf", 1, 1)
        return ["/fake/cache/model.gguf"]

    import model_downloader
    monkeypatch.setattr(model_downloader, "download_model", fake_download)

    state1 = mgr.start_download("org/repo:model.gguf")

    # Give the first download a moment to start
    time.sleep(0.05)

    # Immediately try to start again — should return same state
    state2 = mgr.start_download("org/repo:model.gguf")
    assert state1 is state2 or state2.status == state1.status

    time.sleep(0.2)
    assert call_count[0] == 1  # only one download started


def test_download_manager_get_all_states(tmp_path):
    """get_all_states returns a dict keyed by model_ref."""
    mm_inst = mm.ModelManager()
    mgr = DownloadManager(mm_inst)
    states = mgr.get_all_states()
    assert isinstance(states, dict)


# ── Server endpoints ───────────────────────────────────────────────────────────

def test_server_download_endpoints_registered():
    import model_manager_server as srv

    paths = {getattr(r, "path", None) for r in srv.app.routes}
    assert "/api/download" in paths
    assert "/api/downloads" in paths
    assert "/api/download/cancel" in paths


def test_server_download_post(tmp_path, monkeypatch):
    """POST /api/download starts a download and returns the state."""
    from fastapi.testclient import TestClient
    import model_manager_server as srv

    called = {}
    def fake_start(model_ref):
        called["model"] = model_ref
        from model_manager import DownloadState
        return DownloadState(model_ref=model_ref, download_id="test-123",
                             repo_id=model_ref.split(":")[0])

    monkeypatch.setattr(srv.download_mgr, "start_download", fake_start)

    client = TestClient(srv.app)
    resp = client.post("/api/download", json={"model": "org/repo:file.gguf"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_ref"] == "org/repo:file.gguf"
    assert called["model"] == "org/repo:file.gguf"


def test_server_download_invalid_model(tmp_path):
    """POST /api/download with a non-HF ref returns 400."""
    from fastapi.testclient import TestClient
    import model_manager_server as srv

    client = TestClient(srv.app)
    resp = client.post("/api/download", json={"model": "not-a-repo"})
    assert resp.status_code == 400


def test_server_downloads_get(tmp_path):
    """GET /api/downloads returns all tracked states."""
    from fastapi.testclient import TestClient
    import model_manager_server as srv

    client = TestClient(srv.app)
    resp = client.get("/api/downloads")
    assert resp.status_code == 200
    assert isinstance(resp.json(), dict)


def test_server_download_cancel(tmp_path, monkeypatch):
    """POST /api/download/cancel cancels an in-progress download."""
    from fastapi.testclient import TestClient
    import model_manager_server as srv

    monkeypatch.setattr(srv.download_mgr, "cancel_download", lambda m: True)
    client = TestClient(srv.app)
    resp = client.post("/api/download/cancel", json={"model": "org/repo:file.gguf"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "canceled"


def test_server_download_cancel_no_active(tmp_path, monkeypatch):
    """POST /api/download/cancel with no active download returns 404."""
    from fastapi.testclient import TestClient
    import model_manager_server as srv

    monkeypatch.setattr(srv.download_mgr, "cancel_download", lambda m: False)
    client = TestClient(srv.app)
    resp = client.post("/api/download/cancel", json={"model": "org/repo:file.gguf"})
    assert resp.status_code == 404


def test_server_profiles_include_cached_and_download(tmp_path, monkeypatch):
    """GET /api/profiles includes cached + download state per profile."""
    from fastapi.testclient import TestClient
    import model_manager_server as srv

    client = TestClient(srv.app)
    resp = client.get("/api/profiles")
    assert resp.status_code == 200
    profiles = resp.json()["profiles"]
    assert len(profiles) > 0
    for p in profiles:
        if not p.get("error"):
            assert "cached" in p
            assert "download" in p


# -- auto-pre-download on server startup ----------------------------------

def test_auto_download_config_default():
    """auto_download defaults to True in the default config."""
    assert "auto_download" in mm.DEFAULT_GLOBAL_CONFIG
    assert mm.DEFAULT_GLOBAL_CONFIG["auto_download"] is True


def test_prefetch_starts_downloads_for_uncached(monkeypatch):
    """_prefetch_uncached_models starts downloads for uncached models only."""
    import model_manager_server as srv

    calls = []
    monkeypatch.setattr(srv.mm, "list_profiles", lambda: ["cached-profile", "uncached-profile"])
    monkeypatch.setattr(srv.mm, "load_profile", lambda name: _FakeProfile(name))
    monkeypatch.setattr(srv.mm, "is_model_cached", lambda ref: ref.startswith("cached-"))
    monkeypatch.setattr(srv.download_mgr, "start_download", lambda ref: calls.append(ref))

    srv._prefetch_uncached_models()

    # Only the uncached profile model should have been queued
    assert calls == ["uncached-profile-model"]


class _FakeProfile:
    def __init__(self, name):
        self.name = name
        self.model = f"{name}-model"
        self.cuda_devices = ["0"]
        self.params = {}
        self.dflash2 = False
        self.description = "test"


def test_prefetch_respects_auto_download_off(monkeypatch):
    """When auto_download is False, _startup_prefetch skips prefetch entirely."""
    import model_manager_server as srv

    calls = []
    monkeypatch.setattr(srv.download_mgr, "start_download", lambda ref: calls.append(ref))
    monkeypatch.setitem(srv.mm._config, "auto_download", False)

    import asyncio
    asyncio.new_event_loop().run_until_complete(srv._startup_prefetch())

    assert calls == []


import threading  # noqa: E402 — used by cancel test