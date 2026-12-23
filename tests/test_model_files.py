"""Which files a model ref means, and how much memory they need."""
from __future__ import annotations

import struct

import pytest

import model_files as mf
import model_manager as mm

REPO = ["m-IQ4_K_M.gguf", "m-Q4_K_M.gguf", "m-UD-Q4_K_M.gguf", "mmproj-Q4_K_M.gguf",
        "Q8_0/m-Q8_0-00001-of-00002.gguf", "Q8_0/m-Q8_0-00002-of-00002.gguf"]


@pytest.mark.parametrize("tag,want", [
    ("Q4_K_M", ["m-Q4_K_M.gguf"]),
    ("q4_k_m", ["m-Q4_K_M.gguf"]),
    ("UD-Q4_K_M", ["m-UD-Q4_K_M.gguf"]),
    ("IQ4_K_M", ["m-IQ4_K_M.gguf"]),
    ("Q8_0", REPO[4:]),
    ("Q4_KM", []),
    ("Q4_K", []),
])
def test_quant_tag_picks_one_build(tag, want):
    assert mf.select_gguf(REPO, tag=tag) == want


def test_download_refuses_unknown_quant_instead_of_taking_everything(monkeypatch):
    monkeypatch.setattr(mm, "HfApi", lambda: type("A", (), {"list_repo_files": lambda s, *a, **k: REPO})())
    with pytest.raises(RuntimeError, match="Q4_KM"):
        mm.resolve_download_files("org/repo:Q4_KM")


def test_download_refuses_when_disk_is_too_full(monkeypatch, tmp_path):
    sib = type("S", (), {"rfilename": "m-Q4_K_M.gguf", "size": 50 * mf.GIB})
    info = type("I", (), {"siblings": [sib]})
    monkeypatch.setattr(mm, "HfApi", lambda: type("A", (), {
        "list_repo_files": lambda s, *a, **k: REPO, "model_info": lambda s, *a, **k: info})())
    monkeypatch.setattr(mm.shutil, "disk_usage", lambda p: type("U", (), {"free": 55 * mf.GIB})())
    monkeypatch.setattr(mm, "hf_hub_download", lambda *a, **k: pytest.fail("download started"))
    with pytest.raises(RuntimeError, match="disk"):
        mm.download_model("org/repo:Q4_K_M", cache_dir=tmp_path)


def _snap(root, rev, *names):
    for n in names:
        p = root / "hub/models--org--repo/snapshots" / rev / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 5000)


def test_cached_means_this_quant_and_every_shard(tmp_path):
    _snap(tmp_path, "r1", "m-Q4_K_M.gguf", "Q8_0/m-Q8_0-00001-of-00002.gguf")
    assert mm.is_model_cached("org/repo:Q4_K_M", tmp_path)
    assert not mm.is_model_cached("org/repo:Q5_K_M", tmp_path)
    assert not mm.is_model_cached("org/repo:Q8_0", tmp_path)       # shard 2 missing
    assert not mm.is_model_cached("org/rep:Q4_K_M", tmp_path)      # other repo, same prefix
    _snap(tmp_path, "r2", *REPO[4:])
    assert mm.is_model_cached("org/repo:Q8_0", tmp_path)


# -- memory --------------------------------------------------------------------

def _gguf(path, meta, tensors):
    """Minimal GGUF: metadata + tensors given as {name: bytes}."""
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()  # noqa: E731
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        out += s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + s(v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 7, len(v)) + bytes(v)
        else:
            out += struct.pack("<II", 4, v)
    off = 0
    for name, size in tensors.items():
        out += s(name) + struct.pack("<IQIQ", 1, size, 0, off)
        off += size
    out += b"\0" * (-len(out) % 32) + b"\0" * off
    path.write_bytes(out)
    return path


META = {"general.architecture": "a", "a.block_count": 4, "a.attention.head_count": 8,
        "a.attention.head_count_kv": 2, "a.attention.key_length": 64, "a.attention.value_length": 64}


def test_kv_size_follows_the_layer_layout():
    full = 4 * 32768 * 2 * 128 * 2 / mf.GIB  # 4 layers, 2 heads, k+v=128, f16
    assert mf.kv_cache_gb(META, 32768) == pytest.approx(full)
    assert mf.kv_cache_gb(META, 32768, "q8_0", "q8_0") == pytest.approx(full * 34 / 64)
    hybrid = {**META, "a.attention.recurrent_layers": [True, True, True, False]}
    assert mf.kv_cache_gb(hybrid, 32768) == pytest.approx(full / 4)
    sliding = {**META, "a.attention.sliding_window": 2048, "a.attention.sliding_window_pattern": 4}
    assert mf.kv_cache_gb(sliding, 32768) == pytest.approx(full / 4 * (1 + 3 * 2560 / 32768))
    assert mf.kv_cache_gb({"general.architecture": "a"}, 32768) is None


def test_weights_skip_tensors_kept_in_ram(tmp_path):
    f = _gguf(tmp_path / "m.gguf", META, {"blk.0.w": 64_000, "per_layer_token_embd.weight": 320_000})
    whole = f.stat().st_size / mf.GIB
    assert mf.gpu_weights_gb([f]) == pytest.approx(whole)
    assert mf.gpu_weights_gb([f], "per_layer_token_embd=CPU") == pytest.approx(whole - 320_000 / mf.GIB)


def test_unreadable_header_is_none(tmp_path):
    (tmp_path / "bad.gguf").write_bytes(b"nope")
    assert mf.read_header(tmp_path / "bad.gguf") is None


def test_profile_estimate_uses_the_files(tmp_path, monkeypatch):
    f = _gguf(tmp_path / "m-Q4_K_M.gguf", META, {"blk.0.w": 640_000})
    monkeypatch.setattr(mm, "_cached_model_files", lambda ref, cache_dir=None: [f] if ref == "org/repo-99B:Q4_K_M" else [])
    p = mm.ModelProfile(name="p", model="org/repo-99B:Q4_K_M", params={"-c": "32768", "-ctk": "q8_0", "-ctv": "q8_0"})
    kv = mf.kv_cache_gb(META, 32768, "q8_0", "q8_0")
    assert mm.profile_kv_gb(p.model, p.params) == pytest.approx(kv)
    assert mm.estimate_profile_vram(p) == pytest.approx(mf.gpu_weights_gb([f]) + kv + mm.GPU_OVERHEAD_GB)
    p.params["--no-kv-offload"] = True  # KV lives in RAM: not counted against the card
    assert mm.estimate_profile_vram(p) == pytest.approx(mf.gpu_weights_gb([f]) + mm.GPU_OVERHEAD_GB)
