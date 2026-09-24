"""Shared fixtures for Model Manager backend tests.

Adoption isolation: `launch()` now probes /proc for a real llama-server
holding our port (external-adoption feature). A dev box with a live server
would therefore leak machine state into launch-path tests, so every test
gets `_find_external_llama_server` pinned to "none found" by default.

The ORIGINAL implementation is preserved on the class under
`_orig_find_external_llama_server` so adoption-specific tests can opt back
in per-instance (see the `sandbox` fixture in test_external_adoption.py).
"""

import os

import pytest

# Startup prefetch isolation: model_manager_server's startup hook downloads every
# UNCACHED profile model (real HF traffic, GBs). Any TestClient(app) boot would
# kick it off — the suite hung on a live 18 GB pull the first time a shipped
# profile wasn't in the local cache. Set before any test imports the server.
os.environ.setdefault("MODEL_MANAGER_NO_PREFETCH", "1")


@pytest.fixture(autouse=True)
def _no_external_servers(monkeypatch):
    from model_manager import ModelManager

    # Preserve the real implementation once, before stubbing it out.
    if "_orig_find_external_llama_server" not in ModelManager.__dict__:
        setattr(
            ModelManager,
            "_orig_find_external_llama_server",
            ModelManager.__dict__["_find_external_llama_server"],
        )

    def _none(self):
        return None

    monkeypatch.setattr(ModelManager, "_find_external_llama_server", _none)
    yield
