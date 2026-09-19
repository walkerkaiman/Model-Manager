"""Poll-path performance tests.

Verifies that endpoints doing subprocess work (nvidia-smi) use plain
``def`` (sync) handlers so FastAPI runs them in a worker thread instead
of blocking the event loop.  All fakes here — nobody touches real GPUs.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path as PPath

sys.path.insert(0, str(PPath(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


# -- helpers --------------------------------------------------------------------

def _handler(path):
    """Return the endpoint callable registered at *path*, or None."""
    import model_manager_server as srv
    for route in srv.app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    return None


# -- sync-handler contract ------------------------------------------------------

def test_gpus_endpoint_is_not_coroutine():
    """``/api/gpus`` shells out to nvidia-smi — must be sync (run in worker)."""
    fn = _handler("/api/gpus")
    assert fn is not None, "route /api/gpus must exist"
    if inspect.iscoroutinefunction(fn):
        pytest.fail("get_gpus endpoint blocks the event loop (subprocess work inside an async handler)")


def test_status_endpoint_is_not_coroutine():
    """``/api/status`` also shells out — same rule."""
    fn = _handler("/api/status")
    assert fn is not None, "route /api/status must exist"
    if inspect.iscoroutinefunction(fn):
        pytest.fail("get_status endpoint blocks the event loop")
