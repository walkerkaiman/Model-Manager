"""The server port must be configurable via the MODEL_MANAGER_PORT env var.

The web UI's documented port (8081) is a default, not a hardwired value —
ops tooling (systemd units, scripts) needs to relocate the service without
editing source.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_manager_server  # noqa: E402


def test_resolve_port_defaults_to_8081(monkeypatch):
    """resolve_port() defaults to 8081 when MODEL_MANAGER_PORT is unset."""
    monkeypatch.delenv("MODEL_MANAGER_PORT", raising=False)
    assert model_manager_server.resolve_port() == 8081


def test_resolve_port_honors_env(monkeypatch):
    """resolve_port() returns MODEL_MANAGER_PORT when set."""
    monkeypatch.setenv("MODEL_MANAGER_PORT", "9321")
    assert model_manager_server.resolve_port() == 9321


def test_main_launches_on_env_port(monkeypatch):
    """main() starts uvicorn on the port from MODEL_MANAGER_PORT."""
    monkeypatch.setenv("MODEL_MANAGER_PORT", "9322")
    seen = {}

    def fake_uvicorn_run(app, host, port):
        seen["port"] = port
        seen["host"] = host

    monkeypatch.setattr(model_manager_server.uvicorn, "run", fake_uvicorn_run)
    model_manager_server.main()

    assert seen["port"] == 9322
    assert seen["host"] == "127.0.0.1"
