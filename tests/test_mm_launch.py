"""Tests for mm-launch's zero-LLM command core (whatsapp_plugin/mm-launch/mm_client.py)."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent / "whatsapp_plugin" / "mm-launch"),
)

import mm_client  # noqa: E402


# ---- parser ----------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("model status", ("status", None)),
    ("Model LIST", ("list", None)),
    ("  model stop  ", ("stop", None)),
    ("model help", ("help", None)),
    ("model launch qwen3.8-27b-swift", ("launch", "qwen3.8-27b-swift")),
    ("model switch inkling-2-mini-iq4nl", ("switch", "inkling-2-mini-iq4nl")),
    ("model launch", ("usage", "launch")),
    ("model switch a b", ("usage", "switch")),
    ("hello there", None),
    ("model the data differently", None),   # unknown verb → normal LLM turn
    ("please model status for me", None),   # prefix must be the first token
])
def test_parse_command(text, expected):
    assert mm_client.parse_command(text) == expected
