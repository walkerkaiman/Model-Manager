"""Deterministic command parser + HTTP client for Model Manager.

Zero-LLM core of the mm-launch Hermes plugin. Stdlib only. The parser is a
pure function; MMClient talks to the Model Manager FastAPI server so tests
can drive it against a stub http.server.
"""

import difflib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Tuple

# Default matches model-manager.service (:8081). Override with env MM_API_URL.
DEFAULT_BASE_URL = os.environ.get("MM_API_URL", "http://127.0.0.1:8081")

COMMAND_PREFIX = "model"
VERBS_NO_ARG = ("status", "list", "stop", "help")
VERBS_WITH_ARG = ("launch", "switch")

HELP_TEXT = (
    "mm-launch commands (handled instantly, no LLM):\n"
    "  model status            — what is running now\n"
    "  model list              — all profile names\n"
    "  model launch <profile>  — start a profile (refuses if one is running)\n"
    "  model switch <profile>  — stop the current serve, then start it\n"
    "  model stop              — stop the running serve\n"
)


def parse_command(text: str) -> Optional[Tuple[str, Optional[str]]]:
    """(verb, arg) for a recognized command, else None (= let the LLM handle it).

    Grammar: first token must be 'model' (case-insensitive). Unknown second
    tokens return None on purpose so ordinary sentences are never hijacked.
    """
    parts = (text or "").strip().split()
    if len(parts) < 2 or parts[0].lower() != COMMAND_PREFIX:
        return None
    verb = parts[1].lower()
    if verb in VERBS_NO_ARG:
        return (verb, None) if len(parts) == 2 else None
    if verb in VERBS_WITH_ARG:
        if len(parts) != 3:
            return ("usage", verb)
        return (verb, parts[2])
    return None
