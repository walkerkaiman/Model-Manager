#!/usr/bin/env python3
"""Model Manager for llama.cpp serve.

Entry point for the Model Manager CLI tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

from model_manager_cli import app


if __name__ == "__main__":
    app()
