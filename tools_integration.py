"""Optional tools hosted inside the Model Manager dashboard.

Sculpt Studio (image → Blender clay, repo `blender-image-sculpt`) mounts at
/sculpt/ and uses whatever vision model Model Manager is serving as its AI
sculptor. The repo is found at runtime — never hardcoded:

  1. $SCULPT_STUDIO_REPO
  2. `sculpt_repo:` in config/model_manager.yaml
  3. discovery: a sibling folder (up to 3 levels above this repo) holding
     sculpt_run.py + studio/router.py
Missing repo / import failure = the tool is simply reported unavailable.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional

MARKER = ("sculpt_run.py", "studio/router.py")


def _is_sculpt_repo(p: Path) -> bool:
    return all((p / m).is_file() for m in MARKER)


def find_sculpt_repo(config: dict[str, Any], project_root: Path) -> Optional[Path]:
    for cand in (os.environ.get("SCULPT_STUDIO_REPO"), config.get("sculpt_repo")):
        if cand:
            p = Path(cand).expanduser()
            return p if _is_sculpt_repo(p) else None
    for anc in list(project_root.resolve().parents)[:3]:
        try:
            for d in sorted(anc.iterdir()):
                if d.is_dir() and _is_sculpt_repo(d):
                    return d
        except OSError:
            continue
    return None


def mount_tools(app, config: dict[str, Any], project_root: Path,
                llm_url: Callable[[], str]) -> list[dict[str, Any]]:
    """Mount every available tool; return their descriptors for /api/tools."""
    tools = []
    repo = find_sculpt_repo(config, project_root)
    entry = {"id": "sculpt", "name": "Sculpt Studio", "path": "/sculpt/",
             "description": "Image → native Blender clay sculpt, AI-driven by the loaded vision model",
             "available": False, "repo": str(repo) if repo else None}
    if repo is None:
        entry["reason"] = "blender-image-sculpt repo not found (set SCULPT_STUDIO_REPO)"
    else:
        try:
            if str(repo) not in sys.path:
                sys.path.insert(0, str(repo))
            from studio.router import mount  # type: ignore[import-not-found]
            mount(app, "/sculpt", llm_url=llm_url)
            entry["available"] = True
        except Exception as e:  # noqa: BLE001 — a broken tool must not take the dashboard down
            entry["reason"] = f"{type(e).__name__}: {e}"[:300]
    tools.append(entry)
    return tools
