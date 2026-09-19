"""Server-side download orchestration.

Wraps ``ModelManager.download_model`` in background threads, tracks
progress in a thread-safe registry, and supports cancellation.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from model_manager import (
    DownloadState,
    ModelManager,
    download_model,
    is_model_cached,
    parse_model_ref,
)


class DownloadCanceled(Exception):
    """Raised inside a download thread to abort a canceled download."""


class DownloadManager:
    """Thread-safe registry of model-download states.

    Each download runs in a background thread on a shared pool.  The
    ``on_progress`` callback updates a :class:`DownloadState` that can be
    read concurrently via :meth:`get_state` / :meth:`get_all_states`.
    """

    MAX_WORKERS = 2

    def __init__(self, model_manager: ModelManager):
        self._mm = model_manager
        self._states: dict[str, DownloadState] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=self.MAX_WORKERS, thread_name_prefix="download"
        )
        self._cancel_events: dict[str, threading.Event] = {}

    # --- public API -----------------------------------------------------------

    def start_download(self, model_ref: str) -> DownloadState:
        """Begin downloading *model_ref* in a background thread.

        If a download is already running for this ref the existing
        in-flight state is returned.  If the model is already cached a
        'cached' state is returned immediately.
        """
        with self._lock:
            existing = self._states.get(model_ref)
            # "pending" counts as in-flight too: the status only flips to
            # "downloading" when the first progress callback fires, so
            # deduping on "downloading" alone lets a second start_download
            # for the same ref queue a duplicate thread (two threads then
            # deadlock on the same HF repo file lock).
            if existing and existing.status in ("downloading", "pending"):
                return existing
            if existing and existing.status == "cached":
                return existing

            repo_id = parse_model_ref(model_ref)[0] or model_ref
            state = DownloadState(
                model_ref=model_ref,
                download_id=str(uuid.uuid4()),
                repo_id=repo_id,
                started_at=time.time(),
            )
            self._states[model_ref] = state
            self._cancel_events[model_ref] = threading.Event()

        self._executor.submit(self._run_download, model_ref)
        return state

    def cancel_download(self, model_ref: str) -> bool:
        """Request cancellation. Returns True if a cancellation was signaled."""
        with self._lock:
            state = self._states.get(model_ref)
            cancel_evt = self._cancel_events.get(model_ref)

        if cancel_evt is None:
            return False
        if state is None or state.status not in ("downloading", "pending"):
            return False

        cancel_evt.set()
        with self._lock:
            if state and state.status == "downloading":
                state.status = "canceled"
                state.completed_at = time.time()
        return True

    def get_state(self, model_ref: str) -> Optional[dict]:
        with self._lock:
            state = self._states.get(model_ref)
            return state.to_dict() if state else None

    def get_all_states(self) -> dict[str, dict]:
        with self._lock:
            return {k: v.to_dict() for k, v in self._states.items()}

    def clear_state(self, model_ref: str) -> None:
        """Remove a download state (e.g. after a successful retry)."""
        with self._lock:
            self._states.pop(model_ref, None)
            self._cancel_events.pop(model_ref, None)

    # --- internals ------------------------------------------------------------

    def _run_download(self, model_ref: str) -> None:
        cancel_evt = self._cancel_events.get(model_ref)
        if cancel_evt is None:
            return

        def on_progress(downloaded: int, total: int, filename: str,
                        file_num: int, total_files: int):
            if cancel_evt.is_set():
                raise DownloadCanceled()
            with self._lock:
                state = self._states.get(model_ref)
                if state is None:
                    return
                state.downloaded_bytes = downloaded
                state.total_bytes = total
                if total and total > 0:
                    state.progress = round(downloaded / total * 100, 1)
                state.filename = filename
                state.status = "downloading"

        try:
            paths = download_model(
                model_ref,
                on_progress=on_progress,
                cache_dir=Path(self._mm.cache_dir),
            )
            with self._lock:
                state = self._states.get(model_ref)
                if state is None:
                    return
                if cancel_evt.is_set():
                    state.status = "canceled"
                else:
                    state.status = "cached"
                    state.progress = 100.0
                    state.completed_at = time.time()
                    state.files = [str(Path(p)) for p in paths]
        except DownloadCanceled:
            with self._lock:
                state = self._states.get(model_ref)
                if state:
                    state.status = "canceled"
                    state.completed_at = time.time()
        except Exception as exc:
            with self._lock:
                state = self._states.get(model_ref)
                if state:
                    state.status = "error"
                    state.error = str(exc)
                    state.completed_at = time.time()
