"""mm-launch: deterministic Model Manager commands in the Hermes gateway.

The post_gateway_admission hook consumes messages matching the strict
`model <verb> [arg]` grammar and replies directly — the agent turn is
skipped, so zero tokens are spent and no LLM availability is required.
After a successful launch/switch, a daemon thread watches /api/status and
pushes the load outcome (healthy / died / timeout) to WhatsApp via
`hermes send` — also zero LLM.
"""

import os
import subprocess
import threading

from .mm_client import (
    DEFAULT_BASE_URL,
    LAUNCHING_PREFIX,
    MMClient,
    execute_command,
    parse_command,
    watch_load,
)

_watch_lock = threading.Lock()
_watch_gen = 0  # bumped by every launch/stop: older watchers self-cancel


def _cancel_watchers():
    global _watch_gen
    with _watch_lock:
        _watch_gen += 1


def _notify(text):
    target = os.environ.get("MM_NOTIFY_TARGET", "whatsapp")
    try:
        subprocess.run(
            ["hermes", "send", "--to", target, "-q", text],
            timeout=60, check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass  # notification is best-effort; never crash the gateway


def _start_watcher(client, profile):
    global _watch_gen
    with _watch_lock:
        _watch_gen += 1
        gen = _watch_gen

    def run():
        def cancelled():
            with _watch_lock:
                return gen != _watch_gen

        def log_tail():
            payload, err = client.logs(25)
            if err or not isinstance(payload, dict):
                return []
            return payload.get("lines") or []

        watch_load(client.status, profile, _notify, cancelled=cancelled,
                   log_fn=log_tail, on_fail=lambda: client.stop(force=True))

    threading.Thread(target=run, name="mm-launch-watch", daemon=True).start()


def _handle(session_key, platform, source, message_id, text, **kwargs):
    parsed = parse_command(text or "")
    if parsed is None:
        return None  # ordinary agent turn
    action, arg = parsed
    try:
        client = MMClient(os.environ.get("MM_API_URL", DEFAULT_BASE_URL))
        if action == "stop":
            _cancel_watchers()  # an explicit stop ends any pending load watch
        reply = execute_command(client, action, arg)
        if action in ("launch", "switch") and reply.startswith(LAUNCHING_PREFIX):
            _start_watcher(client, arg)
    except Exception as e:  # fail-closed for recognized commands: never leak
        reply = f"mm-launch error: {type(e).__name__}: {e}"    # to the LLM
    return {"action": "handled", "reply": reply}


def register(ctx):
    ctx.register_hook("post_gateway_admission", _handle)
