"""mm-launch: deterministic Model Manager commands in the Hermes gateway.

The post_gateway_admission hook consumes messages matching the strict
`model <verb> [arg]` grammar and replies directly — the agent turn is
skipped, so zero tokens are spent and no LLM availability is required.
"""

import os

from .mm_client import DEFAULT_BASE_URL, MMClient, execute_command, parse_command


def _handle(session_key, platform, source, message_id, text, **kwargs):
    parsed = parse_command(text or "")
    if parsed is None:
        return None  # ordinary agent turn
    action, arg = parsed
    try:
        client = MMClient(os.environ.get("MM_API_URL", DEFAULT_BASE_URL))
        reply = execute_command(client, action, arg)
    except Exception as e:  # fail-closed for recognized commands: never leak
        reply = f"mm-launch error: {type(e).__name__}: {e}"    # to the LLM
    return {"action": "handled", "reply": reply}


def register(ctx):
    ctx.register_hook("post_gateway_admission", _handle)
