"""Turn a dead model's log and exit code into one plain sentence."""
from __future__ import annotations

import re
import signal
from typing import Optional

# "0.23.767.257 E ggml_...: message": llama.cpp's timestamp and level
_STAMP = re.compile(r"^\d+(?:\.\d+)+\s+")
_ERROR = re.compile(r"^(E\s|error\b|terminate called|\w*(Error|Exception):|\[strata\].*\berror\b)", re.IGNORECASE)
_HARMLESS = "this warning is normal"
_ASKED_TO_STOP = re.compile(r"cleaning up before exit|\[strata\] stopping")


def was_asked_to_stop(lines: list[str], returncode: Optional[int], ran: bool) -> bool:
    """Ended by Ctrl+C / SIGTERM (someone wanted it gone) rather than by crashing.

    The log only tells for a model that was up: a failed load tidies up too.
    """
    return returncode in (-signal.SIGTERM, -signal.SIGINT) or (
        ran and any(_ASKED_TO_STOP.search(ln) for ln in lines[-40:]))


def explain(lines: list[str], returncode: Optional[int], engine: str = "", cards: Optional[list[str]] = None) -> str:
    """Why the model died. The first real error counts: later ones are its echoes."""
    text = [_STAMP.sub("", ln).strip() for ln in lines]
    whole = "\n".join(text)

    m = re.search(r"invalid argument: (\S+)", whole)
    if m:
        return f"This engine doesn't know the option {m.group(1)}. Engine: {engine or 'unknown'}"
    m = re.search(r"unknown model architecture: '([^']+)'", whole)
    if m:
        return f"This engine is too old for the model (it doesn't know '{m.group(1)}'). Engine: {engine or 'unknown'}"
    if "chat template parsing error" in whole:
        return f"This engine can't read the model's chat template; a newer engine may. Engine: {engine or 'unknown'}"
    m = re.search(r"allocating ([\d.]+) MiB on device (\d+).*out of memory", whole)
    if m:
        # The engine numbers only the cards it was given.
        index = int(m.group(2))
        card = cards[index] if cards and index < len(cards) else str(index)
        return f"Not enough free memory on GPU {card}: it needed another {float(m.group(1)) / 1024:.1f} GB."
    if re.search(r"^(?!W ).*(out of memory|unable to allocate \S+ buffer)", whole, re.MULTILINE | re.IGNORECASE):
        return "Not enough GPU memory."

    for line in text:
        if _ERROR.match(line) and _HARMLESS not in line:
            return re.sub(r"^E\s+", "", line)[:300]
    if returncode == -signal.SIGKILL:
        return "Killed from outside, often because the PC ran out of memory (RAM)."
    if returncode is not None and returncode < 0:
        return f"Crashed ({signal.Signals(-returncode).name})."
    return "Stopped without an error message."
