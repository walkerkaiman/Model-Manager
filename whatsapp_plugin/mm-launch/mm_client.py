"""Deterministic command parser + HTTP client for Model Manager.

Zero-LLM core of the mm-launch Hermes plugin. Stdlib only. The parser is a
pure function; MMClient talks to the Model Manager FastAPI server so tests
can drive it against a stub http.server.
"""

import difflib
import json
import time
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Tuple

# Default matches model-manager.service (:8081). Override with env MM_API_URL.
DEFAULT_BASE_URL = os.environ.get("MM_API_URL", "http://127.0.0.1:8081")

COMMAND_PREFIX = "model"
VERBS_NO_ARG = ("status", "list", "stop", "help", "aliases")
VERBS_WITH_ARG = ("launch", "switch", "alias", "unalias")

# Short-name aliases, user-editable from WhatsApp (`model alias <short> <profile>`).
ALIAS_FILE = Path(os.environ.get(
    "MM_ALIASES_FILE", str(Path(__file__).resolve().parent / "aliases.json")))

HELP_TEXT = (
    "mm-launch commands (handled instantly, no LLM):\n"
    "  model status            — what is running now\n"
    "  model list              — all profile names\n"
    "  model launch <profile>  — start a profile (refuses if one is running)\n"
    "  model switch <profile>  — stop the current serve (fully), then start it\n"
    "  model stop              — stop the running serve\n"
    "  model logs [n]          — tail the current serve log (default 60 lines)\n"
    "  <profile> may be shortened: any unique piece of the name matches\n"
    "    (e.g. 'model switch flash', 'model switch 35b', 'model switch vl')\n"
    "  model aliases           — show your short names\n"
    "  model alias <s> <prof>  — map short name s to a profile\n"
    "  model unalias <s>       — remove a short name\n"
)


def load_aliases(path=None):
    try:
        data = json.loads((path or ALIAS_FILE).read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}


def save_aliases(mapping, path=None):
    (path or ALIAS_FILE).write_text(
        json.dumps(mapping, indent=2, sort_keys=True) + "\n")


def resolve_profile(query, names, aliases):
    """-> (name, None) | (None, error_text). exact > alias > unique substring."""
    if query in names:
        return query, None
    q = (query or "").lower()
    for short, name in aliases.items():
        if short.lower() == q and name in names:
            return name, None
    hits = [n for n in names if q in n.lower()]
    if len(hits) == 1:
        return hits[0], None
    if len(hits) > 1:
        return None, (f"ambiguous '{query}': {', '.join(sorted(hits))} — "
                      "add letters, or shorten it for good: model alias <short> <profile>")
    close = difflib.get_close_matches(q, [n.lower() for n in names], n=3, cutoff=0.4)
    alias_hits = [k for k in aliases if q in k.lower()]
    hint = f" did you mean: {', '.join(close + alias_hits)}?" if (close or alias_hits) else ""
    return None, f"unknown profile '{query}'.{hint} See: model list"


def parse_command(text: str) -> Optional[Tuple[str, Optional[str]]]:
    """(verb, arg) for a recognized command, else None (= let the LLM handle it).

    Grammar: first token must be 'model' (case-insensitive). Unknown second
    tokens return None on purpose so ordinary sentences are never hijacked.
    """
    parts = (text or "").strip().split()
    if len(parts) < 2 or parts[0].lower() != COMMAND_PREFIX:
        return None
    verb = parts[1].lower()
    if verb == "logs":  # optional single arg = line count
        if len(parts) == 2:
            return ("logs", None)
        if len(parts) == 3:
            return ("logs", parts[2])
        return None
    if verb in VERBS_NO_ARG:
        return (verb, None) if len(parts) == 2 else None
    if verb == "alias":
        if len(parts) < 4:
            return ("usage", verb)
        return ("alias", " ".join(parts[2:]))
    if verb in VERBS_WITH_ARG:
        if len(parts) != 3:
            return ("usage", verb)
        return (verb, parts[2])
    return None


# A model that ignores the polite signal takes up to ~35 s to stop for real.
STOP_TIMEOUT_S = 60.0


class MMClient:
    """Minimal stdlib HTTP client for the Model Manager FastAPI API."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, body=None, timeout=None):
        """-> (payload, None) or (None, error_string). Never raises."""
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            self.base_url + path, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8")), None
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                detail = json.loads(raw).get("detail", raw)
            except ValueError:
                detail = raw or str(e)
            return None, f"{method} {path} -> HTTP {e.code}: {detail}"
        except (urllib.error.URLError, OSError, ValueError) as e:
            return None, f"Model Manager API unreachable at {self.base_url} ({e})"

    def status(self):
        return self._request("GET", "/api/status")

    def profiles(self):
        """-> (list-of-profile-dicts, None). Server wraps as {"profiles": [...]}."""
        payload, err = self._request("GET", "/api/profiles")
        if err:
            return None, err
        if isinstance(payload, dict):
            payload = payload.get("profiles", [])
        return payload, None

    def profile(self, name):
        return self._request("GET", "/api/profiles/" + urllib.parse.quote(name))

    def launch(self, profile, task=None):
        body = {"profile": profile}
        if task:
            body["task"] = task
        return self._request("POST", "/api/launch", body)

    def switch(self, profile, task=None):
        """Atomic stop-then-launch server-side. Never stacks two servers on
        the port: stop() quiesces fully and launch() refuses on a busy port
        (409) — the 2026-11-22 double-load can't happen through this call."""
        body = {"profile": profile}
        if task:
            body["task"] = task
        return self._request("POST", "/api/switch", body, timeout=STOP_TIMEOUT_S)

    def stop(self, force=False):
        return self._request("POST", "/api/stop" + ("?force=true" if force else ""),
                             timeout=STOP_TIMEOUT_S)

    def logs(self, lines: int = 60):
        return self._request("GET", f"/api/logs?lines={int(lines)}")


def execute_command(client: "MMClient", action: str, arg: Optional[str]) -> str:
    """Deterministic reply for a parsed command. Never raises."""
    if action == "help":
        return HELP_TEXT
    if action == "usage":
        return f"usage: model {arg} <profile-name>  — see: model help"

    if action == "status":
        st, err = client.status()
        if err:
            return err
        if st.get("running"):
            task = f" [{st['task']}]" if st.get("task") else ""
            return (f"running: {st.get('profile')}{task} "
                    f"(pid {st.get('pid')}, port {st.get('port')}, "
                    f"healthy={st.get('healthy')}, engine={st.get('engine')})")
        return "stopped: nothing running"

    if action == "list":
        profs, err = client.profiles()
        if err:
            return err
        names = sorted(p["name"] for p in profs)
        out = f"profiles ({len(names)}):\n" + "\n".join(names)
        al = load_aliases()
        if al:
            out += "\naliases: " + ", ".join(
                f"{k} \u2192 {v}" for k, v in sorted(al.items()))
        return out

    if action == "aliases":
        al = load_aliases()
        if not al:
            return "no aliases yet — create: model alias <short> <profile>"
        return "aliases:\n" + "\n".join(f"{k} \u2192 {v}" for k, v in sorted(al.items()))

    if action == "alias":
        parts = (arg or "").split()
        if len(parts) != 2:
            return "usage: model alias <short-name> <profile>"
        short, query = parts
        profs, err = client.profiles()
        if err:
            return err
        target, err = resolve_profile(query, [p["name"] for p in profs], load_aliases())
        if err:
            return err
        al = load_aliases()
        al[short] = target
        save_aliases(al)
        return f"alias '{short}' \u2192 {target}"

    if action == "unalias":
        al = load_aliases()
        if arg not in al:
            return f"no alias '{arg}'. See: model aliases"
        del al[arg]
        save_aliases(al)
        return f"unaliased '{arg}'"

    if action == "stop":
        r, err = client.stop()
        if err:
            return err
        return "stopped" if r.get("status") == "stopped" else "not running"

    if action == "logs":
        n = int(arg) if (arg and arg.isdigit()) else 60
        n = max(1, min(n, 500))
        payload, err = client.logs(n)
        if err or not isinstance(payload, dict):
            return err or "log read failed"
        if not payload.get("exists"):
            return f"no serve log yet at {payload.get('path')}"
        tail = payload.get("lines") or []
        text = (f"log {payload.get('path')} — last {len(tail)} lines:\n"
                + "\n".join(tail))
        if len(text) > 1800:  # keep WhatsApp messages sane; the END is what matters
            text = "…(older lines cut)…\n" + text[-1770:]
        return text

    # launch / switch — resolve short names BEFORE touching anything
    profs, err = client.profiles()
    if err:
        return err
    target, err = resolve_profile(arg, [p["name"] for p in profs], load_aliases())
    if err:
        return err

    prof, _ = client.profile(target)
    task = None
    if prof and (prof.get("tasks") or {}):
        task = prof.get("default_task") or sorted(prof["tasks"])[0]  # as the CLI does

    if action == "launch":
        st, _ = client.status()
        if st and st.get("running"):
            return (f"already running {st.get('profile')} — "
                    f"use 'model switch {target}' to swap it out")
    if action == "switch":
        # One atomic server-side call: it validates the target, stops the
        # current serve for real (process reaped + port freed), then launches.
        # The old stop()+launch() pair could stack two models on one port
        # when stop() found no PID file while a serve was still live.
        r, err = client.switch(target, task)
        if err:
            return f"switch failed: {err}"
        r = r or {}
        if r.get("status") == "already_running":
            return f"already running (pid {r.get('pid')}) — could not stop it"
        suffix = f" [task {task}]" if task else ""
        prev = " (stopped previous serve)" if r.get("stopped_previous") else ""
        return (f"{LAUNCHING_PREFIX}{target}{suffix}{prev} (pid {r.get('pid')}); model load takes "
                "minutes. Watch with: model status")

    r, err = client.launch(target, task)
    if err:
        return f"launch failed: {err}"
    r = r or {}
    if r.get("status") == "already_running":
        return f"already running (pid {r.get('pid')}) — use 'model switch {target}'"
    suffix = f" [task {task}]" if task else ""
    return (f"{LAUNCHING_PREFIX}{target}{suffix} (pid {r.get('pid')}); model load takes "
            "minutes. Watch with: model status")


LOAD_MSG_FAILED = "❌ %s failed to load — serve process exited before becoming healthy."
LAUNCHING_PREFIX = "launching "  # shared: execute_command produces, hook detects
WATCH_INTERVAL_S = 5.0
WATCH_TIMEOUT_S = 900.0


def watch_load(status_fn, profile, notify, *, interval=WATCH_INTERVAL_S,
               timeout=WATCH_TIMEOUT_S, sleep=time.sleep,
               monotonic=time.monotonic, cancelled=None, log_fn=None,
               on_fail=None):
    """Poll status_fn()->(payload, err) until the launched profile resolves.

    Calls notify(text) exactly once on a terminal outcome. Returns the
    outcome string: loaded | process_died | superseded | timeout |
    api_unreachable | cancelled. Never raises from polling itself.

    log_fn (optional) -> list[str]: on FAILURE outcomes its lines are appended
    to the push, so a died/timeout message already carries the crash trace.

    on_fail (optional) callable: invoked (never raising) right BEFORE the
    notify on died/timeout outcomes, so the caller can clear a stuck serve
    process before the user reads the failure push and retries.
    """
    def _fail(base):
        if log_fn is None:
            return base
        try:
            tail = list(log_fn() or [])
        except Exception:
            tail = []  # diagnosis attach must never break the push
        if not tail:
            return base
        return base + "\ndetails (log tail):\n" + "\n".join(tail[-15:])

    def _clear_stuck():
        if on_fail is None:
            return
        try:
            on_fail()
        except Exception:
            pass  # clearing is best-effort; the outcome push still goes out

    deadline = monotonic() + timeout
    errors = 0
    downs = 0
    while True:
        sleep(interval)
        if cancelled and cancelled():
            return "cancelled"
        try:
            payload, err = status_fn()
        except Exception as e:  # polling must never raise
            payload, err = None, str(e)
        if err or not isinstance(payload, dict):
            errors += 1
            if errors >= 3:
                notify(_fail(f"❌ {profile}: Model Manager API unreachable — "
                             "load status unknown. Check the model-manager service."))
                return "api_unreachable"
            continue
        errors = 0
        failure = payload.get("failure")  # a launch clears it, so this one is ours
        if failure:
            back = failure.get("recovered")
            notify(f"❌ {failure.get('profile')} failed: {failure.get('reason')}"
                   + (f"\nBrought back {back}." if back else ""))
            return "process_died"
        if payload.get("running"):
            downs = 0
            if payload.get("healthy"):
                notify(f"✅ {payload.get('profile')} loaded — healthy "
                       f"(pid {payload.get('pid')}, port {payload.get('port')})")
                return "loaded"
        else:
            downs += 1
            if downs >= 2:  # momentary blip right after launch is not a death
                _clear_stuck()
                notify(_fail(LOAD_MSG_FAILED % profile))
                return "process_died"
        if monotonic() >= deadline:
            _clear_stuck()  # free the port before the retry lands
            notify(_fail(f"⏱ {profile} not healthy after {int(timeout // 60)} min — "
                         "stopped it; resend the command to retry, or check the "
                         "Model Manager dashboard."))
            return "timeout"
