"""Shared server state: the app database, event bus, agent processes, and credentials.

Route modules import what they need from here, so ``main.py`` and the
routers in ``routes_*.py`` all work on the same objects.
"""

from __future__ import annotations

import os
import platform
import threading
import time
from typing import Any

from fastapi import HTTPException

from . import alerts, cryozeta_bridge, guides, pricing, relion_bridge
from .config import (
    APP_DB_PATH,
    DEFAULT_MODELING_MODEL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_RECONSTRUCTION_MODEL,
    HARNESS_SESSION_DB,
    ensure_directories,
)
from .credentials import Credentials
from .delivery import Deliveries
from .events import EventBus
from .processes import TURN_STATES, ProcessManager
from .store import AppStore, NotFound
from .trace import HarnessTraceReader, TraceError
from ..version import VERSION

ensure_directories()

store = AppStore(APP_DB_PATH)
# No agent has survived a server stop, so nothing can still be working or paused.
store.settle_unfinished_sessions(TURN_STATES)
bus = EventBus()
trace_reader = HarnessTraceReader(HARNESS_SESSION_DB)
credentials = Credentials()
# Set by serve.py when the server starts to shut down, so long-lived streams
# end on their own instead of holding the shutdown up.
shutting_down = threading.Event()

MODELING_EVENT_KINDS = {"reasoning", "tool_call", "tool_output", "answer", "error"}
# Events that show an agent worked in a modeling session.
MODELING_WORK_KINDS = ("tool_call", "reasoning", "answer")
VIEW_ONLY_MESSAGE = (
    "This session was made with an earlier version of CryoPilot and can only be viewed. "
    "Start a new modeling session in this project to continue; it uses the same files."
)
REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
# The reconstruction agent also runs without reasoning ("none").
RECONSTRUCTION_EFFORTS = ("none", *REASONING_EFFORTS)
DEFAULT_MODELING_EFFORT = "high"
DEFAULT_MODELING_MAX_TURNS = 500
SYSTEM = platform.system()
# The reconstruction agent reads and writes CryoSPARC project files directly,
# so it runs only on the Linux machine where CryoSPARC is installed.
# CRYOPILOT_ALLOW_RECONSTRUCTION=1 allows it elsewhere, for development against
# a CryoSPARC instance whose project folders are mounted locally.
RECONSTRUCTION_SUPPORTED = SYSTEM == "Linux" or os.environ.get("CRYOPILOT_ALLOW_RECONSTRUCTION") == "1"


# ---------------------------------------------------------------- helpers
# Seconds for the RELION check when a session starts.
RELION_CHECK_TIMEOUT = 60


def api_error(status: int, message: str, **extra: Any) -> HTTPException:
    return HTTPException(status_code=status, detail={"message": message, **extra})


def require_project(project_id: str) -> dict[str, Any]:
    try:
        return store.get_project(project_id)
    except NotFound as exc:
        raise api_error(404, str(exc))


def require_session(session_id: str) -> dict[str, Any]:
    try:
        return store.get_session(session_id)
    except NotFound as exc:
        raise api_error(404, str(exc))


# --------------------------------------------------------------- settings
def defaults() -> dict[str, Any]:
    saved = store.get_setting("defaults", {}) or {}
    return {
        "reconstruction_model": saved.get("reconstruction_model") or DEFAULT_RECONSTRUCTION_MODEL,
        "reconstruction_effort": saved.get("reconstruction_effort") or DEFAULT_REASONING_EFFORT,
        "modeling_model": saved.get("modeling_model") or DEFAULT_MODELING_MODEL,
        "modeling_effort": saved.get("modeling_effort") or DEFAULT_MODELING_EFFORT,
        "modeling_max_turns": int(saved.get("modeling_max_turns") or DEFAULT_MODELING_MAX_TURNS),
        "spending_limit_usd": saved.get("spending_limit_usd"),
    }


def experimental_settings() -> dict[str, Any]:
    """Experimental features. Turned on, reconstruction sessions started from now
    on get web search and page reading (reconstruction_agent/web_tools.py)."""

    saved = store.get_setting("experimental", {}) or {}
    return {"enabled": bool(saved.get("enabled"))}


def relion_settings() -> dict[str, Any]:
    """RELION for the reconstruction agent. "Use RELION" is on until the user
    turns it off. With it on, a reconstruction session that starts on a computer
    with RELION can run RELION jobs (reconstruction_agent/relion_runner.py) with
    this setup command, work folder, and GPUs. Only the saved values are read
    here; ``relion_for_new_session`` and Settings run the installation check."""

    saved = store.get_setting("relion", {}) or {}
    return {
        "enabled": bool(saved.get("enabled", True)),
        "setup": str(saved.get("setup") or ""),
        "workdir": str(saved.get("workdir") or ""),
        "gpus": list(saved.get("gpus") or []),
    }


def relion_for_new_session() -> dict[str, Any] | None:
    """The RELION setting that a new reconstruction session records, or None
    when the session runs without RELION: "Use RELION" is off, or RELION is not
    installed here. A saved setup command that does not give RELION is a fault
    in the setting, so it stops the start with a message. It runs a login
    shell: call it off the event loop."""

    relion = relion_settings()
    if not relion["enabled"]:
        return None
    check = relion_bridge.check_installation(relion["setup"], timeout=RELION_CHECK_TIMEOUT)
    if check["ok"]:
        return relion
    if relion["setup"]:
        raise api_error(
            400,
            f"The RELION setup command in Settings did not give RELION. {check['error']} "
            "Correct the command, or turn off Use RELION.",
            setup="relion",
        )
    return None


def processing_guide() -> str:
    return guides.normalize(store.get_setting("processing_guide", guides.DEFAULT_GUIDE))


def openai_key() -> str:
    return credentials.get("openai_api_key")


def require_openai_key() -> None:
    if not openai_key():
        raise api_error(400, "Add your OpenAI API key in Settings before starting an agent.", setup="openai")


def anthropic_key() -> str:
    return credentials.get("anthropic_api_key")


def gemini_key() -> str:
    return credentials.get("gemini_api_key")


def require_model_key(provider: str | None) -> None:
    """The API key a session's provider needs. Ollama needs none; a run without
    a recorded provider ran on OpenAI."""

    if provider == "ollama":
        return
    if provider == "anthropic":
        if not anthropic_key():
            raise api_error(400, "Add your Anthropic API key in Settings to run a Claude model.", setup="anthropic")
        return
    if provider == "gemini":
        if not gemini_key():
            raise api_error(400, "Add your Gemini API key in Settings to run a Gemini model.", setup="gemini")
        return
    require_openai_key()


def cryosparc_settings() -> dict[str, Any]:
    saved = store.get_setting("cryosparc", {}) or {}
    url = saved.get("url") or os.environ.get("CRYOSPARC_BASE_URL") or "http://localhost:61000"
    email = saved.get("email") or os.environ.get("CRYOSPARC_EMAIL") or ""
    return {
        "url": url,
        "email": email,
        "password_set": credentials.is_set("cryosparc_password"),
        "verified_at": saved.get("verified_at"),
    }


def cryosparc_credentials(required: bool = True) -> tuple[str, str, str] | None:
    settings = cryosparc_settings()
    password = credentials.get("cryosparc_password")
    if not settings["email"] or not password:
        if not required:
            return None
        raise api_error(400, "Sign in to CryoSPARC in Settings first.", setup="cryosparc")
    return settings["url"], settings["email"], password


def cryozeta_settings() -> dict[str, Any]:
    """Where CryoZeta runs: the EM server (the default, with its sign-in), a
    CryoZeta installation on this computer, or one on another computer over SSH,
    with the GPUs it may use and the ColabFold server it gets MSAs from. "ready"
    says whether modeling can submit. The SSH computer is not contacted here: its
    readiness is the last Check of the same host, folder and Python."""

    saved = store.get_setting("cryozeta", {}) or {}
    base_url = saved.get("base_url") or os.environ.get("CRYOZETA_BASE_URL") or cryozeta_bridge.DEFAULT_BASE_URL
    username = saved.get("username") or os.environ.get("CRYOZETA_USERNAME") or ""
    password_set = credentials.is_set("cryozeta_password")
    mode = saved.get("mode") if saved.get("mode") in ("local", "remote") else "server"
    local_path = saved.get("local_path") or ""
    local = cryozeta_bridge.check_installation(local_path) if mode == "local" or local_path else None
    remote_host = saved.get("remote_host") or ""
    remote_path = saved.get("remote_path") or ""
    remote_python = saved.get("remote_python") or cryozeta_bridge.DEFAULT_PYTHON
    remote_setup = saved.get("remote_setup") or ""
    remote_check = saved.get("remote_check")
    if remote_check and remote_check.get("for") != [remote_host, remote_path, remote_python, remote_setup]:
        remote_check = None
    ready = {
        "local": bool(local and local["ok"]),
        "remote": bool(remote_check and remote_check.get("ok")),
        "server": bool(username and password_set),
    }[mode]
    return {
        "base_url": base_url,
        "username": username,
        "password_set": password_set,
        "verified_at": saved.get("verified_at"),
        "mode": mode,
        "local_path": local_path,
        "local_gpus": list(saved.get("local_gpus") or []),
        "msa_server": saved.get("msa_server") or cryozeta_bridge.DEFAULT_MSA_SERVER,
        "local": local,
        "remote_host": remote_host,
        "remote_path": remote_path,
        "remote_gpus": list(saved.get("remote_gpus") or []),
        "remote_workdir": saved.get("remote_workdir") or cryozeta_bridge.DEFAULT_WORKDIR,
        "remote_python": remote_python,
        "remote_setup": remote_setup,
        "remote": remote_check,
        "ready": ready,
    }


def cryozeta_credentials() -> tuple[str, str, str]:
    settings = cryozeta_settings()
    password = credentials.get("cryozeta_password")
    if not settings["username"] or not password:
        raise api_error(400, "Sign in to the EM server (CryoZeta) in Settings first.", setup="cryozeta")
    return settings["base_url"], settings["username"], password


def driver_env(
    agent: str, *, provider: str | None = None, guide: str | None = None, web_tools: bool = False, relion: dict[str, Any] | None = None
) -> dict[str, str]:
    """Environment handed to an agent process: the API keys and the account
    that agent uses (CryoSPARC for reconstruction, CryoZeta for modeling).
    ``relion`` is a session's own RELION setting. Empty values are not exported."""

    if provider == "ollama":
        from .routes_ollama import driver_settings
        env = {"CRYOPILOT_OLLAMA": driver_settings()}
    else:
        env = {"OPENAI_API_KEY": openai_key(), "ANTHROPIC_API_KEY": anthropic_key(), "GEMINI_API_KEY": gemini_key()}
    if agent == "reconstruction":
        cryosparc = cryosparc_settings()
        env.update(
            {
                "CRYOSPARC_BASE_URL": cryosparc["url"],
                "CRYOSPARC_EMAIL": cryosparc["email"],
                "CRYOSPARC_PASSWORD": credentials.get("cryosparc_password"),
            }
        )
    else:
        cryozeta = cryozeta_settings()
        env.update(
            {
                "CRYOZETA_BASE_URL": cryozeta["base_url"],
                "CRYOZETA_USERNAME": cryozeta["username"],
                "CRYOZETA_PASSWORD": credentials.get("cryozeta_password"),
                # New jobs follow the mode; jobs already submitted are found by
                # their "local-" or "remote-" IDs whatever the mode is now.
                "CRYOZETA_MODE": cryozeta["mode"],
                "CRYOZETA_LOCAL_PATH": cryozeta["local_path"],
                "CRYOZETA_LOCAL_GPUS": ",".join(str(gpu) for gpu in cryozeta["local_gpus"]),
                "CRYOZETA_MSA_SERVER": cryozeta["msa_server"],
                "CRYOZETA_REMOTE_HOST": cryozeta["remote_host"],
                "CRYOZETA_REMOTE_PATH": cryozeta["remote_path"],
                "CRYOZETA_REMOTE_GPUS": ",".join(str(gpu) for gpu in cryozeta["remote_gpus"]),
                "CRYOZETA_REMOTE_WORKDIR": cryozeta["remote_workdir"],
                "CRYOZETA_REMOTE_PYTHON": cryozeta["remote_python"],
                "CRYOZETA_REMOTE_SETUP": cryozeta["remote_setup"],
                "CRYOPILOT_VERSION": VERSION,
            }
        )
    if guide:
        env["CRYOEM_GUIDE"] = guides.normalize(guide)
    if agent == "reconstruction":
        # Set either way, so a value exported where the server started cannot turn it on.
        env["CRYOPILOT_WEB_TOOLS"] = "1" if web_tools else "0"
        # The same for RELION. Its other three names are dropped from the
        # inherited environment (processes.MANAGED_ENV), so an empty value here stays empty.
        use_relion = bool(relion and relion.get("enabled"))
        relion = relion if use_relion else {}
        env[relion_bridge.ENV_FLAG] = "1" if use_relion else "0"
        env[relion_bridge.ENV_SETUP] = str(relion.get("setup") or "")
        env[relion_bridge.ENV_DIR] = str(relion.get("workdir") or "")
        env[relion_bridge.ENV_GPUS] = ",".join(str(gpu) for gpu in relion.get("gpus") or [])
    return env


# ------------------------------------------------------------------ usage
def parse_spending_limit(value: Any) -> float | None:
    """A spending limit from a form: dollars above zero, or nothing for no limit."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        limit = float(value)
    except (TypeError, ValueError):
        raise ValueError("The spending limit must be an amount in dollars.")
    if not 0 < limit < 1_000_000:
        raise ValueError("The spending limit must be more than $0.")
    return round(limit, 2)


def local_model(session: dict[str, Any]) -> str | None:
    """Resolve both agents, including reconstruction sessions attached from the CLI."""
    config = session.get("config") or {}
    agent = config.get("agent") or config
    if config.get("imported") and not agent.get("model") and session.get("harness_session_id"):
        try:
            agent = trace_reader.session(session["harness_session_id"])
        except TraceError:
            return None
    model = agent.get("model")
    if pricing.is_free(model, agent.get("provider")):
        from .manifests import ollama_client
        return model or ollama_client.DEFAULT_MODEL
    return None


def usage_view(session: dict[str, Any]) -> dict[str, Any]:
    """What a session has used so far, its estimated cost, and its spending limit."""

    rows = store.session_usage(session["id"])
    cost = sum(row["cost_usd"] for row in rows)
    unpriced = [row["model"] for row in rows if row["unpriced_requests"]]
    local = local_model(session) is not None
    limit = None if local else (session.get("config") or {}).get("spending_limit_usd")
    return {
        "local": local,
        "requests": sum(row["requests"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "cached_tokens": sum(row["cached_tokens"] for row in rows),
        "cache_write_tokens": sum(row["cache_write_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "cost_usd": cost,
        "models": rows,
        # Models without a listed price; the cost above leaves them out.
        "unpriced_models": unpriced,
        "limit_usd": limit,
        "over_limit": limit is not None and cost >= limit,
        "prices_as_of": pricing.PRICES_AS_OF,
    }


def require_within_limit(session: dict[str, Any]) -> None:
    """Refuse to start more work on a session that has reached its spending limit."""

    usage = usage_view(session)
    if usage["over_limit"]:
        raise api_error(
            409,
            f"This session has used about ${usage['cost_usd']:.2f} of its ${usage['limit_usd']:.2f} spending limit. Raise the limit to continue.",
            spending_limit=True,
        )


def apply_spending_limit(session: dict[str, Any]) -> None:
    """Tell a running agent where the session stands against its limit."""

    usage = usage_view(session)
    if usage["over_limit"]:
        processes.pause(
            session["id"], f"Spending limit reached: about ${usage['cost_usd']:.2f} of ${usage['limit_usd']:.2f}."
        )
    else:
        processes.resume(session["id"])


# ----------------------------------------------------------------- views
def is_view_only(session: dict[str, Any]) -> bool:
    """A modeling session the earlier agent worked in: it has no harness session
    to resume, but its events show steps, reasoning, or answers."""

    return (
        session["kind"] == "modeling"
        and not session.get("harness_session_id")
        and store.has_modeling_event(session["id"], MODELING_WORK_KINDS)
    )


def require_not_view_only(session: dict[str, Any]) -> None:
    if is_view_only(session):
        raise api_error(409, VIEW_ONLY_MESSAGE, view_only=True)


def session_runtime_view(session: dict[str, Any]) -> dict[str, Any]:
    view = dict(session)
    view["view_only"] = is_view_only(session)
    view["runtime"] = processes.status(session["id"])
    view["usage"] = usage_view(session)
    if session["kind"] == "reconstruction" and session.get("harness_session_id"):
        try:
            harness = trace_reader.session(session["harness_session_id"])
        except TraceError as exc:
            harness = {"error": str(exc)}
        view["harness"] = harness
    else:
        view["harness"] = None
    return view


# --------------------------------------------------------- driver callbacks
def on_driver_event(session_id: str, event: dict[str, Any]) -> None:
    name = event.get("event")
    try:
        session = store.get_session(session_id)
    except NotFound:
        return
    if name == "status":
        state = str(event.get("state") or "")
        detail = str(event.get("detail") or "")
        updates: dict[str, Any] = {"status": state}
        if state == "error":
            updates["last_error"] = detail
        store.update_session(session_id, **updates)
        bus.publish(session_id, {"type": "status", "state": state, "detail": detail, "running": state not in {"stopped", "error"}})
        _alert_on_status(session_id, state, detail)
        if state == "running":
            deliveries.turn_started(session_id)
        elif state == "idle":
            # A driver that started or resumed waits for a message: drain the queue.
            deliveries.idle(session_id)
        elif state in {"stopped", "error"}:
            # A failed turn or a driver that ended: queued messages wait for the user.
            deliveries.hold(session_id)
        return
    if name == "usage":
        _record_usage(session, event)
        return
    if name == "session":
        store.update_session(session_id, harness_session_id=event.get("harness_session_id"))
        bus.publish(session_id, {"type": "session", "session": session_runtime_view(store.get_session(session_id))})
        return
    if name == "scope":
        config = dict(session.get("config") or {})
        config["project_uid"] = event.get("project_uid")
        config["workspace_uid"] = event.get("workspace_uid")
        store.update_session(session_id, config=config)
        bus.publish(session_id, {"type": "session", "session": session_runtime_view(store.get_session(session_id))})
        return
    if name == "turn_end":
        outcome = event.get("outcome")
        bus.publish(session_id, {"type": "turn_end", "outcome": outcome})
        # After the turn_end, so a client sees the next queued turn start after it.
        question = deliveries.turn_ended(session_id, outcome, event.get("question"))
        _alert_on_turn_end(session_id, outcome, question)
        return
    if name == "user_turn_accepted":
        deliveries.accepted(session_id, event.get("delivery_id"))
        return
    if name == "steer_accepted":
        deliveries.steer_accepted(session_id, event.get("delivery_id"))
        return
    if name == "exited":
        deliveries.exited(session_id, list(event.get("deliveries") or []))
        return
    if name == "app_request" and session["kind"] == "modeling":
        # A panel function of the modeling agent waits for the answer; a snapshot can take seconds.
        from . import workbench

        threading.Thread(target=workbench.answer_agent_request, args=(session_id, event), daemon=True).start()
        return
    if name == "undelivered":
        # The driver ended before it took a message up; the message did not happen.
        if store.delete_modeling_event(session_id, int(event.get("event_id") or 0)):
            bus.publish(session_id, {"type": "event_removed", "event_id": event.get("event_id")})
        return
    if session["kind"] == "modeling" and name in MODELING_EVENT_KINDS:
        payload = {key: value for key, value in event.items() if key != "event"}
        record = store.append_modeling_event(session_id, name, payload)
        bus.publish(session_id, {"type": "event", "event": record})
        return
    if name == "error":
        bus.publish(session_id, {"type": "error", "message": event.get("message")})


def _record_usage(session: dict[str, Any], event: dict[str, Any]) -> None:
    model = str(event.get("model") or "unknown")
    store.add_usage(session["id"], model, event, pricing.estimate(model, event, event.get("provider")))
    usage = usage_view(session)
    bus.publish(session["id"], {"type": "usage", "usage": usage})
    if usage["over_limit"]:
        apply_spending_limit(session)


# ----------------------------------------------------------------- alerts
_turn_started: dict[str, float] = {}


def _alert_settings() -> dict[str, Any]:
    return store.get_setting("alerts", {}) or {}


def _record_alert_result(result: dict[str, Any]) -> None:
    settings = _alert_settings()
    settings["last"] = result
    store.set_setting("alerts", settings)


alert_sender = alerts.AlertSender(settings=_alert_settings, secret=credentials.get, record=_record_alert_result)


def alerts_view() -> dict[str, Any]:
    return alerts.view(_alert_settings(), credentials.get, credentials.source)


def last_root_answer(events: list[dict[str, Any]]) -> str:
    """The root agent's last answer; a sub-agent's text (with a ``parent``) is not the session's."""

    for event in reversed(events):
        payload = event["payload"] if isinstance(event["payload"], dict) else {}
        if event["kind"] == "answer" and not payload.get("parent"):
            return str(payload.get("text") or "")
    return ""


def _final_message(session: dict[str, Any]) -> str:
    if session["kind"] == "modeling":
        return last_root_answer(store.list_modeling_events(session["id"]))
    harness_id = session.get("harness_session_id")
    if not harness_id:
        return ""
    try:
        return trace_reader.last_assistant_text(harness_id)
    except TraceError:
        return ""


def _queue_alert(session_id: str, event: str | None, *, detail: str = "", duration: float | None = None) -> None:
    """Queue an alert. Without an event, the agent's final message decides which it is."""

    def build() -> alerts.Alert | None:
        try:
            session = store.get_session(session_id)
            project = store.get_project(session["project_id"])
        except NotFound:
            return None
        message = detail or _final_message(session)
        name = event or alerts.turn_end_event(message, duration)
        if name is None:
            return None
        return alerts.Alert(
            event=name,
            session_id=session_id,
            session=session["title"],
            project=project["title"],
            message=message,
            duration=duration,
            cost_usd=usage_view(session)["cost_usd"],
        )

    alert_sender.enqueue(build, on_failure=lambda text: on_driver_log(session_id, "alerts", text))


def _alert_on_status(session_id: str, state: str, detail: str) -> None:
    if state == "running":
        _turn_started.setdefault(session_id, time.time())
    elif state == "paused":
        _queue_alert(session_id, "paused", detail=detail)
    elif state == "stopped":
        _turn_started.pop(session_id, None)
    elif state == "error" and not shutting_down.is_set():
        started = _turn_started.pop(session_id, None)
        _queue_alert(session_id, "failed", detail=detail, duration=time.time() - started if started else None)


def _alert_on_turn_end(session_id: str, outcome: Any, question: dict[str, Any] | None = None) -> None:
    started = _turn_started.pop(session_id, None)
    duration = time.time() - started if started else None
    if question:
        # The agent asked explicitly, so no guessing from its last paragraph.
        _queue_alert(session_id, "question", detail=question["prompt"], duration=duration)
    elif outcome == "completed":
        _queue_alert(session_id, None, duration=duration)


def on_driver_log(session_id: str, stream: str, text: str) -> None:
    line = store.append_console_line(session_id, stream, text)
    bus.publish(session_id, {"type": "console", "line": line})


processes = ProcessManager(on_event=on_driver_event, on_log=on_driver_log)


def _queue_blocked(session_id: str) -> str | None:
    """Why a queued message may not start a turn by itself now, or None."""

    try:
        usage = usage_view(store.get_session(session_id))
    except NotFound:
        return "The session was deleted."
    if usage["over_limit"]:
        return f"The session reached its ${usage['limit_usd']:.2f} spending limit."
    return None


deliveries = Deliveries(store, bus, processes, blocked=_queue_blocked, log=lambda sid, text: on_driver_log(sid, "queue", text))
# Messages that were on their way when the server last stopped wait for their user.
deliveries.settle_after_restart()
