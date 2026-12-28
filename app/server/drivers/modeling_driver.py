#!/usr/bin/env python3
"""Long-lived driver for the cryo-EM modeling agent.

Runs the modeling harness (a recursive language model over a persistent Python
namespace) in this process, one turn per ``message`` command, and writes its
steps as JSON events on stdout. The harness keeps the conversation in a
``SessionStore`` database, so a new process can resume a session by its id.

Usage:
    modeling_driver.py --session-db PATH --workspace DIR --model M [--effort E] [--max-turns N]
    modeling_driver.py --session-db PATH --resume HARNESS_SESSION_ID [--max-turns N]

``--workspace`` is relative to the modeling sandbox (MODELING_AGENT_SANDBOX)
or absolute inside it. API keys and the CryoZeta password come from the
environment; the driver moves them out of ``os.environ`` before agent code runs.

Stop (SIGINT):
    During a turn it stops the turn. A Stop that arrives while no turn runs
    (while the driver starts, or between turns) is held until the next message
    is taken from the queue. That message is saved, then answered with
    ``user_turn_accepted`` and ``turn_end`` "interrupted", without running, if
    it was received before the driver was ready, before the Stop, or at most
    STOP_GRACE_SECONDS after the Stop. Otherwise it runs. Either way the held
    Stop is then forgotten, so a Stop while idle with no message on the way
    has no effect.

SIGTERM ends the process groups of the commands the modeling functions run
(process_group.run), ends the running turn the way Stop does, and exits.
Programs started on purpose in their own session outside process_group, such
as a local CryoZeta job runner, keep running.
"""

from __future__ import annotations

import signal
import time

# Installed before the slow imports below, so a Stop sent while the driver
# starts is held instead of killing it.
STOP_GRACE_SECONDS = 0.5
_held_stop = {"at": None, "ready_at": None}


def _hold_stop(signum, frame) -> None:
    _held_stop["at"] = time.monotonic()


signal.signal(signal.SIGINT, _hold_stop)

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

DRIVER_DIR = Path(__file__).resolve().parent
REPO_ROOT = DRIVER_DIR.parent.parent.parent
MODELING_ROOT = REPO_ROOT / "modeling_agent"
# A compiled build has these modules built in, and the paths would point
# outside it (to the home folder, where stray .py files could be imported).
if "__compiled__" not in globals():
    sys.path.insert(0, str(DRIVER_DIR))
    sys.path.insert(0, str(REPO_ROOT / "reconstruction_agent"))
    sys.path.insert(0, str(MODELING_ROOT))

from protocol import (  # noqa: E402
    AppRequestError, AppRequests, CommandReader, Emitter, RunGate, SteerInbox, redirect_stdout_to_stderr,
)

emitter = Emitter()
app_requests = AppRequests(emitter)
# Steers for the running turn; open only while a turn runs (see protocol.py).
steers = SteerInbox()
redirect_stdout_to_stderr()

import agent_question  # noqa: E402
import llm_client  # noqa: E402
import modeling_harness  # noqa: E402
import process_group  # noqa: E402
from session_store import SessionNotFoundError, SessionStore  # noqa: E402

PROVIDER_NAMES = {"openai": "OpenAI", "anthropic": "Anthropic", "gemini": "Gemini"}
ERROR_LIMIT = 1200
# Credential values taken out of the environment; never shown in an event.
SECRET_VALUES: list[str] = []


class StartError(RuntimeError):
    """The session cannot start; the message is for the user."""


_turn = {"running": False, "terminating": False}
# Seconds between checks for SIGTERM while waiting for a command.
IDLE_POLL_SECONDS = 0.5


def _on_sigterm(signum, frame) -> None:
    first = not _turn["terminating"]
    _turn["terminating"] = True
    if not first:
        return
    # The server sends SIGTERM when Stop did not end the driver, so the
    # commands are ended here first, not left to the turn's own cleanup. Only
    # groups process_group started go; detached CryoZeta runners keep running.
    process_group.end_running_groups()
    if _turn["running"]:
        raise KeyboardInterrupt  # the turn ends; then the loop exits


def status(state: str, detail: str = "") -> None:
    emitter.emit("status", state=state, detail=detail)


def log(text: str) -> None:
    # Harness events can arrive while agent code has stdout and stderr redirected.
    print(text, file=sys.__stderr__, flush=True)


def fail(message: str) -> None:
    message = modeling_harness.redact_text(message, SECRET_VALUES)
    status("error", message)
    emitter.emit("error", message=message)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-db", required=True, help="SessionStore database of the modeling sessions.")
    parser.add_argument("--workspace", help="Project workspace for a new session.")
    parser.add_argument("--model", help="Model for a new session.")
    parser.add_argument("--effort", default="high", help="Reasoning effort for a new session.")
    parser.add_argument("--resume", help="Harness session id to resume.")
    parser.add_argument("--max-turns", type=int, default=None, help="Model requests of the root agent per message.")
    return parser.parse_args(argv)


def sandbox_root() -> Path:
    import tools

    return tools.ROOT


def resolve_workspace(root: Path, given: str) -> Path:
    path = Path(given).expanduser()
    workspace = (path if path.is_absolute() else root / path).resolve()
    try:
        workspace.relative_to(root)
    except ValueError:
        raise StartError(f"The workspace {workspace} is outside the modeling folder {root}.")
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def connect(provider: str, effort: str | None):
    """The model client. It reads its API key now, before the key leaves the environment."""

    key_name = llm_client.API_KEY_NAMES.get(provider)
    if key_name and not os.environ.get(key_name, "").strip():
        label = PROVIDER_NAMES.get(provider, provider)
        raise StartError(f"{key_name} is not set. Add your {label} API key in Settings, then send the message again.")
    return llm_client.connect(provider, reasoning_effort=effort, trace=log)


def open_new(args, store: SessionStore, gate: RunGate):
    if not args.workspace or not args.model:
        raise StartError("A new session needs --workspace and --model.")
    provider = llm_client.provider_for_model(args.model)
    effort = None if provider == "ollama" else (args.effort or None)
    client = connect(provider, effort)
    root = sandbox_root()
    workspace = resolve_workspace(root, args.workspace)
    secrets = modeling_harness.scrub_environment()
    session_id = modeling_harness.new_session(
        store, model=args.model, provider=provider, reasoning_effort=effort, root=root, workspace=workspace, client=client
    )
    emitter.emit("session", harness_session_id=session_id)
    return build_harness(client, args.model, store, session_id, root, workspace, secrets, gate)


def open_resumed(args, store: SessionStore, gate: RunGate):
    try:
        session = store.get_session(args.resume)
    except SessionNotFoundError:
        raise StartError(
            "The saved conversation of this session was not found. Start a new modeling session in this "
            "project; it uses the same files."
        )
    emitter.emit("session", harness_session_id=session.id)
    manifest = session.manifest if isinstance(session.manifest, dict) else {}
    root = Path(manifest.get("root") or sandbox_root())
    workspace = Path(manifest.get("workspace") or root)
    workspace.mkdir(parents=True, exist_ok=True)
    effort = (session.reasoning or {}).get("effort") if isinstance(session.reasoning, dict) else None
    client = connect(session.provider, effort)
    secrets = modeling_harness.scrub_environment()
    return build_harness(client, session.model, store, session.id, root, workspace, secrets, gate)


def knows_questions(store, session_id) -> bool:
    """Whether the saved conversation already explains the question convention."""

    return any(isinstance(message, dict) and message.get("role") == "developer"
               and agent_question.LANGUAGE in str(message.get("content"))
               for message in store.load_snapshot(session_id).active_messages)


def build_harness(client, model, store, session_id, root, workspace, secrets, gate):
    import prompts

    if getattr(client, "provider", None) == "ollama":
        client.on_progress = emitter.local_speed
    SECRET_VALUES.extend(value for value in secrets.values() if value)
    status("initializing", "Preparing the modeling functions")
    # A new session learns the question convention in its instructions; an
    # older one, from the note added when it resumes.
    resume_instructions = "" if knows_questions(store, session_id) else agent_question.INSTRUCTIONS
    harness = modeling_harness.ModelingHarness(
        client=client,
        model=model,
        store=store,
        session_id=session_id,
        root=root,
        workspace=workspace,
        emit=forward,
        before_model_request=gate.hold,
        secrets=secrets,
        app_requests=ask_app,
        instructions=f"{prompts.SYSTEM_PROMPT.rstrip()}\n\n{agent_question.INSTRUCTIONS}",
        resume_instructions=resume_instructions,
    )
    harness.steer_source = steers.take
    harness.steer_accepted = lambda delivery_id: emitter.emit("steer_accepted", delivery_id=delivery_id)
    return harness


def ask_app(kind: str, payload: dict, timeout: float) -> dict:
    """A panel function's request to the app; a refusal or no answer becomes a ToolError."""

    import modeling_env

    try:
        return app_requests.request(kind, payload, timeout)
    except (AppRequestError, TimeoutError) as exc:
        raise modeling_env.ToolError(str(exc)) from None


_forwarded_calls: set[str] = set()
_closed_calls: set[str] = set()


def forward(event: str, **payload) -> None:
    """Harness events go to the app as they are, except that a step's result is
    sent once: only the first ``tool_output`` after the ``tool_call`` of its
    ``call_id``, and none for a call that was not sent."""

    if event == "tool_call":
        call_id = str(payload.get("call_id"))
        _forwarded_calls.add(call_id)
        _closed_calls.discard(call_id)  # an id used again opens a new step
    elif event == "tool_output":
        call_id = str(payload.get("call_id"))
        if call_id not in _forwarded_calls or call_id in _closed_calls:
            return
        _closed_calls.add(call_id)
    emitter.emit(event, **payload)


def turn_limit_message(limit) -> str:
    turns = "1 turn" if limit == 1 else f"{limit} turns"
    return (
        f"The agent reached its limit of {turns} for this message and stopped. Send a message to let it "
        "continue. Maximum turns in Settings sets this limit for new sessions."
    )


def run_turn(harness) -> None:
    """Run the message saved by ``accept_message``. Stop (SIGINT) reaches the harness only while it runs."""

    status("running", "Agent is working")
    result = None
    _turn["running"] = True
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        steers.open()
        if _held_stop["at"] is not None:  # a Stop between the check and the handler switch
            _held_stop["at"] = None
            raise KeyboardInterrupt
        result = harness.run_turn()
    except KeyboardInterrupt:
        pass  # a Stop that landed just before or after the harness ran
    except Exception as exc:
        log(traceback.format_exc())
        result = modeling_harness.TurnResult("error", f"{type(exc).__name__}: {exc}")
    finally:
        # Closed before turn_end: a steer the turn did not take is dropped,
        # and the server sends it again as a message.
        steers.close()
        signal.signal(signal.SIGINT, _hold_stop)
        _turn["running"] = False
    if result is None:
        result = harness.discard_turn() if harness.turn_pending else modeling_harness.TurnResult(
            "interrupted", "Stopped by the user.")
    finish_turn(result)


def finish_turn(result) -> None:
    if result.outcome == "completed":
        status("idle", "Waiting for your next message")
    elif result.outcome == "interrupted":
        status("interrupted", "Stopped")
    else:
        error = getattr(result, "error", None)
        if isinstance(error, modeling_harness.TurnLimitReached):
            fail(turn_limit_message(getattr(error, "limit", None) or "the maximum"))
        else:
            fail(modeling_harness.truncate_middle(result.text, ERROR_LIMIT))
    question = agent_question.parse_question(result.text) if result.outcome == "completed" else None
    emitter.emit("turn_end", outcome=result.outcome, **({"question": question} if question else {}))


def accept_message(harness, command: dict, content: str) -> bool:
    """Save a user message, then acknowledge it. False when no turn should run."""

    delivery_id = str(command.get("delivery_id") or "").strip() or None
    accepted = {"delivery_id": delivery_id} if delivery_id else {}
    saved = harness.store.delivery_item_id(harness.session_id, delivery_id) if delivery_id else None
    if saved is not None:
        # A previous process may have died after saving the user item but
        # before acknowledging it. Never replay an answer, tool or steer.
        if harness.resume_unanswered_turn(saved):
            emitter.emit("user_turn_accepted", **accepted)
            return True
        emitter.emit("user_turn_accepted", **accepted, duplicate=True)
        status("idle", "Waiting for your next message")
        emitter.emit("turn_end", outcome="completed", duplicate=True)
        return False
    try:
        harness.accept_turn(content, delivery_id)
    except Exception as exc:
        # No turn began. Exit without an acknowledgement so the app puts
        # the original delivery back in the queue and can retry it safely.
        raise StartError(f"The message could not be saved: {type(exc).__name__}: {exc}") from exc
    emitter.emit("user_turn_accepted", **accepted)
    return True


def stopped_before_start(command: dict) -> bool:
    """Whether a held Stop applies to this message (see the module docstring). The Stop is used up either way."""

    stop_at, _held_stop["at"] = _held_stop["at"], None
    if stop_at is None:
        return False
    received_at = float(command.get("received_at") or time.monotonic())
    ready_at = _held_stop["ready_at"]
    before_ready = ready_at is not None and received_at <= ready_at
    return before_ready or stop_at >= received_at or received_at - stop_at <= STOP_GRACE_SECONDS


def command_loop(harness, reader: CommandReader) -> None:
    _held_stop["ready_at"] = time.monotonic()
    status("idle", "Ready")
    while not _turn["terminating"]:
        command = reader.next(timeout=IDLE_POLL_SECONDS)
        if command is None or command.get("op") == "shutdown":
            log("Driver shutting down.")
            return
        if command.get("op") != "message":
            continue
        content = str(command.get("content") or "").strip()
        if not content or not accept_message(harness, command, content):
            continue
        if stopped_before_start(command):
            finish_turn(harness.discard_turn())
            continue
        run_turn(harness)
    log("Driver ending on SIGTERM.")


def main(argv=None) -> int:
    signal.signal(signal.SIGINT, _hold_stop)
    signal.signal(signal.SIGTERM, _on_sigterm)
    args = parse_args(argv)
    if not args.resume and not args.workspace:
        fail("Either --workspace (a new session) or --resume is required.")
        return 2
    gate = RunGate(status)
    reader = CommandReader(gate, stamp=True, replies=app_requests, steers=steers)
    store = None
    harness = None
    try:
        try:
            store = SessionStore(args.session_db)
        except Exception as exc:
            log(traceback.format_exc())
            raise StartError(
                f"The modeling sessions database {args.session_db} could not be opened: {exc}. "
                "Check that the folder exists and has free space, then try again."
            )
        harness = open_resumed(args, store, gate) if args.resume else open_new(args, store, gate)
        if args.max_turns:
            harness.max_turns = int(args.max_turns)
        command_loop(harness, reader)
        if _turn["terminating"]:
            status("stopped", "Driver ended")
            return 143
        status("stopped", "Driver exited")
        return 0
    except StartError as exc:
        fail(str(exc))
        return 1
    except Exception as exc:
        log(traceback.format_exc())
        fail(f"The modeling agent could not start: {modeling_harness.truncate_middle(str(exc), ERROR_LIMIT)}")
        return 1
    finally:
        if harness is not None:
            harness.close()
        if store is not None:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())
