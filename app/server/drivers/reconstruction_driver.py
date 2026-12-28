#!/usr/bin/env python3
"""Long-lived driver that runs the CryoSPARC reconstruction harness in-process.

It mirrors ``harness.main`` but replaces every terminal prompt with a JSON
manifest supplied by the web app, and keeps the process (and therefore the
persistent Python REPL and the authenticated CryoSPARC connection) alive
between chat turns. The transcript is persisted by the harness itself in the
shared session database; the app reads the trace from there.

Usage:
    reconstruction_driver.py --session-db PATH --new MANIFEST.json --config CONFIG.json
    reconstruction_driver.py --session-db PATH --resume SESSION_ID

Credentials come from the environment (CRYOSPARC_BASE_URL, CRYOSPARC_EMAIL,
CRYOSPARC_PASSWORD, OPENAI_API_KEY) and are never written to the manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import traceback
from pathlib import Path

DRIVER_DIR = Path(__file__).resolve().parent
REPO_ROOT = DRIVER_DIR.parent.parent.parent
RECONSTRUCTION_ROOT = REPO_ROOT / "reconstruction_agent"
# A compiled build has these modules built in, and the paths would point
# outside it (to the home folder, where stray .py files could be imported).
if "__compiled__" not in globals():
    sys.path.insert(0, str(RECONSTRUCTION_ROOT))
    sys.path.insert(0, str(DRIVER_DIR))

from protocol import CommandReader, Emitter, RunGate, SteerInbox, redirect_stdout_to_stderr  # noqa: E402

emitter = Emitter()
# Steers for the running turn; open only while a turn runs (see protocol.py).
steers = SteerInbox()
redirect_stdout_to_stderr()

import agent_question  # noqa: E402
import harness as H  # noqa: E402
import llm_client  # noqa: E402
from cryosparc_repl import connect_cryosparc  # noqa: E402
from session_store import SessionStore  # noqa: E402
from startup_cli import EXISTING_PROJECT, collect_cryosparc_credentials  # noqa: E402


def status(state: str, detail: str = "") -> None:
    emitter.emit("status", state=state, detail=detail)


def log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-db", required=True)
    parser.add_argument("--new", help="Path to a JSON manifest for a new session.")
    parser.add_argument("--config", help="Path to a JSON agent config for a new session.")
    parser.add_argument("--resume", help="Harness session ID to resume.")
    return parser.parse_args()


def connect(url: str | None, email: str | None):
    credentials = collect_cryosparc_credentials(
        url=url or os.environ.get("CRYOSPARC_BASE_URL"),
        email=email or os.environ.get("CRYOSPARC_EMAIL"),
        password=os.environ.get("CRYOSPARC_PASSWORD"),
        input_fn=lambda prompt: (_ for _ in ()).throw(RuntimeError(f"Missing CryoSPARC setting: {prompt.strip()}")),
        getpass_fn=lambda prompt: (_ for _ in ()).throw(RuntimeError("CRYOSPARC_PASSWORD is not set")),
    )
    H.register_sensitive_value(credentials["password"])
    status("connecting", f"Connecting to CryoSPARC at {credentials['url']}")
    csw = connect_cryosparc(
        base_url=credentials["url"],
        email=credentials["email"],
        password=credentials["password"],
    )
    log("Connected to CryoSPARC.")
    return csw, credentials


def run_turn(store: SessionStore, session_id: str, *, prompt=None, developer=None, resume=False) -> None:
    status("running", "Agent is working")
    store.set_status(session_id, "running")
    try:
        # The inbox closes before any turn_end, so a steer the turn did not
        # take is dropped here and the server sends it again as a message.
        steers.open()
        try:
            answer = H.run_agent(prompt, developer_instructions=developer, resume=resume)
        finally:
            steers.close()
    except KeyboardInterrupt:
        H.settle_after_turn(store, session_id, "interrupted", error="Stopped from the web app")
        status("interrupted", "Stopped")
        emitter.emit("turn_end", outcome="interrupted")
        return
    except Exception as exc:
        log(traceback.format_exc())
        H.settle_after_turn(store, session_id, "error", error=exc)
        status("error", H.redact_runtime_secrets(H.truncate_middle(str(exc), 800)))
        emitter.emit("turn_end", outcome="error")
        return
    outcome = H.settle_after_turn(store, session_id, "completed")
    if outcome == "error":
        status("error", store.get_session(session_id).last_error)
    else:
        status("idle", "Waiting for your next message")
    # The settled outcome decides: a turn whose checkpoint failed asks nothing.
    question = agent_question.parse_question(answer) if outcome == "completed" and isinstance(answer, str) else None
    emitter.emit("turn_end", outcome=outcome, **({"question": question} if question else {}))


def accept_message(store: SessionStore, session_id: str, content: str, delivery_id: str | None) -> bool:
    """Save a user message, then acknowledge it. False when it was saved before (a resend)."""

    accepted = {"delivery_id": delivery_id} if delivery_id else {}
    if delivery_id and store.has_delivery(session_id, delivery_id):
        emitter.emit("user_turn_accepted", **accepted, duplicate=True)
        status("idle", "Waiting for your next message")
        emitter.emit("turn_end", outcome="completed", duplicate=True)
        return False
    H.append_continuation_message(content, delivery_id)
    emitter.emit("user_turn_accepted", **accepted)
    return True


def command_loop(store: SessionStore, session_id: str, reader: CommandReader) -> None:
    while True:
        try:
            command = reader.next()
        except KeyboardInterrupt:
            # A stop request that arrived while idle; nothing to interrupt.
            continue
        if command is None or command.get("op") == "shutdown":
            log("Driver shutting down.")
            return
        if command.get("op") != "message":
            continue
        content = str(command.get("content") or "").strip()
        if not content:
            continue
        delivery_id = str(command.get("delivery_id") or "").strip() or None
        if accept_message(store, session_id, content, delivery_id):
            run_turn(store, session_id, resume=True)


def start_new(args: argparse.Namespace, store: SessionStore):
    manifest = json.loads(Path(args.new).read_text(encoding="utf-8"))
    config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    provider = config.get("provider") or "openai"
    model = config.get("model") or llm_client.DEFAULT_MODELS[provider]
    effort = None if provider == "ollama" else (config.get("reasoning_effort") or H.REASONING_EFFORT)
    settings = H.configure_new_run(provider, model, effort, {
        "max_depth": config.get("rlm_max_depth", H.RLM_MAX_DEPTH),
        "max_calls": config.get("rlm_max_calls", H.RLM_MAX_CALLS),
        "max_model_turns": config.get("rlm_max_model_turns", H.RLM_MAX_MODEL_TURNS),
    })
    csw, credentials = connect(config.get("cryosparc_url"), config.get("cryosparc_email"))
    session_id = H.create_session(store, settings, credentials, manifest)
    emitter.emit("session", harness_session_id=session_id)
    H.configure_session_runtime(store, session_id)
    H.configure_recursion_config(settings["recursion_config"])
    H.register_sensitive_value(credentials["password"])
    if manifest["dataset"]["kind"] == EXISTING_PROJECT:
        status("initializing", f"Opening CryoSPARC project {manifest['project']['project_uid']} and creating a workspace")
    else:
        status("initializing", "Creating the CryoSPARC project and workspace")
    return session_id, csw


def start_resume(args: argparse.Namespace, store: SessionStore):
    snapshot = store.load_snapshot(args.resume)
    session = snapshot.session
    emitter.emit("session", harness_session_id=session.id)
    H.restore_session(store, snapshot)
    # Sessions begun before the app had questions learn the convention from the resume note.
    if not knows_questions(snapshot.active_messages):
        H.app_resume_instructions = agent_question.INSTRUCTIONS
    csw, _credentials = connect(session.cryosparc_url, session.cryosparc_email)
    status("initializing", "Re-binding the CryoSPARC project and workspace")
    return session.id, csw


def knows_questions(messages) -> bool:
    return any(message.get("role") == "developer" and agent_question.LANGUAGE in str(message.get("content"))
               for message in messages if isinstance(message, dict))


def run_session(args: argparse.Namespace, store: SessionStore, reader: CommandReader) -> str:
    session_id, csw = start_resume(args, store) if args.resume else start_new(args, store)
    if getattr(H.client, "provider", None) == "ollama":
        H.client.on_progress = emitter.local_speed
    manifest = H.ensure_session_scope(csw, store, session_id)
    emitter.emit(
        "scope",
        project_uid=manifest["project"]["project_uid"],
        workspace_uid=manifest["project"]["workspace_uid"],
    )
    mode = H.prepare_resume(store, session_id, manifest) if args.resume else "new"
    if mode == "wait":
        status("idle", "Session restored. Send a message to continue.")
    elif mode == "resume":
        store.set_status(session_id, "running")
        run_turn(store, session_id, resume=True)
    else:
        prompt, developer = H.initial_prompts(store, session_id, manifest)
        developer = f"{developer}\n\n{agent_question.INSTRUCTIONS}"
        run_turn(store, session_id, prompt=prompt, developer=developer)
    command_loop(store, session_id, reader)
    return session_id


def report_usage(record: dict) -> None:
    provider = "ollama" if getattr(H.client, "native", True) is False else getattr(H.client, "provider", None)
    emitter.emit("usage", provider=provider, **record)


def main() -> int:
    args = parse_args()
    if not args.new and not args.resume:
        status("error", "Either --new or --resume is required")
        return 2
    signal.signal(signal.SIGINT, signal.default_int_handler)
    gate = RunGate(status)
    H.before_model_request = gate.hold
    H.on_model_usage = report_usage
    H.steer_source = steers.take
    H.on_steer_accepted = lambda delivery_id: emitter.emit("steer_accepted", delivery_id=delivery_id)
    reader = CommandReader(gate, steers=steers)
    store = SessionStore(args.session_db)
    session_id = None
    try:
        session_id = run_session(args, store, reader)
        status("stopped", "Driver exited")
        return 0
    except KeyboardInterrupt:
        status("stopped", "Driver interrupted")
        return 130
    except Exception as exc:
        log(traceback.format_exc())
        message = H.redact_runtime_secrets(H.truncate_middle(str(exc), 1200))
        if session_id is not None:
            try:
                store.set_status(session_id, "error", last_error=message)
            except Exception:
                pass
        status("error", message)
        emitter.emit("error", message=message)
        return 1
    finally:
        H.configure_session_runtime()
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
