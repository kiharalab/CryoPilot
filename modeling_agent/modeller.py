#!/usr/bin/env python3
"""Terminal cryo-EM modeling agent.

Runs the modeling harness on one request from the command line, or on turns
typed at a prompt, and prints its steps as they finish: reasoning, code,
the modeling functions the code ran, sub-agents, and results, with nested
steps indented. Sessions are kept in a database under the modeling sandbox
and can be resumed with --resume.

A temporary model-service error (HTTP 408, 409, 429, or 5xx, a lost connection,
or a timeout) does not end the task: the command waits and continues it, up to
MODELING_API_RETRIES times.

Ctrl-C:
    during a turn       stops the turn (and the commands it started); the
                        prompt comes back, or a one-shot run exits with code 130.
    during a retry wait cancels the retry; the prompt comes back, or a
                        one-shot run exits with code 1.
    at the prompt       exits with code 0.
    while starting      exits with code 130.

    python modeller.py "Build a model of the map in inputs/emd_1234.map"
    python modeller.py --model claude-opus-5-5 --workspace workspaces/aldolase
    python modeller.py --resume SESSION_ID "Refine the last model once more"
"""

from __future__ import annotations

import os
import signal
import sys


def _exit_on_interrupt(signum, frame) -> None:
    sys.__stderr__.write("\nStopped before the agent started.\n")
    sys.__stderr__.flush()
    os._exit(130)


if __name__ == "__main__":
    # Until main() is ready, Ctrl-C ends the program without a traceback.
    signal.signal(signal.SIGINT, _exit_on_interrupt)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

APP_ROOT = Path(__file__).resolve().parent
VENV = APP_ROOT / ".venv"


def _reexec_in_venv() -> None:
    """Run in the modeling agent's own environment when started with another Python."""

    python = VENV / "bin" / "python"
    if python.exists() and Path(sys.prefix).resolve() != VENV.resolve():
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])


if __name__ == "__main__":
    _reexec_in_venv()

if "__compiled__" not in globals():
    for _path in (str(APP_ROOT), str(APP_ROOT.parent / "reconstruction_agent")):
        if _path not in sys.path:
            sys.path.insert(0, _path)

import anthropic  # noqa: E402
import httpx  # noqa: E402
import llm_client  # noqa: E402
import modeling_harness  # noqa: E402
import openai  # noqa: E402
import tools  # noqa: E402
from session_store import SessionStore  # noqa: E402

MODEL = os.environ.get("MODELING_MODEL", "gpt-5.5")
REASONING_EFFORT = os.environ.get("MODELING_REASONING_EFFORT", "high")
# Transient model-service failures continue the same task instead of ending the run.
API_RETRIES = int(os.environ.get("MODELING_API_RETRIES", "5"))
RETRY_BASE_SECONDS = float(os.environ.get("MODELING_RETRY_BASE_SECONDS", "30"))
RETRY_MAX_SECONDS = 600.0
SESSION_DB = tools.ROOT / "workspaces" / "modeller_sessions.sqlite3"
TRACE_LIMIT = 1_000
CODE_LINES = 40
RETRY_CANCELLED = "Retry cancelled."
CONTINUE_MESSAGE = (
    "The last model request failed with a temporary service error. Continue the task from where you "
    "stopped; check the files and jobs of your last step before you repeat it."
)
TRANSIENT_STATUS = {408, 409, 429}
# Error types a provider reports inside a stream that had started with HTTP 200.
TRANSIENT_ERROR_TYPES = {"overloaded_error", "api_error", "rate_limit_error", "timeout_error", "server_error"}


def is_transient(error: BaseException | None) -> bool:
    """Whether the exception that ended a turn is a temporary model-service or network failure."""

    if error is None or isinstance(error, (modeling_harness.TurnLimitReached, llm_client.ModelRefusal)):
        return False
    if llm_client.is_context_window_error(error) or "insufficient_quota" in _error_code(error):
        return False
    if isinstance(error, llm_client.GeminiError):
        return bool(error.retryable)
    if isinstance(error, (openai.APIConnectionError, anthropic.APIConnectionError, httpx.TransportError)):
        return True  # the timeout errors of both SDKs are connection errors
    if not isinstance(error, (openai.APIError, anthropic.APIError)):
        return isinstance(error, (ConnectionError, TimeoutError))
    if set(_error_code(error).split()) & TRANSIENT_ERROR_TYPES:
        return True
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and (status in TRANSIENT_STATUS or status >= 500)


def _error_code(error: BaseException) -> str:
    """The provider's error code and type, as text."""

    parts = [str(getattr(error, "code", "") or ""), str(getattr(error, "type", "") or "")]
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        parts += [str(inner.get("code") or ""), str(inner.get("type") or "")]
    return " ".join(parts)


def _clip(text: str, limit: int = TRACE_LIMIT) -> str:
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [{len(text) - limit} characters left out]"


class TerminalTrace:
    """Prints harness events. Nested steps are indented under the step that ran them.

    Events arrive while agent code runs with stdout captured, so it writes to the
    terminal's own stream.
    """

    def __init__(self, stream=None) -> None:
        self.stream = stream or sys.__stdout__
        self.levels: dict[str, int] = {}
        self.requests = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def write(self, text: str, level: int = 0) -> None:
        indent = "  " * level
        for line in str(text).splitlines() or [""]:
            self.stream.write(f"{indent}{line}\n")
        self.stream.flush()

    def client_note(self, message: str) -> None:
        """A note from the model client. Token counts are left out: the summary at the end has them."""

        if not message.startswith("[usage]"):
            self.write(message)

    def __call__(self, event: str, **payload) -> None:
        parent = payload.get("parent")
        level = self.levels.get(parent, -1) + 1 if parent else 0
        if event == "usage":
            self.requests += 1
            self.input_tokens += int(payload.get("input_tokens") or 0) + int(payload.get("cached_tokens") or 0)
            self.output_tokens += int(payload.get("output_tokens") or 0)
        elif event == "reasoning":
            self.write(f"[reasoning] {_clip(payload.get('text'))}", level)
        elif event == "answer":
            text = payload.get("text") or ""
            self.write(f"[answer] {text.strip() if level == 0 else _clip(text)}", level)
        elif event == "tool_call":
            self.levels[str(payload.get("call_id"))] = level
            self.write(self._call_text(str(payload.get("name")), payload.get("arguments") or {}), level)
        elif event == "tool_output":
            self.write(self._output_text(payload), level)

    @staticmethod
    def _call_text(name: str, arguments) -> str:
        if name == "run_code" and isinstance(arguments, dict):
            lines = str(arguments.get("code") or "").rstrip().splitlines()
            shown = lines[:CODE_LINES]
            if len(lines) > CODE_LINES:
                shown.append(f"... [{len(lines) - CODE_LINES} more lines]")
            return "\n".join(["[run_code]", *(f"  | {line}" for line in shown)])
        if name == "rlm" and isinstance(arguments, dict):
            return f"[sub-agent] {_clip(arguments.get('task'), 300)}"
        return f"[{name}] {_clip(json.dumps(arguments, ensure_ascii=False, default=str), 300)}"

    @staticmethod
    def _output_text(payload: dict) -> str:
        name = str(payload.get("name"))
        text = str(payload.get("text") or "")
        label = "result" if payload.get("ok", True) else "failed"
        if name == "run_code":
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                parts = [str(parsed.get(key) or "").strip() for key in ("stdout", "stderr", "traceback", "error")]
                text = "\n".join(part for part in parts if part) or "(no output)"
            text = text if len(text) <= TRACE_LIMIT else "... " + text[-TRACE_LIMIT:]
        else:
            text = _clip(text, 300 if name not in {"rlm", "view_image"} else TRACE_LIMIT)
        images = len(payload.get("images") or [])
        note = f" ({images} image{'' if images == 1 else 's'})" if images else ""
        return f"[{label} {name}]{note} {text}"


def run_with_retry(harness, content: str, trace: TerminalTrace, sleep=time.sleep):
    """Run one turn; after a temporary model-service error, wait and continue the same task.

    Ctrl-C during the wait cancels the retry and returns the failed result."""

    result = _turn(harness, content)
    for attempt in range(API_RETRIES):
        if result.outcome != "error" or not is_transient(getattr(result, "error", None)):
            break
        delay = min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * 2**attempt)
        trace.write(
            f"[retry] the model request failed ({_clip(result.text, 300)}); continuing the same task in "
            f"{delay:.0f} s, attempt {attempt + 1} of {API_RETRIES}. Press Ctrl-C to cancel."
        )
        try:
            sleep(delay)
        except KeyboardInterrupt:
            trace.write(f"[retry] {RETRY_CANCELLED}")
            result.retry_cancelled = True
            return result
        result = _turn(harness, CONTINUE_MESSAGE)
    return result


def _turn(harness, content: str):
    try:
        return harness.run_turn(content)
    except KeyboardInterrupt:  # landed just before or after the harness ran
        return modeling_harness.TurnResult("interrupted", "Stopped by the user.")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Terminal cryo-EM modeling agent.")
    parser.add_argument("request", nargs="*", help="A modeling request. Without one, type requests at the prompt.")
    parser.add_argument("--model", default=MODEL, help=f"Model for a new session (default {MODEL}).")
    parser.add_argument("--effort", default=REASONING_EFFORT, help=f"Reasoning effort (default {REASONING_EFFORT}).")
    parser.add_argument("--workspace", default=".", help="Project workspace, relative to the modeling folder or absolute.")
    parser.add_argument("--resume", metavar="SESSION_ID", help="Continue an earlier session.")
    parser.add_argument("--session-db", default=str(SESSION_DB), help="Database of the terminal sessions.")
    parser.add_argument("-i", "--interactive", action="store_true", help="Keep prompting after the request.")
    return parser.parse_args(argv)


def open_harness(args, store: SessionStore, trace: TerminalTrace):
    if args.resume:
        session = store.get_session(args.resume)
        manifest = session.manifest if isinstance(session.manifest, dict) else {}
        root = Path(manifest.get("root") or tools.ROOT)
        workspace = Path(manifest.get("workspace") or root)
        provider, model = session.provider, session.model
        effort = (session.reasoning or {}).get("effort") if isinstance(session.reasoning, dict) else None
    else:
        root = tools.ROOT
        given = Path(args.workspace).expanduser()
        workspace = (given if given.is_absolute() else root / given).resolve()
        if workspace != root and root not in workspace.parents:
            raise RuntimeError(f"The workspace {workspace} is outside the modeling folder {root}.")
        provider, model = llm_client.provider_for_model(args.model), args.model
        effort = None if provider == "ollama" else args.effort
    workspace.mkdir(parents=True, exist_ok=True)
    key_name = llm_client.API_KEY_NAMES.get(provider)
    if key_name and not os.environ.get(key_name, "").strip():
        raise RuntimeError(f"{key_name} is not set.")
    client = llm_client.connect(provider, reasoning_effort=effort, trace=trace.client_note)
    secrets = modeling_harness.scrub_environment()
    session_id = args.resume or modeling_harness.new_session(
        store, model=model, provider=provider, reasoning_effort=effort, root=root, workspace=workspace, client=client
    )
    harness = modeling_harness.ModelingHarness(
        client=client, model=model, store=store, session_id=session_id, root=root, workspace=workspace,
        emit=trace, secrets=secrets,
    )
    return harness, model, workspace


def main(argv=None) -> int:
    args = parse_args(argv)
    trace = TerminalTrace()
    store = harness = None
    try:
        Path(args.session_db).parent.mkdir(parents=True, exist_ok=True)
        store = SessionStore(args.session_db)
        harness, model, workspace = open_harness(args, store, trace)
    except KeyboardInterrupt:
        print("\nStopped before the agent started.", file=sys.stderr)
        if store is not None:
            store.close()
        return 130
    except Exception as exc:
        if store is not None:
            store.close()
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    # From here Ctrl-C reaches the harness, which stops the turn.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    trace.write(f"Cryo-EM modeling agent · {model}")
    trace.write(f"Workspace: {workspace}")
    trace.write(f"Session: {harness.session_id} (continue it with --resume {harness.session_id})")
    trace.write("─" * 72)
    request = " ".join(args.request).strip()
    code = 0
    try:
        if request:
            code = report(run_with_retry(harness, request, trace))
        if args.interactive or not request:
            code = 0
            while True:
                try:
                    content = input("\n> ").strip()
                except EOFError:
                    break
                if content in {"exit", "quit"}:
                    break
                if content:
                    report(run_with_retry(harness, content, trace))
    except KeyboardInterrupt:
        trace.write("")
        code = 0 if args.interactive or not request else code
    finally:
        try:
            trace.write(f"\n{trace.requests} model requests, {trace.input_tokens} input and {trace.output_tokens} output tokens.")
            trace.write(f"Session: {harness.session_id}")
        finally:
            harness.close()
            store.close()
    return code


def report(result) -> int:
    if result.outcome == "interrupted":
        print("Stopped.", file=sys.stderr)
        return 130
    if result.outcome == "error":
        if getattr(result, "retry_cancelled", False):
            return 1
        print(f"Error: {error_text(result)}", file=sys.stderr)
        return 1
    return 0


def error_text(result) -> str:
    error = getattr(result, "error", None)
    if isinstance(error, modeling_harness.TurnLimitReached):
        return (
            f"The agent reached the limit of {error.limit} model requests for this message "
            "(MODELING_MAX_TURNS). Send a message to let it continue, or raise MODELING_MAX_TURNS."
        )
    return result.text


if __name__ == "__main__":
    raise SystemExit(main())
