"""JSON-lines protocol shared by the agent drivers and the app server.

Server -> driver (stdin, one JSON object per line):
    {"op": "message", "content": "...", "delivery_id"?: "..."}
                                              append a user turn and run the agent
    {"op": "steer", "content": "...", "delivery_id": "..."}
                                              add a user message to the running turn (read at once)
    {"op": "shutdown"}                        exit cleanly after the current turn
    {"op": "pause", "detail": "..."}          hold the next model request (read at once, even during a turn)
    {"op": "resume"}                          let model requests go again
    {"op": "app_reply", "id": "...", "ok": true, "result": {...} | "error": "..."}
                                              the answer to an app_request (read at once, even during a turn)

Driver -> server (stdout, one JSON object per line):
    {"event": "status", "state": "...", "detail": "..."}
    {"event": "session", "harness_session_id": "..."}          once the harness session exists
    {"event": "scope", "project_uid": "...", "workspace_uid": "..."}   (reconstruction)
    {"event": "user_turn_accepted", "delivery_id"?: "..."}     a message was saved and taken up
    {"event": "steer_accepted", "delivery_id": "..."}          a steer was saved into the running turn
    {"event": "reasoning" | "answer", "text": "...", "parent"?: "..."}            (modeling)
    {"event": "tool_call", "name": "...", "call_id": "...", "arguments": {...}, "parent"?: "..."}  (modeling)
    {"event": "tool_output", "name": "...", "call_id": "...", "text": "...", "images": [...], "ok": true,
     "parent"?: "..."}                                          (modeling)
    {"event": "usage", "model": "...", "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0,
     "cache_write_long_tokens": 0, "output_tokens": 0}          after each model response
    {"event": "turn_end", "outcome": "completed" | "interrupted" | "error",
     "question"?: {"prompt": "...", "options": ["...", ...]}}
                                                                question: see agent_question.py
    {"event": "app_request", "id": "...", "kind": "...", "payload": {...}}
                                                                (modeling) a panel function asks the app
    {"event": "error", "message": "..."}

Deliveries: a message's user item and its ``delivery_id`` are saved in one
transaction before ``user_turn_accepted``. If the server resends that ID after
a crash, the driver reuses the saved user item. Modeling can continue an
untouched submission that has no model response yet. Otherwise the driver
emits ``user_turn_accepted`` (``"duplicate": true``) and ``turn_end`` without a run.

Steering: a steer is taken only at a safe point of the running turn, before
the root agent's next model request (never inside a sub-agent, never between
a tool call and its output). It is saved, then ``steer_accepted`` is sent. A
steer that arrives while no turn runs, or that the turn ends before taking,
is dropped without an event; the server sends it again as a message. A steer
whose ``delivery_id`` is already saved is acknowledged again and not saved.

``parent`` is the ``call_id`` of the step a modeling event belongs to: the
``run_code`` call whose code ran a function, or the ``rlm`` step whose
sub-agent did the work. Top-level events have no ``parent``.

Everything the drivers print through ``print`` goes to stderr so that stdout
stays a clean event stream; the server records stderr as the console log.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import uuid
from typing import Any, Callable


class Emitter:
    """Writes events to the original stdout file descriptor."""

    def __init__(self) -> None:
        self._stream = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def emit(self, event: str, **payload: Any) -> None:
        record = {"event": event, **payload}
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()

    def local_speed(self, rate: float | None, generating: bool) -> None:
        self.emit("local_speed", tokens_per_second=rate, generating=generating)


def redirect_stdout_to_stderr() -> None:
    sys.stdout = sys.stderr


class RunGate:
    """Holds model requests while the app has paused the run.

    A run pauses between model requests, so a tool or CryoSPARC job under way
    finishes first and the agent keeps its whole state. Stopping the turn still
    works during a hold: the SIGINT raises in the wait.
    """

    def __init__(self, status: Callable[[str, str], None]) -> None:
        self._status = status
        self._open = threading.Event()
        self._open.set()
        self._detail = ""

    def pause(self, detail: str = "") -> None:
        self._detail = detail
        self._open.clear()

    def resume(self) -> None:
        self._open.set()

    def hold(self) -> None:
        if self._open.is_set():
            return
        self._status("paused", self._detail)
        while not self._open.wait(0.25):
            pass
        self._status("running", "Agent is working")


class AppRequests:
    """Requests from the modeling functions to the app's panels, answered on stdin.

    ``request`` emits an ``app_request`` event and waits for the ``app_reply``
    with the same id. The app answers every request, with an error when it
    refuses one; a reply after the timeout is dropped.
    """

    def __init__(self, emitter: "Emitter") -> None:
        self._emitter = emitter
        self._lock = threading.Lock()
        self._waiting: dict[str, dict[str, Any]] = {}

    def request(self, kind: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        slot: dict[str, Any] = {"event": threading.Event(), "reply": None}
        with self._lock:
            self._waiting[request_id] = slot
        try:
            self._emitter.emit("app_request", id=request_id, kind=kind, payload=payload)
            if not slot["event"].wait(max(0.1, float(timeout))):
                raise TimeoutError(f"The app did not answer within {timeout:g} s.")
        finally:
            with self._lock:
                self._waiting.pop(request_id, None)
        reply = slot["reply"] or {}
        if not reply.get("ok"):
            raise AppRequestError(str(reply.get("error") or "The app refused the request."))
        result = reply.get("result")
        return result if isinstance(result, dict) else {}

    def deliver(self, reply: dict[str, Any]) -> None:
        with self._lock:
            slot = self._waiting.get(str(reply.get("id") or ""))
        if slot is not None:
            slot["reply"] = reply
            slot["event"].set()


class AppRequestError(RuntimeError):
    """The app answered an app_request with an error."""


class SteerInbox:
    """Steer messages for the running turn, filled by the stdin reader.

    The driver opens the inbox once the turn's user message is saved and
    closes it before it sends ``turn_end``. A steer that arrives while the
    inbox is closed, or is still waiting when it closes, is dropped: the
    server sends it again as a message. Because stdin is read in order, a
    steer sent during one turn can never be taken by a later one.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open = False
        self._waiting: list[dict[str, str]] = []

    def open(self) -> None:
        with self._lock:
            self._open, self._waiting = True, []

    def close(self) -> list[dict[str, str]]:
        """Stop taking steers; return the ones that were not taken."""

        with self._lock:
            dropped, self._open, self._waiting = self._waiting, False, []
        return dropped

    def add(self, command: dict[str, Any]) -> bool:
        content = str(command.get("content") or "").strip()
        delivery_id = str(command.get("delivery_id") or "").strip()
        with self._lock:
            if not self._open or not content or not delivery_id:
                return False
            self._waiting.append({"content": content, "delivery_id": delivery_id})
            return True

    def take(self) -> list[dict[str, str]]:
        """The waiting steers, oldest first; the inbox stays open."""

        with self._lock:
            taken, self._waiting = self._waiting, []
        return taken


class CommandReader:
    """Background reader that turns stdin lines into a queue of commands.

    Pause and resume go straight to the gate, and steers to the steer inbox,
    because the queue is read only between turns. With ``stamp``, each queued
    command gets ``received_at``, the ``time.monotonic()`` when it was read.
    """

    def __init__(self, gate: RunGate | None = None, *, stamp: bool = False,
                 replies: AppRequests | None = None, steers: SteerInbox | None = None) -> None:
        self._gate = gate
        self._stamp = stamp
        self._replies = replies
        self._steers = steers
        self.queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="stdin-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                command = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(command, dict):
                continue
            if self._gate is not None and command.get("op") == "pause":
                self._gate.pause(str(command.get("detail") or ""))
            elif self._gate is not None and command.get("op") == "resume":
                self._gate.resume()
            elif self._replies is not None and command.get("op") == "app_reply":
                self._replies.deliver(command)
            elif command.get("op") == "steer":
                # Without an inbox (or while it is closed) a steer is dropped.
                if self._steers is not None:
                    self._steers.add(command)
            else:
                if self._stamp:
                    command["received_at"] = time.monotonic()
                self.queue.put(command)
        self.queue.put(None)

    def next(self, timeout: float | None = None) -> dict[str, Any] | None:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return {"op": "noop"}
