"""Durable delivery of user messages to the agents: send, queue, and steer.

Every message is written to the app database (``deliveries``) before it goes to
the driver, so a queue survives a restart and a retried request with the same
``client_id`` is recorded once. The row id is the ``delivery_id`` the driver
echoes when it takes the message up (``user_turn_accepted`` for a message that
starts a turn, ``steer_accepted`` for one read by the running turn).

Modes, chosen by the client per message:
    send   start a turn now; refused (409) while the agent works
    queue  start a turn after the current one; delivered at once when idle
    steer  read by the running turn at its next step; delivered at once when idle

Queue rules:
    * FIFO. After a turn completes, the next queued message is sent by itself.
    * The queue is *held* after a failed or stopped turn, a driver exit, and a
      server restart: nothing more is sent until the user resumes it.
    * While the agent's question is open, the queue waits for the answer. An
      answer names the question (``question_id``); one for an older question
      is refused. Any message sent to start a turn closes the open question.
    * A steer the running turn did not take up before it ended goes to the
      front of the queue, with the same delivery_id.
    * A message written to a driver that exits before taking it up goes back
      to the front of the queue (held). Drivers recognise a delivery_id they
      already stored (SessionStore.has_delivery) and do not run it twice.

All decisions for one session happen under that session's lock, which is
also held while the message is written to the driver, so "is the agent in a
turn?" cannot change between the check and the send.
"""

from __future__ import annotations

import functools
import threading
import uuid
from contextlib import contextmanager
from typing import Any, Callable

from . import updates

MODES = ("send", "queue", "steer")
# Rows that are still on their way to the agent.
WAITING = ("pending", "dispatched")
QUESTION_OPTION_LIMIT = 12


class DeliveryError(Exception):
    """A request the queue refuses; ``status`` is the HTTP status for it."""

    def __init__(self, status: int, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.extra = extra


def _driver_hook(method):
    """Driver events arrive on the driver's stdout thread. An error here must
    not end that thread, or the driver's exit would never be seen."""

    @functools.wraps(method)
    def wrapper(self, session_id, *args, **kwargs):
        try:
            return method(self, session_id, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - logged for the session
            self._log(session_id, f"Message queue: {type(exc).__name__}: {exc}")
            return None

    return wrapper


def parse_question(value: Any) -> dict[str, Any] | None:
    """The {prompt, options} a driver sent with turn_end, cleaned, or None."""

    if not isinstance(value, dict):
        return None
    prompt = str(value.get("prompt") or "").strip()
    if not prompt:
        return None
    options = value.get("options") if isinstance(value.get("options"), list) else []
    options = [str(option).strip() for option in options if str(option).strip()][:QUESTION_OPTION_LIMIT]
    return {"prompt": prompt, "options": options}


class Deliveries:
    def __init__(
        self,
        store,
        bus,
        processes,
        *,
        blocked: Callable[[str], str | None] = lambda session_id: None,
        log: Callable[[str, str], None] = lambda session_id, text: None,
    ) -> None:
        """``blocked(session_id)`` says why the queue may not send by itself
        right now (a restart, a spending limit), or None. ``log`` writes to the
        session's console."""

        self.store = store
        self.bus = bus
        self.processes = processes
        self._blocked = blocked
        self._log = log
        self._locks: dict[str, threading.RLock] = {}
        self._locks_guard = threading.Lock()
        # Sessions in a turn, from its start until its turn_end, with the driver
        # running it. A driver says "idle" just before turn_end; the queue must
        # not slip in between. A replacement driver does not inherit the mark.
        self._turn_open: dict[str, Any] = {}
        # Sessions being stopped: nothing is sent to a driver on its way out.
        self._stopping: set[str] = set()

    def lock(self, session_id: str) -> threading.RLock:
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.RLock())

    # ------------------------------------------------------------------ views
    def inbox(self, session_id: str) -> dict[str, Any]:
        """What the client shows: queued and steering messages, whether the
        queue is held, and the open question."""

        held, question = self.store.get_inbox(session_id)
        queue = [
            {key: row[key] for key in ("id", "content", "mode", "state", "client_id")}
            for row in self.store.list_deliveries(session_id, WAITING)
            # A direct send is already in the conversation, not in the queue.
            if row["mode"] != "send"
        ]
        return {"queue": queue, "held": held, "question": question}

    def find(self, session_id: str, client_id: str | None) -> dict[str, Any] | None:
        return self.store.find_delivery_by_client(session_id, client_id) if client_id else None

    def busy(self, session_id: str) -> bool:
        """Whether the agent is in a turn, including the moment between its
        "idle" status and its turn_end."""

        if self.processes.in_turn(session_id):
            return True
        return self._in_open_turn(session_id) and self.processes.is_alive(session_id)

    def _in_open_turn(self, session_id: str) -> bool:
        return session_id in self._turn_open and self._turn_open[session_id] is self.processes.get(session_id)

    def turn_started(self, session_id: str) -> None:
        self._turn_open[session_id] = self.processes.get(session_id)

    @contextmanager
    def stopping(self, session_id: str):
        """Around a Stop: hold the queue and send nothing until the driver is gone."""

        with self.lock(session_id):
            self._stopping.add(session_id)
        try:
            yield
        finally:
            self._stopping.discard(session_id)
            self._turn_open.pop(session_id, None)
            self.hold(session_id)

    def _changed(self, session_id: str) -> None:
        # A hold with nothing left to hold is cleared, so the client never shows
        # "resume" for an empty queue.
        held, _question = self.store.get_inbox(session_id)
        if held and not self.store.list_deliveries(session_id, ("pending",)):
            self.store.set_inbox(session_id, held=False)
        self.bus.publish(session_id, {"type": "inbox"})

    def _hold_if_queued(self, session_id: str) -> None:
        if self.store.list_deliveries(session_id, ("pending",)):
            self.store.set_inbox(session_id, held=True)

    # ---------------------------------------------------------------- sending
    def _dispatch(self, session: dict[str, Any], row: dict[str, Any]) -> None:
        """Write a message that starts a turn to the driver. The caller holds
        the session lock and decides what a failure means for the row."""

        session_id = session["id"]
        # Recovery must always be able to find the provisional transcript entry.
        record = None
        with self.store.transaction():
            if session["kind"] == "modeling":
                record = self.store.append_modeling_event(session_id, "user", {"text": row["content"]})
            event_id = record["id"] if record else None
            self.store.update_delivery(row["id"], state="dispatched", event_id=event_id)
        if record:
            self.bus.publish(session_id, {"type": "event", "event": record})
        self.turn_started(session_id)
        try:
            self.processes.send_message(session_id, row["content"], event_id=event_id, delivery_id=row["id"])
        except Exception:
            self._turn_open.pop(session_id, None)
            self._remove_event(session_id, event_id)
            self.store.update_delivery(row["id"], state="pending", event_id=None)
            raise
        # The agent moves on, so an open question is answered or set aside.
        self.store.set_inbox(session_id, question=None)
        self.store.update_session(session_id, status="running")
        self.bus.publish(session_id, {"type": "status", "state": "running", "detail": "Message sent", "running": True})

    def _remove_event(self, session_id: str, event_id: int | None) -> None:
        if event_id and self.store.delete_modeling_event(session_id, event_id):
            self.bus.publish(session_id, {"type": "event_removed", "event_id": event_id})

    def _requeue(self, row: dict[str, Any]) -> None:
        """Put a message that did not reach the agent at the front of the queue."""

        session_id, event_id = row["session_id"], row["event_id"]
        with self.store.transaction():
            if not self.store.update_delivery(row["id"], expect=("dispatched",), state="pending", mode="queue", event_id=None):
                return
            self.store.move_delivery_to_front(row["id"])
            removed = event_id and self.store.delete_modeling_event(session_id, event_id)
        if removed:
            self.bus.publish(session_id, {"type": "event_removed", "event_id": event_id, "requeued": True})

    def _send_now(self, session: dict[str, Any], row: dict[str, Any], ensure: Callable[[], None], *, keep: bool) -> None:
        """Start the driver if needed and send ``row``. On failure a new row is
        removed (``keep`` False) or left queued (``keep`` True)."""

        try:
            ensure()
            self._dispatch(session, row)
        except Exception:
            if not keep:
                self.store.delete_delivery(row["id"])
            raise

    def check_answer(self, session_id: str, question_id: str | None) -> None:
        if not question_id:
            return
        _held, question = self.store.get_inbox(session_id)
        if not question or question.get("id") != question_id:
            raise DeliveryError(409, "That question was already answered or replaced. Read the latest message first.",
                                stale_question=True)

    def post(
        self,
        session: dict[str, Any],
        content: str,
        *,
        mode: str = "send",
        client_id: str | None = None,
        question_id: str | None = None,
        ensure: Callable[[], None] = lambda: None,
        hold: bool = False,
    ) -> dict[str, Any]:
        """Take a message from the user. Returns its row; a retry with the
        same client_id returns the first row and sends nothing. With ``hold``
        (a session past its spending limit) a queue or steer message is queued
        and the queue held."""

        if mode not in MODES:
            raise DeliveryError(422, f"Unknown message mode {mode!r}; use one of {', '.join(MODES)}.")
        session_id = session["id"]
        with self.lock(session_id):
            existing = self.find(session_id, client_id)
            if existing is not None:
                return existing
            self.check_answer(session_id, question_id)
            if session_id in self._stopping:
                raise DeliveryError(409, "The agent is stopping. Send the message again once it has stopped.")
            if hold and mode != "send":
                row, _ = self.store.add_delivery(session_id, content=content, mode="queue", state="pending", client_id=client_id)
                self.store.set_inbox(session_id, held=True)
                self._changed(session_id)
                return row
            if self.busy(session_id):
                if mode == "send":
                    raise DeliveryError(409, "The agent is still working. Wait for it to finish or stop it first.")
                if mode == "queue":
                    row, _ = self.store.add_delivery(session_id, content=content, mode="queue", state="pending", client_id=client_id)
                else:
                    row, _ = self.store.add_delivery(session_id, content=content, mode="steer", state="dispatched", client_id=client_id)
                    self._steer(session_id, row)
                self._changed(session_id)
                return self.store.get_delivery(row["id"])
            held, question = self.store.get_inbox(session_id)
            waiting = self.store.list_deliveries(session_id, ("pending",))
            # A steer has no turn to reach, and only an explicit send answers a question.
            if mode in ("queue", "steer") and (waiting or held or question):
                # Behind what is already waiting; it never answers a question by accident.
                row, _ = self.store.add_delivery(session_id, content=content, mode="queue", state="pending", client_id=client_id)
                self._changed(session_id)
                return row
            # Idle: every mode starts a turn now. A steer becomes a plain send,
            # since there is no running turn for it to reach.
            mode = "send" if mode == "steer" else mode
            row, _ = self.store.add_delivery(session_id, content=content, mode=mode, state="pending", client_id=client_id)
            try:
                self._send_now(session, row, ensure, keep=False)
            finally:
                self._changed(session_id)
            return self.store.get_delivery(row["id"])

    def _steer(self, session_id: str, row: dict[str, Any]) -> None:
        """Write a steer to the running turn; if that fails it waits in the queue."""

        try:
            self.processes.send_steer(session_id, row["content"], delivery_id=row["id"])
        except Exception as exc:  # noqa: BLE001 - the message is kept
            self._log(session_id, f"Could not steer the running turn, so the message was queued: {exc}")
            self.store.update_delivery(row["id"], expect=("dispatched",), state="pending", mode="queue")

    # --------------------------------------------------------- queue actions
    def _queued_row(self, session_id: str, item_id: str) -> dict[str, Any]:
        row = self.store.get_delivery(item_id)
        if row is None or row["session_id"] != session_id or row["mode"] == "send" or row["state"] not in WAITING:
            raise DeliveryError(404, "That message is no longer queued.")
        if row["state"] != "pending":
            raise DeliveryError(409, "That message was already sent to the agent.")
        return row

    def cancel(self, session_id: str, item_id: str) -> dict[str, Any]:
        with self.lock(session_id):
            row = self._queued_row(session_id, item_id)
            if not self.store.update_delivery(row["id"], expect=("pending",), state="cancelled"):
                raise DeliveryError(409, "That message was already sent to the agent.")
            self._changed(session_id)
            return self.inbox(session_id)

    def steer_item(self, session: dict[str, Any], item_id: str, ensure: Callable[[], None]) -> dict[str, Any]:
        """Send a queued message now: as a steer during a turn, as the next turn otherwise."""

        session_id = session["id"]
        with self.lock(session_id):
            row = self._queued_row(session_id, item_id)
            if session_id in self._stopping:
                raise DeliveryError(409, "The agent is stopping.")
            _held, question = self.store.get_inbox(session_id)
            if question and not self.busy(session_id):
                raise DeliveryError(409, "The agent is waiting for an answer to its question. Answer it first.")
            try:
                if self.busy(session_id):
                    if self.store.update_delivery(row["id"], expect=("pending",), state="dispatched", mode="steer"):
                        self._steer(session_id, self.store.get_delivery(row["id"]))
                else:
                    self._send_now(session, row, ensure, keep=True)
            finally:
                self._changed(session_id)
            return self.inbox(session_id)

    def resume(self, session: dict[str, Any], ensure: Callable[[], None]) -> dict[str, Any]:
        """Release a held queue. When the agent is idle and no question is
        open, the first queued message is sent now."""

        session_id = session["id"]
        with self.lock(session_id):
            self.store.set_inbox(session_id, held=False)
            _held, question = self.store.get_inbox(session_id)
            waiting = self.store.list_deliveries(session_id, ("pending",))
            try:
                if waiting and not question and not self.busy(session_id) and session_id not in self._stopping:
                    self._send_now(session, waiting[0], ensure, keep=True)
            except Exception:
                self.store.set_inbox(session_id, held=True)
                raise
            finally:
                self._changed(session_id)
            return self.inbox(session_id)

    @_driver_hook
    def hold(self, session_id: str) -> None:
        """After Stop, a failed turn, or a driver exit: what is queued waits for
        the user. It takes no lock: it runs on the driver's stdout thread while
        a request may hold the lock waiting for that thread's last events."""

        self._hold_if_queued(session_id)
        self._changed(session_id)

    def _pump(self, session: dict[str, Any]) -> None:
        """Send the next queued message by itself, if nothing stands in the way."""

        session_id = session["id"]
        if session_id in self._stopping or not self.processes.is_alive(session_id) or self.busy(session_id):
            return
        held, question = self.store.get_inbox(session_id)
        waiting = self.store.list_deliveries(session_id, ("pending",))
        if held or question or not waiting:
            return
        reason = self._blocked(session_id)
        if reason:
            self.store.set_inbox(session_id, held=True)
            self._log(session_id, f"The queued messages wait: {reason}")
            return
        try:
            # HTTP messages already have a restart reservation. A driver
            # finishing a turn runs on its own thread and needs one too.
            with updates.restart_lock:
                if updates.restart_requested:
                    self.store.set_inbox(session_id, held=True)
                    return
                self._dispatch(session, waiting[0])
        except Exception as exc:  # noqa: BLE001 - the message stays queued
            self.store.set_inbox(session_id, held=True)
            self._log(session_id, f"Could not send the queued message: {exc}")

    # ---------------------------------------------------------- driver events
    @_driver_hook
    def idle(self, session_id: str) -> None:
        """A driver waiting for a message outside a turn (it just started or
        resumed): send what is queued, unless the queue is held."""

        with self.lock(session_id):
            if not self._in_open_turn(session_id):
                self._pump(self.store.get_session(session_id))

    @_driver_hook
    def accepted(self, session_id: str, delivery_id: str | None) -> None:
        """user_turn_accepted. A driver without delivery ids accepts the one
        message in flight."""

        if delivery_id:
            changed = self.store.update_delivery(delivery_id, expect=WAITING, state="delivered")
        else:
            in_flight = [row for row in self.store.list_deliveries(session_id, ("dispatched",)) if row["mode"] != "steer"]
            changed = bool(in_flight) and self.store.update_delivery(in_flight[0]["id"], expect=("dispatched",), state="delivered")
        if changed:
            self._changed(session_id)

    @_driver_hook
    def steer_accepted(self, session_id: str, delivery_id: str | None) -> None:
        row = self.store.get_delivery(str(delivery_id or ""))
        if row is None or row["session_id"] != session_id:
            return
        # A pending row is a steer already put back in the queue: taking it
        # here keeps it from also running as the next turn.
        record = None
        with self.store.transaction():
            if not self.store.update_delivery(row["id"], expect=WAITING, state="delivered"):
                return
            if self.store.get_session(session_id)["kind"] == "modeling":
                record = self.store.append_modeling_event(session_id, "user", {"text": row["content"], "steer": True})
                self.store.update_delivery(row["id"], event_id=record["id"])
        if record:
            self.bus.publish(session_id, {"type": "event", "event": record})
        self._changed(session_id)

    @_driver_hook
    def turn_ended(self, session_id: str, outcome: Any, question: Any = None) -> dict[str, Any] | None:
        """turn_end: put back unaccepted steers, record the agent's question,
        then send the next queued message or hold the queue. Returns the new
        question, for the alert."""

        with self.lock(session_id):
            self._turn_open.pop(session_id, None)
            steers = [row for row in self.store.list_deliveries(session_id, ("dispatched",)) if row["mode"] == "steer"]
            # Reversed, so several steers keep their order at the front.
            for row in reversed(steers):
                self._requeue(row)
            opened = parse_question(question) if outcome == "completed" else None
            if opened:
                opened = {"id": uuid.uuid4().hex, **opened}
                self.store.set_inbox(session_id, question=opened)
            if outcome == "completed":
                self._pump(self.store.get_session(session_id))
            else:
                self._hold_if_queued(session_id)
            self._changed(session_id)
            return opened

    @_driver_hook
    def exited(self, session_id: str, delivery_ids: list[str]) -> None:
        """The driver ended. Messages written to it and not taken up go back to
        the front of the queue, and the queue waits for the user."""

        with self.lock(session_id):
            self._turn_open.pop(session_id, None)
            ids = {str(delivery_id) for delivery_id in delivery_ids or []}
            # In the session's own order, reversed so they keep it at the front.
            rows = [row for row in self.store.list_deliveries(session_id, ("dispatched",)) if row["id"] in ids]
            for row in reversed(rows):
                self._requeue(row)
            self._hold_if_queued(session_id)
            self._changed(session_id)

    # ---------------------------------------------------------------- restart
    def settle_after_restart(self) -> None:
        """No driver survived the last server stop: whatever was in flight goes
        back to the queue, and every queue waits for its user."""

        for session_id in self.store.sessions_with_deliveries(WAITING):
            # Startup can be interrupted between accepting a send and opening
            # the driver. Make these messages visible and resumable too.
            for row in self.store.list_deliveries(session_id, ("pending",)):
                if row["mode"] == "send":
                    self.store.update_delivery(row["id"], mode="queue")
            for row in reversed(self.store.list_deliveries(session_id, ("dispatched",))):
                self._requeue(row)
            self._hold_if_queued(session_id)
