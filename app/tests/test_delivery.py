"""The durable message queue (app/server/delivery.py): send, queue, steer,
questions, holds, and what happens when a driver or the server goes away.

Deliveries runs here against a real AppStore and a fake driver manager, so
every rule is checked without starting an agent. The HTTP tests at the end
go through the app with the process manager patched.

    .venv/bin/python -m pytest app/tests/test_delivery.py -q
"""

from __future__ import annotations

import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from app.server import auth, main, processes as processes_module, state
from app.server.delivery import Deliveries, DeliveryError
from app.server.store import AppStore


class FakeBus:
    def __init__(self):
        self.events = []

    def publish(self, key, event):
        self.events.append(event)


class FakeProcesses:
    """One driver per test. send_message starts a turn, as a real driver does."""

    def __init__(self):
        self.alive = True
        self.turn = False
        self.fail = False
        self.sent: list[tuple[str, str | None]] = []
        self.steers: list[tuple[str, str]] = []
        self.process = object()

    def in_turn(self, session_id):
        return self.turn

    def is_alive(self, session_id):
        return self.alive

    def get(self, session_id):
        return self.process

    def send_message(self, session_id, content, *, event_id=None, delivery_id=None):
        if self.fail:
            raise RuntimeError("The agent process is not running")
        self.sent.append((content, delivery_id))
        self.turn = True

    def send_steer(self, session_id, content, *, delivery_id):
        if self.fail:
            raise RuntimeError("The agent process is not running")
        self.steers.append((content, delivery_id))


@pytest.fixture
def setup(tmp_path):
    store = AppStore(tmp_path / "app.sqlite3")
    project = store.create_project(title="Queue")
    session = store.create_session(project_id=project["id"], kind="modeling", title="Fit")
    procs = FakeProcesses()
    logs = []
    queue = Deliveries(store, FakeBus(), procs, log=lambda sid, text: logs.append(text))
    yield store, session, procs, queue, logs
    store.close()


def finish_turn(procs, queue, session, outcome="completed", question=None):
    """What a driver does at the end of a turn: idle, then turn_end."""
    procs.turn = False
    queue.idle(session["id"])
    return queue.turn_ended(session["id"], outcome, question)


def users(store, session):
    return [event["payload"]["text"] for event in store.list_modeling_events(session["id"]) if event["kind"] == "user"]


def queued(queue, session):
    """Messages still waiting; one sent but not yet taken up shows as dispatched."""
    return [item["content"] for item in queue.inbox(session["id"])["queue"] if item["state"] == "pending"]


# ------------------------------------------------------------------ schema
def test_an_older_database_gains_the_queue_tables_and_keeps_its_sessions(tmp_path):
    path = tmp_path / "old.sqlite3"
    store = AppStore(path)
    project = store.create_project(title="Old")
    session = store.create_session(project_id=project["id"], kind="modeling", title="Kept")
    store.close()
    with sqlite3.connect(path) as connection:  # as 0.6.x left it
        connection.execute("DROP TABLE deliveries")
        connection.execute("DROP TABLE session_inbox")

    reopened = AppStore(path)
    assert reopened.get_session(session["id"])["title"] == "Kept"
    row, created = reopened.add_delivery(session["id"], content="hi", mode="queue", state="pending", client_id="c1")
    assert created and reopened.get_inbox(session["id"]) == (False, None)
    reopened.close()


# --------------------------------------------------------- send and queue
def test_send_while_busy_is_refused_and_queue_while_idle_runs_at_once(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Build it")
    assert procs.sent[0][0] == "Build it" and procs.sent[0][1]
    with pytest.raises(DeliveryError) as refused:
        queue.post(session, "Again")
    assert refused.value.status == 409

    finish_turn(procs, queue, session)
    queue.post(session, "Next", mode="queue")
    assert [content for content, _ in procs.sent] == ["Build it", "Next"]
    assert users(store, session) == ["Build it", "Next"]


def test_a_retried_queue_message_is_recorded_once(setup):
    store, session, procs, queue, _ = setup
    procs.turn = True
    first = queue.post(session, "Later", mode="queue", client_id="c1")
    second = queue.post(session, "Later", mode="queue", client_id="c1")
    assert first["id"] == second["id"]
    assert queued(queue, session) == ["Later"]


def test_the_queue_runs_in_order_one_turn_at_a_time(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "One")
    queue.post(session, "Two", mode="queue")
    queue.post(session, "Three", mode="queue")
    queue.accepted(session["id"], procs.sent[-1][1])
    finish_turn(procs, queue, session)
    assert [content for content, _ in procs.sent] == ["One", "Two"]
    assert queued(queue, session) == ["Three"]
    queue.accepted(session["id"], None)  # an older driver without delivery ids
    finish_turn(procs, queue, session)
    assert [content for content, _ in procs.sent] == ["One", "Two", "Three"]
    assert users(store, session) == ["One", "Two", "Three"]


def test_idle_before_turn_end_does_not_let_the_queue_through(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "One")
    procs.turn = False  # the driver said "idle"; its turn_end is still on the way
    queue.idle(session["id"])
    queue.post(session, "Two", mode="queue")
    with pytest.raises(DeliveryError):
        queue.post(session, "Now")
    assert [content for content, _ in procs.sent] == ["One"]
    queue.turn_ended(session["id"], "completed")
    assert [content for content, _ in procs.sent] == ["One", "Two"]


def test_a_started_driver_that_is_idle_drains_the_queue(setup):
    store, session, procs, queue, _ = setup
    procs.turn = True
    queue.post(session, "Waiting", mode="queue")
    procs.turn = False
    queue.idle(session["id"])  # e.g. "Session restored", no turn ran
    assert [content for content, _ in procs.sent] == ["Waiting"]


def test_cancel_works_until_the_message_is_sent(setup):
    store, session, procs, queue, _ = setup
    procs.turn = True
    keep = queue.post(session, "Keep", mode="queue")
    drop = queue.post(session, "Drop", mode="queue")
    assert queued(queue, session) == ["Keep", "Drop"]
    queue.cancel(session["id"], drop["id"])
    assert queued(queue, session) == ["Keep"]
    finish_turn(procs, queue, session)
    with pytest.raises(DeliveryError) as refused:
        queue.cancel(session["id"], keep["id"])
    assert refused.value.status in (404, 409)


def test_a_failed_send_leaves_nothing_behind(setup):
    store, session, procs, queue, _ = setup
    procs.fail = True
    with pytest.raises(RuntimeError):
        queue.post(session, "Lost", client_id="c1")
    assert users(store, session) == [] and queued(queue, session) == []
    procs.fail = False
    queue.post(session, "Lost", client_id="c1")  # the retry goes through
    assert procs.sent[0][0] == "Lost"


# ------------------------------------------------------------------ steer
def test_a_steer_is_read_by_the_running_turn(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Start")
    queue.post(session, "Keep it brief", mode="steer")
    content, delivery_id = procs.steers[0]
    assert content == "Keep it brief"
    queue.steer_accepted(session["id"], delivery_id)
    finish_turn(procs, queue, session)
    assert users(store, session) == ["Start", "Keep it brief"]
    assert queued(queue, session) == [] and [c for c, _ in procs.sent] == ["Start"]


def test_a_steer_the_turn_never_read_goes_first_in_the_queue(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Start")
    queue.post(session, "Queued", mode="queue")
    queue.post(session, "Steer", mode="steer")
    steer_id = procs.steers[0][1]
    finish_turn(procs, queue, session)
    # Same delivery id, so a driver that stored it does not run it twice.
    assert procs.sent[-1] == ("Steer", steer_id)
    assert queued(queue, session) == ["Queued"]


def test_steer_when_idle_is_a_normal_send(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Go", mode="steer")
    assert [c for c, _ in procs.sent] == ["Go"] and procs.steers == []


def test_restart_requested_during_the_budget_check_blocks_automatic_dispatch(setup, monkeypatch):
    from app.server import updates

    _, session, procs, queue, _ = setup
    queue.post(session, "Start")
    queue.post(session, "Later", mode="queue")

    def request_restart(_):
        monkeypatch.setattr(updates, "restart_requested", True)

    monkeypatch.setattr(queue, "_blocked", request_restart)
    finish_turn(procs, queue, session)
    assert [text for text, _ in procs.sent] == ["Start"]
    assert queue.inbox(session["id"])["held"]


# ------------------------------------------------------------------ holds
@pytest.mark.parametrize("outcome", ["error", "interrupted"])
def test_a_turn_that_did_not_complete_holds_the_queue(setup, outcome):
    store, session, procs, queue, _ = setup
    queue.post(session, "Start")
    queue.post(session, "Later", mode="queue")
    finish_turn(procs, queue, session, outcome)
    assert queue.inbox(session["id"])["held"] is True
    assert [c for c, _ in procs.sent] == ["Start"]
    queue.idle(session["id"])  # an idle driver does not release a hold
    assert [c for c, _ in procs.sent] == ["Start"]
    queue.resume(session, ensure=lambda: None)
    assert [c for c, _ in procs.sent] == ["Start", "Later"]
    assert queue.inbox(session["id"])["held"] is False


def test_stop_sends_nothing_and_holds(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Start")
    queue.post(session, "Later", mode="queue")
    with queue.stopping(session["id"]):
        finish_turn(procs, queue, session)  # a turn_end racing the stop
        with pytest.raises(DeliveryError):
            queue.post(session, "Now")
    assert [c for c, _ in procs.sent] == ["Start"]
    assert queue.inbox(session["id"])["held"] is True


def test_a_driver_exit_puts_unread_messages_back_in_their_order(setup):
    store, session, procs, queue, _ = setup
    initial = queue.post(session, "Start")
    first = queue.post(session, "First steer", mode="steer")
    second = queue.post(session, "Second steer", mode="steer")
    procs.alive = False
    # Ids come in any order; the queue order is the database's.
    queue.exited(session["id"], [second["id"], initial["id"], first["id"]])
    inbox = queue.inbox(session["id"])
    assert [item["content"] for item in inbox["queue"]] == ["Start", "First steer", "Second steer"]
    assert not users(store, session)
    # The composer must not also restore a draft for an item in the queue.
    removed = [event for event in queue.bus.events if event["type"] == "event_removed"]
    assert removed == [{"type": "event_removed", "event_id": initial["event_id"], "requeued": True}]
    assert inbox["held"] is True


def test_past_the_spending_limit_a_queued_message_waits_held(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Later", mode="queue", hold=True)
    assert procs.sent == []
    assert queue.inbox(session["id"]) | {"queue": None} == {"queue": None, "held": True, "question": None}


def test_a_restart_holds_every_queue(tmp_path):
    store = AppStore(tmp_path / "app.sqlite3")
    project = store.create_project(title="Restart")
    session = store.create_session(project_id=project["id"], kind="reconstruction", title="Run")
    store.add_delivery(session["id"], content="Later", mode="queue", state="pending")
    store.add_delivery(session["id"], content="In flight", mode="queue", state="dispatched")
    store.close()

    reopened = AppStore(tmp_path / "app.sqlite3")
    queue = Deliveries(reopened, FakeBus(), FakeProcesses())
    queue.settle_after_restart()
    inbox = queue.inbox(session["id"])
    assert [item["content"] for item in inbox["queue"]] == ["In flight", "Later"]
    assert inbox["held"] is True and all(item["state"] == "pending" for item in inbox["queue"])
    reopened.close()


# --------------------------------------------------------------- questions
def test_a_question_holds_the_queue_until_answered(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Report")
    follow = queue.post(session, "Summarize afterward", mode="queue")
    question = finish_turn(procs, queue, session, question={"prompt": "Which format?", "options": ["Table", "List"]})
    assert question["options"] == ["Table", "List"]
    assert queue.inbox(session["id"])["question"] == question
    assert [c for c, _ in procs.sent] == ["Report"]  # the follow-up does not answer it

    # A late steer and a promoted item do not answer it either.
    queue.post(session, "Brief please", mode="steer")
    with pytest.raises(DeliveryError):
        queue.steer_item(session, follow["id"], ensure=lambda: None)
    queue.resume(session, ensure=lambda: None)
    assert [c for c, _ in procs.sent] == ["Report"]

    with pytest.raises(DeliveryError) as stale:
        queue.post(session, "Table", question_id="an-older-question")
    assert stale.value.status == 409
    queue.post(session, "Table", question_id=question["id"])
    assert queue.inbox(session["id"])["question"] is None
    finish_turn(procs, queue, session)
    finish_turn(procs, queue, session)
    assert [c for c, _ in procs.sent] == ["Report", "Table", "Summarize afterward", "Brief please"]


def test_a_plain_send_answers_the_question_for_older_clients(setup):
    store, session, procs, queue, _ = setup
    queue.post(session, "Report")
    finish_turn(procs, queue, session, question={"prompt": "Which format?"})
    queue.post(session, "Table")
    assert queue.inbox(session["id"])["question"] is None


def test_a_question_alerts_once_as_a_question(monkeypatch):
    sent = []
    monkeypatch.setattr(state, "_queue_alert", lambda sid, event, **kw: sent.append((event, kw.get("detail"))))
    state._alert_on_turn_end("s", "completed", {"id": "q", "prompt": "Which format?", "options": []})
    state._alert_on_turn_end("s", "completed", None)
    assert sent == [("question", "Which format?"), (None, None)]


# ----------------------------------------------------------- robustness
def test_an_error_in_a_driver_hook_is_logged_not_raised(setup):
    store, session, procs, queue, logs = setup
    store.close()
    assert queue.accepted(session["id"], "x") is None
    assert queue.turn_ended(session["id"], "completed") is None
    assert logs and logs[0].startswith("Message queue:")


def test_stop_does_not_drop_a_driver_started_meanwhile(monkeypatch):
    manager = processes_module.ProcessManager(on_event=lambda *a: None, on_log=lambda *a: None)

    class Driver:
        def __init__(self, on_shutdown=None):
            self.on_shutdown = on_shutdown

        def shutdown(self, timeout=10.0):
            if self.on_shutdown:
                self.on_shutdown()

    replacement = Driver()
    old = Driver(on_shutdown=lambda: manager._register_for_test(replacement))
    manager._register_for_test = lambda process: manager._processes.__setitem__("s", process)
    manager._processes["s"] = old
    manager.stop("s")
    assert manager.get("s") is replacement


# ------------------------------------------------------------------- HTTP
@pytest.fixture
def client():
    return TestClient(main.app, headers={"Authorization": f"Bearer {auth.TOKEN}"})


def test_the_inbox_routes(client, monkeypatch):
    project = state.store.create_project(title=f"Inbox {time.time_ns()}")
    session = state.store.create_session(project_id=project["id"], kind="reconstruction", title="Run",
                                         harness_session_id="h" * 32)
    base = f"/api/sessions/{session['id']}"
    busy = {"turn": True}
    sent = []
    monkeypatch.setattr(main, "_ensure_process", lambda session: None)
    monkeypatch.setattr(state.processes, "in_turn", lambda sid: busy["turn"])
    monkeypatch.setattr(state.processes, "send_message", lambda sid, content, **kw: sent.append(content))

    assert client.post(f"{base}/messages", json={"content": "Now"}).status_code == 409
    for fields in ({"client_id": "x" * 201}, {"mode": "later"}, {"mode": "queue", "question_id": "q"}):
        assert client.post(f"{base}/messages", json={"content": "Invalid", **fields}).status_code == 422
    for _ in range(2):
        response = client.post(f"{base}/messages", json={"content": "Later", "mode": "queue", "client_id": "c1"})
        assert response.status_code == 200 and response.json()["id"] == session["id"]
    client.post(f"{base}/messages", json={"content": "Drop", "mode": "queue", "client_id": "c2"})
    inbox = client.get(f"{base}/inbox").json()
    assert [(item["content"], item["mode"], item["state"], item["client_id"]) for item in inbox["queue"]] == [
        ("Later", "queue", "pending", "c1"), ("Drop", "queue", "pending", "c2")]
    assert inbox["held"] is False and inbox["question"] is None

    after_cancel = client.delete(f"{base}/queue/{inbox['queue'][1]['id']}").json()
    assert [item["content"] for item in after_cancel["queue"]] == ["Later"]
    assert client.delete(f"{base}/queue/unknown").status_code == 404

    state.deliveries.hold(session["id"])
    assert client.get(f"{base}/inbox").json()["held"] is True
    busy["turn"] = False
    resumed = client.post(f"{base}/queue/resume").json()
    assert resumed == {"queue": [{**inbox["queue"][0], "state": "dispatched"}], "held": False, "question": None}
    assert sent == ["Later"]
    assert client.post(f"{base}/messages", json={"content": "x", "question_id": "nope"}).status_code == 409
