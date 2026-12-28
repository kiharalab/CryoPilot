"""Steering, delivery ids and questions in the driver protocol and the real modeling driver.

The end-to-end tests reuse the fake Responses server and driver fixtures of
test_modeling_driver.py.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_driver_steering.py -q
"""

from __future__ import annotations

import io
import json
import time
from unittest import mock

from app.server.drivers.protocol import CommandReader, SteerInbox
from app.tests import fake_responses as F
from app.tests.test_modeling_driver import (  # noqa: F401  (pytest fixtures)
    matplotlib_cache, named, needs_modeling_python, sandbox, server, start,
)

STEER = "Also report the map's voxel size."
QUESTION = {"prompt": "Which map should I fit next?", "options": ["tiny.mrc", "A new map"]}


# ------------------------------------------------------------------ the inbox
def test_a_closed_inbox_drops_steers_and_closing_returns_the_untaken_ones():
    inbox = SteerInbox()
    assert not inbox.add({"op": "steer", "content": "early", "delivery_id": "a"})
    inbox.open()
    assert inbox.add({"op": "steer", "content": " first ", "delivery_id": "b"})
    assert not inbox.add({"op": "steer", "content": "no id"})
    assert not inbox.add({"op": "steer", "content": "  ", "delivery_id": "c"})
    assert inbox.take() == [{"content": "first", "delivery_id": "b"}]
    assert inbox.take() == []
    assert inbox.add({"op": "steer", "content": "second", "delivery_id": "d"})
    assert inbox.close() == [{"content": "second", "delivery_id": "d"}]
    assert not inbox.add({"op": "steer", "content": "late", "delivery_id": "e"})
    inbox.open()
    assert inbox.take() == []  # nothing from an earlier turn carries over


def test_the_reader_hands_steers_to_the_inbox_at_once_and_queues_messages():
    inbox = SteerInbox()
    inbox.open()
    lines = [
        {"op": "message", "content": "hello", "delivery_id": "m1"},
        {"op": "steer", "content": "steer it", "delivery_id": "s1"},
    ]
    stdin = io.StringIO("".join(json.dumps(line) + "\n" for line in lines))
    with mock.patch("sys.stdin", stdin):
        reader = CommandReader(steers=inbox)
        assert reader.next(timeout=5) == lines[0]
        assert reader.next(timeout=5) is None  # end of input; the steer was not queued
    assert inbox.take() == [{"content": "steer it", "delivery_id": "s1"}]


# ---------------------------------------------------------------- end to end
def user_texts(request):
    return [item.get("content") for item in request["input"] if item.get("role") == "user"]


@needs_modeling_python
def test_the_driver_saves_deliveries_steers_safely_and_sends_questions(start, server, sandbox):
    answer = f"The map is 16 voxels a side.\n\n```cryopilot-question\n{json.dumps(QUESTION)}\n```\n"
    server.add(
        F.response(F.run_code("import time\ntime.sleep(2)\nprint('measured')", call_id="call_slow")),
        F.response(F.message(answer)),
        F.response(F.message("Fitting tiny.mrc.")),
    )
    driver = start()
    harness_id = driver.wait_for(lambda event: event["event"] == "session")["harness_session_id"]
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")

    # A steer while no turn runs is dropped without an event.
    driver.send(op="steer", content="An idle steer.", delivery_id="idle-1")
    driver.send(op="message", content="Measure the map.", delivery_id="m1")
    accepted = driver.wait_for(lambda event: event["event"] == "user_turn_accepted")
    assert accepted == {"event": "user_turn_accepted", "delivery_id": "m1"}
    driver.wait_for(lambda event: event["event"] == "tool_call" and event.get("call_id") == "call_slow")
    driver.send(op="steer", content=STEER, delivery_id="s1")
    steered = driver.wait_for(lambda event: event["event"] in ("steer_accepted", "turn_end"))
    assert steered == {"event": "steer_accepted", "delivery_id": "s1"}
    end = driver.wait_for(lambda event: event["event"] == "turn_end")
    assert end == {"event": "turn_end", "outcome": "completed", "question": QUESTION}

    # The steer follows the slow call's output in the second request, never the first.
    first, second = server.requests[:2]
    assert STEER not in user_texts(first)
    kinds = [(item.get("type"), item.get("call_id"), item.get("content")) for item in second["input"]]
    output = kinds.index(("function_call_output", "call_slow", None))
    assert next(i for i, kind in enumerate(kinds) if kind[2] == STEER) > output
    assert "An idle steer." not in json.dumps(server.requests)

    # A resend of a saved message is acknowledged and not run again.
    driver.send(op="message", content="Measure the map.", delivery_id="m1")
    again = driver.wait_for(lambda event: event["event"] == "turn_end")
    assert again == {"event": "turn_end", "outcome": "completed", "duplicate": True}
    assert {"event": "user_turn_accepted", "delivery_id": "m1", "duplicate": True} in driver.seen
    assert len(server.requests) == 2

    # A legacy message (no delivery id) still works, and the answer has no question.
    legacy = driver.turn("Fit tiny.mrc.")
    assert {"event": "user_turn_accepted"} in legacy
    assert named(legacy, "turn_end") == [{"event": "turn_end", "outcome": "completed"}]
    assert driver.shutdown() == 0

    from session_store import SessionStore

    with SessionStore(sandbox / "modeling_harness.sqlite3") as store:
        assert store.has_delivery(harness_id, "m1") and store.has_delivery(harness_id, "s1")
        assert not store.has_delivery(harness_id, "idle-1")
        origins = [(item.origin, item.payload.get("content")) for item in store.list_conversation_items(harness_id)
                   if item.payload.get("role") == "user"]
        assert origins == [("bootstrap", "Measure the map."), ("steer", STEER), ("resume", "Fit tiny.mrc.")]
        developer = store.list_conversation_items(harness_id)[0].payload["content"]
        assert "```cryopilot-question" in developer


@needs_modeling_python
def test_a_steer_the_turn_never_takes_is_dropped_for_the_server_to_resend(start, server, sandbox):
    server.add(F.response(F.message("Done.")), F.response(F.message("Again.")))
    driver = start()
    harness_id = driver.wait_for(lambda event: event["event"] == "session")["harness_session_id"]
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    driver.send(op="pause", detail="Spending limit")
    driver.send(op="message", content="Hello", delivery_id="m1")
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "paused")
    # The request on hold is already past the safe point, and it is the final
    # answer, so this steer is never taken.
    driver.send(op="steer", content=STEER, delivery_id="s1")
    time.sleep(0.5)
    driver.send(op="resume")
    driver.wait_for(lambda event: event["event"] == "turn_end")
    driver.send(op="steer", content="Too late.", delivery_id="s2")  # after turn_end
    later = driver.turn("Next.")
    assert not named(driver.seen, "steer_accepted")
    assert STEER not in json.dumps(server.requests) and "Too late." not in json.dumps(server.requests)
    assert named(later, "turn_end") == [{"event": "turn_end", "outcome": "completed"}]
    assert driver.shutdown() == 0

    from session_store import SessionStore

    with SessionStore(sandbox / "modeling_harness.sqlite3") as store:
        assert store.has_delivery(harness_id, "m1")
        assert not store.has_delivery(harness_id, "s1") and not store.has_delivery(harness_id, "s2")


@needs_modeling_python
def test_a_message_stopped_before_it_runs_is_still_saved_before_its_acknowledgement(start, server, sandbox):
    import os
    import signal

    server.add(F.response(F.message("Answered.")))
    driver = start()
    harness_id = driver.wait_for(lambda event: event["event"] == "session")["harness_session_id"]
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    os.kill(driver.process.pid, signal.SIGINT)
    driver.send(op="message", content="Hello", delivery_id="m1")
    assert driver.wait_for(lambda event: event["event"] == "user_turn_accepted") == {
        "event": "user_turn_accepted", "delivery_id": "m1"}
    assert driver.wait_for(lambda event: event["event"] == "turn_end")["outcome"] == "interrupted"
    assert server.requests == []
    assert driver.shutdown() == 0

    from session_store import SessionStore

    with SessionStore(sandbox / "modeling_harness.sqlite3") as store:
        assert store.has_delivery(harness_id, "m1")
        assert store.get_session(harness_id).status == "interrupted"


@needs_modeling_python
def test_failed_checkpoint_releases_unaccepted_message_to_app(start, server, sandbox):
    """A failed save must let the app requeue the message before another send."""
    import sqlite3

    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    with sqlite3.connect(sandbox / "modeling_harness.sqlite3") as db:
        db.execute("""CREATE TRIGGER refuse_delivery BEFORE INSERT ON deliveries
                      BEGIN SELECT RAISE(ABORT, 'simulated checkpoint error'); END""")
    driver.send(op="message", content="Keep this message", delivery_id="failed")
    failure = driver.wait_for(lambda event: event["event"] == "error")
    assert "could not be saved" in failure["message"]
    assert not named(driver.seen, "user_turn_accepted")
    assert driver.process.wait(timeout=3) != 0
    assert not server.requests


@needs_modeling_python
def test_resume_saved_message_without_repeating_its_user_item(start, server, sandbox):
    """The first process saved the message but died before acknowledging or answering."""
    from session_store import SessionStore

    original = start()
    sid = original.wait_for(lambda e: e["event"] == "session")["harness_session_id"]
    original.wait_for(lambda e: e["event"] == "status" and e["state"] == "idle")
    assert original.shutdown() == 0
    with SessionStore(sandbox / "modeling_harness.sqlite3") as store:
        store.append_items_and_checkpoint(sid, "bootstrap", [
            {"role": "developer", "content": "Reply briefly."},
            {"role": "user", "content": "Continue the report"},
        ], delivery_id="pending")

    server.add(F.response(F.message("Report complete.")))
    resumed = start("--resume", sid)
    resumed.wait_for(lambda e: e["event"] == "status" and e["state"] == "idle")
    for _ in range(2):
        resumed.send(op="message", content="Continue the report", delivery_id="pending")
        assert resumed.wait_for(lambda e: e["event"] == "turn_end")["outcome"] == "completed"
    assert len(server.requests) == 1
    assert user_texts(server.requests[0]) == ["Continue the report"]
    assert resumed.shutdown() == 0
