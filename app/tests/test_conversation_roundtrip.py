"""Exercise follow-ups across HTTP, subprocess stdin, agent checkpoints and the transcript."""

import json
import threading
import time

from fastapi.testclient import TestClient

from app.server import auth, files, processes, state
from app.server.main import app
from app.tests import fake_responses as fake
from app.tests.test_modeling_driver import needs_modeling_python


def wait_for(read):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        value = read()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("The expected conversation update never arrived")


@needs_modeling_python
def test_steer_question_and_queued_followup(monkeypatch):
    """A queued follow-up must never accidentally answer a later question."""
    model = fake.FakeResponsesServer()
    monkeypatch.setenv("OPENAI_BASE_URL", model.url)
    monkeypatch.setattr(state, "openai_key", lambda: "local-test-only")
    monkeypatch.setattr(processes, "MODELING_SANDBOX_ROOT", files.MODELING_SANDBOX_ROOT)
    client = TestClient(app, headers={"Authorization": f"Bearer {auth.TOKEN}"})
    project = state.store.create_project(title=f"Conversation {time.time_ns()}")
    started = threading.Event()
    release = threading.Event()

    def first_request(_):
        started.set()
        release.wait(30)
        return fake.response(fake.run_code("print('ready')"))

    question = {"prompt": "Which format?", "options": ["Table", "List"]}
    model.add(
        first_request,
        fake.response(fake.message("```cryopilot-question\n" + json.dumps(question) + "\n```")),
        fake.response(fake.message("Table ready.")),
        fake.response(fake.message("Follow-up complete.")),
    )
    session_id = None
    try:
        created = client.post(f"/api/projects/{project['id']}/sessions/modeling",
                              json={"model": "gpt-5.5", "prompt": "Start the report"})
        assert created.status_code == 200, created.text
        session_id = created.json()["id"]
        base = f"/api/sessions/{session_id}"

        def send(content, client_id, **fields):
            result = client.post(f"{base}/messages", json=dict(content=content, client_id=client_id, **fields))
            assert result.status_code == 200, result.text

        def inbox():
            return client.get(f"{base}/inbox").json()

        assert started.wait(30)
        send("Keep it brief", "steering", mode="steer")
        # Retry after a lost HTTP response on a second connection.
        for _ in range(2):
            send("Summarize afterward", "followup", mode="queue")
        release.set()
        pending = wait_for(lambda: inbox()["question"])
        assert pending["options"] == question["options"]
        assert len(model.requests) == 2
        assert "Keep it brief" in json.dumps(model.requests[1]["input"])
        assert "Summarize afterward" not in json.dumps(model.requests[1]["input"])
        send("Table", "answer", question_id=pending["id"])
        wait_for(lambda: state.last_root_answer(state.store.list_modeling_events(session_id)) == "Follow-up complete.")
        assert not inbox()["queue"] and not inbox()["question"]
        events = state.store.list_modeling_events(session_id)
        assert [e["payload"]["text"] for e in events if e["kind"] == "user"] == [
            "Start the report", "Keep it brief", "Table", "Summarize afterward",
        ]
        assert len(model.requests) == 4
    finally:
        release.set()
        if session_id:
            state.processes.stop(session_id)
        model.close()


def test_crash_during_dispatch_keeps_one_visible_message(tmp_path, monkeypatch):
    """Crashing before or during dispatch cannot orphan a user event or hide a send."""
    import pytest
    from app.server.delivery import Deliveries
    from app.server.store import AppStore

    path = tmp_path / "app.sqlite"
    store = AppStore(path)
    project = store.create_project(title="Testing")
    session = store.create_session(project_id=project["id"], kind="modeling", title="Model")
    sid = session["id"]
    row, _ = store.add_delivery(sid, content="Start", mode="send", state="pending", client_id="first")
    deliveries = Deliveries(store, state.bus, None)

    def crash(*args, **kwargs):
        raise SystemExit

    with monkeypatch.context() as context:
        context.setattr(store, "update_delivery", crash)
        with pytest.raises(SystemExit):
            deliveries._dispatch(session, row)
    store.close()
    store = AppStore(path)
    try:
        deliveries = Deliveries(store, state.bus, None)
        deliveries.settle_after_restart()
        assert store.list_modeling_events(sid) == []
        assert deliveries.inbox(sid)["held"]
        assert [item["client_id"] for item in deliveries.inbox(sid)["queue"]] == ["first"]
    finally:
        store.close()
