"""Tests for side chats: read-only questions about a session (app/server/side_chats.py).

No provider is called: a fake client stands in for the model, and a harness
database written here stands in for a reconstruction transcript.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_side_chats.py -q
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.server import routes_side_chats, side_chats, state
from app.server.state import bus, processes, store
from app.server.trace import HarnessTraceReader

HARNESS_SCHEMA = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, status TEXT, provider TEXT, model TEXT, reasoning_json TEXT,
    recursion_config_json TEXT, cryosparc_url TEXT, cryosparc_email TEXT, project_uid TEXT, workspace_uid TEXT,
    manifest_json TEXT, last_error TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE conversation_items (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, sequence INTEGER NOT NULL,
    origin TEXT NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (session_id, sequence));
CREATE TABLE recursive_calls (id INTEGER PRIMARY KEY, session_id TEXT);
"""


class FakeModel:
    """Answers every request with fixed text and records what it was sent."""

    def __init__(self, answer="The run used 2.1 Å resolution.", *, error=None, gate=None, context=None):
        self.answer = answer
        self.error = error
        self.gate = gate
        self.requests = []
        if context:
            self.context = context
            self.settings = {"output": 1024}

    def create(self, **request):
        self.requests.append(request)
        if self.gate is not None:
            assert self.gate.wait(10)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            output_text=self.answer,
            model=request["model"],
            usage={"input_tokens": 1000, "output_tokens": 200},
        )


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(routes_side_chats.router)
    return TestClient(app)


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setattr(state, "openai_key", lambda: "sk-test")
    monkeypatch.setattr(state, "anthropic_key", lambda: "sk-ant-test")


@pytest.fixture
def model(monkeypatch, keys):
    fake = FakeModel()
    connected = []

    def connect(provider, effort, session_id):
        connected.append((provider, effort, session_id))
        return fake

    monkeypatch.setattr(side_chats, "connect", connect)
    fake.connected = connected
    return fake


@pytest.fixture
def project():
    return store.create_project(title=f"Side chat test {time.time_ns()}")


@pytest.fixture
def modeling(project):
    session = store.create_session(
        project_id=project["id"], kind="modeling", title="Build the model",
        config={"model": "gpt-5.5", "reasoning_effort": "high", "spending_limit_usd": None}, status="running",
    )
    store.append_modeling_event(session["id"], "user", {"text": "Fit chain A into map_A.mrc"})
    store.append_modeling_event(session["id"], "tool_call", {"name": "run_cryozeta", "arguments": {"map": "map_A.mrc"}})
    store.append_modeling_event(session["id"], "tool_output", {"name": "run_cryozeta", "text": "Q-score 0.71", "ok": True})
    store.append_modeling_event(session["id"], "answer", {"text": "Chain A fits with Q-score 0.71."})
    return store.get_session(session["id"])


@pytest.fixture
def harness(tmp_path, monkeypatch):
    path = tmp_path / "sessions.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.executescript(HARNESS_SCHEMA)
    monkeypatch.setattr(state, "trace_reader", HarnessTraceReader(path))

    def add(harness_id, items):
        with sqlite3.connect(path) as connection:
            connection.execute("INSERT OR IGNORE INTO sessions (id, status) VALUES (?, 'running')", (harness_id,))
            start = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) FROM conversation_items WHERE session_id = ?", (harness_id,)
            ).fetchone()[0]
            for offset, (origin, payload) in enumerate(items, 1):
                connection.execute(
                    "INSERT INTO conversation_items (session_id, sequence, origin, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (harness_id, start + offset, origin, json.dumps(payload), "2026-12-26T00:00:00+00:00"),
                )

    return add


@pytest.fixture
def reconstruction(project, harness):
    harness_id = f"h-{time.time_ns()}"
    harness(harness_id, [
        ("bootstrap", {"role": "developer", "content": "SECRET SYSTEM PROMPT"}),
        ("bootstrap", {"role": "user", "content": "Process EMPIAR-10025 to high resolution"}),
        ("model", {"type": "function_call", "name": "run_code", "call_id": "c1", "arguments": json.dumps({"code": "submit('homo_refine')"})}),
        ("tool", {"type": "function_call_output", "call_id": "c1", "output": json.dumps({"ok": True, "stdout": "J42 resolution 2.8 Å"})}),
        ("model", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "J42 reached 2.8 Å."}]}),
    ])
    session = store.create_session(
        project_id=project["id"], kind="reconstruction", title="T20S", harness_session_id=harness_id,
        config={"agent": {"model": "claude-opus-5-5", "provider": "anthropic", "reasoning_effort": "xhigh"},
                "manifest": {"user_goal": "A 2.5 Å map of T20S"}},
        status="running",
    )
    return session


def ask(client, session, content="What resolution did it reach?", client_id=None, chat_id=None):
    body = {"content": content, "client_id": client_id or f"c-{time.time_ns()}"}
    if chat_id:
        body["chat_id"] = chat_id
    return client.post(f"/api/sessions/{session['id']}/side-chats", json=body)


def system_text(request):
    return request["input"][0]["content"][0]["text"]


# ------------------------------------------------------------------ tests
def test_modeling_side_chat_answers_from_parent_context(client, model, modeling):
    response = ask(client, modeling)
    assert response.status_code == 200, response.text
    chat = response.json()
    assert chat["title"] == "What resolution did it reach?"
    assert [(m["role"], m["content"]) for m in chat["messages"]] == [
        ("user", "What resolution did it reach?"),
        ("assistant", "The run used 2.1 Å resolution."),
    ]
    [request] = model.requests
    assert "tools" not in request
    assert request["model"] == "gpt-5.5"
    assert request["input"][0]["role"] == "developer"
    system = system_text(request)
    assert "Fit chain A into map_A.mrc" in system and "Q-score 0.71" in system and "run_cryozeta" in system
    assert request["input"][-1] == {"role": "user", "content": [{"type": "input_text", "text": "What resolution did it reach?"}]}
    # The session's provider, at low effort for a quick answer.
    assert model.connected == [("openai", "low", modeling["id"])]

    listed = client.get(f"/api/sessions/{modeling['id']}/side-chats").json()
    assert [c["id"] for c in listed["chats"]] == [chat["id"]]
    assert listed["chats"][0]["messages"] == chat["messages"]


def test_reconstruction_side_chat_reads_transcript_tail(client, model, reconstruction):
    response = ask(client, reconstruction)
    assert response.status_code == 200, response.text
    system = system_text(model.requests[0])
    assert "J42 resolution 2.8 Å" in system and "submit('homo_refine')" in system and "J42 reached 2.8 Å." in system
    assert "Process EMPIAR-10025" in system and "A 2.5 Å map of T20S" in system
    # The agent's own instructions are not part of the record.
    assert "SECRET SYSTEM PROMPT" not in system
    assert model.connected == [("anthropic", "low", reconstruction["id"])]
    assert model.requests[0]["model"] == "claude-opus-5-5"


def test_imported_reconstruction_uses_harness_model(client, model, project, harness):
    harness("imported-1", [("model", {"type": "message", "role": "assistant", "content": "Done."})])
    connection = sqlite3.connect(state.trace_reader.path)
    connection.execute("UPDATE sessions SET model = 'gpt-5.4', provider = 'openai' WHERE id = 'imported-1'")
    connection.commit()
    connection.close()
    session = store.create_session(project_id=project["id"], kind="reconstruction", title="Imported",
                                   harness_session_id="imported-1", config={"imported": True}, status="stopped")
    assert ask(client, session).status_code == 200
    assert model.requests[0]["model"] == "gpt-5.4"
    assert model.connected[0][0] == "openai"


def test_follow_up_sends_history_and_parent_is_untouched(client, model, modeling, monkeypatch):
    # The agent is working; side chats still answer and leave it alone.
    monkeypatch.setattr(processes, "status", lambda sid: {"running": True, "state": "running", "detail": "Fitting"})
    for name in ("send_message", "interrupt", "stop", "pause", "resume"):
        monkeypatch.setattr(processes, name, lambda *a, **k: pytest.fail("side chats must not drive the agent"))
    before_session = store.get_session(modeling["id"])
    before_events = store.list_modeling_events(modeling["id"])

    first = ask(client, modeling, "What did it fit?").json()
    second = ask(client, modeling, "And the Q-score?", chat_id=first["id"])
    assert second.status_code == 200
    assert second.json()["id"] == first["id"]
    assert [m["content"] for m in second.json()["messages"]] == [
        "What did it fit?", "The run used 2.1 Å resolution.", "And the Q-score?", "The run used 2.1 Å resolution.",
    ]
    follow_up = model.requests[1]["input"]
    assert [item["role"] for item in follow_up] == ["developer", "user", "assistant", "user"]
    assert "The agent is working now" in system_text(model.requests[1])

    after_session = store.get_session(modeling["id"])
    assert after_session["status"] == "running"
    assert after_session["updated_at"] == before_session["updated_at"]
    assert store.list_modeling_events(modeling["id"]) == before_events


def test_same_client_id_answers_once(client, model, modeling):
    first = ask(client, modeling, client_id="retry-1")
    again = ask(client, modeling, client_id="retry-1")
    assert again.status_code == 200
    assert again.json() == first.json()
    assert len(model.requests) == 1
    assert len(client.get(f"/api/sessions/{modeling['id']}/side-chats").json()["chats"]) == 1


def test_concurrent_resend_waits_for_the_first_request(client, monkeypatch, keys, modeling):
    gate = threading.Event()
    fake = FakeModel(gate=gate)
    monkeypatch.setattr(side_chats, "connect", lambda *a: fake)
    results = []
    threads = [threading.Thread(target=lambda: results.append(ask(client, modeling, client_id="same"))) for _ in range(2)]
    for thread in threads:
        thread.start()
        time.sleep(0.2)
    gate.set()
    for thread in threads:
        thread.join(10)
    assert [r.status_code for r in results] == [200, 200]
    assert results[0].json()["id"] == results[1].json()["id"]
    assert len(fake.requests) == 1


def test_failed_answer_persists_nothing_and_retry_works(client, monkeypatch, keys, modeling):
    failing = FakeModel(error=RuntimeError("connection reset"))
    monkeypatch.setattr(side_chats, "connect", lambda *a: failing)
    response = ask(client, modeling, client_id="flaky")
    assert response.status_code == 502
    assert client.get(f"/api/sessions/{modeling['id']}/side-chats").json() == {"chats": []}
    assert store.session_usage(modeling["id"]) == []

    working = FakeModel()
    monkeypatch.setattr(side_chats, "connect", lambda *a: working)
    retry = ask(client, modeling, client_id="flaky")
    assert retry.status_code == 200
    assert len(retry.json()["messages"]) == 2


def test_refusal_is_not_a_server_error(client, monkeypatch, keys, modeling):
    monkeypatch.setattr(side_chats, "connect", lambda *a: FakeModel(error=side_chats.llm_client.ModelRefusal("declined")))
    assert ask(client, modeling).status_code == 422


def test_usage_is_added_to_the_session(client, model, modeling):
    events = bus.subscribe(modeling["id"])
    try:
        chat = ask(client, modeling, client_id="usage-1").json()
        seen = []
        while True:
            try:
                seen.append(events.get_nowait())
            except queue.Empty:
                break
    finally:
        bus.unsubscribe(modeling["id"], events)
    [row] = store.session_usage(modeling["id"])
    assert row["model"] == "gpt-5.5" and row["requests"] == 1
    assert row["input_tokens"] == 1000 and row["output_tokens"] == 200
    assert row["cost_usd"] > 0 and row["unpriced_requests"] == 0
    types = [event["type"] for event in seen]
    assert "usage" in types
    assert {"type": "side_chats", "chat_id": chat["id"], "origin": "usage-1"} in seen


def test_spending_limit_blocks_side_chats(client, model, modeling):
    store.update_session(modeling["id"], config={**modeling["config"], "spending_limit_usd": 1.0})
    store.add_usage(modeling["id"], "gpt-5.5", {"input_tokens": 10}, 2.0)
    response = ask(client, modeling)
    assert response.status_code == 409
    assert response.json()["detail"]["spending_limit"] is True
    assert model.requests == []


def test_reaching_the_limit_pauses_the_agent_but_never_resumes_it(client, model, modeling, monkeypatch):
    store.update_session(modeling["id"], config={**modeling["config"], "spending_limit_usd": 0.01})
    paused, resumed = [], []
    monkeypatch.setattr(processes, "pause", lambda sid, detail: paused.append(sid))
    monkeypatch.setattr(processes, "resume", lambda sid: resumed.append(sid))
    assert ask(client, modeling).status_code == 200  # about $0.011
    assert paused == [modeling["id"]] and resumed == []


def test_chats_are_scoped_to_their_session(client, model, project, modeling):
    other = store.create_session(project_id=project["id"], kind="modeling", title="Other", config={"model": "gpt-5.5"})
    chat = ask(client, modeling).json()
    assert ask(client, other, chat_id=chat["id"]).status_code == 404
    assert client.delete(f"/api/sessions/{other['id']}/side-chats/{chat['id']}").status_code == 204
    assert len(client.get(f"/api/sessions/{modeling['id']}/side-chats").json()["chats"]) == 1
    assert client.get("/api/sessions/missing/side-chats").status_code == 404


def test_delete_chat_and_session_cascade(client, model, project, modeling):
    events = bus.subscribe(modeling["id"])
    first = ask(client, modeling).json()
    second = ask(client, modeling, "Another question").json()
    response = client.delete(f"/api/sessions/{modeling['id']}/side-chats/{first['id']}")
    assert response.status_code == 204 and response.content == b""
    published = []
    while not events.empty():
        published.append(events.get_nowait())
    bus.unsubscribe(modeling["id"], events)
    assert {"type": "side_chats", "chat_id": first["id"], "origin": None} in published
    assert [c["id"] for c in client.get(f"/api/sessions/{modeling['id']}/side-chats").json()["chats"]] == [second["id"]]

    store.delete_session(modeling["id"])
    with store._lock:
        chats = store._connection.execute("SELECT COUNT(*) FROM side_chats WHERE session_id = ?", (modeling["id"],)).fetchone()[0]
        messages = store._connection.execute(
            "SELECT COUNT(*) FROM side_chat_messages WHERE session_id = ?", (modeling["id"],)
        ).fetchone()[0]
    assert chats == 0 and messages == 0


def test_chat_deleted_while_answering(client, model, monkeypatch, modeling):
    chat = ask(client, modeling).json()
    blocking = FakeModel(gate=threading.Event())
    monkeypatch.setattr(side_chats, "connect", lambda *a: blocking)
    result = []
    thread = threading.Thread(target=lambda: result.append(ask(client, modeling, "Follow-up", chat_id=chat["id"])))
    thread.start()
    for _ in range(50):
        if blocking.requests:
            break
        time.sleep(0.05)
    # A second question in the same chat waits its turn.
    assert ask(client, modeling, "Too soon", chat_id=chat["id"]).status_code == 409
    client.delete(f"/api/sessions/{modeling['id']}/side-chats/{chat['id']}")
    blocking.gate.set()
    thread.join(10)
    assert result[0].status_code == 404
    # The answer was paid for, so it still counts.
    assert sum(row["requests"] for row in store.session_usage(modeling["id"])) >= 2


def test_bad_requests(client, model, modeling):
    url = f"/api/sessions/{modeling['id']}/side-chats"
    assert client.post(url, json={"content": "  ", "client_id": "x"}).status_code == 400
    assert client.post(url, json={"content": "hi"}).status_code == 400
    assert client.post(url, json=["hi"]).status_code == 400
    assert client.post(url, json={"content": "x" * (side_chats.MAX_QUESTION_CHARS + 1), "client_id": "y"}).status_code == 422
    assert client.post(url, json={"content": "hi", "client_id": "z", "chat_id": "nope"}).status_code == 404
    assert model.requests == []


def test_missing_api_key_is_reported(client, monkeypatch, modeling):
    monkeypatch.setattr(state, "openai_key", lambda: "")
    monkeypatch.setattr(side_chats, "connect", lambda *a: pytest.fail("no client without a key"))
    response = ask(client, modeling)
    assert response.status_code == 400
    assert response.json()["detail"]["setup"] == "openai"


def test_context_keeps_the_newest_items_within_budget(model, modeling):
    for index in range(30):
        store.append_modeling_event(modeling["id"], "answer", {"text": f"step {index} " + "x" * 200})
    text = side_chats.parent_context(store.get_session(modeling["id"]), budget=1000)
    assert "[Earlier items are left out.]" in text
    assert "step 29" in text and "step 0 " not in text
    assert len(text) < 2000


def test_local_model_fits_its_context(client, monkeypatch, project):
    session = store.create_session(project_id=project["id"], kind="modeling", title="Local",
                                   config={"model": "ollama/gemma4:31b"})
    for index in range(200):
        store.append_modeling_event(session["id"], "answer", {"text": "y" * 500})
    fake = FakeModel(context=8192)
    monkeypatch.setattr(side_chats, "connect", lambda *a: fake)
    response = ask(client, session)
    assert response.status_code == 200, response.text
    [request] = fake.requests
    assert "max_output_tokens" not in request
    # (8192 - 1024 - 1500) tokens at 1.5 characters a token, plus the fixed prompt.
    assert len(system_text(request)) < 8_500 + len(side_chats.SYSTEM_PROMPT) + 500
    [row] = store.session_usage(session["id"])
    assert row["cost_usd"] == 0 and row["unpriced_requests"] == 0


def test_answer_stored_just_before_ownership_is_not_asked_again(client, model, modeling, monkeypatch):
    first = ask(client, modeling, client_id="race").json()
    real = store.answered_chat_id
    calls = []

    def late(session_id, client_id):
        # The first look misses the answer, as when another request stores it just after.
        calls.append(client_id)
        return None if len(calls) == 1 else real(session_id, client_id)

    monkeypatch.setattr(store, "answered_chat_id", late)
    again = ask(client, modeling, client_id="race")
    assert again.status_code == 200 and again.json()["id"] == first["id"]
    assert len(model.requests) == 1


def test_provider_error_text_is_not_shown(client, monkeypatch, keys, modeling):
    secret = "Incorrect API key provided: sk-proj-THISISSECRET"
    monkeypatch.setattr(side_chats, "connect", lambda *a: FakeModel(error=RuntimeError(secret)))
    response = ask(client, modeling)
    assert response.status_code == 502
    assert "THISISSECRET" not in response.text and "RuntimeError" in response.text


def test_limit_lowered_while_answering_is_applied(client, monkeypatch, keys, modeling):
    gate = threading.Event()
    fake = FakeModel(gate=gate)
    monkeypatch.setattr(side_chats, "connect", lambda *a: fake)
    paused = []
    monkeypatch.setattr(processes, "pause", lambda sid, detail: paused.append(sid))
    result = []
    thread = threading.Thread(target=lambda: result.append(ask(client, modeling)))
    thread.start()
    for _ in range(50):
        if fake.requests:
            break
        time.sleep(0.05)
    # The user sets a limit the answer goes over.
    store.update_session(modeling["id"], config={**modeling["config"], "spending_limit_usd": 0.01})
    gate.set()
    thread.join(10)
    assert result[0].status_code == 200
    assert paused == [modeling["id"]]
