"""The server side of modeling sessions: the driver command line, resuming by
harness session id, the workspace-relative Inputs list, and view-only sessions.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_modeling_sessions.py -q
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.server import auth, files, main, processes as processes_module, state
from app.server.config import MODELING_SESSION_DB
from app.server.main import app
from app.server.state import VIEW_ONLY_MESSAGE, store

HEADERS = {"Authorization": f"Bearer {auth.TOKEN}"}


@pytest.fixture
def client():
    return TestClient(app, headers=HEADERS)


@pytest.fixture
def project():
    project = store.create_project(title=f"Modeling sessions {time.time_ns()}")
    files.ensure_project_dirs(project["slug"])
    return project


@pytest.fixture
def driver(monkeypatch):
    """Record driver starts and messages instead of starting processes."""

    calls = {"start": [], "messages": []}
    monkeypatch.setattr(main, "require_model_key", lambda provider: None)
    monkeypatch.setattr(state.processes, "is_alive", lambda session_id: False)
    monkeypatch.setattr(state.processes, "start_modeling", lambda session_id, **kwargs: calls["start"].append({"session_id": session_id, **kwargs}))
    monkeypatch.setattr(state.processes, "send_message", lambda session_id, content, **kwargs: calls["messages"].append(content))
    return calls


def modeling_session(project, **fields):
    return store.create_session(
        project_id=project["id"], kind="modeling", title="Fit", config={"model": "gpt-5.5", "workspace": f"workspaces/{project['slug']}"}, **fields
    )


def earlier_version_session(project):
    session = modeling_session(project, status="idle")
    store.append_modeling_event(session["id"], "user", {"text": "Build the model"})
    store.append_modeling_event(session["id"], "tool_call", {"name": "run_daq", "call_id": "1", "arguments": {}})
    store.append_modeling_event(session["id"], "tool_output", {"name": "run_daq", "call_id": "1", "text": "{}", "images": []})
    return session


# ------------------------------------------------------------ command line
class Recorded:
    def __init__(self, session_id, command, *, cwd, env, on_event, on_log, terminate_before_kill=False):
        self.session_id, self.command, self.cwd, self.env = session_id, command, cwd, env


def test_the_driver_command_line_for_a_new_and_a_resumed_session(monkeypatch):
    monkeypatch.setattr(processes_module, "AgentProcess", Recorded)
    manager = processes_module.ProcessManager(on_event=lambda *a: None, on_log=lambda *a: None)
    secrets = {"OPENAI_API_KEY": "sk-command-line-check", "CRYOZETA_PASSWORD": "zeta-command-line-check"}

    new = manager.start_modeling("s1", workspace_relative="workspaces/p", model="gpt-5.5", effort="high", max_turns=80, env=secrets)
    assert new.command[1].endswith("modeling_driver.py")
    assert new.command[2:] == ["--session-db", str(MODELING_SESSION_DB), "--workspace", "workspaces/p", "--model", "gpt-5.5",
                               "--effort", "high", "--max-turns", "80"]
    assert MODELING_SESSION_DB.name != "modeling_sessions.sqlite3"

    resumed = manager.start_modeling("s2", workspace_relative="workspaces/p", model="gpt-5.5", effort="high", max_turns=80,
                                     resume_harness_id="h" * 32, env=secrets)
    assert resumed.command[2:] == ["--session-db", str(MODELING_SESSION_DB), "--resume", "h" * 32, "--max-turns", "80"]
    for process in (new, resumed):
        assert not any(value in " ".join(process.command) for value in secrets.values())
        assert process.env["CRYOZETA_PASSWORD"] == secrets["CRYOZETA_PASSWORD"]
        assert process.env["MODELING_AGENT_SANDBOX"]


# ------------------------------------------------------------------ resume
def test_a_session_with_a_harness_session_resumes_it(client, project, driver):
    session = modeling_session(project, status="stopped")
    state.on_driver_event(session["id"], {"event": "session", "harness_session_id": "b" * 32})
    assert store.get_session(session["id"])["harness_session_id"] == "b" * 32

    response = client.post(f"/api/sessions/{session['id']}/messages", json={"content": "Continue"})

    assert response.status_code == 200, response.text
    assert driver["start"][0]["resume_harness_id"] == "b" * 32
    assert driver["messages"] == ["Continue"]


def test_a_session_whose_driver_never_started_makes_a_new_harness_session(client, project, driver):
    session = modeling_session(project, status="error")
    store.append_modeling_event(session["id"], "user", {"text": "Build the model"})
    store.append_modeling_event(session["id"], "error", {"message": "OPENAI_API_KEY is not set."})

    response = client.post(f"/api/sessions/{session['id']}/start")

    assert response.status_code == 200, response.text
    assert response.json()["view_only"] is False
    assert driver["start"][0]["resume_harness_id"] is None
    assert driver["start"][0]["workspace_relative"] == f"workspaces/{project['slug']}"


def test_the_last_message_for_alerts_is_the_root_agents(project):
    session = modeling_session(project)
    store.append_modeling_event(session["id"], "answer", {"text": "Root answer."})
    store.append_modeling_event(session["id"], "answer", {"text": "Sub-agent text.", "parent": "c2/1"})
    assert state._final_message(store.get_session(session["id"])) == "Root answer."


# ------------------------------------------------------------------ inputs
def test_attached_inputs_are_listed_relative_to_the_workspace(client, project, driver):
    workspace = files.modeling_workspace(project["slug"])
    (workspace / "outputs").mkdir(parents=True, exist_ok=True)
    (workspace / "outputs" / "model.pdb").write_text("ATOM\n")
    (Path(files.project_files_dir(project["slug"])) / "env.fasta").write_text(">A\nMRV\n")
    body = {
        "prompt": "Fit the model",
        "model": "gpt-5.5",
        "attachments": [
            {"type": "file", "root": "modeling", "path": "outputs/model.pdb"},
            {"type": "file", "root": "files", "path": "env.fasta"},
        ],
    }

    response = client.post(f"/api/projects/{project['id']}/sessions/modeling", json=body)

    assert response.status_code == 200, response.text
    assert driver["messages"] == ["Fit the model\n\nInputs:\n- Model: outputs/model.pdb\n- Sequence (FASTA): data/env.fasta"]
    assert (workspace / "data" / "env.fasta").is_file()
    assert driver["start"][0].get("resume_harness_id") is None


def test_the_older_modeling_form_lists_inputs_relative_to_the_workspace(client, project, driver):
    slug = project["slug"]
    body = {"objective": "Validate", "map_path": f"workspaces/{slug}/data/emd.map", "model_path": "data/m.pdb", "model": "gpt-5.5"}

    response = client.post(f"/api/projects/{project['id']}/sessions/modeling", json=body)

    assert response.status_code == 200, response.text
    assert driver["messages"] == ["Validate\n\nInputs:\n- Density map: data/emd.map\n- Model: data/m.pdb"]


# --------------------------------------------------------------- view only
def test_a_view_only_session_says_so_in_the_refusal(client, project, driver):
    old = earlier_version_session(project)

    response = client.post(f"/api/sessions/{old['id']}/messages", json={"content": "Continue"})

    assert response.status_code == 409
    assert response.json()["message"] == VIEW_ONLY_MESSAGE
    assert response.json()["view_only"] is True
    assert driver["start"] == [] and driver["messages"] == []


def test_a_view_only_session_copies_no_attachments(client, project, driver):
    old = earlier_version_session(project)
    (Path(files.project_files_dir(project["slug"])) / "env.fasta").write_text(">A\nMRV\n")
    body = {"content": "Use this", "attachments": [{"type": "file", "root": "files", "path": "env.fasta"}]}

    response = client.post(f"/api/sessions/{old['id']}/messages", json=body)

    assert response.status_code == 409
    assert not (files.modeling_workspace(project["slug"]) / "data" / "env.fasta").exists()


def test_a_view_only_session_can_still_be_renamed_reported_and_deleted(client, project, driver):
    old = earlier_version_session(project)

    renamed = client.patch(f"/api/sessions/{old['id']}", json={"title": "Old fit"})
    assert renamed.status_code == 200 and renamed.json()["view_only"] is True
    assert client.get(f"/api/sessions/{old['id']}/report").status_code == 200
    assert client.get(f"/api/sessions/{old['id']}/transcript.md").status_code == 200
    assert client.delete(f"/api/sessions/{old['id']}").status_code == 200


def test_view_only_holds_for_reasoning_or_an_answer_alone(project):
    for kind in ("reasoning", "answer"):
        session = modeling_session(project)
        store.append_modeling_event(session["id"], kind, {"text": "Earlier work."})
        assert state.session_runtime_view(store.get_session(session["id"]))["view_only"] is True


def test_a_session_with_a_harness_session_is_never_view_only(project):
    session = earlier_version_session(project)
    store.update_session(session["id"], harness_session_id="c" * 32)
    view = state.session_runtime_view(store.get_session(session["id"]))
    assert view["view_only"] is False


def test_a_reconstruction_session_is_never_view_only(client, project):
    session = store.create_session(project_id=project["id"], kind="reconstruction", title="Process")
    assert client.get(f"/api/sessions/{session['id']}").json()["view_only"] is False
    assert json.loads(client.get(f"/api/projects/{project['id']}").text)["sessions"][0]["view_only"] is False


# ------------------------------------------------------------------ report
@pytest.mark.parametrize("form", ["workspace", "sandbox"])
def test_the_report_finds_the_map_a_step_names(client, project, monkeypatch, tmp_path, form):
    from app.server import report

    monkeypatch.setattr(report, "MODELING_SANDBOX_ROOT", tmp_path)
    slug = project["slug"]
    workspace = tmp_path / "workspaces" / slug
    (workspace / "data").mkdir(parents=True)
    (workspace / "data" / "emd.map").write_bytes(b"map")
    (workspace / "outputs").mkdir()
    (workspace / "outputs" / "model.cif").write_text("data_model\n")
    session = modeling_session(project)
    if form == "workspace":  # a 0.6.0 session: paths relative to the workspace
        store.update_session(session["id"], harness_session_id="d" * 32)
        map_path, model_path = "data/emd.map", "outputs/model.cif"
    else:  # an earlier session: paths relative to the sandbox
        map_path, model_path = f"workspaces/{slug}/data/emd.map", f"workspaces/{slug}/outputs/model.cif"
    arguments = {"model_path": model_path, "map_path": map_path, "resolution": 3.0}
    store.append_modeling_event(session["id"], "tool_call", {"name": "validate_model_phenix", "call_id": "v1", "arguments": arguments})
    store.append_modeling_event(session["id"], "tool_output", {"name": "validate_model_phenix", "call_id": "v1", "ok": True, "images": [],
                                                              "text": json.dumps({"model_path": model_path, "CC_mask": 0.81})})

    built = client.get(f"/api/sessions/{session['id']}/report").json()

    assert f"Map: {workspace / 'data' / 'emd.map'}" in built["markdown"]
    assert built["final"]["path"] == str(workspace / "outputs" / "model.cif")
    assert "| CC_mask | 0.81 |" in built["markdown"]


# ------------------------------------------------------------ starts and failures
def test_two_messages_at_once_start_one_driver_and_dispatch_once(client, project, monkeypatch):
    import threading

    session = modeling_session(project, status="idle")
    alive: set[str] = set()
    starts = []
    monkeypatch.setattr(main, "require_model_key", lambda provider: None)
    monkeypatch.setattr(state.processes, "is_alive", lambda session_id: session_id in alive)

    def slow_start(session_id, **kwargs):
        starts.append(session_id)
        time.sleep(0.3)  # long enough for the other request to reach the check
        alive.add(session_id)

    monkeypatch.setattr(state.processes, "start_modeling", slow_start)
    monkeypatch.setattr(state.processes, "send_message", lambda session_id, content, **kwargs: None)
    codes = []
    threads = [
        threading.Thread(target=lambda: codes.append(client.post(f"/api/sessions/{session['id']}/messages", json={"content": "Go"}).status_code))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(codes) == [200, 409]
    assert len(store.list_modeling_events(session["id"])) == 1
    assert starts == [session["id"]]


def test_reconstruction_starts_take_no_modeling_lock():
    import inspect

    source = inspect.getsource(processes_module.ProcessManager.start_reconstruction)
    assert "modeling_start_lock" not in source


def test_a_message_the_driver_never_took_is_removed_and_its_error_kept(client, project, monkeypatch):
    session = modeling_session(project, status="idle")
    monkeypatch.setattr(main, "require_model_key", lambda provider: None)
    monkeypatch.setattr(state.processes, "is_alive", lambda session_id: False)
    monkeypatch.setattr(state.processes, "start_modeling", lambda session_id, **kwargs: None)
    driver_error = "OPENAI_API_KEY is not set. Add your OpenAI API key in Settings, then send the message again."

    def exited(session_id, content, **kwargs):
        # What the driver writes before it exits.
        state.on_driver_event(session_id, {"event": "status", "state": "error", "detail": driver_error})
        state.on_driver_event(session_id, {"event": "error", "message": driver_error})
        raise RuntimeError(driver_error)

    monkeypatch.setattr(state.processes, "send_message", exited)
    for _ in range(2):
        response = client.post(f"/api/sessions/{session['id']}/messages", json={"content": "Build it"})
        assert response.status_code == 500
        assert driver_error in response.json()["message"]
    users = [event for event in store.list_modeling_events(session["id"]) if event["kind"] == "user"]
    assert users == []
    after = store.get_session(session["id"])
    assert after["last_error"] == driver_error


def test_the_driver_error_is_what_send_reports_after_an_exit(monkeypatch, tmp_path):
    script = tmp_path / "exits.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'event': 'status', 'state': 'error', 'detail': 'Database broken.'}), flush=True)\n"
        "print(json.dumps({'event': 'error', 'message': 'Database broken.'}), flush=True)\n"
        "sys.exit(1)\n"
    )
    events = []
    process = processes_module.AgentProcess(
        "s-exit", ["python3", str(script)],
        cwd=tmp_path, env=None, on_event=lambda sid, event: events.append(event), on_log=lambda *a: None,
    )
    process.process.wait(timeout=30)
    with pytest.raises(RuntimeError, match="Database broken."):
        process.send({"op": "message", "content": "hi"})


def test_an_undelivered_message_is_removed_when_the_driver_exits(project, tmp_path):
    session = modeling_session(project, status="idle")
    record = store.append_modeling_event(session["id"], "user", {"text": "Build it"})
    script = tmp_path / "dies.py"
    script.write_text("import sys, time\nsys.stdin.readline()\nsys.exit(1)\n")
    process = processes_module.AgentProcess(
        session["id"], ["python3", str(script)], cwd=tmp_path, env=None,
        on_event=state.on_driver_event, on_log=lambda *a: None,
    )
    process.message_waiting = True
    process.waiting_event_id = record["id"]
    process.send({"op": "message", "content": "Build it"})
    process.process.wait(timeout=30)
    deadline = time.monotonic() + 10
    while any(event["id"] == record["id"] for event in store.list_modeling_events(session["id"])):
        assert time.monotonic() < deadline, "the undelivered message was kept"
        time.sleep(0.05)


def test_a_driver_that_ignores_stop_gets_sigterm_before_sigkill(tmp_path, monkeypatch):
    marker = tmp_path / "terminated"
    script = tmp_path / "stubborn.py"
    script.write_text(
        "import signal, sys, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        f"signal.signal(signal.SIGTERM, lambda *a: (open({str(marker)!r}, 'w').close(), sys.exit(143)))\n"
        "print('{\"event\": \"status\", \"state\": \"idle\"}', flush=True)\n"
        "while True:\n    time.sleep(0.1)\n"
    )
    process = processes_module.AgentProcess(
        "s-term", ["python3", str(script)], cwd=tmp_path, env=None,
        on_event=lambda *a: None, on_log=lambda *a: None, terminate_before_kill=True,
    )
    time.sleep(0.5)
    process.shutdown(timeout=0.5)
    assert marker.exists()
    assert process.process.returncode == 143


def test_the_modeling_driver_is_started_with_sigterm_before_sigkill(monkeypatch):
    monkeypatch.setattr(processes_module, "AgentProcess", Recorded)
    seen = {}

    def recorded(session_id, command, **kwargs):
        seen.update(kwargs)
        return Recorded(session_id, command, **kwargs)

    monkeypatch.setattr(processes_module, "AgentProcess", recorded)
    manager = processes_module.ProcessManager(on_event=lambda *a: None, on_log=lambda *a: None)
    manager.start_modeling("s-sig", workspace_relative="workspaces/p", model="gpt-5.5", effort="high")
    assert seen["terminate_before_kill"] is True


# ------------------------------------------------------------ repeated results
def test_the_report_reads_the_first_result_of_a_step(client, project):
    from app.server import report

    session = modeling_session(project, status="idle")
    events = [
        ("user", {"text": "go"}),
        ("session", {"harness_session_id": "h-first"}),
        ("tool_call", {"name": "run_code", "call_id": "c1", "arguments": {"code": "refine()"}}),
        ("tool_call", {"name": "refine_phenix", "call_id": "s1", "arguments": {"model_path": "m.pdb"}, "parent": "c1"}),
        ("tool_output", {"name": "refine_phenix", "call_id": "s1", "text": json.dumps({"refined_model": "outputs/r.pdb"}), "images": [], "ok": True, "parent": "c1"}),
        ("tool_output", {"name": "refine_phenix", "call_id": "s1", "text": "Stopped by the user.", "images": [], "ok": False, "parent": "c1"}),
        ("tool_output", {"name": "run_code", "call_id": "c1", "text": "{}", "images": [], "ok": True}),
        ("answer", {"text": "Refined."}),
    ]
    for kind, payload in events:
        state.on_driver_event(session["id"], {"event": kind, **payload})
    runs = {run["name"]: run for run in report._tool_runs(session["id"])}
    assert runs["refine_phenix"]["output"] == {"refined_model": "outputs/r.pdb"}
    markdown = "".join(report.transcript_markdown(store.get_session(session["id"])))
    assert "outputs/r.pdb" in markdown and "Stopped by the user." not in markdown
    assert markdown.count("refine_phenix") == 1
    lines = [json.loads(line) for line in report.transcript_jsonl(store.get_session(session["id"]))]
    outputs = [line for line in lines if line["kind"] == "tool_output"]
    assert [line["payload"]["call_id"] for line in outputs] == ["s1", "c1"]
    assert client.get(f"/api/sessions/{session['id']}/report").status_code == 200


def test_a_call_id_used_again_is_a_new_step_with_its_own_result(project):
    from app.server import report

    session = modeling_session(project, status="idle")
    for kind, payload in (
        ("tool_call", {"name": "map_info", "call_id": "x", "arguments": {"map_path": "a.mrc"}}),
        ("tool_output", {"name": "map_info", "call_id": "x", "text": json.dumps({"grid": [1, 1, 1]}), "images": [], "ok": True}),
        ("tool_call", {"name": "map_info", "call_id": "x", "arguments": {"map_path": "b.mrc"}}),
        ("tool_output", {"name": "map_info", "call_id": "x", "text": json.dumps({"grid": [2, 2, 2]}), "images": [], "ok": True}),
    ):
        store.append_modeling_event(session["id"], kind, payload)
    runs = report._tool_runs(session["id"])
    assert [run["output"]["grid"] for run in runs] == [[1, 1, 1], [2, 2, 2]]
