"""Acceptance tests for the app side of the RLM modeling agent.

The modeling agent's steps arrive as a tree: a ``run_code`` step, the function
steps that its code ran (``parent`` = the code step), and sub-agent work under
an ``rlm`` step. The report, the transcript, and old sessions must keep working.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_modeling_rlm_app.py -q
"""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.server import auth, report
from app.server.main import app
from app.server.state import store

HEADERS = {"Authorization": f"Bearer {auth.TOKEN}"}
VIEW_ONLY_TEXT = (
    "This session was made with an earlier version of CryoPilot and can only be viewed. "
    "Start a new modeling session in this project to continue; it uses the same files."
)


@pytest.fixture
def client():
    return TestClient(app, headers=HEADERS)


@pytest.fixture
def project():
    return store.create_project(title=f"RLM modeling {time.time_ns()}")


def modeling_session(project, **config):
    return store.create_session(project_id=project["id"], kind="modeling", title="Build aldolase",
                                config={"model": "claude-sonnet-5-5", **config})


def write_models(workspace):
    (workspace / "outputs").mkdir(parents=True)
    model = workspace / "outputs" / "refined.cif"
    model.write_text("data_refined\n")
    (workspace / "outputs" / "final_model.cif").write_text("data_refined\n")
    (workspace / "outputs" / "older.cif").write_text("data_older\n")
    (workspace / "outputs" / "candidate_2.cif").write_text("data_candidate_two\n")
    return model


def flat_run(session, workspace):
    """The steps as a 0.5 session stored them: one tool call per step, no parents."""

    model = write_models(workspace)
    add = lambda kind, **payload: store.append_modeling_event(session["id"], kind, payload)  # noqa: E731
    add("user", text="Build the model")
    add("tool_call", name="refine_phenix", call_id="1", arguments={"model_path": "older.cif", "resolution": 3.05, "macro_cycles": 5, "map_path": "map.mrc"})
    add("tool_output", name="refine_phenix", call_id="1", text=json.dumps({"refined_model": str(model), "command": "/apps/phenix/phenix-2.2-6143/bin/phenix.real_space_refine x"}), images=[])
    add("tool_call", name="validate_model_phenix", call_id="2", arguments={"model_path": str(workspace / "outputs" / "older.cif")})
    add("tool_output", name="validate_model_phenix", call_id="2", text=json.dumps({"model_path": str(workspace / "outputs" / "older.cif"), "CC_mask": 0.5, "molprobity_score": 3.0}), images=[])
    add("tool_call", name="validate_model_phenix", call_id="3", arguments={"model_path": str(model)})
    add("tool_output", name="validate_model_phenix", call_id="3", text=json.dumps({"model_path": str(model), "resolution": 3.05, "CC_mask": 0.7728, "molprobity_score": 1.57, "clashscore": 4.14, "ramachandran_favored_pct": 96.34, "ramachandran_outliers_pct": 0.0, "rotamer_outliers_pct": 1.46}), images=[])
    add("tool_call", name="run_daq", call_id="4", arguments={"model_path": str(model)})
    add("tool_output", name="run_daq", call_id="4", text=json.dumps({"ok": True, "candidates": [{"summary": {"aa": {"count": 1456, "finite": 1456, "mean": 0.7215}}}]}), images=["data:image/png;base64,AAAA"])
    add("answer", text="I chose `outputs/final_model.cif`, the complete tetramer.")


def nested_run(session, workspace):
    """The same work as a 0.6 session stores it: code steps, function steps, and a sub-agent."""

    model = write_models(workspace)
    add = lambda kind, **payload: store.append_modeling_event(session["id"], kind, payload)  # noqa: E731
    code_output = json.dumps({"ok": True, "stdout": "done\n", "stderr": ""})
    add("user", text="Build the model")
    add("reasoning", text="Refine first.")
    add("tool_call", name="run_code", call_id="c1", arguments={"code": "refined = refine_phenix('older.cif', 'map.mrc', 3.05, 'outputs', macro_cycles=5)"})
    add("tool_call", name="refine_phenix", call_id="c1/1", parent="c1", arguments={"model_path": "older.cif", "resolution": 3.05, "macro_cycles": 5, "map_path": "map.mrc"})
    add("tool_output", name="refine_phenix", call_id="c1/1", parent="c1", ok=True, text=json.dumps({"refined_model": str(model), "command": "/apps/phenix/phenix-2.2-6143/bin/phenix.real_space_refine x"}), images=[])
    add("tool_output", name="run_code", call_id="c1", ok=True, text=code_output, images=[])
    add("tool_call", name="run_code", call_id="c2", arguments={"code": "report = rlm('Validate the older and the refined model, and score the refined model with DAQ.')"})
    add("tool_call", name="rlm", call_id="c2/1", parent="c2", arguments={"task": "Validate the older and the refined model, and score the refined model with DAQ."})
    add("reasoning", parent="c2/1", text="Validate both.")
    add("tool_call", name="run_code", call_id="k1", parent="c2/1", arguments={"code": "validate_model_phenix(older); validate_model_phenix(refined); run_daq(refined)"})
    add("tool_call", name="validate_model_phenix", call_id="k1/1", parent="k1", arguments={"model_path": str(workspace / "outputs" / "older.cif")})
    add("tool_output", name="validate_model_phenix", call_id="k1/1", parent="k1", ok=True, text=json.dumps({"model_path": str(workspace / "outputs" / "older.cif"), "CC_mask": 0.5, "molprobity_score": 3.0}), images=[])
    add("tool_call", name="validate_model_phenix", call_id="k1/2", parent="k1", arguments={"model_path": str(model)})
    add("tool_output", name="validate_model_phenix", call_id="k1/2", parent="k1", ok=True, text=json.dumps({"model_path": str(model), "resolution": 3.05, "CC_mask": 0.7728, "molprobity_score": 1.57, "clashscore": 4.14, "ramachandran_favored_pct": 96.34, "ramachandran_outliers_pct": 0.0, "rotamer_outliers_pct": 1.46}), images=[])
    add("tool_call", name="run_daq", call_id="k1/3", parent="k1", arguments={"model_path": str(model)})
    add("tool_output", name="run_daq", call_id="k1/3", parent="k1", ok=True, text=json.dumps({"ok": True, "candidates": [{"summary": {"aa": {"count": 1456, "finite": 1456, "mean": 0.7215}}}]}), images=["data:image/png;base64,AAAA"])
    add("tool_output", name="run_code", call_id="k1", parent="c2/1", ok=True, text=code_output, images=[])
    # The sub-agent's own text names another file; it is not the session's last message.
    add("answer", parent="c2/1", text="Both validated. For comparison see `outputs/candidate_2.cif`.")
    add("tool_output", name="rlm", call_id="c2/1", parent="c2", ok=True, text="Both validated. For comparison see `outputs/candidate_2.cif`.", images=[])
    add("tool_output", name="run_code", call_id="c2", ok=True, text=code_output, images=[])
    add("answer", text="I chose `outputs/final_model.cif`, the complete tetramer.")


def built_report(client, session):
    response = client.get(f"/api/sessions/{session['id']}/report")
    assert response.status_code == 200, response.text
    return response.json()


def test_a_nested_run_gives_the_same_report_as_a_flat_run(project, client, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "MODELING_SANDBOX_ROOT", tmp_path)
    flat = modeling_session(project, workspace="workspaces/flat", reasoning_effort="high")
    nested = modeling_session(project, workspace="workspaces/nested", reasoning_effort="high")
    flat_run(flat, tmp_path / "workspaces" / "flat")
    nested_run(nested, tmp_path / "workspaces" / "nested")

    old, new = built_report(client, flat), built_report(client, nested)

    assert new["final"]["path"].endswith("workspaces/nested/outputs/final_model.cif")
    assert new["final"]["reason"] == old["final"]["reason"]
    for line in ("| CC_mask | 0.7728 |", "| Mean DAQ(AA) | 0.722 |", "| Phenix | 2.2-6143 |"):
        assert line in old["markdown"] and line in new["markdown"], line
    assert "| CC_mask | 0.5 |" not in new["markdown"]
    assert "macro_cycles=5" in new["markdown"]
    assert new["methods"] == old["methods"]
    assert "one round of real-space refinement in Phenix" in new["methods"]


def test_a_sub_agents_text_is_not_the_sessions_last_message(project, client, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "MODELING_SANDBOX_ROOT", tmp_path)
    session = modeling_session(project, workspace="workspaces/w")
    workspace = tmp_path / "workspaces" / "w"
    nested_run(session, workspace)
    # A sub-agent event stored after the last root answer must not change the choice either.
    store.append_modeling_event(session["id"], "answer", {"parent": "c2/1", "text": "See `outputs/candidate_2.cif`."})

    final = built_report(client, session)["final"]

    assert final["path"].endswith("outputs/final_model.cif")
    assert "last message names it" in final["reason"]


def test_the_transcript_shows_code_steps_and_sub_agents(project, client, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "MODELING_SANDBOX_ROOT", tmp_path)
    session = modeling_session(project, workspace="workspaces/w")
    nested_run(session, tmp_path / "workspaces" / "w")

    response = client.get(f"/api/sessions/{session['id']}/transcript.md")

    assert response.status_code == 200
    text = response.text
    assert "refined = refine_phenix('older.cif', 'map.mrc', 3.05, 'outputs', macro_cycles=5)" in text
    assert "```python" in text  # code is shown as code, not as JSON text
    assert "Validate the older and the refined model" in text
    assert "validate_model_phenix" in text and "0.7728" in text
    assert "Sub-agent" in text
    assert "base64" not in text
    lines = client.get(f"/api/sessions/{session['id']}/transcript.jsonl").text.strip().splitlines()
    records = [json.loads(line) for line in lines]
    assert any(json.dumps(record).count('"parent"') for record in records)


def test_a_session_from_an_earlier_version_is_view_only(project, client, tmp_path):
    old = modeling_session(project, workspace="workspaces/old")
    flat_run(old, tmp_path / "old")
    store.update_session(old["id"], status="idle")

    view = client.get(f"/api/sessions/{old['id']}").json()
    listed = {s["id"]: s for s in client.get(f"/api/projects/{project['id']}/sessions").json()["sessions"]}
    message = client.post(f"/api/sessions/{old['id']}/messages", json={"content": "Continue"})
    start = client.post(f"/api/sessions/{old['id']}/start")
    trace = client.get(f"/api/sessions/{old['id']}/trace").json()

    assert view["view_only"] is True
    assert listed[old["id"]]["view_only"] is True
    assert message.status_code == 409
    assert VIEW_ONLY_TEXT in json.dumps(message.json())
    assert start.status_code == 409
    assert len(trace["events"]) == 10  # still readable
    assert [e["kind"] for e in store.list_modeling_events(old["id"])].count("user") == 1  # nothing was added


def test_new_and_current_sessions_are_not_view_only(project, client):
    fresh = modeling_session(project)
    current = modeling_session(project)
    store.update_session(current["id"], harness_session_id="a" * 32)
    store.append_modeling_event(current["id"], "user", {"text": "Build the model"})
    reconstruction = store.create_session(project_id=project["id"], kind="reconstruction", title="Process")
    # A 0.6 session whose driver failed before it started: a request and an error, no harness session.
    failed_start = modeling_session(project)
    store.append_modeling_event(failed_start["id"], "user", {"text": "Build the model"})
    store.append_modeling_event(failed_start["id"], "error", {"message": "ANTHROPIC_API_KEY is not set"})

    for session in (fresh, current, reconstruction, failed_start):
        view = client.get(f"/api/sessions/{session['id']}").json()
        assert not view.get("view_only"), session["id"]
