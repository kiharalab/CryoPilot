"""Settings for RELION beside CryoSPARC: the switch, the installation check, what the
reconstruction agent's process gets, and the row in the run report."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.server import auth, main, processes as processes_module, relion_bridge, state
from app.server.main import app
from app.server.state import driver_env, processes, relion_settings, store

# Nothing saved: "Use RELION" is on.
DEFAULT = {"enabled": True, "setup": "", "workdir": "", "gpus": []}
OFF = {"enabled": False, "setup": "", "workdir": "", "gpus": []}
ON = {"enabled": True, "setup": "module load relion/5.1.1", "workdir": "/data/relion", "gpus": [0, 1]}
EXTRA_ENV = ("CRYOPILOT_RELION_SETUP", "CRYOPILOT_RELION_DIR", "CRYOPILOT_RELION_GPUS")
GPUS = [{"index": 0, "name": "RTX PRO 6000", "memory_total_mb": 97887, "memory_free_mb": 95000}]
CHECK = {
    "ok": True,
    "version": "5.1.1",
    "programs": {"relion_refine": "/opt/relion/bin/relion_refine", "relion_python_blush": "/opt/relion/bin/relion_python_blush"},
    "missing": [],
    "blush": True,
    "mpi": True,
    "gpus": GPUS,
    "error": "",
}


@pytest.fixture
def client():
    return TestClient(app, headers={"Authorization": f"Bearer {auth.TOKEN}"})


@pytest.fixture(autouse=True)
def _restore_relion_setting():
    before = store.get_setting("relion", {})
    store.set_setting("relion", {})
    yield
    store.set_setting("relion", before or {})


@pytest.fixture
def project():
    return store.create_project(title=f"RELION test {time.time_ns()}")


@pytest.fixture
def started(monkeypatch):
    """Let reconstruction sessions start and resume here, and keep what the agent process would get."""

    calls = []
    monkeypatch.setattr(main, "ALLOW_RECONSTRUCTION", True)
    monkeypatch.setattr(main, "cryosparc_settings", lambda: {"url": "http://localhost:61000", "email": "a@b.c", "password_set": True})
    monkeypatch.setattr(main, "build_manifest", lambda form: {"user_goal": "Best map", "project": {"title": form["project_title"]}})
    monkeypatch.setattr(processes, "start_reconstruction", lambda session_id, **kwargs: calls.append(kwargs))
    return calls


def new_session(client, project):
    response = client.post(
        f"/api/projects/{project['id']}/sessions/reconstruction",
        json={"manifest": {}, "agent": {"provider": "ollama", "model": "gemma4:12b-mlx"}},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def found(monkeypatch):
    """RELION is installed: the check passes for every setup command."""

    monkeypatch.setattr(relion_bridge, "check_installation", lambda setup="", timeout=120: CHECK)


def relion_env(env):
    return {name: value for name, value in env.items() if name.startswith("CRYOPILOT_RELION")}


# ---------------------------------------------------------------- the setting
def test_relion_is_on_by_default(client):
    assert client.get("/api/setup").json()["relion"] == DEFAULT
    # A saved "off" stays off, also when another value is saved later.
    assert client.put("/api/settings", json={"relion": {"enabled": False}}).json()["relion"] == OFF
    assert client.put("/api/settings", json={"relion": {"gpus": [1]}}).json()["relion"] == {**OFF, "gpus": [1]}
    # The agent process gets RELION only from a session's own setting.
    assert relion_env(processes._base_env(driver_env("reconstruction"))) == {"CRYOPILOT_RELION": "0"}


def test_a_new_session_uses_relion_only_when_it_is_found(client, project, started, monkeypatch):
    # Nothing saved, and no RELION on this computer: the session runs without it.
    assert "relion" not in new_session(client, project)["config"]
    assert relion_env(started[-1]["env"])["CRYOPILOT_RELION"] == "0"

    # A saved setup command that does not give RELION stops the start with a message.
    store.set_setting("relion", {"setup": "module load relion/9"})
    response = client.post(
        f"/api/projects/{project['id']}/sessions/reconstruction",
        json={"manifest": {}, "agent": {"provider": "ollama", "model": "gemma4:12b-mlx"}},
    )
    assert response.status_code == 400 and response.json()["setup"] == "relion"
    assert "after the setup command" in response.json()["message"] and "turn off Use RELION" in response.json()["message"]
    # With the switch off, the command is not checked.
    store.set_setting("relion", {"enabled": False, "setup": "module load relion/9"})
    assert "relion" not in new_session(client, project)["config"]

    # Nothing saved, and RELION is found: the session has it.
    monkeypatch.setattr(relion_bridge, "check_installation", lambda setup="", timeout=120: CHECK)
    store.set_setting("relion", {})
    assert new_session(client, project)["config"]["relion"] == DEFAULT
    assert relion_env(started[-1]["env"])["CRYOPILOT_RELION"] == "1"
    # Turned off by the user: not used, also when RELION is found.
    store.set_setting("relion", {"enabled": False})
    assert "relion" not in new_session(client, project)["config"]


def test_the_setting_is_saved_one_field_at_a_time(client):
    saved = client.put("/api/settings", json={"relion": {**ON, "setup": "  module load relion/5.1.1 ", "gpus": "0, 1;1"}}).json()
    assert saved["relion"] == ON
    assert client.get("/api/setup").json()["relion"] == ON
    # The page saves each field when it changes; the others stay.
    assert client.put("/api/settings", json={"relion": {"gpus": [3, "2"]}}).json()["relion"] == {**ON, "gpus": [3, 2]}
    assert client.put("/api/settings", json={"relion": {"workdir": "", "gpus": ""}}).json()["relion"] == {**ON, "workdir": "", "gpus": []}
    assert client.put("/api/settings", json={"relion": {"enabled": False}}).json()["relion"]["setup"] == ON["setup"]
    assert relion_settings()["enabled"] is False


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"setup": "x" * 2001}, "at most 2000 characters"),
        ({"setup": ["module", "load"]}, "must be text"),
        ({"workdir": "relion"}, "full path"),
        ({"workdir": "~/relion"}, "full path"),
        ({"workdir": 5}, "full path"),
        ({"gpus": ["x"]}, "whole numbers"),
        ({"gpus": "0,a"}, "whole numbers"),
        ({"gpus": "-1"}, "whole numbers"),
        ({"gpus": 5}, "numbers"),
    ],
)
def test_bad_values_are_refused_and_nothing_is_saved(client, bad, message):
    store.set_setting("relion", dict(ON))
    response = client.put("/api/settings", json={"relion": {"enabled": False, **bad}})
    assert response.status_code == 400
    assert message in response.json()["message"]
    assert relion_settings() == ON


# ------------------------------------------------------------------ the check
def test_the_check_uses_the_setup_command_it_is_given(client, monkeypatch):
    calls = []

    def check_installation(setup="", timeout=120):
        calls.append(setup)
        return CHECK

    monkeypatch.setattr(relion_bridge, "check_installation", check_installation)
    store.set_setting("relion", {"setup": "module load relion/4.0"})
    # Not saved yet: the page sends what is in the field.
    assert client.post("/api/settings/relion/check", json={"setup": " module load relion/5.1.1 "}).json() == CHECK
    assert client.post("/api/settings/relion/check", json={"setup": ""}).json() == CHECK
    # Without one, the saved command.
    assert client.post("/api/settings/relion/check", json={}).json() == CHECK
    assert client.post("/api/settings/relion/check").json() == CHECK
    assert calls == ["module load relion/5.1.1", "", "module load relion/4.0", "module load relion/4.0"]
    assert relion_settings()["setup"] == "module load relion/4.0"


def test_the_check_reports_a_missing_installation_and_refuses_a_bad_command(client, monkeypatch):
    failed = {**CHECK, "ok": False, "version": None, "missing": ["relion_refine"], "blush": False, "mpi": False,
              "error": "RELION was not found on PATH: relion_refine missing."}
    monkeypatch.setattr(relion_bridge, "check_installation", lambda setup="", timeout=120: failed)
    result = client.post("/api/settings/relion/check", json={"setup": ""})
    assert result.status_code == 200 and result.json()["ok"] is False and "not found on PATH" in result.json()["error"]
    assert client.post("/api/settings/relion/check", json={"setup": "x" * 2001}).status_code == 400
    assert client.post("/api/settings/relion/check", json={"setup": 5}).status_code == 400


def test_the_check_is_the_reconstruction_agents_own(monkeypatch):
    import relion_runner

    monkeypatch.undo()  # Without the fixed answer that every test gets (conftest.py).
    assert relion_bridge.check_installation is relion_runner.check_installation
    assert relion_bridge.parse_gpu_list is relion_runner.parse_gpu_list
    assert (relion_bridge.ENV_FLAG, relion_bridge.ENV_SETUP, relion_bridge.ENV_DIR, relion_bridge.ENV_GPUS) == (
        "CRYOPILOT_RELION", *EXTRA_ENV)


# ------------------------------------------------------- the agent's process
def test_relion_reaches_only_the_reconstruction_agent_and_only_from_the_session(monkeypatch):
    # Values exported where the server started can neither turn RELION on nor fill in an empty field.
    monkeypatch.setenv("CRYOPILOT_RELION", "1")
    monkeypatch.setenv("CRYOPILOT_RELION_SETUP", "module load exported")
    monkeypatch.setenv("CRYOPILOT_RELION_DIR", "/exported")
    monkeypatch.setenv("CRYOPILOT_RELION_GPUS", "7")
    assert set(processes_module.MANAGED_ENV) >= set(EXTRA_ENV)

    assert relion_env(processes._base_env(driver_env("reconstruction"))) == {"CRYOPILOT_RELION": "0"}
    assert relion_env(processes._base_env(driver_env("reconstruction", relion={**ON, "enabled": False}))) == {"CRYOPILOT_RELION": "0"}
    assert relion_env(processes._base_env(driver_env("reconstruction", relion={"enabled": True}))) == {"CRYOPILOT_RELION": "1"}
    assert relion_env(processes._base_env(driver_env("reconstruction", relion=ON))) == {
        "CRYOPILOT_RELION": "1",
        "CRYOPILOT_RELION_SETUP": "module load relion/5.1.1",
        "CRYOPILOT_RELION_DIR": "/data/relion",
        "CRYOPILOT_RELION_GPUS": "0,1",
    }
    # The saved setting alone does nothing: a session passes its own.
    store.set_setting("relion", dict(ON))
    assert driver_env("reconstruction")["CRYOPILOT_RELION"] == "0"
    assert relion_env(driver_env("modeling", relion=ON)) == {}
    assert not set(EXTRA_ENV) & set(processes._base_env(driver_env("modeling", relion=ON)))


def test_a_session_keeps_the_relion_setting_it_started_with(client, project, started, found):
    store.set_setting("relion", dict(ON))
    with_relion = new_session(client, project)
    assert with_relion["config"]["relion"] == ON
    assert relion_env(started[-1]["env"])["CRYOPILOT_RELION_SETUP"] == "module load relion/5.1.1"

    store.set_setting("relion", {**ON, "enabled": False})
    without = new_session(client, project)
    assert "relion" not in without["config"]
    assert relion_env(started[-1]["env"]) == {"CRYOPILOT_RELION": "0", **dict.fromkeys(EXTRA_ENV, "")}

    # Resumed after the setting changed: each session runs as it started.
    store.set_setting("relion", {"enabled": True, "setup": "module load relion/4.0", "workdir": "", "gpus": [3]})
    for session in (with_relion, without):
        store.update_session(session["id"], harness_session_id=f"h-relion-{session['id']}", status="stopped")
    assert client.post(f"/api/sessions/{with_relion['id']}/start").status_code == 200
    assert relion_env(processes._base_env(started[-1]["env"])) == {
        "CRYOPILOT_RELION": "1",
        "CRYOPILOT_RELION_SETUP": "module load relion/5.1.1",
        "CRYOPILOT_RELION_DIR": "/data/relion",
        "CRYOPILOT_RELION_GPUS": "0,1",
    }
    assert started[-1]["resume_harness_id"] == f"h-relion-{with_relion['id']}"
    assert client.post(f"/api/sessions/{without['id']}/start").status_code == 200
    assert relion_env(processes._base_env(started[-1]["env"])) == {"CRYOPILOT_RELION": "0"}


def test_import_records_the_relion_setting(client, project, monkeypatch):
    # Nothing saved and no RELION here: the imported session has no RELION.
    monkeypatch.setattr(main.trace_reader, "session", lambda harness_id: {"manifest": {}, "project_uid": "P1", "workspace_uid": "W1"})
    imported = client.post(f"/api/projects/{project['id']}/sessions/reconstruction/import", json={"harness_session_id": f"h-off-{time.time_ns()}"})
    assert imported.status_code == 200, imported.text
    assert "relion" not in imported.json()["config"]
    store.set_setting("relion", dict(ON))
    monkeypatch.setattr(relion_bridge, "check_installation", lambda setup="", timeout=120: CHECK)
    imported = client.post(f"/api/projects/{project['id']}/sessions/reconstruction/import", json={"harness_session_id": f"h-on-{time.time_ns()}"})
    assert imported.json()["config"]["relion"] == ON


# ------------------------------------------------------------------ the report
def test_the_report_says_relion_was_available(client, project):
    def software(config):
        session = store.create_session(project_id=project["id"], kind="reconstruction", title="Report", config=config)
        markdown = client.get(f"/api/sessions/{session['id']}/report").json()["markdown"]
        return markdown.split("## Software", 1)[1]

    assert "| RELION | available to the agent, set up with `module load relion/5.1.1` |" in software({"relion": ON})
    assert "| RELION | available to the agent |" in software({"relion": {**ON, "setup": ""}})
    assert "RELION" not in software({})
    assert "RELION" not in software({"relion": {**ON, "enabled": False}})
    # The saved setting is not the session's.
    store.set_setting("relion", dict(ON))
    assert "RELION" not in software({})
    assert state.relion_settings()["enabled"] is True
