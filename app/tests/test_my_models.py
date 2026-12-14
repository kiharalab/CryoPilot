"""My models: the catalogue it is chosen from, the default list, saving and
checking the list, and sessions whose model is not on it.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_my_models.py -q
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.server import auth, files, main, model_catalogue, pricing, routes_setup, state
from app.server.main import app
from app.server.store import AppStore


@pytest.fixture
def client():
    return TestClient(app, headers={"Authorization": f"Bearer {auth.TOKEN}"})


@pytest.fixture(autouse=True)
def fresh_store(monkeypatch, tmp_path):
    """Settings in a store of their own, so "never saved" is real and other tests see no change."""

    fresh = AppStore(tmp_path / "app.sqlite3")
    monkeypatch.setattr(routes_setup, "store", fresh)
    return fresh


# --------------------------------------------------------------- catalogue
def test_the_catalogue_is_every_priced_model_with_its_provider():
    entries = model_catalogue.catalogue()

    assert {entry["id"] for entry in entries} == set(pricing.PRICES)
    assert len(entries) == len(pricing.PRICES)
    by_id = {entry["id"]: entry["provider"] for entry in entries}
    assert by_id["gpt-5.5"] == "openai"
    assert by_id["claude-opus-5-5"] == "anthropic"
    assert by_id["gemini-4-neon"] == "gemini"


def test_the_catalogue_lists_openai_then_anthropic_then_gemini():
    providers = [entry["provider"] for entry in model_catalogue.catalogue()]

    assert providers == sorted(providers, key=model_catalogue.PROVIDER_ORDER.index)


def test_the_default_list_is_in_the_catalogue():
    assert set(model_catalogue.DEFAULT_MY_MODELS) <= model_catalogue.catalogue_ids()


def test_setup_carries_the_catalogue_and_my_models(client):
    setup = client.get("/api/setup").json()

    assert setup["model_catalogue"] == model_catalogue.catalogue()
    assert setup["my_models"] == list(model_catalogue.DEFAULT_MY_MODELS)


# ------------------------------------------------------------------ saving
def test_a_saved_list_persists(client, fresh_store):
    response = client.put("/api/settings", json={"my_models": ["claude-opus-5-5", "gpt-5.5", "gemini-4-neon"]})

    assert response.status_code == 200, response.text
    assert response.json()["my_models"] == ["claude-opus-5-5", "gpt-5.5", "gemini-4-neon"]
    assert client.get("/api/setup").json()["my_models"] == ["claude-opus-5-5", "gpt-5.5", "gemini-4-neon"]
    assert fresh_store.get_setting("my_models") == ["claude-opus-5-5", "gpt-5.5", "gemini-4-neon"]


def test_a_saved_empty_list_stays_empty(client):
    response = client.put("/api/settings", json={"my_models": []})

    assert response.status_code == 200, response.text
    assert response.json()["my_models"] == []
    assert client.get("/api/setup").json()["my_models"] == []


def test_repeats_and_blanks_are_dropped_and_the_order_kept(client):
    response = client.put("/api/settings", json={"my_models": ["gpt-5.5", " claude-sonnet-5-5 ", "gpt-5.5", ""]})

    assert response.status_code == 200, response.text
    assert response.json()["my_models"] == ["gpt-5.5", "claude-sonnet-5-5"]


def test_an_unknown_model_is_refused_by_name_and_nothing_is_saved(client, fresh_store):
    response = client.put("/api/settings", json={"my_models": ["gpt-5.5", "gpt-99-made-up", "llama-3"]})

    assert response.status_code == 422
    message = response.json()["message"]
    assert "gpt-99-made-up" in message and "llama-3" in message
    assert fresh_store.get_setting("my_models") is None
    assert client.get("/api/setup").json()["my_models"] == list(model_catalogue.DEFAULT_MY_MODELS)


@pytest.mark.parametrize("value", ["gpt-5.5", {"gpt-5.5": True}, [1, 2], None])
def test_a_value_that_is_not_a_list_of_names_is_refused(client, value):
    response = client.put("/api/settings", json={"my_models": value})

    assert response.status_code == 422


def test_other_settings_leave_my_models_alone(client):
    client.put("/api/settings", json={"my_models": ["gemini-4-argon"]})

    client.put("/api/settings", json={"experimental": {"enabled": False}})

    assert client.get("/api/setup").json()["my_models"] == ["gemini-4-argon"]


# ---------------------------------------------------------------- sessions
def test_a_session_whose_model_is_not_in_my_models_still_starts(client, monkeypatch):
    """My models limits the pickers, not the runs: a session keeps the model it has."""

    client.put("/api/settings", json={"my_models": ["claude-opus-5-5"]})
    starts = []
    monkeypatch.setattr(main, "require_model_key", lambda provider: None)
    monkeypatch.setattr(state.processes, "is_alive", lambda session_id: False)
    monkeypatch.setattr(state.processes, "start_modeling", lambda session_id, **kwargs: starts.append(kwargs))
    monkeypatch.setattr(state.processes, "send_message", lambda session_id, content, **kwargs: None)
    project = state.store.create_project(title=f"My models {time.time_ns()}")
    files.ensure_project_dirs(project["slug"])

    response = client.post(f"/api/projects/{project['id']}/sessions/modeling", json={"prompt": "Fit the model", "model": "gpt-5.4"})

    assert response.status_code == 200, response.text
    assert starts[0]["model"] == "gpt-5.4"
