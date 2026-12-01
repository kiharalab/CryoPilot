"""Settings for running CryoZeta on this computer instead of the EM server."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.server import auth, cryozeta_bridge, processes as processes_module
from app.server.main import app
from app.server.state import cryozeta_settings, driver_env, store

ASSETS = ("cryozeta-v0.0.1.safetensors", "cryozeta-interpolate-v0.0.1.safetensors", "cryozeta-detection-v0.0.1.safetensors")
GPUS = [{"index": 0, "name": "RTX A400", "memory_mb": 4094, "used_mb": 10},
        {"index": 1, "name": "RTX PRO 6000", "memory_mb": 97887, "used_mb": 2000}]


@pytest.fixture
def client():
    return TestClient(app, headers={"Authorization": f"Bearer {auth.TOKEN}"})


@pytest.fixture(autouse=True)
def _restore_cryozeta_setting():
    before = store.get_setting("cryozeta", {})
    yield
    store.set_setting("cryozeta", before or {})


@pytest.fixture
def install(tmp_path):
    root = tmp_path / "CryoZeta"
    (root / "assets").mkdir(parents=True)
    (root / ".pixi" / "envs" / "cu13").mkdir(parents=True)
    (root / ".pixi" / "bin").mkdir(parents=True)
    for name in ASSETS:
        (root / "assets" / name).write_text("weights")
    for name in ("inference_demo.sh", "large_inference_demo.sh"):
        (root / name).write_text("#!/bin/bash\n")
    pixi = root / ".pixi" / "bin" / "pixi"
    pixi.write_text("#!/bin/sh\n")
    pixi.chmod(0o755)
    return root


def test_the_em_server_is_the_default(client):
    store.set_setting("cryozeta", {})
    settings = client.get("/api/setup").json()["cryozeta"]
    assert settings["mode"] == "server" and settings["local"] is None
    assert settings["msa_server"] == "https://api.colabfold.com"
    assert driver_env("modeling")["CRYOZETA_MODE"] == "server"


def test_local_mode_is_ready_without_an_em_server_sign_in(client, install):
    store.set_setting("cryozeta", {})
    saved = client.put("/api/settings", json={"cryozeta": {"mode": "local", "local_path": str(install),
                                                            "local_gpus": [1, "1", 2], "msa_server": "https://msa.example.org/"}}).json()
    settings = saved["cryozeta"]
    assert settings["mode"] == "local" and settings["ready"] is True and settings["local"]["ok"] is True
    assert settings["local_gpus"] == [1, 2] and settings["msa_server"] == "https://msa.example.org"
    env = driver_env("modeling")
    assert env["CRYOZETA_MODE"] == "local" and env["CRYOZETA_LOCAL_PATH"] == str(install)
    assert env["CRYOZETA_LOCAL_GPUS"] == "1,2" and env["CRYOZETA_MSA_SERVER"] == "https://msa.example.org"
    assert not any(name.startswith("CRYOZETA_") for name in driver_env("reconstruction"))
    assert set(processes_module.MANAGED_ENV) >= {"CRYOZETA_MODE", "CRYOZETA_LOCAL_PATH", "CRYOZETA_LOCAL_GPUS", "CRYOZETA_MSA_SERVER"}

    (install / "assets" / ASSETS[0]).unlink()
    settings = cryozeta_settings()
    assert settings["ready"] is False and "download-assets" in " ".join(settings["local"]["problems"])


def test_bad_local_values_are_refused(client):
    assert client.put("/api/settings", json={"cryozeta": {"mode": "cloud"}}).status_code == 400
    assert client.put("/api/settings", json={"cryozeta": {"local_gpus": ["x"]}}).status_code == 400
    assert client.put("/api/settings", json={"cryozeta": {"msa_server": "ftp://x"}}).status_code == 400


def test_the_check_lists_gpus_and_problems(client, install, monkeypatch):
    monkeypatch.setattr(cryozeta_bridge, "list_gpus", lambda: GPUS)
    result = client.post("/api/settings/cryozeta/local/check", json={"path": str(install)}).json()
    assert result["ok"] is True and result["gpus"] == GPUS and result["environments"] == ["cu13"]
    monkeypatch.setattr(cryozeta_bridge, "list_gpus", lambda: [])
    result = client.post("/api/settings/cryozeta/local/check", json={"path": str(install / "nope")}).json()
    assert result["ok"] is False and any("not a folder" in problem for problem in result["problems"])
    assert result["gpus"] == []
