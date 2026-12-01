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


def test_remote_mode_is_ready_after_a_check_of_the_same_host(client, monkeypatch):
    store.set_setting("cryozeta", {})
    calls = []

    def check_remote(host, path, workdir, python, setup):
        calls.append((host, path, workdir, python, setup))
        return {"ok": True, "path": "/home/me/CryoZeta", "problems": [], "environments": ["default"],
                "gpus": GPUS, "host": "gpu-box", "machine": "aarch64", "python": "3.12.3", "connected": True}

    monkeypatch.setattr(cryozeta_bridge, "check_remote", check_remote)
    settings = client.put("/api/settings", json={"cryozeta": {"mode": "remote", "remote_host": "me@gpu-box",
                                                              "remote_path": "~/CryoZeta", "remote_gpus": [0]}}).json()["cryozeta"]
    assert settings["mode"] == "remote" and settings["ready"] is False and settings["remote"] is None
    assert settings["remote_workdir"] == "~/.cryopilot/cryozeta_remote" and settings["remote_python"] == "python3"

    result = client.post("/api/settings/cryozeta/remote/check").json()
    assert result["ok"] is True and result["gpus"] == GPUS and result["for"] == ["me@gpu-box", "~/CryoZeta", "python3", ""]
    assert calls == [("me@gpu-box", "~/CryoZeta", "~/.cryopilot/cryozeta_remote", "python3", "")]
    assert cryozeta_settings()["ready"] is True
    env = driver_env("modeling")
    assert (env["CRYOZETA_MODE"], env["CRYOZETA_REMOTE_HOST"], env["CRYOZETA_REMOTE_PATH"], env["CRYOZETA_REMOTE_GPUS"]) == (
        "remote", "me@gpu-box", "~/CryoZeta", "0")
    assert set(processes_module.MANAGED_ENV) >= {"CRYOZETA_REMOTE_HOST", "CRYOZETA_REMOTE_PATH", "CRYOZETA_REMOTE_GPUS",
                                                  "CRYOZETA_REMOTE_WORKDIR", "CRYOZETA_REMOTE_PYTHON"}

    # A check of another host, folder or setup does not count.
    client.put("/api/settings", json={"cryozeta": {"remote_setup": "module load cuda"}})
    assert cryozeta_settings()["ready"] is False and driver_env("modeling")["CRYOZETA_REMOTE_SETUP"] == "module load cuda"
    client.post("/api/settings/cryozeta/remote/check")
    assert cryozeta_settings()["ready"] is True
    client.put("/api/settings", json={"cryozeta": {"remote_host": "other-box"}})
    assert cryozeta_settings()["ready"] is False and cryozeta_settings()["remote"] is None


def test_bad_ssh_hosts_are_refused(client):
    for host in ("-oProxyCommand=x", "two words"):
        assert client.put("/api/settings", json={"cryozeta": {"remote_host": host}}).status_code == 400
    assert client.put("/api/settings", json={"cryozeta": {"remote_gpus": ["x"]}}).status_code == 400


def test_an_unreachable_host_is_one_problem(monkeypatch):
    monkeypatch.setattr(cryozeta_bridge.RemoteCryoZetaClient, "check",
                        lambda self: (_ for _ in ()).throw(cryozeta_bridge.CryoZetaError("Could not connect to gpu-box over SSH")))
    result = cryozeta_bridge.check_remote("gpu-box", "~/CryoZeta", "~/w", "python3")
    assert result == {"ok": False, "path": "~/CryoZeta", "problems": ["Could not connect to gpu-box over SSH"],
                      "gpus": [], "connected": False}


def test_the_report_names_the_ssh_host(monkeypatch):
    from app.server import modeling_toolchain, report

    monkeypatch.setattr(modeling_toolchain, "status", lambda: {})
    remote = [{"name": "submit_cryozeta", "output": {"job_id": "remote-20261201-120000-abcdef", "host": "gpu-box"}, "text": ""}]
    local = [{"name": "submit_cryozeta", "output": {"job_id": "local-20261201-120000-abcdef"}, "text": ""}]
    server = [{"name": "submit_cryozeta", "output": {"job_id": "12345"}, "text": ""}]
    assert ["CryoZeta", "local installation on gpu-box over SSH, MSAs from a ColabFold server"] in report._software_versions(remote)
    assert ["CryoZeta", "local installation, MSAs from a ColabFold server"] in report._software_versions(local)
    assert ["CryoZeta", "web server"] in report._software_versions(server)
