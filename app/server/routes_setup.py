"""Health, the license, first-run setup, settings, credentials, processing guides, and updates."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timezone
from typing import Any

import anthropic
import httpx
import openai
from fastapi import APIRouter, Request

from ..version import VERSION
from . import alerts, cryosparc_bridge, cryozeta_bridge, guides, model_catalogue, modeling_toolchain, pricing, relion_bridge, updates
from . import manifests  # noqa: F401  puts the reconstruction agent's modules on the import path
import llm_client  # noqa: E402
from .config import HARNESS_SESSION_DB, MODELING_PYTHON, REPO_ROOT
from .state import (
    alert_sender,
    alerts_view,
    RECONSTRUCTION_EFFORTS,
    RECONSTRUCTION_SUPPORTED,
    REASONING_EFFORTS,
    SYSTEM,
    anthropic_key,
    api_error,
    credentials,
    cryosparc_credentials,
    cryosparc_settings,
    cryozeta_credentials,
    cryozeta_settings,
    defaults,
    experimental_settings,
    gemini_key,
    openai_key,
    parse_spending_limit,
    processes,
    processing_guide,
    relion_settings,
    store,
)

router = APIRouter()

# Accepting a different license (a new ID) asks everyone to accept again.
LICENSE_ID = "PolyForm-Noncommercial-1.0.0"
LICENSE_NAME = "PolyForm Noncommercial License 1.0.0"
LICENSE_FILE = REPO_ROOT / "LICENSE"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _openai_view() -> dict[str, Any]:
    return {"configured": bool(openai_key()), "source": credentials.source("openai_api_key")}


def _anthropic_view() -> dict[str, Any]:
    return {"configured": bool(anthropic_key()), "source": credentials.source("anthropic_api_key")}


def _gemini_view() -> dict[str, Any]:
    return {"configured": bool(gemini_key()), "source": credentials.source("gemini_api_key")}


def _license_view() -> dict[str, Any]:
    accepted = store.get_setting("license_accepted") or {}
    current = accepted.get("license") == LICENSE_ID
    return {"id": LICENSE_ID, "name": LICENSE_NAME, "accepted": current, "accepted_at": accepted.get("accepted_at") if current else None}


def setup_view() -> dict[str, Any]:
    return {
        "version": VERSION,
        "license": _license_view(),
        "onboarded": bool(store.get_setting("onboarded", False)),
        "platform": {"system": SYSTEM, "reconstruction_supported": RECONSTRUCTION_SUPPORTED},
        "openai": _openai_view(),
        "anthropic": _anthropic_view(),
        "gemini": _gemini_view(),
        "cryosparc": cryosparc_settings(),
        "cryozeta": cryozeta_settings(),
        "processing_guide": processing_guide(),
        "remember_credentials": credentials.remember,
        "defaults": defaults(),
        "modeling_tools": modeling_toolchain.status(),
        "alerts": alerts_view(),
        "experimental": experimental_settings(),
        "relion": relion_settings(),
        "prices_as_of": pricing.PRICES_AS_OF,
        "model_catalogue": model_catalogue.catalogue(),
        "my_models": model_catalogue.my_models(store),
    }


# ------------------------------------------------------------------ health
@router.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "openai_key_set": bool(openai_key()),
        "anthropic_key_set": bool(anthropic_key()),
        "gemini_key_set": bool(gemini_key()),
        "harness_db": str(HARNESS_SESSION_DB),
        "harness_db_exists": HARNESS_SESSION_DB.exists(),
        "modeling_python": MODELING_PYTHON,
        **setup_view(),
    }


# ----------------------------------------------------------------- updates
_restart_lock = threading.Lock()
_agent_requests = 0


def agent_request():
    """Protect a start or send until the driver takes over, including a cold start."""
    global _agent_requests
    with _restart_lock:
        if updates.restart_requested:
            raise api_error(409, "CryoPilot is restarting. Try again when it comes back.")
        _agent_requests += 1
    try:
        yield
    finally:
        with _restart_lock:
            _agent_requests -= 1


def _update_view() -> dict[str, Any]:
    working, paused = processes.turn_counts()
    reasons = []
    if working:
        reasons.append("1 agent is still working." if working == 1 else f"{working} agents are still working.")
    if paused:
        reasons.append(
            "1 agent is paused at its spending limit." if paused == 1 else f"{paused} agents are paused at their spending limits."
        )
        reasons.append("Resume or stop the paused work before restarting.")
    elif working:
        reasons.append("Restart when the work is done.")
    elif _agent_requests:
        reasons.append("CryoPilot is starting a turn. Try again when it finishes.")
    return {**updates.status(), "agents_running": working, "restart_blocker": " ".join(reasons) or None}


@router.get("/api/update")
def get_update() -> dict[str, Any]:
    return _update_view()


@router.post("/api/update/check")
def check_for_update() -> dict[str, Any]:
    if updates.checks_off():
        raise api_error(409, "Update checks are turned off on this server (CRYOPILOT_NO_UPDATE_CHECK=1).")
    try:
        updates.check_now()
    except updates.UpdateError as exc:
        raise api_error(502, str(exc))
    return _update_view()


@router.post("/api/update/install")
def install_update() -> dict[str, Any]:
    try:
        updates.start_install()
    except updates.UpdateError as exc:
        raise api_error(409, str(exc))
    return _update_view()


@router.post("/api/update/restart")
def restart_for_update() -> dict[str, Any]:
    # Once restart() succeeds, no new message may slip in before shutdown.
    with _restart_lock:
        view = _update_view()
        if view["restart_blocker"]:
            raise api_error(409, view["restart_blocker"])
        try:
            updates.restart()
        except updates.UpdateError as exc:
            raise api_error(409, str(exc))
        return view


# ----------------------------------------------------------------- license
@router.get("/api/license")
def get_license() -> dict[str, Any]:
    try:
        text = LICENSE_FILE.read_text(encoding="utf-8")
    except OSError as exc:
        raise api_error(500, f"Could not read the license: {exc}")
    return {**_license_view(), "text": text}


@router.post("/api/license/accept")
def accept_license() -> dict[str, Any]:
    store.set_setting("license_accepted", {"license": LICENSE_ID, "accepted_at": _now()})
    return setup_view()


# ------------------------------------------------------------------- setup
@router.get("/api/setup")
def get_setup() -> dict[str, Any]:
    return setup_view()


@router.post("/api/setup/complete")
def complete_setup() -> dict[str, Any]:
    store.set_setting("onboarded", True)
    return setup_view()


# ---------------------------------------------------------------- settings
@router.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return setup_view()


@router.put("/api/settings")
async def put_settings(request: Request) -> dict[str, Any]:
    body = await request.json()

    if "remember_credentials" in body:
        credentials.set_remember(bool(body["remember_credentials"]))

    openai = body.get("openai") or {}
    if openai.get("api_key"):
        credentials.set("openai_api_key", str(openai["api_key"]))
    if openai.get("clear"):
        credentials.set("openai_api_key", None)

    claude = body.get("anthropic") or {}
    if claude.get("api_key"):
        credentials.set("anthropic_api_key", str(claude["api_key"]))
    if claude.get("clear"):
        credentials.set("anthropic_api_key", None)

    gemini = body.get("gemini") or {}
    if gemini.get("api_key"):
        credentials.set("gemini_api_key", str(gemini["api_key"]))
    if gemini.get("clear"):
        credentials.set("gemini_api_key", None)

    cryosparc = body.get("cryosparc") or {}
    if cryosparc:
        saved = store.get_setting("cryosparc", {}) or {}
        changed = False
        for key in ("url", "email"):
            if key in cryosparc:
                value = str(cryosparc[key] or "").strip()
                changed = changed or value != saved.get(key)
                saved[key] = value
        if cryosparc.get("password"):
            credentials.set("cryosparc_password", str(cryosparc["password"]))
            changed = True
        if cryosparc.get("clear_password"):
            credentials.set("cryosparc_password", None)
            changed = True
        if changed:
            saved.pop("verified_at", None)
        store.set_setting("cryosparc", saved)

    cryozeta = body.get("cryozeta") or {}
    if cryozeta:
        saved = store.get_setting("cryozeta", {}) or {}
        changed = False
        for key in ("base_url", "username"):
            if key in cryozeta:
                value = str(cryozeta[key] or "").strip()
                changed = changed or value != saved.get(key)
                saved[key] = value
        # Self-hosted CryoZeta: none of these sign out of the EM server.
        if "mode" in cryozeta:
            if cryozeta["mode"] not in ("server", "local", "remote"):
                raise api_error(400, "CryoZeta runs on the EM server, on this computer, or on another computer over SSH.")
            saved["mode"] = cryozeta["mode"]
        if "local_path" in cryozeta:
            saved["local_path"] = str(cryozeta["local_path"] or "").strip()
        if "local_gpus" in cryozeta:
            try:
                saved["local_gpus"] = cryozeta_bridge.parse_gpu_list(cryozeta["local_gpus"] or [])
            except (TypeError, ValueError):
                raise api_error(400, "Choose GPUs by their numbers, for example 0 and 1.")
        if "remote_host" in cryozeta:
            host = str(cryozeta["remote_host"] or "").strip()
            if host:
                try:
                    cryozeta_bridge.validate_host(host)
                except cryozeta_bridge.CryoZetaError as exc:
                    raise api_error(400, str(exc))
            saved["remote_host"] = host
        for key in ("remote_path", "remote_workdir", "remote_python", "remote_setup"):
            if key in cryozeta:
                saved[key] = str(cryozeta[key] or "").strip()
        if "remote_gpus" in cryozeta:
            try:
                saved["remote_gpus"] = cryozeta_bridge.parse_gpu_list(cryozeta["remote_gpus"] or [])
            except (TypeError, ValueError):
                raise api_error(400, "Choose GPUs by their numbers, for example 0 and 1.")
        if "msa_server" in cryozeta:
            server = str(cryozeta["msa_server"] or "").strip().rstrip("/")
            if server and not server.startswith(("https://", "http://")):
                raise api_error(400, "The MSA server must be an https:// address.")
            saved["msa_server"] = server
        if cryozeta.get("password"):
            credentials.set("cryozeta_password", str(cryozeta["password"]))
            changed = True
        if cryozeta.get("clear_password"):
            credentials.set("cryozeta_password", None)
            changed = True
        if changed:
            saved.pop("verified_at", None)
        store.set_setting("cryozeta", saved)

    if "processing_guide" in body:
        choice = str(body["processing_guide"] or "").strip().lower()
        if choice not in guides.GUIDE_FILES:
            raise api_error(422, f"Unknown processing guide: {choice}")
        store.set_setting("processing_guide", choice)

    if "defaults" in body:
        incoming = body.get("defaults") or {}
        saved = store.get_setting("defaults", {}) or {}
        for key in ("reconstruction_model", "modeling_model"):
            if key in incoming:
                saved[key] = str(incoming[key] or "").strip()
        for key, allowed in (("reconstruction_effort", RECONSTRUCTION_EFFORTS), ("modeling_effort", REASONING_EFFORTS)):
            if key in incoming:
                value = str(incoming[key] or "").strip().lower()
                if value and value not in allowed:
                    raise api_error(422, f"Unknown reasoning effort: {value}")
                saved[key] = value
        if "modeling_max_turns" in incoming:
            try:
                turns = int(incoming["modeling_max_turns"])
            except (TypeError, ValueError):
                raise api_error(422, "Maximum turns must be a whole number")
            if not 1 <= turns <= 5000:
                raise api_error(422, "Maximum turns must be between 1 and 5000")
            saved["modeling_max_turns"] = turns
        if "spending_limit_usd" in incoming:
            try:
                saved["spending_limit_usd"] = parse_spending_limit(incoming["spending_limit_usd"])
            except ValueError as exc:
                raise api_error(422, str(exc))
        store.set_setting("defaults", saved)

    if "my_models" in body:
        try:
            store.set_setting(model_catalogue.SETTING, model_catalogue.validate(body["my_models"]))
        except ValueError as exc:
            raise api_error(422, str(exc))

    if isinstance(body.get("experimental"), dict) and "enabled" in body["experimental"]:
        store.set_setting("experimental", {"enabled": bool(body["experimental"]["enabled"])})

    if isinstance(body.get("relion"), dict):
        relion = body["relion"]
        saved = store.get_setting("relion", {}) or {}
        try:
            if "enabled" in relion:
                saved["enabled"] = bool(relion["enabled"])
            if "setup" in relion:
                saved["setup"] = relion_bridge.validate_setup(relion["setup"])
            if "workdir" in relion:
                saved["workdir"] = relion_bridge.validate_workdir(relion["workdir"])
            if "gpus" in relion:
                saved["gpus"] = relion_bridge.parse_gpu_list(relion["gpus"])
        except (TypeError, ValueError) as exc:
            raise api_error(400, str(exc) if isinstance(exc, ValueError) else "Choose GPUs by their numbers, for example 0,1.")
        store.set_setting("relion", saved)

    if isinstance(body.get("alerts"), dict):
        try:
            changed = alerts.apply_changes(store.get_setting("alerts", {}) or {}, body["alerts"], credentials.set)
        except alerts.AlertSettingsError as exc:
            raise api_error(422, str(exc))
        store.set_setting("alerts", changed)

    return setup_view()


@router.post("/api/settings/alerts/test")
def test_alerts() -> dict[str, Any]:
    results = alert_sender.test()
    if not results:
        raise api_error(400, "Add a webhook or an email address first.")
    return {"results": results, "alerts": alerts_view()}


# ---------------------------------------------------------- connection tests
@router.post("/api/settings/openai/test")
def test_openai() -> dict[str, Any]:
    key = openai_key()
    if not key:
        raise api_error(400, "Enter an OpenAI API key first.")
    try:
        models = sorted(model.id for model in openai.OpenAI(api_key=key, timeout=20).models.list())
    except openai.AuthenticationError:
        raise api_error(502, "OpenAI rejected this API key.")
    except openai.APIStatusError as exc:
        raise api_error(502, f"OpenAI returned HTTP {exc.status_code}.")
    except openai.APIConnectionError as exc:
        # The SDK's own text is only "Connection error."; the cause says why.
        raise api_error(502, f"Could not reach OpenAI: {exc.__cause__ or exc}")
    default = defaults()["reconstruction_model"]
    return {"ok": True, "model_count": len(models), "default_model_available": default in models, "models": models}


@router.post("/api/settings/anthropic/test")
def test_anthropic() -> dict[str, Any]:
    key = anthropic_key()
    if not key:
        raise api_error(400, "Enter an Anthropic API key first.")
    try:
        models = sorted(model.id for model in anthropic.Anthropic(api_key=key, timeout=20).models.list(limit=100))
    except anthropic.AuthenticationError:
        raise api_error(502, "Anthropic rejected this API key.")
    except anthropic.APIStatusError as exc:
        raise api_error(502, f"Anthropic returned HTTP {exc.status_code}.")
    except anthropic.APIConnectionError as exc:
        raise api_error(502, f"Could not reach Anthropic: {exc}")
    default = defaults()["reconstruction_model"]
    return {"ok": True, "model_count": len(models), "default_model_available": default in models, "models": models}


@router.post("/api/settings/gemini/test")
def test_gemini() -> dict[str, Any]:
    key = gemini_key()
    if not key:
        raise api_error(400, "Enter a Gemini API key first.")
    try:
        models = llm_client.gemini_models(key)
    except llm_client.GeminiError as exc:
        # Google answers a wrong key with 400 INVALID_ARGUMENT, and a key without access with 403.
        if exc.status_code in (401, 403) or "api key" in str(exc).lower():
            raise api_error(502, "Google rejected this API key.")
        raise api_error(502, f"Google returned HTTP {exc.status_code}.")
    except httpx.TransportError as exc:
        raise api_error(502, f"Could not reach Google: {exc}")
    default = defaults()["reconstruction_model"]
    return {"ok": True, "model_count": len(models), "default_model_available": default in models, "models": models}


@router.post("/api/settings/cryosparc/test")
def test_cryosparc() -> dict[str, Any]:
    url, email, password = cryosparc_credentials()
    try:
        result = cryosparc_bridge.test_connection(url, email, password)
    except Exception as exc:
        raise api_error(502, f"Could not sign in to CryoSPARC at {url}: {exc}")
    saved = store.get_setting("cryosparc", {}) or {}
    saved["verified_at"] = _now()
    store.set_setting("cryosparc", saved)
    return result


@router.post("/api/settings/cryozeta/local/check")
async def check_local_cryozeta(request: Request) -> dict[str, Any]:
    """Check a CryoZeta folder (the saved one unless the body names another) and list the GPUs."""

    try:
        body = await request.json()
    except ValueError:
        body = {}
    path = body.get("path") if isinstance(body, dict) else None
    if path is None:
        path = (store.get_setting("cryozeta", {}) or {}).get("local_path") or ""
    return await asyncio.to_thread(cryozeta_bridge.check_local, str(path))


@router.post("/api/settings/cryozeta/remote/check")
async def check_remote_cryozeta() -> dict[str, Any]:
    """Check the saved SSH computer: the connection, Python, the CryoZeta folder and
    its GPUs. The result is kept, so the settings know it is ready without SSH."""

    saved = store.get_setting("cryozeta", {}) or {}
    host = saved.get("remote_host") or ""
    path = saved.get("remote_path") or ""
    python = saved.get("remote_python") or cryozeta_bridge.DEFAULT_PYTHON
    setup = saved.get("remote_setup") or ""
    result = await asyncio.to_thread(cryozeta_bridge.check_remote, host, path,
                                     saved.get("remote_workdir") or cryozeta_bridge.DEFAULT_WORKDIR, python, setup)
    current = store.get_setting("cryozeta", {}) or {}
    current["remote_check"] = {**result, "for": [host, path, python, setup], "checked_at": int(time.time())}
    store.set_setting("cryozeta", current)
    return current["remote_check"]


@router.post("/api/settings/relion/check")
async def check_relion(request: Request) -> dict[str, Any]:
    """Check a RELION installation (with the saved setup command unless the body gives
    another) and list the GPUs. It runs a login shell, so it can take some seconds."""

    try:
        body = await request.json()
    except ValueError:
        body = {}
    setup = body.get("setup") if isinstance(body, dict) else None
    if setup is None:
        setup = relion_settings()["setup"]
    try:
        setup = relion_bridge.validate_setup(setup)
    except ValueError as exc:
        raise api_error(400, str(exc))
    return await asyncio.to_thread(relion_bridge.check_installation, setup)


@router.post("/api/settings/cryozeta/test")
def test_cryozeta() -> dict[str, Any]:
    base_url, username, password = cryozeta_credentials()
    try:
        result = cryozeta_bridge.test_login(base_url, username, password)
    except (cryozeta_bridge.CryoZetaError, ValueError) as exc:
        raise api_error(502, f"CryoZeta sign-in failed: {exc}")
    except Exception as exc:
        raise api_error(502, f"Could not reach CryoZeta: {exc}")
    saved = store.get_setting("cryozeta", {}) or {}
    saved["verified_at"] = _now()
    store.set_setting("cryozeta", saved)
    return result


@router.post("/api/settings/modeling-tools/refresh")
def refresh_modeling_tools() -> dict[str, Any]:
    return {"modeling_tools": modeling_toolchain.status(refresh=True)}


# ------------------------------------------------------------------ guides
@router.get("/api/guides")
def list_guides() -> dict[str, Any]:
    return {"guides": guides.list_guides(), "selected": processing_guide(), "default": guides.DEFAULT_GUIDE}


@router.get("/api/guides/{guide_id}")
def get_guide(guide_id: str) -> dict[str, Any]:
    try:
        return guides.read_guide(guide_id)
    except KeyError:
        raise api_error(404, f"Unknown processing guide: {guide_id}")
    except OSError as exc:
        raise api_error(404, f"Could not read the guide: {exc}")
