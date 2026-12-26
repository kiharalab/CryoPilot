"""Settings > iPhone: the relay connection, pairing codes, and paired phones (see relay.py).

Phones themselves never reach these routes: the mobile scope blocks /api/remote.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool

from . import relay
from .state import api_error, store

router = APIRouter(prefix="/api/remote")
manager = relay.RelayManager(store)


def _guard(call):
    try:
        return call()
    except relay.RelayError as exc:
        raise api_error(exc.status, exc.message)


@router.get("/status")
def remote_status() -> dict[str, Any]:
    """{enabled, relay_url, state, error, machine_id, connected_clients, access_token_set, devices:[...]}"""

    return _guard(manager.status)


@router.put("/config")
async def remote_config(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise api_error(422, "Send the settings as a JSON object.")
    # Restarting the connection waits for the old one to close; keep it off the event loop.
    return await run_in_threadpool(_guard, lambda: manager.configure(body))


@router.post("/pair")
def remote_pair(response: Response) -> dict[str, Any]:
    """{code, expires_at, expires_in, uri, machine_id, relay_url, server_name}"""

    response.headers["Cache-Control"] = "no-store"
    return _guard(manager.pair)


@router.delete("/devices/{device_id}")
def remote_revoke(device_id: str) -> dict[str, Any]:
    if not _guard(lambda: manager.revoke(device_id)):
        raise api_error(404, "No iPhone with that ID is paired.")
    return {"ok": True}


def startup() -> None:
    manager.start()


def shutdown() -> None:
    manager.stop()
