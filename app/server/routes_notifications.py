"""iPhone notifications: a paired phone registers its push token and reads the in-app feed (see notifications.py).

Phones reach these routes through the relay's mobile scope. The device ID in
the path is the one the phone paired with (ServerProfile.relay.deviceID);
registration needs that phone to be paired and not revoked.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool

from . import notifications
from .notifications import Notifier, RelayTarget, relay_http_url
from .routes_relay import manager as relay_manager
from .state import alert_sender, api_error, store


def _check_device(request: Request) -> None:
    """A phone may only manage its own registration."""
    relay = request.scope.get("extensions", {}).get("cryopilot.relay")
    device = request.path_params.get("device_id") or request.query_params.get("device_id")
    if relay is not None and device and device != relay.get("device_id"):
        raise api_error(403, "This notification setting belongs to another device.")


router = APIRouter(prefix="/api/notifications", dependencies=[Depends(_check_device)])


def _relay_target() -> RelayTarget | None:
    """Push through the relay this computer is paired through, signed in with its host secret."""

    if not relay_manager.settings()["enabled"] or not relay_manager.keys.exists():
        return None
    keys = relay_manager.keys
    return RelayTarget(
        base_url=relay_http_url(relay_manager.settings()["relay_url"]),
        machine_id=keys.machine_id,
        host_secret=keys.host_secret,
        access_token=keys.access_token,
    )


notifier = Notifier(store, _relay_target)
# Every alert a run raises (state._queue_alert) now reaches the feed and the registered phones too.
alert_sender.add_listener(notifier.on_alert)


def _guard(call):
    try:
        return call()
    except notifications.NotificationError as exc:
        raise api_error(exc.status, exc.message)


@router.get("")
def notification_status(device_id: str | None = None) -> dict[str, Any]:
    """{events, push: {available, reason}, device: {registered, environment, events, registered_at, last} | null, feed: {boot}}"""

    return notifier.status(device_id)


@router.put("/devices/{device_id}")
async def register_device(device_id: str, request: Request) -> dict[str, Any]:
    """Body {token: hex APNs token, environment: "development"|"production", events: [names]}; answers like GET's device."""

    try:
        body = await request.json()
    except ValueError:
        body = None
    view = _guard(lambda: notifier.register(device_id, body))
    return {"device": view, "push": await run_in_threadpool(notifier.push_status)}


@router.delete("/devices/{device_id}")
def unregister_device(device_id: str) -> dict[str, Any]:
    """Turn notifications off for a phone. Answers ok even when it was not registered, so opting out is idempotent."""

    return {"ok": True, "removed": notifier.unregister(device_id)}


@router.post("/devices/{device_id}/test")
def test_device(device_id: str) -> dict[str, Any]:
    """{ok, error}: push one test notification to this phone now."""

    return _guard(lambda: notifier.send_test(device_id))


@router.get("/feed")
def notification_feed(boot: str | None = None, after: int | None = None) -> dict[str, Any]:
    """{boot, cursor, items: [{id, event, session_id, project_id, session_title, at}]} after `after` in this `boot`."""

    return notifier.feed.since(boot, after)
