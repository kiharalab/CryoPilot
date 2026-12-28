"""iPhone notifications for the alerts a run raises: a question, the end of a run, an error, a spending pause.

Opt-in: nothing is sent until a paired iPhone turns notifications on in its
own Settings and registers its Apple push token here (routes_notifications.py).

Two ways an alert reaches a phone:

* **Push, through the relay.** This computer posts the event to the relay it
  is already paired through (``POST <relay>/v1/push/<machine_id>``, signed in
  with the same host secret as its WebSocket). The relay holds the Apple push
  key, signs the request to Apple and sends a fixed, generic text such as "A
  session is waiting for your answer." So no CryoPilot install ever carries an
  Apple key, and no session title, project name or agent message leaves this
  computer: the relay and Apple see only the event, the device token and the
  opaque session and project IDs that open the right session when tapped.
* **The in-app feed.** Every alert also goes into a short in-memory list the
  phone reads while CryoPilot is open (``GET /api/notifications/feed``). It
  travels inside the end-to-end encrypted tunnel, so it may name the session.
  This is how a phone hears about alerts when the relay cannot push.

A registration ends when the phone turns notifications off, when it is
revoked or paired again on the computer, or when Apple says the token is no
longer valid. ``CRYOPILOT_PUSH=off`` turns pushes off for this computer
without touching the feed.

Nothing here logs device tokens or the host secret.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import re
import secrets
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import certifi

from . import alerts

log = logging.getLogger("cryopilot.notifications")

SETTING_KEY = "mobile_notifications"
PUSH_ENV = "CRYOPILOT_PUSH"
EVENTS = tuple(alerts.EVENTS)
ENVIRONMENTS = ("development", "production")
# APNs tokens are 32 bytes today; Apple says not to rely on the length.
TOKEN_PATTERN = re.compile(r"[0-9a-f]{64,200}")
ID_PATTERN = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
FEED_SIZE = 50
PUSH_TIMEOUT_SECONDS = 10
# How long an answer from the relay about whether it can push is trusted.
SUPPORT_TTL_SECONDS = 10 * 60


class NotificationError(ValueError):
    """A registration that cannot be saved; ``status`` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------ the relay
@dataclass(frozen=True)
class RelayTarget:
    """Where pushes go and how this computer signs in there. Built from relay.py's settings and keys."""

    base_url: str
    machine_id: str
    host_secret: str
    access_token: str = ""


def relay_http_url(relay_url: str) -> str:
    """``wss://relay.example`` → ``https://relay.example`` (``ws://`` → ``http://`` for local tests)."""

    parts = urllib.parse.urlsplit(relay_url)
    scheme = {"wss": "https", "ws": "http"}.get(parts.scheme.lower(), parts.scheme.lower())
    return urllib.parse.urlunsplit((scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


@dataclass
class PushResult:
    # "sent", "unregistered" (forget the token), "unavailable" (the relay cannot push), or "failed".
    outcome: str
    error: str | None = None


class RelayPushClient:
    """Talks to the relay's push endpoint. `opener` is swapped for a fake in tests."""

    def __init__(self, opener: Callable[..., Any] = urllib.request.urlopen) -> None:
        self._open = opener

    def _context(self, url: str) -> ssl.SSLContext | None:
        # The packaged program cannot rely on finding this computer's certificates.
        return ssl.create_default_context(cafile=certifi.where()) if url.startswith("https:") else None

    def push(self, target: RelayTarget, body: dict[str, Any]) -> PushResult:
        url = f"{target.base_url}/v1/push/{target.machine_id}"
        headers = {"Content-Type": "application/json", "User-Agent": "CryoPilot"}
        request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        # A redirect must never forward credentials to a different host.
        request.add_unredirected_header("X-CryoPilot-Host-Secret", target.host_secret)
        if target.access_token:
            request.add_unredirected_header("X-Relay-Access-Token", target.access_token)
        try:
            with self._open(request, timeout=PUSH_TIMEOUT_SECONDS, context=self._context(url)) as response:
                response.read()
            return PushResult("sent")
        except urllib.error.HTTPError as exc:
            if exc.code == 410:
                return PushResult("unregistered", "Apple no longer accepts this iPhone's push token.")
            if exc.code in (404, 501, 503):
                return PushResult("unavailable", "The relay does not send push notifications.")
            if exc.code in (401, 403):
                return PushResult("failed", "The relay did not accept this computer's sign-in.")
            if exc.code == 429:
                return PushResult("failed", "The relay is limiting how often this computer can push.")
            return PushResult("failed", f"The relay answered HTTP {exc.code}.")
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            return PushResult("failed", f"Could not reach the relay: {reason}")

    def supports_push(self, target: RelayTarget) -> bool | None:
        """What the relay's /healthz says about pushes; None when it cannot be reached."""

        url = f"{target.base_url}/healthz"
        try:
            with self._open(urllib.request.Request(url, headers={"User-Agent": "CryoPilot"}),
                            timeout=PUSH_TIMEOUT_SECONDS, context=self._context(url)) as response:
                data = json.loads(response.read() or b"{}")
        except (urllib.error.URLError, OSError, ValueError):
            return None
        return bool(isinstance(data, dict) and data.get("push"))


# ------------------------------------------------------------------- the feed
class AlertFeed:
    """The last few alerts, for a phone that is open but cannot get pushes.

    IDs count up from 1 for the life of this process; `boot` changes on every
    restart, so a phone knows to start again instead of missing or repeating items.
    """

    def __init__(self, size: int = FEED_SIZE) -> None:
        self.boot = secrets.token_hex(8)
        self._items: collections.deque[dict[str, Any]] = collections.deque(maxlen=size)
        self._next = 1
        self._lock = threading.Lock()

    def add(self, item: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            entry = {"id": self._next, **item}
            self._next += 1
            self._items.append(entry)
            return entry

    def since(self, boot: str | None, after: int | None) -> dict[str, Any]:
        """Items after `after` from this boot. Another boot or no cursor gets only the cursor."""

        with self._lock:
            cursor = self._next - 1
            items = [dict(item) for item in self._items if item["id"] > after] if boot == self.boot and after is not None else []
        return {"boot": self.boot, "cursor": cursor, "items": items}


# -------------------------------------------------------------- the notifier
class Notifier:
    """Keeps the registrations, fills the feed, and sends pushes for each alert.

    `store` is the app store (settings and paired devices); `target` returns
    where to push, or None when iPhone access is off.
    """

    def __init__(
        self,
        store: Any,
        target: Callable[[], RelayTarget | None],
        *,
        client: RelayPushClient | None = None,
        feed: AlertFeed | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.target = target
        self.client = client or RelayPushClient()
        self.feed = feed or AlertFeed()
        self.clock = clock
        self._lock = threading.RLock()
        self._support: tuple[str, float, bool | None] | None = None

    # ------------------------------------------------------- registrations
    def _devices(self) -> dict[str, dict[str, Any]]:
        saved = self.store.get_setting(SETTING_KEY, {}) or {}
        devices = saved.get("devices")
        return dict(devices) if isinstance(devices, dict) else {}

    def _save(self, devices: dict[str, dict[str, Any]]) -> None:
        saved = dict(self.store.get_setting(SETTING_KEY, {}) or {})
        saved["devices"] = devices
        self.store.set_setting(SETTING_KEY, saved)

    def _paired(self, device_id: str) -> dict[str, Any] | None:
        device = self.store.get_paired_device(device_id)
        return device if device and not device.get("revoked_at") else None

    def _still_paired(self, device_id: str, registration: dict[str, Any]) -> bool:
        # Pairing again sets a new created_at, so a revoked-then-re-paired phone must register again.
        device = self._paired(device_id)
        return device is not None and device.get("created_at") == registration.get("paired_at")

    def register(self, device_id: str, body: Any) -> dict[str, Any]:
        """Save or update a phone's push token and which alerts it wants."""

        if not ID_PATTERN.fullmatch(device_id or ""):
            raise NotificationError(400, "Invalid device ID.")
        if not isinstance(body, dict):
            raise NotificationError(422, "Send the registration as a JSON object.")
        device = self._paired(device_id)
        if device is None:
            raise NotificationError(403, "This iPhone is not paired with this computer. Pair it again.")
        token = str(body.get("token") or "").strip().lower()
        if not TOKEN_PATTERN.fullmatch(token):
            raise NotificationError(422, "The push token must be the hexadecimal token from Apple.")
        environment = body.get("environment") or "production"
        if environment not in ENVIRONMENTS:
            raise NotificationError(422, "environment must be development or production.")
        events = _events(body.get("events", list(EVENTS)))
        with self._lock:
            devices = self._devices()
            # A phone paired again under a new device ID keeps its token: drop the old entry.
            devices = {key: value for key, value in devices.items() if key == device_id or value.get("token") != token}
            previous = devices.get(device_id) or {}
            devices[device_id] = {
                "token": token,
                "environment": environment,
                "events": events,
                "paired_at": device.get("created_at"),
                "registered_at": previous.get("registered_at") or _now(),
                "updated_at": _now(),
                "last": previous.get("last") if previous.get("token") == token else None,
            }
            self._save(devices)
        return self.device_view(device_id)

    def unregister(self, device_id: str) -> bool:
        with self._lock:
            devices = self._devices()
            if devices.pop(device_id, None) is None:
                return False
            self._save(devices)
            return True

    def _note(self, device_id: str, token: str, result: PushResult) -> None:
        """Record how the last push went; forget a token Apple refused or a phone no longer paired."""

        with self._lock:
            devices = self._devices()
            entry = devices.get(device_id)
            if entry is None or entry.get("token") != token:
                return  # changed while the push was in flight
            if result.outcome == "unregistered":
                devices.pop(device_id)
            else:
                entry = {**entry, "last": {"at": _now(), "ok": result.outcome == "sent", "error": result.error}}
                devices[device_id] = entry
            self._save(devices)

    def device_view(self, device_id: str) -> dict[str, Any] | None:
        entry = self._devices().get(device_id)
        if entry is None or not self._still_paired(device_id, entry):
            return None
        # Never send the token back; the phone has it.
        return {"registered": True, "environment": entry["environment"], "events": list(entry["events"]),
                "registered_at": entry.get("registered_at"), "last": entry.get("last")}

    # --------------------------------------------------------------- status
    def _supports(self, target: RelayTarget) -> bool | None:
        cached = self._support
        if cached and cached[0] == target.base_url and self.clock() - cached[1] < SUPPORT_TTL_SECONDS:
            return cached[2]
        answer = self.client.supports_push(target)
        self._support = (target.base_url, self.clock(), answer)
        return answer

    def push_status(self) -> dict[str, Any]:
        """Whether pushes can reach a phone, and if not, why, in words for the phone's Settings."""

        if os.environ.get(PUSH_ENV, "").strip().lower() in ("off", "0", "false", "no"):
            return {"available": False, "reason": "Push notifications are turned off on this computer."}
        target = self.target()
        if target is None:
            return {"available": False, "reason": "iPhone access is off on this computer."}
        supported = self._supports(target)
        if supported is None:
            return {"available": False, "reason": "This computer could not reach the relay to check for push notifications."}
        if not supported:
            return {"available": False, "reason": "This relay does not send push notifications. Alerts appear while CryoPilot is open."}
        return {"available": True, "reason": None}

    def status(self, device_id: str | None) -> dict[str, Any]:
        return {
            "events": list(EVENTS),
            "push": self.push_status(),
            "device": self.device_view(device_id) if device_id else None,
            "feed": {"boot": self.feed.boot},
        }

    # -------------------------------------------------------------- sending
    def on_alert(self, alert: alerts.Alert) -> None:
        """An AlertSender listener: add the alert to the feed, then push it to each phone that wants it."""

        project_id = ""
        try:
            project_id = str(self.store.get_session(alert.session_id).get("project_id") or "")
        except Exception:
            pass
        self.feed.add({
            "event": alert.event,
            "session_id": alert.session_id,
            "project_id": project_id,
            "session_title": alert.session,
            "at": _now(),
        })
        if alert.event not in EVENTS or not ID_PATTERN.fullmatch(alert.session_id or ""):
            return
        self._push_all(alert.event, alert.session_id, project_id)

    def _push_all(self, event: str, session_id: str, project_id: str, only: str | None = None) -> list[tuple[str, PushResult]]:
        devices = self._devices()
        if not devices or not self.push_status()["available"]:
            return []
        target = self.target()
        if target is None:
            return []
        results = []
        for device_id, entry in devices.items():
            if only is not None and device_id != only:
                continue
            if not self._still_paired(device_id, entry):
                self.unregister(device_id)
                continue
            if event != "test" and event not in entry.get("events", ()):
                continue
            body = {"token": entry["token"], "environment": entry["environment"], "event": event,
                    "session_id": session_id, "project_id": project_id if ID_PATTERN.fullmatch(project_id or "") else ""}
            result = self.client.push(target, body)
            if result.outcome == "unavailable":
                self._support = (target.base_url, self.clock(), False)
            elif result.outcome == "failed":
                log.warning("A push notification was not sent: %s", result.error)
            self._note(device_id, entry["token"], result)
            results.append((device_id, result))
        return results

    def send_test(self, device_id: str) -> dict[str, Any]:
        """Push a test notification to one phone now and say how it went."""

        if self.device_view(device_id) is None:
            raise NotificationError(404, "Turn on notifications on this iPhone first.")
        status = self.push_status()
        if not status["available"]:
            return {"ok": False, "error": status["reason"]}
        results = self._push_all("test", "", "", only=device_id)
        if not results:
            return {"ok": False, "error": "Nothing was sent."}
        result = results[0][1]
        return {"ok": result.outcome == "sent", "error": result.error}


def _events(value: Any) -> list[str]:
    """Which alerts a phone wants, as a list of names or a {name: bool} map."""

    if isinstance(value, dict):
        names = [name for name, on in value.items() if on is True]
        unknown = [name for name in value if name not in EVENTS]
    elif isinstance(value, list):
        names = [name for name in value if isinstance(name, str)]
        unknown = [name for name in value if name not in EVENTS]
    else:
        raise NotificationError(422, "events must be a list of alert names.")
    if unknown:
        raise NotificationError(422, f"Unknown alert: {unknown[0]}")
    return [name for name in EVENTS if name in names]
