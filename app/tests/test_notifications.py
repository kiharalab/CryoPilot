"""iPhone notifications: registrations, the in-app feed, and pushes through the relay, with a fake relay."""

from __future__ import annotations

import io
import json
import urllib.error
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.server import alerts, notifications
from app.server.notifications import AlertFeed, Notifier, PushResult, RelayPushClient, RelayTarget, relay_http_url
from app.server.store import AppStore

TOKEN = "ab" * 32
TARGET = RelayTarget("https://relay.example", "0" * 32, "s" * 43, "")


class FakeRelay:
    """Stands in for RelayPushClient: records pushes and answers what the test says."""

    def __init__(self, supports: bool | None = True, outcome: str = "sent") -> None:
        self.supports = supports
        self.outcome = outcome
        self.pushes: list[dict[str, Any]] = []
        self.checks = 0

    def push(self, target: RelayTarget, body: dict[str, Any]) -> PushResult:
        self.pushes.append(body)
        return PushResult(self.outcome, None if self.outcome == "sent" else "nope")

    def supports_push(self, target: RelayTarget) -> bool | None:
        self.checks += 1
        return self.supports


@pytest.fixture()
def app_store(tmp_path):
    store = AppStore(tmp_path / "notifications.sqlite3")
    store.upsert_paired_device("phone1", "pub1", "Phone")
    return store


def make(app_store, relay: FakeRelay | None = None, target: RelayTarget | None = TARGET) -> tuple[Notifier, FakeRelay]:
    relay = relay or FakeRelay()
    return Notifier(app_store, lambda: target, client=relay), relay


def test_relay_url_becomes_https():
    assert relay_http_url("wss://relay.example/") == "https://relay.example"
    assert relay_http_url("ws://127.0.0.1:8080") == "http://127.0.0.1:8080"


def test_registration_needs_a_paired_phone_and_a_real_token(app_store):
    notifier, _ = make(app_store)
    with pytest.raises(notifications.NotificationError) as exc:
        notifier.register("stranger", {"token": TOKEN})
    assert exc.value.status == 403
    for bad in ({"token": "xyz"}, {"token": TOKEN, "environment": "beta"}, {"token": TOKEN, "events": ["spam"]}, None):
        with pytest.raises(notifications.NotificationError) as exc:
            notifier.register("phone1", bad)
        assert exc.value.status == 422
    view = notifier.register("phone1", {"token": TOKEN.upper(), "environment": "development", "events": ["question", "failed"]})
    assert view["registered"] and view["events"] == ["question", "failed"] and "token" not in view
    assert app_store.get_setting(notifications.SETTING_KEY)["devices"]["phone1"]["token"] == TOKEN


def test_alert_pushes_only_ids_and_the_event_and_feeds_the_app(app_store):
    notifier, relay = make(app_store)
    notifier.register("phone1", {"token": TOKEN, "events": ["question"]})
    alert = alerts.Alert(event="question", session_id="sess1", session="Secret title", project="Secret project",
                         message="Private agent text", duration=300, cost_usd=1.5)
    notifier.on_alert(alert)
    assert relay.pushes == [{"token": TOKEN, "environment": "production", "event": "question", "session_id": "sess1", "project_id": ""}]
    assert "Secret" not in json.dumps(relay.pushes) and "Private" not in json.dumps(relay.pushes)
    # A turned-off event is not pushed but still reaches the feed.
    notifier.on_alert(alerts.Alert(event="finished", session_id="sess1", session="Secret title"))
    assert len(relay.pushes) == 1
    feed = notifier.feed.since(notifier.feed.boot, 0)
    assert [item["event"] for item in feed["items"]] == ["question", "finished"]
    assert feed["items"][0]["session_title"] == "Secret title" and feed["cursor"] == 2
    assert notifier.device_view("phone1")["last"]["ok"] is True


def test_revoked_or_repaired_phones_and_rejected_tokens_are_forgotten(app_store):
    notifier, relay = make(app_store)
    notifier.register("phone1", {"token": TOKEN})
    app_store.revoke_paired_device("phone1")
    notifier.on_alert(alerts.Alert(event="failed", session_id="sess1"))
    assert relay.pushes == [] and notifier.device_view("phone1") is None
    assert "phone1" not in app_store.get_setting(notifications.SETTING_KEY)["devices"]

    # Pairing again lifts the revocation but the old registration stays gone until the phone registers again.
    app_store.upsert_paired_device("phone1", "pub2", "Phone")
    notifier.register("phone1", {"token": TOKEN})
    relay.outcome = "unregistered"
    notifier.on_alert(alerts.Alert(event="failed", session_id="sess1"))
    assert len(relay.pushes) == 1 and notifier.device_view("phone1") is None


def test_a_new_device_id_with_the_same_token_replaces_the_old_entry(app_store):
    notifier, _ = make(app_store)
    app_store.upsert_paired_device("phone2", "pub2", "Phone")
    notifier.register("phone1", {"token": TOKEN})
    notifier.register("phone2", {"token": TOKEN})
    assert list(app_store.get_setting(notifications.SETTING_KEY)["devices"]) == ["phone2"]


def test_no_push_without_relay_support_or_when_turned_off(app_store, monkeypatch):
    notifier, relay = make(app_store, FakeRelay(supports=False))
    notifier.register("phone1", {"token": TOKEN})
    notifier.on_alert(alerts.Alert(event="question", session_id="sess1"))
    assert relay.pushes == [] and notifier.feed.since(notifier.feed.boot, 0)["items"]
    status = notifier.status("phone1")
    assert status["push"]["available"] is False and "relay" in status["push"]["reason"]
    assert relay.checks == 1  # the answer is cached

    notifier, relay = make(app_store, target=None)
    assert notifier.push_status()["reason"] == "iPhone access is off on this computer."

    monkeypatch.setenv(notifications.PUSH_ENV, "off")
    notifier, relay = make(app_store)
    notifier.on_alert(alerts.Alert(event="question", session_id="sess1"))
    assert relay.pushes == [] and relay.checks == 0


def test_a_relay_that_stops_pushing_is_remembered(app_store):
    notifier, relay = make(app_store, FakeRelay(outcome="unavailable"))
    notifier.register("phone1", {"token": TOKEN})
    notifier.on_alert(alerts.Alert(event="question", session_id="sess1"))
    assert notifier.push_status()["available"] is False


def test_feed_cursor_survives_only_within_one_boot():
    feed = AlertFeed(size=2)
    assert feed.since(None, None) == {"boot": feed.boot, "cursor": 0, "items": []}
    for n in range(3):
        feed.add({"event": "finished", "session_id": f"s{n}"})
    assert [item["id"] for item in feed.since(feed.boot, 0)["items"]] == [2, 3]
    assert feed.since(feed.boot, 3)["items"] == []
    assert feed.since("old-boot", 0) == {"boot": feed.boot, "cursor": 3, "items": []}


def test_send_test_requires_a_registration(app_store):
    notifier, relay = make(app_store)
    with pytest.raises(notifications.NotificationError):
        notifier.send_test("phone1")
    notifier.register("phone1", {"token": TOKEN, "events": []})
    assert notifier.send_test("phone1") == {"ok": True, "error": None}
    assert relay.pushes[0]["event"] == "test"


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_relay_client_signs_in_and_maps_relay_answers():
    seen: list[Any] = []

    def opener(status: int | None, body: bytes = b"{}"):
        def open_(request, timeout, context):
            seen.append(request)
            if status:
                raise urllib.error.HTTPError(request.full_url, status, "x", {}, io.BytesIO(b"{}"))
            return _Response(body)
        return open_

    target = RelayTarget("https://relay.example", "a" * 32, "secret" * 8, "tok")
    assert RelayPushClient(opener(None)).push(target, {"event": "question"}).outcome == "sent"
    request = seen[-1]
    assert request.full_url == f"https://relay.example/v1/push/{'a' * 32}"
    assert request.get_header("X-cryopilot-host-secret") == "secret" * 8 and request.get_header("X-relay-access-token") == "tok"
    assert RelayPushClient(opener(410)).push(target, {}).outcome == "unregistered"
    assert RelayPushClient(opener(503)).push(target, {}).outcome == "unavailable"
    assert RelayPushClient(opener(502)).push(target, {}).outcome == "failed"
    assert RelayPushClient(opener(None, b'{"ok":true,"push":true}')).supports_push(target) is True
    assert RelayPushClient(opener(None, b'{"ok":true}')).supports_push(target) is False


def test_alert_sender_hands_alerts_to_listeners_without_any_channel():
    got: list[alerts.Alert] = []
    sender = alerts.AlertSender(settings=lambda: {"events": {"question": False}}, secret=lambda _: "", record=lambda _: None)
    sender.add_listener(lambda alert: (_ for _ in ()).throw(RuntimeError("boom")))  # a broken listener
    sender.add_listener(got.append)
    sender.enqueue(lambda: alerts.Alert(event="question", session_id="s1"))
    sender.wait_until_idle()
    # Webhook switches do not apply to listeners, and a failing listener does not stop the next.
    assert [alert.event for alert in got] == ["question"]


def test_routes(app_store, monkeypatch):
    from app.server import routes_notifications

    notifier, relay = make(app_store)
    monkeypatch.setattr(routes_notifications, "notifier", notifier)
    app = FastAPI()
    app.include_router(routes_notifications.router)
    client = TestClient(app)

    status = client.get("/api/notifications", params={"device_id": "phone1"}).json()
    assert status["events"] == ["finished", "question", "failed", "paused"] and status["device"] is None
    assert client.put("/api/notifications/devices/nobody", json={"token": TOKEN}).status_code == 403
    response = client.put("/api/notifications/devices/phone1", json={"token": TOKEN, "events": ["finished"]})
    assert response.status_code == 200 and response.json()["device"]["events"] == ["finished"]
    assert client.post("/api/notifications/devices/phone1/test").json()["ok"] is True
    notifier.on_alert(alerts.Alert(event="finished", session_id="sess1", session="Title"))
    boot = client.get("/api/notifications").json()["feed"]["boot"]
    feed = client.get("/api/notifications/feed", params={"boot": boot, "after": 0}).json()
    assert feed["items"][0]["session_id"] == "sess1"
    assert client.delete("/api/notifications/devices/phone1").json() == {"ok": True, "removed": True}
    assert client.delete("/api/notifications/devices/phone1").json()["removed"] is False


def test_the_app_registers_its_listener_once():
    from app.server import routes_notifications, state

    assert state.alert_sender._listeners.count(routes_notifications.notifier.on_alert) == 1


def test_a_phone_through_the_relay_can_only_manage_its_own_registration(app_store, monkeypatch):
    from app.server import routes_notifications

    notifier, _ = make(app_store)
    monkeypatch.setattr(routes_notifications, "notifier", notifier)
    inner = FastAPI()
    inner.include_router(routes_notifications.router)

    async def as_phone1(scope, receive, send):
        # What relay.serve_request adds for a tunnelled request after the handshake.
        scope = {**scope, "extensions": {**(scope.get("extensions") or {}), "cryopilot.relay": {"scope": "mobile", "device_id": "phone1"}}}
        await inner(scope, receive, send)

    client = TestClient(as_phone1)
    app_store.upsert_paired_device("phone2", "pub2", "Other phone")
    assert client.put("/api/notifications/devices/phone2", json={"token": TOKEN}).status_code == 403
    assert client.get("/api/notifications", params={"device_id": "phone2"}).status_code == 403
    assert client.put("/api/notifications/devices/phone1", json={"token": TOKEN}).status_code == 200
