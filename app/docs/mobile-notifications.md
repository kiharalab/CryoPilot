# iPhone notifications

The CryoPilot iPhone app can notify you when a run needs you. These are the
same four alerts that the webhook and email alerts send:

| Event | Push text |
| --- | --- |
| `question` | A session is waiting for your answer. |
| `finished` | A run finished. (Only for turns longer than 2 minutes.) |
| `failed` | A run stopped because of an error. |
| `paused` | A run paused at its spending limit. |

Notifications are off until you turn them on in the app (Settings →
Notifications). You can choose the events there. When you tap a notification,
the app opens that session. If necessary, it switches the server and project
first.

## How it works

```
CryoPilot server ──(event, token, IDs)──▶ relay ──(signed APNs request)──▶ Apple ──▶ iPhone
        ▲                                                                              │
        └──────────── registration, feed (end-to-end encrypted tunnel) ◀──────────────┘
```

1. When you turn notifications on, the phone asks iOS for permission and an
   APNs device token. Then it sends the token to the server through the
   encrypted tunnel (`PUT /api/notifications/devices/{device_id}`).
2. When a run raises an alert (`state._queue_alert` → `AlertSender`), the
   listener in `app/server/notifications.py` sends the event to the relay
   that the server is paired through. The request goes to
   `POST <relay>/v1/push/<machine_id>` with the server's host secret.
3. The relay (`relay/internal/relay/push.go`) selects the Apple key for the phone’s environment. It
   signs an ES256 provider token and sends a generic text to Apple.

**Privacy.** Session titles, project names and agent messages never leave
the computer in a push. The relay and Apple see only the event name, the
device token, the machine ID and the session and project IDs, which are random
identifiers. The app uses these IDs to open the right session. Webhook and
email alerts are separate and have their own settings.

**No Apple keys in installs.** Each CryoPilot install uses the host secret
that it already uses for the relay WebSocket. The relay accepts a push only
from a `machine_id` that is already bound to that secret. A push never
creates a binding. The relay chooses the text, so a host cannot send its own
text through the push endpoint.

## When push is not available

If the relay has no Apple key, the server turns push off, iOS denies
permission, or the server cannot reach the relay, the app still shows a banner
for new alerts while it is open. It reads the server's alert feed
(`GET /api/notifications/feed`) every 15 seconds through the encrypted tunnel.
The banner can name the session because the feed does not leave the tunnel.
Tap the banner to open the session. The banner is skipped when push already
reaches the phone, and for the session that is on screen. Settings →
Notifications tells you which mode is in use and why.

The feed is kept in memory and holds the last 50 alerts. After a restart, the
server starts a new feed with a new `boot` value. The phone then reads that
feed from the beginning.

## Opt-out and revocation

A server stops sending pushes to a phone when one of these things happens:

- You turn notifications off in the app. The phone sends
  `DELETE /api/notifications/devices/{device_id}`. If the phone is not
  connected to that server, it sends the request the next time that it
  connects.
- You choose **Forget server** in the app. The phone deletes the registration
  before it deletes its key.
- You revoke the phone in Settings → iPhone on the computer, or pair it
  again. The registration records when the phone was paired. A revoked or
  re-paired phone gets no more pushes. The server removes its registration
  the next time that it sends a push. A re-paired phone registers again the next time that it
  connects.
- Apple reports that the token is no longer valid (`410`, `BadDeviceToken`,
  or `DeviceTokenNotForTopic`). The relay returns `410` and the server
  removes the token.

A phone that connects through the relay can manage only its own
registration. The server compares the `device_id` in the path with the
device that completed the handshake.

## Configuration

### Relay operator

Create separate Sandbox and Production APNs keys for the same Apple team
and bundle ID (`org.kiharalab.CryoPilot`). Development registrations use the
Sandbox key. TestFlight and App Store registrations use the Production key.
Each environment has a separate provider token cache.

Follow [the relay setup guide](../../relay/README.md#push-notifications) and
use `docker-compose.push-dual.yml` with the base Compose file. Set
`RELAY_APNS_TEAM_ID`, `RELAY_APNS_SANDBOX_KEY_FILE`, `RELAY_APNS_SANDBOX_KEY_ID`,
`RELAY_APNS_PRODUCTION_KEY_FILE` and `RELAY_APNS_PRODUCTION_KEY_ID` in the relay's
`.env`. Keep both private keys on the relay, readable only by UID 65532.
The legacy shared-key override continues to work on its own.

Check `GET /healthz` for both `push_environments.development` and
`push_environments.production`. The general `push` flag is true when at least
one environment is configured. Caddy must forward `/v1/push/*`.

### CryoPilot server

You do not need to configure anything. Push uses the relay URL and host
secret that Settings → iPhone already uses. To turn off pushes on one
computer, set `CRYOPILOT_PUSH=off`. The in-app feed continues to work.
The server caches the relay's `/healthz` answer for 10 minutes.

Registrations are stored in the app database's `mobile_notifications`
setting, with each device ID mapped to its token, environment, events,
pairing time and last result. The API never returns the token.

### iOS app

The app target has the entitlement `Config/CryoPilot.entitlements`
(`aps-environment`). Debug builds register as `development` and use Apple's
sandbox. Release, TestFlight and App Store builds register as `production`,
and Xcode signs them with the production entitlement. Push Notifications must
be enabled on the App ID. Automatic signing does this.

## Server API

All routes are under the mobile scope, so a paired phone can call them.

| Route | Body / query | Answer |
| --- | --- | --- |
| `GET /api/notifications` | `?device_id=` | `{events, push: {available, reason}, device: {registered, environment, events, registered_at, last} \| null, feed: {boot}}` |
| `PUT /api/notifications/devices/{device_id}` | `{token, environment: "development"\|"production", events: [...]}` | `{device, push}`. Returns 403 if the phone is not paired and 422 if a value is invalid. |
| `DELETE /api/notifications/devices/{device_id}` | | `{ok: true, removed}`. You can repeat this request safely. |
| `POST /api/notifications/devices/{device_id}/test` | | `{ok, error}`. Sends one test push now. |
| `GET /api/notifications/feed` | `?boot=&after=` | `{boot, cursor, items: [{id, event, session_id, project_id, session_title, at}]}` |

## Tests

- `app/tests/test_notifications.py` tests registration, revocation and
  re-pairing, the feed, relay answers, the `AlertSender` listener and the
  routes. It uses a fake relay.
- `relay/internal/relay/push_test.go` tests the push endpoint against a fake
  HTTP/2 Apple server. It checks the JWT signature, the fixed text, host
  authentication, error mapping, the retry for an expired token and the rate
  limit.
- `ios/CryoPilot/CryoPilotTests/NotificationsTests.swift` tests payload
  parsing, the feed cursor, preferences, registration and opt-out against a
  scripted server, the banner, and opening the exact session from a tap.

No test sends a real notification. To test the full path, you need a relay
with a real key, a signed build on a physical iPhone and Settings →
Notifications → Send a test notification.
