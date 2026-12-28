"""iPhone access through the CryoPilot relay.

This computer keeps one outbound WebSocket to the relay
(``<relay_url>/v1/host/<machine_id>``), so a phone can reach it without an
open port. The relay only forwards frames: each phone runs the handshake in
``relay_crypto.py`` with this computer's key, and its requests arrive
encrypted. A paired phone may call a fixed part of the app's API (the
"mobile" scope below). Requests run in this process against the FastAPI app
itself, signed in as this server, and never carry the phone's own cookies or
tokens.

Files: ``APP_HOME/relay_keys.json`` (mode 0600) holds the host's private key,
the secret the relay knows this host by, and an optional relay access token.
Paired phones are in the ``paired_devices`` table of the app database.

Nothing here logs keys, secrets, pairing codes, or request or response bodies.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import logging
import os
import random
import re
import secrets
import socket
import ssl
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import quote, unquote, urlencode, urlsplit

import certifi
from websockets.asyncio.client import connect

from . import auth
from . import relay_crypto as rc
from .config import APP_HOME
from .password import _write_private
from ..version import VERSION

log = logging.getLogger("cryopilot.relay")

DEFAULT_RELAY_URL = "wss://relay.cryopilot.org"
KEYS_PATH = APP_HOME / "relay_keys.json"
SETTING_KEY = "remote"
ACCESS_TOKEN_ENV = "CRYOPILOT_RELAY_ACCESS_TOKEN"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]"}

PAIRING_CODE_TTL = 5 * 60
# Expired codes are kept this long, so a late scan hears "expired", not "invalid".
EXPIRED_CODE_MEMORY = 15 * 60
MIB = 1024 * 1024
MAX_REQUEST_BODY = 4 * MIB
MAX_RESPONSE_BODY = 12 * MIB
CHUNK_BYTES = 256 * 1024
# A 4 MiB request body is base64 twice over (body_b64, then the frame's ct).
MAX_FRAME_BYTES = 10 * MIB
MAX_CLIENTS = 16
MAX_REQUESTS_PER_CLIENT = 32
# A cancelled request first sees a disconnect; after this many seconds its task is cancelled too.
CANCEL_GRACE = 3.0
BACKOFF_FIRST = 1.0
BACKOFF_MAX = 60.0
# The app sees tunnelled requests as coming to this address. Any port works:
# the session cookie's name is derived from the same scope.
INTERNAL_HOST = "127.0.0.1"
INTERNAL_PORT = int(os.environ.get("CRYOPILOT_APP_PORT") or 8790)

_CID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_RID = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


class RelayError(RuntimeError):
    """A request to the relay settings that cannot be done; ``status`` is the HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# ------------------------------------------------------------------- keys
class RelayKeys:
    """The host key pair, the host secret, and the optional relay access token, in one 0600 file."""

    def __init__(self, path: Path = KEYS_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, Any] | None = None

    def exists(self) -> bool:
        return self._data is not None or self.path.is_file()

    def _load(self) -> dict[str, Any]:
        with self._lock:
            if self._data is not None:
                return self._data
            if self.path.is_file():
                try:
                    data = json.loads(self.path.read_text(encoding="utf-8"))
                    rc.load_private(rc.b64url_decode(data["host_private"], rc.KEY_BYTES))
                    if not isinstance(data.get("host_secret"), str) or len(data["host_secret"]) < 32:
                        raise ValueError("host secret")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    # A new key would silently unpair every phone; make the user decide.
                    raise RelayError(500, f"{self.path} is damaged. Move it away to make a new key; paired iPhones then need pairing again.") from exc
                if (self.path.stat().st_mode & 0o777) != 0o600:
                    os.chmod(self.path, 0o600)
            else:
                private = rc.X25519PrivateKey.generate()
                data = {
                    "version": 1,
                    "host_private": rc.b64url_encode(private.private_bytes_raw()),
                    "host_secret": secrets.token_urlsafe(32),
                }
                _write_private(self.path, json.dumps(data, indent=2))
            self._data = data
            return data

    def _save(self, data: dict[str, Any]) -> None:
        with self._lock:
            _write_private(self.path, json.dumps(data, indent=2))
            self._data = data

    @property
    def private_key(self) -> rc.X25519PrivateKey:
        return rc.load_private(rc.b64url_decode(self._load()["host_private"], rc.KEY_BYTES))

    @property
    def public_bytes(self) -> bytes:
        return rc.public_bytes(self.private_key)

    @property
    def machine_id(self) -> str:
        return rc.machine_id(self.public_bytes)

    @property
    def host_secret(self) -> str:
        return self._load()["host_secret"]

    @property
    def access_token(self) -> str:
        return os.environ.get(ACCESS_TOKEN_ENV, "").strip() or str(self._load().get("access_token") or "")

    def set_access_token(self, token: str) -> None:
        data = dict(self._load())
        if token:
            data["access_token"] = token
        else:
            data.pop("access_token", None)
        self._save(data)


# ---------------------------------------------------------- pairing codes
class PairingCodes:
    """Single-use pairing codes. A new code replaces any earlier one."""

    def __init__(self, ttl: float = PAIRING_CODE_TTL, clock: Callable[[], float] = time.time) -> None:
        self.ttl = ttl
        self.clock = clock
        self._lock = threading.Lock()
        self._codes: dict[str, float] = {}

    def issue(self) -> tuple[str, float]:
        code = secrets.token_urlsafe(18)
        now = self.clock()
        with self._lock:
            # A code still showing stops working. Expired ones are remembered a while, to be reported as expired.
            self._codes = {old: expires for old, expires in self._codes.items() if expires <= now and now - expires < EXPIRED_CODE_MEMORY}
            self._codes[code] = now + self.ttl
        return code, now + self.ttl

    def clear(self) -> None:
        with self._lock:
            self._codes.clear()

    def consume(self, candidate: str | None) -> str:
        """Return ok (and consume the code), expired, or invalid_code."""

        if not candidate:
            return "invalid_code"
        given = candidate.encode("utf-8")
        with self._lock:
            match = None
            # Compare against every code, so the time taken does not tell which one is close.
            for code in list(self._codes):
                if hmac.compare_digest(code.encode("utf-8"), given):
                    match = code
            if match is None:
                return "invalid_code"
            if self._codes[match] <= self.clock():
                return "expired"
            del self._codes[match]
            return "ok"


# ------------------------------------------------------------ mobile scope
ALLOWED_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"}
# Phones cannot open terminals, change settings or accounts, update, or browse the server's files.
BLOCKED_PREFIXES = (
    "/api/terminals",
    "/api/settings",
    "/api/ollama",
    "/api/update",
    "/api/license",
    "/api/remote",
    "/api/auth",
    "/api/fs",
)
BLOCKED_PATHS = {"/api/setup/complete"}
BLOCKED_PATTERNS = (
    (None, re.compile(r"/api/sessions/[^/]+/workbench/snapshots(/.*)?")),
    ("DELETE", re.compile(r"/api/projects/[^/]+/files")),
    ("POST", re.compile(r"/api/projects/[^/]+/files/upload")),
)
FORWARDED_HEADERS = {"accept", "accept-language", "content-type", "last-event-id", "if-none-match", "if-modified-since", "range"}
_ENCODED_SEPARATORS = ("%2f", "%5c", "%2e", "%25", "%00")


class TunnelError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _has_control(text: str) -> bool:
    return any(ord(char) < 0x20 or ord(char) == 0x7F for char in text)


def mobile_path(method: Any, path: Any) -> tuple[str, str]:
    """The method and the decoded path a phone may call, or TunnelError (400 or 403).

    The returned path is the one dispatched, so what was checked is what runs.
    """

    if not isinstance(method, str) or method.upper() not in ALLOWED_METHODS:
        raise TunnelError(400, "Unsupported method.")
    method = method.upper()
    if not isinstance(path, str) or not path or len(path) > 2048:
        raise TunnelError(400, "Invalid path.")
    lowered = path.lower()
    if "\\" in path or "?" in path or "#" in path or _has_control(path) or any(token in lowered for token in _ENCODED_SEPARATORS):
        raise TunnelError(403, "This path is not available from the iPhone app.")
    try:
        decoded = unquote(path, errors="strict")
    except UnicodeDecodeError:
        raise TunnelError(400, "Invalid path.") from None
    if any(char in decoded for char in "%?#\\") or _has_control(decoded):
        raise TunnelError(403, "This path is not available from the iPhone app.")
    if not decoded.startswith("/api/") or decoded == "/api/":
        raise TunnelError(403, "Only the CryoPilot API is available from the iPhone app.")
    if "//" in decoded or any(segment in {".", ".."} for segment in decoded.split("/")):
        raise TunnelError(403, "This path is not available from the iPhone app.")
    decoded = decoded.rstrip("/")
    # Compare route names case-insensitively without changing actual IDs.
    route = decoded.casefold()
    if route.startswith(BLOCKED_PREFIXES) or route in BLOCKED_PATHS:
        raise TunnelError(403, "This part of CryoPilot is not available from the iPhone app.")
    for only, pattern in BLOCKED_PATTERNS:
        if (only is None or only == method) and pattern.fullmatch(route):
            raise TunnelError(403, "This part of CryoPilot is not available from the iPhone app.")
    return method, decoded


def _query_string(query: Any) -> bytes:
    if query in (None, {}):
        return b""
    if not isinstance(query, dict):
        raise TunnelError(400, "Invalid query.")
    pairs: list[tuple[str, str]] = []
    for key, value in query.items():
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, bool) or not isinstance(item, (str, int, float)):
                raise TunnelError(400, "Invalid query.")
            pairs.append((str(key), str(item)))
    return urlencode(pairs).encode("ascii")


def _request_body(body_b64: Any) -> bytes:
    if body_b64 is None:
        return b""
    if not isinstance(body_b64, str):
        raise TunnelError(400, "Invalid body.")
    if len(body_b64) > (MAX_REQUEST_BODY + 2) // 3 * 4:
        raise TunnelError(413, "The request body is larger than 4 MiB.")
    try:
        body = base64.b64decode(body_b64, validate=True)
    except (binascii.Error, ValueError):
        raise TunnelError(400, "Invalid body.") from None
    if len(body) > MAX_REQUEST_BODY:
        raise TunnelError(413, "The request body is larger than 4 MiB.")
    return body


def build_scope(method: str, path: str, query_string: bytes, client_headers: Any, body: bytes) -> dict[str, Any]:
    """An ASGI HTTP scope for a phone's request, signed in as this server."""

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": quote(path).encode("ascii"),
        "root_path": "",
        "query_string": query_string,
        "client": (INTERNAL_HOST, 0),
        "server": (INTERNAL_HOST, INTERNAL_PORT),
        "extensions": {"cryopilot.relay": {"scope": "mobile"}},
    }
    headers = [(b"host", f"{INTERNAL_HOST}:{INTERNAL_PORT}".encode("ascii"))]
    if isinstance(client_headers, dict):
        for key, value in client_headers.items():
            name = str(key).strip().lower()
            if name in FORWARDED_HEADERS and isinstance(value, str) and not _has_control(value):
                headers.append((name.encode("latin-1"), value.encode("latin-1", errors="replace")))
    if body:
        headers.append((b"content-length", str(len(body)).encode("ascii")))
    if auth.AUTH_ENABLED:
        cookie = f"{auth.cookie_name(scope)}={auth.session_value()}"
        headers.append((b"cookie", cookie.encode("latin-1")))
    scope["headers"] = headers
    return scope


class _ResponseTooLarge(Exception):
    pass


Emit = Callable[[dict[str, Any]], Awaitable[None]]


async def _emit_body(emit: Emit, rid: str, data: bytes) -> None:
    for start in range(0, len(data), CHUNK_BYTES):
        piece = data[start : start + CHUNK_BYTES]
        await emit({"op": "res_chunk", "rid": rid, "b64": base64.b64encode(piece).decode("ascii")})


async def respond_error(emit: Emit, rid: str, status: int, message: str) -> None:
    await emit({"op": "res_head", "rid": rid, "status": status, "headers": {"content-type": "application/json"}})
    await _emit_body(emit, rid, json.dumps({"error": message}).encode("utf-8"))
    await emit({"op": "res_end", "rid": rid, "error": None})


def _response_headers(raw: list[tuple[bytes, bytes]]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in raw:
        name = key.decode("latin-1").lower()
        if name == "set-cookie":
            continue
        text = value.decode("latin-1")
        headers[name] = f"{headers[name]}, {text}" if name in headers else text
    return headers


async def serve_request(
    app: Callable, message: dict[str, Any], emit: Emit, cancelled: asyncio.Event, *,
    max_response: int = MAX_RESPONSE_BODY, device_id: str | None = None,
) -> None:
    """Run one tunnelled request against the ASGI app and emit res_head, res_chunk, and res_end.

    Server-sent events are forwarded as the app writes them. Other responses
    are collected first, so one over the cap becomes a 413. ``stream`` in the
    request is accepted but does not change this. Setting ``cancelled`` makes
    the app see a disconnect.
    """

    rid = message["rid"]
    try:
        method, path = mobile_path(message.get("method"), message.get("path"))
        query_string = _query_string(message.get("query"))
        body = _request_body(message.get("body_b64"))
        scope = build_scope(method, path, query_string, message.get("headers"), body)
        # Authenticated by the handshake, independent of client headers and URL parameters.
        scope["extensions"]["cryopilot.relay"]["device_id"] = device_id
    except UnicodeEncodeError:
        await respond_error(emit, rid, 400, "Invalid request encoding.")
        return
    except TunnelError as exc:
        await respond_error(emit, rid, exc.status, exc.message)
        return

    head: dict[str, Any] | None = None
    head_sent = False
    incremental = False
    buffered: list[bytes] = []
    total = 0
    complete = False
    request_delivered = False

    async def receive() -> dict[str, Any]:
        nonlocal request_delivered
        if not request_delivered:
            request_delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await cancelled.wait()
        return {"type": "http.disconnect"}

    async def send(event: dict[str, Any]) -> None:
        nonlocal head, head_sent, incremental, total, complete
        if cancelled.is_set() or complete:
            raise OSError("The request ended.")
        if event["type"] == "http.response.start":
            headers = _response_headers(event.get("headers") or [])
            head = {"op": "res_head", "rid": rid, "status": int(event["status"]), "headers": headers}
            incremental = headers.get("content-type", "").split(";")[0].strip().lower() == "text/event-stream"
            if incremental:
                head_sent = True
                await emit(head)
            return
        if event["type"] != "http.response.body" or head is None:
            return
        chunk = bytes(event.get("body") or b"")
        total += len(chunk)
        if not incremental and total > max_response:
            raise _ResponseTooLarge()
        if incremental:
            await _emit_body(emit, rid, chunk)
        elif chunk:
            buffered.append(chunk)
        if not event.get("more_body", False):
            complete = True

    error: str | None = None
    try:
        await app(scope, receive, send)
    except _ResponseTooLarge:
        await respond_error(emit, rid, 413, "The response is larger than 12 MiB. Open it on the computer instead.")
        return
    except Exception as exc:  # the app's own error handling already ran
        if cancelled.is_set():
            error = "cancelled"
        elif not head_sent:
            log.warning("A tunnelled request failed: %s", type(exc).__name__)
            await respond_error(emit, rid, 500, "CryoPilot could not answer this request.")
            return
        else:
            error = "The response ended early."
    if cancelled.is_set():
        await emit({"op": "res_end", "rid": rid, "error": "cancelled"})
        return
    if head is None:
        await respond_error(emit, rid, 500, "CryoPilot did not answer this request.")
        return
    if not head_sent:
        await emit(head)
        await _emit_body(emit, rid, b"".join(buffered))
    elif error is None and not complete:
        error = "The response ended early."
    await emit({"op": "res_end", "rid": rid, "error": error})


# ---------------------------------------------------------- the protocol
@dataclass
class ClientSession:
    """One phone with a finished handshake."""

    cid: str
    device_id: str
    channel: rc.SecureChannel
    requests: dict[str, tuple[asyncio.Task, asyncio.Event]] = field(default_factory=dict)
    # Three full chunks take ~1.34 MiB on the wire, leaving room in the
    # relay's 2 MiB queue for small replies, SSE and control messages.
    window: asyncio.BoundedSemaphore = field(default_factory=lambda: asyncio.BoundedSemaphore(3))
    closed: bool = False


SendFrame = Callable[[dict[str, Any]], Awaitable[None]]


class RelayHost:
    """The frames of one relay connection, apart from the socket, so tests can drive it."""

    def __init__(
        self,
        *,
        app: Callable,
        keys: RelayKeys,
        store: Any,
        codes: PairingCodes,
        send_frame: SendFrame,
        clock: Callable[[], float] = time.time,
        server_name: str | None = None,
        max_response: int = MAX_RESPONSE_BODY,
    ) -> None:
        self.app = app
        self.keys = keys
        self.private_key = keys.private_key
        self.store = store
        self.codes = codes
        self._send_frame = send_frame
        self.clock = clock
        self.server_name = server_name or server_display_name()
        self.max_response = max_response
        self.sessions: dict[str, ClientSession] = {}
        self._send_lock = asyncio.Lock()

    # ------------------------------------------------------------ sending
    async def _send_plain(self, frame: dict[str, Any]) -> None:
        async with self._send_lock:
            await self._send_frame(frame)

    async def send_message(self, session: ClientSession, message: dict[str, Any]) -> None:
        # Wait for the phone outside the shared lock and only in a request task.
        reserved = message.get("ack") is True
        if reserved:
            try:
                async with asyncio.timeout(15):
                    await session.window.acquire()
            except TimeoutError:
                await self.close_session(session.cid)
                raise
        try:
            # The lock keeps sequence numbers in the order the frames leave.
            async with self._send_lock:
                if session.closed:
                    return
                frame = session.channel.seal(message)
                reserved = False  # The phone now owns this credit.
                await self._send_frame(frame)
        finally:
            if reserved:  # Cancelled while waiting to write. No ACK will arrive.
                session.window.release()

    def _frame(self, kind: str, cid: str, **fields: Any) -> dict[str, Any]:
        return {"v": rc.PROTOCOL_VERSION, "t": kind, "cid": cid, **fields}

    # ----------------------------------------------------------- sessions
    def connected_devices(self) -> set[str]:
        return {session.device_id for session in list(self.sessions.values())}

    def drop(self, cid: str) -> ClientSession | None:
        session = self.sessions.pop(cid, None)
        if session is None:
            return None
        session.closed = True
        for task, cancelled in list(session.requests.values()):
            cancelled.set()
            if task is not asyncio.current_task():
                task.cancel()
        session.requests.clear()
        return session

    async def close_session(self, cid: str) -> None:
        """End a phone's session and tell the relay to close it."""

        if self.drop(cid) is not None:
            await self._send_plain(self._frame("client_close", cid))

    async def drop_device(self, device_id: str) -> int:
        cids = [cid for cid, session in list(self.sessions.items()) if session.device_id == device_id]
        # Stop every request for this device before the first socket write.
        for cid in cids:
            self.drop(cid)
        for cid in cids:
            await self._send_plain(self._frame("client_close", cid, immediate=True))
        return len(cids)

    def close_all(self) -> None:
        for cid in list(self.sessions):
            self.drop(cid)

    # ------------------------------------------------------------- frames
    async def handle_frame(self, frame: Any) -> None:
        if not isinstance(frame, dict) or frame.get("v") != rc.PROTOCOL_VERSION:
            return
        cid = frame.get("cid")
        if not isinstance(cid, str) or not _CID.fullmatch(cid):
            return
        kind = frame.get("t")
        if kind == "client_open":
            return
        if kind == "client_close":
            self.drop(cid)
            return
        if kind == "hs_init":
            await self._handshake(cid, frame)
            return
        if kind == "data":
            await self._data(cid, frame)

    async def _handshake(self, cid: str, frame: dict[str, Any]) -> None:
        # A new handshake on a known connection replaces its session.
        self.drop(cid)
        try:
            if len(self.sessions) >= MAX_CLIENTS:
                raise rc.HandshakeError("bad_handshake", "Too many phones are connected to this computer.")
            request = rc.open_hs_init(self.private_key, frame, int(self.clock()))
            self._authorize(request, frame["cpub"])
        except rc.HandshakeError as exc:
            await self._send_plain(self._frame("hs_err", cid, code=exc.code, error=exc.message))
            return
        result = {"ok": True, "server_name": self.server_name, "version": VERSION, "scope": "mobile", "device_id": request.device_id}
        response, channel = rc.build_hs_resp(self.private_key, request, result)
        self.sessions[cid] = ClientSession(cid, request.device_id, channel)
        await self._send_plain(response)
        log.info("An iPhone connected through the relay (%s).", "paired" if request.mode == "pair" else "signed in")

    def _authorize(self, request: rc.HandshakeRequest, cpub: str) -> None:
        if request.mode == "pair":
            outcome = self.codes.consume(request.code)
            if outcome == "expired":
                raise rc.HandshakeError("expired", "This pairing code has expired. Show a new code on the computer.")
            if outcome != "ok":
                raise rc.HandshakeError("invalid_code", "This pairing code is not valid. Show a new code on the computer.")
            self.store.upsert_paired_device(request.device_id, cpub, request.device_name)
            return
        device = self.store.get_paired_device(request.device_id)
        if device is None or not hmac.compare_digest(str(device["public_key"]).encode(), cpub.encode()):
            raise rc.HandshakeError("unpaired", "This iPhone is not paired with this computer.")
        if device["revoked_at"]:
            raise rc.HandshakeError("revoked", "This iPhone's access was removed on the computer. Pair it again.")
        self.store.touch_paired_device(request.device_id)

    async def _data(self, cid: str, frame: dict[str, Any]) -> None:
        session = self.sessions.get(cid)
        if session is None:
            await self._send_plain(self._frame("client_close", cid))
            return
        try:
            message = session.channel.open(frame)
        except rc.RelayCryptoError:
            # A replayed, reordered, or altered frame ends the session.
            await self.close_session(cid)
            return
        op = message.get("op")
        if op == "ping":
            await self.send_message(session, {"op": "pong"})
        elif op == "ack":
            try:
                session.window.release()
            except ValueError:  # no outstanding chunk
                await self.close_session(cid)
        elif op == "req":
            await self._start_request(session, message)
        elif op == "cancel":
            self._cancel_request(session, message.get("rid"))

    async def _start_request(self, session: ClientSession, message: dict[str, Any]) -> None:
        rid = message.get("rid")
        if not isinstance(rid, str) or not _RID.fullmatch(rid):
            return
        if rid in session.requests:
            await self.send_message(session, {"op": "res_end", "rid": rid, "error": "This request ID is already in use."})
            return

        async def emit(inner: dict[str, Any]) -> None:
            # Opt-in for v1 compatibility. Small replies and SSE stay responsive.
            if message.get("ack") is True and inner["op"] == "res_chunk" and len(inner["b64"]) > 16 * 1024:
                inner["ack"] = True
            await self.send_message(session, inner)

        if len(session.requests) >= MAX_REQUESTS_PER_CLIENT:
            await respond_error(emit, rid, 429, "Too many requests at once.")
            return
        cancelled = asyncio.Event()
        task = asyncio.get_running_loop().create_task(self._run_request(session, rid, message, emit, cancelled))
        session.requests[rid] = (task, cancelled)

    async def _run_request(self, session: ClientSession, rid: str, message: dict[str, Any], emit: Emit, cancelled: asyncio.Event) -> None:
        try:
            await serve_request(self.app, message, emit, cancelled, max_response=self.max_response, device_id=session.device_id)
        except asyncio.CancelledError:
            # Cancelled after the grace period. A dropped session needs no answer.
            if not session.closed:
                try:
                    await emit({"op": "res_end", "rid": rid, "error": "cancelled"})
                except Exception:
                    pass
        except Exception as exc:
            if not session.closed:
                log.warning("A tunnelled request could not be answered: %s", type(exc).__name__)
        finally:
            current = session.requests.get(rid)
            if current is not None and current[0] is asyncio.current_task():
                session.requests.pop(rid, None)

    def _cancel_request(self, session: ClientSession, rid: Any) -> None:
        entry = session.requests.get(rid) if isinstance(rid, str) else None
        if entry is None:
            return
        task, cancelled = entry
        if not cancelled.is_set():
            cancelled.set()
            timer = asyncio.get_running_loop().call_later(CANCEL_GRACE, task.cancel)
            task.add_done_callback(lambda _: timer.cancel())


# ---------------------------------------------------------------- helpers
def server_display_name() -> str:
    return socket.gethostname().split(".")[0] or "CryoPilot"


def validate_relay_url(value: Any) -> str:
    """A relay address: wss://, or ws:// on this computer for development."""

    text = str(value or "").strip()
    try:
        if any(char.isspace() or char in "\\?#" for char in text) or _has_control(text):
            raise ValueError
        parts = urlsplit(text)
        # urlsplit tolerates trailing text after a bracketed IPv6 address.
        authority = re.fullmatch(r"(\[[^\]]+\]|[^:@%\[\]]+)(?::[0-9]+)?", parts.netloc)
        if authority is None or parts.port == 0:
            raise ValueError
    except ValueError:
        raise RelayError(422, "Enter the relay address, such as wss://relay.cryopilot.org.") from None
    if parts.scheme not in ("ws", "wss") or not parts.hostname or "@" in parts.netloc or parts.query or parts.fragment:
        raise RelayError(422, "Enter the relay address, such as wss://relay.cryopilot.org.")
    if parts.scheme == "ws" and authority[1].lower() not in LOOPBACK_HOSTS:
        raise RelayError(422, "The relay address must start with wss://. Only a relay on this computer may use ws://.")
    return text.rstrip("/")


def pairing_uri(relay_url: str, machine_id: str, host_pub: bytes, code: str, server_name: str, *, token_required: bool = False) -> str:
    return (
        "cryopilot://pair?v=1"
        f"&relay={quote(relay_url, safe='')}"
        f"&m={machine_id}"
        f"&pub={rc.b64url_encode(host_pub)}"
        f"&code={quote(code, safe='')}"
        f"&name={quote(server_name, safe='')}"
        + ("&token_required=1" if token_required else "")
    )


class _RelayConnection(connect):
    # A redirect would resend our custom host and access-token headers.
    def process_redirect(self, exc: Exception) -> Exception:
        return exc


# WebSocket debug traces include HTTP upgrade headers and frame contents.
_socket_log = logging.Logger("cryopilot.relay.websocket", level=logging.WARNING)
_socket_log.addHandler(logging.NullHandler())


def _connect(url: str, headers: dict[str, str]):
    context = None
    if urlsplit(url).scheme == "wss":
        # Packaged OpenSSL may look for certificates in the build distro's paths.
        # Add the bundled roots while keeping local CAs for self-hosted relays.
        context = ssl.create_default_context()
        context.load_verify_locations(cafile=certifi.where())
    return _RelayConnection(
        url,
        ssl=context,
        additional_headers=headers,
        user_agent_header=f"CryoPilot/{VERSION}",
        logger=_socket_log,
        compression=None,
        max_size=MAX_FRAME_BYTES,
        open_timeout=15,
        ping_interval=20,
        ping_timeout=20,
        close_timeout=5,
    )


def _connection_error(exc: BaseException) -> str:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return "The relay refused this computer's credentials."
    if status:
        return f"The relay answered with HTTP {status}."
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "The relay did not answer in time."
    if isinstance(exc, ssl.SSLCertVerificationError):
        return "Cannot verify the relay's TLS certificate."
    if isinstance(exc, OSError):
        return "Cannot reach the relay. Check the address and this computer's internet connection."
    return "The connection to the relay was lost."


async def _cancel_pending() -> None:
    """Cancel the requests still running when the connection ended, and wait for them."""

    pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


# ----------------------------------------------------------- the manager
class RelayManager:
    """Settings, pairing, and the outbound connection, which runs on its own thread and event loop."""

    def __init__(self, store: Any, *, keys: RelayKeys | None = None, connect: Callable = _connect, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.keys = keys or RelayKeys()
        self.codes = PairingCodes(clock=clock)
        self.clock = clock
        self._connect = connect
        self._app: Callable | None = None
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._host: RelayHost | None = None
        self.state = "disabled"
        self.error: str | None = None

    # ------------------------------------------------------------ settings
    def settings(self) -> dict[str, Any]:
        saved = self.store.get_setting(SETTING_KEY, {}) or {}
        return {"enabled": bool(saved.get("enabled")), "relay_url": saved.get("relay_url") or DEFAULT_RELAY_URL}

    def attach(self, app: Callable) -> None:
        self._app = app

    def status(self) -> dict[str, Any]:
        settings = self.settings()
        host = self._host
        connected = host.connected_devices() if host else set()
        devices = [
            {**device, "connected": device["device_id"] in connected}
            for device in self.store.list_paired_devices()
        ]
        return {
            **settings,
            "state": self.state if settings["enabled"] else "disabled",
            "error": self.error if settings["enabled"] else None,
            "machine_id": self.keys.machine_id if self.keys.exists() else None,
            "connected_clients": len(host.sessions) if host else 0,
            "access_token_set": bool(os.environ.get(ACCESS_TOKEN_ENV, "").strip() or (self.keys.exists() and self.keys.access_token)),
            "devices": devices,
        }

    def configure(self, body: dict[str, Any]) -> dict[str, Any]:
        saved = self.settings()
        updated = dict(saved)
        if "relay_url" in body:
            updated["relay_url"] = validate_relay_url(body["relay_url"]) if body["relay_url"] else DEFAULT_RELAY_URL
        if "enabled" in body:
            if not isinstance(body["enabled"], bool):
                raise RelayError(422, "enabled must be true or false.")
            updated["enabled"] = body["enabled"]
        if "access_token" in body:
            token = body["access_token"]
            if token is not None and not isinstance(token, str):
                raise RelayError(422, "The access token must be text.")
            token = (token or "").strip()
            if _has_control(token) or not token.isascii():
                raise RelayError(422, "The access token must contain only printable ASCII characters.")
            self.keys.set_access_token(token)
        self.store.set_setting(SETTING_KEY, updated)
        if updated["enabled"]:
            self.keys.machine_id  # noqa: B018 - make the key before the first pairing
        if updated != saved or "access_token" in body:
            self.codes.clear()
            self.restart()
        return self.status()

    # ------------------------------------------------------------- pairing
    def pair(self) -> dict[str, Any]:
        settings = self.settings()
        if not settings["enabled"]:
            raise RelayError(409, "Turn on iPhone access before pairing a phone.")
        code, expires_at = self.codes.issue()
        name = server_display_name()
        return {
            "code": code,
            "expires_at": int(expires_at),
            "expires_in": PAIRING_CODE_TTL,
            "uri": pairing_uri(settings["relay_url"], self.keys.machine_id, self.keys.public_bytes, code, name,
                               token_required=bool(self.keys.access_token)),
            "machine_id": self.keys.machine_id,
            "relay_url": settings["relay_url"],
            "server_name": name,
        }

    def revoke(self, device_id: str) -> bool:
        """Revoke a phone and end its open sessions. False when it was never paired."""

        if self.store.get_paired_device(device_id) is None:
            return False
        self.store.revoke_paired_device(device_id)
        self._call(lambda host: host.drop_device(device_id))
        return True

    def _call(self, make: Callable[[RelayHost], Awaitable[Any]], timeout: float = 5.0) -> Any:
        loop, host = self._loop, self._host
        if loop is None or host is None or not loop.is_running():
            return None
        future = asyncio.run_coroutine_threadsafe(make(host), loop)
        try:
            return future.result(timeout)
        except Exception as exc:
            log.warning("The relay connection did not take the change: %s", type(exc).__name__)
            return None

    # ---------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Connect when iPhone access is on. Safe to call again."""

        with self._lock:
            if not self.settings()["enabled"] or self._app is None:
                self.state = "disabled"
                return
            if self._thread is not None and self._thread.is_alive():
                return
            ready = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(ready,), name="cryopilot-relay", daemon=True)
            self._thread.start()
            ready.wait(5)

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            thread, loop, task = self._thread, self._loop, self._task
            if thread is None:
                return
            if loop is not None and task is not None and not loop.is_closed():
                loop.call_soon_threadsafe(task.cancel)
            self._thread = None
            self._loop = None
            self._task = None
            self._host = None
            self.state = "disabled"
            self.error = None
        # Outside the lock: the thread takes it on its way out.
        thread.join(timeout)
        if thread.is_alive():
            log.warning("The old relay connection is still closing.")

    def restart(self) -> None:
        self.stop()
        self.start()

    def _run(self, ready: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        task = loop.create_task(self._main())
        self._task = task
        try:
            loop.call_soon(ready.set)
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass
        finally:
            # An old thread that outlived stop() must not clear what a newer thread set.
            with self._lock:
                if self._loop is loop:
                    self._loop = None
                    self._task = None
                    self._host = None
            try:
                loop.run_until_complete(_cancel_pending())
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()

    async def _main(self) -> None:
        delay = BACKOFF_FIRST
        while True:
            self.state = "connecting"
            try:
                settings = self.settings()
                url = f"{validate_relay_url(settings['relay_url'])}/v1/host/{self.keys.machine_id}"
                headers = {"X-CryoPilot-Host-Secret": self.keys.host_secret}
                if self.keys.access_token:
                    headers["X-Relay-Access-Token"] = self.keys.access_token
                async with self._connect(url, headers) as websocket:
                    self.state = "connected"
                    self.error = None
                    delay = BACKOFF_FIRST
                    log.info("Connected to the CryoPilot relay.")
                    await self._serve(websocket)
                self.error = "The relay closed the connection."
            except asyncio.CancelledError:
                raise
            except RelayError as exc:
                self.error = exc.message
            except Exception as exc:
                self.error = _connection_error(exc)
            log.info("Relay connection ended: %s Retrying in %.0f s.", self.error, delay)
            self.state = "retrying"
            await asyncio.sleep(delay * random.uniform(0.8, 1.2))
            delay = min(delay * 2, BACKOFF_MAX)

    async def _serve(self, websocket: Any) -> None:
        async def send_frame(frame: dict[str, Any]) -> None:
            await websocket.send(json.dumps(frame, separators=(",", ":")))

        host = RelayHost(app=self._app, keys=self.keys, store=self.store, codes=self.codes, send_frame=send_frame, clock=self.clock)
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._loop is not loop:
                return  # stop() already let this thread go
            self._host = host
        try:
            async for raw in websocket:
                if not isinstance(raw, str):
                    continue
                try:
                    frame = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                await host.handle_frame(frame)
        finally:
            with self._lock:
                if self._host is host:
                    self._host = None
            host.close_all()
