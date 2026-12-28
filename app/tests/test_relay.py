"""Tests for iPhone access through the relay: the handshake, data frames, the mobile scope, and the tunnel.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_relay.py -q

Cross-language test vector (CryoPilot Relay Protocol v1). Swift's RelayCrypto
must produce the same bytes from the same inputs.

Inputs
    H_priv  = 01 * 32          C_priv = 02 * 32        Ce_priv = 03 * 32       He_priv = 04 * 32
    client_nonce = 11 * 16     host_nonce = 22 * 16    cid = "0123456789abcdef"
    hs_init plaintext (UTF-8, exactly these bytes):
        {"mode":"pair","code":"pair-test-code","device_name":"Test iPhone","timestamp":1766700000}
    hs_resp plaintext (UTF-8, exactly these bytes):
        {"ok":true,"server_name":"zebra","version":"0.6.8","scope":"mobile","device_id":"cfa570c653bd212b10a9cb551fd7a1b4"}

Outputs
    machine_id = 1a92f23852dc908d97316a3b13578281
    device_id  = cfa570c653bd212b10a9cb551fd7a1b4
    H_pub  = a4e09292b651c278b9772c569f5fa9bb13d906b46ab68c9df9dc2b4409f8a209  pOCSkrZRwni5dyxWn1-puxPZBrRqtoyd-dwrRAn4ogk
    C_pub  = ce8d3ad1ccb633ec7b70c17814a5c76ecd029685050d344745ba05870e587d59  zo060cy2M-x7cMF4FKXHbs0CloUFDTRHRboFhw5YfVk
    Ce_pub = 5dfedd3b6bd47f6fa28ee15d969d5bb0ea53774d488bdaf9df1c6e0124b3ef22  Xf7dO2vUf2-ijuFdlp1bsOpTd01Ii9r53xxuASSz7yI
    He_pub = ac01b2209e86354fb853237b5de0f4fab13c7fcbf433a61c019369617fecf10b  rAGyIJ6GNU-4UyN7XeD0-rE8f8v0M6YcAZNpYX_s8Qs
    k_init = 7f169ffafa64aaa6809ca520fdc9b285257725686caae252aee2bd3ca43fb78a
    k_c2h  = b4e16adf740d6841d4d9f29af7878eef2dd00845b7181335dd115c60f126b40a
    k_h2c  = ce61f4aaa97e01e119e659220c41e102ef9943958fb81b0e887581655141770a
    hs_init ct = fZMNcDQY0zo_qnXxmqloj3NIEZ86ALV9xavU9Kb06C6fQwFO3_SPYYe3YgTBQEi1VlWc3fDC8-k0ZTiIlJerTuGgYYnMQFdVbVzN1c8bDUMec94K6Mayd6oE7mNLyIR9TKf9pR4zVkCNVA
    hs_resp ct = aNNefjaDpy3Iu07ch-HP_guR2RXTegf_GTWzLiTjRGUfs8JQvAVzI-o-qIqgYncnoHKxKicE0a3sXlZ8cDnswasY3Z06MbkXsZYMExBVHQmTiBK5HJU9WUsfQZcURN7bM_tOmqMDdgO8y7R83jx78UUs65mKvurePEwE9AGq30Khn38
    first c2h data frame, plaintext {"op":"ping"}, seq 1:
        ct = qzkxN5vHa7nWumTsxG_fY6b1iCEpv9nDoMSALUg
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import ssl
import stat
import sys
import threading
import time
from pathlib import Path

import certifi
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.server import config  # noqa: E402

if config.APP_HOME == Path("~/.cryopilot/app").expanduser():
    pytest.skip("the app home is the user's real one; run with CRYOPILOT_APP_HOME set", allow_module_level=True)

from cryptography.hazmat.primitives import hashes  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305  # noqa: E402
from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.server import auth, relay, relay_crypto as rc, routes_relay  # noqa: E402
from app.server.main import app  # noqa: E402
from app.server.state import bus, store as app_store  # noqa: E402
from app.server.store import AppStore  # noqa: E402

HEADERS = {"Authorization": f"Bearer {auth.TOKEN}"}


@pytest.fixture(autouse=True)
def auth_state(monkeypatch):
    monkeypatch.setattr(auth, "AUTH_ENABLED", True)
    monkeypatch.setattr(auth, "_paused_until", 0.0)


# ------------------------------------------------------------ test vector
VECTOR = {
    "machine_id": "1a92f23852dc908d97316a3b13578281",
    "device_id": "cfa570c653bd212b10a9cb551fd7a1b4",
    "H_pub": "pOCSkrZRwni5dyxWn1-puxPZBrRqtoyd-dwrRAn4ogk",
    "C_pub": "zo060cy2M-x7cMF4FKXHbs0CloUFDTRHRboFhw5YfVk",
    "Ce_pub": "Xf7dO2vUf2-ijuFdlp1bsOpTd01Ii9r53xxuASSz7yI",
    "He_pub": "rAGyIJ6GNU-4UyN7XeD0-rE8f8v0M6YcAZNpYX_s8Qs",
    "k_init": "7f169ffafa64aaa6809ca520fdc9b285257725686caae252aee2bd3ca43fb78a",
    "k_c2h": "b4e16adf740d6841d4d9f29af7878eef2dd00845b7181335dd115c60f126b40a",
    "k_h2c": "ce61f4aaa97e01e119e659220c41e102ef9943958fb81b0e887581655141770a",
    "hs_init_ct": "fZMNcDQY0zo_qnXxmqloj3NIEZ86ALV9xavU9Kb06C6fQwFO3_SPYYe3YgTBQEi1VlWc3fDC8-k0ZTiIlJerTuGgYYnMQFdVbVzN1c8bDUMec94K6Mayd6oE7mNLyIR9TKf9pR4zVkCNVA",
    "hs_resp_ct": "aNNefjaDpy3Iu07ch-HP_guR2RXTegf_GTWzLiTjRGUfs8JQvAVzI-o-qIqgYncnoHKxKicE0a3sXlZ8cDnswasY3Z06MbkXsZYMExBVHQmTiBK5HJU9WUsfQZcURN7bM_tOmqMDdgO8y7R83jx78UUs65mKvurePEwE9AGq30Khn38",
    "ping_ct": "qzkxN5vHa7nWumTsxG_fY6b1iCEpv9nDoMSALUg",
}
HS_INIT_PLAINTEXT = b'{"mode":"pair","code":"pair-test-code","device_name":"Test iPhone","timestamp":1766700000}'
HS_RESP_PLAINTEXT = b'{"ok":true,"server_name":"zebra","version":"0.6.8","scope":"mobile","device_id":"cfa570c653bd212b10a9cb551fd7a1b4"}'


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _hkdf(ikm: bytes, salt: bytes, info: str, length: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info.encode()).derive(ikm)


def test_deterministic_vector_from_primitives_and_module():
    h, c, ce, he = (X25519PrivateKey.from_private_bytes(bytes([n] * 32)) for n in (1, 2, 3, 4))
    client_nonce, host_nonce, cid = bytes([0x11] * 16), bytes([0x22] * 16), "0123456789abcdef"
    h_pub, c_pub, ce_pub, he_pub = (key.public_key().public_bytes_raw() for key in (h, c, ce, he))

    # Written out from the protocol text, without relay_crypto.
    mid = hashlib.sha256(h_pub).digest()[:16].hex()
    did = hashlib.sha256(c_pub).digest()[:16].hex()
    ss = c.exchange(X25519PublicKey.from_public_bytes(h_pub))
    es = ce.exchange(X25519PublicKey.from_public_bytes(h_pub))
    assert ss == h.exchange(X25519PublicKey.from_public_bytes(c_pub))
    assert es == h.exchange(X25519PublicKey.from_public_bytes(ce_pub))
    k_init = _hkdf(es + ss, client_nonce, f"cryopilot-hs-init-v1|{mid}|{did}|{_b64u(h_pub)}|{_b64u(c_pub)}|{_b64u(ce_pub)}", 32)
    ee = he.exchange(X25519PublicKey.from_public_bytes(ce_pub))
    assert ee == ce.exchange(X25519PublicKey.from_public_bytes(he_pub))
    km = _hkdf(ee + es + ss, client_nonce + host_nonce, f"cryopilot-session-v1|{mid}|{did}|{_b64u(ce_pub)}|{_b64u(he_pub)}", 64)
    hs_init_ct = ChaCha20Poly1305(k_init).encrypt(b"\0" * 12, HS_INIT_PLAINTEXT, f"cryopilot-hs-init-v1|{mid}|{did}|{_b64u(ce_pub)}".encode())
    hs_resp_ct = ChaCha20Poly1305(km[32:]).encrypt(b"\0" * 4 + (0).to_bytes(8, "big"), HS_RESP_PLAINTEXT, f"cryopilot-data-v1|{cid}|h2c|0".encode())
    ping_ct = ChaCha20Poly1305(km[:32]).encrypt(b"\0" * 4 + (1).to_bytes(8, "big"), b'{"op":"ping"}', f"cryopilot-data-v1|{cid}|c2h|1".encode())

    assert mid == VECTOR["machine_id"] and did == VECTOR["device_id"]
    assert [_b64u(key) for key in (h_pub, c_pub, ce_pub, he_pub)] == [VECTOR[name] for name in ("H_pub", "C_pub", "Ce_pub", "He_pub")]
    assert k_init.hex() == VECTOR["k_init"]
    assert km[:32].hex() == VECTOR["k_c2h"] and km[32:].hex() == VECTOR["k_h2c"]
    assert _b64u(hs_init_ct) == VECTOR["hs_init_ct"]
    assert _b64u(hs_resp_ct) == VECTOR["hs_resp_ct"]
    assert _b64u(ping_ct) == VECTOR["ping_ct"]

    # relay_crypto, both sides, agrees.
    client = rc.ClientHandshake(cid, h_pub, c, ce, client_nonce)
    assert client.machine_id == mid and client.device_id == did and client.init_key() == k_init
    init = client.hs_init(json.loads(HS_INIT_PLAINTEXT))
    assert init["ct"] == VECTOR["hs_init_ct"]
    request = rc.open_hs_init(h, init, 1766700000)
    assert request.mode == "pair" and request.code == "pair-test-code" and request.device_name == "Test iPhone"
    response, host_channel = rc.build_hs_resp(h, request, json.loads(HS_RESP_PLAINTEXT), host_eph_private=he, host_nonce=host_nonce)
    assert response["ct"] == VECTOR["hs_resp_ct"]
    assert response["hepub"] == VECTOR["He_pub"] and response["hn"] == _b64u(host_nonce)
    assert client.session_keys(response) == (km[:32], km[32:])
    result, client_channel = client.open_hs_resp(response)
    assert result["device_id"] == did
    ping = client_channel.seal({"op": "ping"})
    assert ping == {"v": 1, "t": "data", "cid": cid, "seq": 1, "ct": VECTOR["ping_ct"]}
    assert host_channel.open(ping) == {"op": "ping"}


def test_nonce_and_strict_base64url():
    assert rc.nonce_for(1) == bytes(11) + b"\x01"
    assert rc.nonce_for(2**64 - 1) == bytes(4) + b"\xff" * 8
    for bad in (-1, 2**64, True):
        with pytest.raises(rc.RelayCryptoError):
            rc.nonce_for(bad)
    assert rc.b64url_decode("AQ") == b"\x01"
    for bad in ("AQ==", "A+/Q", "A", "AR", "a b", 5, None):
        with pytest.raises(rc.RelayCryptoError):
            rc.b64url_decode(bad)
    with pytest.raises(rc.RelayCryptoError):
        rc.b64url_decode("AQ", length=2)


def _channels(cid: str = "abc") -> tuple[rc.SecureChannel, rc.SecureChannel]:
    k1, k2 = os.urandom(32), os.urandom(32)
    return rc.SecureChannel.for_client(cid, k1, k2), rc.SecureChannel.for_host(cid, k1, k2)


def test_data_frames_reject_replay_gaps_and_tampering():
    client, host = _channels()
    first, second, third = (client.seal({"n": n}) for n in (1, 2, 3))
    assert host.open(first) == {"n": 1}
    with pytest.raises(rc.RelayCryptoError):
        host.open(first)  # replay
    with pytest.raises(rc.RelayCryptoError):
        host.open(third)  # gap
    tampered = dict(second, ct=second["ct"][:-2] + ("AA" if second["ct"][-2:] != "AA" else "BA"))
    with pytest.raises(rc.RelayCryptoError):
        host.open(tampered)
    assert host.open(second) == {"n": 2}  # a rejected frame does not advance the sequence
    with pytest.raises(rc.RelayCryptoError):
        host.open(dict(third, seq=True))
    with pytest.raises(rc.RelayCryptoError):
        host.open(dict(third, cid="other"))
    # A frame sealed for the other direction does not open here.
    reply = host.seal({"ok": 1})
    with pytest.raises(rc.RelayCryptoError):
        _channels()[1].open(reply)
    assert client.open(reply) == {"ok": 1}
    client.send_seq = rc.MAX_SEQ
    with pytest.raises(rc.RelayCryptoError):
        client.seal({"n": 4})


# ---------------------------------------------------------------- harness
def echo_app_factory(calls: list):
    async def echo_app(scope, receive, send):
        message = await receive()
        calls.append({"scope": scope, "body": message.get("body", b"")})
        payload = json.dumps({"path": scope["path"], "method": scope["method"], "query": scope["query_string"].decode()}).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json"), (b"set-cookie", b"x=1")]})
        await send({"type": "http.response.body", "body": payload})

    return echo_app


class Harness:
    def __init__(self, tmp_path: Path, app=None, max_response: int = relay.MAX_RESPONSE_BODY) -> None:
        self.now = 1766700000.0
        self.calls: list = []
        self.store = AppStore(tmp_path / "relay-test.sqlite3")
        self.keys = relay.RelayKeys(tmp_path / "relay_keys.json")
        self.codes = relay.PairingCodes(clock=lambda: self.now)
        self.frames: asyncio.Queue = asyncio.Queue()
        self.host = relay.RelayHost(
            app=app or echo_app_factory(self.calls), keys=self.keys, store=self.store, codes=self.codes,
            send_frame=self.frames.put, clock=lambda: self.now, server_name="zebra", max_response=max_response,
        )

    def client(self, cid: str = "c1", private: X25519PrivateKey | None = None) -> rc.ClientHandshake:
        return rc.ClientHandshake(cid, self.keys.public_bytes, private or X25519PrivateKey.generate(), X25519PrivateKey.generate(), os.urandom(16))

    async def handshake(self, client: rc.ClientHandshake, mode: str, code: str | None = None, **extra) -> dict:
        payload = {"mode": mode, "device_name": "Lab iPhone", "timestamp": int(self.now), **extra}
        if code is not None:
            payload["code"] = code
        await self.host.handle_frame(client.hs_init(payload))
        return await self.next_frame()

    async def next_frame(self, timeout: float = 5.0) -> dict:
        return await asyncio.wait_for(self.frames.get(), timeout)

    async def paired(self, cid: str = "c1") -> tuple[rc.ClientHandshake, rc.SecureChannel]:
        client = self.client(cid)
        code, _ = self.codes.issue()
        frame = await self.handshake(client, "pair", code)
        assert frame["t"] == "hs_resp", frame
        result, channel = client.open_hs_resp(frame)
        assert result == {"ok": True, "server_name": "zebra", "version": relay.VERSION, "scope": "mobile", "device_id": client.device_id}
        return client, channel

    async def request(self, channel: rc.SecureChannel, rid: str = "r1", method: str = "GET", path: str = "/api/projects", **extra):
        await self.host.handle_frame(channel.seal({"op": "req", "rid": rid, "method": method, "path": path, **extra}))
        head, body = None, b""
        while True:
            message = channel.open(await self.next_frame())
            assert message["rid"] == rid
            if message["op"] == "res_head":
                head = message
            elif message["op"] == "res_chunk":
                body += base64.b64decode(message["b64"])
            elif message["op"] == "res_end":
                return head, body, message


def run(coroutine):
    return asyncio.run(coroutine)


# --------------------------------------------------------------- handshake
def test_pairing_stores_the_device_and_uses_the_code_up(tmp_path):
    async def scenario():
        h = Harness(tmp_path)
        client = h.client()
        code, _ = h.codes.issue()
        frame = await h.handshake(client, "pair", code)
        assert frame["t"] == "hs_resp" and frame["cid"] == "c1"
        client.open_hs_resp(frame)
        device = h.store.get_paired_device(client.device_id)
        assert device["public_key"] == rc.b64url_encode(rc.public_bytes(client.client_private))
        assert device["name"] == "Lab iPhone" and device["scope"] == "mobile" and device["revoked_at"] is None
        again = await h.handshake(h.client("c2"), "pair", code)
        assert again == {"v": 1, "t": "hs_err", "cid": "c2", "code": "invalid_code", "error": again["error"]}

    run(scenario())


@pytest.mark.parametrize(
    "case, expected",
    [("wrong code", "invalid_code"), ("no code", "invalid_code"), ("expired", "expired"), ("replaced", "invalid_code"), ("clock", "clock_skew")],
)
def test_pairing_errors(tmp_path, case, expected):
    async def scenario():
        h = Harness(tmp_path)
        code, _ = h.codes.issue()
        extra = {}
        if case == "wrong code":
            code = code[:-1] + ("A" if code[-1] != "A" else "B")
        elif case == "no code":
            code = None
        elif case == "expired":
            h.now += relay.PAIRING_CODE_TTL + 1
        elif case == "replaced":
            h.codes.issue()
        elif case == "clock":
            extra = {"timestamp": int(h.now) - 301}
        frame = await h.handshake(h.client(), "pair", code, **extra)
        assert frame["t"] == "hs_err" and frame["code"] == expected
        assert h.store.list_paired_devices(include_revoked=True) == []

    run(scenario())


def test_auth_revoked_unpaired_and_repairing(tmp_path):
    async def scenario():
        h = Harness(tmp_path)
        client, _ = await h.paired()
        before = h.store.get_paired_device(client.device_id)["last_seen_at"]
        time.sleep(0.01)
        again = h.client("c2", client.client_private)
        frame = await h.handshake(again, "auth")
        assert frame["t"] == "hs_resp"
        again.open_hs_resp(frame)
        assert h.store.get_paired_device(client.device_id)["last_seen_at"] > before

        stranger = await h.handshake(h.client("c3"), "auth")
        assert stranger["code"] == "unpaired"

        h.store.revoke_paired_device(client.device_id)
        revoked = await h.handshake(h.client("c4", client.client_private), "auth")
        assert revoked["code"] == "revoked"

        # A valid code pairs the same phone again and lifts the revocation.
        code, _ = h.codes.issue()
        repaired = await h.handshake(h.client("c5", client.client_private), "pair", code)
        assert repaired["t"] == "hs_resp"
        assert h.store.get_paired_device(client.device_id)["revoked_at"] is None

    run(scenario())


def test_malformed_and_tampered_handshakes(tmp_path):
    async def scenario():
        h = Harness(tmp_path)
        code, _ = h.codes.issue()
        good = h.client().hs_init({"mode": "pair", "code": code, "device_name": "x", "timestamp": int(h.now)})
        variants = [
            dict(good, ct=good["ct"][:-2] + ("AA" if good["ct"][-2:] != "AA" else "BA")),
            dict(good, did="0" * 32),
            dict(good, cpub=rc.b64url_encode(bytes(32)), did=rc.device_id(bytes(32))),  # low-order point
            dict(good, cn=good["cn"] + "="),
            {key: value for key, value in good.items() if key != "cepub"},
        ]
        for index, frame in enumerate(variants):
            await h.host.handle_frame(dict(frame, cid=f"bad{index}"))
            reply = await h.next_frame()
            assert reply["t"] == "hs_err" and reply["code"] == "bad_handshake", index
        # None of them used the code up.
        await h.host.handle_frame(good)
        assert (await h.next_frame())["t"] == "hs_resp"

        bad_json = h.client("j")
        payload = {"mode": "pair", "device_name": "x", "timestamp": True}
        await h.host.handle_frame(bad_json.hs_init(payload))
        assert (await h.next_frame())["code"] == "bad_handshake"

    run(scenario())


def test_replayed_or_skipped_data_frame_closes_the_session(tmp_path):
    async def scenario():
        h = Harness(tmp_path)
        _, channel = await h.paired()
        ping = channel.seal({"op": "ping"})
        await h.host.handle_frame(ping)
        assert channel.open(await h.next_frame()) == {"op": "pong"}
        await h.host.handle_frame(ping)  # replay
        assert await h.next_frame() == {"v": 1, "t": "client_close", "cid": "c1"}
        assert "c1" not in h.host.sessions

        _, channel = await h.paired("c2")
        channel.seal({"op": "ping"})  # never sent
        await h.host.handle_frame(channel.seal({"op": "ping"}))
        assert await h.next_frame() == {"v": 1, "t": "client_close", "cid": "c2"}

        # Data for an unknown connection is answered with a close.
        await h.host.handle_frame({"v": 1, "t": "data", "cid": "nobody", "seq": 1, "ct": "AAAA"})
        assert (await h.next_frame())["t"] == "client_close"

    run(scenario())


# ------------------------------------------------------------ mobile scope
@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/api/terminals"),
        ("POST", "/api/terminals/abc"),
        ("GET", "/api/settings"),
        ("PUT", "/api/settings"),
        ("GET", "/api/ollama/metrics/x"),
        ("POST", "/api/update/install"),
        ("GET", "/api/license"),
        ("POST", "/api/setup/complete"),
        ("POST", "/api/setup/complete/"),
        ("GET", "/api/remote/status"),
        ("POST", "/api/auth/login"),
        ("POST", "/api/sessions/s1/workbench/snapshots/r1"),
        ("DELETE", "/api/projects/p1/files"),
        ("POST", "/api/projects/p1/files/upload"),
        ("GET", "/api/fs/list"),
        ("GET", "/"),
        ("GET", "/index.html"),
        ("GET", "/API/projects"),
        # Ways around the prefix checks.
        ("GET", "/api/projects/../settings"),
        ("GET", "/api/projects/%2e%2e/settings"),
        ("GET", "/api/projects/%2E%2E/settings"),
        ("GET", "/api/%73ettings"),
        ("GET", "/api/x%2f..%2fsettings"),
        ("GET", "/api/x%2Fsettings"),
        ("GET", "/api/x%5csettings"),
        ("GET", "/api/x\\settings"),
        ("GET", "/api//settings"),
        ("GET", "//api/settings"),
        ("GET", "/api/%252e%252e/settings"),
        ("GET", "/api/./settings"),
        ("GET", "/api/projects\x00"),
        ("GET", "/api/projects?x=1"),
        ("DELETE", "/api/projects/p1/files/"),
        ("POST", "/api/sessions/s1/workbench/snapshots"),
        ("GET", "/static/../api/projects"),
    ],
)
def test_mobile_scope_blocks(method, path):
    with pytest.raises(relay.TunnelError) as error:
        relay.mobile_path(method, path)
    assert error.value.status in (400, 403)


@pytest.mark.parametrize(
    "method, path, expected",
    [
        ("get", "/api/projects", "/api/projects"),
        ("GET", "/api/projects/p1/", "/api/projects/p1"),
        ("GET", "/api/sessions/s1/events", "/api/sessions/s1/events"),
        ("POST", "/api/sessions/s1/messages", "/api/sessions/s1/messages"),
        ("GET", "/api/projects/p1/files", "/api/projects/p1/files"),
        ("GET", "/api/sessions/s1/workbench", "/api/sessions/s1/workbench"),
        ("GET", "/api/setup", "/api/setup"),
        ("GET", "/api/projects/My%20Project", "/api/projects/My Project"),
    ],
)
def test_mobile_scope_allows(method, path, expected):
    assert relay.mobile_path(method, path) == (method.upper(), expected)


def test_mobile_scope_rejects_unknown_methods():
    for method in ("TRACE", "CONNECT", "OPTIONS", None, 1):
        with pytest.raises(relay.TunnelError):
            relay.mobile_path(method, "/api/projects")


# ------------------------------------------------------------------ tunnel
def test_tunnel_forwards_only_safe_headers_and_signs_in_as_the_server(tmp_path):
    async def scenario():
        h = Harness(tmp_path)
        _, channel = await h.paired()
        head, body, end = await h.request(
            channel,
            path="/api/projects/p1",
            query={"q": "a b", "n": 3, "multi": ["x", "y"]},
            headers={"Accept": "application/json", "Cookie": "cryopilot_session=stolen", "Authorization": "Bearer stolen",
                     "Origin": "https://evil.example", "Host": "evil.example", "X-CryoPilot-Token": "stolen"},
            body_b64=base64.b64encode(b'{"a":1}').decode(),
        )
        assert head["status"] == 200 and "set-cookie" not in head["headers"] and end["error"] is None
        assert json.loads(body) == {"path": "/api/projects/p1", "method": "GET", "query": "q=a+b&n=3&multi=x&multi=y"}
        scope = h.calls[-1]["scope"]
        assert h.calls[-1]["body"] == b'{"a":1}'
        headers = {}
        for key, value in scope["headers"]:
            headers.setdefault(key.decode(), []).append(value.decode())
        assert headers["host"] == [f"127.0.0.1:{relay.INTERNAL_PORT}"]
        assert headers["accept"] == ["application/json"]
        assert headers["cookie"] == [f"{auth.cookie_name(scope)}={auth.session_value()}"]
        assert not {"authorization", "origin", "x-cryopilot-token"} & set(headers)

        blocked, body, _ = await h.request(channel, rid="r2", path="/api/settings")
        assert blocked["status"] == 403 and "not available" in json.loads(body)["error"]
        assert len(h.calls) == 1  # the app never saw it

        big = base64.b64encode(b"x" * (relay.MAX_REQUEST_BODY + 1)).decode()
        too_big, _, _ = await h.request(channel, rid="r3", method="POST", path="/api/projects", body_b64=big)
        assert too_big["status"] == 413

    run(scenario())


def test_tunnel_reaches_the_real_app_without_client_credentials(tmp_path):
    project = app_store.create_project(title="Relay tunnel")
    assert TestClient(app).get("/api/projects").status_code == 401  # sanity: the API needs sign-in

    async def scenario():
        h = Harness(tmp_path, app=app)
        _, channel = await h.paired()
        head, body, end = await h.request(channel, path="/api/projects")
        assert head["status"] == 200 and end["error"] is None
        assert project["id"] in {entry["id"] for entry in json.loads(body)["projects"]}
        missing, _, _ = await h.request(channel, rid="r2", path="/api/sessions/nope")
        assert missing["status"] == 404
        refused, _, _ = await h.request(channel, rid="r3", method="POST", path="/api/terminals")
        assert refused["status"] == 403

    run(scenario())


def test_phone_only_manages_its_own_notifications(tmp_path):
    async def scenario():
        h = Harness(tmp_path, app=app)
        phone, channel = await h.paired()
        path = "/api/notifications/devices/"
        own, _, _ = await h.request(channel, method="DELETE", path=path + phone.device_id)
        assert own["status"] == 200
        other, _, _ = await h.request(channel, rid="r2", method="DELETE", path=path + "another-phone")
        assert other["status"] == 403

    run(scenario())


def test_sse_streams_each_event_as_it_happens_and_cancel_ends_it(tmp_path):
    project = app_store.create_project(title="Relay events")
    session = app_store.create_session(project_id=project["id"], kind="modeling", title="Events")

    async def scenario():
        h = Harness(tmp_path, app=app)
        _, channel = await h.paired()
        await h.host.handle_frame(channel.seal({"op": "req", "rid": "ev", "method": "GET", "path": f"/api/sessions/{session['id']}/events",
                                                "query": {"after": 0}, "headers": {"Accept": "text/event-stream"}, "stream": True}))
        head = channel.open(await h.next_frame())
        assert head["op"] == "res_head" and head["status"] == 200
        assert head["headers"]["content-type"].startswith("text/event-stream")

        async def next_event() -> str:
            while True:
                message = channel.open(await h.next_frame(timeout=5))
                assert message["op"] == "res_chunk", message
                text = base64.b64decode(message["b64"]).decode()
                if text.startswith("data:"):
                    return text

        first = await next_event()
        assert '"type": "status"' in first
        # The second event exists only after the first arrived, so nothing was buffered.
        bus.publish(session["id"], {"type": "relay-test", "n": 2})
        started = time.monotonic()
        second = await next_event()
        assert '"n": 2' in second and time.monotonic() - started < 3

        await h.host.handle_frame(channel.seal({"op": "cancel", "rid": "ev"}))
        while True:
            message = channel.open(await h.next_frame(timeout=relay.CANCEL_GRACE + 3))
            if message["op"] == "res_end":
                break
        assert message == {"op": "res_end", "rid": "ev", "error": "cancelled"}
        for _ in range(100):
            if "ev" not in h.host.sessions["c1"].requests:
                break
            await asyncio.sleep(0.05)
        assert "ev" not in h.host.sessions["c1"].requests
        assert not bus.has_subscribers(session["id"])

    run(scenario())


def test_a_request_that_ignores_the_disconnect_is_cancelled_after_the_grace(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "CANCEL_GRACE", 0.1)

    async def stuck(scope, receive, send):
        await receive()
        await asyncio.sleep(60)

    async def scenario():
        h = Harness(tmp_path, app=stuck)
        _, channel = await h.paired()
        await h.host.handle_frame(channel.seal({"op": "req", "rid": "slow", "method": "GET", "path": "/api/projects"}))
        await asyncio.sleep(0.05)
        await h.host.handle_frame(channel.seal({"op": "cancel", "rid": "slow"}))
        assert channel.open(await h.next_frame(timeout=2)) == {"op": "res_end", "rid": "slow", "error": "cancelled"}
        await asyncio.sleep(0.05)
        assert h.host.sessions["c1"].requests == {}

    run(scenario())


def _sized_app(size: int, chunk: int = 1024 * 1024):
    async def sized(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/octet-stream")]})
        sent = 0
        while sent < size:
            piece = min(chunk, size - sent)
            sent += piece
            await send({"type": "http.response.body", "body": b"x" * piece, "more_body": sent < size})

    return sized


def test_responses_over_12_mib_become_413(tmp_path):
    async def scenario():
        h = Harness(tmp_path, app=_sized_app(relay.MAX_RESPONSE_BODY + 1))
        _, channel = await h.paired()
        head, body, end = await h.request(channel)
        assert head["status"] == 413 and "12 MiB" in json.loads(body)["error"] and end["error"] is None

        fits = Harness(tmp_path / "fits", app=_sized_app(relay.MAX_RESPONSE_BODY))
        _, channel = await fits.paired()
        head, body, end = await fits.request(channel)
        assert head["status"] == 200 and len(body) == relay.MAX_RESPONSE_BODY and end["error"] is None

        # Asking for a stream does not lift the cap on a response that is not server-sent events.
        streamed = Harness(tmp_path / "streamed", app=_sized_app(5000, chunk=1000), max_response=2500)
        _, channel = await streamed.paired()
        head, body, end = await streamed.request(channel, stream=True)
        assert head["status"] == 413 and "12 MiB" in json.loads(body)["error"] and end["error"] is None

    (tmp_path / "fits").mkdir()
    (tmp_path / "streamed").mkdir()
    run(scenario())


def test_large_responses_are_split_into_256_kib_chunks(tmp_path):
    async def scenario():
        h = Harness(tmp_path, app=_sized_app(600 * 1024, chunk=600 * 1024))
        _, channel = await h.paired()
        await h.host.handle_frame(channel.seal({"op": "req", "rid": "r", "method": "GET", "path": "/api/x"}))
        sizes = []
        while True:
            message = channel.open(await h.next_frame())
            if message["op"] == "res_chunk":
                sizes.append(len(base64.b64decode(message["b64"])))
            if message["op"] == "res_end":
                break
        assert sizes == [256 * 1024, 256 * 1024, 88 * 1024]

    run(scenario())


# ---------------------------------------------------------- keys and codes
def test_keys_file_is_private_and_stable(tmp_path):
    keys = relay.RelayKeys(tmp_path / "relay_keys.json")
    assert not keys.exists()
    machine = keys.machine_id
    assert stat.S_IMODE((tmp_path / "relay_keys.json").stat().st_mode) == 0o600
    assert len(keys.host_secret) >= 32 and rc.is_key_id(machine)
    keys.path.chmod(0o644)
    assert relay.RelayKeys(tmp_path / "relay_keys.json").machine_id == machine
    assert stat.S_IMODE(keys.path.stat().st_mode) == 0o600
    (tmp_path / "relay_keys.json").write_text("{}")
    with pytest.raises(relay.RelayError):
        relay.RelayKeys(tmp_path / "relay_keys.json").machine_id


def test_pairing_uri_and_relay_url_validation():
    uri = relay.pairing_uri("wss://relay.cryopilot.org", "a" * 32, bytes(32), "co-de_1", "zebra lab")
    assert uri == f"cryopilot://pair?v=1&relay=wss%3A%2F%2Frelay.cryopilot.org&m={'a' * 32}&pub={'A' * 43}&code=co-de_1&name=zebra%20lab"
    assert relay.validate_relay_url(" wss://relay.example.org/ ") == "wss://relay.example.org"
    for ok in ("ws://127.0.0.1:9000", "ws://localhost:9000/base", "ws://[::1]:9000"):
        assert relay.validate_relay_url(ok)
    for bad in ("http://relay.example.org", "ws://relay.example.org", "ws://127.0.0.1.evil.com", "ws://localhost@evil.example",
                "ws://[::1].example.org:9000", "ws://localhost:0", "wss://host/#", "ws://local\thost",
                "wss://user:pw@relay.example.org", "wss://relay.example.org?x=1", "wss://", "wss://relay:notaport", ""):
        with pytest.raises(relay.RelayError):
            relay.validate_relay_url(bad)


# ------------------------------------------------------------- the routes
@pytest.fixture
def remote(monkeypatch, tmp_path):
    """The app's relay manager with its own key file, never dialling the real relay."""

    manager = routes_relay.manager
    manager.stop()
    monkeypatch.setattr(manager, "keys", relay.RelayKeys(tmp_path / "relay_keys.json"))
    app_store.set_setting(relay.SETTING_KEY, {})
    yield manager
    manager.stop()
    app_store.set_setting(relay.SETTING_KEY, {})


def _closed_port() -> int:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_remote_routes(remote):
    client = TestClient(app, headers=HEADERS)
    status = client.get("/api/remote/status").json()
    assert status["enabled"] is False and status["state"] == "disabled" and status["relay_url"] == relay.DEFAULT_RELAY_URL
    assert status["machine_id"] is None and status["devices"] == [] and status["connected_clients"] == 0

    assert client.post("/api/remote/pair").status_code == 409
    for bad in ("http://relay.example.org", "ws://relay.example.org", "ws://127.0.0.1.evil.com"):
        response = client.put("/api/remote/config", json={"relay_url": bad})
        assert response.status_code == 422, bad
    assert client.put("/api/remote/config", json={"enabled": "yes"}).status_code == 422

    relay_url = f"ws://127.0.0.1:{_closed_port()}"
    status = client.put("/api/remote/config", json={"enabled": True, "relay_url": relay_url}).json()
    assert status["enabled"] is True and status["relay_url"] == relay_url and rc.is_key_id(status["machine_id"])
    assert status["state"] in {"connecting", "retrying"}

    issued = client.post("/api/remote/pair")
    assert issued.headers["cache-control"] == "no-store"
    pairing = issued.json()
    assert pairing["machine_id"] == status["machine_id"] and pairing["relay_url"] == relay_url
    assert pairing["expires_in"] == relay.PAIRING_CODE_TTL and pairing["expires_at"] > time.time()
    assert pairing["uri"].startswith("cryopilot://pair?v=1&relay=ws%3A%2F%2F127.0.0.1")
    assert f"&code={pairing['code']}" in pairing["uri"] and f"&pub={rc.b64url_encode(remote.keys.public_bytes)}" in pairing["uri"]

    device = rc.device_id(b"\x09" * 32)
    app_store.upsert_paired_device(device, rc.b64url_encode(b"\x09" * 32), "Old iPhone")
    assert [entry["device_id"] for entry in client.get("/api/remote/status").json()["devices"]] == [device]
    assert client.delete(f"/api/remote/devices/{device}").json() == {"ok": True}
    assert client.get("/api/remote/status").json()["devices"] == []
    assert client.delete(f"/api/remote/devices/{'f' * 32}").status_code == 404

    status = client.put("/api/remote/config", json={"enabled": False}).json()
    assert status["state"] == "disabled" and status["relay_url"] == relay_url
    assert remote.codes.consume(pairing["code"]) == "invalid_code"
    assert TestClient(app).get("/api/remote/status").status_code == 401


# --------------------------------------------------------- end to end
class FakeRelay:
    """A loopback WebSocket server standing in for the relay; the host connects to it."""

    def __init__(self) -> None:
        from websockets.asyncio.server import serve

        self.loop = asyncio.new_event_loop()
        self.connections: list = []
        self.connected = threading.Event()
        started = threading.Event()

        async def handler(websocket):
            self.connections.append(websocket)
            self.connected.set()
            await websocket.wait_closed()

        async def main():
            self.server = await serve(handler, "127.0.0.1", 0, max_size=relay.MAX_FRAME_BYTES)
            self.port = self.server.sockets[0].getsockname()[1]
            started.set()
            await self.server.serve_forever()

        def run_server():
            try:
                self.loop.run_until_complete(main())
            except asyncio.CancelledError:
                pass
            finally:
                self.loop.run_until_complete(self.server.wait_closed())
                self.loop.close()

        self.thread = threading.Thread(target=run_server, daemon=True)
        self.thread.start()
        assert started.wait(5)

    @property
    def ws(self):
        return self.connections[-1]

    def _run(self, coroutine, timeout: float = 10):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout)

    def send(self, frame: dict) -> None:
        self._run(self.ws.send(json.dumps(frame)))

    def recv(self, timeout: float = 5) -> dict:
        return json.loads(self._run(asyncio.wait_for(self.ws.recv(), timeout)))

    def drop(self) -> None:
        self._run(self.ws.close())

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.server.close)
        self.thread.join(5)
        assert not self.thread.is_alive()


def test_manager_connects_tunnels_reconnects_and_revokes(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "BACKOFF_FIRST", 0.05)
    fake = FakeRelay()
    store = AppStore(tmp_path / "e2e.sqlite3")
    keys = relay.RelayKeys(tmp_path / "relay_keys.json")
    monkeypatch.setenv(relay.ACCESS_TOKEN_ENV, "relay-access")
    manager = relay.RelayManager(store, keys=keys)
    manager.attach(echo_app_factory([]))
    try:
        manager.configure({"enabled": True, "relay_url": f"ws://127.0.0.1:{fake.port}"})
        assert fake.connected.wait(5)
        request = fake.ws.request
        assert request.path == f"/v1/host/{keys.machine_id}"
        assert request.headers["X-CryoPilot-Host-Secret"] == keys.host_secret
        assert request.headers["X-Relay-Access-Token"] == "relay-access"
        for _ in range(50):
            if manager.status()["state"] == "connected":
                break
            time.sleep(0.05)
        assert manager.status()["state"] == "connected"

        pairing = manager.pair()
        assert "&token_required=1" in pairing["uri"]
        assert "relay-access" not in json.dumps([pairing, manager.status()])
        code = pairing["code"]
        client = rc.ClientHandshake("cid-1", keys.public_bytes, X25519PrivateKey.generate(), X25519PrivateKey.generate(), os.urandom(16))
        fake.send({"v": 1, "t": "client_open", "cid": "cid-1"})
        fake.send(client.hs_init({"mode": "pair", "code": code, "device_name": "Lab iPhone", "timestamp": int(time.time())}))
        _, channel = client.open_hs_resp(fake.recv())
        fake.send(channel.seal({"op": "req", "rid": "1", "method": "GET", "path": "/api/projects"}))
        messages = [channel.open(fake.recv()) for _ in range(3)]
        assert [message["op"] for message in messages] == ["res_head", "res_chunk", "res_end"]
        status = manager.status()
        assert status["connected_clients"] == 1 and status["devices"][0]["connected"] is True

        # The relay drops the host: it comes back on its own, and the phone signs in again.
        connections = len(fake.connections)
        fake.drop()
        for _ in range(100):
            if len(fake.connections) > connections:
                break
            time.sleep(0.05)
        assert len(fake.connections) > connections
        client = rc.ClientHandshake("cid-2", keys.public_bytes, client.client_private, X25519PrivateKey.generate(), os.urandom(16))
        fake.send(client.hs_init({"mode": "auth", "device_name": "Lab iPhone", "timestamp": int(time.time())}))
        _, channel = client.open_hs_resp(fake.recv())

        # Revoking ends the open session at once.
        assert manager.revoke(client.device_id) is True
        assert fake.recv() == {"v": 1, "t": "client_close", "cid": "cid-2", "immediate": True}
        assert manager.status()["devices"] == []
    finally:
        manager.stop()
        fake.close()
    assert manager.status()["state"] == "disabled"
    assert not any(t.name == "cryopilot-relay" and t.is_alive() for t in threading.enumerate())


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/terminals/x"), ("GET", "/api/settings"), ("GET", "/api/ollama/models"),
    ("POST", "/api/update/install"), ("GET", "/api/license"), ("POST", "/api/setup/complete"),
    ("GET", "/api/remote/status"), ("POST", "/api/auth/login"), ("GET", "/api/fs/list"),
    ("POST", "/api/sessions/ABC/workbench/snapshots/1"), ("DELETE", "/api/projects/ABC/files"),
    ("POST", "/api/projects/ABC/files/upload"),
])
def test_mobile_scope_rejects_ambiguous_paths(method, path):
    variants = [path, path + "/", path[:5] + path[5:].upper(), path + "%3fx=1", path + "%23fragment",
                path[:5] + f"%{ord(path[5]):02x}" + path[6:]]
    for part in ("/", "./", "../", "%2e/", "%2E%2E/", "%2f", "%2F", "%5c", "%5C", "%252F"):
        variants.append(path[:5] + part + path[5:])
    for variant in variants:
        with pytest.raises(relay.TunnelError) as error:
            relay.mobile_path(method.lower(), variant)
        assert error.value.status == 403


def test_sse_disconnect_before_first_chunk_releases_subscription():
    project = app_store.create_project(title="Early disconnect")
    session_id = app_store.create_session(project_id=project["id"], kind="modeling", title="Events")["id"]

    async def scenario():
        cancelled = asyncio.Event()

        async def emit(message):
            if message["op"] == "res_head":
                cancelled.set()
                raise OSError("client disconnected before the first chunk")

        await relay.serve_request(app, {"rid": "early", "method": "GET", "path": f"/api/sessions/{session_id}/events"}, emit, cancelled)
        assert not bus.has_subscribers(session_id)

    run(scenario())


def test_secure_relay_trusts_bundled_roots_without_system_certificates(tmp_path, monkeypatch):
    # The packaged OpenSSL may look for AlmaLinux's trust store on Ubuntu.
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    monkeypatch.setattr(relay, "_RelayConnection", lambda url, **options: options)

    context = relay._connect("wss://relay.cryopilot.org", {})["ssl"]
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
    bundled = ssl.create_default_context(cafile=certifi.where())
    assert set(bundled.get_ca_certs(binary_form=True)) <= set(context.get_ca_certs(binary_form=True))
    assert relay._connect("ws://localhost:8080", {}).get("ssl") is None
    assert "certificate" in relay._connection_error(ssl.SSLCertVerificationError())


def test_relay_does_not_forward_secrets_on_redirect():
    from websockets.asyncio.server import serve
    from websockets.exceptions import InvalidStatus

    async def scenario():
        forwarded = False

        async def unexpected(connection):
            nonlocal forwarded
            forwarded = True

        async with serve(unexpected, "127.0.0.1", 0) as target:
            def redirect(connection, request):
                response = connection.respond(307, "redirect")
                response.headers["Location"] = f"ws://127.0.0.1:{target.sockets[0].getsockname()[1]}/"
                return response

            async with serve(unexpected, "127.0.0.1", 0, process_request=redirect) as source:
                with pytest.raises(InvalidStatus):
                    async with relay._connect(f"ws://127.0.0.1:{source.sockets[0].getsockname()[1]}/",
                                              {"X-CryoPilot-Host-Secret": "test", "X-Relay-Access-Token": "test"}):
                        pytest.fail("followed the relay redirect")
        assert not forwarded

    run(scenario())


def test_disconnect_during_active_stream_cleans_up_tasks_and_subscriptions(tmp_path):
    project = app_store.create_project(title="Streaming cleanup")
    sid = app_store.create_session(project_id=project["id"], kind="modeling", title="Events")["id"]

    async def scenario():
        h = Harness(tmp_path, app=app)
        _, channel = await h.paired()
        before = asyncio.all_tasks()
        for rid in ("one", "two", "three"):
            await h.host.handle_frame(channel.seal({"op": "req", "rid": rid, "method": "GET",
                                                    "path": f"/api/sessions/{sid}/events", "stream": True}))
            assert channel.open(await h.next_frame())["op"] == "res_head"
            assert channel.open(await h.next_frame())["op"] == "res_chunk"
        assert bus.has_subscribers(sid)
        h.host.drop("c1")
        for _ in range(150):
            if not bus.has_subscribers(sid) and not (asyncio.all_tasks() - before):
                break
            await asyncio.sleep(0.01)
        assert not bus.has_subscribers(sid)
        assert not (asyncio.all_tasks() - before)

    run(scenario())


def test_large_chunks_wait_for_credit_without_blocking_other_requests(tmp_path):
    async def scenario():
        h = Harness(tmp_path, app=_sized_app(4 * relay.CHUNK_BYTES))
        _, channel = await h.paired()
        await h.host.handle_frame(channel.seal({"op": "req", "rid": "big", "method": "GET", "path": "/api/x", "ack": True}))
        assert channel.open(await h.next_frame())["op"] == "res_head"
        for _ in range(3):
            chunk = channel.open(await h.next_frame())
            assert chunk["op"] == "res_chunk" and chunk["ack"] is True
        await h.host.handle_frame(channel.seal({"op": "ping"}))
        assert channel.open(await h.next_frame())["op"] == "pong"
        await h.host.handle_frame(channel.seal({"op": "ack"}))
        assert channel.open(await h.next_frame())["op"] == "res_chunk"
        assert channel.open(await h.next_frame())["op"] == "res_end"

    run(scenario())


def test_cancelling_a_chunk_before_it_is_sent_restores_credit(tmp_path):
    async def scenario():
        h = Harness(tmp_path, app=_sized_app(2 * relay.CHUNK_BYTES))
        _, channel = await h.paired()
        session = h.host.sessions["c1"]
        session.window = asyncio.BoundedSemaphore(1)
        await h.host.handle_frame(channel.seal({"op": "req", "rid": "big", "method": "GET", "path": "/api/x", "ack": True}))
        assert channel.open(await h.next_frame())["op"] == "res_head"
        assert channel.open(await h.next_frame())["op"] == "res_chunk"
        # Simulate another request writing while the second chunk is cancelled.
        async with h.host._send_lock:
            await h.host.handle_frame(channel.seal({"op": "ack"}))
            await asyncio.sleep(0)
            session.requests["big"][0].cancel()
            await asyncio.sleep(0)
        assert channel.open(await h.next_frame())["error"] == "cancelled"
        assert not session.window.locked()

    run(scenario())
