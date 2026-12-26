"""CryoPilot Relay Protocol v1: keys, the two-message handshake, and data frames.

A phone reaches this computer through a relay that only forwards frames. The
phone and the host agree on session keys with X25519 and HKDF-SHA256, and
every request and response travels inside ChaCha20-Poly1305, so the relay
sees neither. This module is pure: no sockets, files, or clocks it did not
receive as arguments. The phone (Swift) implements the same steps; the test
vector in ``app/tests/test_relay.py`` pins them bit for bit.

Handshake (client -> host ``hs_init``, host -> client ``hs_resp``)::

    ss     = X25519(C, H)          es = X25519(Ce, H)          ee = X25519(He, Ce)
    k_init = HKDF(es || ss, salt=client_nonce, info="cryopilot-hs-init-v1|m|d|H|C|Ce", 32)
    km     = HKDF(ee || es || ss, salt=client_nonce || host_nonce,
                  info="cryopilot-session-v1|m|d|Ce|He", 64)
    k_c2h, k_h2c = km[:32], km[32:]

Data frames number each direction from 1 and must arrive in order: a
repeated, skipped, or out-of-range sequence number is rejected.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

PROTOCOL_VERSION = 1
KEY_BYTES = 32
NONCE_BYTES = 16
MAX_SEQ = 2**64 - 1
CLOCK_SKEW_SECONDS = 300

HS_INIT_LABEL = "cryopilot-hs-init-v1"
SESSION_LABEL = "cryopilot-session-v1"
DATA_LABEL = "cryopilot-data-v1"
C2H = "c2h"
H2C = "h2c"

_B64URL = re.compile(r"[A-Za-z0-9_-]*")
_ID = re.compile(r"[0-9a-f]{32}")


class RelayCryptoError(ValueError):
    """A frame that does not decode, decrypt, or follow the sequence rules."""


class HandshakeError(RelayCryptoError):
    """A refused handshake. ``code`` goes to the phone in ``hs_err``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------- encodings
def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(text: Any, length: int | None = None) -> bytes:
    """Strict unpadded base64url: no padding, no other characters, canonical, and the expected length."""

    if not isinstance(text, str) or not _B64URL.fullmatch(text) or len(text) % 4 == 1:
        raise RelayCryptoError("Not unpadded base64url")
    try:
        data = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError) as exc:
        raise RelayCryptoError("Not unpadded base64url") from exc
    if b64url_encode(data) != text:
        raise RelayCryptoError("Not canonical base64url")
    if length is not None and len(data) != length:
        raise RelayCryptoError(f"Expected {length} bytes")
    return data


def public_bytes(key: X25519PrivateKey | X25519PublicKey) -> bytes:
    public = key.public_key() if isinstance(key, X25519PrivateKey) else key
    return public.public_bytes_raw()


def key_id(public_raw: bytes) -> str:
    """The self-certifying ID of a public key: the first 16 bytes of its SHA-256, in hex."""

    return hashlib.sha256(public_raw).digest()[:16].hex()


machine_id = key_id
device_id = key_id


def is_key_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def nonce_for(seq: int) -> bytes:
    if isinstance(seq, bool) or not isinstance(seq, int) or not 0 <= seq <= MAX_SEQ:
        raise RelayCryptoError("Sequence number out of range")
    return b"\x00\x00\x00\x00" + seq.to_bytes(8, "big")


def _hkdf(ikm: bytes, salt: bytes, info: str, length: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info.encode("utf-8")).derive(ikm)


def _exchange(private: X25519PrivateKey, public_raw: bytes) -> bytes:
    try:
        return private.exchange(X25519PublicKey.from_public_bytes(public_raw))
    except ValueError as exc:
        # A low-order point gives an all-zero secret, which cryptography refuses.
        raise HandshakeError("bad_handshake", "The handshake key is not valid.") from exc


def load_private(raw: bytes) -> X25519PrivateKey:
    return X25519PrivateKey.from_private_bytes(raw)


# ------------------------------------------------------------- derivations
def hs_init_info(mid: str, did: str, host_pub: bytes, client_pub: bytes, client_eph_pub: bytes) -> str:
    return "|".join((HS_INIT_LABEL, mid, did, b64url_encode(host_pub), b64url_encode(client_pub), b64url_encode(client_eph_pub)))


def hs_init_aad(mid: str, did: str, client_eph_pub: bytes) -> bytes:
    return "|".join((HS_INIT_LABEL, mid, did, b64url_encode(client_eph_pub))).encode("utf-8")


def derive_init_key(es: bytes, ss: bytes, client_nonce: bytes, info: str) -> bytes:
    return _hkdf(es + ss, client_nonce, info, 32)


def derive_session_keys(
    ee: bytes, es: bytes, ss: bytes, client_nonce: bytes, host_nonce: bytes, mid: str, did: str, client_eph_pub: bytes, host_eph_pub: bytes
) -> tuple[bytes, bytes]:
    """(k_c2h, k_h2c)."""

    info = "|".join((SESSION_LABEL, mid, did, b64url_encode(client_eph_pub), b64url_encode(host_eph_pub)))
    km = _hkdf(ee + es + ss, client_nonce + host_nonce, info, 64)
    return km[:32], km[32:]


def data_aad(cid: str, direction: str, seq: int) -> bytes:
    return f"{DATA_LABEL}|{cid}|{direction}|{seq}".encode("utf-8")


def _encode_json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _decode_json(data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise RelayCryptoError("The plaintext is not JSON") from exc
    if not isinstance(value, dict):
        raise RelayCryptoError("The plaintext is not a JSON object")
    return value


# ------------------------------------------------------------ the channel
class SecureChannel:
    """One phone's encrypted session. ``seal`` and ``open`` keep each direction's sequence."""

    def __init__(self, cid: str, send_key: bytes, recv_key: bytes, send_dir: str, recv_dir: str) -> None:
        self.cid = cid
        self._send = ChaCha20Poly1305(send_key)
        self._recv = ChaCha20Poly1305(recv_key)
        self._send_dir = send_dir
        self._recv_dir = recv_dir
        self.send_seq = 0
        self.recv_seq = 0

    @classmethod
    def for_host(cls, cid: str, k_c2h: bytes, k_h2c: bytes) -> "SecureChannel":
        return cls(cid, k_h2c, k_c2h, H2C, C2H)

    @classmethod
    def for_client(cls, cid: str, k_c2h: bytes, k_h2c: bytes) -> "SecureChannel":
        return cls(cid, k_c2h, k_h2c, C2H, H2C)

    def seal(self, message: dict[str, Any]) -> dict[str, Any]:
        """The next outgoing ``data`` frame for this message."""

        if self.send_seq >= MAX_SEQ:
            raise RelayCryptoError("The session has sent its last frame")
        seq = self.send_seq + 1
        ct = self._send.encrypt(nonce_for(seq), _encode_json(message), data_aad(self.cid, self._send_dir, seq))
        self.send_seq = seq
        return {"v": PROTOCOL_VERSION, "t": "data", "cid": self.cid, "seq": seq, "ct": b64url_encode(ct)}

    def open(self, frame: dict[str, Any]) -> dict[str, Any]:
        """The message in an incoming ``data`` frame. Only the next sequence number is accepted."""

        seq = frame.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq != self.recv_seq + 1 or seq > MAX_SEQ:
            raise RelayCryptoError("Unexpected sequence number")
        if frame.get("cid") != self.cid:
            raise RelayCryptoError("The frame is for another session")
        ct = b64url_decode(frame.get("ct"))
        try:
            plaintext = self._recv.decrypt(nonce_for(seq), ct, data_aad(self.cid, self._recv_dir, seq))
        except InvalidTag as exc:
            raise RelayCryptoError("The frame does not decrypt") from exc
        self.recv_seq = seq
        return _decode_json(plaintext)


# -------------------------------------------------------------- host side
@dataclass
class HandshakeRequest:
    """A decrypted ``hs_init``: who the phone is and what it asks for."""

    cid: str
    device_id: str
    client_pub: bytes
    client_eph_pub: bytes
    client_nonce: bytes
    ss: bytes
    es: bytes
    payload: dict[str, Any]

    @property
    def mode(self) -> str:
        return self.payload["mode"]

    @property
    def code(self) -> str | None:
        return self.payload.get("code")

    @property
    def device_name(self) -> str:
        return self.payload["device_name"]


def open_hs_init(host_private: X25519PrivateKey, frame: dict[str, Any], now: int) -> HandshakeRequest:
    """Check and decrypt an ``hs_init`` frame. Raises HandshakeError with the code to send back."""

    host_pub = public_bytes(host_private)
    mid = machine_id(host_pub)
    try:
        cid = frame["cid"]
        did = frame["did"]
        client_pub = b64url_decode(frame["cpub"], KEY_BYTES)
        client_eph_pub = b64url_decode(frame["cepub"], KEY_BYTES)
        client_nonce = b64url_decode(frame["cn"], NONCE_BYTES)
        ct = b64url_decode(frame["ct"])
    except (KeyError, TypeError, RelayCryptoError) as exc:
        raise HandshakeError("bad_handshake", "The handshake is malformed.") from exc
    if not isinstance(cid, str) or not is_key_id(did) or did != device_id(client_pub):
        raise HandshakeError("bad_handshake", "The device ID does not match its key.")
    ss = _exchange(host_private, client_pub)
    es = _exchange(host_private, client_eph_pub)
    k_init = derive_init_key(es, ss, client_nonce, hs_init_info(mid, did, host_pub, client_pub, client_eph_pub))
    try:
        plaintext = ChaCha20Poly1305(k_init).decrypt(b"\x00" * 12, ct, hs_init_aad(mid, did, client_eph_pub))
        payload = _decode_json(plaintext)
    except (InvalidTag, RelayCryptoError) as exc:
        raise HandshakeError("bad_handshake", "The handshake does not decrypt.") from exc

    mode = payload.get("mode")
    timestamp = payload.get("timestamp")
    name = payload.get("device_name")
    code = payload.get("code")
    if mode not in ("pair", "auth") or isinstance(timestamp, bool) or not isinstance(timestamp, int):
        raise HandshakeError("bad_handshake", "The handshake is malformed.")
    if not isinstance(name, str) or (code is not None and not isinstance(code, str)):
        raise HandshakeError("bad_handshake", "The handshake is malformed.")
    try:
        name.encode("utf-8")
        if code is not None:
            code.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HandshakeError("bad_handshake", "The handshake is malformed.") from exc
    if abs(now - timestamp) > CLOCK_SKEW_SECONDS:
        raise HandshakeError("clock_skew", "The phone's clock and this computer's clock differ by more than 5 minutes.")
    payload["device_name"] = " ".join(name.split())[:80] or "iPhone"
    return HandshakeRequest(cid, did, client_pub, client_eph_pub, client_nonce, ss, es, payload)


def build_hs_resp(
    host_private: X25519PrivateKey,
    request: HandshakeRequest,
    result: dict[str, Any],
    *,
    host_eph_private: X25519PrivateKey | None = None,
    host_nonce: bytes | None = None,
) -> tuple[dict[str, Any], SecureChannel]:
    """The ``hs_resp`` frame and the host's channel. Ephemeral key and nonce are fresh unless given (tests)."""

    host_eph_private = host_eph_private or X25519PrivateKey.generate()
    host_nonce = host_nonce if host_nonce is not None else os.urandom(NONCE_BYTES)
    host_eph_pub = public_bytes(host_eph_private)
    mid = machine_id(public_bytes(host_private))
    ee = _exchange(host_eph_private, request.client_eph_pub)
    k_c2h, k_h2c = derive_session_keys(
        ee, request.es, request.ss, request.client_nonce, host_nonce, mid, request.device_id, request.client_eph_pub, host_eph_pub
    )
    ct = ChaCha20Poly1305(k_h2c).encrypt(nonce_for(0), _encode_json(result), data_aad(request.cid, H2C, 0))
    frame = {
        "v": PROTOCOL_VERSION,
        "t": "hs_resp",
        "cid": request.cid,
        "hepub": b64url_encode(host_eph_pub),
        "hn": b64url_encode(host_nonce),
        "ct": b64url_encode(ct),
    }
    return frame, SecureChannel.for_host(request.cid, k_c2h, k_h2c)


# ------------------------------------------------------------ client side
# The phone's half, used by the tests and by anyone writing another client.
@dataclass
class ClientHandshake:
    cid: str
    host_pub: bytes
    client_private: X25519PrivateKey
    client_eph_private: X25519PrivateKey
    client_nonce: bytes

    @property
    def machine_id(self) -> str:
        return machine_id(self.host_pub)

    @property
    def device_id(self) -> str:
        return device_id(public_bytes(self.client_private))

    def _secrets(self) -> tuple[bytes, bytes]:
        ss = self.client_private.exchange(X25519PublicKey.from_public_bytes(self.host_pub))
        es = self.client_eph_private.exchange(X25519PublicKey.from_public_bytes(self.host_pub))
        return ss, es

    def init_key(self) -> bytes:
        ss, es = self._secrets()
        info = hs_init_info(self.machine_id, self.device_id, self.host_pub, public_bytes(self.client_private), public_bytes(self.client_eph_private))
        return derive_init_key(es, ss, self.client_nonce, info)

    def hs_init(self, payload: dict[str, Any]) -> dict[str, Any]:
        ce_pub = public_bytes(self.client_eph_private)
        ct = ChaCha20Poly1305(self.init_key()).encrypt(b"\x00" * 12, _encode_json(payload), hs_init_aad(self.machine_id, self.device_id, ce_pub))
        return {
            "v": PROTOCOL_VERSION,
            "t": "hs_init",
            "cid": self.cid,
            "did": self.device_id,
            "cpub": b64url_encode(public_bytes(self.client_private)),
            "cepub": b64url_encode(ce_pub),
            "cn": b64url_encode(self.client_nonce),
            "ct": b64url_encode(ct),
        }

    def session_keys(self, frame: dict[str, Any]) -> tuple[bytes, bytes]:
        host_eph_pub = b64url_decode(frame["hepub"], KEY_BYTES)
        host_nonce = b64url_decode(frame["hn"], NONCE_BYTES)
        ss, es = self._secrets()
        ee = self.client_eph_private.exchange(X25519PublicKey.from_public_bytes(host_eph_pub))
        return derive_session_keys(
            ee, es, ss, self.client_nonce, host_nonce, self.machine_id, self.device_id, public_bytes(self.client_eph_private), host_eph_pub
        )

    def open_hs_resp(self, frame: dict[str, Any]) -> tuple[dict[str, Any], SecureChannel]:
        k_c2h, k_h2c = self.session_keys(frame)
        try:
            plaintext = ChaCha20Poly1305(k_h2c).decrypt(nonce_for(0), b64url_decode(frame["ct"]), data_aad(self.cid, H2C, 0))
        except InvalidTag as exc:
            raise RelayCryptoError("The handshake response does not decrypt") from exc
        return _decode_json(plaintext), SecureChannel.for_client(self.cid, k_c2h, k_h2c)
