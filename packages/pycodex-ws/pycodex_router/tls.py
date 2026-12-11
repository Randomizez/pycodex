"""Self-signed ECDSA P-256 TLS helpers, certificate pinning, and dual-mode TLS."""

import asyncio
import base64
from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import re
import secrets
import ssl
import tempfile
import time

from websockets.exceptions import InvalidHandshake
from websockets.legacy.client import WebSocketClientProtocol

_CERT_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TLS_HANDSHAKE_RECORD = 0x16
_HANDSHAKE_TIMEOUT_SECONDS = 10.0
_MAX_HANDSHAKE_BUFFER = 64 * 1024
_CERT_LOCK_TIMEOUT_SECONDS = 5.0

# NIST P-256 (secp256r1 / prime256v1) curve parameters.
_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5


def _modinv(value, modulus):
    value %= modulus
    if value == 0:
        raise ZeroDivisionError("modular inverse does not exist")
    t, new_t = 0, 1
    r, new_r = modulus, value
    while new_r:
        q = r // new_r
        t, new_t = new_t, t - q * new_t
        r, new_r = new_r, r - q * new_r
    if r != 1:
        raise ZeroDivisionError("modular inverse does not exist")
    return t % modulus


def _j_double(point):
    x1, y1, z1 = point
    if z1 == 0 or y1 == 0:
        return (0, 1, 0)
    z1_sq = (z1 * z1) % _P
    m = (3 * (x1 - z1_sq) * (x1 + z1_sq)) % _P
    y1_sq = (y1 * y1) % _P
    s = (4 * x1 * y1_sq) % _P
    x3 = (m * m - 2 * s) % _P
    y3 = (m * (s - x3) - 8 * y1_sq * y1_sq) % _P
    z3 = (2 * y1 * z1) % _P
    return (x3, y3, z3)


def _j_add(first, second):
    x1, y1, z1 = first
    x2, y2, z2 = second
    if z1 == 0:
        return second
    if z2 == 0:
        return first
    z1_sq = (z1 * z1) % _P
    z2_sq = (z2 * z2) % _P
    u1 = (x1 * z2_sq) % _P
    u2 = (x2 * z1_sq) % _P
    s1 = (y1 * z2 * z2_sq) % _P
    s2 = (y2 * z1 * z1_sq) % _P
    if u1 == u2:
        if s1 != s2:
            return (0, 1, 0)
        return _j_double(first)
    h = (u2 - u1) % _P
    r = (s2 - s1) % _P
    h_sq = (h * h) % _P
    h_cu = (h * h_sq) % _P
    u1_h_sq = (u1 * h_sq) % _P
    x3 = (r * r - h_cu - 2 * u1_h_sq) % _P
    y3 = (r * (u1_h_sq - x3) - s1 * h_cu) % _P
    z3 = (h * z1 * z2) % _P
    return (x3, y3, z3)


def _scalar_mult(scalar, point):
    acc = (0, 1, 0)
    addend = (point[0], point[1], 1)
    k = scalar % _N
    while k:
        if k & 1:
            acc = _j_add(acc, addend)
        addend = _j_double(addend)
        k >>= 1
    x, y, z = acc
    if z == 0:
        raise ValueError("point at infinity")
    z_inv = _modinv(z, _P)
    z_inv2 = (z_inv * z_inv) % _P
    return (x * z_inv2) % _P, (y * z_inv2 * z_inv) % _P


def _ecdsa_sign_sha256(private_int, payload):
    digest_int = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    while True:
        k = secrets.randbelow(_N - 1) + 1
        rx, _ry = _scalar_mult(k, (_GX, _GY))
        r = rx % _N
        if r == 0:
            continue
        s = (_modinv(k, _N) * (digest_int + r * private_int)) % _N
        if s == 0:
            continue
        if s > _N // 2:
            s = _N - s
        return r, s


def _der_len(length):
    if length < 0x80:
        return bytes([length])
    encoded = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(encoded)]) + encoded


def _der_tlv(tag, content):
    return bytes([tag]) + _der_len(len(content)) + content


def _der_int(value):
    if value < 0:
        raise ValueError("negative DER integers are not supported")
    if value == 0:
        encoded = b"\x00"
    else:
        encoded = value.to_bytes((value.bit_length() + 7) // 8, "big")
        if encoded[0] & 0x80:
            encoded = b"\x00" + encoded
    return _der_tlv(0x02, encoded)


def _der_bool(value):
    return _der_tlv(0x01, b"\xff" if value else b"\x00")


def _der_octets(data):
    return _der_tlv(0x04, data)


def _der_bit_string(data, unused_bits=0):
    return _der_tlv(0x03, bytes([unused_bits]) + data)


def _der_oid(oid):
    parts = [int(part) for part in oid.split(".")]
    out = bytearray([40 * parts[0] + parts[1]])
    for part in parts[2:]:
        chunks = [part & 0x7F]
        part >>= 7
        while part:
            chunks.append((part & 0x7F) | 0x80)
            part >>= 7
        out.extend(reversed(chunks))
    return _der_tlv(0x06, bytes(out))


def _der_seq(*items):
    return _der_tlv(0x30, b"".join(items))


def _der_set(*items):
    return _der_tlv(0x31, b"".join(items))


def _der_utf8(text):
    return _der_tlv(0x0C, text.encode("utf-8"))


def _der_time(dt):
    utc = dt.astimezone(timezone.utc)
    if 1950 <= utc.year < 2050:
        return _der_tlv(0x17, utc.strftime("%y%m%d%H%M%SZ").encode("ascii"))
    return _der_tlv(0x18, utc.strftime("%Y%m%d%H%M%SZ").encode("ascii"))


def _pem_encode(label, der_bytes):
    b64 = base64.b64encode(der_bytes).decode("ascii")
    lines = [b64[i : i + 64] for i in range(0, len(b64), 64)]
    return "-----BEGIN {0}-----\n{1}\n-----END {0}-----\n".format(
        label, "\n".join(lines)
    )


def normalize_cert_sha256(value):
    if not isinstance(value, str):
        raise ValueError("invalid TLS certificate fingerprint")
    normalized = value.strip().lower()
    if not _CERT_SHA256_RE.fullmatch(normalized):
        raise ValueError("invalid TLS certificate fingerprint")
    return normalized


def cert_pem_sha256(cert_pem):
    if not isinstance(cert_pem, str):
        raise ValueError("invalid certificate PEM")
    match = re.fullmatch(
        r"\s*-----BEGIN CERTIFICATE-----\s*([A-Za-z0-9+/=\s]+?)\s*-----END CERTIFICATE-----\s*",
        cert_pem,
    )
    if match is None:
        raise ValueError("invalid certificate PEM")
    try:
        der = base64.b64decode(re.sub(r"\s+", "", match.group(1)), validate=True)
    except ValueError:
        raise ValueError("invalid certificate PEM") from None
    if not der:
        raise ValueError("invalid certificate PEM")
    return hashlib.sha256(der).hexdigest()


def generate_self_signed_cert(common_name="pycodex", validity_days=3650):
    """Generate a self-signed ECDSA P-256 certificate and PKCS#8 private key PEM."""
    private_int = secrets.randbelow(_N - 1) + 1
    pub_x, pub_y = _scalar_mult(private_int, (_GX, _GY))
    pub_bytes = (
        b"\x04"
        + pub_x.to_bytes(32, "big")
        + pub_y.to_bytes(32, "big")
    )

    sig_alg = _der_seq(_der_oid("1.2.840.10045.4.3.2"))  # ecdsa-with-SHA256
    key_alg = _der_seq(
        _der_oid("1.2.840.10045.2.1"),  # id-ecPublicKey
        _der_oid("1.2.840.10045.3.1.7"),  # prime256v1
    )
    name = _der_seq(_der_set(_der_seq(_der_oid("2.5.4.3"), _der_utf8(common_name))))
    now = datetime.now(timezone.utc)
    validity = _der_seq(
        _der_time(now - timedelta(hours=1)),
        _der_time(now + timedelta(days=validity_days)),
    )
    spki = _der_seq(key_alg, _der_bit_string(pub_bytes))
    extensions = _der_tlv(
        0xA3,
        _der_seq(
            # BasicConstraints: CA:FALSE (critical)
            _der_seq(_der_oid("2.5.29.19"), _der_bool(True), _der_octets(_der_seq())),
            # KeyUsage: digitalSignature (critical)
            _der_seq(
                _der_oid("2.5.29.15"),
                _der_bool(True),
                _der_octets(_der_bit_string(b"\x80", 7)),
            ),
            # ExtendedKeyUsage: serverAuth
            _der_seq(
                _der_oid("2.5.29.37"),
                _der_octets(_der_seq(_der_oid("1.3.6.1.5.5.7.3.1"))),
            ),
        ),
    )
    serial = secrets.randbits(127) | (1 << 126)
    tbs = _der_seq(
        _der_tlv(0xA0, _der_int(2)),  # v3
        _der_int(serial),
        sig_alg,
        name,
        validity,
        name,
        spki,
        extensions,
    )
    sig_r, sig_s = _ecdsa_sign_sha256(private_int, tbs)
    sig_der = _der_seq(_der_int(sig_r), _der_int(sig_s))
    cert_der = _der_seq(tbs, sig_alg, _der_bit_string(sig_der))

    ec_priv_der = _der_seq(
        _der_int(1),
        _der_octets(private_int.to_bytes(32, "big")),
        _der_tlv(0xA1, _der_bit_string(pub_bytes)),
    )
    pkcs8_der = _der_seq(_der_int(0), key_alg, _der_octets(ec_priv_der))

    cert_pem = _pem_encode("CERTIFICATE", cert_der)
    key_pem = _pem_encode("PRIVATE KEY", pkcs8_der)
    return cert_pem, key_pem, hashlib.sha256(cert_der).hexdigest()


def _atomic_write_text(path, text, mode):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", text=False
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            if os.name == "posix":
                os.fchmod(fd, mode)
            handle = os.fdopen(fd, "w", encoding="ascii", newline="\n")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(text)
        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _load_existing_cert_files(cert_path, key_path):
    if os.name == "posix" and key_path.stat().st_mode & 0o077:
        raise PermissionError("router TLS key file permissions are too broad")
    cert_pem = cert_path.read_text(encoding="ascii")
    cert_sha256 = cert_pem_sha256(cert_pem)
    ssl_ctx = build_server_ssl_context(cert_path=cert_path, key_path=key_path)
    return cert_pem, cert_sha256, ssl_ctx


def load_or_create_cert_files(
    cert_path, key_path, common_name="pycodex-router", validity_days=3650
):
    """Load an existing cert/key pair or atomically generate a new self-signed pair.

    Returns ``(cert_pem, cert_sha256, server_ssl_context)``.
    """
    cert_path = Path(cert_path)
    key_path = Path(key_path)
    if cert_path.exists() and key_path.exists():
        return _load_existing_cert_files(cert_path, key_path)

    key_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = key_path.with_name(key_path.name + ".lock")
    deadline = time.monotonic() + _CERT_LOCK_TIMEOUT_SECONDS
    lock_fd = None
    while True:
        try:
            lock_fd = os.open(
                str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            break
        except FileExistsError:
            if cert_path.exists() and key_path.exists():
                return _load_existing_cert_files(cert_path, key_path)
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for router TLS certificate lock")
            time.sleep(0.01)

    try:
        os.close(lock_fd)
        lock_fd = None
        cert_exists = cert_path.exists()
        key_exists = key_path.exists()
        if cert_exists != key_exists:
            raise ValueError("incomplete router TLS certificate/key pair")
        if cert_exists:
            return _load_existing_cert_files(cert_path, key_path)
        cert_pem, key_pem, cert_sha256 = generate_self_signed_cert(
            common_name=common_name, validity_days=validity_days
        )
        _atomic_write_text(key_path, key_pem, 0o600)
        try:
            _atomic_write_text(cert_path, cert_pem, 0o644)
            ssl_ctx = build_server_ssl_context(cert_path=cert_path, key_path=key_path)
        except BaseException:
            if cert_path.exists():
                cert_path.unlink()
            if key_path.exists():
                key_path.unlink()
            raise
        return cert_pem, cert_sha256, ssl_ctx
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def build_server_ssl_context(
    cert_pem=None, key_pem=None, cert_path=None, key_path=None
):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.options |= getattr(ssl, "OP_NO_RENEGOTIATION", 0)
    if cert_path is not None and key_path is not None:
        ctx.load_cert_chain(str(cert_path), str(key_path))
        return ctx
    if not cert_pem or not key_pem:
        raise ValueError("certificate and key material are required")
    fd, tmp_name = tempfile.mkstemp(prefix="pycodex-tls-", suffix=".pem")
    tmp_path = Path(tmp_name)
    try:
        try:
            if os.name == "posix":
                os.fchmod(fd, 0o600)
            handle = os.fdopen(fd, "w", encoding="ascii", newline="\n")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(cert_pem.rstrip("\r\n"))
            handle.write("\n")
            handle.write(key_pem.rstrip("\r\n"))
            handle.write("\n")
        ctx.load_cert_chain(str(tmp_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return ctx


def build_pinned_client_ssl_context():
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def peer_cert_sha256(transport):
    if transport is None:
        return None
    ssl_obj = transport.get_extra_info("ssl_object")
    if ssl_obj is None:
        return None
    peer_der = ssl_obj.getpeercert(binary_form=True)
    if not peer_der:
        return None
    return hashlib.sha256(peer_der).hexdigest()


def pinned_client_protocol(expected_cert_sha256):
    """Return a WebSocketClientProtocol class that verifies TLS pin before HTTP Upgrade."""
    expected = normalize_cert_sha256(expected_cert_sha256)

    class _PinnedWebSocketClientProtocol(WebSocketClientProtocol):
        async def handshake(self, *args, **kwargs):
            actual = peer_cert_sha256(self.transport)
            if not actual or not secrets.compare_digest(actual, expected):
                raise InvalidHandshake("TLS certificate fingerprint mismatch")
            return await super().handshake(*args, **kwargs)

    return _PinnedWebSocketClientProtocol


class _MemoryBIOTLSTransport(asyncio.Transport):
    """Transport adapter exposing a MemoryBIO-backed server TLS stream to ASGI servers."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def get_extra_info(self, name, default=None):
        if name == "sslcontext":
            return self._owner._ssl_ctx
        if name == "ssl_object":
            return self._owner._ssl_obj
        if name == "peercert":
            return self._owner._ssl_obj.getpeercert()
        if name == "cipher":
            return self._owner._ssl_obj.cipher()
        if name == "compression":
            return self._owner._ssl_obj.compression()
        return self._owner._raw_transport.get_extra_info(name, default)

    def is_closing(self):
        return (
            self._owner._closing
            or self._owner._close_after_write
            or self._owner._raw_transport.is_closing()
        )

    def close(self):
        self._owner._close_tls()

    def abort(self):
        self._owner._abort_tls()

    def set_protocol(self, protocol):
        self._owner._set_inner_protocol(protocol)

    def get_protocol(self):
        return self._owner._inner

    def pause_reading(self):
        if self._owner._reading_paused or self.is_closing():
            return
        self._owner._reading_paused = True
        if not self._owner._write_backlog:
            self._owner._pause_raw_reading()

    def resume_reading(self):
        if not self._owner._reading_paused or self.is_closing():
            return
        self._owner._reading_paused = False
        self._owner._resume_raw_reading()
        self._owner._loop.call_soon(self._owner._drain_tls)

    def is_reading(self):
        return not self._owner._reading_paused and not self.is_closing()

    def set_write_buffer_limits(self, high=None, low=None):
        self._owner._raw_transport.set_write_buffer_limits(high=high, low=low)

    def get_write_buffer_size(self):
        return (
            self._owner._raw_transport.get_write_buffer_size()
            + self._owner._write_backlog_bytes
        )

    def get_write_buffer_limits(self):
        return self._owner._raw_transport.get_write_buffer_limits()

    def write(self, data):
        if not data or self.is_closing():
            return
        self._owner._write_tls(data)

    def can_write_eof(self):
        return False

    def write_eof(self):
        raise NotImplementedError("TLS transport does not support write_eof")


class DualTLSProtocol(asyncio.Protocol):
    """Detect TLS ClientHello vs plaintext HTTP on the first byte for a listener."""

    def __init__(
        self,
        inner_factory,
        ssl_context,
        tls_port=None,
        require_tls=False,
        handshake_timeout=_HANDSHAKE_TIMEOUT_SECONDS,
    ):
        self._inner_factory = inner_factory
        self._ssl_ctx = ssl_context
        self._tls_port = tls_port
        self._require_tls = require_tls
        self._handshake_timeout = handshake_timeout
        self._loop = asyncio.get_running_loop()
        self._raw_transport = None
        self._tls_transport = None
        self._inner = None
        self._mode = None  # None | "plain" | "tls_handshake" | "tls_open"
        self._incoming = None
        self._outgoing = None
        self._ssl_obj = None
        self._handshake_bytes = 0
        self._handshake_timer = None
        self._reading_paused = False
        self._raw_reading_paused = False
        self._writing_paused = False
        self._inner_writing_paused = False
        self._write_backlog = deque()
        self._write_backlog_bytes = 0
        self._close_after_write = False
        self._eof_received = False
        self._transport_eof = False
        self._closing = False
        self._lost_notified = False

    def _cancel_handshake_timer(self):
        if self._handshake_timer is not None:
            self._handshake_timer.cancel()
            self._handshake_timer = None

    def _on_handshake_timeout(self):
        self._handshake_timer = None
        if self._mode in (None, "tls_handshake") and self._raw_transport is not None:
            self._closing = True
            self._raw_transport.close()

    def _pause_raw_reading(self):
        if (
            not self._raw_reading_paused
            and self._raw_transport is not None
            and not self._raw_transport.is_closing()
        ):
            self._raw_reading_paused = True
            self._raw_transport.pause_reading()

    def _resume_raw_reading(self):
        if (
            self._raw_reading_paused
            and self._raw_transport is not None
            and not self._raw_transport.is_closing()
        ):
            self._raw_reading_paused = False
            self._raw_transport.resume_reading()

    def _set_inner_protocol(self, protocol):
        self._inner = protocol
        self._inner_writing_paused = False
        if self._writing_paused and self._inner is not None:
            self._inner_writing_paused = True
            self._inner.pause_writing()

    def _handoff_plain(self, initial_data=b""):
        self._cancel_handshake_timer()
        self._mode = "plain"
        inner = self._inner_factory()
        self._inner = inner
        self._raw_transport.set_protocol(inner)
        inner.connection_made(self._raw_transport)
        if self._writing_paused:
            inner.pause_writing()
        if initial_data:
            inner.data_received(initial_data)

    def connection_made(self, transport):
        self._raw_transport = transport
        if self._tls_port is not None:
            sockname = transport.get_extra_info("sockname")
            local_port = (
                sockname[1]
                if isinstance(sockname, tuple) and len(sockname) >= 2
                else None
            )
            if local_port is None:
                self._closing = True
                transport.close()
                return
            if local_port != self._tls_port:
                # The browser/API listener accepts HTTPS and existing HTTP clients.
                self._require_tls = False
        self._handshake_timer = self._loop.call_later(
            self._handshake_timeout, self._on_handshake_timeout
        )

    def _flush_outgoing(self):
        if self._outgoing is None or self._raw_transport is None:
            return 0
        out = self._outgoing.read()
        if out and not self._raw_transport.is_closing():
            self._raw_transport.write(out)
        return len(out)

    def _fail_tls(self):
        self._cancel_handshake_timer()
        self._write_backlog.clear()
        self._write_backlog_bytes = 0
        self._close_after_write = False
        self._flush_outgoing()
        self._closing = True
        if self._raw_transport is not None:
            self._raw_transport.close()

    def _step_handshake(self):
        while not self._closing:
            try:
                self._ssl_obj.do_handshake()
                break
            except ssl.SSLWantReadError:
                self._flush_outgoing()
                return
            except ssl.SSLWantWriteError:
                if not self._flush_outgoing():
                    self._fail_tls()
                    return
            except ssl.SSLError:
                self._fail_tls()
                return
        if self._closing:
            return
        self._cancel_handshake_timer()
        self._flush_outgoing()
        self._mode = "tls_open"
        self._tls_transport = _MemoryBIOTLSTransport(self)
        inner = self._inner_factory()
        self._inner = inner
        self._inner_writing_paused = False
        inner.connection_made(self._tls_transport)
        if self._writing_paused and not self._inner_writing_paused:
            self._inner_writing_paused = True
            inner.pause_writing()
        self._drain_tls()

    def _deliver_eof(self, close_if_not_kept):
        if self._eof_received or self._closing:
            return False
        self._eof_received = True
        keep_open = False
        if self._inner is not None:
            keep_open = bool(self._inner.eof_received())
        if not keep_open and close_if_not_kept:
            self._close_tls()
        return keep_open

    def _flush_write_backlog(self):
        if self._mode != "tls_open" or self._closing:
            return
        while self._write_backlog and not self._closing:
            buf = self._write_backlog[0]
            try:
                written = self._ssl_obj.write(buf)
            except ssl.SSLWantWriteError:
                if not self._flush_outgoing():
                    self._fail_tls()
                    return
                continue
            except ssl.SSLWantReadError:
                self._flush_outgoing()
                self._resume_raw_reading()
                return
            except ssl.SSLError:
                self._fail_tls()
                return
            self._flush_outgoing()
            if written >= len(buf):
                self._write_backlog.popleft()
                self._write_backlog_bytes -= len(buf)
            else:
                self._write_backlog[0] = buf[written:]
                self._write_backlog_bytes -= written
        if not self._write_backlog:
            if self._reading_paused and not self._closing:
                self._pause_raw_reading()
            if self._close_after_write and not self._closing:
                self._finish_close_tls()

    def _pump_read(self):
        if (
            self._mode != "tls_open"
            or self._closing
            or self._reading_paused
            or self._eof_received
        ):
            return
        while not self._closing and not self._reading_paused and not self._eof_received:
            try:
                chunk = self._ssl_obj.read(65536)
            except ssl.SSLZeroReturnError:
                self._flush_outgoing()
                self._deliver_eof(close_if_not_kept=True)
                return
            except ssl.SSLWantReadError:
                self._flush_outgoing()
                if self._transport_eof:
                    self._deliver_eof(close_if_not_kept=True)
                return
            except ssl.SSLWantWriteError:
                if not self._flush_outgoing():
                    self._fail_tls()
                    return
                continue
            except ssl.SSLError:
                self._fail_tls()
                return
            self._flush_outgoing()
            if not chunk:
                # Peer sent TLS close_notify.
                self._deliver_eof(close_if_not_kept=True)
                return
            if self._inner is not None:
                self._inner.data_received(chunk)

    def _drain_tls(self):
        if self._mode != "tls_open" or self._closing:
            return
        self._flush_write_backlog()
        self._pump_read()

    def _write_tls(self, data):
        if self._mode != "tls_open" or self._closing or self._close_after_write:
            return
        payload = bytes(data)
        if not payload:
            return
        self._write_backlog.append(payload)
        self._write_backlog_bytes += len(payload)
        self._flush_write_backlog()

    def _finish_close_tls(self):
        if self._closing:
            return
        self._closing = True
        self._close_after_write = False
        self._cancel_handshake_timer()
        if self._mode == "tls_open" and self._ssl_obj is not None:
            try:
                self._ssl_obj.unwrap()
            except ssl.SSLError:
                pass
            self._flush_outgoing()
        if self._raw_transport is not None:
            self._raw_transport.close()

    def _close_tls(self):
        if self._closing or self._close_after_write:
            return
        if self._mode == "tls_open" and self._write_backlog:
            self._close_after_write = True
            self._flush_write_backlog()
            return
        self._finish_close_tls()

    def _abort_tls(self):
        self._closing = True
        self._close_after_write = False
        self._write_backlog.clear()
        self._write_backlog_bytes = 0
        self._cancel_handshake_timer()
        if self._raw_transport is not None:
            self._raw_transport.abort()

    def data_received(self, data):
        if not data or self._closing:
            return
        if self._mode is None:
            if data[0] != _TLS_HANDSHAKE_RECORD:
                if self._require_tls:
                    self._cancel_handshake_timer()
                    self._closing = True
                    self._raw_transport.close()
                    return
                self._handoff_plain(data)
                return
            self._mode = "tls_handshake"
            self._incoming = ssl.MemoryBIO()
            self._outgoing = ssl.MemoryBIO()
            self._ssl_obj = self._ssl_ctx.wrap_bio(
                self._incoming, self._outgoing, server_side=True
            )
        if self._mode == "tls_handshake":
            self._incoming.write(data)
            self._handshake_bytes += len(data)
            self._step_handshake()
            if self._mode == "tls_handshake" and self._handshake_bytes > _MAX_HANDSHAKE_BUFFER:
                self._fail_tls()
            return
        if self._mode == "tls_open":
            self._incoming.write(data)
            self._drain_tls()

    def pause_writing(self):
        self._writing_paused = True
        if self._inner is not None and not self._inner_writing_paused:
            self._inner_writing_paused = True
            self._inner.pause_writing()

    def resume_writing(self):
        self._writing_paused = False
        if self._inner is not None and self._inner_writing_paused:
            self._inner_writing_paused = False
            self._inner.resume_writing()

    def eof_received(self):
        self._transport_eof = True
        if self._incoming is not None:
            self._incoming.write_eof()
        if self._mode == "tls_handshake":
            self._fail_tls()
            return False
        if self._mode == "tls_open":
            if self._reading_paused:
                return True
            self._drain_tls()
            if not self._eof_received and not self._closing:
                return self._deliver_eof(close_if_not_kept=False)
            return False
        return False

    def connection_lost(self, exc):
        self._cancel_handshake_timer()
        self._closing = True
        self._close_after_write = False
        self._write_backlog.clear()
        self._write_backlog_bytes = 0
        if self._inner is not None and not self._lost_notified:
            self._lost_notified = True
            self._inner.connection_lost(exc)


def dual_tls_http_protocol(ssl_context, tls_port=None, require_tls=False):
    """Accept TLS on both listeners, applying require_tls on tls_port."""
    from uvicorn.config import HTTP_PROTOCOLS
    from uvicorn.importer import import_from_string

    base_protocol_cls = import_from_string(HTTP_PROTOCOLS["auto"])

    def _factory(*args, **kwargs):
        return DualTLSProtocol(
            lambda: base_protocol_cls(*args, **kwargs),
            ssl_context,
            tls_port=tls_port,
            require_tls=require_tls,
        )

    return _factory
