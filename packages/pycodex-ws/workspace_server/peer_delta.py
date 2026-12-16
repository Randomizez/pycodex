"""Exact byte deltas and in-memory baselines for peer proxy requests."""

from collections import OrderedDict
from dataclasses import dataclass
import gzip
import hashlib
import logging
import os
import struct
import threading
import time
from typing import Optional
import zlib


DELTA_PROTOCOL_VERSION = "v1"
DELTA_MIN_PLAIN_BYTES = 16 * 1024
DELTA_MAX_PLAIN_BYTES = 32 * 1024 * 1024
DELTA_MAX_OPS = 4096
DELTA_GAIN_RATIO = 0.70
DELTA_METHODS = ("POST", "PUT", "PATCH")

DEFAULT_SERVER_DELTA_MAX_MB = 256
DEFAULT_SERVER_DELTA_MAX_ENTRIES = 32
DEFAULT_SERVER_DELTA_TTL_SECONDS = 3600
DEFAULT_CLIENT_DELTA_MAX_MB = 128
DEFAULT_CLIENT_DELTA_MAX_PER_KEY = 6

PEER_DELTA_SERVER_MAX_MB_ENV = "PYCODEX_PEER_DELTA_SERVER_MAX_MB"
PEER_DELTA_SERVER_MAX_ENTRIES_ENV = "PYCODEX_PEER_DELTA_SERVER_MAX_ENTRIES"
PEER_DELTA_SERVER_TTL_SECONDS_ENV = "PYCODEX_PEER_DELTA_SERVER_TTL_SECONDS"
PEER_DELTA_CLIENT_MAX_MB_ENV = "PYCODEX_PEER_DELTA_CLIENT_MAX_MB"
PEER_DELTA_CLIENT_MAX_PER_KEY_ENV = "PYCODEX_PEER_DELTA_CLIENT_MAX_PER_KEY"

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024

_MAGIC = b"PXD1"
_COPY = 1
_LIT = 2
_STRIDE = 4096
_ANCHOR = 64


def _env_nonneg_int(name: str, default: int, environ=None) -> int:
    source = os.environ if environ is None else environ
    raw = source.get(name)
    if raw is None:
        return default
    text = str(raw).strip()
    if not text:
        return default
    try:
        value = int(text, 10)
    except ValueError:
        _LOG.warning("Ignoring invalid %s=%r; using default %d", name, raw, default)
        return default
    if value < 0:
        _LOG.warning("Ignoring negative %s=%r; using default %d", name, raw, default)
        return default
    return value


def _common(base, target, i, j, limit, reverse=False):
    """Compare disjoint matched slices in C, without copying long strings."""
    first = -1 if reverse else 0
    if not limit or base[i + first] != target[j + first]:
        return 0
    matched = 0
    while matched < limit:
        mid = (matched + limit + 1) // 2
        start = -mid if reverse else matched
        end = -matched if reverse else mid
        if base.startswith(target[j + start:j + end], i + start):
            matched = mid
        else:
            limit = mid - 1
    return matched


def _matches(base, target):
    """Yield ordered (base offset, target offset, length) copy ranges."""
    view = memoryview(target)
    limit = min(len(base), len(target))
    prefix = _common(base, view, 0, 0, limit)
    if prefix:
        yield 0, 0, prefix
    suffix = _common(base, view, len(base), len(target), limit - prefix, True)
    old_end = len(base) - suffix
    new_end = len(target) - suffix
    if new_end - prefix > 32 * 1024:
        old = new = prefix
        # Sample inside each block, away from the already known mismatch.
        # Check aligned anchors locally first. On local misses, probe globally
        # with exponential backoff so differently sized replacements resync
        # across multiple edits without scanning unrelated targets repeatedly.
        start = prefix + min(_STRIDE // 2, (old_end - prefix) // 2)
        probe = start
        step = _STRIDE
        max_step = max(_STRIDE, (old_end - prefix) // 2)
        global_misses = 0
        left = span = 0
        for pos in range(start, old_end - _ANCHOR + 1, _STRIDE):
            if pos < old:
                continue
            if new_end - new < _ANCHOR:
                break
            # Repeated edits to fixed-width records often leave equal runs
            # around consecutive anchors. Verify the whole run in one compare
            # before repeating the search and both binary extensions.
            if span:
                i = pos - left
                j = new + (i - old)
                if (
                    i >= old and i + span <= old_end and j + span <= new_end
                    and base.startswith(view[j:j + span], i)
                    and (
                        i + span == old_end or j + span == new_end
                        or base[i + span] != target[j + span]
                    )
                ):
                    yield i, j, span
                    old, new = i + span, j + span
                    continue
            anchor = base[pos:pos + _ANCHOR]
            predicted = new + pos - old
            hit = target.find(
                anchor, max(new, predicted - 512), min(new_end, predicted + 512 + _ANCHOR)
            )
            if hit < 0 and pos >= probe and global_misses < 24:
                hit = target.find(anchor, new, new_end)
                if hit < 0:
                    global_misses += 1
                    probe = pos + step
                    step = min(step * 2, max_step)
                else:
                    step = _STRIDE
            if hit < 0:
                continue
            left = _common(base, view, pos, hit, min(pos - old, hit - new), True)
            right = _common(
                base, view, pos + _ANCHOR, hit + _ANCHOR,
                min(old_end - pos, new_end - hit) - _ANCHOR,
            )
            span = left + _ANCHOR + right
            yield pos - left, hit - left, span
            old = pos + _ANCHOR + right
            new = hit + _ANCHOR + right
    if suffix:
        yield old_end, new_end, suffix


def encode_delta(base: bytes, target: bytes) -> bytes:
    """Encode a PXD1 frame. Reserve one operation for a possible literal tail."""
    if len(target) > DELTA_MAX_PLAIN_BYTES:
        raise ValueError("delta target too large")
    parts = []
    view = memoryview(target)
    count = 0
    cursor = 0
    copy_start = copy_end = None
    for offset, position, length in _matches(base, target):
        if position == cursor and copy_end == offset:
            copy_end += length
            parts[-1] = struct.pack(">BII", _COPY, copy_start, copy_end - copy_start)
        else:
            needed = 1 + (position > cursor) + (position + length < len(target))
            if count + needed > DELTA_MAX_OPS:
                break
            if position > cursor:
                parts.append(struct.pack(">BI", _LIT, position - cursor))
                parts.append(view[cursor:position])
                count += 1
            copy_start, copy_end = offset, offset + length
            parts.append(struct.pack(">BII", _COPY, offset, length))
            count += 1
        cursor = position + length
    if cursor < len(target):
        parts.append(struct.pack(">BI", _LIT, len(target) - cursor))
        parts.append(view[cursor:])
        count += 1

    frame = b"".join([struct.pack(">4sI", _MAGIC, count)] + parts)
    size = len(frame) - 8
    # Bound gzip work on large literals and skip incompressible uploads after
    # a head+tail sample. The final decision always compares the complete streams.
    if not 1024 < size <= 512 * 1024:
        return frame
    if size > 8192:
        sample = frame[8:2056] + frame[-2048:]
        if len(gzip.compress(sample, compresslevel=1)) >= len(sample):
            return frame
    compressed = gzip.compress(frame[8:], compresslevel=1)
    if len(compressed) < size:
        return _MAGIC + b"\x01" + frame[5:8] + compressed
    return frame


def bounded_gunzip(data: bytes, limit: int) -> bytes:
    """Accept exactly one complete gzip member, with bounded output."""
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        plain = decoder.decompress(data, limit + 1)
    except zlib.error as exc:
        raise ValueError("invalid gzip data") from exc
    if len(plain) > limit:
        raise ValueError("gzip output exceeds limit")
    if not decoder.eof or decoder.unused_data:
        raise ValueError("truncated gzip data or trailing bytes")
    return plain


def decode_delta(base: bytes, patch: bytes, expected_len: int) -> bytes:
    if type(expected_len) is not int or not 0 <= expected_len <= DELTA_MAX_PLAIN_BYTES:
        raise ValueError("invalid delta output length")
    if len(patch) < 8 or patch[:4] != _MAGIC:
        raise ValueError("invalid delta header")
    if patch[4] & ~1:
        raise ValueError("unknown delta flags")
    count = int.from_bytes(patch[5:8], "big")
    if count > DELTA_MAX_OPS:
        raise ValueError("too many delta operations")
    stream = memoryview(patch)[8:]
    if patch[4] & 1:
        # Each op has at most nine metadata bytes. All literals combined
        # must fit the declared output, even for a highly compressible patch.
        stream = memoryview(bounded_gunzip(stream, expected_len + 9 * count))
    source = memoryview(base)
    parts = []
    pos = total = 0
    for _ in range(count):
        if pos >= len(stream):
            raise ValueError("truncated delta operation")
        tag = stream[pos]
        if tag == _COPY:
            if pos + 9 > len(stream):
                raise ValueError("truncated COPY")
            offset, size = struct.unpack_from(">II", stream, pos + 1)
            pos += 9
            if size == 0 or offset + size > len(source):
                raise ValueError("invalid COPY range")
            parts.append(source[offset:offset + size])
        elif tag == _LIT:
            if pos + 5 > len(stream):
                raise ValueError("truncated LIT")
            size = struct.unpack_from(">I", stream, pos + 1)[0]
            pos += 5
            if size == 0 or pos + size > len(stream):
                raise ValueError("invalid LIT length")
            parts.append(stream[pos:pos + size])
            pos += size
        else:
            raise ValueError("unknown delta operation")
        total += size
        if total > expected_len:
            raise ValueError("delta exceeds declared length")
    if pos != len(stream):
        raise ValueError("trailing delta bytes")
    if total != expected_len:
        raise ValueError("delta output length mismatch")
    return b"".join(parts)


class ServerDeltaCache:
    """LRU of verified plaintext, scoped to the authenticated caller."""

    def __init__(
        self,
        max_bytes=DEFAULT_SERVER_DELTA_MAX_MB * _MIB,
        max_entries=DEFAULT_SERVER_DELTA_MAX_ENTRIES,
        ttl_seconds=DEFAULT_SERVER_DELTA_TTL_SECONDS,
    ):
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds

    @classmethod
    def from_env(cls, environ=None):
        max_mb = _env_nonneg_int(
            PEER_DELTA_SERVER_MAX_MB_ENV, DEFAULT_SERVER_DELTA_MAX_MB, environ
        )
        max_entries = _env_nonneg_int(
            PEER_DELTA_SERVER_MAX_ENTRIES_ENV, DEFAULT_SERVER_DELTA_MAX_ENTRIES, environ
        )
        ttl_seconds = _env_nonneg_int(
            PEER_DELTA_SERVER_TTL_SECONDS_ENV, DEFAULT_SERVER_DELTA_TTL_SECONDS, environ
        )
        return cls(
            max_bytes=max_mb * _MIB,
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
        )

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0 and self.max_entries > 0 and self.ttl_seconds > 0

    def _expire(self, now):
        for key, (_, expires) in list(self._entries.items()):
            if expires <= now:
                self._bytes -= len(self._entries.pop(key)[0])

    def get(self, caller_id, sha256):
        key = caller_id, sha256
        with self._lock:
            self._expire(time.monotonic())
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, caller_id, sha256, plain):
        key = caller_id, sha256
        plain = bytes(plain)
        if len(plain) > self.max_bytes or self.max_entries <= 0 or self.ttl_seconds <= 0:
            return False
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            if key in self._entries:
                self._bytes -= len(self._entries.pop(key)[0])
            self._entries[key] = plain, now + self.ttl_seconds
            self._bytes += len(plain)
            while len(self._entries) > self.max_entries or self._bytes > self.max_bytes:
                _, (old, _) = self._entries.popitem(last=False)
                self._bytes -= len(old)
        return True


class ClientDeltaCache:
    """Only acknowledged baselines may be selected for a later request."""

    def __init__(
        self,
        max_bytes=DEFAULT_CLIENT_DELTA_MAX_MB * _MIB,
        max_per_key=DEFAULT_CLIENT_DELTA_MAX_PER_KEY,
    ):
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.max_bytes = max_bytes
        self.max_per_key = max_per_key
        self._stats = dict(hits=0, misses=0, fallbacks=0, plain_bytes=0, wire_bytes=0)

    @classmethod
    def from_env(cls, environ=None):
        max_mb = _env_nonneg_int(
            PEER_DELTA_CLIENT_MAX_MB_ENV, DEFAULT_CLIENT_DELTA_MAX_MB, environ
        )
        max_per_key = _env_nonneg_int(
            PEER_DELTA_CLIENT_MAX_PER_KEY_ENV, DEFAULT_CLIENT_DELTA_MAX_PER_KEY, environ
        )
        return cls(max_bytes=max_mb * _MIB, max_per_key=max_per_key)

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0 and self.max_per_key > 0

    @property
    def stats(self):
        with self._lock:
            return self._stats.copy()

    def _remove(self, key):
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._bytes -= len(entry[1])

    def acknowledge(self, node_id, selector, sha256, plain):
        group = node_id, selector
        key = group, sha256
        plain = bytes(plain)
        if len(plain) > self.max_bytes or self.max_per_key <= 0:
            return
        fingerprint = hashlib.sha256(plain[:_STRIDE]).digest()
        with self._lock:
            self._remove(key)
            others = [k for k in self._entries if k[0] == group]
            if len(others) >= self.max_per_key:
                self._remove(others[0])
            self._entries[key] = fingerprint, plain
            self._bytes += len(plain)
            while self._bytes > self.max_bytes:
                self._remove(next(iter(self._entries)))

    def _best_base(self, group, target):
        fingerprint = hashlib.sha256(target[:_STRIDE]).digest()
        with self._lock:
            candidates = [
                (key, self._entries[key]) for key in reversed(self._entries)
                if key[0] == group
            ]
        if not candidates:
            return None
        # Shared system prompts often have an identical first page. Break
        # ties by actual prefix length, then recency. Allow changing metadata
        # in the first page when none of the fingerprints match.
        same = [item for item in candidates if item[1][0] == fingerprint]
        choices = same or candidates
        view = memoryview(target)

        def prefix_length(item):
            _, (_, base) = item
            return _common(base, view, 0, 0, min(len(base), len(target)))

        key, (_, base) = choices[0] if len(choices) == 1 else max(choices, key=prefix_length)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
        return key[1], base

    def prepare(self, node_id, selector, plain, full_wire):
        """Return (base digest or None, body) and account for one logical upload."""
        candidate = self._best_base((node_id, selector), plain)
        digest = None
        wire = full_wire
        if candidate is not None:
            base_sha, base = candidate
            delta = encode_delta(base, plain)
            if len(delta) < DELTA_GAIN_RATIO * len(full_wire):
                digest, wire = base_sha, delta
        with self._lock:
            self._stats["hits" if digest is not None else "misses"] += 1
            self._stats["plain_bytes"] += len(plain)
            self._stats["wire_bytes"] += len(wire)
        return digest, wire

    def fallback(self, node_id, selector, base_sha, full_size):
        with self._lock:
            self._remove(((node_id, selector), base_sha))
            self._stats["fallbacks"] += 1
            self._stats["wire_bytes"] += full_size


def cacheable_plain(body: bytes, encoding: str) -> Optional[bytes]:
    if len(body) > DELTA_MAX_PLAIN_BYTES:
        return None
    if encoding == "gzip":
        try:
            body = bounded_gunzip(body, DELTA_MAX_PLAIN_BYTES)
        except ValueError:
            # Store is advisory. An invalid or oversized gzip still goes upstream.
            return None
    elif encoding not in ("", "identity"):
        return None
    if len(body) < DELTA_MIN_PLAIN_BYTES:
        return None
    return body


def upload_options(headers, query_string, raw_headers=None):
    """Select a cache partition without retaining a free-form URL or query."""
    fields = {}
    for name, value in headers if raw_headers is None else raw_headers:
        name = name.lower()
        if name == b"cache-control" and b"no-store" in value.lower():
            return None
        if name in fields and name in (
            b"content-type", b"content-encoding", b"content-length",
            b"x-peer-profile", b"x-peer-target-url", b"x-peer-subpath",
        ):
            return None
        fields[name] = value
    encoding = fields.get(b"content-encoding", b"").strip().lower()
    length = fields.get(b"content-length")
    if (
        b"transfer-encoding" in fields
        or encoding not in (b"", b"identity", b"gzip")
        or fields.get(b"content-type", b"").lower().startswith(b"multipart/")
    ):
        return None
    if length is not None:
        if not length.isdigit() or len(length) > 10 or int(length) > DELTA_MAX_PLAIN_BYTES:
            return None
        if encoding != b"gzip" and int(length) < DELTA_MIN_PLAIN_BYTES:
            return None
    # The loopback bridge strips transport headers and sets its own selector.
    forwarded = dict(headers)
    profile = forwarded.get(b"x-peer-profile")
    target = forwarded.get(b"x-peer-target-url")
    if bool(profile) == bool(target):
        return None
    if target:
        resource = b"\x00".join((target, forwarded.get(b"x-peer-subpath", b""), query_string))
        selector = "url:" + hashlib.sha256(resource).hexdigest()
    else:
        selector = profile.decode("latin-1")
    return selector, encoding.decode("ascii"), length is not None


@dataclass(frozen=True)
class DeltaUpload:
    plain: bytes
    sha256: str
    base_sha: Optional[str] = None
    patch: Optional[bytes] = None

    @classmethod
    def prepare(cls, cache, node_id, selector, chunks, encoding):
        body = b"".join(msg.get("body", b"") for msg in chunks)
        plain = cacheable_plain(body, encoding)
        if plain is None:
            return None
        base_sha, wire = cache.prepare(node_id, selector, plain, body)
        return cls(plain, hashlib.sha256(plain).hexdigest(), base_sha, wire if base_sha else None)

    def headers(self, original):
        version = DELTA_PROTOCOL_VERSION.encode("ascii")
        digest = [b"x-peer-delta-plain-sha256", self.sha256.encode("ascii")]
        if self.base_sha is None:
            return original + [[b"x-peer-delta-store", version], digest]
        headers = [
            pair for pair in original
            if pair[0] not in (b"content-type", b"content-encoding", b"content-length")
        ]
        return headers + [
            [b"content-type", b"application/octet-stream"],
            [b"x-peer-delta-mode", version],
            [b"x-peer-delta-base", self.base_sha.encode("ascii")],
            digest,
            [b"x-peer-delta-plain-len", str(len(self.plain)).encode("ascii")],
            [b"x-peer-delta-orig-content-type", dict(original).get(b"content-type", b"")],
        ]
