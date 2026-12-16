from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import os
import random
import struct
from types import SimpleNamespace

import pytest

from workspace_server import peer_delta
from workspace_server.peer_delta import (
    ClientDeltaCache,
    DELTA_MAX_OPS,
    DELTA_MAX_PLAIN_BYTES,
    ServerDeltaCache,
    bounded_gunzip,
    decode_delta,
    encode_delta,
)


def frame(count, stream, flags=0):
    return b"PXD1" + bytes([flags]) + count.to_bytes(3, "big") + stream


def copy_op(offset, length):
    return struct.pack(">BII", 1, offset, length)


def literal(data):
    return struct.pack(">BI", 2, len(data)) + data


def test_exact_wire_format_and_nonoverlapping_suffix():
    base = b"ABCXYZABC"
    assert encode_delta(base, base) == frame(1, copy_op(0, 9))
    assert encode_delta(base, b"") == frame(0, b"")
    assert encode_delta(b"", b"\x00\xff") == frame(1, literal(b"\x00\xff"))
    assert encode_delta(base, b"ABCABC") == frame(2, copy_op(0, 3) + copy_op(6, 3))
    assert encode_delta(base, b"ABCTABC") == frame(
        3, copy_op(0, 3) + literal(b"T") + copy_op(6, 3)
    )
    assert decode_delta(base, frame(2, copy_op(6, 3) + copy_op(0, 3)), 6) == b"ABCABC"


def test_anchor_extension_and_gzip():
    middle = os.urandom(128 * 1024)
    base = b"@old" + middle + b"OLD!"
    target = b"@new-value" + middle + b"NEW!"
    patch = encode_delta(base, target)
    assert patch == frame(
        5, copy_op(0, 1) + literal(b"new-value") + copy_op(4, len(middle))
        + literal(b"NEW") + copy_op(len(base) - 1, 1)
    )
    assert decode_delta(base, patch, len(target)) == target
    repeated = b"z" * 32768
    patch = encode_delta(base, repeated)
    assert patch[4] == 1 and len(patch) < 512
    assert gzip.decompress(patch[8:]) == literal(repeated)
    assert decode_delta(base, patch, len(repeated)) == repeated
    random_data = os.urandom(4096)
    assert encode_delta(b"", random_data) == frame(1, literal(random_data))


def test_anchor_search_resynchronizes_after_large_shift():
    common = os.urandom(750000)
    base = b"a" * 40000 + common + b"x"
    target = b"b" * 90000 + common + b"y"
    patch = encode_delta(base, target)
    assert len(patch) < 91000
    assert decode_delta(base, patch, len(target)) == target


def test_anchor_resync_handles_multiple_edits_with_large_shift():
    base = os.urandom(932 * 1024) + b"]}"
    target = (
        base[:10 * 1024]
        + os.urandom(6 * 1024)
        + base[14 * 1024:400 * 1024]
        + os.urandom(110)
        + base[400 * 1024 + 110:-2]
        + os.urandom(1024)
        + b"]}"
    )
    patch = encode_delta(base, target)
    assert len(patch) < 10 * 1024
    assert decode_delta(base, patch, len(target)) == target


def test_large_compressible_delta_uses_gzip_and_beats_full_gzip_wire():
    base = os.urandom(128 * 1024)
    code_tail = (
        b'{"line":"def process_event(payload): return payload.get(\'ok\')"}\n' * 1300
    )[:80 * 1024]
    target = base + code_tail
    patch = encode_delta(base, target)
    assert patch[4] == 1
    assert len(patch) < 4096
    assert decode_delta(base, patch, len(target)) == target

    cache = ClientDeltaCache()
    base_sha = hashlib.sha256(base).hexdigest()
    cache.acknowledge("peer", "named/agy", base_sha, base)
    full_gzip = gzip.compress(target, compresslevel=6)
    selected_base, wire = cache.prepare("peer", "named/agy", target, full_gzip)
    assert selected_base == base_sha
    assert wire == patch

    incompressible = base + os.urandom(80 * 1024)
    rand_patch = encode_delta(base, incompressible)
    assert rand_patch[4] == 0
    assert decode_delta(base, rand_patch, len(incompressible)) == incompressible


def test_round_trips_include_binary_edits_and_maximum_length():
    rng = random.Random(987)
    for size in (0, 1, 64, 4096, 32768, 65536, 196608, DELTA_MAX_PLAIN_BYTES):
        base = os.urandom(size)
        for _ in range(4):
            data = bytearray(base)
            for _ in range(rng.randint(1, 6)):
                offset = rng.randint(0, len(data))
                data[offset:offset + rng.randint(0, 800)] = os.urandom(rng.randint(0, 900))
            target = bytes(data[:DELTA_MAX_PLAIN_BYTES])
            patch = encode_delta(base, target)
            assert int.from_bytes(patch[5:8], "big") <= DELTA_MAX_OPS
            assert decode_delta(base, patch, len(target)) == target
    assert decode_delta(base, encode_delta(base, base), len(base)) == base


@pytest.mark.parametrize("size_mib", [8, 32])
def test_operation_budget_keeps_the_entire_literal_tail(size_mib):
    base = os.urandom(size_mib * 1024 * 1024)
    target = bytearray(base)
    # Each edit costs a literal and a copy. Reach the v1 op limit near the end.
    stride = len(base) // (DELTA_MAX_OPS // 2)
    for pos in range(1, len(base), stride):
        target[pos] ^= 1
    target[-1] ^= 1
    target = bytes(target)
    patch = encode_delta(base, target)
    assert int.from_bytes(patch[5:8], "big") == DELTA_MAX_OPS
    assert len(patch) < 32768
    assert decode_delta(base, patch, len(target)) == target


def test_adjacent_copy_ranges_merge(monkeypatch):
    monkeypatch.setattr(peer_delta, "_matches", lambda a, b: [(2, 0, 4), (6, 4, 5)])
    assert encode_delta(b"0123456789x", b"23456789x") == frame(1, copy_op(2, 9))


@pytest.mark.parametrize("patch, length", [
    (b"", 0),
    (b"PXD1\x00\x00\x00", 0),
    (b"PXD2" + bytes(4), 0),
    (frame(0, b"", 2), 0),
    (frame(DELTA_MAX_OPS + 1, b""), 0),
    (frame(0, b""), -1),
    (frame(0, b""), DELTA_MAX_PLAIN_BYTES + 1),
    (frame(1, b""), 1),
    (frame(1, b"\x03"), 0),
    (frame(1, b"\x01\x00"), 1),
    (frame(1, b"\x02"), 1),
    (frame(1, copy_op(0, 0)), 0),
    (frame(1, copy_op(2, 2)), 2),
    (frame(1, copy_op(2**32 - 1, 1)), 1),
    (frame(1, literal(b"")), 0),
    (frame(1, literal(b"xy")[:-1]), 2),
    (frame(1, literal(b"x") + b"junk"), 1),
    (frame(2, copy_op(0, 2) + literal(b"ab")), 3),
    (frame(1, literal(b"x")), 2),
    (frame(1, b"invalid", 1), 1),
    (frame(1, gzip.compress(literal(b"x"))[:-1], 1), 1),
    (frame(1, gzip.compress(literal(b"x")) + b"junk", 1), 1),
    (frame(1, gzip.compress(literal(b"x")) + gzip.compress(b""), 1), 1),
    (frame(1, gzip.compress(literal(b"x") + b"junk"), 1), 1),
])
def test_invalid_delta_is_rejected(patch, length):
    with pytest.raises(ValueError):
        decode_delta(b"abc", patch, length)


def test_gzip_limit_applies_to_both_plaintext_and_instruction_stream():
    bomb = gzip.compress(b"a" * (DELTA_MAX_PLAIN_BYTES + 1), compresslevel=1)
    with pytest.raises(ValueError, match="limit"):
        bounded_gunzip(bomb, DELTA_MAX_PLAIN_BYTES)
    with pytest.raises(ValueError, match="limit"):
        decode_delta(b"abc", frame(1, bomb, 1), 1)
    assert bounded_gunzip(gzip.compress(b"ok"), 2) == b"ok"


def test_server_lru_bytes_expiry_and_caller_isolation(monkeypatch):
    now = [10]
    monkeypatch.setattr(peer_delta, "time", SimpleNamespace(monotonic=lambda: now[0]))
    cache = ServerDeltaCache(max_entries=2, max_bytes=5, ttl_seconds=10)
    body = bytearray(b"aa")
    assert cache.put("alice", "a", body)
    body[0] = 0
    assert cache.get("bob", "a") is None
    now[0] += 1
    assert cache.put("bob", "b", b"bb")
    assert cache.get("alice", "a") == b"aa"
    assert cache.put("alice", "c", b"ccc")
    assert cache.get("bob", "b") is None
    now[0] = 20
    assert cache.get("alice", "a") is None
    assert cache.get("alice", "c") == b"ccc"
    assert cache.put("bob", "d", b"ddd")
    assert cache.get("alice", "c") is None
    assert cache.put("bob", "d", b"ddd")
    assert not cache.put("bob", "oversized", bytes(6))
    assert cache.get("bob", "d") == b"ddd"


def test_client_best_prefix_quota_and_fallback():
    chunk = 16384
    cache = ClientDeltaCache(max_bytes=chunk * 3, max_per_key=2)
    a = os.urandom(chunk)
    b = a[:4096] + os.urandom(chunk - 4096)
    c = os.urandom(chunk)
    assert cache.prepare("peer", "base", a, a) == (None, a)
    cache.acknowledge("peer", "base", "a", a)
    cache.acknowledge("peer", "base", "b", b)
    target = a + b"!"
    digest, patch = cache.prepare("peer", "base", target, target)
    assert digest == "a" and decode_delta(a, patch, len(target)) == target
    cache.acknowledge("peer", "base", "c", c)  # b was least recently used.
    assert cache.prepare("peer", "base", b, b)[0] is None
    assert cache.prepare("peer", "named/x", a, a)[0] is None
    assert cache.prepare("other", "base", a, a)[0] is None
    cache.fallback("peer", "base", "a", len(target))
    assert cache.prepare("peer", "base", a, a)[0] is None
    assert cache.prepare("peer", "base", c, c)[0] == "c"
    assert cache.stats == dict(
        hits=2, misses=5, fallbacks=1, plain_bytes=7 * chunk + 1,
        wire_bytes=5 * chunk + len(target) + len(patch) + 17,
    )
    for i in range(3):
        cache.acknowledge("other", str(i), str(i), a)
    assert cache.prepare("peer", "base", c, c)[0] is None


def test_gain_is_strictly_below_seventy_percent_of_original_wire_size():
    cache = ClientDeltaCache()
    base = b"x" * 32768
    cache.acknowledge("peer", "base", "x", base)
    target = base + b"123456"  # 8 + 9 + 5 + 6 = 28 bytes
    assert cache.prepare("peer", "base", target, bytes(40)) == (None, bytes(40))
    assert cache.prepare("peer", "base", target, bytes(41))[0] == "x"


def test_concurrent_cache_access():
    client = ClientDeltaCache()
    server = ServerDeltaCache(max_entries=8)

    def run(index):
        plain = bytes([index]) * 16384
        digest = hashlib.sha256(plain).hexdigest()
        server.put("a", digest, plain)
        client.acknowledge("a", "base", digest, plain)
        assert server.get("a", digest) in (None, plain)
        assert server.get("b", digest) is None
        base, wire = client.prepare("a", "base", plain, plain)
        if base:
            client.fallback("a", "base", base, len(plain))
        assert wire

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, range(64)))
    stats = client.stats
    assert stats["hits"] + stats["misses"] == 64
    assert stats["plain_bytes"] == 64 * 16384


def test_delta_cache_from_env_parsing_and_disable():
    srv_default = ServerDeltaCache.from_env({})
    assert (srv_default.max_bytes, srv_default.max_entries, srv_default.ttl_seconds) == (
        256 * 1024 * 1024, 32, 3600,
    )
    assert srv_default.enabled is True
    cli_default = ClientDeltaCache.from_env({})
    assert (cli_default.max_bytes, cli_default.max_per_key) == (128 * 1024 * 1024, 6)
    assert cli_default.enabled is True

    srv_custom = ServerDeltaCache.from_env({
        peer_delta.PEER_DELTA_SERVER_MAX_MB_ENV: " 128 ",
        peer_delta.PEER_DELTA_SERVER_MAX_ENTRIES_ENV: "64",
        peer_delta.PEER_DELTA_SERVER_TTL_SECONDS_ENV: "1800",
    })
    assert (srv_custom.max_bytes, srv_custom.max_entries, srv_custom.ttl_seconds) == (
        128 * 1024 * 1024, 64, 1800,
    )
    assert srv_custom.enabled is True

    cli_custom = ClientDeltaCache.from_env({
        peer_delta.PEER_DELTA_CLIENT_MAX_MB_ENV: "16",
        peer_delta.PEER_DELTA_CLIENT_MAX_PER_KEY_ENV: "10",
    })
    assert (cli_custom.max_bytes, cli_custom.max_per_key) == (16 * 1024 * 1024, 10)
    assert cli_custom.enabled is True

    srv_off = ServerDeltaCache.from_env({peer_delta.PEER_DELTA_SERVER_MAX_MB_ENV: "0"})
    assert srv_off.enabled is False
    assert srv_off.put("alice", "a" * 64, b"x" * 16384) is False

    cli_off = ClientDeltaCache.from_env({peer_delta.PEER_DELTA_CLIENT_MAX_MB_ENV: "0"})
    assert cli_off.enabled is False
    cli_off.acknowledge("peer", "base", "a" * 64, b"x" * 16384)
    assert cli_off.prepare("peer", "base", b"x" * 16384, b"x" * 16384)[0] is None

    srv_bad = ServerDeltaCache.from_env({
        peer_delta.PEER_DELTA_SERVER_MAX_MB_ENV: "-5",
        peer_delta.PEER_DELTA_SERVER_MAX_ENTRIES_ENV: "abc",
        peer_delta.PEER_DELTA_SERVER_TTL_SECONDS_ENV: " ",
    })
    assert (srv_bad.max_bytes, srv_bad.max_entries, srv_bad.ttl_seconds) == (
        256 * 1024 * 1024, 32, 3600,
    )
    cli_bad = ClientDeltaCache.from_env({
        peer_delta.PEER_DELTA_CLIENT_MAX_MB_ENV: "1.5",
        peer_delta.PEER_DELTA_CLIENT_MAX_PER_KEY_ENV: "-1",
    })
    assert (cli_bad.max_bytes, cli_bad.max_per_key) == (128 * 1024 * 1024, 6)
