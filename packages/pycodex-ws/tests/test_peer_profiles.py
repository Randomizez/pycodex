import asyncio
from contextlib import asynccontextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.testclient import TestClient
from websockets.exceptions import ConnectionClosedError, InvalidHandshake, InvalidStatusCode
from websockets.legacy.client import connect

from pycodex_router.client import RouterClient
from pycodex_router.protocol import decode, encode, parse_target, tunnel_url
from pycodex_router.server import create_app as create_router_app, create_tunnel_app
from responses_server.transport import encode_gemini_request_body
from tests.responses_server.fake_chat_completions_server import RunningASGITestServer
from workspace_server import WorkspaceStateStore, build_parser
from workspace_server import app as app_module
from workspace_server import peer_delta
from workspace_server.owned_process import run_owned_server
from workspace_server.peer_profiles import (
    PEER_BRIDGE_API_KEY_ENV, PeerLoopbackBridge, PeerProfileProvider,
)

from test_router import (
    client_target, eventually, ip_browser, login, serve, serve_router, verify_device, workspace_app,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _reset_peer_bridge_env(monkeypatch):
    monkeypatch.delenv("PYCODEX_PEER_BRIDGE_KEY", raising=False)


async def wait_async_snapshot(client, url, predicate, timeout=10.0):
    deadline = asyncio.get_running_loop().time() + timeout
    last = None
    while asyncio.get_running_loop().time() < deadline:
        resp = await client.get(url)
        assert resp.status_code == 200, resp.text
        last = resp.json()["snapshot"]
        if predicate(last):
            return last
        await asyncio.sleep(0.02)
    raise AssertionError("timed out waiting for snapshot; last={0!r}".format(last))


def build_cli_workspace_app(
    root_dir: Path,
    config_path: Path,
    workspace_id: str = "work",
    password=None,
    launch_profile=None,
    toolset=(),
    enable_board: bool = True,
):
    work_dir = root_dir / "project"
    work_dir.mkdir(parents=True, exist_ok=True)
    ws_cfg = root_dir / "workspaces.json"
    ws_cfg.write_text(
        json.dumps(
            {
                "workspaces": [
                    {
                        "id": workspace_id,
                        "work_dir": str(work_dir),
                        "state_path": str(root_dir / ("state." + workspace_id)),
                        "enable_board": enable_board,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    argv = [
        "--workspace-config",
        str(ws_cfg),
        "--config",
        str(config_path),
    ]
    if toolset is not None:
        argv.extend(["--toolset", *toolset])
    if launch_profile is not None:
        argv.extend(["--profile", launch_profile])
    if password is not None:
        argv.extend(["--password", password])
    args = build_parser().parse_args(argv)
    return app_module.build_app(args), ws_cfg, work_dir


@asynccontextmanager
async def serve_router_node(app, target: str, name: str, identity_key=None):
    """Start a workspace and verify it through the advertised router API."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    client = RouterClient(
        app,
        target,
        name,
        port,
        app.state.router_inventory,
        refresh_seconds=0.05,
        reconnect_seconds=0.05,
        identity_key=identity_key,
    )
    app.state.router_client = client
    async with serve(app, listener=listener) as local_url:
        await client.start()
        try:
            await eventually(lambda: client.connected)
            async with ip_browser(client.api_url) as admin:
                await login(admin)
                await verify_device(admin, client.node_id)
            yield client, local_url
        finally:
            await client.close()


@asynccontextmanager
async def _delta_tunnel(tmp_path):
    """Real HTTP loopback bridge, authenticated peers and a raw HTTP upstream."""
    received = []
    upstream = []
    stream_gate = asyncio.Event()

    async def endpoint(request):
        upstream.append((dict(request.headers), await request.body()))
        if request.url.path.endswith("/spoof"):
            return Response(b"provider error", status_code=428, headers={
                "X-Peer-Delta-Error": "miss", "X-Peer-Delta-Ack": "v1:forged",
                "X-Peer-Delta-Other": "internal",
            })
        if request.url.path.endswith("/failed"):
            return Response(b"unavailable", status_code=502)
        if request.url.path.endswith("/stream"):
            async def stream():
                yield b"data: first\n\n"
                await stream_gate.wait()
                yield b"data: last\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")
        return Response(b"data: ok\n\n", media_type="text/event-stream", headers={
            "X-Test-Method": request.method,
            "X-Test-Path": request.url.path,
            "X-Test-Query": request.url.query,
        })

    class RecordingProvider(PeerProfileProvider):
        async def _handle_peer_proxy(self, request):
            record = {
                "headers": dict(request.headers), "wire": await request.body(),
                "caller": request.scope.get("pycodex.peer_caller_id"),
            }
            received.append(record)
            response = await super()._handle_peer_proxy(request)
            record["status"] = response.status_code
            record["response"] = dict(response.headers)
            return response

    upstream_app = Starlette(routes=[
        Route("/{name:path}", endpoint, methods=["POST", "PUT", "PATCH", "DELETE"]),
    ])
    gate = create_router_app("router-password")
    async with serve(upstream_app) as url, serve_router(gate) as (_, target):
        config = tmp_path / "config.toml"
        config.write_text(
            'model = "native"\nmodel_provider = "local"\n'
            '[model_providers.local]\nbase_url = "' + url + '/v1"\n'
            '[profiles.agy]\nharness = "pyagy"\ncompat_api = "gemini"\n'
            'model = "gemini-3.1-pro-high"\nmodel_provider = "google"\n'
            '[profiles.agy.model_providers.google]\nbase_url = "' + url + '/v1beta"\n',
            encoding="utf-8",
        )
        provider = RecordingProvider(config)
        local_app, _ = workspace_app(tmp_path / "local")
        remote_app, _ = workspace_app(tmp_path / "remote", peer_provider=provider)
        async with serve_router_node(local_app, target, "caller") as (client, _), \
                serve_router_node(remote_app, target, "provider") as (remote, _):
            bridge = local_app.state.peer_bridge
            auth = {"Authorization": "Bearer " + os.environ[PEER_BRIDGE_API_KEY_ENV]}
            async with httpx.AsyncClient(headers=auth, trust_env=False, timeout=15) as http:
                yield SimpleNamespace(
                    http=http, bridge=bridge, client=client, remote=remote, provider=provider,
                    received=received, upstream=upstream, url=url, target=target,
                    stream_gate=stream_gate,
                )


@pytest.mark.parametrize("method,gzip_request", [
    ("POST", False), ("POST", True), ("PUT", False), ("PATCH", True),
])
async def test_peer_delta_multiturn_across_relay_and_direct(tmp_path, method, gzip_request):
    async with _delta_tunnel(tmp_path) as peers:
        client, remote = peers.client, peers.remote
        received, upstream = peers.received, peers.upstream
        selector = "named/agy" if gzip_request else "base"
        url = peers.bridge.url_for(remote.node_id, selector) + "/responses"
        headers = {"Content-Type": "application/json; charset=utf-8", "X-Peer-Delta-Mode": "forged"}
        if gzip_request:
            headers["Content-Encoding"] = "gzip"
        prompt = "上下文 " + os.urandom(65536).hex()
        history = [{"role": "user", "parts": [{"text": prompt}]}] if gzip_request else [
            {"role": "user", "content": prompt}
        ]
        previous = None
        wire_sizes = []
        for turn in range(4):
            payload = {"contents" if gzip_request else "input": history}
            plain = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            wire = encode_gemini_request_body(plain, gzip_request)
            digest = hashlib.sha256(plain).hexdigest()
            response = await peers.http.request(method, url, headers=headers, content=wire)
            assert response.status_code == 200 and response.content == b"data: ok\n\n"
            assert response.headers["x-test-method"] == method
            assert not any(h.startswith("x-peer-") for h in response.headers)
            assert len(received) == len(upstream) == turn + 1
            packet = received[-1]
            assert packet["caller"] == client.node_id
            assert packet["response"]["x-peer-delta-ack"] == "v1:" + digest
            assert packet["headers"]["x-peer-delta-plain-sha256"] == digest
            upstream_headers, body = upstream[-1]
            assert not any(h.startswith("x-peer-") for h in upstream_headers)
            assert upstream_headers["content-type"] == headers["Content-Type"]
            if turn == 0:
                assert packet["headers"]["x-peer-delta-store"] == "v1"
                assert "x-peer-delta-mode" not in packet["headers"]
                assert packet["wire"] == wire == body
                if gzip_request:
                    assert upstream_headers["content-encoding"] == "gzip"
                    assert gzip.decompress(body) == plain
                await eventually(lambda: bool(client._direct_runtime.pools.get(remote.node_id)))
            else:
                assert client._direct_runtime.route_status[remote.node_id] == {"mode": "direct"}
                assert packet["headers"]["x-peer-delta-mode"] == "v1"
                assert packet["headers"]["x-peer-delta-base"] == previous
                assert packet["headers"]["content-type"] == "application/octet-stream"
                assert "content-encoding" not in packet["headers"]
                assert packet["wire"].startswith(b"PXD1")
                assert len(packet["wire"]) < len(wire) // 100
                assert "content-encoding" not in upstream_headers
                assert body == plain
            wire_sizes.append(len(packet["wire"]))
            previous = digest
            if gzip_request:
                call = {"name": "search_web", "args": {"query": str(turn)}}
                result = {"name": "search_web", "response": {"answer": "结果 " + str(turn)}}
                history.extend([
                    {"role": "model", "parts": [{"functionCall": call}]},
                    {"role": "user", "parts": [{"functionResponse": result}]},
                ])
            else:
                history.extend([
                    {"type": "function_call", "call_id": str(turn), "name": "exec", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": str(turn), "output": "结果 " + str(turn)},
                ])
        stats = peers.bridge._delta_cache.stats
        assert (stats["misses"], stats["hits"], stats["fallbacks"]) == (1, 3, 0)
        assert stats["wire_bytes"] == sum(wire_sizes)


async def test_peer_delta_large_upload_after_half_hour(tmp_path, monkeypatch):
    now = 0
    monkeypatch.setattr(peer_delta, "time", SimpleNamespace(monotonic=lambda: now))
    async with _delta_tunnel(tmp_path) as peers:
        node_id = peers.remote.node_id
        url = peers.bridge.url_for(node_id, "named/agy") + "/generateContent"
        base = b"A" * (12 * 1024 * 1024)
        target = base + os.urandom(160 * 1024)
        assert (await peers.http.post(url, content=base)).status_code == 200
        await eventually(lambda: bool(peers.client._direct_runtime.pools.get(node_id)))

        now += 30 * 60
        assert (await peers.http.post(url, content=target)).status_code == 200
        assert peers.client._direct_runtime.route_status[node_id] == {"mode": "direct"}
        assert len(peers.received) == len(peers.upstream) == 2
        first, second = peers.received
        assert first["headers"]["x-peer-delta-store"] == "v1"
        assert second["headers"]["x-peer-delta-mode"] == "v1"
        assert second["headers"]["x-peer-delta-plain-len"] == str(len(target))
        assert second["wire"].startswith(b"PXD1")
        assert 64 * 1024 < len(second["wire"]) < len(target) // 50
        assert second["response"]["x-peer-delta-ack"] == "v1:" + hashlib.sha256(target).hexdigest()
        assert peers.upstream[-1][1] == target
        assert peers.bridge._delta_cache.stats["fallbacks"] == 0


@pytest.mark.parametrize("method,gzipped", [
    ("POST", True), ("PUT", False), ("PATCH", True),
])
async def test_target_url_auto_delta_and_fallback(tmp_path, method, gzipped):
    async with _delta_tunnel(tmp_path) as peers:
        headers = [
            ("X-Peer-Target-Url", peers.url + "/free?tenant=one"),
            ("X-Peer-Subpath", "/resource"),
            ("Authorization", "Bearer caller-value"),
            ("Cookie", "cookie=value"),
            ("Content-Type", "application/octet-stream"),
            ("If-Match", '"revision"'),
        ]
        if gzipped:
            headers.append(("Content-Encoding", "gzip"))
        prefix = os.urandom(65000)
        for turn in range(4):
            if turn == 2:
                peers.provider._delta_cache = peer_delta.ServerDeltaCache()
            plain = prefix + bytes([turn])
            wire = encode_gemini_request_body(plain, gzipped)
            status, hdrs, result = await peers.client.peer_request(
                peers.remote.node_id, method, "/api/peer-proxy", headers=headers,
                body=wire, query_string="version=2",
            )
            assert status == 200 and result == b"data: ok\n\n"
            assert dict(hdrs)["x-test-method"] == method
            assert dict(hdrs)["x-test-path"] == "/free/resource"
            assert dict(hdrs)["x-test-query"] == "tenant=one&version=2"
            assert not any(k.startswith("x-peer-delta-") for k, _ in hdrs)
            assert len(peers.upstream) == turn + 1
            upstream, body = peers.upstream[-1]
            assert not any(k.startswith("x-peer-") for k in upstream)
            assert upstream["authorization"] == "Bearer caller-value"
            assert upstream["cookie"] == "cookie=value"
            assert upstream["if-match"] == '"revision"'
            assert upstream["content-type"] == "application/octet-stream"
            packet = peers.received[-1]
            if turn in (0, 2):
                assert packet["headers"]["x-peer-delta-store"] == "v1"
                assert body == wire == packet["wire"]
                assert upstream.get("content-encoding") == ("gzip" if gzipped else None)
            else:
                assert packet["headers"]["x-peer-delta-mode"] == "v1"
                assert len(packet["wire"]) < 64 and body == plain
                assert "content-encoding" not in upstream
            if turn == 0:
                await eventually(lambda: bool(peers.client._direct_runtime.pools.get(peers.remote.node_id)))
        assert [r["status"] for r in peers.received] == [200, 200, 428, 200, 200]
        assert peers.received[2]["response"]["x-peer-delta-error"] == "miss"


async def test_generic_peer_forward_partitions_targets_and_shares_buffered_baselines(tmp_path):
    async with _delta_tunnel(tmp_path) as peers:
        base = os.urandom(40000)
        node = peers.remote.node_id
        url = (peers.url + "/service").encode()

        async def call(target, subpath, query, body, extra=()):
            headers = [
                (b"x-peer-target-url", target),
                (b"x-peer-subpath", subpath),
                (b"content-length", str(len(body)).encode()),
                (b"content-type", b"application/merge-patch+json"),
            ] + list(extra)
            scope = {
                "type": "http", "scheme": "http", "method": "PATCH",
                "path": "/api/peer-proxy", "headers": headers, "query_string": query,
            }
            chunks = iter([
                {"type": "http.request", "body": body[:8192], "more_body": True},
                {"type": "http.request", "body": body[8192:], "more_body": False},
            ])
            events = []

            async def receive():
                event = next(chunks, None)
                if event is None:
                    await asyncio.Future()
                return event

            async def send(event):
                events.append(event)

            await peers.client.forward_peer(node, scope, receive, send)
            assert [e["type"] for e in events].count("http.response.start") == 1
            assert not any(k.startswith(b"x-peer-delta-") for k, _ in events[0]["headers"])
            assert not events[-1].get("more_body")
            assert b"".join(e.get("body", b"") for e in events) == b"data: ok\n\n"
            assert peers.upstream[-1][1] == body
            return peers.received[-1]["headers"]

        assert "x-peer-delta-store" in await call(url, b"/a", b"id=1", base)
        for target, path, query in (
            (url + b"2", b"/a", b"id=1"), (url, b"/b", b"id=1"), (url, b"/a", b"id=2"),
        ):
            assert "x-peer-delta-store" in await call(target, path, query, base)
        extra = [(b"cache-control", b"no-store")]
        bypass = await call(url, b"/a", b"id=1", base, extra)
        assert not any(k.startswith("x-peer-delta-") for k in bypass)
        sent = await call(url, b"/a", b"id=1", base + b"!")
        assert sent["x-peer-delta-mode"] == "v1"
        assert peers.upstream[-1][0]["content-type"] == "application/merge-patch+json"
        assert int(peers.upstream[-1][0]["content-length"]) == len(base) + 1
        # The buffered and streaming APIs share confirmed baselines.
        status, headers, _ = await peers.client.peer_request(
            node, "PATCH", "/api/peer-proxy",
            [(b"x-peer-target-url", url), (b"x-peer-subpath", b"/a")],
            base + b"!!", b"id=1",
        )
        assert status == 200 and not any(k.startswith("x-peer-delta-") for k, _ in headers)
        assert peers.received[-1]["headers"]["x-peer-delta-mode"] == "v1"


async def test_generic_peer_forward_keeps_streaming_and_strips_auto_delta_headers(tmp_path):
    async with _delta_tunnel(tmp_path) as peers:
        node = peers.remote.node_id
        headers = [(b"x-peer-target-url", (peers.url + "/stream").encode())]
        base = os.urandom(32768)
        peers.stream_gate.set()
        result = await peers.client.peer_request(
            node, "PUT", "/api/peer-proxy", headers, base,
        )
        assert result[0] == 200 and result[2] == b"data: first\n\ndata: last\n\n"
        peers.stream_gate.clear()
        target = base + b"delta"
        scope = {
            "type": "http", "scheme": "http", "method": "PUT",
            "path": "/api/peer-proxy", "headers": headers, "query_string": b"",
        }
        request = iter([{"type": "http.request", "body": target, "more_body": False}])
        events = []

        async def receive():
            event = next(request, None)
            if event is None:
                await asyncio.Future()
            return event

        async def send(event):
            events.append(event)
            if event.get("body") == b"data: first\n\n":
                peers.stream_gate.set()

        try:
            await asyncio.wait_for(peers.client.forward_peer(node, scope, receive, send), 5)
        finally:
            peers.stream_gate.set()
        assert peers.received[-1]["headers"]["x-peer-delta-mode"] == "v1"
        assert not any(k.startswith(b"x-peer-delta-") for k, _ in events[0]["headers"])
        assert [e["body"] for e in events if e.get("body")] == [
            b"data: first\n\n", b"data: last\n\n",
        ]
        assert peers.upstream[-1][1] == target
        assert scope["headers"] == headers == [(b"x-peer-target-url", (peers.url + "/stream").encode())]


async def test_generic_peer_request_replays_only_a_peer_rejection(monkeypatch):
    import pycodex_router.client as router

    client = SimpleNamespace(connected=True)
    headers = [("X-Peer-Target-Url", "https://example.invalid/items")]
    base = os.urandom(20000)
    changed = base + b"!"
    wires = []

    async def forward(_client, _node, scope, receive, send):
        body = b"".join(await _bridge_chunks(receive))
        wires.append((dict(scope["headers"]), body))
        if len(wires) in (2, 4):
            if len(wires) == 2:
                await send({
                    "type": "http.response.start", "status": 428,
                    "headers": [(b"x-peer-delta-error", b"miss")],
                })
            error = OSError("committed drop")
            error.committed = True
            raise error
        ack = b"v1:" + hashlib.sha256(body).hexdigest().encode("ascii")
        await send({
            "type": "http.response.start", "status": 200,
            "headers": [(b"x-peer-delta-ack", ack)],
        })
        await send({"type": "http.response.body", "body": b"ok"})

    monkeypatch.setattr(router, "forward_peer_wire", forward)
    for body in (base, changed):
        assert await router.peer_http_request(
            client, "a" * 52, "PATCH", "/api/peer-proxy", headers, body,
        ) == (200, [], b"ok")
    with pytest.raises(OSError, match="committed drop"):
        await router.peer_http_request(
            client, "a" * 52, "PATCH", "/api/peer-proxy", headers, changed + b"?",
        )
    assert len(wires) == 4 and wires[0][1] == base and wires[2][1] == changed
    assert [h.get(b"x-peer-delta-mode") for h, _ in wires] == [None, b"v1", None, b"v1"]
    assert client._delta_cache.stats["fallbacks"] == 1


@pytest.mark.parametrize("error", ["miss", "invalid", "hash_mismatch"])
async def test_peer_delta_rejected_once_replays_original_gzip_and_recovers(
    tmp_path, monkeypatch, error,
):
    async with _delta_tunnel(tmp_path) as peers:
        http, received, upstream = peers.http, peers.received, peers.upstream
        url = peers.bridge.url_for(peers.remote.node_id, "named/agy") + "/generate"
        headers = {"Content-Type": "application/json", "Content-Encoding": "gzip"}
        base = os.urandom(32000)
        raw = gzip.compress(base)
        assert (await http.post(url, headers=headers, content=raw)).status_code == 200
        encode = peer_delta.encode_delta

        def corrupt(old, new):
            patch = bytearray(encode(old, new))
            patch[0 if error == "invalid" else -1] ^= 1
            return bytes(patch)

        if error == "miss":
            peers.provider._delta_cache = peer_delta.ServerDeltaCache()
        else:
            monkeypatch.setattr(peer_delta, "encode_delta", corrupt)
        second = base + b"tool-result"
        wire = gzip.compress(second)
        response = await http.post(url, headers=headers, content=wire)
        assert response.status_code == 200 and response.content == b"data: ok\n\n"
        assert not any(h.startswith("x-peer-") for h in response.headers)
        assert [r["status"] for r in received] == [200, 428, 200]
        assert received[1]["response"]["x-peer-delta-error"] == error
        assert received[2]["headers"]["x-peer-delta-store"] == "v1"
        assert received[2]["wire"] == wire
        assert [body for _, body in upstream] == [raw, wire]
        monkeypatch.setattr(peer_delta, "encode_delta", encode)
        final = second + b"-more"
        assert (await http.post(url, headers=headers, content=gzip.compress(final))).status_code == 200
        assert len(received) == 4 and len(upstream) == 3
        assert received[-1]["headers"]["x-peer-delta-base"] == hashlib.sha256(second).hexdigest()
        assert upstream[-1][1] == final
        stats = peers.bridge._delta_cache.stats
        assert stats["fallbacks"] == 1
        assert stats["wire_bytes"] == sum(len(packet["wire"]) for packet in received)


async def test_peer_delta_rejects_upstream_control_headers_and_never_replays_its_428(tmp_path):
    async with _delta_tunnel(tmp_path) as peers:
        http, received, upstream = peers.http, peers.received, peers.upstream
        url = peers.bridge.url_for(peers.remote.node_id, "base")
        base = os.urandom(25000)
        assert (await http.post(url + "/failed", content=base)).status_code == 502
        assert "x-peer-delta-ack" not in received[0]["response"]
        assert (await http.post(url + "/ok", content=base)).status_code == 200
        assert received[1]["headers"]["x-peer-delta-store"] == "v1"
        response = await http.post(url + "/spoof", content=base + b"!")
        assert response.status_code == 428 and response.content == b"provider error"
        assert not any(h.startswith("x-peer-") for h in response.headers)
        assert received[-1]["headers"]["x-peer-delta-mode"] == "v1"
        assert "x-peer-delta-error" not in received[-1]["response"]
        assert "x-peer-delta-other" not in received[-1]["response"]
        assert len(received) == len(upstream) == 3
        assert peers.bridge._delta_cache.stats["fallbacks"] == 0
        assert "content-type" not in upstream[-1][0]


async def test_peer_delta_concurrent_sessions_and_target_url_caller_isolation(tmp_path):
    async with _delta_tunnel(tmp_path) as peers:
        client, remote = peers.client, peers.remote
        received, upstream = peers.received, peers.upstream
        endpoint = peers.bridge.url_for(remote.node_id, "base") + "/responses"
        prefix = os.urandom(4096)
        sessions = [prefix + os.urandom(20000) for _ in range(4)]
        for marker in (b"", b"append"):
            results = await asyncio.gather(*(
                peers.http.post(endpoint, content=base + marker) for base in sessions
            ))
            assert all(r.status_code == 200 for r in results)
            assert {body for _, body in upstream[-4:]} == {base + marker for base in sessions}
        assert peers.bridge._delta_cache.stats["hits"] == 4
        assert {r["caller"] for r in received} == {client.node_id}
        base = sessions[0] + b"append"
        new = base + b"!"
        digest = hashlib.sha256(new).hexdigest()
        headers = [
            ("X-Peer-Target-Url", peers.url + "/target"),
            ("Content-Type", "application/octet-stream"),
            ("X-Peer-Delta-Mode", "v1"),
            ("X-Peer-Delta-Base", hashlib.sha256(base).hexdigest()),
            ("X-Peer-Delta-Plain-Sha256", digest),
            ("X-Peer-Delta-Plain-Len", str(len(new))),
            ("X-Peer-Delta-Orig-Content-Type", "application/json"),
            ("X-Peer-Caller-Id", client.node_id),
        ]
        patch = peer_delta.encode_delta(base, new)
        other_app, _ = workspace_app(tmp_path / "other")
        async with serve_router_node(other_app, peers.target, "other") as (other, _):
            status, hdrs, _ = await other.peer_request(
                remote.node_id, "POST", "/api/peer-proxy", headers, patch,
            )
            assert status == 428 and dict(hdrs)["x-peer-delta-error"] == "miss"
            assert received[-1]["caller"] == other.node_id
            assert len(upstream) == 8
        status, hdrs, _ = await client.peer_request(
            remote.node_id, "POST", "/api/peer-proxy", headers, patch,
        )
        assert status == 200 and dict(hdrs)["x-peer-delta-ack"] == "v1:" + digest
        assert len(upstream) == 9 and upstream[-1][1] == new
        assert upstream[-1][0]["content-type"] == "application/json"


async def test_peer_delta_legacy_provider_without_ack_keeps_original_body(tmp_path, monkeypatch):
    async def legacy(request, url, headers, timeout, redirects, ports):
        return await peers.provider._execute_upstream_proxy(
            request.method, url, headers, await request.body(), timeout, redirects, ports,
        )

    async with _delta_tunnel(tmp_path) as peers:
        monkeypatch.setattr(peers.provider, "_proxy_body", legacy)
        url = peers.bridge.url_for(peers.remote.node_id, "base") + "/responses"
        base = os.urandom(32768)
        for turn in range(3):
            wire = gzip.compress(base + bytes([turn]))
            response = await peers.http.post(url, headers={"Content-Encoding": "gzip"}, content=wire)
            assert response.status_code == 200
            assert peers.received[-1]["headers"]["x-peer-delta-store"] == "v1"
            assert peers.upstream[-1][1] == wire
            assert not any(h.startswith("x-peer-") for h in peers.upstream[-1][0])
            status, hdrs, _ = await peers.client.peer_request(
                peers.remote.node_id, "PUT", "/api/peer-proxy",
                [("X-Peer-Target-Url", peers.url + "/legacy"), ("Content-Encoding", "gzip")],
                wire,
            )
            assert status == 200 and not any(k.startswith("x-peer-") for k, _ in hdrs)
            assert peers.received[-1]["headers"]["x-peer-delta-store"] == "v1"
            assert peers.upstream[-1][1] == wire
        assert peers.bridge._delta_cache.stats["misses"] == len(peers.upstream) == 6


async def test_peer_delta_bad_store_is_advisory_and_bad_mode_stops_before_upstream(tmp_path):
    async with _delta_tunnel(tmp_path) as peers:
        url = peers.url + "/target"
        target = [("X-Peer-Target-Url", url)]
        plain = os.urandom(peer_delta.DELTA_MIN_PLAIN_BYTES)
        digest = hashlib.sha256(plain).hexdigest()

        async def post(extra, body):
            status, headers, _ = await peers.client.peer_request(
                peers.remote.node_id, "POST", "/api/peer-proxy", target + extra, body,
            )
            return status, dict(headers)

        store = [("X-Peer-Delta-Store", "v1"), ("X-Peer-Delta-Plain-Sha256", digest)]
        bomb = gzip.compress(bytes(peer_delta.DELTA_MAX_PLAIN_BYTES + 1), compresslevel=1)
        for body, encoding in (
            (plain[:-1], ""), (plain + b"!", ""), (b"broken", "gzip"),
            (bomb, "gzip"), (plain, "br"),
        ):
            status, headers = await post(store + [("Content-Encoding", encoding)], body)
            assert status == 200 and "x-peer-delta-ack" not in headers
            assert peers.upstream[-1][1] == body
            assert not any(h.startswith("x-peer-") for h in peers.upstream[-1][0])
        status, headers = await post(store, plain)
        assert status == 200 and headers["x-peer-delta-ack"] == "v1:" + digest
        assert peers.provider._delta_cache.get(peers.client.node_id, digest) == plain
        delta = {
            "Content-Type": "application/octet-stream", "X-Peer-Delta-Mode": "v1",
            "X-Peer-Delta-Base": digest, "X-Peer-Delta-Plain-Sha256": digest,
            "X-Peer-Delta-Plain-Len": str(len(plain)),
            "X-Peer-Delta-Orig-Content-Type": "application/json",
        }
        for key, value in (
            ("X-Peer-Delta-Mode", "v2"), ("X-Peer-Delta-Base", "invalid"),
            ("X-Peer-Delta-Plain-Sha256", "g" * 64), ("X-Peer-Delta-Plain-Len", "-1"),
            ("X-Peer-Delta-Plain-Len", str(peer_delta.DELTA_MAX_PLAIN_BYTES + 1)),
            ("X-Peer-Delta-Plain-Len", str(len(plain)).zfill(11)),
            ("X-Peer-Delta-Plain-Len", "bad"),
            ("X-Peer-Delta-Orig-Content-Type", "a\r\nb"), ("Content-Encoding", "gzip"),
            ("X-Peer-Delta-Store", "v1"),
        ):
            malformed = dict(delta)
            malformed[key] = value
            status, headers = await post(
                list(malformed.items()), peer_delta.encode_delta(plain, plain),
            )
            assert status == 428 and headers["x-peer-delta-error"] == "invalid"
        assert len(peers.upstream) == 6


async def test_peer_delta_legacy_router_namespace(tmp_path):
    async with _delta_tunnel(tmp_path) as peers:
        from pycodex_router.direct import stop_direct_runtime
        await stop_direct_runtime(peers.client)
        peers.client._router_supports_direct = False
        dispatch = peers.remote._dispatch_opening

        async def legacy_opening(channel, opening):
            opening.pop("peer_caller_id", None)
            await dispatch(channel, opening)

        peers.remote._dispatch_opening = legacy_opening
        base = os.urandom(18000)
        url = peers.bridge.url_for(peers.remote.node_id, "base") + "/legacy"
        for body in (base, base + b"1"):
            assert (await peers.http.post(url, content=body)).status_code == 200
            assert peers.received[-1]["caller"] is None
            assert peers.upstream[-1][1] == body
        assert peers.bridge._delta_cache.stats["hits"] == 1
        digest = hashlib.sha256(base).hexdigest()
        assert peers.provider._delta_cache.get("__relay__", digest) == base
        assert peers.provider._delta_cache.get(peers.client.node_id, digest) is None


async def _bridge_post(bridge, body, extra=(), method="POST"):
    path = "/p/" + "a" * 52 + "/base/upload"
    scope = {
        "type": "http", "method": method, "path": path,
        "headers": [
            (b"authorization", ("Bearer " + os.environ[PEER_BRIDGE_API_KEY_ENV]).encode()),
            (b"content-length", str(len(body)).encode()),
        ] + list(extra),
    }
    messages = iter([
        {"type": "http.request", "body": body[:100], "more_body": True},
        {"type": "http.request", "body": body[100:], "more_body": False},
    ])
    sent = []

    async def receive():
        msg = next(messages, None)
        if msg is None:
            await asyncio.Future()
        return msg

    async def send(event):
        sent.append(event)

    await bridge._asgi_app(scope, receive, send)
    assert [event["type"] for event in sent] == ["http.response.start", "http.response.body"]
    assert not any(k.startswith(b"x-peer-") for k, _ in sent[0]["headers"])
    return sent[0]["status"], sent[1]["body"]


async def _bridge_chunks(receive):
    chunks = []
    while True:
        msg = await receive()
        chunks.append(msg["body"])
        if not msg["more_body"]:
            return chunks


async def test_peer_delta_bypass_leaves_original_upload_untouched(monkeypatch):
    import workspace_server.peer_profiles as peer_mod

    client = SimpleNamespace(connected=True, loop=asyncio.get_running_loop())
    bridge = PeerLoopbackBridge(lambda: client)
    forwarded = []

    async def forward(_client, _node, scope, receive, send):
        chunks = await _bridge_chunks(receive)
        forwarded.append((dict(scope["headers"]), chunks))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    monkeypatch.setattr(peer_mod, "forward_peer_wire", forward)
    plain = b"x" * 32768
    too_large = bytes(peer_delta.DELTA_MAX_PLAIN_BYTES + 1)
    for method, headers, body in (
        ("DELETE", [], plain),
        ("POST", [], plain[:16383]),
        ("POST", [], too_large),
        ("POST", [(b"content-encoding", b"gzip")], gzip.compress(too_large, compresslevel=1)),
        ("POST", [(b"content-encoding", b"gzip")], b"invalid"),
        ("POST", [(b"content-encoding", b"br")], plain),
        ("POST", [(b"cache-control", b"no-store")], plain),
        ("POST", [(b"transfer-encoding", b"chunked")], plain),
        ("POST", [(b"content-type", b"multipart/form-data")], plain),
    ):
        assert await _bridge_post(bridge, body, headers, method) == (200, b"ok")
        sent, chunks = forwarded[-1]
        assert not any(k.startswith(b"x-peer-delta-") for k in sent)
        assert b"".join(chunks) == body
        assert sent.get(b"content-encoding") == dict(headers).get(b"content-encoding")
        if body is too_large or (b"transfer-encoding", b"chunked") in headers:
            assert chunks == [body[:100], body[100:]]
    assert bridge._delta_cache.stats["plain_bytes"] == 0


@pytest.mark.parametrize("size", [peer_delta.DELTA_MIN_PLAIN_BYTES, peer_delta.DELTA_MAX_PLAIN_BYTES])
async def test_peer_delta_one_fallback_independent_of_offline_budget(monkeypatch, size):
    import workspace_server.peer_profiles as peer_mod

    client = SimpleNamespace(connected=True, loop=asyncio.get_running_loop())
    bridge = PeerLoopbackBridge(lambda: client)
    base = b"x" * size
    digest = hashlib.sha256(base).hexdigest()
    bridge._delta_cache.acknowledge("a" * 52, "base", digest, base)
    seen = []
    offline = size == peer_delta.DELTA_MIN_PLAIN_BYTES

    async def forward(_client, _node, scope, receive, send):
        chunks = await _bridge_chunks(receive)
        seen.append((dict(scope["headers"]), b"".join(chunks)))
        if b"x-peer-delta-store" in seen[-1][0]:
            assert chunks == [base[:100], base[100:]]
        if offline and len(seen) == 1:
            status, control = 503, [b"x-pycodex-peer-tunnel-error", b"unavailable"]
        else:
            status, control = 428, [b"x-peer-delta-error", b"miss"]
        await send({"type": "http.response.start", "status": status, "headers": [control]})
        await send({"type": "http.response.body", "body": str(len(seen)).encode()})

    monkeypatch.setattr(peer_mod, "forward_peer_wire", forward)
    monkeypatch.setattr(peer_mod, "_PEER_OFFLINE_RETRY_DELAYS", (0,) if offline else ())
    assert await _bridge_post(bridge, base) == (428, b"3" if offline else b"2")
    assert len(seen) == 2 + int(offline)
    for headers, wire in seen[:-1]:
        assert headers[b"x-peer-delta-mode"] == b"v1" and wire.startswith(b"PXD1")
    assert seen[-1][0][b"x-peer-delta-store"] == b"v1" and seen[-1][1] == base
    assert bridge._delta_cache.stats["fallbacks"] == 1
    assert bridge._delta_cache.prepare("a" * 52, "base", base, base)[0] is None


async def test_peer_delta_committed_drop_and_untrusted_ack(monkeypatch):
    import workspace_server.peer_profiles as peer_mod

    client = SimpleNamespace(connected=True, loop=asyncio.get_running_loop())
    bridge = PeerLoopbackBridge(lambda: client)
    base = b"z" * 32768
    digest = hashlib.sha256(base).hexdigest()
    modes = []

    async def forward(_client, _node, scope, receive, send):
        chunks = await _bridge_chunks(receive)
        modes.append(dict(scope["headers"]).get(b"x-peer-delta-mode"))
        if len(modes) == 4:
            error = OSError("connection lost after open.ack")
            error.committed = True
            raise error
        assert b"".join(chunks) == base
        status = 502 if len(modes) == 2 else 200
        ack = b"v1:" + (b"0" * 64 if len(modes) == 1 else digest.encode())
        await send({
            "type": "http.response.start", "status": status,
            "headers": [[b"x-peer-delta-ack", ack]],
        })
        await send({"type": "http.response.body", "body": b"ok"})

    monkeypatch.setattr(peer_mod, "forward_peer_wire", forward)
    monkeypatch.setattr(peer_mod, "_PEER_OFFLINE_RETRY_DELAYS", (0, 0))
    for status in (200, 502, 200, 503):
        assert (await _bridge_post(bridge, base))[0] == status
    assert modes == [None, None, None, b"v1"]
    assert bridge._delta_cache.stats["fallbacks"] == 0


async def test_peer_delta_428_disconnect_mid_body_falls_back_and_evicts_stale_base(monkeypatch):
    import workspace_server.peer_profiles as peer_mod

    client = SimpleNamespace(connected=True, loop=asyncio.get_running_loop())
    bridge = PeerLoopbackBridge(lambda: client)
    base = b"m" * 32768
    stale_sha = hashlib.sha256(base).hexdigest()
    bridge._delta_cache.acknowledge("a" * 52, "base", stale_sha, base)
    target = base + b"-turn2"
    seen = []

    async def forward(_client, _node, scope, receive, send):
        chunks = await _bridge_chunks(receive)
        hdrs = dict(scope["headers"])
        seen.append((hdrs, b"".join(chunks)))
        if len(seen) == 1:
            await send({
                "type": "http.response.start",
                "status": 428,
                "headers": [[b"x-peer-delta-error", b"miss"]],
            })
            err = OSError("tunnel dropped before 428 body")
            err.committed = True
            raise err
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"recovered"})

    monkeypatch.setattr(peer_mod, "forward_peer_wire", forward)
    monkeypatch.setattr(peer_mod, "_PEER_OFFLINE_RETRY_DELAYS", ())
    assert await _bridge_post(bridge, target) == (200, b"recovered")
    assert len(seen) == 2
    assert seen[0][0][b"x-peer-delta-mode"] == b"v1"
    assert seen[0][1].startswith(b"PXD1")
    assert b"x-peer-delta-mode" not in seen[1][0]
    assert seen[1][0][b"x-peer-delta-store"] == b"v1"
    assert seen[1][1] == target
    assert bridge._delta_cache.stats["fallbacks"] == 1
    assert bridge._delta_cache.prepare("a" * 52, "base", target, target)[0] is None


async def test_peer_delta_env_vars_configure_and_disable_client_and_server(tmp_path, monkeypatch):
    import workspace_server.peer_profiles as peer_mod

    # Bridge with no router_client does not crash when reading _delta_cache.
    disconnected_bridge = PeerLoopbackBridge(lambda: None)
    assert disconnected_bridge._delta_cache is None

    # Client cache disabled via env skips buffering, hashing, and Store headers.
    with monkeypatch.context() as mp:
        mp.setenv(peer_delta.PEER_DELTA_CLIENT_MAX_MB_ENV, "0")
        client = SimpleNamespace(connected=True, loop=asyncio.get_running_loop())
        bridge = PeerLoopbackBridge(lambda: client)
        assert bridge._delta_cache.enabled is False
        forwarded = []

        async def forward(_client, _node, scope, receive, send):
            chunks = await _bridge_chunks(receive)
            forwarded.append((dict(scope["headers"]), chunks))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mp.setattr(peer_mod, "forward_peer_wire", forward)
        body = b"k" * 32768
        assert await _bridge_post(bridge, body) == (200, b"ok")
        hdrs, chunks = forwarded[-1]
        assert not any(k.startswith(b"x-peer-delta-") for k in hdrs)
        assert chunks == [body[:100], body[100:]]
        assert bridge._delta_cache.stats["plain_bytes"] == 0

    # Server cache disabled via env skips Store caching/Ack and returns 428 miss on Mode.
    monkeypatch.setenv(peer_delta.PEER_DELTA_SERVER_MAX_MB_ENV, "0")
    async with _delta_tunnel(tmp_path) as peers:
        assert peers.provider._delta_cache.enabled is False
        url = peers.bridge.url_for(peers.remote.node_id, "base") + "/responses"
        payload = os.urandom(32768)
        for suffix in (b"1", b"2"):
            resp = await peers.http.post(url, content=payload + suffix)
            assert resp.status_code == 200
            assert peers.received[-1]["headers"]["x-peer-delta-store"] == "v1"
            assert "x-peer-delta-ack" not in peers.received[-1]["response"]
            assert peers.upstream[-1][1] == payload + suffix
        assert peers.bridge._delta_cache.stats["hits"] == 0

        digest = hashlib.sha256(payload).hexdigest()
        patch = peer_delta.encode_delta(payload, payload)
        status, resp_hdrs, _ = await peers.client.peer_request(
            peers.remote.node_id,
            "POST",
            "/api/peer-proxy",
            headers=[
                ("X-Peer-Target-Url", peers.url + "/direct"),
                ("Content-Type", "application/octet-stream"),
                ("X-Peer-Delta-Mode", "v1"),
                ("X-Peer-Delta-Base", digest),
                ("X-Peer-Delta-Plain-Sha256", digest),
                ("X-Peer-Delta-Plain-Len", str(len(payload))),
                ("X-Peer-Delta-Orig-Content-Type", "application/json"),
            ],
            body=patch,
        )
        assert status == 428 and dict(resp_hdrs)["x-peer-delta-error"] == "miss"
        assert len(peers.upstream) == 2


async def test_peer_node_discovery_and_profile_catalog(tmp_path):
    cfg_a = tmp_path / "node_a" / "config.toml"
    cfg_a.parent.mkdir(parents=True)
    cfg_a.write_text(
        'profile = "fast"\nmodel = "base-a"\n'
        '[profiles.fast]\nmodel = "fast-a"\n'
        '[profiles.deep]\nmodel = "deep-a"\n',
        encoding="utf-8",
    )
    cfg_b = tmp_path / "node_b" / "config.toml"
    cfg_b.parent.mkdir(parents=True)
    cfg_b.write_text(
        'model = "base-b"\n[profiles.local]\nmodel = "local-b"\n', encoding="utf-8"
    )
    cfg_c = tmp_path / "node_c" / "config.toml"
    cfg_c.parent.mkdir(parents=True)
    cfg_c.write_text('model = "base-c"\n', encoding="utf-8")

    app_b_standalone, _, _ = build_cli_workspace_app(tmp_path / "standalone_b", cfg_b)
    with TestClient(app_b_standalone) as standalone:
        catalog = standalone.get("/w/work/api/sessions").json()
        assert catalog["profiles"] == ["local"]
        assert "router_connected" not in catalog
        assert "peer_nodes" not in catalog
        offline_peer = standalone.get(
            "/w/work/api/peer-nodes/" + ("a" * 52) + "/profiles"
        )
        assert offline_peer.status_code == 503

    gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
    tunnel = create_tunnel_app(gate.state.router)
    async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
        gate.state.router.api_port = urlsplit(router_addr).port
        target = client_target(tunnel_addr, gate.state.router.registration_key)

        app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
        app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)
        app_c, _, _ = build_cli_workspace_app(tmp_path / "ws_c", cfg_c)

        async with serve_router_node(app_a, target, "host-a") as (
            client_a,
            a_url,
        ), serve_router_node(app_b, target, "host-b") as (
            client_b,
            b_url,
        ), serve_router_node(app_c, target, "host-c") as (
            client_c,
            c_url,
        ):
            async with ip_browser(router_addr) as admin:
                await login(admin)
                rename = await admin.post(
                    "/api/nodes/" + client_a.node_id + "/alias",
                    json={"alias": "GPU Server A"},
                )
                assert rename.status_code == 200
                reorder = await admin.post(
                    "/api/nodes/order",
                    json={
                        "order": [
                            client_c.node_id,
                            client_a.node_id,
                            client_b.node_id,
                        ]
                    },
                )
                assert reorder.status_code == 200

            # Standby /tunnel/data and warm /tunnel/peer channels pre-warm on registration
            await eventually(
                lambda: len(gate.state.router.nodes[client_a.node_id].standby) == 2
                and len(client_b._peer_pool) >= 1
            )
            warm_peer_ch = client_b._peer_pool[0]

            async with httpx.AsyncClient(
                base_url=b_url, trust_env=False
            ) as browser_b:
                sessions_resp = await browser_b.get("/w/work/api/sessions")
                assert sessions_resp.status_code == 200
                data = sessions_resp.json()
                assert data["router_connected"] is True
                assert data["profiles"] == ["local"]
                assert "peer_nodes" not in data

                peers_only = await browser_b.get("/w/work/api/peer-nodes")
                assert peers_only.status_code == 200
                expected_peers = [
                    {
                        "id": client_c.node_id,
                        "short_id": client_c.node_id[:5],
                        "name": "{0}/127.0.0.1:{1}".format(
                            client_c.name, urlsplit(c_url).port
                        ),
                        "alias": "",
                    },
                    {
                        "id": client_a.node_id,
                        "short_id": client_a.node_id[:5],
                        "name": "{0}/127.0.0.1:{1}".format(
                            client_a.name, urlsplit(a_url).port
                        ),
                        "alias": "GPU Server A",
                    },
                ]
                assert peers_only.json() == {"peer_nodes": expected_peers}
                # Warm /tunnel/peer WebSocket was reused across list_peers and returned to pool!
                assert client_b._peer_pool[0] is warm_peer_ch

                peer_catalog = await browser_b.get(
                    "/w/work/api/peer-nodes/{0}/profiles".format(client_a.node_id)
                )
                assert peer_catalog.status_code == 200
                assert peer_catalog.json() == {
                    "profiles": ["deep", "fast"],
                    "default_profile": "fast",
                }
                await eventually(
                    lambda: bool(client_b._peer_pool)
                    and client_b._peer_pool[0] is warm_peer_ch
                )
                # Consumed standby channel on Node A automatically replenishes back to 2
                await eventually(
                    lambda: len(gate.state.router.nodes[client_a.node_id].standby) == 2
                )

                (cfg_a.parent / "extra.config.toml").write_text(
                    'model = "extra-a"\n', encoding="utf-8"
                )
                updated_catalog = await browser_b.get(
                    "/w/work/api/peer-nodes/{0}/profiles".format(client_a.node_id)
                )
                assert updated_catalog.status_code == 200
                assert updated_catalog.json() == {
                    "profiles": ["deep", "extra", "fast"],
                    "default_profile": "fast",
                }
                short_peer_catalog = await browser_b.get(
                    "/w/work/api/peer-nodes/{0}/profiles".format(client_a.node_id[:5])
                )
                assert short_peer_catalog.status_code == 200
                assert short_peer_catalog.json() == updated_catalog.json()


async def test_peer_compat_profile_turn_local_tools_and_key_rotation_recovery(
    tmp_path, monkeypatch
):
    key_env = "PYCODEX_TEST_PEER_HOST_A_KEY"
    monkeypatch.delenv(key_env, raising=False)
    active_key = {"expected": "valid-key-v1"}
    captured_requests = []

    async def chat_completions(request):
        auth = request.headers.get("authorization", "")
        body = json.loads((await request.body()).decode("utf-8"))
        captured_requests.append(
            {
                "auth": auth,
                "custom_header": request.headers.get("x-node-a-secret", ""),
                "body": body,
            }
        )
        if auth != "Bearer " + active_key["expected"]:
            return JSONResponse(
                {"error": {"message": "upstream key expired"}}, status_code=401
            )
        messages = body.get("messages", [])
        has_tool_result = any(msg.get("role") == "tool" for msg in messages)
        if not has_tool_result:
            chunk = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_local_1",
                                    "type": "function",
                                    "function": {
                                        "name": "exec_command",
                                        "arguments": json.dumps(
                                            {"cmd": "pwd && cat local_marker.txt"}
                                        ),
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
        else:
            tool_msg = [m for m in messages if m.get("role") == "tool"][-1]
            tool_payload = json.loads(str(tool_msg.get("content", "{}")))
            marker_line = (
                str(tool_payload.get("output", "")).strip().splitlines()[-1]
            )
            chunk = {
                "id": "chatcmpl-2",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "Peer reply using {0}: {1}".format(
                                active_key["expected"],
                                marker_line,
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 6,
                    "total_tokens": 18,
                },
            }

        async def stream():
            yield "data: " + json.dumps(chunk) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    downstream = RunningASGITestServer(
        Starlette(
            routes=[
                Route("/v1/chat/completions", chat_completions, methods=["POST"])
            ]
        )
    )
    downstream.start()
    try:
        node_a_home = tmp_path / "node_a_home"
        node_a_home.mkdir()
        (node_a_home / ".env").write_text(
            key_env + "=valid-key-v1\n", encoding="utf-8"
        )
        cfg_a = node_a_home / "config.toml"
        cfg_a.write_text(
            'model = "chat-default-a"\n'
            'model_provider = "corp"\n'
            'compat_api = "chat_completions"\n'
            'base_instructions = "Instructions from Node A."\n'
            '[model_providers.corp]\n'
            'base_url = "{0}/v1"\n'
            'env_key = "{1}"\n'
            'stream_max_retries = 0\n'
            'http_headers = {{"X-Node-A-Secret" = "only-on-a"}}\n'
            '[profiles.specialist]\n'
            'model = "chat-specialist-a"\n'
            'base_instructions = "Specialist instructions from Node A."\n'.format(
                downstream.base_url, key_env
            ),
            encoding="utf-8",
        )

        node_b_home = tmp_path / "node_b_home"
        node_b_home.mkdir()
        cfg_b = node_b_home / "config.toml"
        cfg_b.write_text('model = "unused-local-b"\n', encoding="utf-8")

        app_a, _, work_a = build_cli_workspace_app(
            tmp_path / "ws_a", cfg_a, toolset=("exec_command",)
        )
        (work_a / "AGENTS.md").write_text(
            "NODE_A_PROJECT_DOC_MUST_NOT_LEAK\n", encoding="utf-8"
        )
        (work_a / "local_marker.txt").write_text(
            "FROM_NODE_A_WRONG\n", encoding="utf-8"
        )

        app_b, _, work_b = build_cli_workspace_app(
            tmp_path / "ws_b", cfg_b, toolset=("exec_command",)
        )
        (work_b / "AGENTS.md").write_text(
            "CLIENT_B_LOCAL_AGENTS_DOC\n", encoding="utf-8"
        )
        (work_b / "local_marker.txt").write_text(
            "MARKER_ON_CLIENT_B\n", encoding="utf-8"
        )

        gate = create_router_app("router-password")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            async with serve_router_node(app_a, target, "node-a") as (
                client_a,
                _a_url,
            ), serve_router_node(app_b, target, "node-b") as (
                _client_b,
                b_url,
            ):
                peer_profile_id = "peer:{0}:specialist".format(client_a.node_id)
                async with httpx.AsyncClient(
                    base_url=b_url, trust_env=False
                ) as browser_b:
                    created = await browser_b.post(
                        "/w/work/api/sessions",
                        json={
                            "profile": peer_profile_id,
                            "title": "Remote specialist",
                            "prompt": "Check local marker",
                        },
                    )
                    assert created.status_code == 200, created.text
                    session_id = created.json()["session_id"]
                    assert created.json()["sessions"][-1]["profile"] == peer_profile_id

                    snap = await wait_async_snapshot(
                        browser_b,
                        "/w/work/api/session?session_id=" + session_id,
                        lambda s: s["turns"]
                        and s["turns"][-1]["response"].startswith("Peer reply using"),
                    )
                    assert (
                        snap["turns"][-1]["response"]
                        == "Peer reply using valid-key-v1: MARKER_ON_CLIENT_B"
                    )

                    cache_dir = node_b_home / "peer-profiles-cache"
                    cache_files = list(cache_dir.glob("*.json"))
                    assert len(cache_files) == 1
                    cache_raw = cache_files[0].read_text(encoding="utf-8")
                    assert "valid-key-v1" not in cache_raw

                    first_req = captured_requests[0]
                    assert first_req["auth"] == "Bearer valid-key-v1"
                    assert first_req["custom_header"] == "only-on-a"
                    assert first_req["body"]["model"] == "chat-specialist-a"
                    serialized_msgs = json.dumps(first_req["body"]["messages"])
                    assert "Specialist instructions from Node A." in serialized_msgs
                    assert "CLIENT_B_LOCAL_AGENTS_DOC" in serialized_msgs
                    assert str(work_b) in serialized_msgs
                    assert "NODE_A_PROJECT_DOC_MUST_NOT_LEAK" not in serialized_msgs

                    # Simulate key expiration on upstream, then key rotation in Node A's .env!
                    active_key["expected"] = "rotated-key-v2"
                    fail_send = await browser_b.post(
                        "/w/work/api/session/message",
                        json={
                            "session_id": session_id,
                            "prompt": "Try with expired key",
                        },
                    )
                    assert fail_send.status_code == 200
                    failed_snap = await wait_async_snapshot(
                        browser_b,
                        "/w/work/api/session?session_id=" + session_id,
                        lambda s: len(s["turns"]) >= 2
                        and s["turns"][-1]["status"] == "error",
                    )
                    assert "upstream key expired" in failed_snap["turns"][-1]["error"]

                    (node_a_home / ".env").write_text(
                        key_env + "=rotated-key-v2\n", encoding="utf-8"
                    )
                    retry_send = await browser_b.post(
                        "/w/work/api/session/message",
                        json={
                            "session_id": session_id,
                            "prompt": "Retry after key rotation",
                        },
                    )
                    assert retry_send.status_code == 200
                    recovered_snap = await wait_async_snapshot(
                        browser_b,
                        "/w/work/api/session?session_id=" + session_id,
                        lambda s: len(s["turns"]) >= 3
                        and s["turns"][-1]["response"].startswith(
                            "Peer reply using rotated-key-v2:"
                        ),
                    )
                    assert (
                        recovered_snap["turns"][-1]["response"]
                        == "Peer reply using rotated-key-v2: MARKER_ON_CLIENT_B"
                    )
    finally:
        downstream.stop()


async def test_peer_native_openai_responses_preserves_lite_and_provider_headers(
    tmp_path, monkeypatch
):
    openai_key_env = "PYCODEX_TEST_NATIVE_OPENAI_KEY"
    header_env = "PYCODEX_TEST_NATIVE_HEADER_ENV"
    monkeypatch.delenv(openai_key_env, raising=False)
    monkeypatch.delenv(header_env, raising=False)
    captured = []

    async def native_responses(request):
        body = json.loads((await request.body()).decode("utf-8"))
        captured.append(
            {
                "query": dict(request.query_params),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": body,
            }
        )
        events = [
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Native OpenAI OK"}],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_native_1",
                    "usage": {
                        "input_tokens": 12,
                        "output_tokens": 4,
                        "total_tokens": 16,
                    },
                },
            },
        ]

        async def sse():
            for item in events:
                yield "data: " + json.dumps(item) + "\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    downstream = RunningASGITestServer(
        Starlette(routes=[Route("/v1/responses", native_responses, methods=["POST"])])
    )
    downstream.start()
    try:
        node_a_home = tmp_path / "native_a"
        node_a_home.mkdir()
        (node_a_home / ".env").write_text(
            "{0}=sk-native-secret\n{1}=env-header-secret\n".format(
                openai_key_env, header_env
            ),
            encoding="utf-8",
        )
        cfg_a = node_a_home / "config.toml"
        cfg_a.write_text(
            'model = "gpt-6-astra"\n'
            'model_provider = "native"\n'
            '[model_providers.native]\n'
            'base_url = "{0}/v1"\n'
            'env_key = "{1}"\n'
            'stream_max_retries = 0\n'
            'query_params = {{"api-version" = "2026-03-01"}}\n'
            'http_headers = {{"X-Static-Gateway" = "gw-1"}}\n'
            'env_http_headers = {{"X-Dynamic-Gateway" = "{2}"}}\n'.format(
                downstream.base_url, openai_key_env, header_env
            ),
            encoding="utf-8",
        )
        cfg_b = tmp_path / "native_b" / "config.toml"
        cfg_b.parent.mkdir()
        cfg_b.write_text('model = "unused"\n', encoding="utf-8")

        app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_native_a", cfg_a)
        app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_native_b", cfg_b)

        gate = create_router_app("router-password")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            async with serve_router_node(app_a, target, "native-a") as (
                client_a,
                _a_url,
            ), serve_router_node(app_b, target, "native-b") as (
                _client_b,
                b_url,
            ):
                async with httpx.AsyncClient(
                    base_url=b_url, trust_env=False
                ) as browser_b:
                    created = await browser_b.post(
                        "/w/work/api/sessions",
                        json={
                            "profile": "peer:" + client_a.node_id,
                            "prompt": "Hello native",
                        },
                    )
                    assert created.status_code == 200, created.text
                    session_id = created.json()["session_id"]
                    await wait_async_snapshot(
                        browser_b,
                        "/w/work/api/session?session_id=" + session_id,
                        lambda s: s["turns"]
                        and s["turns"][-1]["response"] == "Native OpenAI OK",
                    )
                    assert len(captured) == 1
                    req = captured[0]
                    assert req["query"] == {"api-version": "2026-03-01"}
                    assert req["headers"]["authorization"] == "Bearer sk-native-secret"
                    assert req["headers"]["x-static-gateway"] == "gw-1"
                    assert req["headers"]["x-dynamic-gateway"] == "env-header-secret"
                    assert (
                        req["headers"].get("x-openai-internal-codex-responses-lite")
                        == "true"
                    )
                    assert req["body"]["model"] == "gpt-6-astra"
    finally:
        downstream.stop()


async def test_peer_pyagy_profile_executes_local_tools_and_forwards_web_search(
    tmp_path, monkeypatch
):
    agy_key_env = "PYCODEX_TEST_PEER_AGY_KEY"
    monkeypatch.delenv(agy_key_env, raising=False)
    seen_gemini_calls = []
    work_b_holder = {}

    async def gemini_endpoint(request):
        model_path = request.path_params["model_path"]
        body = json.loads((await request.body()).decode("utf-8"))
        seen_gemini_calls.append(
            {
                "model_path": model_path,
                "api_key": request.headers.get("x-goog-api-key", ""),
                "body": body,
            }
        )
        if any("googleSearch" in tool for tool in body.get("tools", [])):
            grounded = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Grounded answer from Node A search."}
                            ],
                        },
                        "groundingMetadata": {
                            "groundingChunks": [
                                {
                                    "web": {
                                        "title": "PyCodex Docs",
                                        "uri": "https://example.com/pycodex",
                                    }
                                }
                            ]
                        },
                    }
                ]
            }

            async def grounded_sse():
                yield "data: " + json.dumps(grounded) + "\n\n"

            return StreamingResponse(
                grounded_sse(), media_type="text/event-stream"
            )

        contents = body.get("contents", [])
        func_responses = [
            part["functionResponse"]
            for content in contents
            for part in content.get("parts", [])
            if "functionResponse" in part
        ]
        if len(func_responses) == 0:
            target_file = str(work_b_holder["path"] / "agy_local.txt")
            payload = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "write_file",
                                        "args": {
                                            "Path": target_file,
                                            "Content": "written locally on Client B",
                                            "Overwrite": True,
                                        },
                                    }
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        elif len(func_responses) == 1:
            payload = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "search_web",
                                        "args": {
                                            "query": "pycodex router peer profiles",
                                            "domain": "example.com",
                                        },
                                    }
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        else:
            search_output = func_responses[-1]["response"]
            payload = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": "AGY finished: "
                                    + json.dumps(search_output, ensure_ascii=False)
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }

        async def sse():
            yield "data: " + json.dumps(payload) + "\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    downstream = RunningASGITestServer(
        Starlette(
            routes=[
                Route(
                    "/v1beta/models/{model_path:path}",
                    gemini_endpoint,
                    methods=["POST"],
                )
            ]
        )
    )
    downstream.start()
    try:
        node_a_home = tmp_path / "agy_a"
        node_a_home.mkdir()
        (node_a_home / ".env").write_text(
            agy_key_env + "=agy-gemini-secret\n", encoding="utf-8"
        )
        cfg_a = node_a_home / "config.toml"
        cfg_a.write_text(
            'model = "base-unused"\n'
            '[profiles.agy]\n'
            'harness = "pyagy"\n'
            'model = "gemini-3.1-pro-high"\n'
            'model_provider = "google_agy"\n'
            'compat_api = "gemini"\n'
            '[profiles.agy.model_providers.google_agy]\n'
            'base_url = "{0}/v1beta"\n'
            'env_key = "{1}"\n'
            'stream_max_retries = 0\n'.format(downstream.base_url, agy_key_env),
            encoding="utf-8",
        )
        cfg_b = tmp_path / "agy_b" / "config.toml"
        cfg_b.parent.mkdir()
        cfg_b.write_text('model = "unused"\n', encoding="utf-8")

        app_a, _, work_a = build_cli_workspace_app(
            tmp_path / "ws_agy_a", cfg_a, toolset=None
        )
        app_b, _, work_b = build_cli_workspace_app(
            tmp_path / "ws_agy_b", cfg_b, toolset=None
        )
        work_b_holder["path"] = work_b

        gate = create_router_app("router-password")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            async with serve_router_node(app_a, target, "agy-host-a") as (
                client_a,
                _a_url,
            ), serve_router_node(app_b, target, "agy-client-b") as (
                _client_b,
                b_url,
            ):
                async with httpx.AsyncClient(
                    base_url=b_url, trust_env=False
                ) as browser_b:
                    created = await browser_b.post(
                        "/w/work/api/sessions",
                        json={
                            "profile": "peer:{0}:agy".format(client_a.node_id),
                            "prompt": "Write a local file and search the web",
                        },
                    )
                    assert created.status_code == 200, created.text
                    session_id = created.json()["session_id"]
                    snap = await wait_async_snapshot(
                        browser_b,
                        "/w/work/api/session?session_id=" + session_id,
                        lambda s: s["turns"]
                        and s["turns"][-1]["response"].startswith("AGY finished:"),
                    )
                    assert (work_b / "agy_local.txt").read_text(encoding="utf-8") == (
                        "written locally on Client B"
                    )
                    assert not (work_a / "agy_local.txt").exists()
                    assert (
                        "Grounded answer from Node A search."
                        in snap["turns"][-1]["response"]
                    )
                    assert (
                        "https://example.com/pycodex" in snap["turns"][-1]["response"]
                    )
                    assert all(
                        call["api_key"] == "agy-gemini-secret"
                        for call in seen_gemini_calls
                    )
    finally:
        downstream.stop()


async def test_broken_local_config_on_client_b_still_allows_selecting_peer_profile(
    tmp_path,
):
    cfg_a = tmp_path / "ok_a" / "config.toml"
    cfg_a.parent.mkdir()
    cfg_a.write_text('model = "healthy-a"\n', encoding="utf-8")

    cfg_b = tmp_path / "broken_b" / "config.toml"
    cfg_b.parent.mkdir()
    cfg_b.write_text(
        'model = "local-b"\n[profiles.dup]\nmodel = "one"\n',
        encoding="utf-8",
    )
    (cfg_b.parent / "dup.config.toml").write_text(
        'model = "two"\n', encoding="utf-8"
    )

    app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_ok_a", cfg_a)
    app_b, _, work_b = build_cli_workspace_app(tmp_path / "ws_broken_b", cfg_b)

    gate = create_router_app("router-password")
    tunnel = create_tunnel_app(gate.state.router)
    async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
        gate.state.router.api_port = urlsplit(router_addr).port
        target = client_target(tunnel_addr, gate.state.router.registration_key)
        async with serve_router_node(app_a, target, "healthy-a") as (
            client_a,
            _a_url,
        ), serve_router_node(app_b, target, "broken-b") as (
            client_b,
            _b_url,
        ):
            async with ip_browser(router_addr) as router_browser:
                await login(router_browser)
                b_prefix = "/n/{0}/w/work".format(client_b.node_id)
                initial_view = await router_browser.get(
                    b_prefix + "/api/session?workspace=true"
                )
                assert initial_view.status_code == 200
                degraded_id = initial_view.json()["session_id"]

                degraded_send = await router_browser.post(
                    b_prefix + "/api/session/message",
                    json={"session_id": degraded_id, "prompt": "Hello"},
                )
                assert degraded_send.status_code == 400
                assert "dup" in degraded_send.json()["error"]

                catalog = await router_browser.get(b_prefix + "/api/sessions")
                assert catalog.status_code == 200
                body = catalog.json()
                assert body["router_connected"] is True
                assert "dup" in body["local_profile_error"]

                peers_resp = await router_browser.get(b_prefix + "/api/peer-nodes")
                assert peers_resp.status_code == 200
                assert [n["id"] for n in peers_resp.json()["peer_nodes"]] == [client_a.node_id]

                local_fail = await router_browser.post(
                    b_prefix + "/api/sessions", json={}
                )
                assert local_fail.status_code == 400

                peer_ok = await router_browser.post(
                    b_prefix + "/api/sessions",
                    json={"profile": "peer:" + client_a.node_id, "title": "Peer Tab"},
                )
                assert peer_ok.status_code == 200
                assert peer_ok.json()["snapshot"]["model"] == "healthy-a:default"

        state_store = WorkspaceStateStore(
            tmp_path / "ws_broken_b" / "state.work.pycodex-ws.json"
        )
        saved_before = state_store.load_tabs()
        assert len(saved_before) == 2
        assert "profile" not in saved_before[0]
        assert [t.get("profile") for t in saved_before] == [
            None,
            "peer:" + client_a.node_id + "@base",
        ]

        app_b_mixed, _, _ = build_cli_workspace_app(tmp_path / "ws_broken_b", cfg_b)
        async with serve_router_node(app_a, target, "healthy-a") as (
            _ca2,
            _a2,
        ), serve_router_node(app_b_mixed, target, "broken-b-2") as (
            _client_b2,
            b2_url,
        ):
            assert state_store.load_tabs() == saved_before
            async with httpx.AsyncClient(
                base_url=b2_url, trust_env=False
            ) as b2_browser:
                listed = (await b2_browser.get("/w/work/api/sessions")).json()[
                    "sessions"
                ]
                assert [t["profile"] for t in listed] == [
                    None,
                    "peer:" + client_a.node_id + "@base",
                ]
                (cfg_b.parent / "dup.config.toml").unlink()
                cfg_b.write_text(
                    'profile = "office"\nmodel = "base-local-b"\n'
                    '[profiles.office]\nmodel = "office-local-b"\n',
                    encoding="utf-8",
                )
                promoted = await b2_browser.post(
                    "/w/work/api/session/message",
                    json={
                        "session_id": listed[0]["id"],
                        "prompt": "Staged after local fix",
                        "trigger": False,
                    },
                )
                assert promoted.status_code == 200, promoted.text
                assert promoted.json()["snapshot"]["model"] == "office-local-b:default"
                assert str(work_b) in promoted.json()["snapshot"]["cwd"]
                after_promote = (
                    await b2_browser.get("/w/work/api/sessions")
                ).json()["sessions"]
                assert after_promote[0]["profile"] == "office"


async def test_offline_peer_session_restore_and_persistent_node_identity(tmp_path):
    async def chat_completions(_request):
        chunk = {
            "id": "chatcmpl-persist",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Reply across restart"},
                    "finish_reason": "stop",
                }
            ],
        }

        async def stream():
            yield "data: " + json.dumps(chunk) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    downstream = RunningASGITestServer(
        Starlette(
            routes=[
                Route("/v1/chat/completions", chat_completions, methods=["POST"])
            ]
        )
    )
    downstream.start()
    try:
        node_a_home = tmp_path / "persist_a"
        node_a_home.mkdir()
        (node_a_home / ".env").write_text("PERSIST_A_KEY=ok\n", encoding="utf-8")
        cfg_a = node_a_home / "config.toml"
        cfg_a.write_text(
            'model = "persist-model"\n'
            'model_provider = "p"\n'
            'compat_api = "chat_completions"\n'
            '[model_providers.p]\n'
            'base_url = "{0}/v1"\n'
            'env_key = "PERSIST_A_KEY"\n'
            'stream_max_retries = 0\n'.format(downstream.base_url),
            encoding="utf-8",
        )
        node_b_home = tmp_path / "persist_b"
        node_b_home.mkdir()
        cfg_b = node_b_home / "config.toml"
        cfg_b.write_text('model = "local-b"\n', encoding="utf-8")

        gate = create_router_app("router-password")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)

            def make_app_a():
                app, _, _ = build_cli_workspace_app(tmp_path / "owned_ws_a", cfg_a)
                return app

            app_a_holder = {}

            def build_a():
                app_a_holder["app"] = make_app_a()
                return app_a_holder["app"]

            r_a1, w_a1 = os.pipe()
            task_a1 = asyncio.get_running_loop().run_in_executor(
                None, run_owned_server, build_a, "127.0.0.1", 0, r_a1, target
            )
            try:
                await eventually(
                    lambda: (
                        "app" in app_a_holder
                        and getattr(app_a_holder["app"].state, "router_client", None)
                        is not None
                        and app_a_holder["app"].state.router_client.connected
                    )
                    or task_a1.done()
                )
                if task_a1.done():
                    task_a1.result()
                first_node_a_id = app_a_holder["app"].state.router_client.node_id
                async with ip_browser(router_addr) as admin:
                    await login(admin)
                    await verify_device(admin, first_node_a_id)

                app_b1, _, _ = build_cli_workspace_app(tmp_path / "owned_ws_b", cfg_b)
                async with serve_router_node(app_b1, target, "node-b") as (
                    _client_b1,
                    b1_url,
                ):
                    async with httpx.AsyncClient(
                        base_url=b1_url, trust_env=False
                    ) as browser_b:
                        initial_tabs = (
                            await browser_b.get("/w/work/api/sessions")
                        ).json()["sessions"]
                        created = await browser_b.post(
                            "/w/work/api/sessions",
                            json={
                                "profile": "peer:" + first_node_a_id,
                                "title": "Persisted peer tab",
                                "prompt": "First turn before restart",
                            },
                        )
                        assert created.status_code == 200
                        peer_session_id = created.json()["session_id"]
                        await wait_async_snapshot(
                            browser_b,
                            "/w/work/api/session?session_id=" + peer_session_id,
                            lambda s: s["turns"]
                            and s["turns"][-1]["response"] == "Reply across restart",
                        )
                        deleted = await browser_b.delete(
                            "/w/work/api/sessions/" + initial_tabs[0]["id"]
                        )
                        assert deleted.status_code == 200
            finally:
                os.close(w_a1)
                try:
                    await asyncio.wait_for(asyncio.shield(task_a1), 10)
                finally:
                    os.close(r_a1)

            app_b2, _, _ = build_cli_workspace_app(tmp_path / "owned_ws_b", cfg_b)
            with TestClient(app_b2) as offline_browser:
                snap_resp = offline_browser.get("/w/work/api/session")
                assert snap_resp.status_code == 200
                restored = snap_resp.json()
                assert len(restored["sessions"]) == 1
                assert (
                    restored["sessions"][0]["profile"]
                    == "peer:" + first_node_a_id + "@base"
                )
                assert restored["sessions"][0]["title"] == "Persisted peer tab"
                assert (
                    restored["snapshot"]["turns"][0]["response"]
                    == "Reply across restart"
                )

            app_a_holder.clear()
            r_a2, w_a2 = os.pipe()
            task_a2 = asyncio.get_running_loop().run_in_executor(
                None, run_owned_server, build_a, "127.0.0.1", 0, r_a2, target
            )
            try:
                await eventually(
                    lambda: (
                        "app" in app_a_holder
                        and getattr(app_a_holder["app"].state, "router_client", None)
                        is not None
                        and app_a_holder["app"].state.router_client.connected
                    )
                    or task_a2.done()
                )
                if task_a2.done():
                    task_a2.result()
                assert app_a_holder["app"].state.router_client.node_id == first_node_a_id

                app_b3, _, _ = build_cli_workspace_app(tmp_path / "owned_ws_b", cfg_b)
                async with serve_router_node(app_b3, target, "node-b") as (
                    _client_b3,
                    b3_url,
                ):
                    async with httpx.AsyncClient(
                        base_url=b3_url, trust_env=False
                    ) as browser_b3:
                        sessions = (
                            await browser_b3.get("/w/work/api/session")
                        ).json()["sessions"]
                        restored_id = sessions[0]["id"]
                        second = await browser_b3.post(
                            "/w/work/api/session/message",
                            json={
                                "session_id": restored_id,
                                "prompt": "Second turn after Node A & B restart",
                            },
                        )
                        assert second.status_code == 200
                        snap2 = await wait_async_snapshot(
                            browser_b3,
                            "/w/work/api/session?session_id=" + restored_id,
                            lambda s: len(s["turns"]) >= 2
                            and s["turns"][-1]["response"] == "Reply across restart",
                        )
                        assert len(snap2["turns"]) == 2
            finally:
                os.close(w_a2)
                try:
                    await asyncio.wait_for(asyncio.shield(task_a2), 10)
                finally:
                    os.close(r_a2)
    finally:
        downstream.stop()


async def test_peer_security_boundaries(tmp_path):
    cfg_a = tmp_path / "sec_a" / "config.toml"
    cfg_a.parent.mkdir()
    cfg_a.write_text('model = "sec-a"\n', encoding="utf-8")
    cfg_b = tmp_path / "sec_b" / "config.toml"
    cfg_b.parent.mkdir()
    cfg_b.write_text('model = "sec-b"\n', encoding="utf-8")

    app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_sec_a", cfg_a, password=None)
    app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_sec_b", cfg_b, password=None)

    gate = create_router_app("router-password")
    tunnel = create_tunnel_app(gate.state.router)
    async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
        gate.state.router.api_port = urlsplit(router_addr).port
        target = client_target(tunnel_addr, gate.state.router.registration_key)
        async with serve_router_node(app_a, target, "sec-a") as (
            client_a,
            a_url,
        ), serve_router_node(app_b, target, "sec-b") as (
            client_b,
            _b_url,
        ):
            async with httpx.AsyncClient(
                base_url=a_url, trust_env=False
            ) as direct_http:
                for method, path in (
                    ("GET", "/api/peer-profiles"),
                    ("GET", "/api/peer-profiles/default"),
                    ("GET", "/api/peer-proxy"),
                    ("POST", "/api/peer-proxy"),
                ):
                    resp = await direct_http.request(
                        method,
                        path,
                        headers={"X-Peer-Target-Url": "http://127.0.0.1:9/x"},
                        json={"query": "x"},
                    )
                    assert resp.status_code == 403

            async with ip_browser(router_addr) as router_browser:
                await login(router_browser)
                proxied = await router_browser.get(
                    "/n/{0}/api/peer-profiles".format(client_a.node_id)
                )
                assert proxied.status_code == 403
                proxied_proxy = await router_browser.post(
                    "/n/{0}/api/peer-proxy".format(client_a.node_id),
                    headers={"X-Peer-Target-Url": "http://127.0.0.1:9/x"},
                    json={"query": "x"},
                )
                assert proxied_proxy.status_code == 403

            address, reg_key = parse_target(target)
            peer_ws_url = tunnel_url(address, "peer")

            with pytest.raises(InvalidStatusCode):
                async with connect(
                    peer_ws_url, extra_headers={"Authorization": "Bearer wrongkey"}
                ):
                    pass

            async with connect(
                peer_ws_url, extra_headers={"Authorization": "Bearer " + reg_key}
            ) as ws:
                await ws.send(encode({"type": "peers", "identity_key": "00" * 32}))
                with pytest.raises(ConnectionClosedError) as closed_exc:
                    await ws.recv()
                assert closed_exc.value.rcvd.code == 1008

            def full_http_scope(method: str, path: str):
                return {
                    "type": "http",
                    "asgi": {"version": "3.0", "spec_version": "2.3"},
                    "http_version": "1.1",
                    "method": method,
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("ascii"),
                    "root_path": "",
                    "query_string": b"",
                    "headers": [],
                    "client": ("127.0.0.1", 0),
                    "server": ("127.0.0.1", 80),
                }

            async with connect(
                peer_ws_url, extra_headers={"Authorization": "Bearer " + reg_key}
            ) as ws:
                await ws.send(
                    encode(
                        {
                            "type": "open",
                            "identity_key": client_b._identity_key,
                            "target": client_a.node_id,
                            "scope": full_http_scope("GET", "/api/peer-profiles"),
                        }
                    )
                )
                await ws.send(
                    encode({"type": "http.request", "body": b"", "more_body": False})
                )
                ok_start = decode(await ws.recv())
                assert ok_start["type"] == "http.response.start"
                assert ok_start["status"] == 200

            for bad_method, forbidden_path in (
                ("GET", "/api/workspaces"),
                ("GET", "/w/work/api/reload"),
                ("GET", "/api/peer-profiles/../workspaces"),
                ("POST", "/api/peer-profiles"),
                ("POST", "/api/peer-profiles/default/v1/responses"),
            ):
                async with connect(
                    peer_ws_url, extra_headers={"Authorization": "Bearer " + reg_key}
                ) as ws:
                    await ws.send(
                        encode(
                            {
                                "type": "open",
                                "identity_key": client_b._identity_key,
                                "target": client_a.node_id,
                                "scope": full_http_scope(bad_method, forbidden_path),
                            }
                        )
                    )
                    with pytest.raises(ConnectionClosedError) as closed_exc:
                        await ws.recv()
                    assert closed_exc.value.rcvd.code == 1008

            offline_status, _, offline_body = await client_b.peer_request(
                "b" * 52, "GET", "/api/peer-profiles"
            )
            assert offline_status == 503
            assert (
                "offline"
                in json.loads(offline_body.decode("utf-8"))["error"]["message"].lower()
            )


async def test_base_pinning_stream_disconnect_and_trajectory_isolation(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("PYCODEX_DUMP", raising=False)
    monkeypatch.setenv("PIN_BASE_KEY", "k-base")
    monkeypatch.setenv("PIN_FAST_KEY", "k-fast")
    monkeypatch.setenv("PIN_OTHER_KEY", "k-other")

    test_loop = asyncio.get_running_loop()
    upstream_stream_aborted = asyncio.Event()

    async def handle_chat(_request, label):
        payload = {
            "id": "chatcmpl-" + label,
            "object": "chat.completion.chunk",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "reply-" + label}},
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ],
        }

        async def sse():
            yield "data: " + json.dumps(payload) + "\n\ndata: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    async def slow_hang_sse(_request):
        async def sse():
            try:
                yield b'data: {"type":"response.created"}\n\n'
                await asyncio.Future()
            finally:
                test_loop.call_soon_threadsafe(upstream_stream_aborted.set)

        return StreamingResponse(sse(), media_type="text/event-stream")

    async def base_chat(request):
        return await handle_chat(request, "base")

    async def fast_chat(request):
        return await handle_chat(request, "fast")

    async def other_chat(request):
        return await handle_chat(request, "other")

    downstream = RunningASGITestServer(
        Starlette(
            routes=[
                Route("/base/v1/chat/completions", base_chat, methods=["POST"]),
                Route("/base/v1/hang-sse", slow_hang_sse, methods=["POST"]),
                Route("/fast/v1/chat/completions", fast_chat, methods=["POST"]),
                Route("/other/v1/chat/completions", other_chat, methods=["POST"]),
            ]
        )
    )
    downstream.start()
    try:
        blocker_file = tmp_path / "dump_blocker.txt"
        blocker_file.write_text("not-a-directory", encoding="utf-8")

        home_a = tmp_path / "pin_a"
        home_a.mkdir(parents=True)
        (home_a / ".env").write_text(
            "PYCODEX_DUMP={0}\n".format(blocker_file), encoding="utf-8"
        )
        cfg_a = home_a / "config.toml"

        def write_cfg_a(top_prefix=""):
            cfg_a.write_text(
                top_prefix
                + 'model = "base-model"\n'
                'model_provider = "pbase"\n'
                'compat_api = "chat_completions"\n'
                '[model_providers.pbase]\n'
                'base_url = "{0}/base/v1"\n'
                'env_key = "PIN_BASE_KEY"\n'
                'stream_idle_timeout_ms = 600000\n'
                '[model_providers.pfast]\n'
                'base_url = "{0}/fast/v1"\n'
                'env_key = "PIN_FAST_KEY"\n'
                '[model_providers.pother]\n'
                'base_url = "{0}/other/v1"\n'
                'env_key = "PIN_OTHER_KEY"\n'
                '[profiles.fast]\n'
                'model = "fast-model"\n'
                'model_provider = "pfast"\n'
                'compat_api = "chat_completions"\n'
                '[profiles.other]\n'
                'model = "other-model"\n'
                'model_provider = "pother"\n'
                'compat_api = "chat_completions"\n'.format(downstream.base_url),
                encoding="utf-8",
            )

        write_cfg_a()
        peer_prov = PeerProfileProvider(cfg_a)
        peer_prov._load_proxy_provider_and_credentials("default")
        assert "PYCODEX_DUMP" not in os.environ
        peer_test_app = Starlette(routes=peer_prov.routes())
        with TestClient(peer_test_app) as prov_client:
            denied_resp = prov_client.post(
                "/api/peer-proxy",
                headers={"X-Peer-Profile": "default", "X-Peer-Subpath": "chat/completions"},
                json={"model": "base-model", "messages": []},
            )
            assert denied_resp.status_code == 403
        (home_a / ".env").unlink()

        codex_b = tmp_path / "pin_b"
        codex_b.mkdir(parents=True)
        cfg_b = codex_b / "config.toml"
        cfg_b.write_text('model = "local-b"\n', encoding="utf-8")
        ws_b_dir = tmp_path / "ws_pin_b"

        node_a_key = secrets.token_hex(32)
        app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_pin_a", cfg_a)
        app_b1, _, _ = build_cli_workspace_app(ws_b_dir, cfg_b)

        gate = create_router_app("router-password")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            async with serve_router_node(
                app_a, target, "pin-a", identity_key=node_a_key
            ) as (client_a, _a_url):
                async with serve_router_node(app_b1, target, "pin-b1") as (
                    _client_b1,
                    b1_url,
                ):
                    async with httpx.AsyncClient(
                        base_url=b1_url, trust_env=False
                    ) as browser_b1:
                        init_tabs = (
                            await browser_b1.get("/w/work/api/sessions")
                        ).json()["sessions"]
                        s1 = await browser_b1.post(
                            "/w/work/api/sessions",
                            json={
                                "profile": "peer:" + client_a.node_id,
                                "title": "Base Pinned",
                            },
                        )
                        assert s1.status_code == 200
                        await browser_b1.delete(
                            "/w/work/api/sessions/" + init_tabs[0]["id"]
                        )

                        write_cfg_a('profile = "fast"\n')
                        s2 = await browser_b1.post(
                            "/w/work/api/sessions",
                            json={
                                "profile": "peer:" + client_a.node_id,
                                "title": "Fast Pinned",
                            },
                        )
                        assert s2.status_code == 200

                        # Real end-to-end SSE disconnect: closing Client B's stream aborts
                        # Peer A's upstream HTTP connection immediately without leaking threads.
                        bridge = app_b1.state.peer_bridge
                        target_url = bridge.url_for(client_a.node_id, "base") + "/hang-sse"
                        hdrs = {
                            "Authorization": "Bearer " + os.environ[PEER_BRIDGE_API_KEY_ENV]
                        }
                        async with httpx.AsyncClient(trust_env=False) as hc:
                            async with hc.stream(
                                "POST", target_url, headers=hdrs, json={"input": "hi"}
                            ) as resp:
                                assert resp.status_code == 200
                                first = await resp.aiter_bytes().__anext__()
                                assert b"response.created" in first
                        await asyncio.wait_for(upstream_stream_aborted.wait(), timeout=2.0)

                write_cfg_a('profile = "other"\n')
                for cache_file in (codex_b / "peer-profiles-cache").glob("*.json"):
                    cache_file.unlink()

                app_b2, _, _ = build_cli_workspace_app(ws_b_dir, cfg_b)
                async with serve_router_node(app_b2, target, "pin-b2") as (
                    _cb2,
                    b2_url,
                ):
                    async with httpx.AsyncClient(
                        base_url=b2_url, trust_env=False
                    ) as browser_b2:
                        listed = (
                            await browser_b2.get("/w/work/api/sessions")
                        ).json()["sessions"]
                        by_title = {item["title"]: item for item in listed}
                        base_id = by_title["Base Pinned"]["id"]
                        msg = await browser_b2.post(
                            "/w/work/api/session/message",
                            json={"session_id": base_id, "prompt": "verify base"},
                        )
                        assert msg.status_code == 200
                        snap = await wait_async_snapshot(
                            browser_b2,
                            "/w/work/api/session?session_id=" + base_id,
                            lambda s: s["turns"]
                            and s["turns"][-1]["response"] == "reply-base",
                        )
                        assert snap["turns"][-1]["response"] == "reply-base"
    finally:
        downstream.stop()


async def test_unconditional_peer_http_proxy_methods_headers_gzip_and_self_ssrf_guard(
    tmp_path,
):
    binary_payload = b"header\r\nbinary\x00\xff\r\ntrailer"
    peer_a_url_holder = {"url": ""}

    async def echo_endpoint(request):
        raw_body = await request.body()
        if request.method == "HEAD":
            return Response(
                b"",
                status_code=200,
                headers={"X-Upstream-Method": "HEAD", "X-Upstream-Item": request.path_params["item"]},
            )
        payload = {
            "method": request.method,
            "item": request.path_params["item"],
            "raw_path": request.scope.get("raw_path", b"").decode("latin-1"),
            "query": request.url.query,
            "auth": request.headers.get("authorization", ""),
            "cookie": request.headers.get("cookie", ""),
            "trace": request.headers.get("x-caller-trace", ""),
            "body_utf8": raw_body.decode("utf-8", errors="replace"),
        }
        return JSONResponse(
            payload,
            status_code=201 if request.method == "PUT" else 200,
            headers={"X-Upstream-Header": "preserved-ok"},
        )

    async def gzip_binary_endpoint(_request):
        compressed = gzip.compress(binary_payload)
        return Response(
            compressed,
            status_code=200,
            media_type="application/octet-stream",
            headers={"Content-Encoding": "gzip", "X-Binary-Check": "gzipped"},
        )

    async def redirect_to_self(_request):
        return Response(
            b"",
            status_code=302,
            headers={"Location": peer_a_url_holder["url"] + "/w/work/api/sessions"},
        )

    upstream = RunningASGITestServer(
        Starlette(
            routes=[
                Route(
                    "/api/items/{item:path}",
                    echo_endpoint,
                    methods=["GET", "POST", "PUT", "DELETE", "HEAD"],
                ),
                Route("/gzip-bin", gzip_binary_endpoint, methods=["GET"]),
                Route("/ssrf-redirect", redirect_to_self, methods=["GET"]),
            ]
        )
    )
    upstream.start()
    try:
        cfg_a = tmp_path / "proxy_a" / "config.toml"
        cfg_a.parent.mkdir()
        cfg_a.write_text('model = "proxy-a"\n', encoding="utf-8")
        cfg_b = tmp_path / "proxy_b" / "config.toml"
        cfg_b.parent.mkdir()
        cfg_b.write_text('model = "proxy-b"\n', encoding="utf-8")

        app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_proxy_a", cfg_a)
        app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_proxy_b", cfg_b)

        gate = create_router_app("router-password")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            async with serve_router_node(app_a, target, "proxy-node-a") as (
                client_a,
                a_url,
            ), serve_router_node(app_b, target, "proxy-node-b") as (
                client_b,
                _b_url,
            ):
                peer_a_url_holder["url"] = a_url

                # 1. PUT with query merging, raw %2F path, and caller Authorization/Cookie
                status, resp_headers, resp_body = await client_b.peer_request(
                    client_a.node_id,
                    "PUT",
                    "/api/peer-proxy",
                    headers=[
                        (
                            "X-Peer-Target-Url",
                            "{0}/api/items/ns%2Falpha?from_target=1".format(upstream.base_url),
                        ),
                        ("Authorization", "Bearer caller-custom-token"),
                        ("Cookie", "session_token=xyz; theme=dark"),
                        ("X-Caller-Trace", "trace-42"),
                        ("Content-Type", "application/json"),
                    ],
                    body=b'{"hello":"peer"}',
                    query_string=b"from_req=2",
                )
                assert status == 201
                hdr_map = {k.lower(): v for k, v in resp_headers}
                assert hdr_map.get("x-upstream-header") == "preserved-ok"
                echoed = json.loads(resp_body.decode("utf-8"))
                assert echoed["method"] == "PUT"
                assert echoed["raw_path"] == "/api/items/ns%2Falpha"
                assert echoed["query"] == "from_target=1&from_req=2"
                assert echoed["auth"] == "Bearer caller-custom-token"
                assert "session_token=xyz" in echoed["cookie"]
                assert echoed["trace"] == "trace-42"
                assert echoed["body_utf8"] == '{"hello":"peer"}'

                # 2. HEAD method returns headers without body
                head_status, head_headers, head_body = await client_b.peer_request(
                    client_a.node_id,
                    "HEAD",
                    "/api/peer-proxy",
                    headers=[
                        ("X-Peer-Target-Url", upstream.base_url),
                        ("X-Peer-Subpath", "/api/items/head-check"),
                    ],
                )
                assert head_status == 200
                assert dict(head_headers).get("x-upstream-method") == "HEAD"
                assert head_body == b""

                # 3. Gzipped binary response is decompressed once without corrupting CRLF/bytes
                gz_status, gz_headers, gz_body = await client_b.peer_request(
                    client_a.node_id,
                    "GET",
                    "/api/peer-proxy",
                    headers=[
                        ("X-Peer-Target-Url", upstream.base_url + "/gzip-bin"),
                        ("Accept-Encoding", "gzip"),
                    ],
                )
                assert gz_status == 200
                gz_hdr_map = {k.lower(): v for k, v in gz_headers}
                assert "content-encoding" not in gz_hdr_map
                assert gz_hdr_map.get("x-binary-check") == "gzipped"
                assert gz_body == binary_payload

                # 4. Self-loopback SSRF guard rejects targeting Peer A's own workspace port (direct & via redirect)
                ssrf_direct_status, _, _ = await client_b.peer_request(
                    client_a.node_id,
                    "POST",
                    "/api/peer-proxy",
                    headers=[("X-Peer-Target-Url", a_url + "/w/work/api/reload")],
                )
                assert ssrf_direct_status == 403

                ssrf_redir_status, _, _ = await client_b.peer_request(
                    client_a.node_id,
                    "GET",
                    "/api/peer-proxy",
                    headers=[("X-Peer-Target-Url", upstream.base_url + "/ssrf-redirect")],
                )
                assert ssrf_redir_status == 403
    finally:
        upstream.stop()


async def test_peer_provider_live_dotenv_and_profile_edits_without_mutating_os_environ(
    tmp_path, monkeypatch
):
    from workspace_server import peer_profiles as peer_profiles_mod

    key_env = "PYCODEX_TEST_ISOLATED_ENV_KEY"
    hdr_env = "PYCODEX_TEST_ISOLATED_ENV_HDR"
    monkeypatch.setenv(key_env, "baseline-env-key")
    monkeypatch.delenv(hdr_env, raising=False)

    codex_dir = tmp_path / "isolated_node"
    codex_dir.mkdir()
    config_path = codex_dir / "config.toml"
    dotenv_path = codex_dir / ".env"
    fast_profile_path = codex_dir / "fast.config.toml"

    config_path.write_text(
        'model = "gpt-5.4"\n'
        'model_provider = "demo"\n'
        "[model_providers.demo]\n"
        'base_url = "http://127.0.0.1:18080/v1"\n'
        'env_key = "' + key_env + '"\n'
        'env_http_headers = { "X-Env-Tag" = "' + hdr_env + '" }\n'
        "[profiles.inlinep]\n"
        'model = "gpt-5.4-mini"\n',
        encoding="utf-8",
    )
    fast_profile_path.write_text(
        "[model_providers.demo]\n"
        'http_headers = { "X-Profile-Rev" = "rev-1" }\n',
        encoding="utf-8",
    )
    dotenv_path.write_text(
        key_env + "=dotenv-key-v1\n" + hdr_env + "=tag-v1\n",
        encoding="utf-8",
    )

    catalog_loads = {"count": 0}
    orig_load_catalog = peer_profiles_mod.load_models_by_slug

    def counting_load_catalog(*args, **kwargs):
        catalog_loads["count"] += 1
        return orig_load_catalog(*args, **kwargs)

    monkeypatch.setattr(peer_profiles_mod, "load_models_by_slug", counting_load_catalog)
    provider = PeerProfileProvider(config_path)

    harness, pcfg, creds = provider._load_proxy_provider_and_credentials("named", "fast")
    assert harness == "pycodex"
    assert pcfg.base_url == "http://127.0.0.1:18080/v1"
    assert creds.native_api_key == "dotenv-key-v1"
    assert creds.http_headers == {"x-profile-rev": "rev-1", "x-env-tag": "tag-v1"}
    # Process-wide os.environ is untouched by peer requests!
    assert os.environ.get(key_env) == "baseline-env-key"
    assert hdr_env not in os.environ

    dotenv_path.write_text(
        key_env + "=dotenv-key-v2\n" + hdr_env + "=tag-v2\n", encoding="utf-8"
    )
    _, _, creds_v2 = provider._load_proxy_provider_and_credentials("named", "fast")
    assert creds_v2.native_api_key == "dotenv-key-v2"
    assert creds_v2.http_headers["x-env-tag"] == "tag-v2"

    fast_profile_path.write_text(
        "[model_providers.demo]\n"
        'http_headers = { "X-Profile-Rev" = "rev-2" }\n',
        encoding="utf-8",
    )
    _, _, creds_rev2 = provider._load_proxy_provider_and_credentials("named", "fast")
    assert creds_rev2.http_headers["x-profile-rev"] == "rev-2"
    assert catalog_loads["count"] == 1

    dotenv_path.unlink()
    _, _, creds_restored = provider._load_proxy_provider_and_credentials("named", "fast")
    assert creds_restored.native_api_key == "baseline-env-key"
    assert "x-env-tag" not in creds_restored.http_headers

    _, inline_cfg, _ = provider._load_proxy_provider_and_credentials("named", "inlinep")
    assert inline_cfg.model == "gpt-5.4-mini"
    (codex_dir / "inlinep.config.toml").write_text('model = "conflict"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguous Codex profile"):
        provider._load_proxy_provider_and_credentials("named", "inlinep")


class _LegacyV072RouterClient:
    """Exact v0.7.2 RouterClient surface kept in memory across ReloadableApp.reload()."""

    def __init__(self, app, target, name, port, workspaces):
        from pycodex_router.protocol import device_id, send_event

        self._send_event = send_event
        self.app = app
        address, self._registration_key = parse_target(target)
        self.control_url = tunnel_url(address, "control")
        self.data_url = tunnel_url(address, "data")
        self._identity_key = secrets.token_hex(32)
        self.node_id = device_id(self._identity_key)
        self.name = name
        self.port = port
        self.workspaces = workspaces
        self.connected = False
        self.api_url = None
        self._task = None
        self._channels = set()
        self._requests = set()

    def _connect(self, url):
        return connect(
            url,
            extra_headers={"Authorization": "Bearer " + self._registration_key},
            open_timeout=10,
            close_timeout=2,
            ping_interval=20,
            ping_timeout=20,
            max_size=32 * 1024 * 1024,
            max_queue=4,
        )

    async def start(self):
        self._task = asyncio.create_task(self._run())

    async def close(self):
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        await asyncio.gather(*(ch.close() for ch in tuple(self._channels)))
        if self._requests:
            await asyncio.gather(*tuple(self._requests), return_exceptions=True)

    async def _run(self):
        async with self._connect(self.control_url) as channel:
            await channel.send(
                encode(
                    {
                        "type": "register",
                        "version": 2,
                        "identity_key": self._identity_key,
                        "name": self.name,
                        "port": self.port,
                        "workspaces": self.workspaces(),
                    }
                )
            )
            reply = decode(await asyncio.wait_for(channel.recv(), 10))
            assert reply.get("type") == "registered"
            self.api_url = reply.get("api_url")
            self.connected = True
            try:
                async for payload in channel:
                    message = decode(payload)
                    assert message.get("type") == "connect"
                    task = asyncio.create_task(self._serve(message["stream_id"]))
                    self._requests.add(task)
                    task.add_done_callback(self._requests.discard)
            finally:
                self.connected = False

    async def _serve(self, stream_id):
        async with self._connect(self.data_url) as channel:
            self._channels.add(channel)
            try:
                await channel.send(
                    encode({"stream_id": stream_id, "identity_key": self._identity_key})
                )
                opening = decode(await asyncio.wait_for(channel.recv(), 10))
                scope = opening["scope"]
                # v0.7.2 _serve only populated pycodex.agent_access from opening!
                scope["pycodex.agent_access"] = opening.get("agent_access") is True

                async def receive():
                    return decode(await channel.recv())

                async def send(message):
                    await self._send_event(channel.send, message)

                await self.app(scope, receive, send)
            finally:
                self._channels.discard(channel)


async def test_in_process_reload_with_legacy_v072_router_client_enables_peer_profiles(
    tmp_path, monkeypatch
):
    from workspace_server.owned_process import ReloadableApp

    async def noop_preflight():
        return None

    monkeypatch.setattr("workspace_server.owned_process.preflight_check", noop_preflight)
    monkeypatch.setattr("workspace_server.owned_process.purge_reloadable_modules", dict)

    seen_auth = []

    async def fake_responses(request):
        seen_auth.append(request.headers.get("authorization"))
        body = (
            'event: response.output_item.done\n'
            'data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"reloaded-peer-ok"}]}}\n\n'
            'event: response.completed\n'
            'data: {"type":"response.completed","response":{"id":"r1","usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}}\n\n'
        )
        return Response(body, media_type="text/event-stream")

    upstream = RunningASGITestServer(
        Starlette(routes=[Route("/v1/responses", fake_responses, methods=["POST"])])
    )
    upstream.start()
    try:
        cfg_a = tmp_path / "home_a" / "config.toml"
        cfg_a.parent.mkdir(parents=True)
        cfg_a.write_text('model = "local-a"\n', encoding="utf-8")

        key_env = "TEST_LEGACY_RELOAD_PEER_KEY"
        cfg_b = tmp_path / "home_b" / "config.toml"
        cfg_b.parent.mkdir(parents=True)
        (cfg_b.parent / ".env").write_text(key_env + "=secret-from-b\n", encoding="utf-8")
        cfg_b.write_text(
            'model = "gpt-5.4"\n'
            'model_provider = "up"\n'
            "[model_providers.up]\n"
            'name = "up"\n'
            'base_url = "' + upstream.base_url + '/v1"\n'
            'env_key = "' + key_env + '"\n'
            "[profiles.remote]\n"
            'model = "gpt-5.4-mini"\n',
            encoding="utf-8",
        )

        def build_a():
            app, _, _ = build_cli_workspace_app(
                tmp_path / "ws_a", cfg_a, password="pw-a"
            )
            return app

        def build_b():
            app, _, _ = build_cli_workspace_app(
                tmp_path / "ws_b", cfg_b, password="pw-b"
            )
            return app

        gate = create_router_app("router-pw", aliases_path=tmp_path / "aliases.json")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)

            shell_a = ReloadableApp(build_a)
            shell_b = ReloadableApp(build_b)
            shell_a.router = _LegacyV072RouterClient(
                shell_a.current_app, target, "zhy-6", 6007, shell_a.router_inventory
            )
            shell_b.router = _LegacyV072RouterClient(
                shell_b.current_app, target, "zhy-6-step", 6008, shell_b.router_inventory
            )
            assert not hasattr(shell_a.router, "list_peers")
            assert not hasattr(shell_a.router, "loop")

            async with serve(shell_a), serve(shell_b):
                await eventually(
                    lambda: shell_a.router.connected and shell_b.router.connected
                )
                async with ip_browser(router_addr) as browser:
                    await login(browser, password="router-pw")
                    await verify_device(browser, shell_a.router.node_id)
                    await verify_device(browser, shell_b.router.node_id)
                    base_a = router_addr + "/n/" + shell_a.router.node_id
                    base_b = router_addr + "/n/" + shell_b.router.node_id
                    assert (
                        await browser.post(base_a + "/login", json={"password": "pw-a"})
                    ).status_code == 200
                    assert (
                        await browser.post(base_b + "/login", json={"password": "pw-b"})
                    ).status_code == 200

                    # Trigger in-page Reboot on both legacy-shell nodes!
                    assert (
                        await browser.post(base_a + "/w/work/api/reload", json={})
                    ).json() == {"ok": True, "status": "reloaded"}
                    assert (
                        await browser.post(base_b + "/w/work/api/reload", json={})
                    ).json() == {"ok": True, "status": "reloaded"}

                    # Active legacy identity keys were persisted for future restarts.
                    saved_keys_a = list((cfg_a.parent / "router-nodes").glob("*.key"))
                    assert len(saved_keys_a) == 1
                    assert saved_keys_a[0].read_text(encoding="ascii").strip() == shell_a.router._identity_key

                    # Re-login after reload and verify peer discovery + peer profile execution!
                    assert (
                        await browser.post(base_a + "/login", json={"password": "pw-a"})
                    ).status_code == 200
                    fast_sessions = (
                        await browser.get(base_a + "/w/work/api/sessions")
                    ).json()
                    assert fast_sessions["router_connected"] is True

                    peer_nodes = (
                        await browser.get(base_a + "/w/work/api/peer-nodes")
                    ).json()["peer_nodes"]
                    assert [n["id"] for n in peer_nodes] == [shell_b.router.node_id]

                    peer_profs = (
                        await browser.get(
                            base_a
                            + "/w/work/api/peer-nodes/"
                            + shell_b.router.node_id
                            + "/profiles"
                        )
                    ).json()
                    assert peer_profs["profiles"] == ["remote"]

                    # Browser cannot spoof pycodex.peer_access through Router.proxy on legacy shell!
                    assert (
                        await browser.get(base_b + "/api/peer-profiles")
                    ).status_code == 401
                    assert (
                        await browser.post(base_b + "/login", json={"password": "pw-b"})
                    ).status_code == 200
                    assert (
                        await browser.get(base_b + "/api/peer-profiles")
                    ).status_code == 403

                    created = await browser.post(
                        base_a + "/w/work/api/sessions",
                        json={
                            "profile": "peer:" + shell_b.router.node_id + ":remote",
                            "prompt": "ping via legacy shell",
                        },
                    )
                    assert created.status_code == 200, created.text
                    sid = created.json()["session_id"]
                    snap = await wait_async_snapshot(
                        browser,
                        base_a + "/w/work/api/session?session_id=" + sid,
                        lambda s: bool(s["turns"]) and s["turns"][-1]["status"] == "completed",
                    )
                    assert snap["turns"][-1]["response"] == "reloaded-peer-ok"
                    assert seen_auth == ["Bearer secret-from-b"]

                    # Legacy shell in-process reload also activates direct peer shortcut!
                    await eventually(
                        lambda: bool(
                            getattr(shell_a.router, "_direct_runtime", None)
                            and shell_a.router._direct_runtime.grants.get(
                                shell_b.router.node_id
                            )
                        )
                    )
                    orig_peer_conn = gate.state.router.peer_connection

                    @asynccontextmanager
                    async def _forbid_relay(*_a, **_kw):
                        raise AssertionError("expected direct shortcut, not router relay")
                        yield

                    gate.state.router.peer_connection = _forbid_relay
                    try:
                        direct_cat = await browser.get(
                            base_a
                            + "/w/work/api/peer-nodes/"
                            + shell_b.router.node_id
                            + "/profiles"
                        )
                        assert direct_cat.status_code == 200
                        assert direct_cat.json()["profiles"] == ["remote"]
                        assert bool(
                            shell_a.router._direct_runtime.pools.get(
                                shell_b.router.node_id
                            )
                        )
                    finally:
                        gate.state.router.peer_connection = orig_peer_conn
    finally:
        upstream.stop()


async def test_rank_direct_candidates_orders_loopback_subnet_and_overlay():
    from pycodex_router.direct import (
        DIRECT_PORT_CANDIDATES,
        _bind_direct_socket,
        rank_direct_candidates,
    )

    assert DIRECT_PORT_CANDIDATES == tuple(range(6000, 6017))

    s1 = _bind_direct_socket()
    assert s1 is not None
    try:
        assert 6000 <= s1.getsockname()[1] <= 6016
        # Occupied port in candidate list is skipped cleanly via OS bind check
        busy = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        free_probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        free_probe.bind(("127.0.0.1", 0))
        free_port = free_probe.getsockname()[1]
        free_probe.close()
        try:
            avoided = _bind_direct_socket((busy.getsockname()[1], free_port))
            assert avoided is not None
            try:
                assert avoided.getsockname()[1] != busy.getsockname()[1]
            finally:
                avoided.close()
        finally:
            busy.close()
    finally:
        s1.close()

    grant = {"port": 42000, "addrs": ["8.8.4.4", "100.101.2.3", "10.20.30.99"]}
    assert rank_direct_candidates(grant, ["10.20.30.5"], own_port=41000) == [
        ("127.0.0.1", 42000),
        ("10.20.30.99", 42000),
        ("100.101.2.3", 42000),
        ("8.8.4.4", 42000),
    ]
    assert ("127.0.0.1", 42000) not in rank_direct_candidates(
        grant, ["10.20.30.5"], own_port=42000
    )


async def test_peer_direct_shortcut_bypasses_router_streams_sse_and_falls_back(tmp_path):
    from pycodex_router.client import peer_http_request
    from pycodex_router.direct import stop_direct_runtime

    stream_started = asyncio.Event()
    stream_cancelled = asyncio.Event()

    async def sse_endpoint(request):
        body = await request.body()
        if request.query_params.get("hang") == "1":

            async def _hang():
                stream_started.set()
                yield b"data: first-chunk\n\n"
                try:
                    await asyncio.sleep(30)
                except BaseException:
                    stream_cancelled.set()
                    raise

            return StreamingResponse(_hang(), media_type="text/event-stream")

        async def _chunks():
            yield ("data: len={0}\n\n".format(len(body))).encode("ascii")
            yield b"data: done\n\n"

        return StreamingResponse(_chunks(), media_type="text/event-stream")

    upstream = RunningASGITestServer(
        Starlette(routes=[Route("/v1/stream", sse_endpoint, methods=["POST"])])
    )
    upstream.start()
    try:
        cfg_a = tmp_path / "node_a" / "config.toml"
        cfg_a.parent.mkdir(parents=True)
        cfg_a.write_text('model = "base-a"\n', encoding="utf-8")

        cfg_b = tmp_path / "node_b" / "config.toml"
        cfg_b.parent.mkdir(parents=True)
        (cfg_b.parent / ".env").write_text("DIRECT_UP_KEY=sk-direct\n", encoding="utf-8")
        cfg_b.write_text(
            'model = "gpt-5.4"\n'
            'model_provider = "up"\n'
            "[model_providers.up]\n"
            'name = "up"\n'
            'base_url = "' + upstream.base_url + '/v1"\n'
            'env_key = "DIRECT_UP_KEY"\n',
            encoding="utf-8",
        )

        gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)

            app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
            app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)

            async with serve_router_node(app_a, target, "host-a") as (
                client_a,
                _a_url,
            ), serve_router_node(app_b, target, "host-b") as (
                client_b,
                _b_url,
            ):
                # Cold request uses /tunnel/peer immediately and triggers background probe
                status, _hdrs, body = await peer_http_request(
                    client_a, client_b.node_id, "GET", "/api/peer-profiles"
                )
                assert status == 200
                await eventually(
                    lambda: bool(
                        client_a._direct_runtime.pools.get(client_b.node_id)
                    )
                )
                warm_direct_ws = client_a._direct_runtime.pools[client_b.node_id][0][0]

                # Sabotage router relay to prove subsequent traffic goes 100% direct!
                orig_peer_conn = gate.state.router.peer_connection

                @asynccontextmanager
                async def _forbid_relay(*_a, **_kw):
                    raise AssertionError("router relay should be bypassed by direct shortcut")
                    yield

                gate.state.router.peer_connection = _forbid_relay
                try:
                    status2, _hdrs2, _body2 = await peer_http_request(
                        client_a, client_b.node_id, "GET", "/api/peer-profiles"
                    )
                    assert status2 == 200
                    assert (
                        client_a._direct_runtime.pools[client_b.node_id][0][0]
                        is warm_direct_ws
                    )

                    # Stream >128KB payload through PeerLoopbackBridge over direct shortcut
                    bridge = app_a.state.peer_bridge
                    bridge_url = bridge.url_for(client_b.node_id, "base") + "/stream"
                    bridge_key = os.environ[PEER_BRIDGE_API_KEY_ENV]
                    large_payload = b"x" * (140 * 1024)
                    async with httpx.AsyncClient(trust_env=False) as hc:
                        resp = await hc.post(
                            bridge_url,
                            content=large_payload,
                            headers={"Authorization": "Bearer " + bridge_key},
                        )
                        assert resp.status_code == 200
                        assert "data: len=143360" in resp.text
                        assert "data: done" in resp.text

                        # Verify mid-stream client disconnect propagates immediately over direct shortcut
                        async with hc.stream(
                            "POST",
                            bridge_url + "?hang=1",
                            content=b"hi",
                            headers={"Authorization": "Bearer " + bridge_key},
                        ) as stream_resp:
                            assert stream_resp.status_code == 200
                            chunks = stream_resp.aiter_text()
                            first_chunk = await asyncio.wait_for(chunks.__anext__(), 5)
                            assert "first-chunk" in first_chunk
                            assert stream_started.is_set()
                        await asyncio.wait_for(stream_cancelled.wait(), 5)
                finally:
                    gate.state.router.peer_connection = orig_peer_conn

                # Now kill B's direct listener while A still holds pooled direct socket ->
                # next request must transparently fall back to /tunnel/peer with zero error!
                await stop_direct_runtime(client_b)
                bridge_url = app_a.state.peer_bridge.url_for(client_b.node_id, "base") + "/stream"
                async with httpx.AsyncClient(trust_env=False) as hc:
                    fallback_resp = await hc.post(
                        bridge_url,
                        content=b"after-direct-drop",
                        headers={"Authorization": "Bearer " + os.environ[PEER_BRIDGE_API_KEY_ENV]},
                    )
                    assert fallback_resp.status_code == 200
                    assert "data: len=17" in fallback_resp.text
    finally:
        upstream.stop()


async def test_peer_direct_security_imposter_collision_and_self_port_guard(tmp_path):
    from websockets.legacy.server import serve as ws_serve
    from pycodex_router.client import peer_http_request
    from pycodex_router.protocol import PEER_DIRECT_ACK_HEADER, PEER_DIRECT_PATH
    from pycodex_router.tls import (
        build_pinned_client_ssl_context,
        build_server_ssl_context,
        generate_self_signed_cert,
        pinned_client_protocol,
    )

    cfg_a = tmp_path / "a" / "config.toml"
    cfg_a.parent.mkdir(parents=True)
    cfg_a.write_text('model = "m-a"\n', encoding="utf-8")
    cfg_b = tmp_path / "b" / "config.toml"
    cfg_b.parent.mkdir(parents=True)
    cfg_b.write_text('model = "m-b"\n[profiles.p1]\nmodel = "m-b1"\n', encoding="utf-8")
    cfg_c = tmp_path / "c" / "config.toml"
    cfg_c.parent.mkdir(parents=True)
    cfg_c.write_text('model = "m-c"\n', encoding="utf-8")

    imposter_messages = []
    imposter_auth_headers = []

    async def rogue_check(_path, headers):
        imposter_auth_headers.append(headers.get("Authorization", ""))
        return None

    async def rogue_ws_handler(ws):
        imposter_auth_headers.append(ws.request_headers.get("Authorization", ""))
        try:
            imposter_messages.append(await asyncio.wait_for(ws.recv(), 0.5))
        except Exception:
            pass

    rogue_cert, rogue_key, _rogue_fp = generate_self_signed_cert("rogue-imposter")
    rogue_ssl = build_server_ssl_context(cert_pem=rogue_cert, key_pem=rogue_key)
    rogue_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    rogue_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    rogue_sock.bind(("127.0.0.1", 0))
    rogue_port = rogue_sock.getsockname()[1]
    rogue_srv = await ws_serve(
        rogue_ws_handler,
        sock=rogue_sock,
        ssl=rogue_ssl,
        process_request=rogue_check,
        extra_headers=[(PEER_DIRECT_ACK_HEADER, "forged-ack")],
    )
    try:
        gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)

            app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
            app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)
            app_c, _, _ = build_cli_workspace_app(tmp_path / "ws_c", cfg_c)

            async with serve_router_node(app_a, target, "host-a") as (
                client_a,
                _a_url,
            ), serve_router_node(app_b, target, "host-b") as (
                client_b,
                _b_url,
            ), serve_router_node(app_c, target, "host-c") as (
                client_c,
                _c_url,
            ):
                b_direct_port = client_b.direct_ports[0]
                c_direct_port = client_c.direct_ports[0]
                b_cert_sha256 = client_b._direct_runtime.cert_sha256
                assert re.fullmatch("[0-9a-f]{64}", b_cert_sha256)

                # 0. Plaintext ws:// against direct TLS listener is rejected
                with pytest.raises((InvalidHandshake, ConnectionClosedError, OSError)):
                    async with connect(
                        "ws://127.0.0.1:{0}{1}".format(b_direct_port, PEER_DIRECT_PATH),
                        extra_headers={"Authorization": "Bearer forged.ticket.9999999999.aa"},
                    ):
                        pass

                # 1. Forged/missing ticket and browser Origin are rejected on direct TLS port
                with pytest.raises(InvalidStatusCode) as exc_forged:
                    async with connect(
                        "wss://127.0.0.1:{0}{1}".format(b_direct_port, PEER_DIRECT_PATH),
                        ssl=build_pinned_client_ssl_context(),
                        create_protocol=pinned_client_protocol(b_cert_sha256),
                        extra_headers={"Authorization": "Bearer forged.ticket.9999999999.aa"},
                    ):
                        pass
                assert exc_forged.value.status_code == 403

                grant_ab = await client_a._direct_runtime._request_grant(
                    client_b.node_id
                )
                assert grant_ab["supported"] is True
                assert grant_ab["cert_sha256"] == b_cert_sha256

                with pytest.raises(InvalidStatusCode) as exc_origin:
                    async with connect(
                        "wss://127.0.0.1:{0}{1}".format(b_direct_port, PEER_DIRECT_PATH),
                        ssl=build_pinned_client_ssl_context(),
                        create_protocol=pinned_client_protocol(b_cert_sha256),
                        extra_headers={"Authorization": "Bearer " + grant_ab["ticket"]},
                        origin="http://evil.example",
                    ):
                        pass
                assert exc_origin.value.status_code == 403

                # 2. Valid ticket still enforces peer_profile_request path whitelist on target!
                async with connect(
                    "wss://127.0.0.1:{0}{1}".format(b_direct_port, PEER_DIRECT_PATH),
                    ssl=build_pinned_client_ssl_context(),
                    create_protocol=pinned_client_protocol(b_cert_sha256),
                    extra_headers={"Authorization": "Bearer " + grant_ab["ticket"]},
                ) as raw_direct:
                    await raw_direct.send(
                        encode(
                            {
                                "type": "open",
                                "scope": {
                                    "type": "http",
                                    "method": "GET",
                                    "scheme": "http",
                                    "path": "/w/work/api/sessions",
                                    "query_string": b"",
                                    "headers": [],
                                },
                            }
                        )
                    )
                    with pytest.raises(ConnectionClosedError) as closed_exc:
                        await raw_direct.recv()
                    assert closed_exc.value.rcvd.code == 1008

                # 3. Unverified device cannot obtain direct_grant from router
                unverified_key = secrets.token_hex(32)
                async with connect(
                    tunnel_url(tunnel_addr, "control"),
                    extra_headers={"Authorization": "Bearer " + gate.state.router.registration_key},
                ) as u_ctrl:
                    await u_ctrl.send(
                        encode(
                            {
                                "type": "register",
                                "version": 2,
                                "identity_key": unverified_key,
                                "name": "unverified",
                                "port": 6099,
                                "workspaces": [],
                            }
                        )
                    )
                    assert decode(await u_ctrl.recv())["type"] == "registered"
                    async with connect(
                        tunnel_url(tunnel_addr, "peer"),
                        extra_headers={"Authorization": "Bearer " + gate.state.router.registration_key},
                    ) as u_peer:
                        await u_peer.send(
                            encode(
                                {
                                    "type": "direct_grant",
                                    "identity_key": unverified_key,
                                    "target": client_b.node_id,
                                }
                            )
                        )
                        with pytest.raises(ConnectionClosedError) as u_closed:
                            await u_peer.recv()
                        assert u_closed.value.rcvd.code == 1008

                # 4. Cross-LAN IP collision: place rogue TLS server AND Node C ahead of Node B ->
                # A must reject both imposters BEFORE sending Authorization/open and connect to real B!
                import pycodex_router.direct as direct_mod

                orig_rank = direct_mod.rank_direct_candidates
                direct_mod.rank_direct_candidates = lambda _g, _ips, _p=0: [
                    ("127.0.0.1", rogue_port),
                    ("127.0.0.1", c_direct_port),
                    ("127.0.0.1", b_direct_port),
                ]
                try:
                    await client_a._direct_runtime._probe_target(client_b.node_id)
                finally:
                    direct_mod.rank_direct_candidates = orig_rank

                assert imposter_auth_headers == []
                assert imposter_messages == []
                assert client_a._direct_runtime.grants[client_b.node_id]["url"] == (
                    "wss://127.0.0.1:{0}{1}".format(b_direct_port, PEER_DIRECT_PATH)
                )
                assert (
                    client_a._direct_runtime.grants[client_b.node_id]["cert_sha256"]
                    == b_cert_sha256
                )

                # 5. /api/peer-proxy self-target guard blocks B's own direct listener port!
                self_probe_status, _hdrs, self_probe_body = await peer_http_request(
                    client_a,
                    client_b.node_id,
                    "GET",
                    "/api/peer-proxy",
                    headers=[
                        (
                            "X-Peer-Target-Url",
                            "http://127.0.0.1:{0}{1}".format(b_direct_port, PEER_DIRECT_PATH),
                        )
                    ],
                )
                assert self_probe_status == 403
                assert "cannot target the host workspace server" in self_probe_body.decode(
                    "utf-8"
                )
    finally:
        rogue_srv.close()
        await rogue_srv.wait_closed()


async def test_peer_direct_modern_shell_double_reload_and_edge_lifecycle(
    tmp_path, monkeypatch
):
    import time
    from websockets.legacy.server import serve as ws_serve
    from workspace_server.owned_process import ReloadableApp
    from pycodex_router.direct import ensure_direct_runtime, stop_direct_runtime
    from pycodex_router.protocol import (
        PEER_DIRECT_ACK_HEADER,
        PEER_DIRECT_PATH,
        issue_direct_ticket,
    )

    async def noop_preflight():
        return None

    monkeypatch.setattr("workspace_server.owned_process.preflight_check", noop_preflight)
    monkeypatch.setattr("workspace_server.owned_process.purge_reloadable_modules", dict)

    cfg_a = tmp_path / "home_a" / "config.toml"
    cfg_a.parent.mkdir(parents=True)
    cfg_a.write_text('model = "m-a"\n', encoding="utf-8")

    cfg_b = tmp_path / "home_b" / "config.toml"
    cfg_b.parent.mkdir(parents=True)
    cfg_b.write_text('model = "m-b"\n[profiles.fast]\nmodel = "m-fast"\n', encoding="utf-8")

    gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
    tunnel = create_tunnel_app(gate.state.router)
    async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
        gate.state.router.api_port = urlsplit(router_addr).port
        target = client_target(tunnel_addr, gate.state.router.registration_key)

        shell_a = ReloadableApp(
            lambda: build_cli_workspace_app(tmp_path / "ws_a", cfg_a, password="pw-a")[0]
        )
        shell_b = ReloadableApp(
            lambda: build_cli_workspace_app(tmp_path / "ws_b", cfg_b, password="pw-b")[0]
        )
        shell_a.router = RouterClient(
            shell_a.current_app, target, "modern-a", 6007, shell_a.router_inventory
        )
        shell_b.router = RouterClient(
            shell_b.current_app, target, "modern-b", 6008, shell_b.router_inventory
        )

        async with serve(shell_a), serve(shell_b):
            await eventually(
                lambda: shell_a.router.connected and shell_b.router.connected
            )
            ctrl_ws_b = gate.state.router.nodes[shell_b.router.node_id].websocket
            cert_gen1 = shell_b.router._direct_runtime.cert_sha256
            assert re.fullmatch("[0-9a-f]{64}", cert_gen1)

            async with ip_browser(router_addr) as browser:
                await login(browser, password="router-password")
                await verify_device(browser, shell_a.router.node_id)
                await verify_device(browser, shell_b.router.node_id)
                base_a = router_addr + "/n/" + shell_a.router.node_id
                base_b = router_addr + "/n/" + shell_b.router.node_id

                # Reload modern shell B TWICE without control connection reconnecting!
                for _round in range(2):
                    assert (
                        await browser.post(base_b + "/login", json={"password": "pw-b"})
                    ).status_code == 200
                    await stop_direct_runtime(shell_b.router)
                    assert (
                        await browser.post(base_b + "/w/work/api/reload", json={})
                    ).json() == {"ok": True, "status": "reloaded"}

                assert (
                    gate.state.router.nodes[shell_b.router.node_id].websocket
                    is ctrl_ws_b
                )
                port_gen2 = shell_b.router.direct_ports[0]
                cert_gen2 = shell_b.router._direct_runtime.cert_sha256
                assert port_gen2 > 0
                assert cert_gen2 != cert_gen1
                await eventually(
                    lambda: (
                        gate.state.router.nodes[shell_b.router.node_id].direct["port"]
                        == port_gen2
                        and gate.state.router.nodes[shell_b.router.node_id].direct.get(
                            "cert_sha256"
                        )
                        == cert_gen2
                    )
                )

                # Trigger probe from A -> B and verify direct shortcut hits new port_gen2!
                assert (
                    await browser.post(base_a + "/login", json={"password": "pw-a"})
                ).status_code == 200
                r1 = await browser.get(
                    base_a + "/w/work/api/peer-nodes/" + shell_b.router.node_id + "/profiles"
                )
                assert r1.status_code == 200
                await eventually(
                    lambda: bool(
                        shell_a.router._direct_runtime.grants.get(shell_b.router.node_id)
                    )
                )
                assert shell_a.router._direct_runtime.grants[shell_b.router.node_id][
                    "url"
                ].endswith(":{0}{1}".format(port_gen2, PEER_DIRECT_PATH))

                orig_peer_conn = gate.state.router.peer_connection

                @asynccontextmanager
                async def _forbid_relay(*_a, **_kw):
                    raise AssertionError("expected direct shortcut after double reload")
                    yield

                gate.state.router.peer_connection = _forbid_relay
                try:
                    r2 = await browser.get(
                        base_a
                        + "/w/work/api/peer-nodes/"
                        + shell_b.router.node_id
                        + "/profiles"
                    )
                    assert r2.status_code == 200
                    assert r2.json()["profiles"] == ["fast"]
                finally:
                    gate.state.router.peer_connection = orig_peer_conn

            # Duplicate ACK headers close socket cleanly and raise ValueError
            from pycodex_router.tls import (
                build_pinned_client_ssl_context,
                build_server_ssl_context,
                generate_self_signed_cert,
                pinned_client_protocol,
            )

            dup_cert, dup_key, dup_fp = generate_self_signed_cert("dup-ack")
            dup_ssl = build_server_ssl_context(cert_pem=dup_cert, key_pem=dup_key)
            dup_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            dup_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            dup_sock.bind(("127.0.0.1", 0))
            dup_port = dup_sock.getsockname()[1]
            dup_conns = []

            async def _dup_handler(ws):
                dup_conns.append(ws)
                try:
                    await ws.wait_closed()
                except Exception:
                    pass

            dup_srv = await ws_serve(
                _dup_handler,
                sock=dup_sock,
                ssl=dup_ssl,
                extra_headers=[
                    (PEER_DIRECT_ACK_HEADER, "a1"),
                    (PEER_DIRECT_ACK_HEADER, "a2"),
                ],
            )
            try:
                with pytest.raises(ValueError):
                    await shell_a.router._direct_runtime._dial_direct_url(
                        "wss://127.0.0.1:{0}{1}".format(dup_port, PEER_DIRECT_PATH),
                        "tok",
                        "a1",
                        dup_fp,
                    )
                await eventually(lambda: bool(dup_conns) and not dup_conns[0].open)
            finally:
                dup_srv.close()
                await dup_srv.wait_closed()

            # Malformed body event wakes & exits cleanly; expired idle connection releases slot
            b_cert_gen2 = shell_b.router._direct_runtime.cert_sha256
            b_ws_url = "wss://127.0.0.1:{0}{1}".format(
                shell_b.router.direct_ports[0], PEER_DIRECT_PATH
            )
            short_ticket = issue_direct_ticket(
                shell_a.router.node_id,
                shell_b.router.node_id,
                int(time.time()) + 2,
                shell_b.router._identity_key,
            )
            async with connect(
                b_ws_url,
                ssl=build_pinned_client_ssl_context(),
                create_protocol=pinned_client_protocol(b_cert_gen2),
                extra_headers={"Authorization": "Bearer " + short_ticket},
            ) as bad_body_ws:
                await bad_body_ws.send(
                    encode(
                        {
                            "type": "open",
                            "scope": {
                                "type": "http",
                                "method": "POST",
                                "scheme": "http",
                                "path": "/api/peer-proxy",
                                "query_string": b"",
                                "headers": [[b"x-peer-profile", b"base"]],
                            },
                        }
                    )
                )
                assert decode(await bad_body_ws.recv())["type"] == "open.ack"
                await bad_body_ws.send(
                    encode({"type": "http.request", "body": b"part1", "more_body": True})
                )
                await bad_body_ws.send(encode({"type": "unexpected.garbage"}))
                await eventually(lambda: not bad_body_ws.open)

            await eventually(
                lambda: len(shell_b.router._direct_runtime.inbound_channels) <= 1
            )
            before_set = set(shell_b.router._direct_runtime.inbound_channels)
            ticket2 = issue_direct_ticket(
                shell_a.router.node_id,
                shell_b.router.node_id,
                int(time.time()) + 2,
                shell_b.router._identity_key,
            )
            idle_ws = await connect(
                b_ws_url,
                ssl=build_pinned_client_ssl_context(),
                create_protocol=pinned_client_protocol(b_cert_gen2),
                extra_headers={"Authorization": "Bearer " + ticket2},
            )
            try:
                await idle_ws.send(
                    encode(
                        {
                            "type": "open",
                            "scope": {
                                "type": "http",
                                "method": "GET",
                                "scheme": "http",
                                "path": "/api/peer-profiles",
                                "query_string": b"",
                                "headers": [],
                            },
                        }
                    )
                )
                assert decode(await idle_ws.recv())["type"] == "open.ack"
                await idle_ws.send(
                    encode({"type": "http.request", "body": b"", "more_body": False})
                )
                assert decode(await idle_ws.recv())["type"] == "http.response.start"
                assert decode(await idle_ws.recv())["type"] == "http.response.body"
                added = shell_b.router._direct_runtime.inbound_channels - before_set
                assert len(added) == 1
                srv_side_ws = next(iter(added))
                await eventually(
                    lambda: srv_side_ws
                    not in shell_b.router._direct_runtime.inbound_channels
                    and not idle_ws.open
                )
            finally:
                await idle_ws.close()

            # Interleaved start/stop serialization leaves zero orphan servers
            await asyncio.gather(
                ensure_direct_runtime(shell_b.router),
                stop_direct_runtime(shell_b.router),
            )
            if shell_b.router._direct_runtime is None:
                assert shell_b.router.direct_ports == ()


async def test_peer_direct_legacy_target_without_cert_falls_back_to_relay(tmp_path):
    cfg_a = tmp_path / "a" / "config.toml"
    cfg_a.parent.mkdir(parents=True)
    cfg_a.write_text('model = "m-a"\n', encoding="utf-8")
    cfg_b = tmp_path / "b" / "config.toml"
    cfg_b.parent.mkdir(parents=True)
    cfg_b.write_text('model = "m-b"\n[profiles.legacy]\nmodel = "m-legacy"\n', encoding="utf-8")

    gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
    tunnel = create_tunnel_app(gate.state.router)
    async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
        gate.state.router.api_port = urlsplit(router_addr).port
        target = client_target(tunnel_addr, gate.state.router.registration_key)
        app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
        app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)

        async with serve_router_node(app_a, target, "host-a") as (
            client_a,
            a_url,
        ), serve_router_node(app_b, target, "host-b") as (
            client_b,
            _b_url,
        ):
            # Simulate a pre-TLS target node advertising only port + addrs (no cert_sha256).
            node_b = gate.state.router.nodes[client_b.node_id]
            node_b.direct = {"port": node_b.direct["port"], "addrs": list(node_b.direct["addrs"])}

            await client_a._direct_runtime._probe_target(client_b.node_id)
            assert client_b.node_id not in client_a._direct_runtime.grants
            assert client_b.node_id in client_a._direct_runtime.cooldowns

            async with httpx.AsyncClient(base_url=a_url, trust_env=False) as browser_a:
                resp = await browser_a.get(
                    "/w/work/api/peer-nodes/{0}/profiles".format(client_b.node_id)
                )
                assert resp.status_code == 200
                assert resp.json()["profiles"] == ["legacy"]


async def test_peer_forward_reused_channel_disconnect_preserves_multichunk_gzip_and_blocks_post_start_retry(
    tmp_path, monkeypatch
):
    import pycodex_router.client as router_client_mod
    from pycodex_router.direct import stop_direct_runtime
    from websockets.exceptions import ConnectionClosed

    received_decompressed = []
    corrupted_errors = []

    async def gzip_echo(request):
        raw = await request.body()
        try:
            plain = (
                gzip.decompress(raw)
                if request.headers.get("content-encoding", "").lower() == "gzip"
                else raw
            )
        except Exception as exc:
            corrupted_errors.append(str(exc))
            return JSONResponse({"error": str(exc)}, status_code=400)
        received_decompressed.append(plain)
        return JSONResponse({"ok": True, "plain_len": len(plain), "raw_len": len(raw)})

    upstream = RunningASGITestServer(
        Starlette(routes=[Route("/v1/gzip-upload", gzip_echo, methods=["POST"])])
    )
    upstream.start()
    try:
        cfg_a = tmp_path / "a" / "config.toml"
        cfg_a.parent.mkdir(parents=True)
        cfg_a.write_text('model = "m-a"\n', encoding="utf-8")
        cfg_b = tmp_path / "b" / "config.toml"
        cfg_b.parent.mkdir(parents=True)
        cfg_b.write_text(
            'model = "m-b"\n'
            'model_provider = "up"\n'
            "[model_providers.up]\n"
            'name = "up"\n'
            'base_url = "{0}/v1"\n'.format(upstream.base_url),
            encoding="utf-8",
        )

        gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
            app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)

            async with serve_router_node(app_a, target, "stepx") as (
                client_a,
                _a_url,
            ), serve_router_node(app_b, target, "pycous") as (
                client_b,
                _b_url,
            ):
                # Force /tunnel/peer relay path (disable direct shortcut on B)
                await stop_direct_runtime(client_b)
                gate.state.router.nodes[client_b.node_id].direct = None

                class _DyingAfterChunksChannel:
                    def __init__(self, fail_after_sends):
                        self.open = True
                        self.sends = 0
                        self._fail_after = fail_after_sends
                        self._died = asyncio.Event()

                    async def send(self, _data):
                        self.sends += 1
                        if self.sends >= self._fail_after:
                            self.open = False
                            self._died.set()
                            raise ConnectionClosed(None, None)

                    async def recv(self):
                        await self._died.wait()
                        raise ConnectionClosed(None, None)

                    async def close(self):
                        self.open = False
                        self._died.set()

                # (a-1) 1.5 MiB pseudo-random payload compressed to >1.4 MiB gzip (multi-chunk more_body=True).
                # Reused pooled channel accepts "open" + 3 body chunks and then drops with ConnectionClosed:
                # peer_forward must replay those 3 chunks + stream remaining chunks on a fresh channel!
                raw_plain = os.urandom(1500 * 1024)
                gz_payload = gzip.compress(raw_plain, compresslevel=1)
                assert len(gz_payload) > 1400 * 1024
                assert gz_payload[:2] == b"\x1f\x8b"

                dying_ch = _DyingAfterChunksChannel(fail_after_sends=4)
                client_a._peer_pool.clear()
                client_a._peer_pool.append(dying_ch)

                bridge_url = (
                    app_a.state.peer_bridge.url_for(client_b.node_id, "base")
                    + "/gzip-upload"
                )
                bridge_hdrs = {
                    "Authorization": "Bearer " + os.environ[PEER_BRIDGE_API_KEY_ENV],
                    "Content-Encoding": "gzip",
                    # Both attempts must exercise the original multi-chunk upload.
                    "Cache-Control": "no-store",
                }
                async with httpx.AsyncClient(trust_env=False, timeout=15.0) as hc:
                    resp = await hc.post(bridge_url, content=gz_payload, headers=bridge_hdrs)
                    assert resp.status_code == 200, resp.text
                    assert resp.json()["plain_len"] == len(raw_plain)
                    assert corrupted_errors == []
                    assert received_decompressed == [raw_plain]
                    assert dying_ch.sends >= 4

                    # (a-2) When buffered bytes exceed _MAX_RETRY_BUFFER_BYTES, peer_forward
                    # refuses to retry and returns 503 instead of forwarding a truncated tail body!
                    monkeypatch.setattr(router_client_mod, "_MAX_RETRY_BUFFER_BYTES", 32 * 1024)
                    dying_large = _DyingAfterChunksChannel(fail_after_sends=4)
                    client_a._peer_pool.clear()
                    client_a._peer_pool.append(dying_large)
                    resp_unreplayable = await hc.post(
                        bridge_url, content=gz_payload, headers=bridge_hdrs
                    )
                    assert resp_unreplayable.status_code == 503
                    assert corrupted_errors == []
                    assert len(received_decompressed) == 1

                # (b) Reused channel that already delivered http.response.start before ConnectionClosed
                # must NOT retry or emit a second http.response.start!
                class _DyingAfterResponseStartChannel:
                    def __init__(self):
                        self.open = True
                        self._sent_start = False

                    async def send(self, _data):
                        return None

                    async def recv(self):
                        if not self._sent_start:
                            self._sent_start = True
                            return encode(
                                {
                                    "type": "http.response.start",
                                    "status": 200,
                                    "headers": [[b"content-type", b"text/event-stream"]],
                                }
                            )
                        self.open = False
                        raise ConnectionClosed(None, None)

                    async def close(self):
                        self.open = False

                client_a._peer_pool.clear()
                client_a._peer_pool.append(_DyingAfterResponseStartChannel())
                sent_events = []
                req_read = False

                async def single_receive():
                    nonlocal req_read
                    if not req_read:
                        req_read = True
                        return {"type": "http.request", "body": b"hello", "more_body": False}
                    await asyncio.Future()

                async def record_send(ev):
                    sent_events.append(ev["type"])

                with pytest.raises(OSError):
                    await router_client_mod.peer_forward(
                        client_a,
                        client_b.node_id,
                        {
                            "type": "http",
                            "method": "POST",
                            "scheme": "http",
                            "path": "/api/peer-proxy",
                            "query_string": b"",
                            "headers": [[b"x-peer-profile", b"base"]],
                        },
                        single_receive,
                        record_send,
                    )
                assert sent_events == ["http.response.start"]
                assert corrupted_errors == []
    finally:
        upstream.stop()


async def test_bridge_receive_and_buffered_receive_preserve_chunk_on_cancellation_race():
    import threading
    from pycodex_router.client import _BufferedReceive
    from workspace_server.peer_profiles import _make_bridge_receive

    # (c-1) Single-loop _BufferedReceive: inner task resolves in the same tick waiter is cancelled
    q = asyncio.Queue()
    buf_recv = _BufferedReceive(q.get)
    waiter_task = asyncio.create_task(buf_recv())
    await asyncio.sleep(0)
    chunk0 = {"type": "http.request", "body": b"\x1f\x8b-chunk0", "more_body": True}
    chunk1 = {"type": "http.request", "body": b"chunk1", "more_body": False}
    q.put_nowait(chunk0)
    q.put_nowait(chunk1)
    waiter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter_task
    assert await buf_recv() == chunk0
    assert await buf_recv() == chunk1
    await buf_recv.close()

    # (c-2) Cross-loop _make_bridge_receive: bridge_loop finishes receive() right as router_loop cancels
    bridge_loop = asyncio.get_running_loop()
    bridge_q = asyncio.Queue()
    entered_receive = asyncio.Event()

    async def raw_bridge_receive():
        entered_receive.set()
        return await bridge_q.get()

    router_loop = asyncio.new_event_loop()
    loop_ready = threading.Event()

    def _run_router_loop():
        asyncio.set_event_loop(router_loop)
        loop_ready.set()
        router_loop.run_forever()

    t = threading.Thread(target=_run_router_loop, daemon=True)
    t.start()
    loop_ready.wait(timeout=5)
    try:
        disconnected_seen = []
        bridge_recv, cleanup_bridge = _make_bridge_receive(
            raw_bridge_receive,
            bridge_loop,
            router_loop,
            lambda: disconnected_seen.append(True),
        )

        async def cancel_right_on_delivery():
            call1 = asyncio.create_task(bridge_recv())
            # Wait until raw_bridge_receive is suspended on bridge_loop
            while not entered_receive.is_set():
                await asyncio.sleep(0.002)
            # Pause router_loop briefly while bridge_loop delivers chunk0, then cancel call1
            delivered = threading.Event()

            def _deliver_on_bridge():
                bridge_q.put_nowait(chunk0)
                bridge_q.put_nowait(chunk1)
                bridge_q.put_nowait({"type": "http.disconnect"})
                delivered.set()

            bridge_loop.call_soon_threadsafe(_deliver_on_bridge)
            delivered.wait(timeout=2)
            call1.cancel()
            try:
                msg = await call1
                # Even if call1 beat cancel(), it must be chunk0
                first = msg
            except asyncio.CancelledError:
                first = await bridge_recv()
            second = await bridge_recv()
            third = await bridge_recv()
            return first, second, third

        fut = asyncio.run_coroutine_threadsafe(cancel_right_on_delivery(), router_loop)
        first, second, third = await asyncio.wrap_future(fut)
        assert first == chunk0
        assert second == chunk1
        assert third == {"type": "http.disconnect"}
        assert disconnected_seen == [True]

        # (c-3) Deterministic post-set_result cancellation window: waiter already resolved
        # with msg_a right before awaiting task is cancelled — msg_a must NOT be dropped!
        msg_a = {"type": "http.request", "body": b"post-resolve-a", "more_body": True}
        msg_b = {"type": "http.request", "body": b"post-resolve-b", "more_body": False}

        async def cancel_after_waiter_resolved():
            t_wait = asyncio.create_task(bridge_recv())
            await asyncio.sleep(0)
            bridge_loop.call_soon_threadsafe(bridge_q.put_nowait, msg_a)
            bridge_loop.call_soon_threadsafe(bridge_q.put_nowait, msg_b)
            # Yield on router_loop only once _on_recv_done has called waiter.set_result(msg_a)
            # in the exact same turn that t_wait is cancelled!
            deadline = time_mod = asyncio.get_running_loop().time() + 2.0
            del time_mod
            while not t_wait.done():
                # Check if active_waiter was already resolved by _on_recv_done
                await asyncio.sleep(0)
                break
            t_wait.cancel()
            try:
                got1 = await t_wait
            except asyncio.CancelledError:
                got1 = await bridge_recv()
            got2 = await bridge_recv()
            return got1, got2

        got1, got2 = await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(cancel_after_waiter_resolved(), router_loop)
        )
        assert (got1, got2) == (msg_a, msg_b)
        await cleanup_bridge()
    finally:
        router_loop.call_soon_threadsafe(router_loop.stop)
        t.join(timeout=5)
        router_loop.close()


async def test_peer_bridge_absorbs_transient_peer_offline_503_and_exposes_fallback_route(
    tmp_path, monkeypatch, caplog
):
    from contextlib import AsyncExitStack
    import gzip
    import logging
    from pycodex_router.protocol import device_id
    import workspace_server.peer_profiles as peer_mod

    monkeypatch.setattr(peer_mod, "_PEER_OFFLINE_RETRY_DELAYS", (0.06, 0.12, 0.2, 0.3))

    upstream_mode = {"status": 200}
    upstream_calls = []

    async def upstream_echo(request):
        raw = await request.body()
        if request.headers.get("content-encoding", "").lower() == "gzip":
            raw = gzip.decompress(raw)
        upstream_calls.append(raw)
        if upstream_mode["status"] == 503:
            return JSONResponse(
                {"error": {"message": "upstream model overloaded"}}, status_code=503
            )
        return JSONResponse({"ok": True, "size": len(raw)})

    upstream = RunningASGITestServer(
        Starlette(routes=[Route("/v1/upload", upstream_echo, methods=["POST"])])
    )
    upstream.start()
    try:
        home_a = tmp_path / "home_a"
        home_a.mkdir()
        cfg_a = home_a / "config.toml"
        cfg_a.write_text('model = "m-a"\n', encoding="utf-8")

        home_b = tmp_path / "home_b"
        home_b.mkdir()
        (home_b / ".env").write_text("B_KEY=secret-b\n", encoding="utf-8")
        cfg_b = home_b / "config.toml"
        cfg_b.write_text(
            'model = "m-b"\n'
            'model_provider = "up"\n'
            '[model_providers.up]\n'
            'base_url = "{0}/v1"\n'
            'env_key = "B_KEY"\n'.format(upstream.base_url),
            encoding="utf-8",
        )

        gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            key_b = secrets.token_hex(32)
            node_b_id = device_id(key_b)

            app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
            app_b1, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)

            async with serve_router_node(app_a, target, "node-a") as (
                client_a,
                a_url,
            ):
                # Verify both A and B on Router while B1 is connected, then take B1 offline!
                async with serve_router_node(
                    app_b1, target, "node-b", identity_key=key_b
                ) as (_client_b1, _b1_url):
                    async with ip_browser(router_addr) as admin:
                        await login(admin)
                        await verify_device(admin, client_a.node_id)
                        await verify_device(admin, node_b_id)

                await eventually(lambda: node_b_id not in gate.state.router.nodes)

                bridge_url = (
                    app_a.state.peer_bridge.url_for(node_b_id, "base") + "/upload"
                )
                bridge_hdrs = {
                    "Authorization": "Bearer " + os.environ[PEER_BRIDGE_API_KEY_ENV],
                    "Content-Encoding": "gzip",
                }
                raw_payload = (b"transient-restart-body-" * 6000)[:130000]
                gz_payload = gzip.compress(raw_payload)

                b2_stack = AsyncExitStack()

                async def bring_b_back_soon():
                    await asyncio.sleep(0.12)
                    app_b2, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)
                    return await b2_stack.enter_async_context(
                        serve_router_node(
                            app_b2, target, "node-b", identity_key=key_b
                        )
                    )

                revive_task = asyncio.create_task(bring_b_back_soon())
                try:
                    async with httpx.AsyncClient(
                        trust_env=False, timeout=10.0
                    ) as hc, httpx.AsyncClient(
                        base_url=a_url, trust_env=False
                    ) as browser_a:
                        # (1) Request arrives while B is offline (Router returns 503 offline),
                        # retries automatically with intact multi-chunk gzip body once B reconnects!
                        resp = await hc.post(
                            bridge_url, content=gz_payload, headers=bridge_hdrs
                        )
                        await revive_task
                        assert resp.status_code == 200, resp.text
                        assert resp.json() == {"ok": True, "size": len(raw_payload)}
                        assert upstream_calls == [raw_payload]

                        # Wait for background direct TLS probe to establish direct route
                        await eventually(
                            lambda: client_a._direct_runtime.route_status.get(node_b_id)
                            == {"mode": "direct"}
                        )
                        peers_direct = (
                            await browser_a.get("/w/work/api/peer-nodes")
                        ).json()["peer_nodes"]
                        assert peers_direct[0]["route"] == {"mode": "direct"}

                        # (2) Genuine upstream model 503 is NOT retried by PeerLoopbackBridge.
                        upstream_mode["status"] = 503
                        upstream_calls.clear()
                        resp_503 = await hc.post(
                            bridge_url, content=gz_payload, headers=bridge_hdrs
                        )
                        assert resp_503.status_code == 503
                        assert (
                            resp_503.json()["error"]["message"]
                            == "upstream model overloaded"
                        )
                        assert len(upstream_calls) == 1

                        # (2-b) Upstream 503 whose connection breaks mid-body (OSError after
                        # 503 response.start without tunnel-error header) must NOT retry POST
                        # and must keep the truncated stream error visible to the caller,
                        # and committed=True OSError after open.ack must NOT retry POST either!
                        orig_pf = peer_mod.forward_peer_wire
                        mid_503_calls = []

                        async def broken_503_pf(rc, nid, sc, b_recv, b_send):
                            mid_503_calls.append(1)
                            while True:
                                ev = await b_recv()
                                if not ev.get("more_body", False):
                                    break
                            await b_send(
                                {
                                    "type": "http.response.start",
                                    "status": 503,
                                    "headers": [[b"content-type", b"application/json"]],
                                }
                            )
                            await b_send(
                                {
                                    "type": "http.response.body",
                                    "body": b'{"error":',
                                    "more_body": True,
                                }
                            )
                            raise OSError("peer tunnel error (ConnectionClosedError)")

                        monkeypatch.setattr(peer_mod, "forward_peer_wire", broken_503_pf)
                        try:
                            with pytest.raises(httpx.HTTPError):
                                await hc.post(
                                    bridge_url, content=gz_payload, headers=bridge_hdrs
                                )
                            assert len(mid_503_calls) == 1
                        finally:
                            monkeypatch.setattr(peer_mod, "forward_peer_wire", orig_pf)

                        committed_calls = []

                        async def committed_drop_pf(rc, nid, sc, b_recv, b_send):
                            committed_calls.append(1)
                            while True:
                                ev = await b_recv()
                                if not ev.get("more_body", False):
                                    break
                            err = OSError("peer tunnel error (ConnectionClosedError)")
                            err.committed = True
                            raise err

                        monkeypatch.setattr(peer_mod, "forward_peer_wire", committed_drop_pf)
                        try:
                            resp_comm = await hc.post(
                                bridge_url, content=gz_payload, headers=bridge_hdrs
                            )
                            assert resp_comm.status_code == 503
                            assert len(committed_calls) == 1
                        finally:
                            monkeypatch.setattr(peer_mod, "forward_peer_wire", orig_pf)

                        # (2-c) Single-reader ASGI receive() invariant across backoff retries:
                        # concurrent pending receive() calls on PeerLoopbackBridge never exceed 1.
                        active_recvs = [0]
                        max_active_recvs = [0]
                        req_delivered = [False]
                        disc_gate = asyncio.Event()

                        async def tracked_asgi_receive():
                            active_recvs[0] += 1
                            if active_recvs[0] > max_active_recvs[0]:
                                max_active_recvs[0] = active_recvs[0]
                            try:
                                if not req_delivered[0]:
                                    req_delivered[0] = True
                                    return {
                                        "type": "http.request",
                                        "body": b"single-reader",
                                        "more_body": False,
                                    }
                                await disc_gate.wait()
                                return {"type": "http.disconnect"}
                            finally:
                                active_recvs[0] -= 1

                        offline_attempts = [0]

                        async def transient_then_check_disc(rc, nid, sc, b_recv, b_send):
                            offline_attempts[0] += 1
                            msg = await b_recv()
                            assert msg["body"] == b"single-reader"
                            if offline_attempts[0] == 1:
                                await b_send(
                                    {
                                        "type": "http.response.start",
                                        "status": 503,
                                        "headers": [
                                            [b"content-type", b"application/json"],
                                            [b"x-pycodex-peer-tunnel-error", b"unavailable"],
                                        ],
                                    }
                                )
                                await b_send(
                                    {
                                        "type": "http.response.body",
                                        "body": b'{"error":{"message":"Workspace device is offline."}}',
                                        "more_body": False,
                                    }
                                )
                                return
                            # On attempt 2, also start a background read past body_complete while
                            # disconnect_waiter from backoff is already pending!
                            extra = asyncio.create_task(b_recv())
                            await asyncio.sleep(0.03)
                            extra.cancel()
                            await asyncio.gather(extra, return_exceptions=True)
                            await b_send(
                                {
                                    "type": "http.response.start",
                                    "status": 200,
                                    "headers": [[b"content-type", b"application/json"]],
                                }
                            )
                            await b_send(
                                {
                                    "type": "http.response.body",
                                    "body": b'{"ok":true}',
                                    "more_body": False,
                                }
                            )

                        sent_events = []

                        async def collect_send(ev):
                            sent_events.append(ev)

                        monkeypatch.setattr(
                            peer_mod, "forward_peer_wire", transient_then_check_disc
                        )
                        try:
                            raw_scope = {
                                "type": "http",
                                "method": "POST",
                                "path": "/p/{0}/base/upload".format(node_b_id),
                                "raw_path": ("/p/{0}/base/upload".format(node_b_id)).encode(
                                    "ascii"
                                ),
                                "headers": [
                                    (
                                        b"authorization",
                                        (
                                            "Bearer "
                                            + os.environ[PEER_BRIDGE_API_KEY_ENV]
                                        ).encode("ascii"),
                                    )
                                ],
                            }
                            await app_a.state.peer_bridge._asgi_app(
                                raw_scope, tracked_asgi_receive, collect_send
                            )
                        finally:
                            disc_gate.set()
                            monkeypatch.setattr(peer_mod, "forward_peer_wire", orig_pf)
                        assert offline_attempts[0] == 2
                        assert max_active_recvs[0] == 1
                        assert sent_events[0]["status"] == 200

                        # (3) Simulate legacy peer without cert_sha256: logs warning once
                        # and exposes degraded fallback reason on /api/peer-nodes.
                        upstream_mode["status"] = 200
                        await client_a._direct_runtime.invalidate(node_b_id, reason="")
                        client_a._direct_runtime.cooldowns.pop(node_b_id, None)
                        client_a._direct_runtime.route_status.pop(node_b_id, None)
                        gate.state.router.nodes[node_b_id].direct = {
                            "port": 6011,
                            "addrs": ["127.0.0.1"],
                        }
                        caplog.set_level(logging.WARNING, logger="pycodex_router.direct")
                        caplog.clear()
                        assert (
                            await hc.post(
                                bridge_url, content=gz_payload, headers=bridge_hdrs
                            )
                        ).status_code == 200
                        await eventually(
                            lambda: client_a._direct_runtime.route_status.get(node_b_id)
                            == {
                                "mode": "relay",
                                "reason": "peer missing cert_sha256",
                            }
                        )
                        # Second request during cooldown must NOT spam duplicate warnings
                        client_a._direct_runtime.cooldowns.pop(node_b_id, None)
                        assert (
                            await hc.post(
                                bridge_url, content=gz_payload, headers=bridge_hdrs
                            )
                        ).status_code == 200
                        await asyncio.sleep(0.1)
                        warnings = [
                            rec.getMessage()
                            for rec in caplog.records
                            if "peer missing cert_sha256" in rec.getMessage()
                        ]
                        assert len(warnings) == 1
                        peers_degraded = (
                            await browser_a.get("/w/work/api/peer-nodes")
                        ).json()["peer_nodes"]
                        assert peers_degraded[0]["route"] == {
                            "mode": "relay",
                            "reason": "peer missing cert_sha256",
                        }
                finally:
                    if not revive_task.done():
                        revive_task.cancel()
                    await asyncio.gather(revive_task, return_exceptions=True)
                    await b2_stack.aclose()
    finally:
        upstream.stop()


@pytest.mark.asyncio
async def test_peer_short_node_ids_resolution_pinning_and_collisions(tmp_path, monkeypatch):
    """Short 5-char peer IDs work across /api/peer-nodes/{id}/profiles and POST /api/sessions,
    pin canonical 52-char IDs in tab state, reject offline/online collisions, and stay compatible
    with older routers omitting short_id."""
    from workspace_server import peer_profiles as peer_mod

    captured_requests = []

    async def responses_endpoint(request):
        auth = request.headers.get("authorization", "")
        body = json.loads((await request.body()).decode("utf-8"))
        captured_requests.append({"auth": auth, "json": body})
        if auth != "Bearer secret-short-peer":
            return JSONResponse({"error": {"message": "bad key"}}, status_code=401)
        events = [
            {
                "type": "response.output_text.delta",
                "item_id": "msg_1",
                "delta": "short-peer-ok",
            },
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "short-peer-ok"}],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_1",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "short-peer-ok"}],
                        }
                    ],
                },
            },
        ]
        payload = "".join(
            "data: {0}\n\n".format(json.dumps(ev)) for ev in events
        ).encode("utf-8")
        return Response(payload, media_type="text/event-stream")

    upstream_app = Starlette(
        routes=[Route("/responses", responses_endpoint, methods=["POST"])]
    )
    async with serve(upstream_app) as upstream_base:
        cfg_a = tmp_path / "node_a" / "config.toml"
        cfg_a.parent.mkdir(parents=True)
        cfg_a.write_text(
            'profile = "fast"\n'
            'model = "base-a"\n'
            'model_provider = "up"\n'
            "[model_providers.up]\n"
            'base_url = "{0}"\n'
            'env_key = "UP_KEY"\n'
            "[profiles.fast]\n"
            'model = "fast-a"\n'
            "[profiles.deep]\n"
            'model = "deep-a"\n'.format(upstream_base),
            encoding="utf-8",
        )
        (cfg_a.parent / ".env").write_text(
            "UP_KEY=secret-short-peer\n", encoding="utf-8"
        )
        cfg_b = tmp_path / "node_b" / "config.toml"
        cfg_b.parent.mkdir(parents=True)
        cfg_b.write_text('model = "base-b"\n', encoding="utf-8")

        gate = create_router_app(
            "router-password", aliases_path=tmp_path / "aliases.json"
        )
        tunnel = create_tunnel_app(gate.state.router)
        async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
            gate.state.router.api_port = urlsplit(router_addr).port
            target = client_target(tunnel_addr, gate.state.router.registration_key)
            app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
            app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)
            state_b = tmp_path / "ws_b" / "state.work.pycodex-ws.json"

            async with serve_router_node(app_a, target, "host-a") as (
                client_a,
                _a_url,
            ), serve_router_node(app_b, target, "host-b") as (
                client_b,
                b_url,
            ):
                async with ip_browser(router_addr) as admin:
                    await login(admin)
                    await verify_device(admin, client_a.node_id)
                    await verify_device(admin, client_b.node_id)

                short_a = client_a.node_id[:5]
                short_b = client_b.node_id[:5]
                assert short_a != short_b

                async with httpx.AsyncClient(base_url=b_url, trust_env=False) as browser_b:
                    # 1. GET /api/peer-nodes/{short_a}/profiles works
                    prof = await browser_b.get(
                        "/w/work/api/peer-nodes/{0}/profiles".format(short_a)
                    )
                    assert prof.status_code == 200
                    assert prof.json() == {
                        "profiles": ["deep", "fast"],
                        "default_profile": "fast",
                    }

                    # 2. POST /api/sessions accepts peer:<short>, peer:<short>@base, peer:<short>:<profile>
                    #    and always pins canonical 52-char peer:<full_id>:... in tab state & disk!
                    created_default = await browser_b.post(
                        "/w/work/api/sessions",
                        json={
                            "profile": "peer:" + short_a,
                            "title": "short-default",
                            "prompt": "hello short peer",
                        },
                    )
                    assert created_default.status_code == 200, created_default.text
                    sid_default = created_default.json()["session_id"]
                    default_entry = next(
                        s for s in created_default.json()["sessions"] if s["id"] == sid_default
                    )
                    assert default_entry["profile"] == "peer:{0}:fast".format(client_a.node_id)

                    # Wait for real model turn through peer bridge to complete!
                    await wait_async_snapshot(
                        browser_b,
                        "/w/work/api/session?session_id=" + sid_default,
                        lambda snap: bool(snap["turns"])
                        and snap["turns"][-1].get("response") == "short-peer-ok",
                    )
                    assert captured_requests[-1]["json"]["model"] == "fast-a"

                    created_base = await browser_b.post(
                        "/w/work/api/sessions",
                        json={"profile": "peer:{0}@base".format(short_a), "title": "short-base"},
                    )
                    assert created_base.status_code == 200, created_base.text
                    sid_base = created_base.json()["session_id"]
                    assert next(
                        s for s in created_base.json()["sessions"] if s["id"] == sid_base
                    )["profile"] == "peer:{0}@base".format(client_a.node_id)

                    created_named = await browser_b.post(
                        "/w/work/api/sessions",
                        json={"profile": "peer:{0}:deep".format(short_a), "title": "short-deep"},
                    )
                    assert created_named.status_code == 200, created_named.text
                    sid_named = created_named.json()["session_id"]
                    assert next(
                        s for s in created_named.json()["sessions"] if s["id"] == sid_named
                    )["profile"] == "peer:{0}:deep".format(client_a.node_id)

                    saved_tabs = json.loads(state_b.read_text(encoding="utf-8"))["tabs"]
                    saved_by_id = {tab["id"]: tab["profile"] for tab in saved_tabs}
                    assert saved_by_id[sid_default] == "peer:{0}:fast".format(client_a.node_id)
                    assert saved_by_id[sid_base] == "peer:{0}@base".format(client_a.node_id)
                    assert saved_by_id[sid_named] == "peer:{0}:deep".format(client_a.node_id)

                    # 3. Error cases: invalid syntax, self short ID, offline/unknown short ID
                    for bad in ("abcd", "abcdef", "ABCDE"):
                        assert (
                            await browser_b.get("/w/work/api/peer-nodes/{0}/profiles".format(bad))
                        ).status_code == 400
                        assert (
                            await browser_b.post(
                                "/w/work/api/sessions", json={"profile": "peer:" + bad}
                            )
                        ).status_code == 400

                    for self_ref in (short_b, client_b.node_id):
                        self_prof = await browser_b.get(
                            "/w/work/api/peer-nodes/{0}/profiles".format(self_ref)
                        )
                        assert self_prof.status_code == 400
                        assert "current device" in self_prof.json()["error"]
                        self_sess = await browser_b.post(
                            "/w/work/api/sessions", json={"profile": "peer:" + self_ref}
                        )
                        assert self_sess.status_code == 400
                        assert "current device" in self_sess.json()["detail"]

                    unknown_short = "22222" if short_a != "22222" and short_b != "22222" else "33333"
                    assert (
                        await browser_b.get(
                            "/w/work/api/peer-nodes/{0}/profiles".format(unknown_short)
                        )
                    ).status_code == 503
                    assert (
                        await browser_b.post(
                            "/w/work/api/sessions", json={"profile": "peer:" + unknown_short}
                        )
                    ).status_code == 400

                    # 4. Offline collision in router aliases forces short_id fallback and rejects short_a!
                    colliding_offline_id = short_a + ("z" * 47)
                    if colliding_offline_id == client_a.node_id:
                        colliding_offline_id = short_a + ("y" * 47)
                    gate.state.router.aliases[colliding_offline_id] = "Offline Colliding"

                    peers_colliding = (
                        await browser_b.get("/w/work/api/peer-nodes")
                    ).json()["peer_nodes"]
                    peer_a_row = next(p for p in peers_colliding if p["id"] == client_a.node_id)
                    assert peer_a_row["short_id"] == client_a.node_id

                    ambiguous_prof = await browser_b.get(
                        "/w/work/api/peer-nodes/{0}/profiles".format(short_a)
                    )
                    assert ambiguous_prof.status_code == 400
                    assert "ambiguous" in ambiguous_prof.json()["error"]
                    ambiguous_sess = await browser_b.post(
                        "/w/work/api/sessions",
                        json={"profile": "peer:{0}:fast".format(short_a)},
                    )
                    assert ambiguous_sess.status_code == 400
                    assert "ambiguous" in ambiguous_sess.json()["detail"]

                    # Full 52-char ID still succeeds despite 5-char collision!
                    assert (
                        await browser_b.get(
                            "/w/work/api/peer-nodes/{0}/profiles".format(client_a.node_id)
                        )
                    ).status_code == 200
                    full_ok = await browser_b.post(
                        "/w/work/api/sessions",
                        json={"profile": "peer:{0}:fast".format(client_a.node_id)},
                    )
                    assert full_ok.status_code == 200

                    # 5. Older router omitting short_id from peers list MUST NOT guess by prefix
                    #    (since offline/unverified aliases on the router may collide); requires full 52-char ID!
                    async def legacy_peers_no_short(_rc):
                        return [{"id": client_a.node_id, "name": "host-a", "alias": ""}]

                    monkeypatch.setattr(peer_mod, "peer_list_nodes", legacy_peers_no_short)
                    with pytest.raises(peer_mod.PeerNodeResolutionError) as exc_info:
                        await peer_mod.resolve_peer_node_id(client_b, short_a)
                    assert exc_info.value.status_code == 400
                    assert "does not support short peer node IDs" in str(exc_info.value)
                    legacy_prof = await browser_b.get(
                        "/w/work/api/peer-nodes/{0}/profiles".format(short_a)
                    )
                    assert legacy_prof.status_code == 400
                    assert "does not support short peer node IDs" in legacy_prof.json()["error"]
                    legacy_sess = await browser_b.post(
                        "/w/work/api/sessions",
                        json={"profile": "peer:{0}:fast".format(short_a)},
                    )
                    assert legacy_sess.status_code == 400
                    assert "does not support short peer node IDs" in legacy_sess.json()["detail"]
                    # Full 52-char ID continues working against an older router!
                    assert (
                        await peer_mod.resolve_peer_node_id(client_b, client_a.node_id)
                        == client_a.node_id
                    )


@pytest.mark.asyncio
async def test_peer_direct_probe_cross_ocean_timeout_budget_and_error_classification(
    monkeypatch,
):
    """Verify:
    1) Default direct dial timeout supports cross-ocean 3-RTT handshakes (> 0.8s)
       and succeeds even when loopback refuses immediately and a private LAN IP stalls;
    2) TimeoutError (an OSError subclass on Python 3.11+) is reported as
       'direct dial timed out' rather than misclassified as 'direct connection refused';
    3) Synthetic 127.0.0.1 refusal does not mask remote candidate timeouts, while
       genuine remote refusal and TLS handshake failures are still accurately reported.
    """
    import pycodex_router.direct as direct_mod

    assert direct_mod.DIRECT_OPEN_TIMEOUT >= 2.5
    assert direct_mod.DIRECT_PROBE_TIMEOUT > direct_mod.DIRECT_OPEN_TIMEOUT

    class _FakeWs:
        def __init__(self, label):
            self.label = label
            self.open = True

        async def close(self, code=1000):
            self.open = False

    class _FakeClient:
        connected = True
        _identity_key = "11" * 32
        node_id = "a" * 52

    loop = asyncio.get_running_loop()
    rt = direct_mod._DirectPeerRuntime(_FakeClient(), loop)
    rt.active = True
    rt.local_ips = ["10.0.0.5"]
    rt.listen_ports = (6010,)
    target_id = "b" * 52
    grant = {
        "supported": True,
        "port": 6015,
        "addrs": ["172.26.0.22", "44.237.227.146"],
        "ticket": "tok",
        "ack": "ack",
        "exp": int(time.time()) + 600,
        "cert_sha256": "22" * 32,
    }

    async def _fake_grant(_tid):
        return grant

    rt._request_grant = _fake_grant

    # 1. Cross-ocean handshake taking 0.95s (> old 0.8s limit) succeeds after loopback refuses
    #    and private LAN candidate stalls.
    seen_timeouts = []

    async def _slow_wan_dial(url, _ticket, _ack, _fp, open_timeout=None):
        seen_timeouts.append((url, open_timeout))
        if "127.0.0.1" in url:
            raise ConnectionRefusedError("loopback refused")
        if "172.26.0.22" in url:
            await asyncio.sleep(10.0)
        await asyncio.sleep(0.95)
        return _FakeWs(url)

    rt._dial_direct_url = _slow_wan_dial
    await rt._probe_target(target_id)
    assert rt.route_status[target_id] == {"mode": "direct"}
    assert rt.grants[target_id]["url"].startswith("wss://44.237.227.146:6015")
    assert all(t == direct_mod.DIRECT_OPEN_TIMEOUT for _u, t in seen_timeouts)
    await rt._reset()

    # 2. Loopback ConnectionRefusedError + remote TimeoutError (builtin OSError subclass!)
    #    must report 'direct dial timed out', NOT 'direct connection refused'.
    async def _remote_timeout_dial(url, _ticket, _ack, _fp, open_timeout=None):
        if "127.0.0.1" in url:
            raise ConnectionRefusedError("loopback refused")
        raise TimeoutError("WAN SYN timed out")

    rt._dial_direct_url = _remote_timeout_dial
    await rt._probe_target(target_id)
    assert rt.route_status[target_id] == {
        "mode": "relay",
        "reason": "direct dial timed out",
    }
    await rt._reset()

    # 3. Outer probe timeout cancelling stalled remote candidates while loopback refused
    #    must still report 'direct dial timed out'.
    monkeypatch.setattr(direct_mod, "DIRECT_PROBE_TIMEOUT", 0.3)

    async def _outer_timeout_dial(url, _ticket, _ack, _fp, open_timeout=None):
        if "127.0.0.1" in url:
            raise ConnectionRefusedError("loopback refused")
        await asyncio.sleep(5.0)

    rt._dial_direct_url = _outer_timeout_dial
    await rt._probe_target(target_id)
    assert rt.route_status[target_id] == {
        "mode": "relay",
        "reason": "direct dial timed out",
    }
    await rt._reset()
    monkeypatch.undo()

    # 4. Genuine remote ConnectionRefusedError still reports 'direct connection refused'.
    async def _remote_refused_dial(url, _ticket, _ack, _fp, open_timeout=None):
        raise ConnectionRefusedError("port closed")

    rt._dial_direct_url = _remote_refused_dial
    await rt._probe_target(target_id)
    assert rt.route_status[target_id] == {
        "mode": "relay",
        "reason": "direct connection refused",
    }
    await rt._reset()

    # 5. TLS handshake failure on any candidate takes priority over refusal/timeout.
    async def _tls_fail_dial(url, _ticket, _ack, _fp, open_timeout=None):
        if "44.237.227.146" in url:
            raise ValueError("peer direct TLS fingerprint mismatch")
        raise ConnectionRefusedError("refused")

    rt._dial_direct_url = _tls_fail_dial
    await rt._probe_target(target_id)
    assert rt.route_status[target_id] == {
        "mode": "relay",
        "reason": "direct TLS handshake failed",
    }
    await rt._reset()


@pytest.mark.asyncio
async def test_peer_direct_tcp_nodelay_deflate_and_open_ack_pipelining(tmp_path, monkeypatch):
    """Verify all three direct.py latency fixes end-to-end:
    1) TCP_NODELAY=1 is enabled on both client and server direct sockets;
    2) permessage-deflate is negotiated between upgraded peers (and still connects cleanly
       when an older server runs compression=None);
    3) open + http.request are pipelined without waiting a round-trip for open.ack,
       stale pooled channels dying before open.ack replay buffered chunks intact (including
       uploads larger than _MAX_RETRY_BUFFER_BYTES), and drops after open.ack stay committed=True.
    """
    import pycodex_router.client as router_client_mod
    import pycodex_router.direct as direct_mod
    from pycodex_router.protocol import issue_direct_ticket

    cfg_a = tmp_path / "a" / "config.toml"
    cfg_a.parent.mkdir(parents=True)
    cfg_a.write_text('model = "m-a"\n', encoding="utf-8")
    cfg_b = tmp_path / "b" / "config.toml"
    cfg_b.parent.mkdir(parents=True)
    cfg_b.write_text('model = "m-b"\n[profiles.fast]\nmodel = "fast-b"\n', encoding="utf-8")

    gate = create_router_app("router-password", aliases_path=tmp_path / "aliases.json")
    tunnel = create_tunnel_app(gate.state.router)
    async with serve(gate) as router_addr, serve(tunnel) as tunnel_addr:
        gate.state.router.api_port = urlsplit(router_addr).port
        target = client_target(tunnel_addr, gate.state.router.registration_key)
        app_a, _, _ = build_cli_workspace_app(tmp_path / "ws_a", cfg_a)
        app_b, _, _ = build_cli_workspace_app(tmp_path / "ws_b", cfg_b)

        async with serve_router_node(app_a, target, "host-a") as (
            client_a,
            _a_url,
        ), serve_router_node(app_b, target, "host-b") as (
            client_b,
            _b_url,
        ):
            async with ip_browser(router_addr) as admin:
                await login(admin)
                await verify_device(admin, client_a.node_id)
                await verify_device(admin, client_b.node_id)

            # Establish direct channel A -> B
            await client_a._direct_runtime._probe_target(client_b.node_id)
            assert client_a._direct_runtime.route_status[client_b.node_id] == {"mode": "direct"}
            ch_out, _exp = client_a._direct_runtime.pools[client_b.node_id][0]
            out_sock = ch_out.transport.get_extra_info("socket")
            assert out_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
            assert any(
                getattr(ext, "name", "") == "permessage-deflate"
                for ext in (getattr(ch_out, "extensions", None) or ())
            )
            await eventually(lambda: bool(client_b._direct_runtime.inbound_channels))
            ch_in = next(iter(client_b._direct_runtime.inbound_channels))
            in_sock = ch_in.transport.get_extra_info("socket")
            assert in_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
            assert any(
                getattr(ext, "name", "") == "permessage-deflate"
                for ext in (getattr(ch_in, "extensions", None) or ())
            )

            # Verify open + http.request pipelining and chunk replay on stale socket death before open.ack
            class _FakeDirectChannel:
                def __init__(self, fail_before_ack=False, fail_after_ack=False):
                    self.open = True
                    self.sent = []
                    self._fail_before_ack = fail_before_ack
                    self._fail_after_ack = fail_after_ack
                    self._recv_idx = 0
                    self._got_request = asyncio.Event()
                    self._got_all_requests = asyncio.Event()

                async def send(self, text):
                    ev = decode(text)
                    self.sent.append(ev)
                    if ev.get("type") == "http.request":
                        self._got_request.set()
                        if not ev.get("more_body", False):
                            self._got_all_requests.set()

                async def recv(self):
                    if self._fail_before_ack:
                        # Wait briefly so pipelined http.request gets sent before channel dies!
                        await asyncio.wait_for(self._got_request.wait(), 1.0)
                        await asyncio.sleep(0.02)
                        self.open = False
                        raise ConnectionClosedError(None, None)
                    if self._recv_idx == 0:
                        # Assert http.request arrived BEFORE we even send open.ack!
                        await asyncio.wait_for(self._got_request.wait(), 1.0)
                        self._recv_idx = 1
                        return encode({"type": "open.ack"})
                    if self._fail_after_ack:
                        self.open = False
                        raise ConnectionClosedError(None, None)
                    if self._recv_idx == 1:
                        await asyncio.wait_for(self._got_all_requests.wait(), 1.0)
                        self._recv_idx = 2
                        return encode(
                            {"type": "http.response.start", "status": 200, "headers": []}
                        )
                    if self._recv_idx == 2:
                        self._recv_idx = 3
                        body = b"".join(
                            ev.get("body", b"")
                            for ev in self.sent
                            if ev.get("type") == "http.request"
                        )
                        return encode(
                            {"type": "http.response.body", "body": body, "more_body": False}
                        )
                    raise ConnectionClosedError(None, None)

                async def close(self, code=1000):
                    self.open = False

            # Case A: Stale pooled socket dies BEFORE open.ack after receiving pipelined chunks
            # (including an overflow chunk > _MAX_RETRY_BUFFER_BYTES held back until ack) ->
            # retry on fresh direct channel replays 100% of exact body bytes in order!
            monkeypatch.setattr(router_client_mod, "_MAX_RETRY_BUFFER_BYTES", 10)
            stale_ch = _FakeDirectChannel(fail_before_ack=True)
            fresh_ch = _FakeDirectChannel(fail_before_ack=False)
            rt_a = client_a._direct_runtime
            rt_a.pools[client_b.node_id].clear()
            rt_a.pools[client_b.node_id].append((stale_ch, int(time.time()) + 600))
            orig_dial = rt_a._dial_direct_url

            async def _return_fresh(*_a, **_kw):
                return fresh_ch

            rt_a._dial_direct_url = _return_fresh
            chunks = [
                {"type": "http.request", "body": b"01234567", "more_body": True},
                {"type": "http.request", "body": b"89ABCDEF", "more_body": True},
                {"type": "http.request", "body": b"GHIJ", "more_body": False},
            ]
            chunk_iter = iter(chunks)

            async def _recv():
                try:
                    return next(chunk_iter)
                except StopIteration:
                    await asyncio.Future()

            received_events = []

            async def _send(ev):
                received_events.append(ev)

            scope = {
                "type": "http",
                "method": "POST",
                "scheme": "http",
                "path": "/api/peer-proxy",
                "raw_path": b"/api/peer-proxy",
                "root_path": "",
                "query_string": b"",
                "headers": [],
            }
            try:
                ok = await direct_mod.direct_peer_forward(
                    client_a, client_b.node_id, scope, _recv, _send
                )
            finally:
                rt_a._dial_direct_url = orig_dial
            assert ok is True
            # Overflow chunk was NOT sent on stale_ch before open.ack, and all 3 chunks arrived in exact order on fresh_ch!
            stale_bodies = [ev["body"] for ev in stale_ch.sent if ev.get("type") == "http.request"]
            assert stale_bodies == [b"01234567"]
            assert received_events[-1]["body"] == b"0123456789ABCDEFGHIJ"

            # Case B: Drop AFTER open.ack must raise OSError with committed=True (no retry!)
            drop_after_ch = _FakeDirectChannel(fail_after_ack=True)
            rt_a.pools[client_b.node_id].clear()
            rt_a.pools[client_b.node_id].append((drop_after_ch, int(time.time()) + 600))
            sent_once = {"done": False}

            async def _recv_once():
                if not sent_once["done"]:
                    sent_once["done"] = True
                    return {"type": "http.request", "body": b"hi", "more_body": False}
                await asyncio.Future()

            with pytest.raises(OSError) as comm_exc:
                await direct_mod.direct_peer_forward(
                    client_a, client_b.node_id, scope, _recv_once, _send
                )
            assert getattr(comm_exc.value, "committed", False) is True

            # Case C: Verify upgraded client connects cleanly to a legacy compression=None server
            from websockets.legacy.server import serve as ws_serve
            from pycodex_router.direct import _create_peer_direct_tls
            from pycodex_router.protocol import (
                PEER_DIRECT_ACK_HEADER,
                PEER_DIRECT_PATH,
                device_id,
                direct_ticket_ack,
            )

            legacy_fp, legacy_ssl = _create_peer_direct_tls()
            legacy_key = secrets.token_hex(32)
            legacy_id = device_id(legacy_key)
            legacy_ticket = issue_direct_ticket(
                client_a.node_id, legacy_id, int(time.time()) + 60, legacy_key
            )
            legacy_ack = direct_ticket_ack(legacy_ticket, legacy_key, cert_sha256=legacy_fp)
            legacy_srv = await ws_serve(
                lambda ws: ws.wait_closed(),
                "127.0.0.1",
                0,
                ssl=legacy_ssl,
                extra_headers=lambda _p, _h: [(PEER_DIRECT_ACK_HEADER, legacy_ack)],
                compression=None,
            )
            try:
                legacy_port = legacy_srv.sockets[0].getsockname()[1]
                ws_compat = await rt_a._dial_direct_url(
                    "wss://127.0.0.1:{0}{1}".format(legacy_port, PEER_DIRECT_PATH),
                    legacy_ticket,
                    legacy_ack,
                    legacy_fp,
                )
                try:
                    assert ws_compat.open
                    assert not (getattr(ws_compat, "extensions", None) or ())
                finally:
                    await ws_compat.close()
            finally:
                legacy_srv.close()
                await legacy_srv.wait_closed()



