import asyncio
import json
import os
import re
import secrets
import signal
import socket
import sys
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx
import pytest
import uvicorn
from pycodex_router.client import (
    RouterClient,
    load_node_identity_key,
    peer_http_request,
    peer_list_nodes,
    router_client_loop,
    save_node_identity_key_if_absent,
)
from pycodex_router.protocol import (
    decode,
    device_id,
    encode,
    normalize_api_url,
    parse_target,
    trusted_peer_request,
    tunnel_url,
)
from pycodex_router.server import create_app, create_tunnel_app, load_registration_key
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import (
    ConnectionClosedError,
    InvalidHandshake,
    InvalidStatusCode,
)
from websockets.legacy.client import connect
from workspace_server import (
    WorkspaceDefinition,
    WorkspaceEntry,
    WorkspaceInteractiveSession,
    WorkspaceRegistry,
    WorkspaceSessionManager,
    create_multi_workspace_app,
)

from pycodex import (
    AssistantMessage,
    ContextConfig,
    ModelResponse,
    ToolRegistry,
)
from tests.fakes import ScriptedModelClient, make_agent, make_runtime
from workspace_server.agent_access import AGENT_TOKEN_HEADER, AgentSocketAccess
from workspace_server.owned_process import run_owned_server


async def eventually(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), 5)


class TestServer(uvicorn.Server):
    __test__ = False

    def install_signal_handlers(self):
        pass

    @contextmanager
    def capture_signals(self):
        yield


@asynccontextmanager
async def serve(app, listener=None, http="auto"):
    if listener is None:
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server = TestServer(
        uvicorn.Config(
            app,
            loop="asyncio",
            http=http,
            ws="websockets",
            access_log=False,
            log_level="error",
            ws_max_size=32 * 1024 * 1024,
        )
    )
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        await eventually(lambda: server.started or task.done())
        if task.done():
            task.result()
            raise AssertionError("server exited before startup")
        yield "http://127.0.0.1:{0}".format(port)
    finally:
        server.should_exit = True
        await asyncio.wait_for(asyncio.shield(task), 10)
        listener.close()


@asynccontextmanager
async def serve_router(gate, root="", listener=None):
    web = Starlette(routes=[Mount(root, app=gate)]) if root else gate
    tunnel = create_tunnel_app(gate.state.router)
    if root:
        tunnel = Starlette(routes=[Mount(root, app=tunnel)])
    async with serve(web) as address:
        gate.state.router.api_port = urlsplit(address).port
        async with serve(tunnel, listener) as target:
            yield address, client_target(target + root, gate.state.router.registration_key)


def workspace_record(name="shared"):
    return {
        "id": name,
        "work_dir": "/test",
        "state_path": "/test/workspace",
        "enable_board": True,
        "session_count": 0,
        "running": False,
        "unread": False,
    }


def node_url(address, node_id, root=""):
    return address + root + "/n/" + node_id + "/"


def test_device_id_preserves_the_original_52_character_identity():
    assert device_id("00" * 32) == "mzuhvlpymk6xo3epygfy5h4oeaejofefn3rdhm4qfjmr2dk7fesq"
    assert re.fullmatch("[a-z2-7]{52}", device_id("01" * 32))
    assert device_id("00" * 32) != device_id("01" * 32)


def client_target(address, key):
    return address.replace("://", "://" + key + "@", 1)


def tunnel_connect(target, endpoint="control", **options):
    address, key = parse_target(target)
    headers = dict(options.pop("extra_headers", {}))
    headers["Authorization"] = "Bearer " + key
    return connect(tunnel_url(address, endpoint), extra_headers=headers, **options)


def origin(url):
    parsed = urlsplit(url)
    return parsed.scheme + "://" + parsed.netloc


@asynccontextmanager
async def device(app, target, name="device", workspaces=None):
    if workspaces is None:
        workspaces = lambda: [workspace_record()]
    client = RouterClient(
        app,
        target,
        name,
        6007,
        workspaces,
        refresh_seconds=0.02,
        reconnect_seconds=0.02,
    )
    async with app.router.lifespan_context(app):
        await client.start()
        try:
            await eventually(lambda: client.connected)
            yield client
        finally:
            await client.close()


async def login(browser, root="", password="router-password"):
    response = await browser.post(root + "/login", json={"password": password})
    assert response.status_code == 200
    if "pycodex_router_auth" in response.cookies:
        await authorize_management(browser, root, password)


async def authorize_management(browser, root="", password="router-password"):
    grant = await browser.post(root + "/manage/login", json={"password": password})
    assert grant.status_code == 200
    browser.headers["X-Pycodex-Router-Management"] = grant.json()["token"]


async def verify_device(browser, node_id, root=""):
    response = await browser.post(root + "/api/nodes/" + node_id + "/verify")
    assert response.status_code == 200
    assert response.json()["verified"] is True
    return response.json()["url"]


def ip_browser(address, ip="127.0.0.1", timeout=5):
    return httpx.AsyncClient(
        base_url=address,
        transport=httpx.AsyncHTTPTransport(local_address=ip),
        trust_env=False,
        timeout=timeout,
    )


def workspace_app(directory, password=None, response_factory=None, peer_provider=None):
    directory.mkdir()
    state_path = directory / "workspace"
    state_path.with_suffix(".html").write_text(
        '<html><img src="image.png">Canvas {0}</html>'.format(directory.name),
        encoding="utf-8",
    )
    (directory / "image.png").write_bytes(b"\x89PNG\r\n\x1a\nimage-bytes")

    def session():
        model = ScriptedModelClient(
            response_factory=response_factory
            or (lambda prompt, count: ModelResponse([AssistantMessage("done")]))
        )
        return WorkspaceInteractiveSession(
            make_runtime(make_agent(model, ToolRegistry(), ContextConfig()))
        )

    registry = WorkspaceRegistry(
        [
            WorkspaceEntry(
                WorkspaceDefinition("shared", state_path, directory),
                WorkspaceSessionManager(session, state_path),
            )
        ]
    )
    return create_multi_workspace_app(registry, password, peer_provider=peer_provider), registry


@asynccontextmanager
async def owned_workspace(app, listen_to=None):
    read_fd, write_fd = os.pipe()
    task = asyncio.get_running_loop().run_in_executor(
        None, run_owned_server, lambda: app, "127.0.0.1", 0, read_fd, listen_to,
    )
    try:
        await eventually(lambda: getattr(app.state, "agent_header_path", None) is not None)
        address = app.state.local_api_url
        header_path = app.state.agent_header_path
        name, value = Path(header_path).read_text(encoding="ascii").strip().split(": ", 1)
        async with httpx.AsyncClient(
            base_url=address, headers={name: value}, trust_env=False,
        ) as local:
            async def ready():
                while True:
                    if task.done():
                        task.result()
                        raise AssertionError("workspace exited before startup")
                    try:
                        await local.get("/api/workspaces")
                        return
                    except httpx.ConnectError:
                        await asyncio.sleep(0.01)
            await asyncio.wait_for(ready(), 5)
            yield address, header_path, local
    finally:
        os.close(write_fd)
        try:
            await asyncio.wait_for(asyncio.shield(task), 10)
        finally:
            os.close(read_fd)


def attach_router(app, target, port):
    """Connect an app without the reload shell, as the shell would."""
    client = RouterClient(
        app, target, socket.gethostname(), port, app.state.router_inventory,
    )
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original_lifespan(application) as state:
            await client.start()
            try:
                yield state
            finally:
                await client.close()

    app.router.lifespan_context = lifespan
    app.state.router_client = client


async def test_reload_through_router_keeps_the_node_and_serves_new_app(tmp_path, monkeypatch):
    async def passed():
        return None

    monkeypatch.setattr("workspace_server.owned_process.preflight_check", passed)
    monkeypatch.setattr("workspace_server.owned_process.purge_reloadable_modules", dict)
    gate = create_app("router-password")
    first, _registry = workspace_app(tmp_path / "workspace", "local-password")
    second, _second_registry = workspace_app(tmp_path / "reloaded", "local-password")
    builds = iter([first, second])
    read_fd, write_fd = os.pipe()
    async with serve_router(gate) as (address, target):
        task = asyncio.get_running_loop().run_in_executor(
            None, run_owned_server, lambda: next(builds), "127.0.0.1", 0, read_fd, target,
        )
        try:
            await eventually(
                lambda: getattr(first.state, "router_client", None) is not None
                and first.state.router_client.connected
            )
            node_id = first.state.router_client.node_id
            base = node_url(address, node_id)
            async with ip_browser(address) as browser:
                await login(browser)
                await verify_device(browser, node_id)
                assert (await browser.post(
                    base + "login", json={"password": "local-password"},
                )).status_code == 200
                reloaded = await browser.post(base + "w/shared/api/reload", json={})
                assert reloaded.json() == {"ok": True, "status": "reloaded"}
                await eventually(
                    lambda: getattr(second.state, "router_client", None) is not None
                    and second.state.router_client is not first.state.router_client
                    and second.state.router_client.connected
                )
                assert second.state.router_client.node_id == node_id
                assert (await browser.get(base + "w/shared/api/session")).status_code == 401
                assert (await browser.post(
                    base + "login", json={"password": "local-password"},
                )).status_code == 200
                session = await browser.get(base + "w/shared/api/session")
                assert session.status_code == 200
                assert gate.state.router.nodes[node_id].workspaces[0]["id"] == "shared"
        finally:
            os.close(write_fd)
            try:
                await asyncio.wait_for(asyncio.shield(task), 10)
            finally:
                os.close(read_fd)


async def test_private_agent_socket_exempts_local_apis_but_not_tcp(tmp_path, monkeypatch):
    import shutil
    import subprocess

    app, registry = workspace_app(tmp_path / "local", "local-password")
    seen_headers = []
    original_call = app.__call__

    async def record_headers(scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/api/workspaces":
            seen_headers.append([name.lower() for name, _value in scope["headers"]])
        await original_call(scope, receive, send)

    monkeypatch.setattr(app, "__call__", record_headers)
    async with owned_workspace(app) as (address, header_path, local):
        if os.name == "posix":
            assert Path(header_path).stat().st_mode & 0o777 == 0o600
            assert Path(header_path).parent.stat().st_mode & 0o777 == 0o700
        token = app.state.agent_auth_token
        assert token
        assert Path(header_path).read_text(encoding="ascii") == (
            "{0}: {1}\n".format(AGENT_TOKEN_HEADER, token)
        )
        seen_headers.clear()
        inventory = await local.get("/api/workspaces")
        assert inventory.status_code == 200
        assert all(b"x-pycodex-agent-token" not in names for names in seen_headers)
        own = inventory.json()["workspaces"][0]["sessions"][0]["id"]
        response = await local.get("/w/shared/api/session", params={
            "session_id": own, "runtime_info": "true",
        })
        assert response.status_code == 200
        link = registry.get("shared").manager.get()
        assert link.snapshot()["turns"] == []
        prompt = response.json()["runtime_info"]
        expected_curl = "curl.exe" if os.name == "nt" else "curl"
        help_url = "{0}/w/shared/api/help?session_id={1}".format(address, own)
        assert 'Collaboration info: {0} -H "@{1}" "{2}"'.format(
            expected_curl, header_path, help_url
        ) in prompt
        assert "Source: pycodex=" in prompt
        assert token not in prompt
        assert "local-password" not in prompt

        help_resp = await local.get("/w/shared/api/help", params={"session_id": own})
        assert help_resp.status_code == 200
        assert (await local.get("/api/help")).status_code == 200
        assert "API ID: " + own in help_resp.text
        assert 'Access: {0} -H "@{1}"'.format(expected_curl, header_path) in help_resp.text
        assert token not in help_resp.text

        if shutil.which(expected_curl):
            curl_res = subprocess.run(
                [expected_curl, "-fsS", "-H", "@" + header_path, help_url],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
            )
            assert curl_res.returncode == 0, curl_res.stderr.decode("utf-8", errors="replace")
            assert curl_res.stdout.decode("utf-8") == help_resp.text

        assert (await local.post("/api/workspaces", json={})).status_code == 401
        assert (await local.get("/w/shared/api/views")).status_code == 401
        assert (await local.get("/router/api/workspaces")).status_code == 503

        valid = {AGENT_TOKEN_HEADER: token}
        async with httpx.AsyncClient(base_url=address, trust_env=False) as browser:
            assert (await browser.get("/api/help")).status_code == 401
            for headers in [
                {},
                {"X-Pycodex-Agent-Access": "true"},
                {AGENT_TOKEN_HEADER: "wrong-token"},
                dict(valid, Origin=address),
                dict(valid, **{"Sec-Fetch-Site": "same-origin"}),
                dict(valid, Forwarded="for=127.0.0.1"),
                dict(valid, **{"X-Forwarded-For": "127.0.0.1"}),
                dict(valid, **{"X-Real-IP": "127.0.0.1"}),
            ]:
                assert (await browser.get("/api/workspaces", headers=headers)).status_code == 401
            dup = httpx.Headers([
                (AGENT_TOKEN_HEADER, token),
                (AGENT_TOKEN_HEADER, token),
            ])
            assert (await browser.get("/api/workspaces", headers=dup)).status_code == 401
            with pytest.raises(InvalidStatusCode):
                async with connect(
                    address.replace("http:", "ws:") + "/w/shared/ws/session",
                    extra_headers=valid,
                ):
                    pass

        remote_transport = httpx.ASGITransport(
            app=AgentSocketAccess(app), client=("198.51.100.7", 54321),
        )
        async with httpx.AsyncClient(
            transport=remote_transport, base_url=address, trust_env=False,
        ) as remote_client:
            assert (await remote_client.get("/api/workspaces", headers=valid)).status_code == 401

        loopback_v6_transport = httpx.ASGITransport(
            app=AgentSocketAccess(app), client=("::ffff:127.0.0.1", 54321),
        )
        async with httpx.AsyncClient(
            transport=loopback_v6_transport, base_url=address, trust_env=False,
        ) as mapped_client:
            assert (await mapped_client.get("/api/workspaces", headers=valid)).status_code == 200
    assert not Path(header_path).exists()
    assert app.state.agent_header_path is None
    assert app.state.agent_auth_token is None


@pytest.mark.parametrize("root", ["", "/remote"])
async def test_registered_agents_contact_password_protected_peers_and_revoke_on_disconnect(tmp_path, root):
    gate = create_app("router-password")
    source, source_registry = workspace_app(tmp_path / "source", "source-password")
    target_app, target_registry = workspace_app(tmp_path / "target", "target-password")
    async with serve_router(gate, root) as (address, target):
        gate.state.router.api_url = address + root
        attach_router(target_app, target, 6007)
        async with serve(target_app):
            async with owned_workspace(source, target) as (local_address, socket_path, local):
                agent = source.state.router_client
                peer = target_app.state.router_client
                await eventually(lambda: agent.connected and peer.connected)
                async with ip_browser(address) as admin:
                    await login(admin, root)
                    await verify_device(admin, agent.node_id, root)
                    await verify_device(admin, peer.node_id, root)
                agent_loop = agent._task.get_loop()
                info = await local.get("/w/shared/api/session", params={"runtime_info": "true"})
                assert info.status_code == 200
                source_link = source_registry.get("shared").manager.get()
                assert source_link.snapshot()["turns"] == []
                prompt = info.json()["runtime_info"]
                help_text = (await local.get("/api/help")).text
                assert "GET G" + root + "/api/workspaces" in help_text
                assert "B=G+url" in help_text
                assert socket_path in prompt
                assert agent._identity_key not in prompt
                assert gate.state.router.registration_key not in prompt
                assert "source-password" not in prompt
                assert agent._identity_key not in help_text
                discovery = "/router" + root + "/api/workspaces"
                listing = await local.get(discovery)
                assert listing.status_code == 200
                peer_record = next(
                    item for item in listing.json()["workspaces"]
                    if item["node_id"] == peer.node_id
                )
                prefix = "/router" + peer_record["url"].rstrip("/")
                sessions = await local.get(prefix + "/api/sessions")
                assert sessions.status_code == 200
                own = sessions.json()["sessions"][0]["id"]
                response = await local.post(prefix + "/api/session/message", json={
                    "session_id": own, "prompt": "/queue peer request", "sender": "agent:test",
                })
                assert response.status_code == 200
                link = target_registry.get("shared").manager.get()
                await eventually(lambda: link.snapshot()["turns"] and link.snapshot()["turns"][-1]["response"] == "done")
                assert link.snapshot()["turns"][-1]["prompt"] == "peer request"
                # Privileged APIs and arbitrary URLs cannot use the private bridge.
                assert (await local.get("/router" + root + "/api/registration-key")).status_code == 403
                async with httpx.AsyncClient(base_url=address, trust_env=False) as public:
                    headers = {"Authorization": "Bearer " + agent._identity_key}
                    assert (await public.get(root + "/api/workspaces", headers=headers)).status_code == 200
                    for invalid in [
                        {},
                        {"Authorization": "Bearer " + gate.state.router.registration_key},
                        {"Authorization": "Bearer " + "0" * 64},
                        dict(headers, Origin=address),
                        dict(headers, **{"Sec-Fetch-Site": "same-origin"}),
                    ]:
                        assert (await public.get(root + "/api/workspaces", headers=invalid)).status_code == 401
                    assert (await public.get(root + "/api/registration-key", headers=headers)).status_code == 401
                    peer_url = peer_record["url"].rstrip("/") + "/api/sessions"
                    assert (await public.get(peer_url)).status_code == 401
                    await login(public, root)
                    assert (await public.get(peer_url)).status_code == 401
                    public.cookies.clear()
                    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(
                        agent.close(), agent_loop,
                    ))
                    await eventually(lambda: agent.node_id not in gate.state.router.nodes)
                    assert (await public.get(root + "/api/workspaces", headers=headers)).status_code == 401
                    assert (await local.get(discovery)).status_code == 503
                    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(
                        agent.start(), agent_loop,
                    ))
                    await eventually(lambda: agent.connected)
                    assert (await local.get(prefix + "/api/sessions")).status_code == 200


async def test_real_workspace_pages_files_messages_and_namespaces(tmp_path):
    gate = create_app("router-password")
    first, first_registry = workspace_app(tmp_path / "first")
    second, second_registry = workspace_app(tmp_path / "second")
    source = tmp_path / "first" / "文件 with spaces.py"
    source.write_text("print('original')\n", encoding="utf-8")
    other = tmp_path / "first" / "other.py"
    other.write_text("print('changed')\n", encoding="utf-8")

    async with serve_router(gate) as (address, target):
        attach_router(first, target, 6007)
        attach_router(second, target, 6008)
        first_client = first.state.router_client
        second_client = second.state.router_client
        async with first.router.lifespan_context(first):
            async with second.router.lifespan_context(second):
                await eventually(
                    lambda: first_client.connected and second_client.connected
                )
                async with ip_browser(address) as browser:
                    assert (await browser.get("/api/workspaces")).status_code == 401
                    assert (await browser.get("/")).status_code == 303
                    assert (
                        await browser.post("/login", json={"password": "incorrect"})
                    ).status_code == 401
                    await login(browser)
                    assert "Your workspaces" in (await browser.get("/")).text
                    await verify_device(browser, first_client.node_id)
                    await verify_device(browser, second_client.node_id)
                    inventory = (await browser.get("/api/workspaces")).json()
                    assert len(inventory["nodes"]) == 2
                    assert {item["name"] for item in inventory["nodes"]} == {
                        socket.gethostname() + "/127.0.0.1:6007",
                        socket.gethostname() + "/127.0.0.1:6008",
                    }
                    assert {item["node_id"] for item in inventory["workspaces"]} == {
                        first_client.node_id,
                        second_client.node_id,
                    }
                    for client, label in [
                        (first_client, "first"),
                        (second_client, "second"),
                    ]:
                        prefix = node_url(address, client.node_id) + "w/shared/"
                        assert (await browser.get(prefix)).status_code == 200
                        redirect = await browser.get(prefix.rstrip("/"))
                        assert redirect.headers["location"] == urlsplit(prefix).path
                        assert (
                            "Canvas " + label
                            in (await browser.get(prefix + "board")).text
                        )
                        image = await browser.get(prefix + "image.png")
                        assert image.content == b"\x89PNG\r\n\x1a\nimage-bytes"
                        assert image.headers["content-type"] == "image/png"
                        head = await browser.head(prefix + "image.png")
                        assert head.status_code == 200 and head.content == b""
                        assert (
                            await browser.get(prefix + "../missing")
                        ).status_code == 404

                    prefix = node_url(address, first_client.node_id) + "w/shared/"
                    asset = await browser.get(prefix + "assets/content_views.mjs")
                    assert asset.status_code == 200
                    cached = await browser.get(
                        prefix + "assets/content_views.mjs",
                        headers={"If-None-Match": asset.headers["etag"]},
                    )
                    assert cached.status_code == 304
                    opened = await browser.post(
                        prefix + "api/views/open", json={"href": str(source) + ":1"}
                    )
                    assert opened.status_code == 200
                    view_id = opened.json()["view"]["id"]
                    view = (await browser.get(prefix + "api/views/" + view_id)).json()
                    assert view["documents"][0]["text"] == "print('original')\n"
                    diff = await browser.post(
                        prefix + "api/views/open",
                        json={"href": "diff:" + quote(source.name) + ".." + other.name},
                    )
                    assert diff.status_code == 200
                    assert diff.json()["view"]["kind"] == "diff"
                    assert (
                        await browser.post(
                            prefix + "api/session/message", json={"prompt": "hello"}
                        )
                    ).status_code == 200
                    await eventually(
                        lambda: not first_registry.get("shared")
                        .manager.get()
                        .runtime.agent.is_running
                    )
                    snapshot = (await browser.get(prefix + "api/session")).json()[
                        "snapshot"
                    ]
                    assert snapshot["turns"][-1]["response"] == "done"
                    other_prefix = (
                        node_url(address, second_client.node_id) + "w/shared/"
                    )
                    assert (await browser.get(other_prefix + "api/session")).json()[
                        "snapshot"
                    ]["turns"] == []
        await eventually(lambda: not gate.state.router.nodes)


async def test_registration_uses_peer_ip_and_reconnect_keeps_assigned_id(monkeypatch):
    gate = create_app()
    source_ip = "127.0.0.2"
    async with serve_router(gate) as (address, target):
        first = RouterClient(
            Starlette(),
            target,
            "workstation",
            6007,
            lambda: [],
            reconnect_seconds=0.01,
        )
        second = RouterClient(
            Starlette(),
            target,
            "workstation",
            6007,
            lambda: [],
            reconnect_seconds=0.01,
        )
        headers = {"Authorization": "Bearer " + gate.state.router.registration_key}
        monkeypatch.setattr(
            first, "_connect",
            lambda url: connect(url, local_addr=(source_ip, 0), extra_headers=headers),
        )
        monkeypatch.setattr(
            second, "_connect",
            lambda url: connect(
                url, local_addr=("127.0.0.3", 0), extra_headers=headers
            ),
        )
        await first.start()
        await second.start()
        try:
            await eventually(lambda: first.connected and second.connected)
            assert first.api_url == address
            assert second.api_url == address
            first_id, second_id = first.node_id, second.node_id
            assert first_id != second_id
            assert (
                gate.state.router.nodes[first_id].name == "workstation/127.0.0.2:6007"
            )
            assert (
                gate.state.router.nodes[second_id].name == "workstation/127.0.0.3:6007"
            )
            original = gate.state.router.nodes[first_id]
            gate.state.router.api_url = "https://router.example/proxy"
            source_ip = "127.0.0.4"
            await original.websocket.close(code=1012)
            await eventually(
                lambda: first.connected
                and gate.state.router.nodes.get(first_id) is not None
                and gate.state.router.nodes[first_id] is not original
            )
            assert first.node_id == first_id
            assert first.api_url == "https://router.example/proxy"
            assert (
                gate.state.router.nodes[first_id].name == "workstation/127.0.0.4:6007"
            )
            assert second.node_id == second_id
        finally:
            await first.close()
            await second.close()
        assert first.api_url is None
        assert second.api_url is None


@pytest.mark.asyncio
async def test_device_access_requires_explicit_browser_verification():
    gate = create_app("router-password")
    downstream = Starlette(routes=[Route("/", lambda request: Response("device page"))])
    async with serve_router(gate) as (address, target):
        async with device(downstream, target) as client, ip_browser(address) as browser:
            endpoint = "/api/nodes/" + client.node_id + "/verify"
            token = {"Authorization": "Bearer " + client._identity_key}
            assert (await browser.post(endpoint, headers=token)).status_code == 401
            assert (await browser.get("/api/workspaces", headers=token)).status_code == 401
            await login(browser)
            assert (await browser.get(endpoint)).status_code == 405
            for origin_header in ("null", "https://other.example"):
                response = await browser.post(endpoint, headers={"Origin": origin_header})
                assert response.status_code == 403
            assert (await browser.post("/api/nodes/zzzzz/verify")).status_code == 404

            inventory = (await browser.get("/api/workspaces")).json()
            assert inventory["workspaces"] == []
            node, = inventory["nodes"]
            assert node["short_id"] == client.node_id[:5]
            assert node["verified"] is False
            for path in (node["url"], "/n/" + client.node_id + "/w/shared/api/session"):
                assert (await browser.get(path)).status_code == 403
            async with ip_browser(address) as terminal:
                assert (await terminal.get(node["url"] + "w/shared/b/code")).status_code == 403
            with pytest.raises(InvalidStatusCode) as denied:
                cookie = browser.build_request("GET", node["url"]).headers["cookie"]
                async with connect(
                    node_url(address, client.node_id).replace("http:", "ws:") + "ws",
                    extra_headers={"Cookie": cookie},
                ):
                    pass
            assert denied.value.status_code == 403

            short_verify = await browser.post("/api/nodes/" + client.node_id[:5] + "/verify")
            assert short_verify.status_code == 200
            assert short_verify.json() == {"verified": True, "url": node["url"]}
            assert client.node_id in gate.state.router.verified_ids
            destination = await verify_device(browser, client.node_id)
            assert destination == node["url"]
            assert (await browser.get(destination)).text == "device page"

            async with device(downstream, target) as other:
                inventory = (await browser.get("/api/workspaces")).json()
                assert {n["id"]: n["verified"] for n in inventory["nodes"]} == {
                    client.node_id: True, other.node_id: False,
                }
                assert [w["node_id"] for w in inventory["workspaces"]] == [client.node_id]
                async with ip_browser(address) as agent:
                    listing = (await agent.get("/api/workspaces", headers=token)).json()
                    assert [n["id"] for n in listing["nodes"]] == [client.node_id]
                    path = node_url(address, other.node_id) + "api/sessions"
                    assert (await agent.get(path, headers=token)).status_code == 403
                    endpoint = "/api/nodes/" + other.node_id + "/verify"
                    assert (await agent.post(endpoint, headers=token)).status_code == 401


@pytest.mark.asyncio
async def test_verification_write_failure_and_retry(tmp_path, monkeypatch):
    path = tmp_path / "verified.json"
    gate = create_app("router-password", verified_path=path)
    async with serve_router(gate) as (address, target):
        async with device(Starlette(), target) as client, ip_browser(address) as browser:
            await login(browser)
            endpoint = "/api/nodes/" + client.node_id + "/verify"

            def disk_full(source, destination):
                raise OSError("disk full")

            with monkeypatch.context() as patch:
                patch.setattr("pycodex_router.server.os.replace", disk_full)
                assert (await browser.post(endpoint)).status_code == 500
            assert not path.exists()
            assert (await browser.get(node_url(address, client.node_id))).status_code == 403
            destination = await verify_device(browser, client.node_id)
            assert json.loads(path.read_text(encoding="utf-8")) == [client.node_id]
            with monkeypatch.context() as patch:
                patch.setattr("pycodex_router.server.os.replace", disk_full)
                assert await verify_device(browser, client.node_id) == destination


@pytest.mark.parametrize("value", [
    "https://user:secret@example.test", "https://example.test?key=secret",
    "https://example.test/#secret", "ws://example.test", "/relative",
    "https://example.test:99999", "https://example.test\n", "https://example.test\\path",
])
def test_api_url_rejects_credentials_and_invalid_addresses(value):
    with pytest.raises(ValueError) as error:
        normalize_api_url(value)
    assert value not in str(error.value)


async def test_registration_advertises_public_api_with_proxy_prefix():
    gate = create_app(api_url="https://router.example/remote/")
    async with serve_router(gate) as (_address, target):
        async with device(Starlette(), target) as client:
            assert client.api_url == "https://router.example/remote"
            assert client.api_cert_sha256 is None


@pytest.mark.parametrize("url", ["http://router.example", "http://192.0.2.1/proxy", "http://[2001:db8::1]"])
def test_remote_http_agent_api_rejected_from_config_and_legacy_registration(url):
    with pytest.raises(ValueError, match="require HTTPS"):
        create_app(api_url=url)
    client = RouterClient(Starlette(), "123@router.example:6000", "test", 0, lambda: [])
    client._set_api_endpoint({"api_url": url})
    assert client.api_url is None


def test_plain_control_cannot_supply_a_remote_api_pin_or_redirect_trust():
    client = RouterClient(Starlette(), "123@router.example:6000", "test", 0, lambda: [])
    url = "https://router.example"
    client._set_api_endpoint({"api_url": url, "api_cert_sha256": "1" * 64})
    assert client.api_url is None
    assert client.api_cert_sha256 is None
    client._set_api_endpoint({"api_url": "https://other.example"})
    assert client.api_url is None
    client._set_api_endpoint({"api_url": "http://127.0.0.1"})
    assert client.api_url is None
    client._set_api_endpoint({"api_url": url})
    assert client.api_url == url
    assert client.api_cert_sha256 is None


@pytest.mark.asyncio
async def test_agent_bridge_sends_identity_only_after_https_verification(tmp_path, monkeypatch):
    from pycodex_router.tls import (
        build_server_ssl_context,
        dual_tls_http_protocol,
        generate_self_signed_cert,
    )

    pem, key, pin = generate_self_signed_cert("router")
    http = dual_tls_http_protocol(build_server_ssl_context(pem, key))
    gate = create_app("router-password", tunnel_cert_sha256=pin)
    router = gate.state.router
    received = []

    async def observe(scope, receive, send):
        if scope["type"] == "http" and any(k == b"authorization" for k, _ in scope["headers"]):
            received.append(scope["scheme"])
        await gate(scope, receive, send)

    async with serve(observe, http=http) as web, serve(create_tunnel_app(router), http=http) as tunnel:
        router.api_port = urlsplit(web).port
        target = "wss://{0}.{1}@{2}".format(router.registration_key, pin, urlsplit(tunnel).netloc)
        app, _ = workspace_app(tmp_path / "secure")
        async with owned_workspace(app, target) as (_, _, agent):
            client = app.state.router_client
            await eventually(lambda: client.connected)
            assert client.api_url == web.replace("http://", "https://")
            assert client.api_cert_sha256 == pin
            async with ip_browser(web) as browser:
                await login(browser)
                await verify_device(browser, client.node_id)
            result = await agent.get("/router/api/workspaces")
            assert result.status_code == 200
            assert result.json()["nodes"][0]["id"] == client.node_id
            assert received == ["https"]

            transport = httpx.ASGITransport(app=gate, client=("192.0.2.10", 12345))
            async with httpx.AsyncClient(transport=transport, base_url=web) as external:
                headers = {"Authorization": "Bearer " + client._identity_key}
                assert (await external.get("/api/workspaces", headers=headers)).status_code == 401

            # Both a pin mismatch and an untrusted CA must stop before HTTP headers.
            client._set_api_endpoint({"api_url": client.api_url, "api_cert_sha256": "0" * 64})
            assert (await agent.get("/router/api/workspaces")).status_code == 503
            client._set_api_endpoint({"api_url": client.api_url})
            assert (await agent.get("/router/api/workspaces")).status_code == 503
            assert received == ["https"]

            def unexpected_request(*args, **kwargs):
                pytest.fail("plaintext remote API request reached the HTTP client")

            # Check the send boundary independently of registration (e.g. on reload).
            monkeypatch.setattr("requests.Session.request", unexpected_request)
            client.api_url = "http://router.example"
            assert (await agent.get("/router/api/workspaces")).status_code == 503


async def test_runtime_info_through_router_keeps_local_and_public_addresses(tmp_path):
    gate = create_app("router-password")
    app, registry = workspace_app(tmp_path / "info")
    async with serve_router(gate, "/remote") as (address, target):
        gate.state.router.api_url = address + "/remote"
        attach_router(app, target, 6007)
        async with serve(app) as local_address:
            app.state.local_api_url = local_address
            await eventually(lambda: app.state.router_client.connected)
            async with httpx.AsyncClient(trust_env=False) as browser:
                await login(browser, address + "/remote")
                await verify_device(browser, app.state.router_client.node_id, address + "/remote")
                records = (await browser.get(address + "/remote/api/workspaces")).json()
                prefix = address + records["workspaces"][0]["url"].rstrip("/")
                response = await browser.get(prefix + "/api/session", params={"runtime_info": "true"})
                assert response.status_code == 200
                link = registry.get("shared").manager.get()
                assert link.snapshot()["turns"] == []
                text = response.json()["runtime_info"]
                own = response.json()["session_id"]
                assert local_address + "/w/shared/api/help?session_id=" + own in text
                assert gate.state.router.registration_key not in text
                assert app.state.router_client._identity_key not in text

                help_resp = await browser.get(prefix + "/api/help", params={"session_id": own})
                assert help_resp.status_code == 200
                help_text = help_resp.text
                assert "L=" + local_address + "; current workspace=L/w/shared" in help_text
                assert "R=" + address + "/remote" in help_text
                assert gate.state.router.registration_key not in help_text
                assert app.state.router_client._identity_key not in help_text
                example = next(line for line in help_text.splitlines()
                               if line.startswith("POST B/api/session/message "))
                message = json.loads(example.split(" ", 2)[2].rsplit(" -> ", 1)[0])
                assert message["prompt"] == "<message>"
                message["name"] = "reviewer"
                message["session_id"] = response.json()["session_id"]
                sent = await browser.post(prefix + "/api/session/message", json=message)
                assert sent.status_code == 200
                await eventually(lambda: link.snapshot()["turns"] and
                                 link.snapshot()["turns"][-1]["status"] == "completed")
                turn = link.snapshot()["turns"][-1]
                assert turn["submission_id"] == sent.json()["submission_id"]
                assert turn["prompt"] == message["prompt"]
                assert turn["messages"][0]["name"] == "reviewer"
                assert turn["queue"] == "steer"


@pytest.mark.parametrize("root", ["", "/remote"])
async def test_router_and_workspace_passwords_protect_remote_visitors(tmp_path, root, monkeypatch):
    monkeypatch.setattr("pycodex_ws.server_support.socket.gethostname", lambda: "test<device>")
    gate = create_app("router-password")
    app, registry = workspace_app(tmp_path / "workspace", "local-password")
    async with serve_router(gate, root) as (address, target):
        attach_router(app, target, 6007)
        async with serve(app) as local_address:
            await eventually(lambda: app.state.router_client.connected)
            node_id = app.state.router_client.node_id
            base = node_url(address, node_id, root).rstrip("/")
            prefix = base + "/w/shared/"
            async with ip_browser(address) as browser:
                target = prefix + "?tab=chat"
                redirect = await browser.get(target)
                assert redirect.status_code == 303
                assert redirect.headers["location"].startswith(
                    root + "/login?"
                )
                assert (await browser.get(prefix + "api/session")).status_code == 401
                assert (
                    await browser.post(
                        base + "/login", json={"password": "local-password"}
                    )
                ).status_code == 401
                router_login = (await browser.get(root + "/login")).text
                assert "<h1>Log in to pycodex router</h1>" in router_login
                assert "<strong>test&lt;device&gt;</strong>" in router_login
                assert "<code>" + address + root + "/</code>" in router_login
                await login(browser, root)

                await verify_device(browser, node_id, root)
                redirect = await browser.get(target)
                assert redirect.status_code == 303
                workspace_login_url = redirect.headers["location"]
                assert workspace_login_url.startswith(urlsplit(base).path + "/login?")
                workspace_login_url = origin(base) + workspace_login_url
                workspace_login_page = (await browser.get(workspace_login_url)).text
                assert "<h1>Log in to pycodex workspace</h1>" in workspace_login_page
                assert "<strong>test&lt;device&gt;</strong>" in workspace_login_page
                assert "<code>" + base + "/</code>" in workspace_login_page
                assert (await browser.get(prefix + "api/session")).status_code == 401
                websocket_url = (prefix + "ws/session").replace("http:", "ws:")
                cookies = {
                    "Cookie": browser.build_request("GET", target).headers["cookie"]
                }
                with pytest.raises(InvalidStatusCode):
                    async with connect(
                        websocket_url, extra_headers=cookies, origin=origin(base)
                    ):
                        pass
                oversized = await browser.post(
                    workspace_login_url, content=b" " * 4097,
                    headers={"Content-Type": "application/json"},
                )
                assert oversized.status_code == 413
                for _ in range(3):
                    assert (
                        await browser.post(
                            workspace_login_url, json={"password": "router-password"}
                        )
                    ).status_code == 401
                workspace_login = await browser.post(
                    workspace_login_url, json={"password": "local-password"}
                )
                assert workspace_login.status_code == 200
                assert (
                    workspace_login.json()["redirect"]
                    == urlsplit(target).path + "?tab=chat"
                )
                assert {
                    (cookie.name, cookie.path) for cookie in browser.cookies.jar
                } == {
                    ("pycodex_router_auth", root + "/"),
                    ("pycodex_ws_auth", urlsplit(base).path + "/"),
                }
                assert (await browser.get(target)).status_code == 200
                assert (await browser.get(prefix + "api/session")).status_code == 200
                cookies = {
                    "Cookie": browser.build_request("GET", target).headers["cookie"]
                }
                async with connect(
                    websocket_url,
                    extra_headers=cookies,
                    origin=origin(base),
                ) as websocket:
                    assert decode(await websocket.recv())["type"] == "hello"
                original = gate.state.router.nodes[node_id]
                await original.websocket.close(code=1012)
                await eventually(
                    lambda: app.state.router_client.connected
                    and gate.state.router.nodes.get(node_id) is not None
                    and gate.state.router.nodes[node_id] is not original
                )
                assert (await browser.get(prefix + "api/session")).status_code == 200
                browser.cookies.delete(
                    "pycodex_router_auth",
                    domain=urlsplit(address).hostname,
                    path=root + "/",
                )
                assert (await browser.get(prefix + "api/session")).status_code == 401
            async with httpx.AsyncClient(
                base_url=local_address, trust_env=False
            ) as local:
                assert (await local.get("/w/shared/api/session")).status_code == 401
                await local.post("/login", json={"password": "local-password"})
                assert (await local.get("/w/shared/api/session")).status_code == 200


@pytest.mark.asyncio
async def test_router_audit_records_login_agent_and_tunnel_outcomes(tmp_path):
    password = "private-login-password"
    marker = "private-request-content"
    gate = create_app(password)
    router = gate.state.router
    path = tmp_path / "audit.jsonl"
    with router.audit.rotating_file(path):
        async with serve_router(gate, "/edge") as (web, target):
            base = web + "/edge"
            async with ip_browser(base) as admin, ip_browser(base) as agent:
                assert (await admin.post("login?next=" + marker, json={"password": marker})).status_code == 401
                await login(admin, password=password)
                cookie = admin.cookies.get("pycodex_router_auth")
                async with device(Starlette(), target, name=marker) as node:
                    identity = node._identity_key
                    headers = {"Authorization": "Bearer " + identity}
                    assert (await agent.get("api/workspaces", headers=headers)).status_code == 401
                    await verify_device(admin, node.node_id)
                    assert (await agent.get("api/workspaces", headers=headers)).status_code == 200
                    response = await agent.delete(
                        "n/{0}/w/{1}/api/sessions/{1}?q={1}".format(node.route_id, marker),
                        headers=headers,
                    )
                    assert response.status_code == 404
                    for url in (node.control_url, node.data_url, node.peer_url):
                        with pytest.raises(InvalidStatusCode):
                            async with connect(url, extra_headers={"Authorization": "Bearer " + marker}):
                                pass
                    original = router.nodes[node.node_id]
                    await original.websocket.close(code=1012)
                    await eventually(lambda: router.nodes.get(node.node_id) not in (None, original))
                await eventually(lambda: node.node_id not in router.nodes)

        transport = httpx.ASGITransport(app=gate, client=("192.0.2.7", 12345))
        async with httpx.AsyncClient(transport=transport, base_url="http://router.example") as external:
            headers = {"X-Forwarded-For": "127.0.0.1", "Authorization": "Bearer " + marker}
            assert (await external.get("/api/workspaces", headers=headers)).status_code == 401
            for status in (401, 401, 403, 403):
                assert (await external.post("/login", json={"password": marker})).status_code == status

    raw = path.read_text(encoding="utf-8")
    for private in (password, marker, cookie, identity, router.registration_key):
        assert private not in raw
    records = [json.loads(line) for line in raw.splitlines()]
    assert all(row["time"].endswith("+00:00") for row in records)
    local = [row for row in records if row["loopback"]]
    logins = [row for row in local if row["event"] == "login"]
    assert [(row["outcome"], row["status"]) for row in logins] == [("denied", 401), ("accepted", 200)]
    connects = [row for row in local if row["event"] == "device_connect"]
    assert [(row["known_device"], row["verified"]) for row in connects] == [(False, False), (True, True)]
    assert all(row["node_id"] == node.node_id and row["transport"] == "ws" for row in connects)
    assert any(row["event"] == "device_verify" and row["node_id"] == node.node_id for row in local)
    assert any(row["event"] == "device_disconnect" and row.get("close_code") == 1012 for row in local)
    assert {row["channel"] for row in local if row.get("reason") == "invalid_registration_key"} == {
        "control", "data", "peer",
    }
    api = [row for row in local if row["event"] == "agent_api"]
    assert [row["outcome"] for row in api] == ["denied", "accepted", "accepted"]
    assert api[0]["reason"] == "unverified_device"
    assert api[2]["operation"] == "sessions/{id}" and api[2]["method"] == "DELETE"
    assert api[2]["status"] == 404 and api[2]["target_node_id"] == node.node_id
    remote = [row for row in records if row["source_ip"] == "192.0.2.7"]
    assert all(row["loopback"] is False for row in remote)
    assert [row["reason"] for row in remote] == [
        "insecure_transport", "invalid_password", "invalid_password", "lockout", "ip_blocked",
    ]
    assert [row.get("failures") for row in remote[1:]] == [1, 2, 3, None]


def test_router_audit_rotation_retains_private_json_lines(tmp_path):
    from starlette.requests import HTTPConnection
    from pycodex_router.audit import RouterAudit

    path = tmp_path / "audit.jsonl"
    connection = HTTPConnection({"type": "http", "scheme": "https", "client": ("::ffff:127.0.0.1", 42)})
    audit = RouterAudit()
    with audit.rotating_file(path):
        handler = audit.logger.handlers[0]
        assert handler.maxBytes == 1024 * 1024 and handler.backupCount == 4
        handler.maxBytes = 1
        for count in range(8):
            audit.record(connection, "login", "denied", failures=count)
    paths = [path] + [tmp_path / ("audit.jsonl." + str(n)) for n in range(1, 5)]
    assert set(tmp_path.iterdir()) == set(paths)
    rows = [json.loads(item.read_text(encoding="utf-8")) for item in paths]
    assert [row["failures"] for row in rows] == [7, 6, 5, 4, 3]
    assert all(row["loopback"] and row["transport"] == "https" for row in rows)
    if os.name == "posix":
        assert all(item.stat().st_mode & 0o777 == 0o600 for item in paths)
    with audit.rotating_file(path):
        audit.record(connection, "login", "accepted")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize("root", ["", "/remote"])
async def test_router_login_ip_lock_blocks_browser_access(root):
    gate = create_app("router-password")

    async def index(request):
        return JSONResponse({"ok": True})

    async def hello(websocket):
        await websocket.accept()
        await websocket.send_text("hello")
        await websocket.close()

    downstream = Starlette(routes=[Route("/", index), WebSocketRoute("/ws", hello)])
    async with serve_router(gate, root) as (address, target):
        async with device(downstream, target) as client:
            base = node_url(address, client.node_id, root)
            async with ip_browser(address, "127.0.0.2") as browser:
                await login(browser, root)
                await verify_device(browser, client.node_id, root)
                assert (await browser.get(base)).status_code == 200
                websocket_url = (base + "ws").replace("http:", "ws:")
                cookies = {
                    "Cookie": browser.build_request("GET", base + "ws").headers[
                        "cookie"
                    ]
                }
                async with connect(
                    websocket_url,
                    local_addr=("127.0.0.2", 0),
                    extra_headers=cookies,
                    origin=origin(base),
                ) as websocket:
                    assert await websocket.recv() == "hello"

                for attempt, status in enumerate((401, 401, 403)):
                    response = await browser.post(
                        root + "/login",
                        json={"password": "incorrect"},
                        # This peer is not Uvicorn's trusted loopback proxy.
                        headers={"X-Forwarded-For": "198.51.100." + str(attempt + 1)},
                    )
                    assert response.status_code == status
                assert "blocked" in response.json()["error"]
                assert "restarts" in response.json()["error"]
                assert (
                    await browser.post(
                        root + "/login", json={"password": "router-password"}
                    )
                ).status_code == 403
                for path in ("/", "/login", "/api/workspaces"):
                    assert (await browser.get(root + path)).status_code == 403
                assert (await browser.get(base)).status_code == 403
                with pytest.raises(InvalidStatusCode) as rejected:
                    async with connect(
                        websocket_url,
                        local_addr=("127.0.0.2", 0),
                        extra_headers=cookies,
                        origin=origin(base),
                    ):
                        pass
                assert rejected.value.status_code == 403

            # A new connection/cookie jar cannot reset an IP's lock.
            async with ip_browser(address, "127.0.0.2") as fresh_browser:
                assert (
                    await fresh_browser.post(
                        root + "/login", json={"password": "router-password"}
                    )
                ).status_code == 403
            async with ip_browser(address, "127.0.0.3") as other_browser:
                assert (
                    await other_browser.post(
                        root + "/login", json={"password": "router-password"}
                    )
                ).status_code == 200
                assert (await other_browser.get(base)).status_code == 200


@pytest.mark.parametrize("root", ["", "/remote"])
@pytest.mark.parametrize("chunked", [False, True])
async def test_router_rejects_oversized_login_before_upload_finishes(root, chunked):
    gate = create_app("router-password")
    web = Starlette(routes=[Mount(root, app=gate)]) if root else gate
    reading = asyncio.Event()

    async def observed(scope, receive, send):
        async def observed_receive():
            message = await receive()
            if message.get("body"):
                reading.set()
            return message

        await web(scope, observed_receive, send)

    async with serve(observed) as address:
        parsed = urlsplit(address)
        reader, writer = await asyncio.open_connection(
            parsed.hostname, parsed.port, local_addr=("127.0.0.2", 0),
        )
        framing = (
            "Transfer-Encoding: chunked" if chunked else "Content-Length: 1048576"
        )
        headers = (
            "POST {0}/login HTTP/1.1\r\nHost: {1}\r\n"
            "Content-Type: application/json\r\n{2}\r\n\r\n"
        ).format(root, parsed.netloc, framing).encode("ascii")
        try:
            if chunked:
                writer.write(headers + b"800\r\n" + b" " * 2048 + b"\r\n")
                await writer.drain()
                await asyncio.wait_for(reading.wait(), 3)
                writer.write(b"801\r\n" + b" " * 2049 + b"\r\n")
            else:
                writer.write(headers + b" " * 4097)
            await writer.drain()
            # Neither upload is complete: no final chunk or remaining body is sent.
            response = await asyncio.wait_for(reader.read(), 3)
            assert response.startswith(b"HTTP/1.1 413 ")
            assert b"\r\nconnection: close\r\n" in response.lower()
            assert b"set-cookie:" not in response.lower()
        finally:
            writer.close()
            await writer.wait_closed()
        async with ip_browser(address, "127.0.0.2") as browser:
            response = await browser.post(
                root + "/login", json={"password": "router-password"},
            )
            assert response.status_code == 200


async def test_router_login_ip_lock_resets_on_success_and_restart():
    async with serve(create_app("router-password")) as address:
        async with ip_browser(address, "127.0.0.2") as browser:
            for _ in range(3):
                assert (
                    await browser.post(
                        "/login",
                        content=b"[]",
                        headers={"Content-Type": "application/json"},
                    )
                ).status_code == 422
            for _ in range(2):
                for _ in range(2):
                    assert (
                        await browser.post("/login", json={"password": "incorrect"})
                    ).status_code == 401
                await login(browser)
            for status in (401, 401, 403):
                assert (
                    await browser.post("/login", json={"password": "incorrect"})
                ).status_code == status
            assert (
                await browser.post("/login", json={"password": "router-password"})
            ).status_code == 403
    async with serve(create_app("router-password")) as address:
        async with ip_browser(address, "127.0.0.2") as browser:
            await login(browser)
            assert (await browser.get("/api/workspaces")).status_code == 200


async def test_router_login_ip_lock_counts_concurrent_failures():
    async with serve(create_app("router-password")) as address:
        async with ip_browser(address, "127.0.0.2") as browser:
            responses = await asyncio.gather(
                *(
                    browser.post("/login", json={"password": "incorrect"})
                    for _ in range(10)
                )
            )
            assert sorted(response.status_code for response in responses) == [
                401,
                401,
                403,
                403,
                403,
                403,
                403,
                403,
                403,
                403,
            ]
            assert (
                await browser.post("/login", json={"password": "router-password"})
            ).status_code == 403


async def test_router_login_ip_lock_rechecks_after_reading_request_body():
    gate = create_app("router-password")
    reading = asyncio.Event()
    release = asyncio.Event()

    async def observed(scope, receive, send):
        async def observed_receive():
            message = await receive()
            if message.get("body") == b'{"password":':
                reading.set()
            return message

        await gate(scope, observed_receive, send)

    async def body():
        yield b'{"password":'
        await release.wait()
        yield b'"router-password"}'

    async with serve(observed) as address:
        async with ip_browser(address, "127.0.0.2") as browser:
            pending = asyncio.create_task(
                browser.post(
                    "/login",
                    content=body(),
                    headers={"Content-Type": "application/json"},
                )
            )
            try:
                await asyncio.wait_for(reading.wait(), 5)
                for status in (401, 401, 403):
                    assert (
                        await browser.post("/login", json={"password": "incorrect"})
                    ).status_code == status
            finally:
                release.set()
                response = await asyncio.wait_for(pending, 5)
            assert response.status_code == 403
            assert "set-cookie" not in response.headers


async def test_workspace_passwords_and_cookies_are_isolated_between_devices(tmp_path):
    gate = create_app("router-password")
    first, first_registry = workspace_app(tmp_path / "first", "first-password")
    second, second_registry = workspace_app(tmp_path / "second", "second-password")
    async with serve_router(gate) as (address, target):
        attach_router(first, target, 6007)
        attach_router(second, target, 6008)
        async with first.router.lifespan_context(first):
            async with second.router.lifespan_context(second):
                await eventually(
                    lambda: first.state.router_client.connected
                    and second.state.router_client.connected
                )
                first_base = node_url(
                    address, first.state.router_client.node_id
                ).rstrip("/")
                second_base = node_url(
                    address, second.state.router_client.node_id
                ).rstrip("/")
                async with ip_browser(address) as browser:
                    await login(browser)
                    await verify_device(browser, first.state.router_client.node_id)
                    await verify_device(browser, second.state.router_client.node_id)
                    assert (
                        await browser.post(
                            first_base + "/login", json={"password": "first-password"}
                        )
                    ).status_code == 200
                    assert (
                        await browser.get(first_base + "/w/shared/api/session")
                    ).status_code == 200
                    assert (
                        await browser.get(second_base + "/w/shared/api/session")
                    ).status_code == 401
                    assert (
                        await browser.post(
                            second_base + "/login", json={"password": "first-password"}
                        )
                    ).status_code == 401
                    assert (
                        await browser.post(
                            second_base + "/login", json={"password": "second-password"}
                        )
                    ).status_code == 200
                    for base in (first_base, second_base):
                        assert (
                            await browser.get(base + "/w/shared/api/session")
                        ).status_code == 200
                    assert {
                        cookie.path
                        for cookie in browser.cookies.jar
                        if cookie.name == "pycodex_ws_auth"
                    } == {
                        urlsplit(first_base).path + "/",
                        urlsplit(second_base).path + "/",
                    }


async def test_streaming_binary_http_and_websocket_and_concurrent_requests():
    blocked = asyncio.Event()
    release = asyncio.Event()

    async def echo(request):
        return JSONResponse(
            {
                "body": (await request.body()).decode("utf-8"),
                "query": request.url.query,
                "cookie": request.headers.get("cookie", ""),
            }
        )

    async def binary(request):
        async def chunks():
            for _index in range(32):
                yield bytes(range(256)) * 256
                await asyncio.sleep(0)

        return StreamingResponse(chunks(), media_type="application/octet-stream")

    async def slow(request):
        blocked.set()
        await release.wait()
        return Response(b"released")

    async def websocket_echo(websocket):
        await websocket.accept(subprotocol="echo")
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    await websocket.send_bytes(message["bytes"])
                else:
                    await websocket.send_text(message["text"])
        except WebSocketDisconnect:
            pass

    app = Starlette(
        routes=[
            Route("/echo", echo, methods=["POST"]),
            Route("/binary", binary),
            Route("/slow", slow),
            WebSocketRoute("/ws", websocket_echo),
        ]
    )
    gate = create_app("router-password")
    async with serve_router(gate) as (address, target):
        async with device(app, target) as client:
            base = node_url(address, client.node_id)
            async with ip_browser(address) as browser:
                await login(browser)
                await verify_device(browser, client.node_id)
                slow_request = asyncio.create_task(browser.get(base + "slow"))
                await asyncio.wait_for(blocked.wait(), 3)
                try:
                    payload = "中文\x00" * 100000
                    response = await browser.post(
                        base + "echo?q=%E4%B8%AD&x=2",
                        content=payload.encode("utf-8"),
                    )
                    assert response.json() == {
                        "body": payload,
                        "query": "q=%E4%B8%AD&x=2",
                        "cookie": "",
                    }
                    response = await browser.get(base + "binary")
                    assert response.content == bytes(range(256)) * 8192
                finally:
                    release.set()
                assert (await slow_request).content == b"released"
                url = (base + "ws").replace("http:", "ws:")
                with pytest.raises(InvalidStatusCode):
                    async with connect(url):
                        pass
                cookies = {
                    "Cookie": "pycodex_router_auth="
                    + browser.cookies["pycodex_router_auth"]
                }
                with pytest.raises(InvalidStatusCode):
                    async with connect(
                        url, extra_headers=cookies, origin="https://other.invalid"
                    ):
                        pass
                async with connect(
                    url,
                    extra_headers=cookies,
                    origin=origin(base),
                    subprotocols=["echo"],
                ) as websocket:
                    assert websocket.subprotocol == "echo"
                    await websocket.send("hello 中文")
                    assert await websocket.recv() == "hello 中文"
                    await websocket.send(bytes(range(256)))
                    assert await websocket.recv() == bytes(range(256))


async def test_disconnect_reconnect_does_not_replay_an_accepted_request():
    accepted = asyncio.Event()
    finish = asyncio.Event()
    calls = []

    async def once(request):
        calls.append(await request.body())
        accepted.set()
        await finish.wait()
        return Response(b"done")

    app = Starlette(routes=[Route("/once", once, methods=["POST"])])
    gate = create_app("router-password")
    async with serve_router(gate) as (address, target):
        async with device(app, target) as client:
            original = gate.state.router.nodes[client.node_id]
            async with ip_browser(address) as browser:
                await login(browser)
                await verify_device(browser, client.node_id)
                pending = asyncio.create_task(
                    browser.post(
                        node_url(address, client.node_id) + "once", content=b"execute"
                    )
                )
                await asyncio.wait_for(accepted.wait(), 3)
                try:
                    await original.websocket.close(code=1012)
                    response = await pending
                    assert response.status_code == 503
                    await eventually(
                        lambda: gate.state.router.nodes.get(client.node_id) is not None
                        and gate.state.router.nodes[client.node_id] is not original
                    )
                    assert calls == [b"execute"]
                finally:
                    finish.set()
        await eventually(lambda: not gate.state.router.nodes)
        assert not gate.state.router.streams


@pytest.mark.parametrize("stage", ["registration", "session", "invalid_reply"])
async def test_refusals_then_router_failures_keep_reconnecting(
    stage, monkeypatch, caplog
):
    router = create_app().state.router
    policy_closes = 0

    async def control(websocket):
        nonlocal policy_closes
        if not policy_closes:
            await router.control(websocket)
            return
        policy_closes -= 1
        await websocket.accept()
        registration = decode(await websocket.receive_text())
        if stage == "session":
            await websocket.send_text(
                encode(
                    {
                        "type": "registered",
                        "id": device_id(registration["identity_key"]),
                    }
                )
            )
        elif stage == "invalid_reply":
            await websocket.send_text(encode({"type": "unexpected"}))
        await websocket.close(code=1008)

    gate = Starlette(routes=[WebSocketRoute("/tunnel/control", control)])
    async with serve(gate) as address:
        client = RouterClient(
            Starlette(),
            client_target(address, router.registration_key),
            "device",
            6007,
            lambda: [],
            reconnect_seconds=0,
        )
        real_connect = client._connect
        refusals = 0
        attempts = []

        @asynccontextmanager
        async def flaky_connect(url):
            nonlocal refusals
            attempts.append(client.node_id)
            if refusals:
                refusals -= 1
                raise ConnectionRefusedError("router is restarting")
            async with real_connect(url) as channel:
                yield channel

        monkeypatch.setattr(client, "_connect", flaky_connect)
        await client.start()
        try:
            await eventually(lambda: client.connected)
            original = router.nodes[client.node_id]
            refusals = 3
            policy_closes = 6
            await original.websocket.close(code=1012)
            await eventually(
                lambda: client._task.done()
                or (
                    client.connected
                    and len(attempts) >= 11
                    and router.nodes.get(client.node_id) is not None
                    and router.nodes[client.node_id] is not original
                )
            )
            assert not client._task.done(), "a router failure stopped the connector"
            assert refusals == policy_closes == 0
            assert attempts == [client.node_id] * len(attempts)
            reason = "ValueError" if stage == "invalid_reply" else "close_code=1008"
            assert reason in caplog.text
        finally:
            await client.close()


async def test_connection_cleanup_failure_keeps_reconnecting(monkeypatch):
    gate = create_app()
    async with serve(create_tunnel_app(gate.state.router)) as address:
        client = RouterClient(
            Starlette(),
            client_target(address, gate.state.router.registration_key),
            "device",
            6007,
            lambda: [],
            reconnect_seconds=0,
        )
        cleanup = client._close_channels
        node_id = client.node_id
        fail_cleanup = True

        async def close_channels():
            nonlocal fail_cleanup
            await cleanup()
            if fail_cleanup:
                fail_cleanup = False
                raise ConnectionClosedError(None, None)

        monkeypatch.setattr(client, "_close_channels", close_channels)
        await client.start()
        try:
            await eventually(lambda: client.connected)
            original = gate.state.router.nodes[client.node_id]
            await original.websocket.close(code=1012)
            await eventually(
                lambda: client._task.done()
                or (
                    client.connected
                    and gate.state.router.nodes.get(client.node_id) is not None
                    and gate.state.router.nodes[client.node_id] is not original
                )
            )
            assert not client._task.done(), "a cleanup failure stopped the connector"
            assert not fail_cleanup
            assert client.node_id == node_id
        finally:
            await client.close()
        assert client._task is None
        assert not client.connected


async def test_many_failures_before_and_after_registration_keep_the_same_id(
    monkeypatch,
):
    gate = create_app()
    app = Starlette()
    async with serve(create_tunnel_app(gate.state.router)) as address:
        client = RouterClient(
            app,
            client_target(address, gate.state.router.registration_key),
            "device",
            6007,
            lambda: [],
            reconnect_seconds=0,
        )
        real_connect = client._connect
        attempts = []
        remaining_failures = 100

        @asynccontextmanager
        async def flaky_connect(url):
            nonlocal remaining_failures
            if url == client.control_url:
                attempts.append(client.node_id)
                if remaining_failures:
                    remaining_failures -= 1
                    error = (
                        ConnectionRefusedError,
                        asyncio.TimeoutError,
                        InvalidHandshake,
                    )[remaining_failures % 3]
                    raise error("temporary network failure")
            async with real_connect(url) as channel:
                yield channel

        monkeypatch.setattr(client, "_connect", flaky_connect)
        await client.start()
        try:
            await eventually(lambda: client.connected)
            assert len(attempts) == 101
            original = gate.state.router.nodes[client.node_id]
            remaining_failures = 100
            await original.websocket.close(code=1012)
            await eventually(
                lambda: client.connected
                and gate.state.router.nodes.get(client.node_id) is not None
                and gate.state.router.nodes.get(client.node_id) is not original
            )
            assert attempts == [client.node_id] * 202
            assert list(gate.state.router.nodes) == [client.node_id]
        finally:
            await client.close()
        assert not client.connected
        assert client._task is None


async def test_offline_start_and_router_restart_preserve_workspace_and_default_id(
    tmp_path,
):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    address = "http://127.0.0.1:{0}".format(port)
    key_path = tmp_path / "router.key"
    aliases_path = tmp_path / "router-aliases.json"
    verified_path = tmp_path / "router-verified.json"
    registration_key = load_registration_key(key_path)
    app, registry = workspace_app(tmp_path / "workspace")
    attach_router(app, client_target(address, registration_key), 6007)
    client = app.state.router_client
    client.reconnect_seconds = 0.01
    try:
        # The reserved port isn't listening: the local workspace must still start.
        async with serve(app) as local_address:
            assert not client.connected
            assert not client._task.done()
            session = registry.get("shared").manager.get()
            async with httpx.AsyncClient(
                base_url=local_address, trust_env=False
            ) as local:
                initial = (await local.get("/w/shared/api/session")).json()
                await local.post(
                    "/w/shared/api/session/message", json={"prompt": "work offline"}
                )
                await eventually(
                    lambda: bool(session.snapshot()["turns"])
                    and session.snapshot()["turns"][-1]["response"] == "done"
                )
                gate = create_app(
                    "router-password",
                    registration_key=load_registration_key(key_path),
                    aliases_path=aliases_path,
                    verified_path=verified_path,
                )
                async with serve_router(gate, listener=listener) as (web, unused):
                    await eventually(lambda: client.connected)
                    node_id = client.node_id
                    assert node_id
                    assert list(gate.state.router.nodes) == [node_id]
                    async with ip_browser(web) as browser:
                        await login(browser)
                        await verify_device(browser, node_id)
                        renamed = await browser.post(
                            "/api/nodes/" + node_id + "/alias",
                            json={"alias": "开发机"},
                        )
                        assert renamed.status_code == 200
                await eventually(lambda: not client.connected)
                assert session.runtime.accepts_input
                assert not client._task.done()

                replacement_listener = socket.socket()
                replacement_listener.setsockopt(
                    socket.SOL_SOCKET, socket.SO_REUSEADDR, 1
                )
                replacement_listener.bind(("127.0.0.1", port))
                restarted_gate = create_app(
                    "new-browser-password",
                    registration_key=load_registration_key(key_path),
                    aliases_path=aliases_path,
                    verified_path=verified_path,
                )
                async with serve_router(
                    restarted_gate, listener=replacement_listener
                ) as (web, unused):
                    await eventually(lambda: client.connected)
                    assert list(restarted_gate.state.router.nodes) == [node_id]
                    assert client.node_id == node_id
                    assert registry.get("shared").manager.get() is session
                    async with ip_browser(web) as browser:
                        await login(browser, password="new-browser-password")
                        inventory = (await browser.get("/api/workspaces")).json()
                        assert inventory["nodes"][0]["alias"] == "开发机"
                        assert inventory["nodes"][0]["verified"] is True
                        resumed = (
                            await browser.get(
                                node_url(web, node_id) + "w/shared/api/session"
                            )
                        ).json()
                        assert resumed["session_id"] == initial["session_id"]
                        assert resumed["snapshot"]["turns"][-1]["response"] == "done"
        assert client._task is None
        assert session.runtime.agent.is_shutdown
    finally:
        listener.close()


@pytest.mark.parametrize("password", [None, "router-password"])
async def test_registration_retries_occupied_id_without_browser_credentials(
    password, caplog
):
    app = Starlette()
    gate = create_app(password)
    async with serve_router(gate) as (address, target):
        async with device(app, target) as first:
            headers = gate.state.router.nodes[first.node_id].websocket.headers
            assert headers["authorization"] == "Bearer " + gate.state.router.registration_key
            assert "cookie" not in headers
            duplicate = RouterClient(
                app,
                target,
                "duplicate",
                6007,
                lambda: [],
                reconnect_seconds=0.01,
            )
            duplicate._identity_key = first._identity_key
            duplicate.node_id = first.node_id
            await duplicate.start()
            try:
                await eventually(
                    lambda: sum(
                        "NodeIdInUse" in record.getMessage()
                        for record in caplog.records
                    )
                    >= 3
                )
                assert not duplicate.connected
                assert not duplicate._task.done()
                assert (
                    gate.state.router.nodes[first.node_id].name
                    == "device/127.0.0.1:6007"
                )
                await first.close()
                await eventually(lambda: duplicate.connected)
                assert list(gate.state.router.nodes) == [first.node_id]
                assert (
                    gate.state.router.nodes[first.node_id].name
                    == "duplicate/127.0.0.1:6007"
                )
            finally:
                await duplicate.close()
        async with ip_browser(address) as browser:
            if password:
                await login(browser)
            response = await browser.get(node_url(address, first.node_id) + "w/shared/")
            assert response.status_code == 503
            assert "offline" in response.json()["error"]


@pytest.mark.parametrize("root", ["", "/remote"])
@pytest.mark.parametrize("saved_short_id", [False, True])
async def test_legacy_client_connects_with_short_public_links(tmp_path, root, saved_short_id):
    async def echo(websocket):
        await websocket.accept()
        await websocket.send_text(await websocket.receive_text())
        await websocket.close()

    app = Starlette(routes=[
        Route("/", lambda request: Response("legacy client")),
        WebSocketRoute("/ws", echo),
    ])
    identity = "mzuhvlpymk6xo3epygfy5h4oeaejofefn3rdhm4qfjmr2dk7fesq"
    aliases_path = tmp_path / "router-aliases.json"
    saved = {"b" * 52: "Offline device", identity[:16] if saved_short_id else identity: "开发机"}
    aliases_path.write_text(json.dumps(saved), encoding="utf-8")
    original = aliases_path.read_bytes()
    gate = create_app("router-password", aliases_path=aliases_path)
    assert aliases_path.read_bytes() == original
    async with serve_router(gate, root) as (address, target):
        client = RouterClient(app, target, "legacy", 6007, lambda: [workspace_record()])
        # The old client's expected ID is independent of the current device_id helper.
        client._identity_key = "00" * 32
        client.node_id = identity
        await client.start()
        try:
            await eventually(lambda: client.connected)
            assert list(gate.state.router.nodes) == [identity]
            assert list(gate.state.router.aliases) == ["b" * 52, identity]
            assert gate.state.router.aliases[identity] == "开发机"
            if not saved_short_id:
                assert aliases_path.read_bytes() == original
            assert create_app(aliases_path=aliases_path).state.router.aliases == gate.state.router.aliases
            async with ip_browser(address) as browser:
                short_url = node_url(address, identity[:5], root)
                long_url = node_url(address, identity, root)
                redirect = await browser.get(short_url)
                assert redirect.status_code == 303
                assert redirect.headers["location"].startswith(root + "/login?")
                await login(browser, root)
                inventory = (await browser.get(root + "/api/workspaces")).json()
                assert inventory["nodes"][0]["id"] == identity
                assert inventory["nodes"][0]["short_id"] == identity[:5]
                assert inventory["nodes"][0]["url"] == urlsplit(short_url).path
                assert inventory["nodes"][0]["verified"] is False
                assert client.route_id == identity[:5]
                assert await verify_device(browser, identity, root) == urlsplit(short_url).path
                for url in (short_url, long_url):
                    assert (await browser.get(url)).text == "legacy client"
                    cookies = {"Cookie": browser.build_request("GET", url).headers["cookie"]}
                    async with connect(
                        (url + "ws").replace("http:", "ws:"),
                        extra_headers=cookies, origin=origin(address),
                    ) as websocket:
                        await websocket.send("hello")
                        assert await websocket.recv() == "hello"
                # Agent discovery also emits short URLs when unambiguous, while full IDs stay valid.
                listing = await browser.get(root + "/api/workspaces", headers={
                    "Authorization": "Bearer " + client._identity_key,
                })
                assert listing.json()["nodes"][0]["short_id"] == identity[:5]
                assert listing.json()["nodes"][0]["url"] == urlsplit(short_url).path
                assert listing.json()["workspaces"][0]["url"] == urlsplit(short_url).path + "w/shared/"
        finally:
            await client.close()


async def test_short_link_collisions_keep_full_links_and_offline_ownership(monkeypatch):
    def colliding_id(key):
        return "a" * 5 + device_id(key)[5:]

    monkeypatch.setattr("pycodex_router.client.device_id", colliding_id)
    monkeypatch.setattr("pycodex_router.server.device_id", colliding_id)
    gate = create_app("router-password")
    first_app = Starlette(routes=[Route("/", lambda request: Response("first"))])
    second_app = Starlette(routes=[Route("/", lambda request: Response("second"))])
    async with serve_router(gate) as (address, target):
        async with device(first_app, target) as first:
            assert first.route_id == "a" * 5
            async with device(second_app, target) as second:
                await eventually(lambda: first.route_id == first.node_id)
                assert second.route_id == second.node_id
                async with ip_browser(address) as browser:
                    await login(browser)
                    inventory = (await browser.get("/api/workspaces")).json()
                    assert {node["url"] for node in inventory["nodes"]} == {
                        "/n/" + first.node_id + "/", "/n/" + second.node_id + "/",
                    }
                    assert {node["short_id"] for node in inventory["nodes"]} == {
                        first.node_id, second.node_id,
                    }
                    # Colliding 5-char prefix is rejected by management APIs too.
                    assert (await browser.post("/api/nodes/aaaaa/verify")).status_code == 404
                    assert (
                        await browser.post("/api/nodes/aaaaa/alias", json={"alias": "dup"})
                    ).status_code == 404
                    assert (
                        await browser.post("/api/nodes/order", json={"order": ["aaaaa", second.node_id]})
                    ).status_code == 409
                    for client in (first, second):
                        assert await verify_device(browser, client.node_id) == "/n/" + client.node_id + "/"
                    agent_listing = (
                        await browser.get(
                            "/api/workspaces",
                            headers={"Authorization": "Bearer " + first._identity_key},
                        )
                    ).json()
                    assert {node["url"] for node in agent_listing["nodes"]} == {
                        "/n/" + first.node_id + "/", "/n/" + second.node_id + "/",
                    }
                    assert {node["short_id"] for node in agent_listing["nodes"]} == {
                        first.node_id, second.node_id,
                    }
                    assert (await browser.get(node_url(address, first.node_id))).text == "first"
                    assert (await browser.get(node_url(address, second.node_id))).text == "second"
                    short_url = node_url(address, "a" * 5)
                    assert (await browser.get(short_url)).status_code == 503
                    await first.close()
                    await eventually(lambda: first.node_id not in gate.state.router.nodes)
                    assert (await browser.get(short_url)).status_code == 503
                    assert (await browser.post("/api/nodes/aaaaa/verify")).status_code == 404
                    assert (
                        await browser.post("/api/nodes/aaaaa/alias", json={"alias": "still-dup"})
                    ).status_code == 404
                    assert (
                        await browser.post("/api/nodes/order", json={"order": ["aaaaa"]})
                    ).status_code == 409
                    assert (await browser.get(node_url(address, second.node_id))).text == "second"
                    assert second.route_id == second.node_id


async def test_connection_limits_timeouts_and_inventory_changes():
    inventory = [workspace_record()]
    identity_key = secrets.token_hex(32)
    node_id = device_id(identity_key)
    gate = create_app("router-password", connect_timeout=0.15, max_connections=1)
    async with serve_router(gate) as (address, target):
        async with ip_browser(address, timeout=3) as browser:
            await login(browser)
            async with tunnel_connect(target) as control:
                await control.send(
                    encode(
                        {
                            "type": "register",
                            "version": 2,
                            "identity_key": identity_key,
                            "name": "device",
                            "port": 6007,
                            "workspaces": inventory,
                        }
                    )
                )
                assert decode(await control.recv())["type"] == "registered"
                prefix = node_url(address, node_id)
                await verify_device(browser, node_id)
                pending = asyncio.create_task(browser.get(prefix + "w/shared/"))
                assert decode(await control.recv())["type"] == "connect"
                limited = await browser.get(prefix + "w/shared/")
                assert limited.status_code == 503
                assert "too many" in limited.json()["error"]
                assert (await pending).status_code == 503
                assert not gate.state.router.streams
                await control.send(
                    encode(
                        {
                            "type": "workspaces",
                            "workspaces": [workspace_record("new-workspace")],
                        }
                    )
                )
                await eventually(
                    lambda: gate.state.router.nodes[node_id].workspaces[0]["id"]
                    == "new-workspace"
                )
                snapshot = (await browser.get("/api/workspaces")).json()
                assert (
                    snapshot["workspaces"][0]["url"]
                    == "/n/" + node_id[:5] + "/w/new-workspace/"
                )


async def test_router_can_be_mounted_under_a_path_prefix(tmp_path):
    gate = create_app("router-password")
    app, registry = workspace_app(tmp_path / "workspace")
    async with serve_router(gate, "/remote") as (address, target):
        async with device(app, target) as client:
            async with ip_browser(address) as browser:
                response = await browser.get("/remote/")
                assert response.headers["location"].startswith("/remote/login?")
                await login(browser, "/remote")
                await verify_device(browser, client.node_id, "/remote")
                inventory = (await browser.get("/remote/api/workspaces")).json()
                destination = node_url(address, client.node_id[:5], "/remote") + "w/shared/"
                assert inventory["workspaces"][0]["url"] == urlsplit(destination).path
                assert (await browser.get(destination)).status_code == 200
                assert (await browser.get(destination + "image.png")).status_code == 200


@pytest.mark.parametrize("failure", [False, True])
async def test_lifespan_attachment_keeps_runtime_alive_across_reconnect(tmp_path, failure):
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def complete(prompt, count):
        entered.set()
        await finish.wait()
        if failure:
            raise RuntimeError("failed after reconnect")
        return ModelResponse([AssistantMessage("finished after reconnect")])

    app, registry = workspace_app(tmp_path / "workspace", response_factory=complete)
    gate = create_app("router-password")
    async with serve_router(gate) as (address, target):
        attach_router(app, target, 6007)
        app.state.router_client.refresh_seconds = 0.02
        async with app.router.lifespan_context(app):
            await eventually(lambda: app.state.router_client.connected)
            node_id = app.state.router_client.node_id
            prefix = node_url(address, node_id) + "w/shared/"
            session = registry.get("shared").manager.get()
            original = gate.state.router.nodes[node_id]
            async with ip_browser(address) as browser:
                await login(browser)
                await verify_device(browser, node_id)
                await browser.post(
                    prefix + "api/session/message",
                    json={"prompt": "continue"},
                )
                await asyncio.wait_for(entered.wait(), 3)
                try:
                    await original.websocket.close(code=1012)
                    await eventually(
                        lambda: gate.state.router.nodes.get(node_id) is not None
                        and gate.state.router.nodes[node_id] is not original
                    )
                    assert session.runtime.accepts_input
                    assert session.runtime.agent.is_running
                finally:
                    finish.set()
                await eventually(lambda: not session.runtime.agent.is_running)
                payload = (await browser.get(prefix + "api/session")).json()
                state = payload["snapshot"]
                if failure:
                    assert "failed after reconnect" in state["turns"][-1]["error"]
                else:
                    assert state["turns"][-1]["response"] == "finished after reconnect"
                await eventually(
                    lambda: gate.state.router.nodes[node_id].workspaces[0]["unread"]
                )
                directory = (await browser.get("/api/workspaces")).json()
                assert directory["workspaces"][0]["unread"]
                response = await browser.post(
                    prefix + "api/sessions/" + payload["session_id"] + "/read",
                    json={"final_id": state["last_final_id"]},
                )
                assert response.status_code == 200
                await eventually(
                    lambda: not gate.state.router.nodes[node_id].workspaces[0]["unread"]
                )
        assert session.runtime.agent.is_shutdown
        await eventually(lambda: not gate.state.router.nodes)


async def test_invalid_inventory_cannot_break_the_directory():
    gate = create_app("router-password")
    invalid = [
        {"work_dir": b"\x00"},
        {"state_path": "\ud800"},
        {"session_count": True},
        {"running": {}},
        {"unread": 1},
        {"extra": b"\x00"},
    ]
    async with serve_router(gate) as (address, target):
        async with device(Starlette(), target) as good:
            async with ip_browser(address) as browser:
                await login(browser)
                for update in (False, True):
                    for changes in invalid:
                        record = workspace_record()
                        record.update(changes)
                        async with tunnel_connect(target) as channel:
                            await channel.send(
                                encode(
                                    {
                                        "type": "register",
                                        "version": 2,
                                        "identity_key": secrets.token_hex(32),
                                        "name": "invalid",
                                        "port": 6007,
                                        "workspaces": [
                                            workspace_record() if update else record
                                        ],
                                    }
                                )
                            )
                            if update:
                                assert (
                                    decode(await channel.recv())["type"] == "registered"
                                )
                                await channel.send(
                                    encode(
                                        {
                                            "type": "workspaces",
                                            "workspaces": [record],
                                        }
                                    )
                                )
                            with pytest.raises(ConnectionClosedError) as rejected:
                                await channel.recv()
                            assert rejected.value.rcvd.code == 1008
                        await eventually(
                            lambda: list(gate.state.router.nodes) == [good.node_id]
                        )
                        response = await browser.get("/api/workspaces")
                        assert response.status_code == 200
                        assert response.json()["nodes"][0]["id"] == good.node_id


async def test_offline_route_requires_its_original_identity_key():
    gate = create_app("router-password")
    async with serve_router(gate) as (address, target):
        async with device(Starlette(), target) as owner:
            node_id = owner.node_id
            await owner.close()
            await eventually(lambda: node_id not in gate.state.router.nodes)
            async with tunnel_connect(target) as impostor:
                await impostor.send(
                    encode(
                        {
                            "type": "register",
                            "version": 2,
                            "id": node_id,
                            "identity_key": secrets.token_hex(32),
                            "name": "impostor",
                            "port": 6007,
                            "workspaces": [],
                        }
                    )
                )
                with pytest.raises(ConnectionClosedError):
                    await impostor.recv()
            assert node_id not in gate.state.router.nodes
            await owner.start()
            await eventually(lambda: owner.connected)
            assert owner.node_id == node_id
            async with ip_browser(address) as browser:
                await login(browser)
                response = await browser.get("/api/workspaces")
                key_leaked = owner._identity_key in response.text
                assert not key_leaked


@pytest.mark.parametrize("collision", [False, True])
async def test_data_channel_is_bound_to_its_device(monkeypatch, collision):
    async def index(request):
        return Response("owner")

    gate = create_app("router-password")
    entered = asyncio.Event()
    release = asyncio.Event()
    async with serve_router(gate) as (address, target):
        async with device(Starlette(routes=[Route("/", index)]), target) as owner:
            async with ip_browser(address) as admin:
                await login(admin)
                await verify_device(admin, owner.node_id)
            impostor_key = secrets.token_hex(32)
            if collision:
                monkeypatch.setattr(
                    "pycodex_router.server.device_id",
                    lambda key: owner.node_id if key == impostor_key else device_id(key),
                )
            async with httpx.AsyncClient(base_url=address, trust_env=False) as api:
                assert (await api.get("/api/workspaces", headers={
                    "Authorization": "Bearer " + impostor_key,
                })).status_code == 401
                assert (await api.get("/api/workspaces", headers={
                    "Authorization": "Bearer " + owner._identity_key,
                })).status_code == 200
            serve_request = owner._serve

            async def delayed(stream_id):
                entered.set()
                await release.wait()
                await serve_request(stream_id)

            monkeypatch.setattr(owner, "_serve", delayed)
            async with ip_browser(address) as browser:
                await login(browser)
                pending = asyncio.create_task(
                    browser.get(node_url(address, owner.node_id))
                )
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    stream_id = next(iter(gate.state.router.streams))
                    async with tunnel_connect(target, "data") as impostor:
                        await impostor.send(
                            encode(
                                {
                                    "stream_id": stream_id,
                                    "identity_key": impostor_key,
                                }
                            )
                        )
                        with pytest.raises(ConnectionClosedError) as rejected:
                            await impostor.recv()
                        assert rejected.value.rcvd.code == 1008
                finally:
                    release.set()
                    response = await asyncio.wait_for(pending, 5)
                assert response.status_code == 200
                assert response.text == "owner"


async def test_trusted_devices_use_ip_paths_and_keep_browser_header_checks():
    async def page(request):
        response = JSONResponse(
            {"router_cookie_received": "pycodex_router_auth" in request.cookies,
             "management_header_received": "x-pycodex-router-management" in request.headers}
        )
        response.headers.append(
            "set-cookie", "pycodex_router_auth=poison; Path=/; Domain=router.localhost"
        )
        response.headers.append(
            "set-cookie", "pycodex_ws_auth=fixture; Path=/; Domain=router.localhost"
        )
        response.headers["service-worker-allowed"] = "/"
        response.headers["access-control-allow-origin"] = "*"
        return response

    gate = create_app("router-password")
    async with serve_router(gate) as (address, target):
        async with device(
            Starlette(routes=[Route("/", page, methods=["GET", "POST"])]), target
        ) as first:
            async with device(
                Starlette(routes=[Route("/", lambda request: Response("second"))]),
                target,
            ) as second:
                async with ip_browser(address) as browser:
                    await login(browser)
                    await verify_device(browser, first.node_id)
                    await verify_device(browser, second.node_id)
                    first_url = node_url(address, first.node_id)
                    second_url = node_url(address, second.node_id)
                    assert origin(first_url) == origin(second_url) == address
                    response = await browser.get(first_url)
                    assert response.json() == {"router_cookie_received": False, "management_header_received": False}
                    assert (
                        response.headers["service-worker-allowed"]
                        == urlsplit(first_url).path
                    )
                    assert "access-control-allow-origin" not in response.headers
                    cookies = response.headers.get_list("set-cookie")
                    assert len(cookies) == 1
                    assert "Domain=" not in cookies[0]
                    assert "HttpOnly" in cookies[0]
                    inventory = await browser.get("/api/workspaces")
                    assert inventory.status_code == 200
                    assert {node["url"] for node in inventory.json()["nodes"]} == {
                        "/n/" + first.node_id[:5] + "/",
                        "/n/" + second.node_id[:5] + "/",
                    }
                    assert (await browser.get(second_url)).text == "second"
                    for destination in (
                        address + "/api/workspaces",
                        second_url,
                    ):
                        assert (
                            await browser.get(
                                destination, headers={"Origin": "https://other.example"}
                            )
                        ).status_code == 403
                    assert (await browser.get(urlsplit(first_url).path)).status_code == 200
                    assert (await browser.post(first_url)).status_code == 200


@pytest.mark.parametrize("root", ["", "/remote"])
async def test_device_aliases_are_authenticated_and_do_not_change_identity(
    tmp_path, root
):
    path = tmp_path / "router-aliases.json"
    gate = create_app("router-password", aliases_path=path)
    app = Starlette(routes=[Route("/", lambda request: Response("device"))])
    async with serve_router(gate, root) as (address, target):
        async with device(
            app, target, workspaces=lambda: [workspace_record()]
        ) as first:
            async with device(
                app, target, workspaces=lambda: [workspace_record()]
            ) as second:
                async with ip_browser(address) as browser:
                    endpoint = root + "/api/nodes/" + first.node_id + "/alias"
                    registered = path.read_bytes()
                    response = await browser.post(endpoint, json={"alias": "开发机"})
                    assert response.status_code == 401
                    assert path.read_bytes() == registered
                    await login(browser, root)
                    await verify_device(browser, first.node_id, root)
                    before = (await browser.get(root + "/api/workspaces")).json()
                    original = next(
                        node for node in before["nodes"] if node["id"] == first.node_id
                    )
                    assert (
                        original["name"] == gate.state.router.nodes[second.node_id].name
                    )

                    response = await browser.post(endpoint, json={"alias": "  开发机  "})
                    assert response.json() == {"alias": "开发机"}
                    after = (await browser.get(root + "/api/workspaces")).json()
                    after_nodes = {node["id"]: node for node in after["nodes"]}
                    assert after_nodes[first.node_id] == dict(original, alias="开发机")
                    assert after["workspaces"] == before["workspaces"]
                    assert gate.state.router.nodes[first.node_id].name == original["name"]
                    assert after_nodes[second.node_id]["alias"] == ""
                    assert (await browser.get(original["url"])).text == "device"
                    assert json.loads(path.read_text(encoding="utf-8")) == {
                        first.node_id: "开发机", second.node_id: ""
                    }
                    if os.name == "posix":
                        assert path.stat().st_mode & 0o777 == 0o600
                    saved = path.read_bytes()

                    for payload in [
                        {},
                        [],
                        {"alias": None},
                        {"alias": 1},
                        {"alias": ""},
                        {"alias": "   "},
                        {"alias": "a" * 129},
                        {"alias": "two\nlines"},
                    ]:
                        assert (
                            await browser.post(endpoint, json=payload)
                        ).status_code == 422
                    for body in [b"{", b'{"alias":"\\ud800"}']:
                        assert (
                            await browser.post(
                                endpoint,
                                content=body,
                                headers={"Content-Type": "application/json"},
                            )
                        ).status_code == 422
                    assert (
                        await browser.post(
                            endpoint,
                            json={"alias": "other"},
                            headers={"Origin": "https://other.example"},
                        )
                    ).status_code == 403
                    assert (
                        await browser.post(
                            root + "/api/nodes/missing/alias", json={"alias": "other"}
                        )
                    ).status_code == 404
                    assert gate.state.router.aliases == {
                        first.node_id: "开发机", second.node_id: ""
                    }
                    assert path.read_bytes() == saved

                    response = await browser.post(endpoint, json={"alias": "机"})
                    assert response.json() == {"alias": "机"}
                    updated = (await browser.get(root + "/api/workspaces")).json()
                    updated_nodes = {node["id"]: node for node in updated["nodes"]}
                    assert updated_nodes[first.node_id] == dict(original, alias="机")
                    assert json.loads(path.read_text(encoding="utf-8")) == {
                        first.node_id: "机", second.node_id: ""
                    }


async def test_device_alias_and_verification_require_a_router_password():
    async with serve_router(create_app()) as (address, target):
        async with device(Starlette(), target) as client:
            async with ip_browser(address) as browser:
                response = await browser.post(
                    "/api/nodes/" + client.node_id + "/alias", json={"alias": "device"}
                )
                assert response.status_code == 401
                assert (await browser.post(
                    "/api/nodes/" + client.node_id + "/verify"
                )).status_code == 401


@pytest.mark.parametrize("root", ["", "/remote"])
async def test_device_order_is_shared_persistent_and_preserves_offline_slots(
    tmp_path, root
):
    path = tmp_path / "router-aliases.json"
    gate = create_app("router-password", aliases_path=path)
    app = Starlette()
    async with serve_router(gate, root) as (address, target):
        async with device(app, target) as first:
            async with device(app, target) as second:
                async with device(app, target) as third:
                    original = [first.node_id, second.node_id, third.node_id]
                    async with ip_browser(address) as browser:
                        endpoint = root + "/api/nodes/order"
                        saved = path.read_bytes()
                        assert (await browser.post(
                            endpoint, json={"order": original[::-1]}
                        )).status_code == 401
                        assert path.read_bytes() == saved
                        await login(browser, root)
                        for node_id in original:
                            await verify_device(browser, node_id, root)
                        assert (await browser.post(
                            root + "/api/nodes/" + first.node_id + "/alias",
                            json={"alias": "Build server"},
                        )).status_code == 200
                        before = (await browser.get(root + "/api/workspaces")).json()
                        assert [node["id"] for node in before["nodes"]] == original
                        order = original[::-1]
                        response = await browser.post(endpoint, json={"order": order})
                        assert response.json() == {"order": order}
                        assert list(json.loads(path.read_text(encoding="utf-8"))) == order
                        if os.name == "posix":
                            assert path.stat().st_mode & 0o777 == 0o600
                        async with ip_browser(address) as other:
                            await other.post(
                                root + "/login", json={"password": "router-password"}
                            )
                            after = (await other.get(root + "/api/workspaces")).json()
                        assert after["nodes"] == before["nodes"][::-1]
                        assert after["workspaces"] == before["workspaces"][::-1]

                        saved = path.read_bytes()
                        for payload in (
                            {}, [], {"order": None}, {"order": "invalid"},
                            {"order": [first.node_id, first.node_id]},
                            {"order": [1]}, {"order": [{}]}, {"order": ["missing"]},
                        ):
                            assert (await browser.post(
                                endpoint, json=payload
                            )).status_code == 422
                        assert (await browser.post(
                            endpoint, json={"order": []}
                        )).status_code == 409
                        assert (await browser.post(
                            endpoint, json={"order": order + ["a" * 52]}
                        )).status_code == 409
                        assert (await browser.post(
                            endpoint, json={"order": order},
                            headers={"Origin": "https://other.example"},
                        )).status_code == 403
                        assert (await browser.post(
                            endpoint, content=b" " * (64 * 1024 + 1),
                            headers={"Content-Type": "application/json"},
                        )).status_code == 413
                        assert path.read_bytes() == saved

                        await second.close()
                        await eventually(lambda: second.node_id not in gate.state.router.nodes)
                        assert (await browser.post(
                            endpoint, json={"order": order}
                        )).status_code == 409
                        assert (await browser.post(
                            endpoint, json={"order": [first.node_id, third.node_id]}
                        )).status_code == 200
                        assert list(json.loads(path.read_text(encoding="utf-8"))) == original
                        await second.start()
                        await eventually(lambda: second.connected)
                        inventory = (await browser.get(root + "/api/workspaces")).json()
                        assert [node["id"] for node in inventory["nodes"]] == original

                        async with device(app, target) as newcomer:
                            inventory = (await browser.get(root + "/api/workspaces")).json()
                            assert [node["id"] for node in inventory["nodes"]] == original + [newcomer.node_id]
                        # Reload the file and reconnect in a different arrival order.
                        restarted = create_app("router-password", aliases_path=path)
                        for client in (first, second, third):
                            await client.close()
                        async with serve_router(restarted, root) as (web, new_target):
                            async with AsyncExitStack() as stack:
                                for client in (third, second, first):
                                    channel = await stack.enter_async_context(
                                        tunnel_connect(new_target)
                                    )
                                    await channel.send(encode({
                                        "type": "register", "version": 2,
                                        "identity_key": client._identity_key,
                                        "name": "device", "port": 6007,
                                        "workspaces": [workspace_record()],
                                    }))
                                    assert decode(await channel.recv())["id"] == client.node_id
                                async with ip_browser(web) as reader:
                                    await reader.post(
                                        root + "/login",
                                        json={"password": "router-password"},
                                    )
                                    inventory = (await reader.get(root + "/api/workspaces")).json()
                                    assert [node["id"] for node in inventory["nodes"]] == original
                                    assert inventory["nodes"][0]["alias"] == "Build server"
                        assert list(restarted.state.router.aliases)[:3] == original


async def test_device_order_requires_a_router_password():
    async with serve_router(create_app()) as (address, target):
        async with device(Starlette(), target) as client:
            async with ip_browser(address) as browser:
                assert (await browser.post(
                    "/api/nodes/order", json={"order": [client.node_id]}
                )).status_code == 401


@pytest.mark.parametrize(
    "contents", [
        "{", "[]", '{"invalid": "alias"}', '{"' + "a" * 16 + '": 42}',
    ]
)
def test_invalid_alias_files_are_not_replaced(tmp_path, contents):
    path = tmp_path / "router-aliases.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        create_app(aliases_path=path)
    assert path.read_text(encoding="utf-8") == contents


def test_alias_write_failure_keeps_previous_state(tmp_path, monkeypatch):
    path = tmp_path / "router-aliases.json"
    node_id = "a" * 52
    other_id = "b" * 52
    path.write_text(json.dumps({node_id: "original", other_id: ""}), encoding="utf-8")
    router = create_app(aliases_path=path).state.router
    before = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr("pycodex_router.server.os.replace", fail_replace)
        with pytest.raises(OSError, match="disk full"):
            router._save_aliases({other_id: "", node_id: "changed"})
    assert router.aliases == {node_id: "original", other_id: ""}
    assert list(router.aliases) == [node_id, other_id]
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("router-aliases.json.*"))


def test_registration_key_file_is_private_and_reused(tmp_path):
    path = tmp_path / "router" / "router.key"
    first = load_registration_key(path)
    assert re.fullmatch("[1-9A-HJ-NP-Za-km-z]{16,22}", first)
    assert load_registration_key(path) == first
    assert load_registration_key(tmp_path / "another.key") != first
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("contents", [b"", b"invalid", b"\xff", b"0" * 22, b"a" * 23])
def test_invalid_registration_key_file_is_not_replaced(tmp_path, contents):
    path = tmp_path / "router.key"
    path.write_bytes(contents)
    path.chmod(0o600)
    with pytest.raises(ValueError, match="invalid router registration key file"):
        load_registration_key(path)
    assert path.read_bytes() == contents


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
def test_registration_key_file_rejects_shared_permissions(tmp_path):
    path = tmp_path / "router.key"
    load_registration_key(path)
    path.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only permissions"):
        load_registration_key(path)


@pytest.mark.parametrize("root", ["", "/remote"])
async def test_registration_key_requires_management_proof_and_is_not_cached(root):
    gate = create_app("router-password")
    key = gate.state.router.registration_key
    async with serve_router(gate, root) as (address, target):
        async with ip_browser(address) as browser:
            path = root + "/api/registration-key"
            assert (await browser.get(path)).status_code == 401
            assert key not in (await browser.get(root + "/login")).text
            await browser.post(root + "/login", json={"password": "router-password"})
            assert (await browser.get(path)).status_code == 401
            await authorize_management(browser, root)
            response = await browser.get(path)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.json()["key"] == key
            assert key not in (await browser.get(root + "/")).text
            assert key not in (await browser.get(root + "/api/workspaces")).text
            assert (
                await browser.get(path, headers={"Origin": "https://other.example"})
            ).status_code == 403
            for _attempt in range(3):
                await browser.post(root + "/login", json={"password": "incorrect"})
            assert (await browser.get(path)).status_code == 403


@pytest.mark.parametrize("root", ["", "/remote"])
async def test_browsing_session_is_separate_from_router_management(root):
    gate = create_app("fixture-password")
    async with serve_router(gate, root) as (address, target), ip_browser(address) as browser:
        response = await browser.post(root + "/login", json={"password": "fixture-password"})
        assert set(response.json()) == {"ok", "redirect"}
        assert (await browser.get(root + "/api/workspaces")).status_code == 200
        frame = await browser.get(root + "/manage")
        sandbox = frame.headers.get_list("content-security-policy")[0].split(";")[0]
        assert set(sandbox.split()) == {"sandbox", "allow-scripts", "allow-forms"}
        for method, path in (
            ("GET", "/api/registration-key"), ("POST", "/api/nodes/abcde/verify"),
            ("POST", "/api/nodes/abcde/alias"), ("POST", "/api/nodes/order"),
        ):
            denied = await browser.request(method, root + path, headers={"Origin": address})
            assert denied.status_code == 401
        assert (await browser.post(root + "/manage/login", json={})).status_code == 401

        async with ip_browser(address) as form:
            null_origin = {"Origin": "null"}
            grant = await form.post(root + "/manage/login", json={"password": "fixture-password"},
                                    headers=null_origin)
            assert grant.status_code == 200 and not grant.cookies
            assert grant.headers["cache-control"] == "no-store"
            assert grant.headers["access-control-allow-origin"] == "null"
            assert "access-control-allow-credentials" not in grant.headers
            headers = dict(null_origin, **{"X-Pycodex-Router-Management": grant.json()["token"]})
            assert (await form.get(root + "/api/registration-key", headers=headers)).status_code == 200
            assert (await form.get(root + "/api/workspaces", headers=headers)).status_code == 403
            assert (await form.post(root + "/manage/login", json={}, headers=null_origin)).status_code == 401
            assert (await form.post(root + "/login", json={})).status_code == 401
            assert (await form.post(root + "/manage/login", json={}, headers=null_origin)).status_code == 403
            assert (await form.get(root + "/api/registration-key", headers=headers)).status_code == 403


async def test_registration_key_is_not_exposed_by_an_app_without_a_password():
    async with serve_router(create_app()) as (address, target):
        async with ip_browser(address) as browser:
            assert (await browser.get("/api/registration-key")).status_code == 401


async def test_registration_key_includes_configured_device_port():
    pin = "ab" * 32
    gate = create_app("router-password", device_port=6123, tunnel_cert_sha256=pin)
    async with serve_router(gate) as (address, _target):
        async with ip_browser(address) as browser:
            await login(browser)
            response = await browser.get("/api/registration-key")
            assert response.status_code == 200
            assert response.json() == {
                "key": gate.state.router.registration_key,
                "device_port": 6123,
                "cert_sha256": pin,
            }
            gate.state.router.device_port = 0
            gate.state.router.tunnel_cert_sha256 = None
            response = await browser.get("/api/registration-key")
            assert response.json() == {"key": gate.state.router.registration_key}


async def test_tunnels_require_registration_key_instead_of_browser_credentials():
    gate = create_app("router-password")
    async with serve_router(gate) as (address, target):
        tunnel, key = parse_target(target)
        async with ip_browser(address) as browser:
            await login(browser)
            headers = [
                {},
                {"Authorization": "Bearer incorrect"},
                {"Authorization": "Bearer router-password"},
                {"Cookie": "pycodex_router_auth=" + browser.cookies["pycodex_router_auth"]},
                {"Authorization": "Bearer " + key, "Origin": address},
            ]
            for endpoint in ("control", "data"):
                for invalid_headers in headers:
                    with pytest.raises(InvalidStatusCode) as rejected:
                        async with connect(
                            tunnel_url(tunnel, endpoint), extra_headers=invalid_headers
                        ):
                            pass
                    assert rejected.value.status_code == 403
                    assert gate.state.router.nodes == {}
                    assert gate.state.router.streams == {}
            async with device(Starlette(), target) as client:
                assert list(gate.state.router.nodes) == [client.node_id]


async def test_wrong_registration_key_retries_without_logging_credentials(caplog):
    gate = create_app("router-password", registration_key="a" * 22)
    async with serve_router(gate) as (address, target):
        tunnel, key = parse_target(target)
        wrong_key = "b" * 22
        client = RouterClient(
            Starlette(),
            client_target(tunnel, wrong_key),
            "device",
            6007,
            lambda: [],
            reconnect_seconds=0.01,
        )
        await client.start()
        try:
            await eventually(
                lambda: sum(
                    "InvalidStatusCode" in record.getMessage()
                    for record in caplog.records
                ) >= 3
            )
            assert not client.connected
            assert not client._task.done()
            assert not gate.state.router.nodes
            assert "status_code=403" in caplog.text
            assert key not in caplog.text
            assert wrong_key not in caplog.text
            assert wrong_key not in client.control_url
            assert wrong_key not in client.data_url
        finally:
            await client.close()


@pytest.mark.parametrize("password_args,stdin_data", [
    ((), b""), (("--password", ""), b"unused\n"),
    (("--password",), b""), (("--password",), b"\n"),
])
async def test_router_cli_requires_a_nonempty_password(password_args, stdin_data):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "pycodex_router",
        "--listen",
        "127.0.0.1:0",
        "--tunnel-listen",
        "localhost:0",
        *password_args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, error = await asyncio.wait_for(process.communicate(stdin_data), 5)
        assert process.returncode == 2
        assert b"--password" in error
        assert b"Uvicorn running" not in output
        assert b"pycodex-ws --listen-to" not in output
    finally:
        if process.returncode is None:
            process.terminate()
            await asyncio.wait_for(process.communicate(), 10)


@pytest.mark.parametrize("tunnel_host,password_args,stdin_password", [
    ("localhost", ("--password", "router-password"), None),
    ("0.0.0.0", ("--password",), "  stdin-password  "),
])
async def test_cli_starts_two_listeners_and_attaches_an_owned_workspace(
    tmp_path, tunnel_host, password_args, stdin_password
):
    config = tmp_path / "workspaces.json"
    config.write_text('{"workspaces": []}\n', encoding="utf-8")
    router = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "pycodex_router",
        "--listen",
        "127.0.0.1:0",
        "--tunnel-listen",
        tunnel_host + ":0",
        *password_args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    workspace = None
    try:
        if stdin_password is not None:
            router.stdin.write((stdin_password + "\r\nignored\n").encode("utf-8"))
            await router.stdin.drain()
        router.stdin.close()

        async def addresses():
            result = []
            target = None
            while len(result) < 2 or target is None:
                line = await router.stdout.readline()
                assert line, "router exited before opening its listeners"
                match = re.search(
                    rb"http://(?:127\.0\.0\.1|localhost|0\.0\.0\.0):[0-9]+", line
                )
                if match:
                    result.append(match.group().decode("ascii"))
                prefix = b"  pycodex-ws --listen-to "
                if line.startswith(prefix):
                    target = line[len(prefix) :].decode("ascii").strip()
            return result, target

        (public, tunnel), target = await asyncio.wait_for(addresses(), 10)
        registration_key = (Path(os.environ["CODEX_HOME"]) / "router.key").read_text(
            encoding="ascii"
        ).strip()
        cert_file = Path(os.environ["CODEX_HOME"]) / "router-tunnel.pem"
        key_file = Path(os.environ["CODEX_HOME"]) / "router-tunnel.key"
        assert cert_file.exists() and key_file.exists()
        if os.name == "posix":
            assert key_file.stat().st_mode & 0o777 == 0o600
        from pycodex_router.protocol import parse_tunnel_target
        from pycodex_router.tls import cert_pem_sha256

        expected_pin = cert_pem_sha256(cert_file.read_text(encoding="ascii"))
        target_address, target_key, target_pin = parse_tunnel_target(target)
        assert target_key == registration_key
        assert target_pin == expected_pin
        assert urlsplit(target_address).port == urlsplit(tunnel).port
        assert urlsplit(target_address).scheme == "wss"
        if tunnel_host == "0.0.0.0":
            assert "ROUTER_HOST" in target
            target = target.replace("ROUTER_HOST", "127.0.0.1")
            tunnel = tunnel.replace("0.0.0.0", "127.0.0.1")
        else:
            assert urlsplit(target_address).hostname == "localhost"
        probe = RouterClient(Starlette(), target, "probe", 0, lambda: [])
        async with probe._connect(probe.control_url) as channel:
            await probe._register(channel)
            assert urlsplit(probe.api_url).scheme == "https"
            assert probe.api_cert_sha256 == expected_pin
            assert urlsplit(probe.api_url).port == urlsplit(public).port
            assert urlsplit(probe.api_url).hostname == urlsplit(probe.control_url).hostname
            # Verify the CLI enabled HTTPS on the actual browser/API socket.
            import ssl
            api_tls = ssl.create_default_context(cafile=str(cert_file))
            api_tls.check_hostname = False  # This fixture trusts the exact self-signed router certificate.
            async with httpx.AsyncClient(base_url=probe.api_url, verify=api_tls, trust_env=False) as api:
                assert (await api.get("/api/workspaces")).status_code == 401
        # Dual-mode default also keeps legacy plaintext ws:// clients working on the same port.
        plain_target = "{0}@{1}:{2}".format(
            registration_key,
            urlsplit(target_address).hostname if tunnel_host != "0.0.0.0" else "127.0.0.1",
            urlsplit(tunnel).port,
        )
        plain_probe = RouterClient(Starlette(), plain_target, "plain-probe", 0, lambda: [])
        async with plain_probe._connect(plain_probe.control_url) as plain_channel:
            await plain_probe._register(plain_channel)
        # Wrong TLS pin is rejected before HTTP Upgrade.
        wrong_pin_target = target.replace(expected_pin, "0" * 64)
        bad_probe = RouterClient(Starlette(), wrong_pin_target, "bad-pin", 0, lambda: [])
        with pytest.raises(InvalidHandshake):
            async with bad_probe._connect(bad_probe.control_url):
                pass
        workspace = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "workspace_server",
            "--workspace-config",
            str(config),
            "--listen-to",
            target,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        async with ip_browser(public) as browser:

            async def registered():
                while True:
                    if workspace.returncode is not None:
                        raise AssertionError(
                            (await workspace.stdout.read()).decode(
                                "utf-8", errors="replace"
                            )
                        )
                    try:
                        await login(browser, password=stdin_password or "router-password")
                    except httpx.ConnectError:
                        await asyncio.sleep(0.02)
                        continue
                    inventory = (await browser.get("/api/workspaces")).json()
                    if inventory["nodes"]:
                        return inventory
                    await asyncio.sleep(0.02)

            inventory = await asyncio.wait_for(registered(), 10)
            node = inventory["nodes"][0]
            assert node["id"]
            assert node["verified"] is False
            await verify_device(browser, node["id"])
            verified_file = Path(os.environ["CODEX_HOME"]) / "router-verified.json"
            assert json.loads(verified_file.read_text(encoding="utf-8")) == [node["id"]]
            assert node["name"].startswith(socket.gethostname() + "/127.0.0.1:")
            local_port = int(node["name"].rsplit(":", 1)[1])
            assert local_port > 0
            local_url = "http://127.0.0.1:{0}".format(local_port)
            async with httpx.AsyncClient(base_url=local_url, trust_env=False) as local:
                assert (await local.get("/api/workspaces")).json()["workspaces"] == []
            assert inventory["workspaces"] == []
            renamed = await browser.post(
                "/api/nodes/" + node["id"] + "/alias", json={"alias": "CLI device"}
            )
            assert renamed.status_code == 200
            aliases_file = Path(os.environ["CODEX_HOME"]) / "router-aliases.json"
            assert json.loads(aliases_file.read_text(encoding="utf-8")) == {
                probe.node_id: "",
                plain_probe.node_id: "",
                node["id"]: "CLI device",
            }
            assert (await browser.get(node["url"])).status_code == 200
            with pytest.raises(InvalidStatusCode):
                async with connect(tunnel_url(public, "control")):
                    pass
            async with httpx.AsyncClient(
                base_url=tunnel, trust_env=False
            ) as device_port:
                assert (await device_port.get("/login")).status_code == 404
                assert (
                    await device_port.get(
                        "/api/workspaces", headers={"Host": urlsplit(public).netloc}
                    )
                ).status_code == 404
            # Closing its owner pipe must detach the device and drain its backend.
            workspace.stdin.close()
            diagnostics, _unused = await asyncio.wait_for(workspace.communicate(), 10)
            assert workspace.returncode == 0, diagnostics.decode(
                "utf-8", errors="replace"
            )
            assert ("pycodex workspace listening on " + local_url).encode() in diagnostics.splitlines()
            snapshot = (await browser.get("/api/workspaces")).json()
            assert snapshot["nodes"] == []
            audit_path = verified_file.with_name("router-audit.jsonl")
            audit_rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
            assert any(row["event"] == "login" and row["outcome"] == "accepted" for row in audit_rows)
            assert any(row["event"] == "device_verify" and row["node_id"] == node["id"] for row in audit_rows)
    finally:
        try:
            if workspace is not None and workspace.returncode is None:
                workspace.stdin.close()
                await asyncio.wait_for(workspace.communicate(), 10)
        finally:
            if router.returncode is None:
                router.terminate()
            diagnostics, _unused = await asyncio.wait_for(router.communicate(), 10)
            assert router.returncode in (0, -signal.SIGTERM), diagnostics.decode(
                "utf-8", errors="replace"
            )
            assert b"Application shutdown complete" in diagnostics


async def test_cli_can_exit_normally_while_router_is_offline(tmp_path):
    config = tmp_path / "workspaces.json"
    config.write_text('{"workspaces": []}\n', encoding="utf-8")
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    target = "1" * 22 + "@127.0.0.1:{0}".format(listener.getsockname()[1])
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "workspace_server",
            "--listen",
            "127.0.0.1:0",
            "--workspace-config",
            str(config),
            "--listen-to",
            target,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        diagnostics, _unused = await asyncio.wait_for(process.communicate(), 10)
        assert process.returncode == 0, diagnostics.decode("utf-8", errors="replace")
        assert b"Application startup complete" in diagnostics
        assert b"Application shutdown complete" in diagnostics
    finally:
        listener.close()
        if process is not None and process.returncode is None:
            process.terminate()
            await asyncio.wait_for(process.communicate(), 10)


@pytest.mark.parametrize(
    "target,expected",
    [
        ("127.0.0.1:6000", "ws://127.0.0.1:6000/tunnel/control"),
        ("https://gate.example/router/", "wss://gate.example/router/tunnel/control"),
        ("ws://[::1]:6000", "ws://[::1]:6000/tunnel/control"),
    ],
)
def test_router_addresses(target, expected):
    assert tunnel_url(target, "control") == expected


@pytest.mark.parametrize(
    "target",
    [
        "ftp://example.com",
        "ws://",
        "ws://user:password@example.com",
        "ws://example.com?token=hidden",
        "ws://example.com/#fragment",
        "ws://example.com:70000",
    ],
)
def test_router_addresses_reject_credentials_and_invalid_endpoints(target):
    with pytest.raises(ValueError):
        tunnel_url(target, "control")


@pytest.mark.parametrize(
    "target,expected",
    [
        ("{key}@127.0.0.1", "ws://127.0.0.1:6000"),
        ("{key}@127.0.0.1:7000", "ws://127.0.0.1:7000"),
        ("{key}@[::1]", "ws://[::1]:6000"),
        ("ws://{key}@[::1]:7000", "ws://[::1]:7000"),
        ("ws://{key}@router.example", "ws://router.example"),
        ("wss://{key}@router.example/remote/", "wss://router.example/remote/"),
        ("https://{key}@router.example/remote", "https://router.example/remote"),
    ],
)
def test_router_target_separates_key_from_address(target, expected):
    key = "a" * 22
    address, parsed_key = parse_target(target.format(key=key))
    assert address == expected
    assert parsed_key == key
    assert key not in tunnel_url(address, "control")
    assert key not in tunnel_url(address, "data")
    assert key not in tunnel_url(address, "peer")


@pytest.mark.parametrize(
    "target",
    [
        "127.0.0.1:6000",
        "ws://127.0.0.1:6000",
        "invalid@127.0.0.1:6000",
        "{key}x@127.0.0.1:6000",
        "ws://{key}:password@127.0.0.1:6000",
        "ws://{key}@",
        "ftp://{key}@router.example",
        "ws://{key}@127.0.0.1:70000",
        "ws://{key}@127.0.0.1:{key}",
        "ws://{key}@127.0.0.1?key={key}",
        "ws://{key}@127.0.0.1/#fragment",
    ],
)
def test_invalid_router_target_errors_do_not_include_the_key(target):
    key = "a" * 22
    with pytest.raises(ValueError) as error:
        parse_target(target.format(key=key))
    assert "router-generated registration key" in str(error.value)
    assert key not in str(error.value)


def test_router_tunnel_target_pin_parsing_and_validation():
    from pycodex_router.protocol import direct_ticket_ack, parse_tunnel_target

    key = "a" * 22
    pin = "0123456789abcdef" * 4
    address, parsed_key, parsed_pin = parse_tunnel_target(
        "wss://{0}.{1}@router.example:6000".format(key, pin.upper())
    )
    assert address == "wss://router.example:6000"
    assert parsed_key == key
    assert parsed_pin == pin

    address2, parsed_key2, parsed_pin2 = parse_tunnel_target(
        "https://{0}.{1}@router.example/remote".format(key, pin)
    )
    assert address2 == "https://router.example/remote"
    assert parsed_key2 == key
    assert parsed_pin2 == pin

    ipv6_addr, ipv6_key, ipv6_pin = parse_tunnel_target(
        "wss://{0}.{1}@[::1]:6000".format(key, pin)
    )
    assert ipv6_addr == "wss://[::1]:6000"
    assert ipv6_key == key
    assert ipv6_pin == pin

    # Legacy 2-tuple parse_target rejects pinned targets so callers cannot drop TLS pinning.
    with pytest.raises(ValueError) as pin_err:
        parse_target("wss://{0}.{1}@router.example:6000".format(key, pin))
    assert key not in str(pin_err.value)
    assert pin not in str(pin_err.value)

    for invalid in (
        "ws://{0}.{1}@127.0.0.1:6000".format(key, pin),
        "{0}.{1}@127.0.0.1:6000".format(key, pin),
        "wss://{0}.not-a-pin@127.0.0.1:6000".format(key),
        "wss://{0}.{1}ff@127.0.0.1:6000".format(key, pin),
    ):
        with pytest.raises(ValueError) as error:
            parse_tunnel_target(invalid)
        assert key not in str(error.value)
        assert pin not in str(error.value)

    # direct_ticket_ack binds cert_sha256 into the HMAC.
    identity = "02" * 32
    ack_plain = direct_ticket_ack("ticket-1", identity)
    ack_bound = direct_ticket_ack("ticket-1", identity, cert_sha256=pin)
    ack_other = direct_ticket_ack("ticket-1", identity, cert_sha256="ff" * 32)
    assert ack_bound != ack_plain
    assert ack_bound != ack_other


def test_self_signed_cert_persistence_and_permissions(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import ssl
    from pycodex_router.tls import generate_self_signed_cert, load_or_create_cert_files

    cert_path = tmp_path / "tls" / "router-tunnel.pem"
    key_path = tmp_path / "tls" / "router-tunnel.key"
    cert_pem, fp1, ctx1 = load_or_create_cert_files(cert_path, key_path)
    assert isinstance(ctx1, ssl.SSLContext)
    assert re.fullmatch("[0-9a-f]{64}", fp1)
    if os.name == "posix":
        assert key_path.stat().st_mode & 0o777 == 0o600
    cert_pem2, fp2, _ctx2 = load_or_create_cert_files(cert_path, key_path)
    assert cert_pem2 == cert_pem
    assert fp2 == fp1

    # Concurrent startups on a fresh directory converge on one matching pair.
    race_dir = tmp_path / "race"
    race_cert = race_dir / "router-tunnel.pem"
    race_key = race_dir / "router-tunnel.key"
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(
                lambda _i: load_or_create_cert_files(race_cert, race_key), range(6)
            )
        )
    assert len({fp for _pem, fp, _ctx in results}) == 1
    assert len({pem for pem, _fp, _ctx in results}) == 1

    # Mismatched existing cert/key pair fails loudly.
    other_cert, _other_key, _other_fp = generate_self_signed_cert("other")
    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "router-tunnel.pem").write_text(other_cert, encoding="ascii")
    (mismatch_dir / "router-tunnel.key").write_text(
        key_path.read_text(encoding="ascii"), encoding="ascii"
    )
    if os.name == "posix":
        os.chmod(str(mismatch_dir / "router-tunnel.key"), 0o600)
    with pytest.raises(ssl.SSLError):
        load_or_create_cert_files(
            mismatch_dir / "router-tunnel.pem", mismatch_dir / "router-tunnel.key"
        )

    if os.name == "posix":
        os.chmod(str(key_path), 0o644)
        with pytest.raises(PermissionError):
            load_or_create_cert_files(cert_path, key_path)
        os.chmod(str(key_path), 0o600)

    cert_path.unlink()
    with pytest.raises(ValueError):
        load_or_create_cert_files(cert_path, key_path)


async def test_dual_mode_and_require_tunnel_tls_enforces_pin_before_upgrade(tmp_path):
    from websockets.legacy.server import serve as ws_serve
    from pycodex_router.tls import (
        build_server_ssl_context,
        dual_tls_http_protocol,
        generate_self_signed_cert,
    )

    cert_pem, key_pem, cert_sha256 = generate_self_signed_cert("pycodex-dual-test")
    ssl_ctx = build_server_ssl_context(cert_pem=cert_pem, key_pem=key_pem)

    # 1. Dual-mode tunnel listener accepts BOTH pinned wss:// (with large payload) and legacy ws://
    gate = create_app("router-password", tunnel_cert_sha256=cert_sha256)
    tunnel = create_tunnel_app(gate.state.router)

    async def large_echo(_request):
        return Response("Z" * (140 * 1024), media_type="text/plain")

    node_app = Starlette(routes=[Route("/w/big/payload", large_echo)])

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    tunnel_port = listener.getsockname()[1]

    dual_server = TestServer(
        uvicorn.Config(
            tunnel,
            loop="asyncio",
            http=dual_tls_http_protocol(ssl_ctx, tls_port=tunnel_port, require_tls=False),
            ws="websockets",
            access_log=False,
            log_level="error",
            ws_max_size=32 * 1024 * 1024,
        )
    )
    dual_task = asyncio.create_task(dual_server.serve(sockets=[listener]))
    try:
        await eventually(lambda: dual_server.started or dual_task.done())
        if dual_task.done():
            dual_task.result()
        async with serve(gate) as router_addr:
            wss_target = "wss://{0}.{1}@127.0.0.1:{2}".format(
                gate.state.router.registration_key, cert_sha256, tunnel_port
            )
            ws_target = "{0}@127.0.0.1:{1}".format(
                gate.state.router.registration_key, tunnel_port
            )
            async with device(node_app, wss_target, "tls-node") as tls_client, device(
                node_app, ws_target, "plain-node"
            ) as plain_client:
                async with ip_browser(router_addr) as browser:
                    await login(browser)
                    await verify_device(browser, tls_client.node_id)
                    await verify_device(browser, plain_client.node_id)
                    for cid in (tls_client.node_id, plain_client.node_id):
                        resp = await browser.get(node_url(router_addr, cid) + "w/big/payload")
                        assert resp.status_code == 200
                        assert resp.text == "Z" * (140 * 1024)
    finally:
        dual_server.should_exit = True
        await asyncio.wait_for(asyncio.shield(dual_task), 10)
        listener.close()

    # 2. Strict --require-tunnel-tls rejects plaintext ws:// while accepting pinned wss://
    strict_sock = socket.socket()
    strict_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    strict_sock.bind(("127.0.0.1", 0))
    strict_sock.listen(128)
    strict_port = strict_sock.getsockname()[1]
    strict_server = TestServer(
        uvicorn.Config(
            tunnel,
            loop="asyncio",
            http=dual_tls_http_protocol(ssl_ctx, tls_port=strict_port, require_tls=True),
            ws="websockets",
            access_log=False,
            log_level="error",
            ws_max_size=32 * 1024 * 1024,
        )
    )
    strict_task = asyncio.create_task(strict_server.serve(sockets=[strict_sock]))
    try:
        await eventually(lambda: strict_server.started or strict_task.done())
        plain_client = RouterClient(
            node_app,
            "{0}@127.0.0.1:{1}".format(gate.state.router.registration_key, strict_port),
            "rejected-plain",
            0,
            lambda: [],
        )
        with pytest.raises((InvalidHandshake, ConnectionClosedError, OSError)):
            async with plain_client._connect(plain_client.control_url):
                pass
        pinned_client = RouterClient(
            node_app,
            "wss://{0}.{1}@127.0.0.1:{2}".format(
                gate.state.router.registration_key, cert_sha256, strict_port
            ),
            "accepted-tls",
            0,
            lambda: [],
        )
        async with pinned_client._connect(pinned_client.control_url) as ch:
            await pinned_client._register(ch)
    finally:
        strict_server.should_exit = True
        await asyncio.wait_for(asyncio.shield(strict_task), 10)
        strict_sock.close()

    # 3. MITM presenting a different TLS cert must fail BEFORE receiving Authorization: Bearer KEY
    mitm_cert, mitm_key, mitm_fp = generate_self_signed_cert("pycodex-mitm")
    assert mitm_fp != cert_sha256
    mitm_ssl = build_server_ssl_context(cert_pem=mitm_cert, key_pem=mitm_key)
    mitm_seen_headers = []

    async def mitm_check(_path, headers):
        mitm_seen_headers.append(headers.get("Authorization", ""))
        return None

    async def mitm_handler(ws):
        await ws.wait_closed()

    mitm_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    mitm_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    mitm_sock.bind(("127.0.0.1", 0))
    mitm_port = mitm_sock.getsockname()[1]
    mitm_srv = await ws_serve(
        mitm_handler, sock=mitm_sock, ssl=mitm_ssl, process_request=mitm_check
    )
    try:
        victim = RouterClient(
            node_app,
            "wss://{0}.{1}@127.0.0.1:{2}".format(
                gate.state.router.registration_key, cert_sha256, mitm_port
            ),
            "victim",
            0,
            lambda: [],
        )
        with pytest.raises(InvalidHandshake):
            async with victim._connect(victim.control_url):
                pass
        assert mitm_seen_headers == []
    finally:
        mitm_srv.close()
        await mitm_srv.wait_closed()


async def test_dual_tls_protocol_close_notify_eof_backpressure_and_flow_control():
    import ssl
    from pycodex_router.tls import (
        DualTLSProtocol,
        build_pinned_client_ssl_context,
        build_server_ssl_context,
        generate_self_signed_cert,
    )

    cert_pem, key_pem, _fp = generate_self_signed_cert("pycodex-proto-test")
    server_ctx = build_server_ssl_context(cert_pem=cert_pem, key_pem=key_pem)
    client_ctx = build_pinned_client_ssl_context()
    loop = asyncio.get_running_loop()

    # 1. Peer close_notify triggers server close_notify + transport close, with exactly one eof_received.
    events = []
    closed_event = asyncio.Event()

    class RecordingProtocol(asyncio.Protocol):
        def __init__(self, keep_open=False, pause_after_first=False, echo_pong=True):
            self.keep_open = keep_open
            self.pause_after_first = pause_after_first
            self.echo_pong = echo_pong
            self.transport = None
            self.received = bytearray()

        def connection_made(self, transport):
            self.transport = transport
            events.append("made")

        def data_received(self, data):
            self.received.extend(data)
            events.append(("data", len(data)))
            if self.pause_after_first:
                self.pause_after_first = False
                self.transport.pause_reading()
                self.transport.pause_reading()  # Idempotent on Python 3.7+
            elif self.echo_pong and not self.keep_open:
                self.transport.write(b"pong")

        def eof_received(self):
            events.append("eof")
            if self.keep_open:
                self.transport.write(b"half-close-reply")
                self.transport.close()
                return True
            return False

        def connection_lost(self, exc):
            events.append("lost")
            closed_event.set()

    inner_holder = []

    def make_server(
        keep_open=False, pause_after_first=False, echo_pong=True, timeout=10.0
    ):
        def factory():
            proto = RecordingProtocol(
                keep_open=keep_open,
                pause_after_first=pause_after_first,
                echo_pong=echo_pong,
            )
            inner_holder.append(proto)
            return proto

        return loop.create_server(
            lambda: DualTLSProtocol(factory, server_ctx, handshake_timeout=timeout),
            "127.0.0.1",
            0,
        )

    srv = await make_server(keep_open=False)
    port = srv.sockets[0].getsockname()[1]
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port, ssl=client_ctx)
        writer.write(b"ping")
        await writer.drain()
        assert await asyncio.wait_for(reader.readexactly(4), 2) == b"pong"
        # Clean TLS close_notify via writer.close() without hanging server.
        writer.close()
        await asyncio.wait_for(closed_event.wait(), 2)
        await writer.wait_closed()
        assert events.count("eof") == 1
        assert events.count("lost") == 1
    finally:
        srv.close()
        await srv.wait_closed()

    # 2. Half-close (eof_received returns True) can still write reply then close cleanly.
    events.clear()
    closed_event.clear()
    srv2 = await make_server(keep_open=True)
    port2 = srv2.sockets[0].getsockname()[1]
    try:
        # Drive client with raw MemoryBIO so we can send TLS close_notify and keep reading server's reply.
        in_bio = ssl.MemoryBIO()
        out_bio = ssl.MemoryBIO()
        c_ssl = client_ctx.wrap_bio(in_bio, out_bio, server_side=False)
        raw_r, raw_w = await asyncio.open_connection("127.0.0.1", port2)
        while True:
            try:
                c_ssl.do_handshake()
                break
            except ssl.SSLWantReadError:
                out = out_bio.read()
                if out:
                    raw_w.write(out)
                    await raw_w.drain()
                in_bio.write(await asyncio.wait_for(raw_r.read(4096), 2))
        out = out_bio.read()
        if out:
            raw_w.write(out)
            await raw_w.drain()
        # Send TLS close_notify WITHOUT TCP FIN yet; server must reply & then close cleanly.
        try:
            c_ssl.unwrap()
        except ssl.SSLWantReadError:
            pass
        raw_w.write(out_bio.read())
        await raw_w.drain()
        reply = bytearray()
        got_server_close_notify = False
        while True:
            chunk = await asyncio.wait_for(raw_r.read(4096), 2)
            if not chunk:
                break
            in_bio.write(chunk)
            while True:
                try:
                    plain = c_ssl.read(4096)
                except ssl.SSLZeroReturnError:
                    got_server_close_notify = True
                    break
                except ssl.SSLWantReadError:
                    break
                if not plain:
                    got_server_close_notify = True
                    break
                reply.extend(plain)
        assert bytes(reply) == b"half-close-reply"
        assert got_server_close_notify is True
        await asyncio.wait_for(closed_event.wait(), 2)
        raw_w.close()
        await raw_w.wait_closed()
        assert events.count("eof") == 1
    finally:
        srv2.close()
        await srv2.wait_closed()

    # 2b. Paused reading with buffered TLS data + EOF delivers all data before EOF on resume.
    events.clear()
    closed_event.clear()
    srv2b = await make_server(keep_open=False, pause_after_first=True, echo_pong=False)
    port2b = srv2b.sockets[0].getsockname()[1]
    try:
        r_bp, w_bp = await asyncio.open_connection("127.0.0.1", port2b, ssl=client_ctx)
        payload = b"A" * 2048 + b"B" * (80 * 1024)
        w_bp.write(payload)
        await w_bp.drain()
        w_bp.close()
        await eventually(lambda: bool(inner_holder) and inner_holder[-1].transport is not None and not inner_holder[-1].transport.is_reading())
        assert events.count("eof") == 0
        inner_holder[-1].transport.resume_reading()
        await asyncio.wait_for(closed_event.wait(), 2)
        await w_bp.wait_closed()
        assert bytes(inner_holder[-1].received) == payload
        assert events.count("eof") == 1
    finally:
        srv2b.close()
        await srv2b.wait_closed()

    # 3. Handshake timeout and >64 KiB 0x16 garbage close cleanly without invoking inner protocol.
    inner_before = len(inner_holder)
    srv3 = await make_server(timeout=0.15)
    port3 = srv3.sockets[0].getsockname()[1]
    try:
        r_idle, w_idle = await asyncio.open_connection("127.0.0.1", port3)
        assert await asyncio.wait_for(r_idle.read(16), 2) == b""
        w_idle.close()
        await w_idle.wait_closed()

        r_big, w_big = await asyncio.open_connection("127.0.0.1", port3)
        w_big.write(b"\x16" + b"\x00" * (70 * 1024))
        try:
            await w_big.drain()
        except OSError:
            pass
        assert await asyncio.wait_for(r_big.read(16), 2) == b""
        w_big.close()
        await w_big.wait_closed()
        assert len(inner_holder) == inner_before
    finally:
        srv3.close()
        await srv3.wait_closed()

    # 4. Write flow-control sync across set_protocol + fail-closed when sockname is None.
    pause_log = []

    class FlowProto(asyncio.Protocol):
        def __init__(self, tag):
            self.tag = tag

        def pause_writing(self):
            pause_log.append((self.tag, "pause"))

        def resume_writing(self):
            pause_log.append((self.tag, "resume"))

    class FakeTransport(asyncio.Transport):
        def __init__(self, sockname):
            super().__init__()
            self._sockname = sockname
            self.closed = False

        def get_extra_info(self, name, default=None):
            return self._sockname if name == "sockname" else default

        def is_closing(self):
            return self.closed

        def close(self):
            self.closed = True

    bad_transport = FakeTransport(None)
    fail_closed = DualTLSProtocol(lambda: FlowProto("never"), server_ctx, tls_port=6000)
    fail_closed.connection_made(bad_transport)
    assert bad_transport.closed is True

    proto = DualTLSProtocol(lambda: FlowProto("p1"), server_ctx)
    proto._inner = FlowProto("p1")
    proto.pause_writing()
    proto._set_inner_protocol(FlowProto("p2"))
    proto.resume_writing()
    proto.resume_writing()  # Extra resume must not fire on unpaused p2
    assert pause_log == [("p1", "pause"), ("p2", "pause"), ("p2", "resume")]


async def test_new_router_client_falls_back_against_pre_tls_router(tmp_path):
    from websockets.legacy.server import serve as ws_serve
    from pycodex_router.protocol import validate_direct_info

    # Simulate a pre-TLS (v0.7.9) router that rejects direct_info containing cert_sha256 with 1008.
    seen_registers = []

    async def legacy_router_ws(ws):
        path = ws.path
        if path == "/tunnel/control":
            reg = decode(await ws.recv())
            seen_registers.append(reg)
            if reg.get("direct") is not None and set(reg["direct"]) != {"port", "addrs"}:
                await ws.close(1008)
                return
            await ws.send(
                encode({"type": "registered", "id": device_id(reg["identity_key"]), "api_url": None})
            )
            try:
                async for _msg in ws:
                    pass
            except Exception:
                pass
        elif path == "/tunnel/peer":
            msg = decode(await ws.recv())
            if msg.get("type") == "direct_advertise":
                await ws.close(1008)
                return
            await ws.close(1000)
        else:
            await ws.close(1008)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = await ws_serve(legacy_router_ws, sock=sock)
    try:
        client = RouterClient(
            Starlette(), "Key123@127.0.0.1:{0}".format(port), "compat-node", 6007, lambda: []
        )
        await client.start()
        try:
            await eventually(lambda: client.connected)
            assert len(seen_registers) == 2
            assert "cert_sha256" in seen_registers[0]["direct"]
            assert "direct" not in seen_registers[1]
        finally:
            await client.close()
    finally:
        srv.close()
        await srv.wait_closed()


async def test_cli_require_tunnel_tls_rejects_plaintext_and_accepts_pinned(tmp_path):
    from pycodex_router.protocol import parse_tunnel_target

    router = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "pycodex_router",
        "--listen",
        "127.0.0.1:0",
        "--tunnel-listen",
        "127.0.0.1:0",
        "--require-tunnel-tls",
        "--password",
        "router-password",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        router.stdin.close()
        target = None
        while target is None:
            line = await asyncio.wait_for(router.stdout.readline(), 10)
            assert line, "router exited before printing target"
            prefix = b"  pycodex-ws --listen-to "
            if line.startswith(prefix):
                target = line[len(prefix) :].decode("ascii").strip()
        target_address, target_key, target_pin = parse_tunnel_target(target)
        assert target_pin is not None
        tunnel_port = urlsplit(target_address).port

        # Plaintext ws:// is rejected under --require-tunnel-tls.
        plain = RouterClient(
            Starlette(),
            "{0}@127.0.0.1:{1}".format(target_key, tunnel_port),
            "plain",
            0,
            lambda: [],
        )
        with pytest.raises((InvalidHandshake, ConnectionClosedError, OSError)):
            async with plain._connect(plain.control_url):
                pass

        # Pinned wss:// succeeds.
        tls_client = RouterClient(Starlette(), target, "tls", 0, lambda: [])
        async with tls_client._connect(tls_client.control_url) as ch:
            await tls_client._register(ch)
    finally:
        router.terminate()
        try:
            await asyncio.wait_for(router.wait(), 10)
        except asyncio.TimeoutError:
            router.kill()
            await router.wait()


def test_load_node_identity_key_persists_and_validates(tmp_path):
    key_path = tmp_path / "nodes" / "device.key"
    first = load_node_identity_key(key_path)
    assert re.fullmatch("[0-9a-f]{64}", first)
    if os.name == "posix":
        assert key_path.stat().st_mode & 0o777 == 0o600
    assert load_node_identity_key(key_path) == first

    bad_path = tmp_path / "nodes" / "bad.key"
    bad_path.write_text("not-a-hex-key\n", encoding="ascii")
    with pytest.raises(ValueError):
        load_node_identity_key(bad_path)

    saved_path = tmp_path / "nodes" / "saved.key"
    save_node_identity_key_if_absent(saved_path, first)
    assert load_node_identity_key(saved_path) == first
    save_node_identity_key_if_absent(saved_path, "b" * 64)
    assert load_node_identity_key(saved_path) == first


@pytest.mark.asyncio
@pytest.mark.parametrize("caller,peer_access,expected", [
    ("a" * 52, True, "a" * 52),
    ("a" * 52, False, None),
    (None, True, None),
    ("short", True, None),
    ("0" * 52, True, None),
    (123, True, None),
])
async def test_peer_caller_id_comes_only_from_the_authenticated_opening(
    caller, peer_access, expected,
):
    seen = []

    async def app(scope, receive, send):
        seen.append(scope.get("pycodex.peer_caller_id"))

    client = RouterClient(app, "key@127.0.0.1:6000", "test", 6001, list)
    opening = {
        "type": "open", "peer_access": peer_access,
        "scope": {"type": "http", "pycodex.peer_caller_id": "b" * 52},
    }
    if caller is not None:
        opening["peer_caller_id"] = caller
    await client._dispatch_opening(None, opening)
    assert seen == [expected]


async def test_peer_tunnel_relays_authorized_requests_reuses_channels_and_supports_legacy_peers(
    tmp_path,
):
    gate = create_app("router-password", aliases_path=tmp_path / "aliases.json")
    seen = []

    async def peer_proxy_endpoint(request):
        seen.append(
            {
                "trusted": trusted_peer_request(request.scope),
                "caller": request.scope.get("pycodex.peer_caller_id"),
                "auth": request.headers.get("authorization"),
                "cookie": request.headers.get("cookie"),
                "query": request.url.query,
                "body": (await request.body()).decode("utf-8"),
            }
        )
        return StreamingResponse(
            iter([b"chunk-1:", b"chunk-2"]),
            media_type="text/plain",
        )

    async def peer_profiles_endpoint(request):
        return JSONResponse(
            {
                "trusted": trusted_peer_request(request.scope),
                "profiles": ["fast"],
                "default_profile": "fast",
            }
        )

    target_app = Starlette(
        routes=[
            Route("/api/peer-proxy", peer_proxy_endpoint, methods=["POST"]),
            Route("/api/peer-profiles", peer_profiles_endpoint, methods=["GET"]),
        ]
    )
    legacy_app = Starlette(
        routes=[
            Route("/api/peer-profiles", peer_profiles_endpoint, methods=["GET"]),
        ]
    )

    key_a = load_node_identity_key(tmp_path / "a.key")
    key_b = load_node_identity_key(tmp_path / "b.key")
    key_legacy = load_node_identity_key(tmp_path / "legacy.key")

    async with serve_router(gate) as (address, target):
        caller = RouterClient(
            Starlette(),
            target,
            "caller",
            6001,
            lambda: [workspace_record("caller")],
            refresh_seconds=0.05,
            reconnect_seconds=0.02,
            identity_key=key_a,
        )
        peer = RouterClient(
            target_app,
            target,
            "peer",
            6002,
            lambda: [workspace_record("peer")],
            refresh_seconds=0.05,
            reconnect_seconds=0.02,
            identity_key=key_b,
        )
        legacy_peer = RouterClient(
            legacy_app,
            target,
            "legacy",
            6003,
            lambda: [workspace_record("legacy")],
            refresh_seconds=0.05,
            reconnect_seconds=0.02,
            identity_key=key_legacy,
        )
        # Simulate a v0.7.2 shell-owned RouterClient kept across in-process reload:
        # no standby channels, no loop/peer_url/_peer_pool attributes, and _serve
        # only populates pycodex.agent_access from opening.
        legacy_peer._standby_count = 0
        del legacy_peer.peer_url
        del legacy_peer._peer_pool

        orig_dispatch = legacy_peer._dispatch_opening

        async def v072_dispatch(channel, opening):
            no_peer_flag = dict(opening)
            no_peer_flag.pop("peer_access", None)
            # Restore pycodex.peer_access strictly from scope as v0.7.2 _serve does:
            had_scope_peer = opening["scope"].get("pycodex.peer_access") is True
            no_peer_flag["peer_access"] = had_scope_peer
            await orig_dispatch(channel, no_peer_flag)

        legacy_peer._dispatch_opening = v072_dispatch

        await caller.start()
        await peer.start()
        await legacy_peer.start()
        legacy_peer.loop = None
        try:
            await eventually(
                lambda: caller.connected
                and peer.connected
                and legacy_peer.connected
                and len(gate.state.router.nodes[peer.node_id].standby) >= 1
            )
            async with ip_browser(address) as browser:
                await login(browser)
                await verify_device(browser, caller.node_id)
                with pytest.raises(OSError, match="peer tunnel error"):
                    await peer.list_peers()
                assert await caller.list_peers() == []
                status, _headers, _body = await caller.peer_request(
                    peer.node_id, "POST", "/api/peer-proxy"
                )
                assert status == 403
                assert seen == []
                await verify_device(browser, peer.node_id)
                await verify_device(browser, legacy_peer.node_id)
                assert (
                    await browser.post(
                        "/api/nodes/{0}/alias".format(peer.node_id),
                        json={"alias": "GPU Box"},
                    )
                ).status_code == 200
                assert (
                    await browser.post(
                        "/api/nodes/order",
                        json={
                            "order": [
                                legacy_peer.node_id,
                                peer.node_id,
                                caller.node_id,
                            ]
                        },
                    )
                ).status_code == 200

            peers = await caller.list_peers()
            assert [item["id"] for item in peers] == [
                legacy_peer.node_id,
                peer.node_id,
            ]
            assert peers[1]["alias"] == "GPU Box"
            assert len(caller._peer_pool) == 1
            pooled_ws = caller._peer_pool[0]

            status, _headers, body = await caller.peer_request(
                peer.node_id,
                "POST",
                "/api/peer-proxy",
                headers=[
                    ("Authorization", "Bearer upstream-secret"),
                    ("Cookie", "session=keep-me"),
                ],
                body=b"hello-peer",
                query_string="mode=stream",
            )
            assert status == 200
            assert body == b"chunk-1:chunk-2"
            assert caller._peer_pool and caller._peer_pool[0] is pooled_ws
            assert seen == [
                {
                    "trusted": True,
                    "caller": caller.node_id,
                    "auth": "Bearer upstream-secret",
                    "cookie": "session=keep-me",
                    "query": "mode=stream",
                    "body": "hello-peer",
                }
            ]

            # Legacy v0.7.2 shell client works both inbound and outbound after reload.
            assert len(gate.state.router.nodes[legacy_peer.node_id].standby) == 0
            assert router_client_loop(legacy_peer) is asyncio.get_running_loop()
            legacy_status, _lh, legacy_body = await caller.peer_request(
                legacy_peer.node_id,
                "GET",
                "/api/peer-profiles",
            )
            assert legacy_status == 200
            assert json.loads(legacy_body.decode("utf-8"))["trusted"] is True

            legacy_peers = await peer_list_nodes(legacy_peer)
            assert [item["id"] for item in legacy_peers] == [
                peer.node_id,
                caller.node_id,
            ]
            out_status, _oh, out_body = await peer_http_request(
                legacy_peer,
                peer.node_id,
                "GET",
                "/api/peer-profiles",
            )
            assert out_status == 200
            assert json.loads(out_body.decode("utf-8"))["profiles"] == ["fast"]

            # Unregistered identity keys and non-peer paths are rejected with 1008.
            async with tunnel_connect(target, "peer") as bad_peer_ws:
                await bad_peer_ws.send(
                    encode({"type": "peers", "identity_key": secrets.token_hex(32)})
                )
                with pytest.raises(ConnectionClosedError) as closed:
                    await bad_peer_ws.recv()
                assert closed.value.rcvd.code == 1008

            async with tunnel_connect(target, "peer") as bad_path_ws:
                await bad_path_ws.send(
                    encode(
                        {
                            "type": "open",
                            "identity_key": key_a,
                            "target": peer.node_id,
                            "scope": {
                                "type": "http",
                                "method": "GET",
                                "scheme": "http",
                                "path": "/api/sessions",
                                "query_string": b"",
                                "headers": [],
                            },
                        }
                    )
                )
                with pytest.raises(ConnectionClosedError) as closed:
                    await bad_path_ws.recv()
                assert closed.value.rcvd.code == 1008
        finally:
            await caller.close()
            await peer.close()
            await legacy_peer.close()


@pytest.mark.asyncio
async def test_reload_router_rebuilds_router_client_and_exposes_node_meta(
    tmp_path, monkeypatch
):
    async def passed():
        return None

    upgraded = []

    async def fake_upgrade(req):
        upgraded.append(req)

    monkeypatch.setattr("workspace_server.owned_process.preflight_check", passed)
    monkeypatch.setattr("workspace_server.owned_process.purge_reloadable_modules", dict)
    monkeypatch.setattr("workspace_server.owned_process.upgrade_packages", fake_upgrade)

    gate = create_app("router-password")
    apps = [
        workspace_app(tmp_path / "ws1", "local-pw")[0],
        workspace_app(tmp_path / "ws2", "local-pw")[0],
        workspace_app(tmp_path / "ws3", "local-pw")[0],
        workspace_app(tmp_path / "ws4", "local-pw")[0],
        workspace_app(tmp_path / "ws5", "local-pw")[0],
    ]
    builds = iter(apps)
    built = []

    def next_build():
        app = next(builds)
        built.append(app)
        return app

    read_fd, write_fd = os.pipe()
    async with serve_router(gate) as (address, target):
        # Malformed node meta on control tunnel is rejected with 1008.
        async with tunnel_connect(target) as bad_meta_ws:
            await bad_meta_ws.send(
                encode(
                    {
                        "type": "register",
                        "version": 2,
                        "identity_key": secrets.token_hex(32),
                        "name": "bad-meta",
                        "port": 6007,
                        "workspaces": [workspace_record()],
                        "meta": {"version": "0.7.10", "unknown": 1},
                    }
                )
            )
            with pytest.raises(ConnectionClosedError) as closed:
                await bad_meta_ws.recv()
            assert closed.value.rcvd.code == 1008

        task = asyncio.get_running_loop().run_in_executor(
            None,
            run_owned_server,
            next_build,
            "127.0.0.1",
            0,
            read_fd,
            target,
        )
        try:
            await eventually(
                lambda: getattr(apps[0].state, "router_client", None) is not None
                and apps[0].state.router_client.connected
            )
            rc1 = apps[0].state.router_client
            node_id = rc1.node_id
            local_url = apps[0].state.local_api_url
            base = node_url(address, node_id)

            async with ip_browser(address) as browser, httpx.AsyncClient(
                base_url=local_url, trust_env=False
            ) as local_admin:
                await login(browser)
                await verify_device(browser, node_id)
                inv = (await browser.get("/api/workspaces")).json()
                node_entry = next(n for n in inv["nodes"] if n["id"] == node_id)
                assert node_entry["meta"]["version"]
                assert isinstance(node_entry["meta"]["started_at"], int)
                assert node_entry["meta"]["direct_tls"] is True

                # (1) Local reload synchronously swaps RouterClient.
                assert (
                    await local_admin.post("/login", json={"password": "local-pw"})
                ).status_code == 200
                local_reload = await local_admin.post(
                    "/w/shared/api/reload", json={}
                )
                assert local_reload.status_code == 200
                rc2 = apps[1].state.router_client
                assert rc2 is not rc1
                assert rc2.node_id == node_id
                await eventually(lambda: rc2.connected)

                # (2) In-band reload through Router with upgrade=True returns HTTP 200
                # cleanly without deadlocking _requests, then swaps RouterClient!
                assert (
                    await browser.post(base + "login", json={"password": "local-pw"})
                ).status_code == 200
                inband_reload = await browser.post(
                    base + "w/shared/api/reload", json={"upgrade": True}
                )
                assert inband_reload.status_code == 200
                assert inband_reload.json() == {"ok": True, "status": "reloaded"}
                assert upgraded == ["pycodex-ws"]
                await eventually(
                    lambda: getattr(apps[2].state, "router_client", None) is not None
                    and apps[2].state.router_client is not rc2
                    and apps[2].state.router_client.connected
                )
                rc3 = apps[2].state.router_client
                assert rc3.node_id == node_id
                assert (
                    await browser.post(base + "login", json={"password": "local-pw"})
                ).status_code == 200
                assert (await browser.get(base + "w/shared/api/session")).status_code == 200

                # (3) Concurrent local + in-band reload does NOT deadlock!
                assert (
                    await local_admin.post("/login", json={"password": "local-pw"})
                ).status_code == 200
                r_local, r_inband = await asyncio.wait_for(
                    asyncio.gather(
                        local_admin.post("/w/shared/api/reload", json={}),
                        browser.post(base + "w/shared/api/reload", json={}),
                        return_exceptions=True,
                    ),
                    8.0,
                )
                assert not isinstance(r_local, BaseException)
                assert r_local.status_code == 200
                await eventually(
                    lambda: getattr(built[-1].state, "router_client", None) is not None
                    and built[-1].state.router_client.connected
                )
        finally:
            os.close(write_fd)
            try:
                await asyncio.wait_for(asyncio.shield(task), 10)
            finally:
                os.close(read_fd)


@pytest.mark.asyncio
async def test_agent_api_creates_and_deletes_profile_sessions_and_reads_peer_nodes(
    tmp_path,
):
    from workspace_server import (
        WorkspaceDefinition,
        WorkspaceEntry,
        WorkspaceRegistry,
        WorkspaceSessionManager,
        create_multi_workspace_app,
    )
    from test_workspace_server import make_session

    gate = create_app("router-password")
    source, _source_reg = workspace_app(tmp_path / "source", "source-pw")

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    target_mgr = WorkspaceSessionManager(
        lambda: make_session(cwd=target_dir),
        target_dir / "state",
        profile_factories={"backup": lambda: make_session(cwd=target_dir)},
        default_profile=None,
    )
    target_reg = WorkspaceRegistry(
        [
            WorkspaceEntry(
                WorkspaceDefinition("shared", target_dir / "state", target_dir, False),
                target_mgr,
            )
        ]
    )
    target_app = create_multi_workspace_app(target_reg, "target-pw")

    async with serve_router(gate) as (address, target):
        gate.state.router.api_url = address
        attach_router(target_app, target, 6008)
        async with serve(target_app):
            async with owned_workspace(source, target) as (
                _local_addr,
                _header_path,
                local,
            ):
                agent = source.state.router_client
                peer = target_app.state.router_client
                await eventually(lambda: agent.connected and peer.connected)
                async with ip_browser(address) as admin:
                    await login(admin)
                    await verify_device(admin, agent.node_id)
                    await verify_device(admin, peer.node_id)

                inv = (await local.get("/router/api/workspaces")).json()
                peer_node = next(n for n in inv["nodes"] if n["id"] == peer.node_id)
                assert peer_node["meta"]["version"]
                assert isinstance(peer_node["meta"]["started_at"], int)
                # Default /api/workspaces omits per-workspace sessions for backward compatibility.
                assert all("sessions" not in ws for ws in inv["workspaces"])

                help_text = (await local.get("/w/shared/api/help")).text
                assert "POST B/api/sessions" in help_text
                assert "model" in help_text and "reasoning_effort" in help_text
                assert "extra_contextual_user_messages" in help_text
                assert "POST B/api/sessions/<target>/read" in help_text
                assert "include_sessions=1" in help_text
                assert "GET B/api/peer-nodes" in help_text

                # Agent can inspect peer-nodes locally and through /router.
                local_peers = await local.get("/w/shared/api/peer-nodes")
                assert local_peers.status_code == 200
                assert [p["id"] for p in local_peers.json()["peer_nodes"]] == [
                    peer.node_id
                ]

                prefix = "/router/n/{0}/w/shared".format(peer.node_id)
                catalog = (await local.get(prefix + "/api/sessions")).json()
                assert catalog["profiles"] == ["backup"]
                default_sid = catalog["sessions"][0]["id"]

                created = await local.post(
                    prefix + "/api/sessions",
                    json={
                        "profile": "backup",
                        "title": "ops-session",
                        "name": "coordinator",
                        "model": "ops-custom-model",
                        "reasoning_effort": "medium",
                        "prompt": "recover node",
                        "extra_contextual_user_messages": [
                            "  ops dynamic rule  ",
                            "second rule",
                        ],
                    },
                )
                assert created.status_code == 200, created.text
                ops_sid = created.json()["session_id"]
                assert created.json()["sessions"][-1]["profile"] == "backup"
                assert created.json()["snapshot"]["model"] == "ops-custom-model:medium"
                assert created.json()["snapshot"]["extra_contextual_user_messages"] == [
                    "ops dynamic rule",
                    "second rule",
                ]
                await eventually(
                    lambda: bool(target_mgr.get(ops_sid).snapshot()["turns"])
                    and target_mgr.get(ops_sid).snapshot()["turns"][-1]["response"]
                    == "done"
                )
                ops_session = (
                    await local.get(prefix + "/api/session", params={"session_id": ops_sid})
                ).json()
                assert ops_session["snapshot"]["model"] == "ops-custom-model:medium"
                assert ops_session["snapshot"]["extra_contextual_user_messages"] == [
                    "ops dynamic rule",
                    "second rule",
                ]
                ops_final_id = ops_session["snapshot"]["last_final_id"]
                assert ops_final_id
                assert next(
                    s for s in ops_session["sessions"] if s["id"] == ops_sid
                )["unread"] is True

                # /router/api/workspaces?include_sessions=1 exposes lightweight session summaries.
                await eventually(
                    lambda: any(
                        s["id"] == ops_sid and s["unread"] is True
                        for ws in gate.state.router.nodes[peer.node_id].workspaces
                        for s in ws.get("sessions", ())
                    )
                )
                inv_with_sessions = (
                    await local.get("/router/api/workspaces?include_sessions=1")
                ).json()
                peer_ws = next(
                    ws for ws in inv_with_sessions["workspaces"]
                    if ws["node_id"] == peer.node_id and ws["id"] == "shared"
                )
                ops_summary = next(s for s in peer_ws["sessions"] if s["id"] == ops_sid)
                assert ops_summary["title"] == "ops-session"
                assert ops_summary["profile"] == "backup"
                assert ops_summary["unread"] is True
                assert ops_summary["last_final_id"] == ops_final_id
                assert ops_summary["last_assistant"] == "done"
                assert ops_summary["turn_count"] >= 1
                assert ops_summary["last_message_at"] > 0

                # Agent token can mark a session reply read via POST .../api/sessions/{id}/read.
                marked = await local.post(
                    prefix + "/api/sessions/{0}/read".format(ops_sid),
                    json={"final_id": ops_final_id},
                )
                assert marked.status_code == 200, marked.text
                assert next(
                    s for s in marked.json()["sessions"] if s["id"] == ops_sid
                )["unread"] is False
                await eventually(
                    lambda: any(
                        s["id"] == ops_sid and s["unread"] is False
                        for ws in gate.state.router.nodes[peer.node_id].workspaces
                        for s in ws.get("sessions", ())
                    )
                )

                # Delete temporary ops session; deleting the last session returns 400.
                deleted = await local.delete(prefix + "/api/sessions/" + ops_sid)
                assert deleted.status_code == 200
                assert [s["id"] for s in deleted.json()["sessions"]] == [default_sid]
                last_del = await local.delete(prefix + "/api/sessions/" + default_sid)
                assert last_del.status_code == 400

                # Non-allowed mutations and non-POST methods on .../read remain blocked to agent token.
                assert (
                    await local.post(prefix + "/api/reload", json={})
                ).status_code in (401, 403)
                assert (
                    await local.get(
                        prefix + "/api/sessions/{0}/read".format(default_sid),
                    )
                ).status_code in (401, 403)
                assert (
                    await local.delete(
                        prefix + "/api/sessions/{0}/read".format(default_sid),
                    )
                ).status_code in (401, 403)


def test_agent_api_request_allows_session_read_post_only():
    from pycodex_router.protocol import agent_api_request

    node_id = "a" * 52
    short_id = node_id[:5]
    for prefix in (
        "",
        "/w/shared",
        "/n/" + short_id,
        "/n/" + short_id + "/w/shared",
        "/n/" + node_id,
        "/n/" + node_id + "/w/shared",
    ):
        assert agent_api_request(
            {"type": "http", "method": "POST", "path": prefix + "/api/sessions/tab-1/read"}
        ) is True
        assert agent_api_request(
            {"type": "http", "method": "POST", "path": prefix + "/api/sessions/read/read"}
        ) is True
        assert agent_api_request(
            {"type": "http", "method": "DELETE", "path": prefix + "/api/sessions/read"}
        ) is True
        assert agent_api_request(
            {"type": "http", "method": "POST", "path": prefix + "/api/sessions/read"}
        ) is False
        for blocked_method in ("GET", "DELETE", "PUT", "PATCH"):
            assert agent_api_request(
                {
                    "type": "http",
                    "method": blocked_method,
                    "path": prefix + "/api/sessions/tab-1/read",
                }
            ) is False
        assert agent_api_request(
            {"type": "http", "method": "POST", "path": prefix + "/api/sessions/tab-1/other"}
        ) is False
        assert agent_api_request(
            {"type": "http", "method": "POST", "path": prefix + "/api/sessions//read"}
        ) is False


@pytest.mark.asyncio
async def test_router_workspaces_include_sessions_truncation_validation_and_compat(tmp_path):
    from pycodex_router.server import validate_inventory
    from test_workspace_server import make_session
    from workspace_server.app import _router_inventory, _router_session_summary

    long_reply = "A" * 2000
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    mgr = WorkspaceSessionManager(
        lambda: make_session(
            model=ScriptedModelClient(
                response_factory=lambda prompt, count: ModelResponse([AssistantMessage(long_reply)])
            ),
            cwd=ws_dir,
        ),
        ws_dir / "state",
    )
    reg = WorkspaceRegistry(
        [WorkspaceEntry(WorkspaceDefinition("main", ws_dir / "state", ws_dir, False), mgr)]
    )
    app = create_multi_workspace_app(reg, "ws-pw")
    gate = create_app("router-password")

    # Default 0-arg app.state.router_inventory() stays 7-field for old v0.7.10 outer shells.
    async with serve_router(gate) as (address, target):
        attach_router(app, target, 6008)
        async with serve(app):
            assert all("sessions" not in item for item in app.state.router_inventory())
            assert all("sessions" in item for item in app.state.router_inventory(include_sessions=True))
            # Also attach a legacy device reporting 7-field inventory without `sessions`
            # and an unverified device whose sessions must never leak.
            async with device(Starlette(), target, name="legacy", workspaces=lambda: [workspace_record("legacy-ws")]) as legacy:
                async with device(Starlette(), target, name="unverified", workspaces=lambda: [workspace_record("hidden-ws")]) as unverified:
                    new_client = app.state.router_client
                    await eventually(
                        lambda: new_client.connected and legacy.connected and unverified.connected
                    )
                    sid = mgr.list_sessions()[0]["id"]
                    await mgr.get(sid).submit("say long")
                    await eventually(
                        lambda: bool(mgr.get(sid).snapshot()["turns"])
                        and mgr.get(sid).snapshot()["turns"][-1]["response"] == long_reply
                    )
                    await eventually(
                        lambda: any(
                            s["id"] == sid and s["last_assistant"].endswith("...")
                            for ws in gate.state.router.nodes[new_client.node_id].workspaces
                            for s in ws.get("sessions", ())
                        )
                    )

                    # Unauthenticated callers get 401.
                    async with ip_browser(address) as anon:
                        assert (await anon.get("/api/workspaces?include_sessions=1")).status_code == 401

                    # Router-only browser login does NOT expose per-session previews from password-protected devices.
                    async with ip_browser(address) as browser:
                        await login(browser)
                        await verify_device(browser, new_client.node_id)
                        await verify_device(browser, legacy.node_id)

                        plain = (await browser.get("/api/workspaces")).json()
                        assert all("sessions" not in ws for ws in plain["workspaces"])
                        browser_detailed = (await browser.get("/api/workspaces?include_sessions=1")).json()
                        assert all("sessions" not in ws for ws in browser_detailed["workspaces"])

                    # Trusted agent_access caller gets lightweight sessions on verified new nodes only.
                    async with ip_browser(address) as agent_http:
                        headers = {"Authorization": "Bearer " + new_client._identity_key}
                        agent_plain = (await agent_http.get("/api/workspaces", headers=headers)).json()
                        assert all("sessions" not in ws for ws in agent_plain["workspaces"])
                        detailed = (
                            await agent_http.get("/api/workspaces?include_sessions=1", headers=headers)
                        ).json()
                        assert all(ws["node_id"] != unverified.node_id for ws in detailed["workspaces"])
                        new_ws = next(ws for ws in detailed["workspaces"] if ws["node_id"] == new_client.node_id)
                        legacy_ws = next(ws for ws in detailed["workspaces"] if ws["node_id"] == legacy.node_id)
                        assert "sessions" not in legacy_ws
                        assert len(new_ws["sessions"]) == 1
                        s0 = new_ws["sessions"][0]
                        assert s0["id"] == sid
                        assert len(s0["last_assistant"]) <= 240
                        assert s0["last_assistant"].endswith("...")

    # Direct validate_inventory rejection checks for malformed sessions payloads.
    valid_session = {
        "id": "s1",
        "title": "Demo",
        "profile": None,
        "running": False,
        "unread": False,
        "last_final_id": "",
        "turn_count": 0,
        "spinner": "",
        "last_assistant": "",
        "last_notice": "",
        "last_message_at": 0,
        "last_user_at": 0,
        "context_remaining_percent": 100,
    }
    good = workspace_record()
    good["sessions"] = [valid_session]
    assert validate_inventory([good])[0]["sessions"][0]["id"] == "s1"

    bad_variants = [
        "not-a-list",
        [dict(valid_session, extra_key=1)],
        [{k: v for k, v in valid_session.items() if k != "unread"}],
        [valid_session, dict(valid_session)],  # duplicate id
        [dict(valid_session, id="bad/id")],
        [dict(valid_session, running=1)],
        [dict(valid_session, last_message_at=True)],
        [dict(valid_session, last_message_at=-1)],
        [dict(valid_session, last_message_at=10 ** 400)],
        [dict(valid_session, last_user_at=float("nan"))],
        [dict(valid_session, last_assistant="x" * 1025)],
        [dict(valid_session, title="\ud800")],
        [dict(valid_session, context_remaining_percent=101)],
        [dict(valid_session, context_remaining_percent=10 ** 400)],
    ]
    for bad_sessions in bad_variants:
        bad_ws = workspace_record()
        bad_ws["sessions"] = bad_sessions
        with pytest.raises(ValueError):
            validate_inventory([bad_ws])

    # _router_session_summary sanitizes huge ints, inf/nan/negative timestamps & lone surrogates safely.
    sanitized = _router_session_summary({
        "id": "s-\ud800-1",
        "title": "ok-\ud800",
        "profile": "prof-\ud800",
        "running": False,
        "unread": False,
        "last_final_id": "f-\ud800",
        "turn_count": -2,
        "spinner": "",
        "last_assistant": "reply",
        "last_notice": "",
        "last_message_at": 10 ** 400,
        "last_user_at": float("nan"),
        "context_remaining_percent": 10 ** 400,
    })
    assert sanitized["last_message_at"] == 0
    assert sanitized["last_user_at"] == 0
    assert sanitized["context_remaining_percent"] is None
    encoded_sanitized = encode({"type": "workspaces", "workspaces": [dict(workspace_record(), sessions=[sanitized])]})
    assert isinstance(encoded_sanitized, str)
    validate_inventory([dict(workspace_record(), sessions=[sanitized])])

    # Simulated v0.7.10 router (accepts direct+meta, omits inventory_sessions, rejects `sessions` with 1008):
    # 1) Non-empty initial inventory falls back by dropping ONLY `sessions` while keeping direct+meta.
    # 2) Empty initial inventory disables `sessions` immediately from `registered` reply so later refresh never 1008s!
    received_registers = []
    received_refreshes = []

    async def legacy_v0710_control(websocket):
        await websocket.accept()
        msg = decode(await websocket.receive_text())
        received_registers.append(msg)
        if any("sessions" in ws for ws in msg.get("workspaces", ())):
            await websocket.close(code=1008)
            return
        await websocket.send_text(
            encode({
                "type": "registered",
                "id": device_id(msg["identity_key"]),
                "api_url": None,
                "direct": True,
            })
        )
        try:
            while True:
                update = decode(await websocket.receive_text())
                received_refreshes.append(update)
                assert all("sessions" not in ws for ws in update.get("workspaces", ()))
        except WebSocketDisconnect:
            pass

    legacy_router = Starlette(routes=[WebSocketRoute("/tunnel/control", legacy_v0710_control)])
    async with serve(legacy_router) as base:
        ws_target = "key@" + base.split("://", 1)[1]
        record_with_sessions = workspace_record()
        record_with_sessions["sessions"] = [valid_session]
        client = RouterClient(
            Starlette(),
            ws_target,
            "node-fallback",
            6007,
            lambda include_sessions=False: [
                dict(record_with_sessions) if include_sessions else workspace_record()
            ],
            refresh_seconds=0.05,
        )
        await client.start()
        try:
            await eventually(lambda: client.connected)
            assert len(received_registers) == 2
            assert "sessions" in received_registers[0]["workspaces"][0]
            assert "sessions" not in received_registers[1]["workspaces"][0]
            assert "meta" in received_registers[1]
            assert client._router_supports_direct is True
        finally:
            await client.close()

        # Empty initial inventory -> later workspace added -> zero 1008 disconnects on refresh!
        received_registers.clear()
        received_refreshes.clear()
        dynamic = {"items": []}
        client2 = RouterClient(
            Starlette(),
            ws_target,
            "node-empty-first",
            6008,
            lambda include_sessions=False: [
                dict(record_with_sessions) if include_sessions else workspace_record()
                for _ in dynamic["items"]
            ],
            refresh_seconds=0.04,
        )
        await client2.start()
        try:
            await eventually(lambda: client2.connected)
            assert len(received_registers) == 1
            dynamic["items"] = [1]
            await eventually(
                lambda: any(len(u.get("workspaces", ())) == 1 for u in received_refreshes)
            )
            assert len(received_registers) == 1  # never reconnected!
        finally:
            await client2.close()

    # ReloadableApp.router_inventory stays 7-field on 0-arg calls (legacy RouterClient)
    # and exposes `sessions` when new RouterClient passes include_sessions=True;
    # older 0-arg callbacks continue to work cleanly without crashing.
    from workspace_server.owned_process import ReloadableApp

    shell = ReloadableApp(lambda: app)
    assert all("sessions" not in item for item in shell.router_inventory())
    assert all("sessions" in item for item in shell.router_inventory(include_sessions=True))
    modern_client = RouterClient(
        shell.current_app,
        "key@127.0.0.1:6000",
        "modern-shell",
        6009,
        shell.router_inventory,
    )
    assert all("sessions" in item for item in modern_client._inventory_payload())
    legacy_cb_client = RouterClient(
        app,
        "key@127.0.0.1:6000",
        "legacy-cb",
        6010,
        lambda: app.state.router_inventory(),
    )
    assert all("sessions" not in item for item in legacy_cb_client._inventory_payload())

    # _router_inventory size budget guard accounts for wire encode() (ensure_ascii=True CJK/emoji expansion)!
    class HugeCjkRegistry:
        def list_workspaces(self):
            return [
                {
                    "id": "ws-{0}".format(i),
                    "work_dir": "/tmp/ws",
                    "state_path": "/tmp/ws/state",
                    "enable_board": False,
                    "sessions": [
                        {
                            "id": "s-{0}-{1}".format(i, j),
                            "title": "中文标题" * 45,
                            "profile": "prof",
                            "running": False,
                            "unread": False,
                            "last_final_id": "f" * 64,
                            "turn_count": 3,
                            "spinner": "",
                            "last_assistant": "中" * 240,
                            "last_notice": "🚀" * 120,
                            "last_message_at": 100,
                            "last_user_at": 100,
                            "context_remaining_percent": 90,
                        }
                        for j in range(30)
                    ],
                }
                for i in range(25)
            ]

    bounded = _router_inventory(HugeCjkRegistry(), include_sessions=True)
    wire_frame = encode({"type": "workspaces", "workspaces": bounded}).encode("utf-8")
    assert len(wire_frame) <= 900 * 1024
    validate_inventory(bounded)


@pytest.mark.asyncio
async def test_short_device_ids_across_agent_api_help_and_management(tmp_path):
    from workspace_server.peer_profiles import PeerProfileProvider

    aliases_path = tmp_path / "router-aliases.json"
    verified_path = tmp_path / "router-verified.json"
    gate = create_app(
        "router-password",
        aliases_path=aliases_path,
        verified_path=verified_path,
    )
    source_cfg = tmp_path / "source_codex" / "config.toml"
    source_cfg.parent.mkdir(parents=True)
    source_cfg.write_text(
        'model = "base-src"\n[profiles.alpha]\nmodel = "alpha-src"\n',
        encoding="utf-8",
    )
    source, _source_registry = workspace_app(
        tmp_path / "source",
        "source-password",
        peer_provider=PeerProfileProvider(source_cfg),
    )
    target_app, target_registry = workspace_app(tmp_path / "target", "target-password")
    async with serve_router(gate) as (address, target):
        gate.state.router.api_url = address
        attach_router(target_app, target, 6007)
        async with serve(target_app):
            async with owned_workspace(source, target) as (_local_addr, _hdr, local):
                agent = source.state.router_client
                peer = target_app.state.router_client
                await eventually(lambda: agent.connected and peer.connected)
                short_agent = agent.node_id[:5]
                short_peer = peer.node_id[:5]
                assert agent.route_id == short_agent
                assert peer.route_id == short_peer

                # Router standard management APIs accept 5-char short IDs and persist canonical 52-char IDs.
                async with ip_browser(address) as admin:
                    await login(admin)
                    verify_a = await admin.post("/api/nodes/{0}/verify".format(short_agent))
                    assert verify_a.status_code == 200
                    assert verify_a.json() == {
                        "verified": True,
                        "url": "/n/{0}/".format(short_agent),
                    }
                    verify_p = await admin.post("/api/nodes/{0}/verify".format(short_peer))
                    assert verify_p.status_code == 200
                    assert set(json.loads(verified_path.read_text(encoding="utf-8"))) == {
                        agent.node_id,
                        peer.node_id,
                    }

                    rename_p = await admin.post(
                        "/api/nodes/{0}/alias".format(short_peer),
                        json={"alias": "Peer Box"},
                    )
                    assert rename_p.status_code == 200
                    assert rename_p.json() == {"alias": "Peer Box"}
                    saved_aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
                    assert saved_aliases[peer.node_id] == "Peer Box"
                    assert short_peer not in saved_aliases

                    reordered = await admin.post(
                        "/api/nodes/order",
                        json={"order": [short_peer, short_agent]},
                    )
                    assert reordered.status_code == 200
                    assert reordered.json() == {"order": [peer.node_id, agent.node_id]}
                    assert list(json.loads(aliases_path.read_text(encoding="utf-8"))) == [
                        peer.node_id,
                        agent.node_id,
                    ]

                    mixed_order = await admin.post(
                        "/api/nodes/order",
                        json={"order": [agent.node_id, short_peer]},
                    )
                    assert mixed_order.status_code == 200
                    assert mixed_order.json() == {"order": [agent.node_id, peer.node_id]}

                    # Duplicate canonical targets (short + full for the same device) -> 422.
                    dup_same = await admin.post(
                        "/api/nodes/order",
                        json={"order": [short_agent, agent.node_id]},
                    )
                    assert dup_same.status_code == 422
                    dup_with_missing = await admin.post(
                        "/api/nodes/order",
                        json={"order": ["zzzzz", short_agent, agent.node_id]},
                    )
                    assert dup_with_missing.status_code == 422
                    # Valid syntax but unknown/offline short ID -> 409; invalid syntax -> 422.
                    assert (
                        await admin.post(
                            "/api/nodes/order",
                            json={"order": ["zzzzz", short_agent]},
                        )
                    ).status_code == 409
                    assert (
                        await admin.post("/api/nodes/order", json={"order": ["abcd"]})
                    ).status_code == 422
                    assert (
                        await admin.post(
                            "/api/nodes/order", json={"order": [short_agent + "a"]}
                        )
                    ).status_code == 422

                # /api/help emits short device route ID and documents peer_nodes[].short_id.
                help_text = (await local.get("/w/shared/api/help")).text
                assert "device=/n/" + short_agent in help_text
                assert "device=/n/" + agent.node_id not in help_text
                assert "peer_nodes[].id/short_id/route" in help_text

                # Agent discovery returns short URLs and short_id for both nodes and workspaces.
                listing = (await local.get("/router/api/workspaces")).json()
                peer_node = next(n for n in listing["nodes"] if n["id"] == peer.node_id)
                assert peer_node["short_id"] == short_peer
                assert peer_node["url"] == "/n/{0}/".format(short_peer)
                peer_ws = next(w for w in listing["workspaces"] if w["node_id"] == peer.node_id)
                assert peer_ws["url"] == "/n/{0}/w/shared/".format(short_peer)

                # Agent API works end-to-end with the returned short URL, including double-short peer-nodes profiles.
                short_prefix = "/router" + peer_ws["url"].rstrip("/")
                sessions_resp = await local.get(short_prefix + "/api/sessions")
                assert sessions_resp.status_code == 200
                sid = sessions_resp.json()["sessions"][0]["id"]
                msg_resp = await local.post(
                    short_prefix + "/api/session/message",
                    json={"session_id": sid, "prompt": "/queue short url ping", "name": "agent"},
                )
                assert msg_resp.status_code == 200
                link = target_registry.get("shared").manager.get()
                await eventually(
                    lambda: bool(link.snapshot()["turns"])
                    and link.snapshot()["turns"][-1]["response"] == "done"
                )
                assert link.snapshot()["turns"][-1]["prompt"] == "short url ping"

                # Double-short peer profile lookup through /router works (short target node + short peer node).
                remote_peer_profiles = await local.get(
                    "{0}/api/peer-nodes/{1}/profiles".format(short_prefix, short_agent)
                )
                assert remote_peer_profiles.status_code == 200
                assert remote_peer_profiles.json() == {
                    "profiles": ["alpha"],
                    "default_profile": None,
                }

                # Full 52-char URLs remain valid alongside short URLs.
                full_prefix = "/router/n/{0}/w/shared".format(peer.node_id)
                assert (await local.get(full_prefix + "/api/sessions")).status_code == 200


@pytest.mark.asyncio
async def test_router_client_route_id_validation_and_legacy_fallback():
    """RouterClient ignores invalid or absent route_id in registered replies."""
    from pycodex_router.client import RouterClient

    responses = [
        {"type": "registered", "api_url": "https://router.example"},  # older router omits route_id
        {"type": "registered", "route_id": "../xx", "api_url": "https://router.example"},  # traversal
        {"type": "registered", "route_id": "zzzzz", "api_url": "https://router.example"},  # wrong prefix
        {"type": "registered", "route_id": "short", "api_url": "https://router.example"},  # mismatch
    ]
    call_idx = {"i": 0}

    async def fake_control(websocket):
        await websocket.accept()
        reg = decode(await websocket.receive_text())
        idx = call_idx["i"]
        call_idx["i"] += 1
        reply = dict(responses[idx])
        reply["id"] = device_id(reg["identity_key"])
        await websocket.send_text(encode(reply))
        await asyncio.sleep(0.2)
        await websocket.close()

    fake_router = Starlette(routes=[WebSocketRoute("/tunnel/control", fake_control)])
    async with serve(fake_router) as fake_addr:
        target = "testkey@" + urlsplit(fake_addr).netloc
        for idx in range(len(responses)):
            client = RouterClient(
                Starlette(), target, "node", 6010 + idx, lambda: [], refresh_seconds=10.0
            )
            client._standby_count = 0
            await client.start()
            try:
                await eventually(lambda: client.connected)
                assert client.route_id == client.node_id
            finally:
                await client.close()
                assert client.route_id == client.node_id


@pytest.mark.asyncio
async def test_legacy_client_route_update_safety_and_rename_race(monkeypatch):
    """Verify:
    1) GET /api/workspaces with Agent Bearer auth uniformly returns 5-char short URLs
       (with no special capability header required);
    2) Legacy connected clients without route_updates do not receive route_id control frames
       when a colliding peer joins;
    3) rename_device reads the request body before resolving a 5-char short ID, so a prefix
       collision appearing mid-body is rejected with 404 instead of mutating an ambiguous node.
    """
    import pycodex_router.server as router_server

    gate = create_app("router-password")
    legacy_key = secrets.token_hex(32)
    legacy_id = device_id(legacy_key)
    short_legacy = legacy_id[:5]
    async with serve_router(gate) as (address, target):
        async with tunnel_connect(target) as legacy_control:
            await legacy_control.send(
                encode(
                    {
                        "type": "register",
                        "version": 2,
                        "identity_key": legacy_key,
                        "name": "legacy-client",
                        "port": 6007,
                        "workspaces": [workspace_record()],
                    }
                )
            )
            reg_reply = decode(await legacy_control.recv())
            assert reg_reply["type"] == "registered"
            assert reg_reply["route_id"] == short_legacy
            assert gate.state.router.nodes[legacy_id].route_updates is False

            async with ip_browser(address) as browser:
                await login(browser)
                await verify_device(browser, legacy_id)

                # Agent API uniformly returns 5-char short URLs without extra headers.
                agent_listing = (
                    await browser.get(
                        "/api/workspaces",
                        headers={"Authorization": "Bearer " + legacy_key},
                    )
                ).json()
                assert agent_listing["nodes"][0]["short_id"] == short_legacy
                assert agent_listing["nodes"][0]["url"] == "/n/{0}/".format(short_legacy)
                assert (
                    agent_listing["workspaces"][0]["url"]
                    == "/n/{0}/w/shared/".format(short_legacy)
                )

                # Rename race: a colliding alias appears while json_object_body awaits the body.
                colliding_id = short_legacy + ("z" * 47)
                if colliding_id == legacy_id:
                    colliding_id = short_legacy + ("y" * 47)
                orig_json_body = router_server.json_object_body

                async def colliding_json_body(request, *args, **kwargs):
                    data = await orig_json_body(request, *args, **kwargs)
                    gate.state.router.aliases[colliding_id] = "Joined Mid Body"
                    return data

                monkeypatch.setattr(router_server, "json_object_body", colliding_json_body)
                race_resp = await browser.post(
                    "/api/nodes/{0}/alias".format(short_legacy),
                    json={"alias": "Should Fail"},
                )
                assert race_resp.status_code == 404
                assert gate.state.router.aliases[legacy_id] == ""
                monkeypatch.setattr(router_server, "json_object_body", orig_json_body)

                # Legacy client without route_updates must NOT receive any route_id frame
                # when a colliding device registers online.
                gate.state.router.aliases.pop(colliding_id, None)
                monkeypatch.setattr(
                    router_server,
                    "device_id",
                    lambda key: short_legacy + device_id(key)[5:],
                )
                peer_key = secrets.token_hex(32)
                async with tunnel_connect(target) as peer_control:
                    await peer_control.send(
                        encode(
                            {
                                "type": "register",
                                "version": 2,
                                "identity_key": peer_key,
                                "name": "colliding-peer",
                                "port": 6008,
                                "workspaces": [],
                            }
                        )
                    )
                    peer_reply = decode(await peer_control.recv())
                    assert peer_reply["type"] == "registered"
                    assert len(peer_reply["route_id"]) == 52
                    with pytest.raises(asyncio.TimeoutError):
                        await asyncio.wait_for(legacy_control.recv(), 0.2)


@pytest.mark.asyncio
async def test_colliding_registration_sends_registered_before_connect_and_closes_stalled_peer(
    monkeypatch,
):
    """Verify:
    1) A newly registering colliding node always receives `registered` before any `connect`
       frame even while notifying an older colliding peer is delayed;
    2) If sending a `route_id` update to an online colliding peer times out, the router closes
       that peer's control socket (1012) so the peer resets and reconnects with the 52-char route_id.
    """
    import pycodex_router.server as router_server

    def colliding_id(key):
        return "a" * 5 + device_id(key)[5:]

    monkeypatch.setattr("pycodex_router.client.device_id", colliding_id)
    monkeypatch.setattr("pycodex_router.server.device_id", colliding_id)
    monkeypatch.setattr(router_server, "_ROUTE_UPDATE_TIMEOUT", 0.2)

    gate = create_app("router-password")
    first_app = Starlette(routes=[Route("/", lambda request: Response("first"))])
    second_app = Starlette(routes=[Route("/", lambda request: Response("second"))])
    async with serve_router(gate) as (address, target):
        async with ip_browser(address) as browser:
            await login(browser)
            async with device(first_app, target) as first:
                assert first.route_id == "a" * 5
                # Pre-verify second's identity so requests can be routed immediately on registration.
                second_key = secrets.token_hex(32)
                second_id = colliding_id(second_key)
                gate.state.router.verified_ids.add(second_id)

                # Stall first's control websocket on route_id write past _ROUTE_UPDATE_TIMEOUT.
                first_server_ws = gate.state.router.nodes[first.node_id].websocket
                orig_send_text = first_server_ws.send_text
                stalled = asyncio.Event()

                async def slow_send_text(text):
                    if '"route_id"' in text:
                        stalled.set()
                        await asyncio.sleep(1.0)
                    return await orig_send_text(text)

                first_server_ws.send_text = slow_send_text

                # Register second while firing a browser request as soon as second appears in nodes.
                second_client = RouterClient(
                    second_app,
                    target,
                    "second",
                    6008,
                    lambda: [workspace_record()],
                    refresh_seconds=0.5,
                    reconnect_seconds=0.05,
                    identity_key=second_key,
                )
                first.reconnect_seconds = 0.05
                await second_client.start()
                try:
                    await eventually(lambda: second_id in gate.state.router.nodes)
                    # Fire request immediately while server is still stalled notifying `first`!
                    resp = await browser.get(node_url(address, second_id))
                    assert resp.status_code == 200
                    assert resp.text == "second"
                    await eventually(lambda: second_client.connected)
                    assert second_client.route_id == second_id
                    assert stalled.is_set()
                    # `first` had its stalled control socket closed (1012) and reconnected with 52-char route_id!
                    await eventually(
                        lambda: first.connected
                        and first.route_id == first.node_id
                        and gate.state.router.nodes.get(first.node_id) is not None
                        and gate.state.router.nodes[first.node_id].websocket is not first_server_ws
                    )
                finally:
                    await second_client.close()

                # Once `first` already has its 52-char route_id, reconnecting the known colliding
                # `second` must NOT re-send `route_id` or close `first` even if `first.send_lock` is busy!
                await eventually(lambda: second_id not in gate.state.router.nodes)
                first_node_after = gate.state.router.nodes[first.node_id]
                first_ws_after = first_node_after.websocket
                second_reconnect = RouterClient(
                    second_app,
                    target,
                    "second",
                    6008,
                    lambda: [workspace_record()],
                    refresh_seconds=0.5,
                    reconnect_seconds=0.05,
                    identity_key=second_key,
                )
                async with first_node_after.send_lock:
                    await second_reconnect.start()
                    try:
                        await eventually(lambda: second_reconnect.connected)
                        # Even a queued duplicate _notify_route_update timing out on send_lock
                        # must NOT close `first` once announced_route_id is already up to date.
                        await gate.state.router._notify_route_update(first_node_after)
                        await asyncio.sleep(0.15)
                        assert first.connected
                        assert gate.state.router.nodes[first.node_id].websocket is first_ws_after
                        assert first.route_id == first.node_id
                    finally:
                        await second_reconnect.close()
