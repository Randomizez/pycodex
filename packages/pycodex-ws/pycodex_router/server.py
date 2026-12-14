import argparse
import asyncio
import json
import math
import os
import re
import secrets
import sys
import tempfile
import time
from collections import deque
from contextlib import asynccontextmanager
from getpass import getpass
from pathlib import Path
from uuid import uuid4

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.websockets import WebSocketDisconnect, WebSocketState
from pycodex.portable.protocol import base58_encode
from pycodex.utils.session_persist import resolve_codex_home
from pycodex_ws.server_support import (
    auth_cookie_matches,
    install_auth,
    json_object_body,
    parse_listen,
)
from pycodex_ws.workspace_config import normalize_workspace_id

from .audit import RouterAudit
from .browser import BrowserAccess, request_origin, require_login
from .protocol import (
    NODE_ROUTE_ID_RE,
    decode,
    device_id,
    direct_ticket_ack,
    encode,
    external_call_request,
    is_loopback_host,
    issue_direct_ticket,
    normalize_direct_ip,
    normalize_router_api_url,
    peer_profile_request,
    request_scope,
    response_headers,
    send_event,
    trusted_agent_request,
    validate_direct_info,
    validate_node_meta,
)
from .tls import (
    dual_tls_http_protocol,
    load_or_create_cert_files,
    normalize_cert_sha256,
)


class TunnelUnavailable(Exception):
    status_code = 503
    websocket_code = 1013


class DeviceNotVerified(TunnelUnavailable):
    status_code = 403
    websocket_code = 1008


def load_registration_key(path):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
    except FileExistsError:
        value = path.read_bytes().strip()
    else:
        value = base58_encode(os.urandom(16)).encode("ascii")
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value + b"\n")
    if not re.fullmatch(b"[1-9A-HJ-NP-Za-km-z]{1,22}", value):
        raise ValueError("invalid router registration key file")
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise ValueError("router registration key file must have owner-only permissions")
    return value.decode("ascii")


def normalize_alias(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 128
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError("Device alias must be a single line of 1 to 128 characters.")
    value.encode("utf-8")
    return value.strip()


def save_router_json(path, value):
    if path is None:
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n",
        dir=str(path.parent), prefix=path.name + ".", delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(str(temporary_path), str(path))
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


class Node:
    def __init__(
        self,
        websocket,
        node_id,
        name,
        workspaces,
        identity_key,
        direct=None,
        meta=None,
        route_updates=False,
    ):
        self.websocket = websocket
        self.id = node_id
        self.identity_key = identity_key
        self.name = name
        self.workspaces = workspaces
        self.direct = direct
        self.meta = meta
        self.route_updates = bool(route_updates)
        self.announced_route_id = None
        self.streams = {}
        self.standby = deque()
        self.send_lock = asyncio.Lock()


class Stream:
    def __init__(self, node_id):
        self.node_id = node_id
        self.ready = asyncio.get_running_loop().create_future()
        self.done = asyncio.Event()
        self.websocket = None


async def close_websocket(websocket, code=1000):
    if websocket.application_state == WebSocketState.CONNECTED:
        try:
            await websocket.close(code=code)
        except (WebSocketDisconnect, OSError, RuntimeError):
            pass


async def control_message(websocket):
    payload = await websocket.receive_text()
    if not isinstance(payload, str) or len(payload.encode("utf-8")) > 1024 * 1024:
        raise ValueError("router control messages must not exceed 1 MiB")
    return decode(payload)


_INVENTORY_SESSION_REQUIRED = frozenset(
    {
        "id",
        "title",
        "running",
        "unread",
        "last_final_id",
        "turn_count",
        "spinner",
        "last_assistant",
        "last_notice",
        "last_message_at",
        "last_user_at",
    }
)
_INVENTORY_SESSION_OPTIONAL = frozenset({"profile", "context_remaining_percent"})
_INVENTORY_SESSION_ALLOWED = _INVENTORY_SESSION_REQUIRED | _INVENTORY_SESSION_OPTIONAL


_INVENTORY_MAX_TIMESTAMP = 10 ** 12
_ROUTE_UPDATE_TIMEOUT = 2.0


def _is_valid_inventory_number(value, max_value):
    if type(value) is int:
        return 0 <= value <= max_value
    if type(value) is float:
        return math.isfinite(value) and 0 <= value <= max_value
    return False


def _validate_inventory_sessions(sessions):
    if not isinstance(sessions, list) or len(sessions) > 256:
        raise ValueError("workspace sessions must be a list of at most 256 entries")
    seen_ids = set()
    for session in sessions:
        if not isinstance(session, dict):
            raise ValueError("invalid workspace session entry")
        keys = set(session)
        if not (_INVENTORY_SESSION_REQUIRED <= keys <= _INVENTORY_SESSION_ALLOWED):
            raise ValueError("invalid workspace session fields")
        session_id = session["id"]
        if (
            not isinstance(session_id, str)
            or not 0 < len(session_id) <= 128
            or "/" in session_id
            or any(ord(ch) < 32 for ch in session_id)
            or session_id in seen_ids
        ):
            raise ValueError("invalid or duplicate workspace session id")
        session_id.encode("utf-8")
        seen_ids.add(session_id)
        for field, max_len in (
            ("title", 512),
            ("last_final_id", 128),
            ("spinner", 512),
            ("last_assistant", 1024),
            ("last_notice", 1024),
        ):
            value = session[field]
            if not isinstance(value, str) or len(value) > max_len:
                raise ValueError("invalid workspace session text field")
            value.encode("utf-8")
        if (
            type(session["running"]) is not bool
            or type(session["unread"]) is not bool
            or type(session["turn_count"]) is not int
            or not 0 <= session["turn_count"] <= 1000000
        ):
            raise ValueError("invalid workspace session values")
        for ts_field in ("last_message_at", "last_user_at"):
            ts = session[ts_field]
            if not _is_valid_inventory_number(ts, _INVENTORY_MAX_TIMESTAMP):
                raise ValueError("invalid workspace session timestamp")
        if "profile" in session and session["profile"] is not None:
            profile = session["profile"]
            if not isinstance(profile, str) or len(profile) > 256:
                raise ValueError("invalid workspace session profile")
            profile.encode("utf-8")
        if (
            "context_remaining_percent" in session
            and session["context_remaining_percent"] is not None
        ):
            pct = session["context_remaining_percent"]
            if not _is_valid_inventory_number(pct, 100):
                raise ValueError("invalid workspace session context_remaining_percent")


def validate_inventory(workspaces):
    if not isinstance(workspaces, list) or len(workspaces) > 256:
        raise ValueError("workspace inventory must be a list of at most 256 entries")
    fields = {
        "id",
        "work_dir",
        "state_path",
        "enable_board",
        "session_count",
        "running",
        "unread",
    }
    allowed = fields | {"sessions"}
    seen = set()
    for workspace in workspaces:
        if not isinstance(workspace, dict) or not (fields <= set(workspace) <= allowed):
            raise ValueError("invalid workspace inventory fields")
        workspace_id = workspace["id"]
        if (
            not isinstance(workspace_id, str)
            or not workspace_id
            or len(workspace_id) > 128
            or normalize_workspace_id(workspace_id) != workspace_id
            or workspace_id in seen
        ):
            raise ValueError("invalid or duplicate workspace id")
        for field in ("work_dir", "state_path"):
            value = workspace[field]
            if not isinstance(value, str) or not value or len(value) > 8192:
                raise ValueError("invalid workspace path")
            value.encode("utf-8")
        if (
            type(workspace["enable_board"]) is not bool
            or type(workspace["running"]) is not bool
            or type(workspace["unread"]) is not bool
            or type(workspace["session_count"]) is not int
            or not 0 <= workspace["session_count"] <= 1000000
        ):
            raise ValueError("invalid workspace inventory values")
        if "sessions" in workspace:
            _validate_inventory_sessions(workspace["sessions"])
        seen.add(workspace_id)
    return workspaces


async def _run_relay_pair(first, second):
    tasks = [asyncio.create_task(first), asyncio.create_task(second)]
    try:
        done, _pending = await asyncio.wait(
            tasks, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class Router:
    def __init__(
        self,
        connect_timeout=10,
        max_connections=64,
        registration_key=None,
        aliases_path=None,
        api_url=None,
        api_port=None,
        verified_path=None,
        device_port=None,
        tunnel_cert_sha256=None,
    ):
        self.api_url = normalize_router_api_url(api_url) if api_url is not None else None
        self.api_port = api_port
        self.device_port = device_port
        self.tunnel_cert_sha256 = (
            normalize_cert_sha256(tunnel_cert_sha256)
            if tunnel_cert_sha256 is not None
            else None
        )
        self.registration_key = (
            base58_encode(os.urandom(16))
            if registration_key is None
            else registration_key
        )
        if not isinstance(self.registration_key, str) or not re.fullmatch(
            "[1-9A-HJ-NP-Za-km-z]{1,22}", self.registration_key
        ):
            raise ValueError("invalid router registration key")
        self.connect_timeout = connect_timeout
        self.max_connections = max_connections
        self.audit = RouterAudit()
        self.nodes = {}
        self.streams = {}
        self.browser_token = ""
        self.management_token = secrets.token_urlsafe(32)
        self.blocked_ips = set()
        self.aliases_path = Path(aliases_path) if aliases_path is not None else None
        self.aliases = {}
        if self.aliases_path is not None and self.aliases_path.exists():
            aliases = json.loads(self.aliases_path.read_text(encoding="utf-8"))
            if not isinstance(aliases, dict) or any(
                not re.fullmatch("[a-z2-7]{16}(?:[a-z2-7]{36})?", node_id)
                or not isinstance(alias, str)
                or (alias and normalize_alias(alias) != alias)
                for node_id, alias in aliases.items()
            ):
                raise ValueError("invalid router aliases file")
            self.aliases = aliases
        self.verified_path = Path(verified_path) if verified_path is not None else None
        self.verified_ids = set()
        if self.verified_path is not None and self.verified_path.exists():
            ids = json.loads(self.verified_path.read_text(encoding="utf-8"))
            if not isinstance(ids, list) or any(
                not isinstance(node_id, str) or not re.fullmatch("[a-z2-7]{52}", node_id)
                for node_id in ids
            ):
                raise ValueError("invalid router verified devices file")
            self.verified_ids = set(ids)

    def _save_aliases(self, aliases):
        save_router_json(self.aliases_path, aliases)
        self.aliases = aliases

    def require_management(self, request):
        if not request.scope.get("pycodex.router_management"):
            raise HTTPException(401, "Router management authentication required.")

    async def verify_device(self, request):
        self.require_management(request)
        node = self.node_for_route(request.path_params["node_id"])
        if node is None:
            raise HTTPException(404, "Device is not connected.")
        if node.id not in self.verified_ids:
            verified = self.verified_ids | {node.id}
            save_router_json(self.verified_path, sorted(verified))
            self.verified_ids = verified
            self.audit.record(request, "device_verify", "accepted", node_id=node.id)
        return JSONResponse({"verified": True, "url": self.node_url(request, node)})

    async def reorder_devices(self, request):
        self.require_management(request)
        payload = await json_object_body(request, max_bytes=64 * 1024)
        order = payload.get("order")
        if (
            not isinstance(order, list)
            or any(
                not isinstance(node_id, str)
                or not NODE_ROUTE_ID_RE.fullmatch(node_id)
                for node_id in order
            )
            or len(set(order)) != len(order)
        ):
            raise HTTPException(422, "Device order must be a list of unique device IDs.")
        resolved = []
        seen = set()
        missing = False
        for raw_id in order:
            node = self.node_for_route(raw_id)
            if node is None:
                missing = True
                continue
            if node.id in seen:
                raise HTTPException(
                    422, "Device order must be a list of unique device IDs."
                )
            seen.add(node.id)
            resolved.append(node.id)
        if missing or seen != set(self.nodes):
            raise HTTPException(409, "Connected devices changed. Refresh and try again.")
        online_order = iter(resolved)
        saved_order = [
            next(online_order) if node_id in self.nodes else node_id
            for node_id in self.aliases
        ]
        self._save_aliases({node_id: self.aliases[node_id] for node_id in saved_order})
        return JSONResponse({"order": resolved})

    async def rename_device(self, request):
        self.require_management(request)
        payload = await json_object_body(request)
        try:
            alias = normalize_alias(payload.get("alias"))
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        node = self.node_for_route(request.path_params["node_id"])
        if node is None:
            raise HTTPException(404, "Device is not connected.")
        aliases = dict(self.aliases)
        aliases[node.id] = alias
        self._save_aliases(aliases)
        return JSONResponse({"alias": alias})

    async def reject_tunnel(self, websocket, channel, reason, node_id=None):
        self.audit.record(websocket, "tunnel", "denied", channel=channel, reason=reason, node_id=node_id)
        if websocket.application_state == WebSocketState.CONNECTING:
            await websocket.close(code=1008)
        else:
            await close_websocket(websocket, 1008)

    async def accept_tunnel(self, websocket, channel):
        authorization = websocket.headers.get("authorization", "").encode("utf-8")
        expected = ("Bearer " + self.registration_key).encode("ascii")
        if websocket.headers.get("origin"):
            await self.reject_tunnel(websocket, channel, "browser_origin")
            return False
        if not secrets.compare_digest(authorization, expected):
            await self.reject_tunnel(websocket, channel, "invalid_registration_key")
            return False
        await websocket.accept()
        return True

    def authenticate_agent(self, connection):
        if "origin" in connection.headers or "sec-fetch-site" in connection.headers:
            return None, "browser_headers"
        authorization = connection.headers.get("authorization", "")
        if not authorization.startswith("Bearer "):
            return None, "invalid_authorization"
        if connection.scope["scheme"] != "https" and not is_loopback_host(connection.client.host):
            return None, "insecure_transport"
        node = self.registered_device(authorization[7:])
        if node is None:
            return None, "invalid_identity"
        if node.id not in self.verified_ids:
            return node, "unverified_device"
        return node, None

    def registered_device(self, identity_key):
        try:
            node_id = device_id(identity_key)
        except ValueError:
            return None
        node = self.nodes.get(node_id)
        if node is None:
            return None
        return node if secrets.compare_digest(identity_key, node.identity_key) else None

    def verified_device(self, identity_key):
        node = self.registered_device(identity_key)
        if node is None or node.id not in self.verified_ids:
            return None
        return node

    async def control(self, websocket):
        if not await self.accept_tunnel(websocket, "control"):
            return
        node = None
        close_code = None
        try:
            message = await asyncio.wait_for(control_message(websocket), 10)
            node_id = device_id(message["identity_key"])
            if (
                message.get("type") != "register"
                or message.get("version") != 2
                or "id" in message
                or not isinstance(message["name"], str)
                or not message["name"]
                or len(message["name"]) > 256
                or any(ord(char) < 32 for char in message["name"])
                or type(message["port"]) is not int
                or not 0 <= message["port"] <= 65535
            ):
                raise ValueError("invalid router registration")
            message["name"].encode("utf-8")
            name = "{0}/{1}:{2}".format(
                message["name"], websocket.client.host, message["port"]
            )
            if node_id in self.nodes:
                await websocket.send_text(encode({"type": "rejected"}))
                await self.reject_tunnel(websocket, "control", "duplicate_device", node_id)
                return
            direct_info = (
                validate_direct_info(message["direct"])
                if message.get("direct") is not None
                else None
            )
            meta_info = (
                validate_node_meta(message["meta"])
                if message.get("meta") is not None
                else None
            )
            node = Node(
                websocket,
                node_id,
                name,
                validate_inventory(message["workspaces"]),
                message["identity_key"],
                direct=direct_info,
                meta=meta_info,
                route_updates=message.get("route_updates") is True,
            )
            known = node_id in self.aliases
            if not known:
                aliases = dict(self.aliases)
                short_id = node_id[:16]
                if short_id in aliases:
                    # Recover names/order saved by the earlier short-identity version.
                    aliases = {
                        node_id if key == short_id else key: alias
                        for key, alias in aliases.items()
                    }
                else:
                    aliases[node_id] = ""
                self._save_aliases(aliases)
            colliding = [
                other
                for other_id, other in tuple(self.nodes.items())
                if other_id != node_id
                and other_id[:5] == node_id[:5]
                and other.route_updates
                and other.announced_route_id != self.route_id(other_id)
            ]
            api_url = self.api_url
            api_cert_sha256 = None
            if api_url is None and self.api_port is not None:
                host = websocket.url.hostname
                scheme = "https"
                if self.tunnel_cert_sha256 is None and is_loopback_host(host):
                    scheme = "http"
                if ":" in host:
                    host = "[" + host + "]"
                api_url = normalize_router_api_url(
                    "{0}://{1}:{2}".format(scheme, host, self.api_port)
                )
                api_cert_sha256 = self.tunnel_cert_sha256
            try:
                async with node.send_lock:
                    route_id = self.route_id(node_id)
                    node.announced_route_id = route_id
                    self.nodes[node_id] = node
                    self.audit.record(
                        websocket, "device_connect", "accepted", node_id=node_id,
                        known_device=known, verified=node_id in self.verified_ids,
                    )
                    await websocket.send_text(encode({
                        "type": "registered",
                        "id": node_id,
                        "route_id": route_id,
                        "api_url": api_url,
                        "api_cert_sha256": api_cert_sha256,
                        "direct": True,
                        "inventory_sessions": True,
                    }))
            finally:
                for other in colliding:
                    await self._notify_route_update(other)
            while True:
                message = await control_message(websocket)
                if message.get("type") != "workspaces":
                    raise ValueError("unknown router control message")
                node.workspaces = validate_inventory(message["workspaces"])
        except WebSocketDisconnect as exc:
            close_code = exc.code
        except (ValueError, KeyError, TypeError, asyncio.TimeoutError) as exc:
            close_code = 1008
            reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else "invalid_message"
            await self.reject_tunnel(websocket, "control", reason, node.id if node else None)
        finally:
            if node is not None:
                if self.nodes.pop(node.id, None) is node:
                    self.audit.record(
                        websocket, "device_disconnect", "closed", node_id=node.id, close_code=close_code
                    )
                while node.standby:
                    standby = node.standby.popleft()
                    if standby.websocket is not None:
                        await close_websocket(standby.websocket, 1012)
                    standby.done.set()
                for stream in tuple(node.streams.values()):
                    if not stream.ready.done():
                        stream.ready.set_result(None)
                    if stream.websocket is not None:
                        await close_websocket(stream.websocket, 1012)
                    stream.done.set()

    async def data(self, websocket):
        if not await self.accept_tunnel(websocket, "data"):
            return
        stream = None
        try:
            message = await asyncio.wait_for(control_message(websocket), 10)
            if message.get("type") == "standby":
                node_id = device_id(message["identity_key"])
                node = self.nodes.get(node_id)
                if node is None or not secrets.compare_digest(message["identity_key"], node.identity_key):
                    await self.reject_tunnel(websocket, "data", "invalid_identity")
                    return
                if len(node.standby) >= 8:
                    await self.reject_tunnel(websocket, "data", "standby_limit", node.id)
                    return
                stream = Stream(node.id)
                stream.websocket = websocket
                stream.ready.set_result(websocket)
                node.standby.append(stream)
                try:
                    await stream.done.wait()
                finally:
                    try:
                        node.standby.remove(stream)
                    except ValueError:
                        pass
                return
            stream = self.streams.get(message["stream_id"])
            node = self.nodes.get(stream.node_id) if stream is not None else None
            if stream is None or node is None or stream.ready.done():
                await self.reject_tunnel(websocket, "data", "stream_unavailable")
                return
            if not secrets.compare_digest(message["identity_key"], node.identity_key):
                await self.reject_tunnel(websocket, "data", "invalid_identity")
                return
            stream.websocket = websocket
            stream.ready.set_result(websocket)
            await stream.done.wait()
        except WebSocketDisconnect:
            pass
        except (ValueError, KeyError, TypeError, asyncio.TimeoutError) as exc:
            reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else "invalid_message"
            await self.reject_tunnel(websocket, "data", reason)
        finally:
            await close_websocket(websocket)

    async def _notify_route_update(self, other):
        async def _send():
            async with other.send_lock:
                if self.nodes.get(other.id) is not other:
                    return
                route_id = self.route_id(other.id)
                if other.announced_route_id == route_id:
                    return
                await other.websocket.send_text(
                    encode(
                        {
                            "type": "route_id",
                            "route_id": route_id,
                        }
                    )
                )
                other.announced_route_id = route_id

        try:
            await asyncio.wait_for(_send(), _ROUTE_UPDATE_TIMEOUT)
        except (WebSocketDisconnect, OSError, RuntimeError, asyncio.TimeoutError):
            if (
                self.nodes.get(other.id) is other
                and other.announced_route_id != self.route_id(other.id)
            ):
                await close_websocket(other.websocket, 1012)

    def route_id(self, node_id):
        short_id = node_id[:5]
        matches = [saved for saved in self.aliases if saved[:5] == short_id]
        return short_id if matches == [node_id] else node_id

    def node_for_route(self, route_id):
        if not isinstance(route_id, str):
            return None
        if len(route_id) != 5:
            return self.nodes.get(route_id)
        # Include offline identities so a saved short link cannot target a peer.
        matches = [node_id for node_id in self.aliases if node_id[:5] == route_id]
        return self.nodes.get(matches[0]) if len(matches) == 1 else None

    def node_url(self, request, node):
        return request.scope.get("root_path", "") + "/n/" + self.route_id(node.id) + "/"

    def relay_node(self, node_id):
        node = self.node_for_route(node_id)
        if node is None:
            raise TunnelUnavailable("Workspace device is offline.")
        if node.id not in self.verified_ids:
            raise DeviceNotVerified("Verify this device in the router directory to access it.")
        if len(node.streams) >= self.max_connections:
            raise TunnelUnavailable("Workspace device has too many open requests.")
        return node

    @asynccontextmanager
    async def connection(self, node_id):
        node = self.relay_node(node_id)
        stream_id = uuid4().hex
        stream = Stream(node.id)
        node.streams[stream_id] = stream
        self.streams[stream_id] = stream
        try:
            async with node.send_lock:
                await node.websocket.send_text(
                    encode(
                        {
                            "type": "connect",
                            "stream_id": stream_id,
                        }
                    )
                )
            websocket = await asyncio.wait_for(stream.ready, self.connect_timeout)
            if websocket is None:
                raise TunnelUnavailable("Workspace device disconnected.")
            yield websocket
        except (WebSocketDisconnect, OSError, asyncio.TimeoutError) as exc:
            raise TunnelUnavailable(
                "Connection lost. Check the session before retrying a message."
            ) from exc
        finally:
            self.streams.pop(stream_id, None)
            node.streams.pop(stream_id, None)
            stream.done.set()

    @asynccontextmanager
    async def peer_connection(self, node_id, opening):
        node = self.relay_node(node_id)
        encoded_opening = encode(opening)
        while node.standby:
            standby = node.standby.popleft()
            ws = standby.websocket
            if ws is None or ws.application_state != WebSocketState.CONNECTED:
                standby.done.set()
                continue
            try:
                await ws.send_text(encoded_opening)
            except (WebSocketDisconnect, OSError, RuntimeError):
                standby.done.set()
                continue
            stream_id = uuid4().hex
            node.streams[stream_id] = standby
            self.streams[stream_id] = standby
            try:
                yield ws
            finally:
                self.streams.pop(stream_id, None)
                node.streams.pop(stream_id, None)
                standby.done.set()
            return
        async with self.connection(node_id) as target_ws:
            await target_ws.send_text(encoded_opening)
            yield target_ws

    async def proxy(self, scope, receive, send):
        connection = HTTPConnection(scope)
        blocked = connection.client.host in self.blocked_ips
        agent_access = trusted_agent_request(scope)
        if blocked or not (
            agent_access
            or external_call_request(scope)
            or auth_cookie_matches(
                self.browser_token, connection.cookies.get("pycodex_router_auth")
            )
        ):
            await require_login(scope, receive, send)
            return
        started = False

        async def requests(websocket):
            while True:
                message = await receive()
                await send_event(websocket.send_text, message)
                if message["type"] in {"http.disconnect", "websocket.disconnect"}:
                    return

        async def responses(websocket):
            nonlocal started
            allowed = (
                {"http.response.start", "http.response.body"}
                if scope["type"] == "http"
                else {"websocket.accept", "websocket.send", "websocket.close"}
            )
            while True:
                message = decode(await websocket.receive_text())
                if message.get("type") not in allowed:
                    raise ValueError("invalid router response event")
                if "headers" in message:
                    message["headers"] = response_headers(
                        message["headers"],
                        scope.get("root_path", ""),
                        scope["scheme"] in {"https", "wss"},
                    )
                await send(message)
                started = True
                if (
                    message["type"] == "websocket.close"
                    or message["type"] == "http.response.body"
                    and not message.get("more_body", False)
                ):
                    return

        try:
            async with self.connection(scope["path_params"]["node_id"]) as websocket:
                await websocket.send_text(
                    encode(
                        {
                            "type": "open",
                            "scope": request_scope(scope),
                            "agent_access": agent_access,
                        }
                    )
                )
                await _run_relay_pair(requests(websocket), responses(websocket))
        except TunnelUnavailable as exc:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": exc.websocket_code})
            elif not started:
                await JSONResponse({"error": str(exc)}, status_code=exc.status_code)(
                    scope, receive, send
                )
            else:
                # Closing an incomplete HTTP response must stay visible to the caller.
                raise

    async def workspaces(self, request):
        # Per-session previews are only exposed to trusted Agent API callers so a
        # router-only browser login cannot read sessions on a device protected by
        # its own independent workspace password.
        include_sessions = (
            request.scope.get("pycodex.agent_access") is True
            and request.query_params.get("include_sessions", "").strip().lower()
            in {"1", "true", "yes"}
        )
        nodes = []
        workspaces = []
        for node_id in self.aliases:
            if node_id not in self.nodes:
                continue
            verified = node_id in self.verified_ids
            if not verified and request.scope.get("pycodex.agent_access"):
                continue
            node = self.nodes[node_id]
            short_id = self.route_id(node.id)
            base = self.node_url(request, node)
            node_record = {
                "id": node.id,
                "short_id": short_id,
                "name": node.name,
                "alias": self.aliases.get(node.id, ""),
                "url": base,
                "verified": verified,
            }
            if node.meta is not None:
                meta = dict(node.meta)
                meta["direct_tls"] = bool(
                    (node.direct and node.direct.get("cert_sha256"))
                    or meta.get("direct_tls")
                )
                node_record["meta"] = meta
            nodes.append(node_record)
            if not verified:
                continue
            for workspace in node.workspaces:
                item = dict(workspace)
                if include_sessions:
                    if "sessions" in item:
                        item["sessions"] = [dict(session) for session in item["sessions"]]
                else:
                    item.pop("sessions", None)
                item.update(
                    {
                        "node_id": node.id,
                        "node_name": node.name,
                        "url": base + "w/" + workspace["id"] + "/",
                    }
                )
                workspaces.append(item)
        return JSONResponse({"nodes": nodes, "workspaces": workspaces})

    def _direct_grant_addrs(self, target):
        addrs = list(target.direct["addrs"])
        obs = normalize_direct_ip(
            getattr(getattr(target.websocket, "client", None), "host", None)
        )
        if obs is not None and obs.version == 4 and obs.compressed not in addrs:
            addrs.append(obs.compressed)
        return addrs

    async def peer(self, websocket):
        if not await self.accept_tunnel(websocket, "peer"):
            return
        try:
            first_message = True
            while True:
                if first_message:
                    message = await asyncio.wait_for(control_message(websocket), 10)
                    first_message = False
                else:
                    message = await control_message(websocket)
                action = message.get("type")
                if action == "direct_advertise":
                    node = self.registered_device(message["identity_key"])
                    if node is None:
                        await self.reject_tunnel(websocket, "peer", "invalid_identity")
                        return
                    node.direct = validate_direct_info(message["direct"])
                    if node.meta is not None:
                        node.meta["direct_tls"] = bool(
                            node.direct.get("cert_sha256")
                        )
                    await websocket.send_text(encode({"type": "direct_advertised"}))
                    continue
                caller = self.verified_device(message["identity_key"])
                if caller is None:
                    await self.reject_tunnel(websocket, "peer", "verified_device_required")
                    return
                if action == "peers":
                    peers = [
                        {
                            "id": node_id,
                            "short_id": self.route_id(node_id),
                            "name": self.nodes[node_id].name,
                            "alias": alias,
                        }
                        for node_id, alias in self.aliases.items()
                        if node_id != caller.id
                        and node_id in self.nodes
                        and node_id in self.verified_ids
                    ]
                    await websocket.send_text(encode({"type": "peers", "nodes": peers}))
                    continue
                if action == "direct_grant":
                    target_id = message["target"]
                    if (
                        not isinstance(target_id, str)
                        or not re.fullmatch("[a-z2-7]{52}", target_id)
                        or target_id == caller.id
                    ):
                        raise ValueError("invalid peer target node")
                    target = self.nodes.get(target_id)
                    if (
                        target is None
                        or target_id not in self.verified_ids
                        or not target.direct
                    ):
                        denied = {"type": "direct_grant", "supported": False}
                        if target is None:
                            denied["offline"] = True
                        await websocket.send_text(encode(denied))
                        continue
                    exp = int(time.time()) + 600
                    ticket = issue_direct_ticket(
                        caller.id, target.id, exp, target.identity_key
                    )
                    cert_sha256 = target.direct.get("cert_sha256")
                    grant = {
                        "type": "direct_grant",
                        "supported": True,
                        "port": target.direct["port"],
                        "addrs": self._direct_grant_addrs(target),
                        "ticket": ticket,
                        "ack": direct_ticket_ack(
                            ticket, target.identity_key, cert_sha256=cert_sha256
                        ),
                        "exp": exp,
                    }
                    if cert_sha256:
                        grant["cert_sha256"] = cert_sha256
                    await websocket.send_text(encode(grant))
                    self.audit.record(
                        websocket, "peer_grant", "issued", node_id=caller.id, target_node_id=target.id
                    )
                    continue
                if action != "open":
                    raise ValueError("unknown router peer action")
                target_id = message["target"]
                if (
                    not isinstance(target_id, str)
                    or not re.fullmatch("[a-z2-7]{52}", target_id)
                    or target_id == caller.id
                ):
                    raise ValueError("invalid peer target node")
                raw_scope = message["scope"]
                if not isinstance(raw_scope, dict) or raw_scope.get("type") != "http":
                    raise ValueError("peer requests must use HTTP scopes")
                clean_scope = request_scope(raw_scope, preserve_headers=True)
                if not peer_profile_request(clean_scope):
                    await self.reject_tunnel(websocket, "peer", "route_not_allowed", caller.id)
                    return
                clean_scope["pycodex.peer_access"] = True

                started = False
                request_done = False
                response_done = False
                client_disconnected = False

                async def requests(target_ws):
                    nonlocal request_done, client_disconnected
                    while True:
                        try:
                            event = decode(await websocket.receive_text())
                        except WebSocketDisconnect:
                            client_disconnected = True
                            await send_event(
                                target_ws.send_text, {"type": "http.disconnect"}
                            )
                            return
                        if event.get("type") not in {"http.request", "http.disconnect"}:
                            raise ValueError("invalid peer request event")
                        await send_event(target_ws.send_text, event)
                        if event["type"] == "http.disconnect":
                            client_disconnected = True
                            return
                        if not event.get("more_body", False):
                            request_done = True

                async def responses(target_ws):
                    nonlocal started, response_done
                    while True:
                        event = decode(await target_ws.receive_text())
                        if event.get("type") not in {
                            "http.response.start",
                            "http.response.body",
                        }:
                            raise ValueError("invalid peer response event")
                        await send_event(websocket.send_text, event)
                        started = True
                        if event["type"] == "http.response.body" and not event.get(
                            "more_body", False
                        ):
                            response_done = True
                            return

                opening = {
                    "type": "open",
                    "scope": clean_scope,
                    "agent_access": False,
                    "peer_access": True,
                    "peer_caller_id": caller.id,
                }
                try:
                    async with self.peer_connection(target_id, opening) as target_ws:
                        self.audit.record(
                            websocket, "peer_relay", "opened", node_id=caller.id, target_node_id=target_id
                        )
                        await _run_relay_pair(requests(target_ws), responses(target_ws))
                except TunnelUnavailable as exc:
                    if not started:
                        body = json.dumps({"error": {"message": str(exc)}}).encode(
                            "utf-8"
                        )
                        headers = [
                            [b"content-type", b"application/json"],
                            [
                                b"content-length",
                                str(len(body)).encode("ascii"),
                            ],
                        ]
                        if exc.status_code == 503:
                            headers.append(
                                [b"x-pycodex-peer-tunnel-error", b"unavailable"]
                            )
                        await send_event(
                            websocket.send_text,
                            {
                                "type": "http.response.start",
                                "status": exc.status_code,
                                "headers": headers,
                            },
                        )
                        await send_event(
                            websocket.send_text,
                            {
                                "type": "http.response.body",
                                "body": body,
                                "more_body": False,
                            },
                        )
                    else:
                        await close_websocket(websocket, 1012)
                    return

                if client_disconnected or not request_done or not response_done:
                    return
        except WebSocketDisconnect:
            pass
        except asyncio.TimeoutError:
            await close_websocket(websocket, 1008)
        except (ValueError, KeyError, TypeError):
            await self.reject_tunnel(websocket, "peer", "invalid_message")
        finally:
            await close_websocket(websocket)

    async def close(self):
        for node in tuple(self.nodes.values()):
            await close_websocket(node.websocket, 1001)


def create_app(
    password=None,
    connect_timeout=10,
    max_connections=64,
    registration_key=None,
    aliases_path=None,
    api_url=None,
    api_port=None,
    verified_path=None,
    device_port=None,
    tunnel_cert_sha256=None,
):
    router = Router(
        connect_timeout, max_connections, registration_key, aliases_path, api_url, api_port,
        verified_path=verified_path,
        device_port=device_port,
        tunnel_cert_sha256=tunnel_cert_sha256,
    )

    async def index(request):
        return HTMLResponse(
            Path(__file__).with_name("index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    async def registration_key_info(request):
        router.require_management(request)
        payload = {"key": router.registration_key}
        if router.device_port:
            payload["device_port"] = router.device_port
        if router.tunnel_cert_sha256:
            payload["cert_sha256"] = router.tunnel_cert_sha256
        return JSONResponse(
            payload,
            headers={"Cache-Control": "no-store"},
        )

    async def management_page(request):
        return HTMLResponse(
            Path(__file__).with_name("manage.html").read_text(encoding="utf-8"),
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "sandbox allow-scripts allow-forms; "
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "base-uri 'none'; form-action 'none'; connect-src " + request_origin(request),
            },
        )

    web = Starlette(
        routes=[
            Route("/", index),
            Route("/manage", management_page),
            Route("/api/workspaces", router.workspaces),
            Route("/api/registration-key", registration_key_info),
            Route("/api/nodes/order", router.reorder_devices, methods=["POST"]),
            Route("/api/nodes/{node_id}/verify", router.verify_device, methods=["POST"]),
            Route("/api/nodes/{node_id}/alias", router.rename_device, methods=["POST"]),
        ]
    )
    router.browser_token = install_auth(
        web,
        password,
        cookie_name="pycodex_router_auth",
        login_title="pycodex router",
        blocked_ips=router.blocked_ips,
        management_token=router.management_token,
    )

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await router.close()

    browser = Starlette(
        routes=[
            Mount("/n/{node_id}", app=router.proxy),
            Mount("/", app=web),
        ]
    )
    app = Starlette(
        routes=[Mount("/", app=BrowserAccess(router, browser))],
        lifespan=lifespan,
    )
    app.state.router = router
    return app


def create_tunnel_app(router):
    return Starlette(
        routes=[
            WebSocketRoute("/tunnel/control", router.control),
            WebSocketRoute("/tunnel/data", router.data),
            WebSocketRoute("/tunnel/peer", router.peer),
        ]
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="pycodex-router",
        description="Publish reverse-connected pycodex workspaces.",
        epilog=(
            "Sign in to the router page to copy its device connect command. "
            "Clients connect with --listen-to wss://KEY.PIN@host:port (or legacy "
            "KEY@host:port unless --require-tunnel-tls is set). Verify each new "
            "device in the router directory. Verified device pages share "
            "the router's browser origin."
        ),
    )
    parser.add_argument(
        "--listen", default="0.0.0.0:6007", help="Browser HTTP/HTTPS and Agent API host:port."
    )
    parser.add_argument(
        "--tunnel-listen", default="0.0.0.0:6000", help="Device host:port."
    )
    parser.add_argument(
        "--require-tunnel-tls",
        action="store_true",
        help=(
            "Reject plaintext ws:// connections on --tunnel-listen and require "
            "TLS (wss://)."
        ),
    )
    parser.add_argument(
        "--api-url",
        help=(
            "Public HTTPS Agent API base URL advertised to devices, including any "
            "reverse proxy path prefix. Defaults to HTTPS on the browser port "
            "using the router certificate. HTTP is accepted for loopback IPs."
        ),
    )
    parser.add_argument(
        "--password",
        nargs="?",
        required=True,
        help="Browser login password. Omit the value to read one line from stdin.",
    )
    return parser


def main(argv=None):
    import uvicorn

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.password is None:
        if sys.stdin.isatty():
            try:
                args.password = getpass("Router password: ")
            except EOFError:
                parser.error("--password requires a line on stdin")
        else:
            args.password = sys.stdin.readline().rstrip("\r\n")
    if not args.password:
        parser.error("--password must not be empty")
    if args.api_url is not None:
        try:
            args.api_url = normalize_router_api_url(args.api_url)
        except ValueError as exc:
            parser.error(str(exc))
    addresses = [parse_listen(args.listen), parse_listen(args.tunnel_listen)]
    if addresses[0][1] != 0 and addresses[0][1] == addresses[1][1]:
        parser.error("browser and device listeners must use different ports")
    codex_home = resolve_codex_home()
    key_path = codex_home / "router.key"
    audit_path = codex_home / "router-audit.jsonl"
    tunnel_cert_path = codex_home / "router-tunnel.pem"
    tunnel_key_path = codex_home / "router-tunnel.key"
    _tunnel_cert_pem, tunnel_cert_sha256, tunnel_ssl_context = (
        load_or_create_cert_files(
            tunnel_cert_path, tunnel_key_path, common_name="pycodex-router"
        )
    )
    app = create_app(
        args.password,
        registration_key=load_registration_key(key_path),
        aliases_path=codex_home / "router-aliases.json",
        verified_path=codex_home / "router-verified.json",
        api_url=args.api_url,
        tunnel_cert_sha256=tunnel_cert_sha256,
    )
    tunnel_app = create_tunnel_app(app.state.router)
    sockets = []

    class RouterServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if not self.started:
                return
            host = addresses[1][0]
            wildcard = host in {"0.0.0.0", "::"}
            if wildcard:
                host = "ROUTER_HOST"
            elif ":" in host:
                host = "[" + host + "]"
            target = "wss://{0}.{1}@{2}:{3}".format(
                app.state.router.registration_key,
                app.state.router.tunnel_cert_sha256,
                host,
                sockets[1].getsockname()[1],
            )
            display_target = "'{0}'".format(target) if host.startswith("[") else target
            print(
                "Device registration key stored in {0}\n"
                "Tunnel TLS certificate stored in {1}\n"
                "Router security audit log: {3}\n"
                "Connect a device:\n"
                "  pycodex-ws --listen-to {2}".format(
                    key_path, tunnel_cert_path, display_target, audit_path
                ),
                flush=True,
            )
            if wildcard:
                print(
                    "Replace ROUTER_HOST with this router's reachable IP or hostname.",
                    flush=True,
                )

    async def dispatch(scope, receive, send):
        # The accepted socket's local port cannot be forged with HTTP headers.
        target = (
            app
            if (
                scope["type"] == "lifespan"
                or scope["server"][1] == sockets[0].getsockname()[1]
            )
            else tunnel_app
        )
        await target(scope, receive, send)

    try:
        for host, port in addresses:
            listener = uvicorn.Config(
                dispatch,
                host=host,
                port=port,
                loop="asyncio",
                ws="websockets",
                ws_max_size=32 * 1024 * 1024,
            )
            sockets.append(listener.bind_socket())
        if sockets[0].getsockname()[1] == sockets[1].getsockname()[1]:
            raise ValueError("browser and device listeners must use different ports")
        app.state.router.api_port = sockets[0].getsockname()[1]
        app.state.router.device_port = sockets[1].getsockname()[1]
        config = uvicorn.Config(
            dispatch,
            host=addresses[0][0],
            port=addresses[0][1],
            loop="asyncio",
            http=dual_tls_http_protocol(
                tunnel_ssl_context,
                tls_port=app.state.router.device_port,
                require_tls=args.require_tunnel_tls,
            ),
            ws="websockets",
            ws_max_size=32 * 1024 * 1024,
        )
        with app.state.router.audit.rotating_file(audit_path):
            RouterServer(config).run(sockets=sockets)
    finally:
        for listener_socket in sockets:
            listener_socket.close()
    return 0
