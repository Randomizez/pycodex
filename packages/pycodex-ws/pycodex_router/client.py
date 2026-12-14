import asyncio
from collections import deque
from functools import partial
import logging
import os
from pathlib import Path
import re
import secrets
import time
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatusCode
from websockets.legacy.client import connect

from pycodex.utils.compat import importlib_metadata
from .direct import direct_peer_forward, ensure_direct_runtime, stop_direct_runtime
from .protocol import (
    NODE_ID_RE,
    decode,
    device_id,
    encode,
    is_loopback_host,
    normalize_api_url,
    parse_tunnel_target,
    route_path,
    router_api_allows_credentials,
    send_event,
    tunnel_url,
)
from .tls import build_pinned_client_ssl_context, normalize_cert_sha256, pinned_client_protocol


class NodeIdInUse(Exception):
    pass


class _RetryRegister(Exception):
    pass


def _package_version():
    try:
        return importlib_metadata.version("pycodex-ws")
    except Exception:
        return ""


def load_node_identity_key(path):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
    except FileExistsError:
        value = path.read_text(encoding="ascii").strip()
    else:
        value = secrets.token_hex(32)
        with os.fdopen(descriptor, "w", encoding="ascii", newline="\n") as handle:
            handle.write(value + "\n")
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid router node identity key file")
    if os.name == "posix" and path.stat().st_mode & 0o077:
        os.chmod(str(path), 0o600)
    return value


def save_node_identity_key_if_absent(path, value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        return
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
    except FileExistsError:
        return
    with os.fdopen(descriptor, "w", encoding="ascii", newline="\n") as handle:
        handle.write(value + "\n")


def router_client_loop(client):
    if client is None:
        return None
    loop = getattr(client, "loop", None)
    if loop is not None:
        return loop
    task = getattr(client, "_task", None)
    if task is None:
        return None
    get_loop = getattr(task, "get_loop", None)
    if callable(get_loop):
        return get_loop()
    return getattr(task, "_loop", None)


def _client_peer_url(client):
    peer_url = getattr(client, "peer_url", None)
    if peer_url is not None:
        return peer_url
    control_url = client.control_url
    if not control_url.endswith("/tunnel/control"):
        raise ValueError("unexpected router control URL")
    peer_url = control_url[: -len("control")] + "peer"
    client.peer_url = peer_url
    return peer_url


def _client_peer_pool(client):
    pool = getattr(client, "_peer_pool", None)
    if pool is None:
        pool = deque()
        client._peer_pool = pool
    return pool


async def _acquire_peer_channel(client, allow_pooled=True):
    pool = _client_peer_pool(client)
    if allow_pooled:
        while pool:
            ch = pool.popleft()
            if ch.open:
                return ch, True
            client._channels.discard(ch)
    ch = await client._connect(_client_peer_url(client))
    client._channels.add(ch)
    return ch, False


async def _release_peer_channel(client, ch, reusable):
    pool = _client_peer_pool(client)
    if reusable and client.connected and ch.open and len(pool) < 4:
        pool.append(ch)
        return
    client._channels.discard(ch)
    try:
        await ch.close()
    except Exception:
        pass


async def peer_list_nodes(client):
    if client is None or not client.connected:
        raise OSError("router tunnel is not connected")
    for allow_pooled in (True, False):
        ch = None
        reused = False
        reusable = False
        try:
            ch, reused = await _acquire_peer_channel(client, allow_pooled=allow_pooled)
            await ch.send(
                encode({"type": "peers", "identity_key": client._identity_key})
            )
            reply = decode(await asyncio.wait_for(ch.recv(), 10))
            if reply.get("type") != "peers" or not isinstance(
                reply.get("nodes"), list
            ):
                raise ValueError("unexpected router peers response")
            reusable = True
            return reply["nodes"]
        except ConnectionClosed as exc:
            if reused:
                continue
            raise OSError(
                "peer tunnel error ({0})".format(type(exc).__name__)
            ) from exc
        except (InvalidHandshake, asyncio.TimeoutError) as exc:
            raise OSError(
                "peer tunnel error ({0})".format(type(exc).__name__)
            ) from exc
        finally:
            if ch is not None:
                await _release_peer_channel(client, ch, reusable)
    raise OSError("peer tunnel error (ConnectionClosed)")


_MAX_RETRY_BUFFER_BYTES = 4 * 1024 * 1024


class _RelayState:
    def __init__(self, record_buffer=False):
        self.record_buffer = record_buffer
        self.buffered_chunks = []
        self.buffered_bytes = 0
        self.unreplayable = False
        self.request_done = False
        self.response_started = False
        self.response_done = False
        self.disconnected = False

    def record_chunk(self, message):
        if not self.record_buffer or self.unreplayable or self.response_started:
            return
        body = message.get("body", b"")
        size = len(body) if isinstance(body, (bytes, bytearray)) else 0
        if self.buffered_bytes + size > _MAX_RETRY_BUFFER_BYTES:
            self.unreplayable = True
            self.buffered_chunks = []
            self.buffered_bytes = 0
            return
        self.buffered_chunks.append(message)
        self.buffered_bytes += size

    def mark_response_started(self):
        self.response_started = True
        self.buffered_chunks = []
        self.buffered_bytes = 0

    @property
    def can_retry(self):
        return (
            not self.response_started
            and not self.unreplayable
            and not self.disconnected
        )

    @property
    def reusable(self):
        return self.request_done and self.response_done and not self.disconnected


class _BufferedReceive:
    def __init__(self, receive):
        self._receive = receive
        self._pending = deque()
        self._task = None

    def push_back(self, messages):
        for msg in reversed(messages):
            self._pending.appendleft(msg)

    async def __call__(self):
        if self._pending:
            return self._pending.popleft()
        if self._task is None:
            self._task = asyncio.create_task(self._receive())
        task = self._task
        try:
            msg = await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                self._task = None
                if not task.cancelled() and task.exception() is None:
                    self._pending.appendleft(task.result())
            raise
        self._task = None
        return msg

    async def close(self):
        task = self._task
        self._task = None
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _relay_client_http(ch, receive, send, state=None, send_disconnect=False):
    if state is None:
        state = _RelayState()
    state.request_done = False
    replay = list(state.buffered_chunks)
    if not state.record_buffer:
        state.buffered_chunks = []
        state.buffered_bytes = 0

    async def requests():
        for msg in replay:
            await send_event(ch.send, msg)
            if not msg.get("more_body", False):
                state.request_done = True
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                state.disconnected = True
                if send_disconnect:
                    try:
                        await ch.send(encode({"type": "http.disconnect"}))
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        pass
                return
            if not state.request_done:
                state.record_chunk(message)
                await send_event(ch.send, message)
                if not message.get("more_body", False):
                    state.request_done = True

    async def responses():
        while True:
            event = decode(await ch.recv())
            if event.get("type") not in {"http.response.start", "http.response.body"}:
                raise ValueError("invalid peer response event")
            state.mark_response_started()
            await send(event)
            if event["type"] == "http.response.body" and not event.get("more_body", False):
                state.response_done = True
                return

    tasks = [asyncio.create_task(requests()), asyncio.create_task(responses())]
    try:
        done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return state.reusable


def peer_delta_cache(client):
    """One shared quota for all HTTP proxy calls on this router client."""
    # The workspace imports this module while constructing the ASGI app.
    from workspace_server.peer_delta import ClientDeltaCache

    if not hasattr(client, "_delta_cache"):
        vars(client).setdefault("_delta_cache", ClientDeltaCache.from_env())
    return client._delta_cache


async def forward_peer_proxy(cache, node_id, scope, receive, send, forward, raw_headers=None):
    """Apply Delta Proxy once, above direct/relay selection and transport retries."""
    from workspace_server.peer_delta import (
        DELTA_MAX_PLAIN_BYTES, DELTA_METHODS, DELTA_PROTOCOL_VERSION, DeltaUpload, upload_options,
    )

    original = [(k.lower(), v) for k, v in scope["headers"]]
    if any(k in (b"x-peer-delta-mode", b"x-peer-delta-store") for k, _ in original):
        # Explicit protocol callers need the unmodified Ack or error.
        return await forward(scope, receive, send)
    original = [pair for pair in original if not pair[0].startswith(b"x-peer-delta-")]
    options = None
    if getattr(cache, "enabled", True) and scope["method"] in DELTA_METHODS:
        options = upload_options(original, scope.get("query_string", b""), raw_headers)
    chunks = []
    upload = None
    if options is not None:
        selector, encoding, has_length = options
        size = 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            body = msg.get("body", b"")
            more = msg.get("more_body", False)
            if body or not more:
                chunks.append(msg)
            size += len(body)
            if size > DELTA_MAX_PLAIN_BYTES or (more and not has_length):
                break
            if not more:
                upload = await asyncio.get_running_loop().run_in_executor(
                    None, DeltaUpload.prepare, cache, node_id, selector, chunks, encoding,
                )
                break

    disconnected = False
    while True:
        headers = original if upload is None else upload.headers(original)
        pending = deque(chunks)
        if upload is not None and upload.patch is not None:
            pending = deque([{"type": "http.request", "body": upload.patch, "more_body": False}])
        retry_full = False
        started = False

        async def read():
            nonlocal disconnected
            if pending:
                return pending.popleft()
            event = await receive()
            if event["type"] == "http.disconnect":
                disconnected = True
            return event

        async def write(event):
            nonlocal retry_full, started
            if retry_full:
                return
            if event["type"] == "http.response.start":
                raw = event.get("headers", ())
                if upload is not None and not started:
                    controls = {k.lower(): v for k, v in raw}
                    if (
                        upload.base_sha is not None and event["status"] == 428
                        and b"x-peer-delta-error" in controls
                    ):
                        retry_full = True
                        return
                    ack = (DELTA_PROTOCOL_VERSION + ":" + upload.sha256).encode("ascii")
                    if event["status"] < 500 and controls.get(b"x-peer-delta-ack") == ack:
                        cache.acknowledge(node_id, selector, upload.sha256, upload.plain)
                started = True
                event = dict(event, headers=[
                    pair for pair in raw if not pair[0].lower().startswith(b"x-peer-delta-")
                ])
            await send(event)

        try:
            await forward(dict(scope, headers=headers), read, write)
        except OSError:
            # An authenticated 428 already established that the peer never
            # submitted the patch upstream, even if its response body is lost.
            if not retry_full:
                raise
        if not retry_full or disconnected:
            return
        cache.fallback(node_id, selector, upload.base_sha, size)
        upload = DeltaUpload(upload.plain, upload.sha256)


async def peer_forward(client, target_node_id, scope, receive, send):
    if client is None or not client.connected:
        raise OSError("router tunnel is not connected")
    if scope["type"] == "http" and route_path(scope) == "/api/peer-proxy":
        await forward_peer_proxy(
            peer_delta_cache(client), target_node_id, scope, receive, send,
            partial(forward_peer_wire, client, target_node_id),
        )
    else:
        await forward_peer_wire(client, target_node_id, scope, receive, send)


async def forward_peer_wire(client, target_node_id, scope, receive, send):
    if client is None or not client.connected:
        raise OSError("router tunnel is not connected")
    recv = _BufferedReceive(receive)
    try:
        if await direct_peer_forward(client, target_node_id, scope, recv, send):
            return
        state = _RelayState(record_buffer=True)
        for allow_pooled in (True, False):
            state.record_buffer = allow_pooled
            ch = None
            reused = False
            reusable = False
            open_sent = False
            try:
                ch, reused = await _acquire_peer_channel(client, allow_pooled=allow_pooled)
                open_sent = True
                await ch.send(
                    encode(
                        {
                            "type": "open",
                            "identity_key": client._identity_key,
                            "target": target_node_id,
                            "scope": scope,
                        }
                    )
                )
                reusable = await _relay_client_http(ch, recv, send, state=state)
                return
            except ConnectionClosed as exc:
                if reused and state.can_retry:
                    continue
                err = OSError(
                    "peer tunnel error ({0})".format(type(exc).__name__)
                )
                if open_sent:
                    err.committed = True
                raise err from exc
            except (InvalidHandshake, asyncio.TimeoutError) as exc:
                err = OSError(
                    "peer tunnel error ({0})".format(type(exc).__name__)
                )
                if open_sent:
                    err.committed = True
                raise err from exc
            finally:
                if ch is not None:
                    await _release_peer_channel(client, ch, reusable)
    finally:
        await recv.close()


async def peer_http_request(
    client,
    target_node_id,
    method,
    path,
    headers=(),
    body=b"",
    query_string=b"",
    timeout=15.0,
):
    encoded_headers = [
        [
            (
                name.encode("latin-1") if isinstance(name, str) else bytes(name)
            ).lower(),
            value.encode("latin-1") if isinstance(value, str) else bytes(value),
        ]
        for name, value in headers
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "root_path": "",
        "query_string": (
            query_string.encode("ascii")
            if isinstance(query_string, str)
            else bytes(query_string)
        ),
        "headers": encoded_headers,
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", getattr(client, "port", 0)),
    }
    request_sent = False
    status = 500
    resp_headers = []
    resp_body = bytearray()

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {
                "type": "http.request",
                "body": bytes(body),
                "more_body": False,
            }
        await asyncio.Future()

    async def send(event):
        nonlocal status, resp_headers
        if event["type"] == "http.response.start":
            status = int(event["status"])
            resp_headers = [
                (
                    (
                        name.decode("latin-1")
                        if isinstance(name, bytes)
                        else str(name)
                    ).lower(),
                    (
                        value.decode("latin-1")
                        if isinstance(value, bytes)
                        else str(value)
                    ),
                )
                for name, value in event.get("headers", ())
            ]
        elif event["type"] == "http.response.body":
            chunk = event.get("body", b"")
            if chunk:
                resp_body.extend(chunk)

    coro = peer_forward(client, target_node_id, scope, receive, send)
    try:
        if timeout is None:
            await coro
        else:
            await asyncio.wait_for(coro, timeout)
    except asyncio.TimeoutError as exc:
        raise OSError(
            "peer tunnel error ({0})".format(type(exc).__name__)
        ) from exc
    return status, resp_headers, bytes(resp_body)


class RouterClient:
    def __init__(
        self,
        app,
        target,
        name,
        port,
        workspaces,
        refresh_seconds=2.0,
        reconnect_seconds=1.0,
        identity_key=None,
    ):
        self.app = app
        address, self._registration_key, self._tunnel_cert_sha256 = parse_tunnel_target(
            target
        )
        self.control_url = tunnel_url(address, "control")
        self.data_url = tunnel_url(address, "data")
        self.peer_url = tunnel_url(address, "peer")
        self._identity_key = (
            secrets.token_hex(32) if identity_key is None else identity_key
        )
        self.node_id = device_id(self._identity_key)
        self.route_id = self.node_id
        self.name = name
        self.port = port
        self.workspaces = workspaces
        self.refresh_seconds = refresh_seconds
        self.reconnect_seconds = reconnect_seconds
        self.connected = False
        self.api_url = None
        self.api_cert_sha256 = None
        self.loop = None
        self.direct_ports = ()
        self.version = _package_version()
        self.started_at = int(time.time())
        self._direct_in_register = True
        self._meta_in_register = True
        self._sessions_in_inventory = True
        self._router_supports_direct = None
        self._registered_direct_info = None
        self._direct_runtime = None
        self._task = None
        self._channels = set()
        self._peer_pool = deque()
        self._requests = set()
        self._standby_count = 2
        self._logger = logging.getLogger(__name__)

    def _connect(self, url):
        options = {
            "extra_headers": {"Authorization": "Bearer " + self._registration_key},
            "open_timeout": 10,
            "close_timeout": 2,
            "ping_interval": 20,
            "ping_timeout": 20,
            "max_size": 32 * 1024 * 1024,
            "max_queue": 4,
        }
        if self._tunnel_cert_sha256:
            options["ssl"] = build_pinned_client_ssl_context()
            options["create_protocol"] = pinned_client_protocol(
                self._tunnel_cert_sha256
            )
        return connect(url, **options)

    async def start(self):
        if self._task is not None:
            raise RuntimeError("router client is already started")
        self.loop = asyncio.get_running_loop()
        await ensure_direct_runtime(self)
        self._task = asyncio.create_task(self._run())

    async def close(self):
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        await stop_direct_runtime(self)
        await self._close_channels()
        if self._requests:
            await asyncio.gather(*tuple(self._requests))
        self.loop = None

    async def _close_channels(self):
        self._peer_pool.clear()
        await asyncio.gather(*(channel.close() for channel in tuple(self._channels)))

    async def _run(self):
        delay = self.reconnect_seconds
        while True:
            failure = None
            was_connected = False
            retry_immediately = False
            try:
                async with self._connect(self.control_url) as channel:
                    await self._register(channel)
                    self.connected = True
                    was_connected = True
                    delay = self.reconnect_seconds
                    self._logger.info("Workspace connected to router as %s", self.name)
                    await self._session(channel)
            except asyncio.CancelledError:
                # close() performs cleanup after stopping this loop.
                raise
            except _RetryRegister:
                retry_immediately = True
            except Exception as exc:
                failure = exc
            finally:
                self.connected = False
                self.api_url = None
                self.api_cert_sha256 = None
                self.route_id = self.node_id
                self._router_supports_direct = None
                self._registered_direct_info = None
                if was_connected:
                    self._direct_in_register = True
                    self._meta_in_register = True
                    self._sessions_in_inventory = True

            try:
                await self._close_channels()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failure = exc

            if retry_immediately and failure is None:
                continue

            # Retry every failure, including registration and connection cleanup.
            # Peer-supplied close reasons and URLs must not enter the log.
            reason = (
                type(failure).__name__ if failure is not None else "connection closed"
            )
            if isinstance(failure, ConnectionClosed) and failure.rcvd is not None:
                reason += ", close_code={0}".format(failure.rcvd.code)
            elif isinstance(failure, InvalidStatusCode):
                reason += ", status_code={0}".format(failure.status_code)
            self._logger.warning(
                "Router node %s disconnected (%s); retrying in %g seconds",
                self.name,
                reason,
                delay,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)

    def _inventory_payload(self):
        if self._sessions_in_inventory:
            try:
                raw = self.workspaces(include_sessions=True)
            except TypeError:
                raw = self.workspaces()
        else:
            raw = self.workspaces()
        if self._sessions_in_inventory or not isinstance(raw, list):
            return raw
        return [
            {key: value for key, value in item.items() if key != "sessions"}
            if isinstance(item, dict)
            else item
            for item in raw
        ]

    def _downgrade_register_capabilities(self, sent_sessions, sent_direct, sent_meta):
        if sent_sessions:
            self._sessions_in_inventory = False
            return True
        if sent_direct is not None or sent_meta:
            self._direct_in_register = False
            self._meta_in_register = False
            return True
        return False

    def _apply_route_id(self, value):
        if isinstance(value, str) and (
            value == self.node_id
            or (len(value) == 5 and self.node_id.startswith(value))
        ):
            self.route_id = value
        else:
            self.route_id = self.node_id

    def _set_api_endpoint(self, reply):
        self.api_url = None
        self.api_cert_sha256 = None
        if reply.get("api_url") is None:
            return
        url = normalize_api_url(reply["api_url"])
        if not router_api_allows_credentials(url, self.control_url):
            self._logger.warning("Remote router Agent API disabled: configure an HTTPS API URL.")
            return
        api = urlsplit(url)
        control = urlsplit(self.control_url)
        pin = reply.get("api_cert_sha256")
        different_remote_host = api.hostname != control.hostname and not is_loopback_host(control.hostname)
        if control.scheme != "wss" and (pin is not None or different_remote_host):
            self._logger.warning("Router Agent API discovery requires a trusted WSS connection.")
            return
        if pin is not None:
            if api.scheme != "https":
                raise ValueError("router API certificate pin requires HTTPS")
            self.api_cert_sha256 = normalize_cert_sha256(pin)
        self.api_url = url

    async def _register(self, channel):
        workspaces_payload = self._inventory_payload()
        sent_sessions = isinstance(workspaces_payload, list) and any(
            isinstance(item, dict) and "sessions" in item
            for item in workspaces_payload
        )
        payload = {
            "type": "register",
            "version": 2,
            "identity_key": self._identity_key,
            "name": self.name,
            "port": self.port,
            "workspaces": workspaces_payload,
            "route_updates": True,
        }
        rt = getattr(self, "_direct_runtime", None)
        sent_direct = None
        if (
            self._direct_in_register
            and rt is not None
            and getattr(rt, "direct_info", None) is not None
            and getattr(rt, "listen_ports", ())
        ):
            sent_direct = rt.direct_info
            payload["direct"] = sent_direct
        sent_meta = False
        if self._meta_in_register and self.version:
            payload["meta"] = {
                "version": self.version,
                "started_at": self.started_at,
                "direct_tls": bool(sent_direct and sent_direct.get("cert_sha256")),
            }
            sent_meta = True
        await channel.send(encode(payload))
        try:
            reply = decode(await asyncio.wait_for(channel.recv(), 10))
        except ConnectionClosed as exc:
            if (
                exc.rcvd is not None
                and exc.rcvd.code == 1008
                and self._downgrade_register_capabilities(
                    sent_sessions, sent_direct, sent_meta
                )
            ):
                raise _RetryRegister() from exc
            raise
        if reply.get("type") == "rejected":
            raise NodeIdInUse("router node id is still registered")
        if reply.get("type") != "registered" or reply.get("id") != self.node_id:
            raise ValueError("unexpected router registration response")
        self._apply_route_id(reply.get("route_id"))
        self._set_api_endpoint(reply)
        self._router_supports_direct = bool(reply.get("direct"))
        self._registered_direct_info = (
            sent_direct if self._router_supports_direct else None
        )
        if not reply.get("inventory_sessions"):
            self._sessions_in_inventory = False

    async def _session(self, channel):
        async def receive_requests():
            async for payload in channel:
                message = decode(payload)
                msg_type = message.get("type")
                if msg_type == "route_id":
                    self._apply_route_id(message.get("route_id"))
                    continue
                if msg_type != "connect":
                    raise ValueError("unknown router control message")
                task = asyncio.create_task(self._serve(message["stream_id"]))
                self._requests.add(task)
                task.add_done_callback(self._requests.discard)

        async def maintain_standby():
            if self._standby_count <= 0:
                await asyncio.Future()
                return
            sem = asyncio.Semaphore(self._standby_count)
            state = {"supported": True}
            while state["supported"]:
                await sem.acquire()
                if not state["supported"]:
                    sem.release()
                    break
                task = asyncio.create_task(self._serve_standby(sem, state))
                self._requests.add(task)
                task.add_done_callback(self._requests.discard)
            await asyncio.Future()

        warm_task = asyncio.create_task(self._warm_peer_pool())
        self._requests.add(warm_task)
        warm_task.add_done_callback(self._requests.discard)

        tasks = [
            asyncio.create_task(self._refresh(channel)),
            asyncio.create_task(receive_requests()),
            asyncio.create_task(maintain_standby()),
        ]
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

    async def _refresh(self, channel):
        while True:
            await asyncio.sleep(self.refresh_seconds)
            await channel.send(
                encode(
                    {
                        "type": "workspaces",
                        "workspaces": self._inventory_payload(),
                    }
                )
            )

    async def _dispatch_opening(self, channel, opening):
        if opening.get("type") != "open":
            raise ValueError("expected a router request")
        scope = opening["scope"]
        if scope["type"] not in {"http", "websocket"}:
            raise ValueError("unsupported router request type")
        scope["pycodex.agent_access"] = opening.get("agent_access") is True
        scope["pycodex.peer_access"] = opening.get("peer_access") is True
        scope.pop("pycodex.peer_caller_id", None)
        caller_id = opening.get("peer_caller_id")
        if (
            scope["pycodex.peer_access"] and isinstance(caller_id, str)
            and NODE_ID_RE.fullmatch(caller_id)
        ):
            scope["pycodex.peer_caller_id"] = caller_id

        disconnected = False
        recv_lock = asyncio.Lock()

        def _disconnect_event():
            if scope["type"] == "http":
                return {"type": "http.disconnect"}
            return {"type": "websocket.disconnect", "code": 1001}

        async def receive():
            nonlocal disconnected
            if disconnected:
                return _disconnect_event()
            async with recv_lock:
                if disconnected:
                    return _disconnect_event()
                try:
                    message = decode(await channel.recv())
                except ConnectionClosed:
                    disconnected = True
                    return _disconnect_event()
                allowed = (
                    {"http.request", "http.disconnect"}
                    if scope["type"] == "http"
                    else {
                        "websocket.connect",
                        "websocket.receive",
                        "websocket.disconnect",
                    }
                )
                if message.get("type") not in allowed:
                    raise ValueError("invalid router request event")
                if message.get("type") in {"http.disconnect", "websocket.disconnect"}:
                    disconnected = True
                return message

        async def send(message):
            await send_event(channel.send, message)

        await self.app(scope, receive, send)

    async def _serve(self, stream_id):
        try:
            async with self._connect(self.data_url) as channel:
                self._channels.add(channel)
                try:
                    await channel.send(
                        encode(
                            {"stream_id": stream_id, "identity_key": self._identity_key}
                        )
                    )
                    opening = decode(await asyncio.wait_for(channel.recv(), 10))
                    await self._dispatch_opening(channel, opening)
                finally:
                    self._channels.discard(channel)
        except (
            ConnectionClosed,
            OSError,
            asyncio.TimeoutError,
            InvalidHandshake,
        ) as exc:
            self._logger.warning("Router request disconnected (%s)", type(exc).__name__)
        except Exception as exc:
            self._logger.error("Router request failed (%s)", type(exc).__name__)

    async def _serve_standby(self, sem, state):
        released = False
        try:
            async with self._connect(self.data_url) as channel:
                self._channels.add(channel)
                try:
                    await channel.send(
                        encode({"type": "standby", "identity_key": self._identity_key})
                    )
                    opening = decode(await channel.recv())
                    released = True
                    sem.release()
                    await self._dispatch_opening(channel, opening)
                finally:
                    self._channels.discard(channel)
        except ConnectionClosed as exc:
            if not released and exc.rcvd is not None and exc.rcvd.code == 1008:
                state["supported"] = False
            elif not released and self.connected:
                await asyncio.sleep(self.reconnect_seconds)
        except (OSError, asyncio.TimeoutError, InvalidHandshake):
            if not released and self.connected:
                await asyncio.sleep(self.reconnect_seconds)
        except Exception as exc:
            self._logger.error("Router standby request failed (%s)", type(exc).__name__)
            if not released and self.connected:
                await asyncio.sleep(self.reconnect_seconds)
        finally:
            if not released:
                sem.release()

    _acquire_peer_channel = _acquire_peer_channel
    _release_peer_channel = _release_peer_channel

    async def _warm_peer_pool(self):
        pool = _client_peer_pool(self)
        if not self.connected or pool:
            return
        try:
            ch = await self._connect(_client_peer_url(self))
        except Exception:
            return
        if not self.connected:
            try:
                await ch.close()
            except Exception:
                pass
            return
        self._channels.add(ch)
        pool.append(ch)

    list_peers = peer_list_nodes
    forward_peer = peer_forward
    peer_request = peer_http_request
