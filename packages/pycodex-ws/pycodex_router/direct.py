"""Direct peer-to-peer WebSocket shortcut with automatic fallback to router relay."""

import asyncio
from collections import deque
import http
import ipaddress
import logging
import secrets
import socket
import time
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.legacy.client import connect
from websockets.legacy.server import serve

from .protocol import (
    PEER_DIRECT_ACK_HEADER,
    PEER_DIRECT_PATH,
    decode,
    direct_ticket_ack,
    encode,
    normalize_direct_ip,
    peer_profile_request,
    request_scope,
    send_event,
    verify_direct_ticket,
)
from .tls import (
    build_pinned_client_ssl_context,
    build_server_ssl_context,
    generate_self_signed_cert,
    normalize_cert_sha256,
    peer_cert_sha256,
    pinned_client_protocol,
)

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
DIRECT_PORT_CANDIDATES = tuple(range(6000, 6017))
DIRECT_OPEN_TIMEOUT = 3.0
DIRECT_PROBE_TIMEOUT = 4.0
DIRECT_OPEN_ACK_TIMEOUT = 5.0


def _enable_tcp_nodelay(sock):
    if sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def _bind_direct_socket(port_candidates=DIRECT_PORT_CANDIDATES):
    candidates = list(port_candidates)
    secrets.SystemRandom().shuffle(candidates)
    candidates.append(0)
    for port in candidates:
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            _enable_tcp_nodelay(sock)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", port))
            return sock
        except OSError:
            if sock is not None:
                sock.close()
    return None


def discover_local_ips(control_url=None):
    raw = []
    targets = ["100.100.100.100", "10.255.255.255", "192.168.255.255", "8.8.8.8"]
    if isinstance(control_url, str) and control_url:
        host = urlsplit(control_url).hostname
        if host:
            targets.insert(0, host)
    for host in targets:
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.connect((host, 80))
            raw.append(sock.getsockname()[0])
        except OSError:
            pass
        finally:
            if sock is not None:
                sock.close()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            raw.append(info[4][0])
    except OSError:
        pass
    addrs = []
    for item in raw:
        addr = normalize_direct_ip(item)
        if addr is not None and addr.version == 4 and addr.compressed not in addrs:
            addrs.append(addr.compressed)
        if len(addrs) >= 8:
            break
    return addrs


def rank_direct_candidates(grant, local_ips, own_port=0):
    port = grant.get("port")
    if type(port) is not int or not 1 <= port <= 65535:
        return []
    local_nets = [
        ipaddress.ip_network(ip + "/24", strict=False)
        for ip in (local_ips or ())
        if normalize_direct_ip(ip) is not None
    ]
    scored = []
    for idx, raw_ip in enumerate(grant.get("addrs") or ()):
        addr = normalize_direct_ip(raw_ip)
        if addr is None or addr.version != 4:
            continue
        if any(addr in net for net in local_nets):
            prio = 1
        elif addr in _CGNAT_NET:
            prio = 2
        else:
            prio = 3
        scored.append((prio, idx, addr.compressed))
    scored.sort()
    result = [("127.0.0.1", port)] if port != own_port else []
    for _prio, _idx, ip in scored:
        if (ip, port) not in result:
            result.append((ip, port))
    return result[:8]


class _DisconnectHook:
    def __init__(self, fn):
        self._fn = fn

    async def close(self):
        await self._fn()


def _bearer(headers):
    auth = headers.get("Authorization", "")
    return auth[7:].strip() if len(auth) > 7 and auth[:7].lower() == "bearer " else ""


async def _quiet_close(ws, code=1000):
    try:
        await ws.close(code=code)
    except asyncio.CancelledError:
        raise
    except Exception:
        pass


def _create_peer_direct_tls():
    cert_pem, key_pem, cert_sha256 = generate_self_signed_cert(
        common_name="pycodex-peer", validity_days=3650
    )
    return cert_sha256, build_server_ssl_context(cert_pem=cert_pem, key_pem=key_pem)


class _DirectPeerRuntime:
    def __init__(self, client, loop):
        self.client = client
        self.loop = loop
        self.active = False
        self.server = None
        self.listen_ports = ()
        self.local_ips = []
        self.cert_sha256 = None
        self.direct_info = None
        self.inbound_channels = set()
        self.outbound_channels = set()
        self.pools = {}
        self.grants = {}
        self.cooldowns = {}
        self.probing = {}
        self.route_status = {}
        self.router_supports_direct = None
        self._advertise_task = None
        self._hook = _DisconnectHook(self._on_disconnect)
        self._logger = logging.getLogger(__name__)

    def _record_route(self, target_id, mode, reason=None):
        prev = self.route_status.get(target_id)
        entry = {"mode": mode}
        if reason:
            entry["reason"] = reason
        self.route_status[target_id] = entry
        if mode == "relay" and reason and (
            prev is None
            or prev.get("mode") != "relay"
            or prev.get("reason") != reason
        ):
            self._logger.warning(
                "Direct peer %s unavailable (%s); using router relay",
                target_id[:8],
                reason,
            )

    async def start(self):
        self.active = True
        try:
            self.local_ips = await self.loop.run_in_executor(
                None, discover_local_ips, getattr(self.client, "control_url", None)
            )
            sock = _bind_direct_socket()
            if sock is not None:
                try:
                    cert_sha256, server_ssl = await self.loop.run_in_executor(
                        None, _create_peer_direct_tls
                    )
                    port = int(sock.getsockname()[1])
                    self.cert_sha256 = cert_sha256
                    self.server = await serve(
                        self._handle_inbound,
                        sock=sock,
                        ssl=server_ssl,
                        process_request=self._check_handshake,
                        extra_headers=self._ack_headers,
                        open_timeout=5,
                        close_timeout=2,
                        ping_interval=20,
                        ping_timeout=20,
                        max_size=32 * 1024 * 1024,
                        max_queue=4,
                    )
                    self.listen_ports = (port,)
                    self.direct_info = {
                        "port": port,
                        "addrs": self.local_ips,
                        "cert_sha256": cert_sha256,
                    }
                except OSError:
                    self.cert_sha256 = None
                    sock.close()
                except BaseException:
                    self.cert_sha256 = None
                    sock.close()
                    raise
            self.client.direct_ports = self.listen_ports
            if isinstance(getattr(self.client, "_channels", None), set):
                self.client._channels.add(self._hook)
            self._advertise_task = self.loop.create_task(self._advertise_loop())
        except BaseException:
            await self.close()
            raise

    async def _check_handshake(self, path, headers):
        if path != PEER_DIRECT_PATH:
            return http.HTTPStatus.NOT_FOUND, [], b""
        if "Origin" in headers or "Sec-Fetch-Site" in headers:
            return http.HTTPStatus.FORBIDDEN, [], b""
        if not self.active or not self.client.connected or len(self.inbound_channels) >= 64:
            return http.HTTPStatus.SERVICE_UNAVAILABLE, [], b""
        if verify_direct_ticket(_bearer(headers), self.client._identity_key, self.client.node_id, time.time()) is None:
            return http.HTTPStatus.FORBIDDEN, [], b""
        return None

    def _ack_headers(self, _path, headers):
        tok = _bearer(headers)
        if not tok:
            return []
        ack = direct_ticket_ack(
            tok, self.client._identity_key, cert_sha256=self.cert_sha256
        )
        return [(PEER_DIRECT_ACK_HEADER, ack)]

    async def _handle_inbound(self, ws):
        _enable_tcp_nodelay(
            ws.transport.get_extra_info("socket") if getattr(ws, "transport", None) else None
        )
        verified = verify_direct_ticket(
            _bearer(ws.request_headers), self.client._identity_key, self.client.node_id, time.time()
        )
        if verified is None:
            await _quiet_close(ws, 1008)
            return
        caller_id, exp = verified
        self.inbound_channels.add(ws)
        try:
            first = True
            while self.active and self.client.connected:
                rem = exp - time.time()
                if rem <= 0:
                    await _quiet_close(ws, 1008)
                    return
                opening = decode(await asyncio.wait_for(ws.recv(), min(10.0, rem) if first else rem))
                first = False
                raw_scope = opening.get("scope") if opening.get("type") == "open" else None
                if not isinstance(raw_scope, dict) or raw_scope.get("type") != "http" or time.time() >= exp:
                    await _quiet_close(ws, 1008)
                    return
                clean_scope = request_scope(raw_scope, preserve_headers=True)
                if not peer_profile_request(clean_scope):
                    await _quiet_close(ws, 1008)
                    return
                clean_scope["pycodex.agent_access"] = False
                clean_scope["pycodex.peer_access"] = True
                clean_scope["pycodex.peer_caller_id"] = caller_id
                await ws.send(encode({"type": "open.ack"}))
                if not await self._serve_http(ws, clean_scope):
                    return
        except asyncio.CancelledError:
            raise
        except (ConnectionClosed, asyncio.TimeoutError):
            pass
        except (ValueError, KeyError, TypeError):
            await _quiet_close(ws, 1008)
        finally:
            self.inbound_channels.discard(ws)
            await _quiet_close(ws)

    async def _serve_http(self, ws, clean_scope):
        try:
            first_msg = decode(await asyncio.wait_for(ws.recv(), 10.0))
        except (ConnectionClosed, asyncio.TimeoutError):
            return False
        if first_msg.get("type") == "http.disconnect":
            return False
        if first_msg.get("type") != "http.request":
            raise ValueError("invalid direct peer request event")

        queue = asyncio.Queue(maxsize=8)
        queue.put_nowait(first_msg)
        req_done = not first_msg.get("more_body", False)
        resp_done = False
        disconnected = False
        failed = False

        def _wake_disconnect():
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait({"type": "http.disconnect"})

        async def pump():
            nonlocal req_done, disconnected, failed
            try:
                while True:
                    msg = decode(await ws.recv())
                    if msg.get("type") == "http.disconnect":
                        disconnected = True
                        _wake_disconnect()
                        return
                    if msg.get("type") != "http.request" or req_done:
                        raise ValueError("invalid direct peer request event")
                    if not msg.get("more_body", False):
                        req_done = True
                    await queue.put(msg)
            except asyncio.CancelledError:
                raise
            except ConnectionClosed:
                disconnected = True
                _wake_disconnect()
            except BaseException:
                failed = disconnected = True
                _wake_disconnect()
                raise

        pump_task = asyncio.create_task(pump())

        async def receive():
            return {"type": "http.disconnect"} if (disconnected and queue.empty()) else await queue.get()

        async def send(message):
            nonlocal resp_done
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                resp_done = True
                pump_task.cancel()
                await asyncio.gather(pump_task, return_exceptions=True)
            await send_event(ws.send, message)

        try:
            await self.client.app(clean_scope, receive, send)
        finally:
            pump_task.cancel()
            await asyncio.gather(pump_task, return_exceptions=True)
        return req_done and resp_done and not disconnected and not failed

    async def _advertise_loop(self):
        from .client import _acquire_peer_channel, _release_peer_channel

        while self.active:
            try:
                support = getattr(self.client, "_router_supports_direct", None)
                if support is None:
                    support = self.router_supports_direct
                if (
                    self.client.connected
                    and self.direct_info is not None
                    and support is not False
                    and getattr(self.client, "_registered_direct_info", None) != self.direct_info
                ):
                    ch, reusable = None, False
                    try:
                        ch, _ = await _acquire_peer_channel(self.client, allow_pooled=True)
                        await ch.send(encode({
                            "type": "direct_advertise",
                            "identity_key": self.client._identity_key,
                            "direct": self.direct_info,
                        }))
                        if decode(await asyncio.wait_for(ch.recv(), 5)).get("type") == "direct_advertised":
                            self.client._registered_direct_info = self.direct_info
                            self.router_supports_direct = reusable = True
                    except asyncio.CancelledError:
                        raise
                    except ConnectionClosed as exc:
                        if exc.rcvd is not None and exc.rcvd.code == 1008 and self.client.connected:
                            self.router_supports_direct = False
                    finally:
                        if ch is not None:
                            await _release_peer_channel(self.client, ch, reusable)
                await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(2.0)

    async def _on_disconnect(self):
        self.client._registered_direct_info = None
        if not getattr(self.client, "_direct_in_register", False):
            self.router_supports_direct = None
        await self._reset()

    async def _reset(self):
        probes = tuple(self.probing.values())
        self.probing.clear()
        for t in probes:
            t.cancel()
        if probes:
            await asyncio.gather(*probes, return_exceptions=True)
        self.grants.clear()
        self.cooldowns.clear()
        self.pools.clear()
        self.route_status.clear()
        conns = tuple(self.outbound_channels) + tuple(self.inbound_channels)
        self.outbound_channels.clear()
        self.inbound_channels.clear()
        if conns:
            await asyncio.gather(*(_quiet_close(c) for c in conns), return_exceptions=True)

    async def close(self):
        if not self.active:
            return
        self.active = False
        if isinstance(getattr(self.client, "_channels", None), set):
            self.client._channels.discard(self._hook)
        if self._advertise_task is not None:
            self._advertise_task.cancel()
            await asyncio.gather(self._advertise_task, return_exceptions=True)
        await self._reset()
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        self.listen_ports = self.client.direct_ports = ()

    async def _dial_direct_url(
        self, url, ticket, expected_ack, cert_sha256, open_timeout=None
    ):
        if open_timeout is None:
            open_timeout = DIRECT_OPEN_TIMEOUT
        expected_fp = normalize_cert_sha256(cert_sha256)
        if not url.startswith("wss://"):
            raise ValueError("peer direct TLS requires wss://")
        ws = await connect(
            url,
            ssl=build_pinned_client_ssl_context(),
            create_protocol=pinned_client_protocol(expected_fp),
            extra_headers={"Authorization": "Bearer " + ticket},
            open_timeout=open_timeout,
            close_timeout=1.0,
            ping_interval=20,
            ping_timeout=20,
            max_size=32 * 1024 * 1024,
            max_queue=4,
        )
        _enable_tcp_nodelay(
            ws.transport.get_extra_info("socket") if getattr(ws, "transport", None) else None
        )
        try:
            actual = peer_cert_sha256(ws.transport)
            if not actual or not secrets.compare_digest(actual, expected_fp):
                raise ValueError("peer direct TLS fingerprint mismatch")
            vals = ws.response_headers.get_all(PEER_DIRECT_ACK_HEADER)
            if len(vals) != 1 or not secrets.compare_digest(vals[0], expected_ack):
                raise ValueError("peer direct ack mismatch")
            return ws
        except asyncio.CancelledError:
            await _quiet_close(ws)
            raise
        except Exception as exc:
            await _quiet_close(ws)
            raise ValueError("peer direct handshake failed") from exc

    async def _request_grant(self, target_id):
        from .client import _acquire_peer_channel, _release_peer_channel

        for allow_pooled in (True, False):
            ch, reused, reusable = None, False, False
            try:
                ch, reused = await _acquire_peer_channel(self.client, allow_pooled=allow_pooled)
                await ch.send(encode({
                    "type": "direct_grant",
                    "identity_key": self.client._identity_key,
                    "target": target_id,
                }))
                reply = decode(await asyncio.wait_for(ch.recv(), 5))
                if reply.get("type") == "direct_grant":
                    self.router_supports_direct = reusable = True
                    return reply
                return None
            except asyncio.CancelledError:
                raise
            except ConnectionClosed as exc:
                if reused:
                    continue
                if exc.rcvd is not None and exc.rcvd.code == 1008 and self.client.connected:
                    self.router_supports_direct = False
                return None
            except Exception:
                return None
            finally:
                if ch is not None:
                    await _release_peer_channel(self.client, ch, reusable)
        return None

    def maybe_probe(self, target_id):
        support = getattr(self.client, "_router_supports_direct", None)
        if support is None:
            support = self.router_supports_direct
        if not self.active or not self.client.connected:
            return
        if support is False:
            self._record_route(
                target_id, "relay", "router does not support direct grants"
            )
            return
        if (
            target_id in self.probing
            or self.loop.time() < self.cooldowns.get(target_id, 0.0)
        ):
            return
        task = self.loop.create_task(self._probe_target(target_id))
        self.probing[target_id] = task
        task.add_done_callback(lambda d: self.probing.pop(target_id, None) if self.probing.get(target_id) is d else None)

    async def _probe_target(self, target_id):
        await asyncio.sleep(0.05)
        if not self.active or not self.client.connected:
            return
        grant = await self._request_grant(target_id)
        if not isinstance(grant, dict) or not grant.get("supported"):
            if isinstance(grant, dict) and grant.get("offline"):
                return
            self.cooldowns[target_id] = self.loop.time() + 60.0
            self._record_route(
                target_id,
                "relay",
                "router does not support direct grants"
                if self.router_supports_direct is False
                else "peer does not advertise direct endpoint",
            )
            return
        ticket, ack, exp = grant.get("ticket"), grant.get("ack"), grant.get("exp")
        try:
            cert_sha256 = normalize_cert_sha256(grant.get("cert_sha256"))
        except ValueError:
            self.cooldowns[target_id] = self.loop.time() + 60.0
            self._record_route(target_id, "relay", "peer missing cert_sha256")
            return
        own_port = self.listen_ports[0] if self.listen_ports else 0
        candidates = rank_direct_candidates(grant, self.local_ips, own_port)
        if not (
            isinstance(ticket, str)
            and isinstance(ack, str)
            and type(exp) is int
            and candidates
        ):
            self.cooldowns[target_id] = self.loop.time() + 60.0
            self._record_route(target_id, "relay", "no reachable direct candidates")
            return

        winner = []
        dial_errors = []
        found = asyncio.Event()

        async def try_one(idx, host, port):
            if idx:
                await asyncio.sleep(0.06 * idx)
            if winner or not self.active or not self.client.connected:
                return
            url = "wss://{0}:{1}{2}".format(host, port, PEER_DIRECT_PATH)
            try:
                ws = await self._dial_direct_url(
                    url, ticket, ack, cert_sha256, open_timeout=DIRECT_OPEN_TIMEOUT
                )
            except asyncio.CancelledError:
                raise
            except (ValueError, InvalidHandshake):
                dial_errors.append((host, "direct TLS handshake failed"))
                return
            except (asyncio.TimeoutError, TimeoutError):
                dial_errors.append((host, "direct dial timed out"))
                return
            except OSError:
                dial_errors.append((host, "direct connection refused"))
                return
            except Exception:
                dial_errors.append((host, "direct dial timed out"))
                return
            if winner or not self.active or not self.client.connected:
                await _quiet_close(ws)
                return
            winner.append((url, ws))
            found.set()

        tasks = [asyncio.create_task(try_one(i, h, p)) for i, (h, p) in enumerate(candidates)]
        all_done = asyncio.gather(*tasks, return_exceptions=True)
        wait_found = asyncio.create_task(found.wait())
        try:
            await asyncio.wait(
                [all_done, wait_found],
                timeout=DIRECT_PROBE_TIMEOUT,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            wait_found.cancel()
            for t in tasks:
                t.cancel()
            await asyncio.gather(wait_found, all_done, return_exceptions=True)

        if not winner:
            self.cooldowns[target_id] = self.loop.time() + 60.0
            all_reasons = [err for _host, err in dial_errors]
            has_remote = any(host != "127.0.0.1" for host, _port in candidates)
            reasons = (
                [err for host, err in dial_errors if host != "127.0.0.1"]
                if has_remote
                else all_reasons
            )
            if "direct TLS handshake failed" in all_reasons:
                reason = "direct TLS handshake failed"
            elif "direct connection refused" in reasons:
                reason = "direct connection refused"
            else:
                reason = "direct dial timed out"
            self._record_route(target_id, "relay", reason)
            return
        url, ws = winner[0]
        if not self.active or not self.client.connected:
            await _quiet_close(ws)
            return
        self.cooldowns.pop(target_id, None)
        self.grants[target_id] = {
            "url": url,
            "ticket": ticket,
            "ack": ack,
            "exp": exp,
            "cert_sha256": cert_sha256,
        }
        self._record_route(target_id, "direct")
        self.outbound_channels.add(ws)
        self.pools.setdefault(target_id, deque()).append((ws, exp))

    def pop_pooled(self, target_id):
        pool = self.pools.get(target_id)
        now = time.time()
        while pool:
            ws, exp = pool.popleft()
            if ws.open and now < exp - 15:
                return ws, exp
            self.outbound_channels.discard(ws)
            self.loop.create_task(_quiet_close(ws))
        return None, 0

    async def release(self, target_id, ws, exp, reusable):
        if reusable and self.active and self.client.connected and ws.open and time.time() < exp - 15:
            pool = self.pools.setdefault(target_id, deque())
            if len(pool) < 4:
                pool.append((ws, exp))
                return
        self.outbound_channels.discard(ws)
        await _quiet_close(ws)

    async def invalidate(self, target_id, reason="direct connection lost"):
        self.grants.pop(target_id, None)
        pool = self.pools.pop(target_id, None)
        if pool:
            stale = [ws for ws, _ in pool]
            for ws in stale:
                self.outbound_channels.discard(ws)
            await asyncio.gather(*(_quiet_close(ws) for ws in stale), return_exceptions=True)
        self.cooldowns[target_id] = self.loop.time() + 15.0
        if self.active and self.client.connected and reason:
            self._record_route(target_id, "relay", reason)


def _lock_for(client):
    lock = getattr(client, "_direct_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        client._direct_lock = lock
    return lock


async def ensure_direct_runtime(client):
    if not (client is not None and hasattr(client, "_connect") and hasattr(client, "_identity_key") and hasattr(client, "app")):
        return None
    from .client import router_client_loop

    loop = router_client_loop(client) or asyncio.get_running_loop()
    if asyncio.get_running_loop() is not loop:
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(ensure_direct_runtime(client), loop))
    async with _lock_for(client):
        cur = getattr(client, "_direct_runtime", None)
        if type(cur) is _DirectPeerRuntime and cur.active:
            return cur
        if cur is not None:
            client._direct_runtime = None
            await cur.close()
        rt = _DirectPeerRuntime(client, loop)
        await rt.start()
        client._direct_runtime = rt
        return rt


async def stop_direct_runtime(client):
    if client is None:
        return
    from .client import router_client_loop

    cur = getattr(client, "_direct_runtime", None)
    loop = getattr(cur, "loop", None) or router_client_loop(client) or asyncio.get_running_loop()
    if loop.is_running() and asyncio.get_running_loop() is not loop:
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(stop_direct_runtime(client), loop))
        return
    async with _lock_for(client):
        cur = getattr(client, "_direct_runtime", None)
        if cur is not None:
            client._direct_runtime = None
            await cur.close()


async def _relay_direct_http(ch, receive, send, on_ack, open_ack_timeout):
    from .client import _MAX_RETRY_BUFFER_BYTES

    ack_event = asyncio.Event()
    buffered = []
    buffered_bytes = 0
    pending_overflow = None
    committed = False
    request_done = False
    response_done = False
    disconnected = False

    async def requests():
        nonlocal buffered_bytes, pending_overflow, request_done, disconnected
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
                try:
                    await ch.send(encode({"type": "http.disconnect"}))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
                return
            if request_done:
                continue
            if not ack_event.is_set():
                body = message.get("body", b"")
                size = len(body) if isinstance(body, (bytes, bytearray)) else 0
                if buffered_bytes + size <= _MAX_RETRY_BUFFER_BYTES:
                    buffered.append(message)
                    buffered_bytes += size
                else:
                    # Do not stream past the replay buffer until open.ack confirms the peer accepted open.
                    pending_overflow = message
                    await ack_event.wait()
                    pending_overflow = None
            await send_event(ch.send, message)
            if not message.get("more_body", False):
                request_done = True

    async def responses():
        nonlocal committed, buffered_bytes, response_done
        first = decode(await asyncio.wait_for(ch.recv(), open_ack_timeout))
        if first.get("type") != "open.ack":
            raise ValueError("direct peer rejected opening")
        committed = True
        buffered.clear()
        buffered_bytes = 0
        on_ack()
        ack_event.set()
        while True:
            event = decode(await ch.recv())
            if event.get("type") not in {"http.response.start", "http.response.body"}:
                raise ValueError("invalid peer response event")
            await send(event)
            if event["type"] == "http.response.body" and not event.get("more_body", False):
                response_done = True
                return

    tasks = [asyncio.create_task(requests()), asyncio.create_task(responses())]
    exc_raised = None
    try:
        done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except BaseException as exc:
        exc_raised = exc
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    if exc_raised is not None:
        if not committed and not disconnected and hasattr(receive, "push_back"):
            replay = list(buffered)
            if pending_overflow is not None:
                replay.append(pending_overflow)
            if replay:
                receive.push_back(replay)
        raise exc_raised
    reusable = request_done and response_done and not disconnected
    return committed, reusable, disconnected


async def direct_peer_forward(client, target_node_id, scope, receive, send):
    from .client import _BufferedReceive

    rt = await ensure_direct_runtime(client)
    if rt is None or not rt.active or not client.connected:
        return False

    recv = receive if hasattr(receive, "push_back") else _BufferedReceive(receive)
    owns_recv = recv is not receive
    try:
        for attempt in (0, 1):
            ch, exp = rt.pop_pooled(target_node_id)
            reused = ch is not None
            if ch is None:
                grant = rt.grants.get(target_node_id)
                if grant is None or time.time() >= grant["exp"] - 15:
                    rt.grants.pop(target_node_id, None)
                    rt.maybe_probe(target_node_id)
                    return False
                try:
                    ch = await rt._dial_direct_url(
                        grant["url"],
                        grant["ticket"],
                        grant["ack"],
                        grant["cert_sha256"],
                    )
                except asyncio.CancelledError:
                    raise
                except (OSError, InvalidHandshake, ValueError, asyncio.TimeoutError):
                    await rt.invalidate(target_node_id)
                    return False
                exp = grant["exp"]
                rt.outbound_channels.add(ch)

            committed = reusable = False
            try:
                if not rt.active or not client.connected:
                    raise OSError("router tunnel is not connected")
                await ch.send(encode({"type": "open", "scope": scope}))

                def _on_ack():
                    nonlocal committed
                    committed = True
                    rt._record_route(target_node_id, "direct")

                committed, reusable, disconnected = await _relay_direct_http(
                    ch, recv, send, _on_ack, DIRECT_OPEN_ACK_TIMEOUT
                )
                if disconnected and not committed:
                    return True
                return True
            except asyncio.CancelledError:
                raise
            except (ConnectionClosed, OSError, InvalidHandshake, ValueError, asyncio.TimeoutError) as exc:
                if not committed:
                    if reused and attempt == 0:
                        continue
                    await rt.invalidate(target_node_id)
                    return False
                err = OSError("peer tunnel error ({0})".format(type(exc).__name__))
                err.committed = True
                raise err from exc
            finally:
                if ch is not None:
                    await rt.release(target_node_id, ch, exp, committed and reusable)
        return False
    finally:
        if owns_recv:
            await recv.close()
