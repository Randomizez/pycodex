"""Direct peer-to-peer and browser shortcut with automatic fallback to router relay."""

import asyncio
from collections import deque
import ipaddress
import json
import re
import secrets
import socket
import time
import urllib.request
from urllib.parse import parse_qs, urlsplit

from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.legacy.client import connect

from .protocol import (
    BROWSER_DIRECT_COOKIE,
    BROWSER_HANDOFF_PATH,
    BROWSER_PING_PATH,
    PEER_DIRECT_ACK_HEADER,
    PEER_DIRECT_PATH,
    decode,
    direct_ticket_ack,
    encode,
    external_call_request,
    issue_browser_session,
    issue_browser_ticket,
    normalize_direct_ip,
    peer_profile_request,
    request_scope,
    send_event,
    verify_browser_session,
    verify_browser_ticket,
    verify_direct_ticket,
)

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
DIRECT_PORT_CANDIDATES = tuple(range(6001, 6017))
_ENTRY_PATH_RE = re.compile(r"^/(?:w/[A-Za-z0-9_-]+/?)?$")
_PING_CORS_HEADERS = [
    (b"access-control-allow-origin", b"*"),
    (b"access-control-allow-methods", b"GET, OPTIONS"),
    (b"access-control-allow-private-network", b"true"),
    (b"cache-control", b"no-store"),
]
_PROBE_TEMPLATE = """<!doctype html><meta charset="utf-8"><title>Connecting…</title><script>
(function(){
  var cfg = __CFG__;
  var failKey = "pycodex:nodirect:" + cfg.id, done = false, ctrls = [], pending = cfg.addrs.length;
  function fallback() {
    var u = new URL(location.href); u.searchParams.set("_direct", "0"); location.replace(u.toString());
  }
  try { if (Number(sessionStorage.getItem(failKey)) > Date.now() - 60000) return fallback(); } catch (e) {}
  function finish(addr) {
    if (done) return;
    done = true;
    ctrls.forEach(function(c) { c.abort(); });
    if (!addr) { try { sessionStorage.setItem(failKey, String(Date.now())); } catch (e) {} return fallback(); }
    location.replace("http://" + addr + ":" + cfg.port + cfg.handoff
      + "?ticket=" + encodeURIComponent(cfg.ticket) + "&next=" + encodeURIComponent(cfg.next) + location.hash);
  }
  if (!pending) return finish(null);
  var timer = setTimeout(function() { finish(null); }, 600);
  cfg.addrs.forEach(function(addr) {
    var c = new AbortController(); ctrls.push(c);
    fetch("http://" + addr + ":" + cfg.port + cfg.ping, {mode: "cors", cache: "no-store", signal: c.signal})
      .then(function(r) { return r.ok ? r.json() : null; })
      .then(function(d) {
        if (d && d.node_id === cfg.id) { clearTimeout(timer); finish(addr); }
        else if (--pending === 0) { clearTimeout(timer); finish(null); }
      })
      .catch(function() { if (--pending === 0) { clearTimeout(timer); finish(null); } });
  });
})();
</script>"""


def _bind_direct_socket(port_candidates=DIRECT_PORT_CANDIDATES, preferred_port=None):
    rest = [p for p in port_candidates if p != preferred_port]
    secrets.SystemRandom().shuffle(rest)
    head = [preferred_port] if type(preferred_port) is int and preferred_port > 0 else []
    for port in head + rest + [0]:
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", port))
            sock.listen(128)
            sock.setblocking(False)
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


def discover_observed_ip(api_url, identity_key, node_id, node_name):
    if not api_url:
        return False, None
    req = urllib.request.Request(
        api_url.rstrip("/") + "/api/workspaces",
        headers={"Authorization": "Bearer " + identity_key},
    )
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=2.0) as resp:
            if resp.status != 200:
                return False, None
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False, None
    prefix = str(node_name) + "/"
    for item in payload.get("nodes") or ():
        if isinstance(item, dict) and item.get("id") == node_id:
            label = item.get("name", "")
            if isinstance(label, str) and label.startswith(prefix) and ":" in label:
                addr = normalize_direct_ip(label[len(prefix) :].rsplit(":", 1)[0].strip("[]"))
                if addr is not None and addr.version == 4:
                    return True, addr.compressed
            return True, None
    return False, None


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


class _AsgiServerWS:
    def __init__(self, receive, send):
        self._receive, self._send, self.open = receive, send, True

    async def recv(self):
        msg = await self._receive()
        if msg["type"] == "websocket.disconnect":
            self.open = False
            raise ConnectionClosed(None, None)
        text = msg.get("text")
        return text if text is not None else msg.get("bytes", b"")

    async def send(self, data):
        if not self.open:
            raise ConnectionClosed(None, None)
        await self._send({"type": "websocket.send", "bytes" if isinstance(data, bytes) else "text": data})

    async def close(self, code=1000):
        if not self.open:
            return
        self.open = False
        try:
            await self._send({"type": "websocket.close", "code": code})
        except asyncio.CancelledError:
            raise
        except Exception:
            pass


def _bearer(auth):
    return auth[7:].strip() if len(auth) > 7 and auth[:7].lower() == "bearer " else ""


def _clean_next_path(val):
    ok = isinstance(val, str) and val.startswith("/") and not val.startswith("//") and "\\" not in val
    return val if ok and all(32 <= ord(c) != 127 for c in val) else "/"


def _same_http_origin(hdrs):
    origin = hdrs.get(b"origin")
    host = hdrs.get(b"host", b"")
    return origin is None or (bool(host) and origin.lower() == b"http://" + host.lower())


def _cookie_tokens(cookie_bytes, name):
    if not cookie_bytes:
        return ()
    parts = [p.strip().partition("=") for p in cookie_bytes.decode("latin-1").split(";")]
    return [val for key, sep, val in parts if sep and key == name and val]


async def _send_http(send, status, body=b"", headers=()):
    hdrs = [(b"content-length", str(len(body)).encode("ascii"))] + list(headers)
    await send({"type": "http.response.start", "status": status, "headers": hdrs})
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _quiet_close(ws, code=1000):
    try:
        await ws.close(code=code)
    except asyncio.CancelledError:
        raise
    except Exception:
        pass


class _DirectPeerRuntime:
    def __init__(self, client, loop):
        self.client = client
        self.loop = loop
        self.active = False
        self.server = None
        self._server_state = None
        self._base_app = None
        self.listen_ports = ()
        self.local_ips = []
        self.observed_ip = None
        self._observed_checked = False
        self._observed_retry_at = 0.0
        self._used_nonces = {}
        self.direct_info = None
        self.inbound_channels = set()
        self.outbound_channels = set()
        self.pools = {}
        self.grants = {}
        self.cooldowns = {}
        self.probing = {}
        self.router_supports_direct = None
        self._advertise_task = None
        self._hook = _DisconnectHook(self._on_disconnect)

    async def start(self):
        import uvicorn

        self.active = True
        self._base_app = getattr(self.client, "_direct_base_app", self.client.app)
        self.client._direct_base_app = self._base_app
        self.client.app = self._tunnel_app
        try:
            self.local_ips = await self.loop.run_in_executor(
                None, discover_local_ips, getattr(self.client, "control_url", None)
            )
            sock = _bind_direct_socket(preferred_port=getattr(self.client, "_preferred_direct_port", None))
            if sock is not None:
                try:
                    port = int(sock.getsockname()[1])
                    cfg = uvicorn.Config(
                        self._asgi, loop="asyncio", ws="websockets", interface="asgi3",
                        lifespan="off", access_log=False, log_config=None, proxy_headers=False,
                        ws_max_size=32 * 1024 * 1024,
                        ws_ping_interval=20.0, ws_ping_timeout=20.0,
                    )
                    cfg.load()
                    state = uvicorn.server.ServerState()
                    self._server_state = state
                    self.server = await self.loop.create_server(
                        lambda: cfg.http_protocol_class(config=cfg, server_state=state, app_state={}),
                        sock=sock,
                    )
                    self.listen_ports = (port,)
                    self.client._preferred_direct_port = port
                    self.direct_info = {"port": port, "addrs": self.local_ips}
                except OSError:
                    sock.close()
            self.client.direct_ports = self.listen_ports
            if isinstance(getattr(self.client, "_channels", None), set):
                self.client._channels.add(self._hook)
            self._advertise_task = self.loop.create_task(self._advertise_loop())
        except BaseException:
            await self.close()
            raise

    async def _ensure_observed_ip(self):
        now = time.time()
        api_url = getattr(self.client, "api_url", None)
        if self._observed_checked or now < self._observed_retry_at or not api_url:
            return
        self._observed_retry_at = now + 10.0
        ok, ip = await self.loop.run_in_executor(
            None, discover_observed_ip, api_url, self.client._identity_key,
            self.client.node_id, getattr(self.client, "name", ""),
        )
        if ok:
            self._observed_checked, self.observed_ip = True, ip

    async def _tunnel_app(self, scope, receive, send):
        path = scope.get("path", "")
        if (
            self.active and self.client.connected and self.listen_ports
            and scope.get("type") == "http" and scope.get("method") == "GET" and scope.get("scheme") == "http"
            and not scope.get("pycodex.agent_access") and not scope.get("pycodex.peer_access")
            and _ENTRY_PATH_RE.fullmatch(path) is not None
        ):
            hdrs = {
                k.lower(): v.decode("latin-1").strip().lower()
                for k, v in scope.get("headers", ())
                if k.lower() in (b"accept", b"sec-fetch-dest")
            }
            qs = scope.get("query_string", b"").decode("latin-1")
            if (
                "text/html" in hdrs.get(b"accept", "")
                and hdrs.get(b"sec-fetch-dest", "document") == "document"
                and parse_qs(qs, keep_blank_values=True).get("_direct") != ["0"]
            ):
                await self._ensure_observed_ip()
                addrs = []
                for item in [self.observed_ip] + list(self.local_ips) + ["127.0.0.1"]:
                    if item and item not in addrs:
                        addrs.append(item)
                await receive()
                cfg = json.dumps({
                    "id": self.client.node_id,
                    "port": self.listen_ports[0],
                    "addrs": addrs,
                    "ticket": issue_browser_ticket(self.client.node_id, int(time.time()) + 30, self.client._identity_key),
                    "next": _clean_next_path(scope["path"] + ("?" + qs if qs else "")),
                    "ping": BROWSER_PING_PATH,
                    "handoff": BROWSER_HANDOFF_PATH,
                }, separators=(",", ":")).replace("<", "\\u003c")
                await _send_http(
                    send, 200, _PROBE_TEMPLATE.replace("__CFG__", cfg).encode("utf-8"),
                    [(b"content-type", b"text/html; charset=utf-8"), (b"cache-control", b"no-store")],
                )
                return
        await self._base_app(scope, receive, send)

    async def _asgi(self, scope, receive, send):
        if not self.active:
            cur = getattr(self.client, "_direct_runtime", None)
            if cur is not None and cur is not self and getattr(cur, "active", False):
                await cur._asgi(scope, receive, send)
                return
            if scope["type"] == "websocket":
                await receive()
                await send({"type": "websocket.close", "code": 1013})
            elif scope["type"] == "http":
                await _send_http(send, 503)
            return

        path = scope.get("path", "")
        if path == PEER_DIRECT_PATH:
            if scope["type"] != "websocket":
                await _send_http(send, 426)
                return
            await receive()
            hdrs = {k.lower(): v for k, v in scope.get("headers", ())}
            if b"origin" in hdrs or b"sec-fetch-site" in hdrs:
                await send({"type": "websocket.close", "code": 1008})
                return
            if not self.client.connected or len(self.inbound_channels) >= 64:
                await send({"type": "websocket.http.response.start", "status": 503, "headers": []})
                await send({"type": "websocket.http.response.body", "body": b""})
                return
            tok = _bearer(hdrs.get(b"authorization", b"").decode("latin-1"))
            verified = verify_direct_ticket(tok, self.client._identity_key, self.client.node_id, time.time())
            if verified is None:
                await send({"type": "websocket.close", "code": 1008})
                return
            ack = direct_ticket_ack(tok, self.client._identity_key)
            await send({
                "type": "websocket.accept",
                "headers": [(PEER_DIRECT_ACK_HEADER.encode("ascii"), ack.encode("ascii"))],
            })
            await self._handle_inbound(_AsgiServerWS(receive, send), verified)
            return

        if scope["type"] == "http" and path == BROWSER_PING_PATH:
            if not self.client.connected:
                await _send_http(send, 503, b"", _PING_CORS_HEADERS)
            elif scope.get("method", "GET") == "OPTIONS":
                await _send_http(send, 204, b"", _PING_CORS_HEADERS)
            elif scope.get("method", "GET") != "GET":
                await _send_http(send, 405, b"", _PING_CORS_HEADERS)
            else:
                body = json.dumps({"node_id": self.client.node_id}).encode("ascii")
                await _send_http(send, 200, body, [(b"content-type", b"application/json")] + _PING_CORS_HEADERS)
            return

        if scope["type"] == "http" and path == BROWSER_HANDOFF_PATH:
            if not self.client.connected or scope.get("method") != "GET":
                await _send_http(send, 403)
                return
            params = parse_qs(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True)
            now = time.time()
            nonce = verify_browser_ticket(
                (params.get("ticket") or [""])[0], self.client._identity_key, self.client.node_id, now
            )
            for k, exp in list(self._used_nonces.items()):
                if exp <= now:
                    self._used_nonces.pop(k, None)
            if nonce is None or nonce in self._used_nonces:
                await _send_http(send, 403)
                return
            if len(self._used_nonces) >= 512:
                self._used_nonces.pop(next(iter(self._used_nonces)))
            self._used_nonces[nonce] = now + 60.0
            cookie_name = "{0}_{1}".format(BROWSER_DIRECT_COOKIE, self.client.node_id[:8])
            session_tok = issue_browser_session(self.client.node_id, int(now) + 604800, self.client._identity_key)
            cookie = "{0}={1}; Path=/; Max-Age=604800; HttpOnly; SameSite=Lax".format(
                cookie_name, session_tok
            ).encode("ascii")
            next_path = _clean_next_path((params.get("next") or ["/"])[0])
            await _send_http(send, 303, b"", [
                (b"location", next_path.encode("latin-1")),
                (b"set-cookie", cookie),
                (b"cache-control", b"no-store"),
                (b"referrer-policy", b"no-referrer"),
            ])
            return

        hdrs = {k.lower(): v for k, v in scope.get("headers", ())}
        now = time.time()
        cookie_name = "{0}_{1}".format(BROWSER_DIRECT_COOKIE, self.client.node_id[:8])
        authed = self.client.connected and _same_http_origin(hdrs) and (
            external_call_request(scope)
            or any(
                verify_browser_session(tok, self.client._identity_key, self.client.node_id, now)
                for tok in _cookie_tokens(hdrs.get(b"cookie"), cookie_name)
            )
        )
        if not authed:
            if scope["type"] == "websocket":
                await receive()
                await send({"type": "websocket.close", "code": 1008})
            elif scope["type"] == "http":
                await _send_http(
                    send, 403, b'{"error":"direct session authentication required"}',
                    [(b"content-type", b"application/json"), (b"cache-control", b"no-store")],
                )
            return

        clean_scope = dict(scope, **{"pycodex.agent_access": False, "pycodex.peer_access": False})
        if scope["type"] != "http":
            await self._base_app(clean_scope, receive, send)
            return

        async def secured_send(message):
            if message["type"] == "http.response.start":
                existing = {k.lower() for k, _ in message.get("headers", ())}
                extra = []
                if b"x-frame-options" not in existing:
                    extra.append((b"x-frame-options", b"SAMEORIGIN"))
                if b"content-security-policy" not in existing:
                    extra.append((b"content-security-policy", b"frame-ancestors 'self'"))
                if extra:
                    message = dict(message, headers=list(message.get("headers", ())) + extra)
            await send(message)

        await self._base_app(clean_scope, receive, secured_send)

    async def _handle_inbound(self, ws, verified):
        _caller_id, exp = verified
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
            await self._base_app(clean_scope, receive, send)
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
        self.observed_ip = None
        self._observed_checked = False
        self._observed_retry_at = 0.0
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
        conns = tuple(self.outbound_channels) + tuple(self.inbound_channels)
        self.outbound_channels.clear()
        self.inbound_channels.clear()
        if conns:
            await asyncio.gather(*(_quiet_close(c) for c in conns), return_exceptions=True)

    async def close(self):
        if not self.active:
            return
        self.active = False
        if getattr(self.client, "app", None) is self._tunnel_app and self._base_app is not None:
            self.client.app = self._base_app
        if isinstance(getattr(self.client, "_channels", None), set):
            self.client._channels.discard(self._hook)
        if self._advertise_task is not None:
            self._advertise_task.cancel()
            await asyncio.gather(self._advertise_task, return_exceptions=True)
        await self._reset()
        state = self._server_state
        self._server_state = None
        if state is not None:
            for conn in list(state.connections):
                conn.shutdown()
        if self.server is not None:
            srv = self.server
            self.server = None
            srv.close()
            if not getattr(state, "tasks", None):
                await srv.wait_closed()
        self.listen_ports = self.client.direct_ports = ()

    async def _dial_direct_url(self, url, ticket, expected_ack, open_timeout=0.8):
        ws = await connect(
            url,
            extra_headers={"Authorization": "Bearer " + ticket},
            open_timeout=open_timeout,
            close_timeout=1.0,
            ping_interval=20,
            ping_timeout=20,
            max_size=32 * 1024 * 1024,
            max_queue=4,
            compression=None,
        )
        try:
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
        if (
            not self.active
            or not self.client.connected
            or support is False
            or target_id in self.probing
            or self.loop.time() < self.cooldowns.get(target_id, 0.0)
        ):
            return
        task = self.loop.create_task(self._probe_target(target_id))
        self.probing[target_id] = task
        task.add_done_callback(lambda d: self.probing.pop(target_id, None) if self.probing.get(target_id) is d else None)

    async def _probe_target(self, target_id):
        await asyncio.sleep(0.15)
        if not self.active or not self.client.connected:
            return
        grant = await self._request_grant(target_id)
        if not isinstance(grant, dict) or not grant.get("supported"):
            self.cooldowns[target_id] = self.loop.time() + 60.0
            return
        ticket, ack, exp = grant.get("ticket"), grant.get("ack"), grant.get("exp")
        own_port = self.listen_ports[0] if self.listen_ports else 0
        candidates = rank_direct_candidates(grant, self.local_ips, own_port)
        if not (isinstance(ticket, str) and isinstance(ack, str) and type(exp) is int and candidates):
            self.cooldowns[target_id] = self.loop.time() + 60.0
            return

        winner = []
        found = asyncio.Event()

        async def try_one(idx, host, port):
            if idx:
                await asyncio.sleep(0.06 * idx)
            if winner or not self.active or not self.client.connected:
                return
            url = "ws://{0}:{1}{2}".format(host, port, PEER_DIRECT_PATH)
            try:
                ws = await self._dial_direct_url(url, ticket, ack, 0.8)
            except asyncio.CancelledError:
                raise
            except Exception:
                return
            if winner or not self.active or not self.client.connected:
                await _quiet_close(ws)
                return
            winner.append((url, ws))
            found.set()

        tasks = [asyncio.create_task(try_one(i, h, p)) for i, (h, p) in enumerate(candidates)]
        wait_found = asyncio.create_task(found.wait())
        try:
            await asyncio.wait([asyncio.gather(*tasks, return_exceptions=True), wait_found], timeout=2.0, return_when=asyncio.FIRST_COMPLETED)
        finally:
            wait_found.cancel()
            for t in tasks:
                t.cancel()
            await asyncio.gather(wait_found, *tasks, return_exceptions=True)

        if not winner:
            self.cooldowns[target_id] = self.loop.time() + 60.0
            return
        url, ws = winner[0]
        if not self.active or not self.client.connected:
            await _quiet_close(ws)
            return
        self.cooldowns.pop(target_id, None)
        self.grants[target_id] = {"url": url, "ticket": ticket, "ack": ack, "exp": exp}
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

    async def invalidate(self, target_id):
        self.grants.pop(target_id, None)
        pool = self.pools.pop(target_id, None)
        if pool:
            stale = [ws for ws, _ in pool]
            for ws in stale:
                self.outbound_channels.discard(ws)
            await asyncio.gather(*(_quiet_close(ws) for ws in stale), return_exceptions=True)
        self.cooldowns[target_id] = self.loop.time() + 15.0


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


async def direct_peer_forward(client, target_node_id, scope, receive, send):
    from .client import _relay_client_http

    rt = await ensure_direct_runtime(client)
    if rt is None or not rt.active or not client.connected:
        return False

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
                ch = await rt._dial_direct_url(grant["url"], grant["ticket"], grant["ack"])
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
            if decode(await asyncio.wait_for(ch.recv(), 2.0)).get("type") != "open.ack":
                raise ValueError("direct peer rejected opening")
            committed = True
            _buf, _started, reusable = await _relay_client_http(ch, receive, send, send_disconnect=True)
            return True
        except asyncio.CancelledError:
            raise
        except (ConnectionClosed, OSError, InvalidHandshake, ValueError, asyncio.TimeoutError) as exc:
            if not committed:
                if reused and attempt == 0:
                    continue
                await rt.invalidate(target_node_id)
                return False
            raise OSError("peer tunnel error ({0})".format(type(exc).__name__)) from exc
        finally:
            if ch is not None:
                await rt.release(target_node_id, ch, exp, committed and reusable)
    return False
