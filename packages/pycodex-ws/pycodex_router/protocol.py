"""Carry ASGI scopes and events over WebSocket connections."""

import base64
import hashlib
import hmac
import ipaddress
import json
import re
import secrets
from http.cookies import SimpleCookie
from urllib.parse import urlsplit, urlunsplit

PEER_DIRECT_PATH = "/tunnel/peer-direct"
PEER_DIRECT_ACK_HEADER = "X-Pycodex-Peer-Ack"
NODE_ID_RE = re.compile(r"^[a-z2-7]{52}$")
NODE_ROUTE_ID_RE = re.compile(r"^[a-z2-7]{5}(?:[a-z2-7]{47})?$")
_NODE_ID_RE = NODE_ID_RE


def normalize_api_url(value):
    """A public HTTP base URL, without credentials or request parameters."""
    try:
        if not isinstance(value, str) or any(
            char.isspace() or ord(char) < 32 or char in "\\?#" for char in value
        ):
            raise ValueError()
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError()
        parsed.port
    except ValueError:
        raise ValueError(
            "API URL must be an http(s) URL without credentials, query or fragment"
        ) from None
    return value.rstrip("/")


def is_loopback_host(host):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def router_api_allows_credentials(url, control_url=None):
    parsed = urlsplit(url)
    if parsed.scheme == "https":
        return True
    # A plaintext exception refers to a local router, using a literal IP authority.
    return (
        parsed.scheme == "http"
        and re.fullmatch(r"(?:[0-9.]+|\[[0-9a-fA-F:.]+\])(?::[0-9]+)?", parsed.netloc) is not None
        and is_loopback_host(parsed.hostname)
        and (control_url is None or is_loopback_host(urlsplit(control_url).hostname))
    )


def normalize_router_api_url(value):
    url = normalize_api_url(value)
    if not router_api_allows_credentials(url):
        raise ValueError("Remote router Agent API URLs require HTTPS.")
    return url


def device_id(identity_key):
    if not isinstance(identity_key, str) or not re.fullmatch(
        "[0-9a-f]{64}", identity_key
    ):
        raise ValueError("invalid device identity key")
    digest = hashlib.sha256(bytes.fromhex(identity_key)).digest()
    return base64.b32encode(digest).decode("ascii").rstrip("=").lower()


def route_path(scope):
    path = scope["path"]
    root = scope.get("root_path", "")
    return path[len(root) :] if root and path.startswith(root + "/") else path


def agent_api_operation(scope):
    """Return the matching Agent API route template, without request-specific IDs."""
    if scope["type"] != "http":
        return None
    match = re.fullmatch(
        r"(?:/n/[a-z2-7]{5}(?:[a-z2-7]{47})?)?(?:/w/[^/]+)?/api/"
        r"(workspaces|sessions|sessions/[^/]+(?:/read)?|session|session/message|help|peer-nodes|peer-nodes/[a-z2-7]{5}(?:[a-z2-7]{47})?/profiles)",
        route_path(scope),
    )
    if match is None:
        return None
    endpoint = match.group(1)
    method = scope["method"]
    if endpoint == "session/message":
        return endpoint if method == "POST" else None
    if endpoint == "sessions":
        return endpoint if method in {"GET", "POST"} else None
    if endpoint.startswith("sessions/"):
        if endpoint.count("/") == 2:
            return "sessions/{id}/read" if method == "POST" else None
        return "sessions/{id}" if method == "DELETE" else None
    if endpoint.startswith("peer-nodes/"):
        endpoint = "peer-nodes/{id}/profiles"
    return endpoint if method == "GET" else None


def agent_api_request(scope):
    return agent_api_operation(scope) is not None


def external_call_request(scope):
    """Only the terminal exchange endpoint; its workspace validates the temporary token."""
    return (
        scope["type"] == "http"
        and scope["method"] in {"GET", "POST"}
        and re.fullmatch(r"(?:/w/[A-Za-z0-9_-]+)?/b/[^/]+", route_path(scope))
        is not None
    )


def trusted_agent_request(scope):
    # This flag comes only from the private socket or an authenticated tunnel
    # envelope, never from HTTP headers or the forwarded ASGI scope.
    return scope.get("pycodex.agent_access") is True and agent_api_request(scope)


_PEER_PROXY_METHODS = frozenset(
    ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")
)


def peer_profile_request(scope):
    """Peer-to-peer profile discovery and outbound HTTP proxy endpoints."""
    if scope["type"] != "http":
        return False
    path = route_path(scope)
    method = scope["method"]
    if path == "/api/peer-proxy":
        return method in _PEER_PROXY_METHODS
    if path == "/api/peer-profiles":
        return method == "GET"
    selector = r"(?:default|base|named/[A-Za-z0-9_-]+)"
    if re.fullmatch(r"/api/peer-profiles/" + selector, path):
        return method == "GET"
    return False


def trusted_peer_request(scope):
    return scope.get("pycodex.peer_access") is True and peer_profile_request(scope)


def direct_node_secret(identity_key):
    if not isinstance(identity_key, str) or not re.fullmatch(
        "[0-9a-f]{64}", identity_key
    ):
        raise ValueError("invalid device identity key")
    return hmac.new(
        bytes.fromhex(identity_key), b"pycodex-peer-direct-v1", hashlib.sha256
    ).digest()


def issue_direct_ticket(caller_id, target_id, exp, target_identity_key):
    if (
        not isinstance(caller_id, str)
        or not _NODE_ID_RE.fullmatch(caller_id)
        or not isinstance(target_id, str)
        or not _NODE_ID_RE.fullmatch(target_id)
        or caller_id == target_id
        or type(exp) is not int
        or exp <= 0
    ):
        raise ValueError("invalid peer direct ticket parameters")
    body = "{0}.{1}.{2}".format(caller_id, target_id, exp)
    mac = hmac.new(
        direct_node_secret(target_identity_key),
        ("dial:" + body).encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return body + "." + mac


def verify_direct_ticket(ticket, target_identity_key, expected_target_id, now):
    if not isinstance(ticket, str) or len(ticket) > 256:
        return None
    parts = ticket.split(".")
    if len(parts) != 4:
        return None
    caller_id, target_id, exp_text, mac = parts
    if (
        not _NODE_ID_RE.fullmatch(caller_id)
        or not _NODE_ID_RE.fullmatch(target_id)
        or target_id != expected_target_id
        or caller_id == target_id
        or not exp_text.isdigit()
        or not re.fullmatch("[0-9a-f]{64}", mac)
    ):
        return None
    exp = int(exp_text)
    if now >= exp:
        return None
    body = "{0}.{1}.{2}".format(caller_id, target_id, exp)
    expected_mac = hmac.new(
        direct_node_secret(target_identity_key),
        ("dial:" + body).encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not secrets.compare_digest(mac, expected_mac):
        return None
    return caller_id, exp


def direct_ticket_ack(ticket, target_identity_key, cert_sha256=None):
    payload = "ack:" + ticket
    if cert_sha256 is not None:
        payload += ":" + cert_sha256
    return hmac.new(
        direct_node_secret(target_identity_key),
        payload.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()


def normalize_direct_ip(host):
    if not isinstance(host, str) or not host or "%" in host:
        return None
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return None
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    if (
        addr.is_loopback
        or addr.is_unspecified
        or addr.is_multicast
        or addr.is_link_local
    ):
        return None
    return addr


def validate_direct_info(value):
    if (
        not isinstance(value, dict)
        or not {"port", "addrs"} <= set(value) <= {"port", "addrs", "cert_sha256"}
    ):
        raise ValueError("invalid router direct metadata")
    port = value["port"]
    raw_addrs = value["addrs"]
    if (
        type(port) is not int
        or not 1 <= port <= 65535
        or not isinstance(raw_addrs, list)
        or len(raw_addrs) > 16
    ):
        raise ValueError("invalid router direct metadata")
    addrs = []
    for item in raw_addrs:
        addr = normalize_direct_ip(item)
        if addr is None or addr.version != 4:
            raise ValueError("invalid router direct address")
        if addr.compressed not in addrs:
            addrs.append(addr.compressed)
    result = {"port": port, "addrs": addrs}
    raw_cert = value.get("cert_sha256")
    if raw_cert is not None:
        if not isinstance(raw_cert, str) or not re.fullmatch("[0-9a-f]{64}", raw_cert):
            raise ValueError("invalid router direct TLS fingerprint")
        result["cert_sha256"] = raw_cert
    return result


def validate_node_meta(value):
    if not isinstance(value, dict) or not set(value) <= {
        "version",
        "started_at",
        "direct_tls",
    }:
        raise ValueError("invalid router node metadata")
    result = {}
    if "version" in value:
        version = value["version"]
        if (
            not isinstance(version, str)
            or not 0 < len(version) <= 64
            or any(ord(ch) < 32 for ch in version)
        ):
            raise ValueError("invalid router node version")
        version.encode("utf-8")
        result["version"] = version
    if "started_at" in value:
        started_at = value["started_at"]
        if type(started_at) is not int or started_at < 0:
            raise ValueError("invalid router node started_at")
        result["started_at"] = started_at
    if "direct_tls" in value:
        if type(value["direct_tls"]) is not bool:
            raise ValueError("invalid router node direct_tls")
        result["direct_tls"] = value["direct_tls"]
    return result


def tunnel_url(target, endpoint):
    parsed = urlsplit(target if "://" in target else "ws://" + target)
    schemes = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}
    if (
        parsed.scheme not in schemes
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("router address must be a host:port or a ws(s) URL")
    # Accessing port also validates its syntax and range.
    parsed.port
    return urlunsplit(
        (
            schemes[parsed.scheme],
            parsed.netloc,
            parsed.path.rstrip("/") + "/tunnel/" + endpoint,
            "",
            "",
        )
    )


def parse_tunnel_target(target):
    """Separate registration key and optional TLS cert pin from the wire address."""
    try:
        has_scheme = "://" in target
        parsed = urlsplit(target if has_scheme else "ws://" + target)
        userinfo = parsed.username
        if not userinfo or parsed.password is not None:
            raise ValueError("invalid registration key")
        cert_sha256 = None
        if "." in userinfo:
            key, raw_pin = userinfo.split(".", 1)
            if not re.fullmatch("[0-9a-fA-F]{64}", raw_pin):
                raise ValueError("invalid TLS certificate pin")
            if parsed.scheme not in {"wss", "https"}:
                raise ValueError("TLS certificate pin requires wss:// or https://")
            cert_sha256 = raw_pin.lower()
        else:
            key = userinfo
        if not re.fullmatch("[1-9A-HJ-NP-Za-km-z]{1,22}", key):
            raise ValueError("invalid registration key")
        authority = parsed.netloc.rsplit("@", 1)[1]
        if not has_scheme and parsed.port is None:
            authority += ":6000"
        address = urlunsplit(
            (parsed.scheme, authority, parsed.path, parsed.query, parsed.fragment)
        )
        tunnel_url(address, "control")
    except ValueError:
        raise ValueError(
            "router address must be KEY@host[:port] or ws(s)://KEY[.pin]@host[:port], "
            "using the router-generated registration key"
        ) from None
    return address, key, cert_sha256


def parse_target(target):
    """Separate a registration key from an unpinned router address."""
    address, key, cert_sha256 = parse_tunnel_target(target)
    if cert_sha256 is not None:
        raise ValueError(
            "pinned router targets require parse_tunnel_target; "
            "router address must be KEY@host[:port] or ws(s)://KEY@host[:port], "
            "using the router-generated registration key"
        )
    return address, key


def encode(value):
    def binary(item):
        if isinstance(item, bytes):
            return {"__bytes__": base64.b64encode(item).decode("ascii")}
        raise TypeError("unsupported router message value")

    return json.dumps(value, default=binary, separators=(",", ":"), allow_nan=False)


def decode(payload):
    def binary(item):
        if set(item) == {"__bytes__"}:
            return base64.b64decode(item["__bytes__"], validate=True)
        return item

    def invalid_constant(value):
        raise ValueError("non-finite numbers are not valid router messages")

    value = json.loads(payload, object_hook=binary, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("router messages must be objects")
    return value


def request_scope(scope, preserve_headers=False):
    """Keep only the portable ASGI fields, with a path relative to the mount."""
    root = scope.get("root_path", "")
    path = scope["path"]
    raw_path = scope.get("raw_path", path.encode("utf-8"))
    if root and path.startswith(root + "/"):
        path = path[len(root) :]
        raw_root = root.encode("utf-8")
        if raw_path.startswith(raw_root + b"/"):
            raw_path = raw_path[len(raw_root) :]
    headers = []
    for name, value in scope["headers"]:
        if not isinstance(name, bytes) or not isinstance(value, bytes):
            raise TypeError("HTTP scope headers must be byte pairs")
        if name.lower() == b"x-pycodex-router-management":
            continue
        if not preserve_headers:
            if name.lower() in {b"authorization", b"proxy-authorization"}:
                continue
            if name.lower() == b"cookie":
                value = b"; ".join(
                    part.strip()
                    for part in value.split(b";")
                    if part.strip().split(b"=", 1)[0] == b"pycodex_ws_auth"
                )
        headers.append((name.lower(), value))
    result = {
        "type": scope["type"],
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": scope.get("http_version", "1.1"),
        "scheme": scope["scheme"],
        "path": path,
        "raw_path": raw_path,
        "root_path": root,
        "query_string": scope["query_string"],
        "headers": headers,
        "client": scope.get("client"),
        "server": scope.get("server"),
    }
    if scope["type"] == "http":
        result["method"] = scope["method"]
    else:
        result["subprotocols"] = scope.get("subprotocols", [])
    return result


def response_headers(headers, root, secure):
    result = []
    for name, value in headers:
        lower = name.lower()
        if lower.startswith(b"access-control-"):
            continue
        if lower == b"service-worker-allowed":
            result.append((name, (root + "/").encode("ascii")))
        elif lower == b"set-cookie":
            cookies = SimpleCookie()
            cookies.load(value.decode("latin-1"))
            if "pycodex_ws_auth" in cookies:
                cookie = cookies["pycodex_ws_auth"]
                cookie["domain"] = ""
                cookie["path"] = root + "/"
                cookie["secure"] = secure
                cookie["httponly"] = True
                cookie["samesite"] = "Lax"
                result.append((name, cookie.OutputString().encode("latin-1")))
        else:
            result.append((name, value))
    return result


async def send_event(send, message):
    """Chunk HTTP bodies; preserve WebSocket message boundaries."""
    body = message.get("body", b"")
    if message["type"] in {"http.request", "http.response.body"} and len(body) > 65536:
        for offset in range(0, len(body), 65536):
            chunk = dict(message)
            chunk["body"] = body[offset : offset + 65536]
            chunk["more_body"] = offset + 65536 < len(body) or message.get(
                "more_body", False
            )
            await send(encode(chunk))
    else:
        await send(encode(message))
