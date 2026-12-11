"""Browser access checks for trusted devices sharing a router origin."""

import ipaddress
import re
import secrets
from urllib.parse import urlencode, urlsplit

from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse, RedirectResponse

from .protocol import agent_api_operation, is_loopback_host, route_path


def request_origin(connection):
    try:
        parsed = urlsplit("//" + connection.headers["host"])
        port = parsed.port
    except ValueError:
        raise HTTPException(400, "Invalid router host.")
    host = parsed.hostname
    if (
        not host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise HTTPException(400, "Invalid router host.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if len(host) > 253 or any(
            not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")
        ):
            raise HTTPException(400, "Invalid router host.")
    scheme = "https" if connection.scope["scheme"] in {"https", "wss"} else "http"
    suffix = "" if port in (None, 443 if scheme == "https" else 80) else ":" + str(port)
    authority = "[" + host + "]" if ":" in host else host
    return scheme + "://" + authority + suffix


class BrowserAccess:
    def __init__(self, router, app):
        self.router = router
        self.app = app
        self.management_app = CORSMiddleware(
            app, allow_origins=["null"], allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Pycodex-Router-Management"],
        )

    async def __call__(self, scope, receive, send):
        connection = HTTPConnection(scope)
        path = route_path(scope)
        management_login = scope["type"] == "http" and path == "/manage/login"
        management = scope["type"] == "http" and (
            path in {"/api/registration-key", "/api/nodes/order"}
            or re.fullmatch(r"/api/nodes/[^/]+/(?:verify|alias)", path) is not None
        )
        login = scope.get("method") == "POST" and (path == "/login" or management_login)
        operation = agent_api_operation(scope) if "authorization" in connection.headers else None
        device = None
        denial = "invalid_host"

        async def secured_send(message):
            if message["type"] == "http.response.start":
                status = message["status"]
                if login:
                    self.router.audit.login(
                        connection, status, denial, "management_login" if management_login else "login",
                    )
                elif operation is not None:
                    target = self.router.node_for_route(scope.get("path_params", {}).get("node_id"))
                    self.router.audit.record(
                        connection, "agent_api", "denied" if denial else "accepted",
                        status=status, reason=denial, method=scope["method"], operation=operation,
                        node_id=device.id if device else None,
                        target_node_id=target.id if target else None,
                    )
                message = dict(
                    message,
                    headers=list(message["headers"])
                    + [
                        (b"content-security-policy", b"frame-ancestors 'self'"),
                        (b"x-frame-options", b"SAMEORIGIN"),
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"permissions-policy", b"document-domain=()"),
                        (b"origin-agent-cluster", b"?1"),
                    ],
                )
            await send(message)

        try:
            origin = request_origin(connection)
            denial = None
            if connection.client.host in self.router.blocked_ips:
                denial = "ip_blocked"
                raise HTTPException(
                    403,
                    "Too many incorrect passwords. This IP is blocked "
                    "until the router restarts.",
                )
            if (management or management_login or path == "/manage") and (
                scope["scheme"] != "https" and not is_loopback_host(connection.client.host)
            ):
                denial = "insecure_transport"
                raise HTTPException(403, "Open the router over HTTPS to manage devices.")
            caller_origin = connection.headers.get("origin")
            isolated_management = (
                caller_origin == "null" and (management or management_login)
                and "cookie" not in connection.headers and "authorization" not in connection.headers
            )
            if caller_origin not in (None, origin) and not isolated_management:
                denial = "cross_origin"
                raise HTTPException(
                    403, "Cross-origin router requests are not allowed."
                )
            if operation is not None:
                device, denial = self.router.authenticate_agent(connection)
            scope["pycodex.agent_access"] = device is not None and denial is None
            if management:
                proof = connection.headers.get("x-pycodex-router-management", "").encode("utf-8")
                scope["pycodex.router_management"] = secrets.compare_digest(
                    proof, self.router.management_token.encode("ascii"),
                )
            app = self.management_app if isolated_management else self.app
            await app(scope, receive, secured_send)
        except HTTPException as exc:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await JSONResponse({"error": exc.detail}, exc.status_code)(
                    scope, receive, secured_send
                )


async def require_login(scope, receive, send):
    connection = HTTPConnection(scope)
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008})
    elif "/api/" in route_path(scope) or scope["method"] not in {"GET", "HEAD"}:
        await JSONResponse({"error": "authentication required"}, 401)(
            scope, receive, send
        )
    else:
        node_id = scope["path_params"]["node_id"]
        prefix = scope.get("root_path", "")
        root = prefix[: -len("/n/" + node_id)]
        target = prefix + route_path(scope)
        if connection.url.query:
            target += "?" + connection.url.query
        await RedirectResponse(
            root + "/login?" + urlencode({"next": target}), 303
        )(scope, receive, send)
