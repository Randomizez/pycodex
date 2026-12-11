"""Router authentication and connection events."""

import ipaddress
import json
import logging
import os
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler

from pycodex.protocol import message_timestamp

from .protocol import is_loopback_host


class _PrivateRotatingHandler(RotatingFileHandler):
    def _open(self):
        def opener(path, flags):
            return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)

        stream = open(self.baseFilename, self.mode, encoding=self.encoding, opener=opener)
        if os.name == "posix":
            os.fchmod(stream.fileno(), 0o600)
        return stream


class RouterAudit:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    @contextmanager
    def rotating_file(self, path):
        handler = _PrivateRotatingHandler(path, maxBytes=1024 * 1024, backupCount=4, encoding="utf-8")
        previous = self.logger
        self.logger = logging.Logger(__name__, logging.INFO)
        self.logger.addHandler(handler)
        try:
            yield
        finally:
            self.logger = previous
            handler.close()

    def record(self, connection, event, outcome, **fields):
        level = logging.WARNING if outcome == "denied" else logging.INFO
        if not self.logger.isEnabledFor(level):
            return
        source = connection.client
        try:
            address = ipaddress.ip_address(source.host) if source else None
            ip = str(ipaddress.ip_address(address.packed)) if address is not None else None
        except ValueError:
            ip = None
        scheme = connection.scope["scheme"]
        record = {
            "time": message_timestamp(),
            "event": event,
            "outcome": outcome,
            "source_ip": ip,
            "loopback": is_loopback_host(ip) if ip is not None else None,
            "transport": scheme if scheme in ("http", "https", "ws", "wss") else None,
        }
        record.update((name, value) for name, value in fields.items() if value is not None)
        self.logger.log(level, json.dumps(record, separators=(",", ":")))

    def login(self, connection, status, reason, event="login"):
        failures = connection.scope.get("pycodex.login_failures")
        if reason is None and status >= 400:
            if status == 401:
                reason = "invalid_password"
            elif status == 403:
                reason = "lockout" if failures else "ip_blocked"
            else:
                reason = "invalid_request"
        self.record(
            connection, event, "accepted" if status == 200 else "denied",
            status=status, reason=reason, failures=failures,
        )
