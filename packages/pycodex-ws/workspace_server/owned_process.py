import asyncio
import os
import secrets
import socket
import sys
import tempfile
import threading
from contextlib import AsyncExitStack, ExitStack

from .agent_access import AGENT_TOKEN_HEADER, AgentSocketAccess
from .reloader import (
    preflight_check,
    purge_reloadable_modules,
    restore_modules,
    upgrade_packages,
)


class ReloadableApp:
    """Fixed ASGI entry that restarts the workspace app on freshly imported code.

    The shell also owns the optional router tunnel so a reload keeps the node
    connected; router request handling stays in the reloadable app.
    """

    def __init__(self, build, router_factory=None):
        self.build = build
        self.app = build()
        self.state = {}
        self.router_factory = router_factory
        self.router = None
        self._lifespan = None
        self._lock = None
        self._router_lock = None
        self._router_swap_task = None
        self._shutting_down = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "lifespan":
            await AgentSocketAccess(self.app)(scope, receive, send)
            return
        self._lock = asyncio.Lock()
        self._router_lock = asyncio.Lock()
        self._shutting_down = False
        await receive()
        try:
            await self._start(self.app)
            if self.router is not None:
                await self.router.start()
        except BaseException as exc:
            await send({"type": "lifespan.startup.failed", "message": str(exc)})
            raise
        await send({"type": "lifespan.startup.complete"})
        await receive()
        try:
            if self._router_swap_task is not None:
                await asyncio.gather(self._router_swap_task, return_exceptions=True)
                self._router_swap_task = None
            async with self._router_lock:
                self._shutting_down = True
                if self.router is not None:
                    await self.router.close()
            async with self._lock:
                if self._lifespan is not None:
                    await self._lifespan.aclose()
                    self._lifespan = None
        except BaseException as exc:
            await send({"type": "lifespan.shutdown.failed", "message": str(exc)})
            raise
        await send({"type": "lifespan.shutdown.complete"})

    async def current_app(self, scope, receive, send):
        await self.app(scope, receive, send)

    def router_inventory(self, include_sessions=False):
        callback = self.app.state.router_inventory
        if include_sessions:
            try:
                return callback(include_sessions=True)
            except TypeError:
                return callback()
        return callback()

    async def _start(self, app):
        for name, value in self.state.items():
            setattr(app.state, name, value)
        app.state.router_client = self.router
        app.state.reload = self.reload
        self.app = app
        lifespan = AsyncExitStack()
        await lifespan.enter_async_context(app.router.lifespan_context(app))
        self._lifespan = lifespan

    async def _swap_router(self, after_task=None):
        if after_task is not None:
            await asyncio.gather(after_task, return_exceptions=True)
        if self._router_lock is None:
            self._router_lock = asyncio.Lock()
        async with self._router_lock:
            if (
                self._shutting_down
                or self._lifespan is None
                or self.router is None
                or self.router_factory is None
            ):
                return
            old_router = self.router
            new_router = self.router_factory()
            await old_router.close()
            try:
                await new_router.start()
            except BaseException:
                await new_router.close()
                await old_router.start()
                self.router = old_router
                self.app.state.router_client = old_router
                if after_task is None:
                    raise
                return
            self.router = new_router
            self.app.state.router_client = new_router

    async def reload(self, upgrade=None):
        """Restart like a new process after active turns finish naturally."""
        async with self._lock:
            if upgrade is not None:
                await upgrade_packages(upgrade)
            try:
                await preflight_check()
            except RuntimeError as exc:
                if upgrade is None:
                    raise
                raise RuntimeError(
                    "the upgrade is installed but was not loaded: {0}".format(exc)
                ) from exc
            want_router_reload = (
                self.router is not None and self.router_factory is not None
            )
            current_task = asyncio.current_task()
            in_band = want_router_reload and current_task in getattr(
                self.router, "_requests", ()
            )
            await self.app.state.drain()
            await self._lifespan.aclose()
            self._lifespan = None
            purged = purge_reloadable_modules()
            try:
                await self._start(self.build())
            except BaseException:
                if self._lifespan is not None:
                    await self._lifespan.aclose()
                    self._lifespan = None
                restore_modules(purged)
                await self._start(self.build())
                raise
            if want_router_reload and in_band:
                self._router_swap_task = asyncio.create_task(
                    self._swap_router(after_task=current_task)
                )
        if want_router_reload and not in_band:
            await self._swap_router()


def _configure_agent_access(state, cleanup, listener):
    directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="pyco-agent-"))
    token = secrets.token_urlsafe(32)
    header_path = os.path.join(directory, "api.header")
    descriptor = os.open(header_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii", newline="\n") as handle:
        handle.write("{0}: {1}\n".format(AGENT_TOKEN_HEADER, token))
    bound_host = listener.getsockname()[0]
    state["agent_local_hosts"] = (
        () if bound_host in {"0.0.0.0", "::", ""} else (bound_host,)
    )
    state["agent_auth_token"] = token
    state["agent_header_path"] = header_path


def _wait_for_owner_eof(input_fd):
    if sys.platform == "win32":
        import _winapi
        import msvcrt

        # A blocking CRT _read holds the descriptor lock until input arrives.
        handle = msvcrt.get_osfhandle(input_fd)
        terminal = os.isatty(input_fd)
        while True:
            try:
                data, _ = _winapi.ReadFile(handle, 4096)
            except BrokenPipeError:
                return
            if not data or (terminal and data.startswith(b"\x1a")):
                return
    else:
        # Avoid holding a buffered stdin lock across interpreter shutdown.
        while os.read(input_fd, 4096):
            pass


def run_owned_server(
    build, host, port, input_fd, listen_to=None, workspaces=(), identity_key=None,
):
    """Keep a reloadable server alive while its launching process holds stdin open."""
    import uvicorn
    from pycodex.utils.session_persist import resolve_codex_home

    owner_closed = threading.Event()

    def watch_owner():
        _wait_for_owner_eof(input_fd)
        owner_closed.set()

    class OwnedServer(uvicorn.Server):
        async def on_tick(self, counter):
            # Check after startup so even an early EOF goes through shutdown.
            if owner_closed.is_set():
                self.should_exit = True
            return await super().on_tick(counter)

    with ExitStack() as cleanup:
        if input_fd == 0:
            # Only the watcher owns the launcher pipe. This also isolates children
            # created by Python cells or libraries that inherit standard handles.
            inheritable = os.get_inheritable(0)
            input_fd = os.dup(0)
            cleanup.callback(os.close, input_fd)
            # Windows can return an inheritable duplicate of a standard handle.
            os.set_inheritable(input_fd, False)
            with open(os.devnull, "rb") as empty:
                os.dup2(empty.fileno(), 0)
            cleanup.callback(os.dup2, input_fd, 0, inheritable=inheritable)

        watcher = threading.Thread(target=watch_owner, name="workspace-owner", daemon=True)
        watcher.start()
        shell = ReloadableApp(build)
        server = OwnedServer(uvicorn.Config(
            shell, host=host, port=port, loop="asyncio",
        ))
        listener = server.config.bind_socket()
        cleanup.callback(listener.close)
        local_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        if ":" in local_host:
            local_host = "[" + local_host + "]"
        actual_port = listener.getsockname()[1]
        local_url = "http://{0}:{1}".format(local_host, actual_port)
        shell.state["local_api_url"] = local_url
        print("pycodex workspace listening on " + local_url, flush=True)
        for workspace in workspaces:
            print(
                "workspace {0}: state_path={1} work_dir={2} url={3}/w/{0}/".format(
                    workspace.workspace_id, workspace.state_path, workspace.work_dir, local_url,
                ),
                flush=True,
            )
        if listen_to:
            from importlib import import_module
            from pycodex_router.client import load_node_identity_key
            from .peer_profiles import node_identity_key_path

            node_key = identity_key
            workspace_config_path = getattr(
                shell.app.state, "workspace_config_path", None
            )
            if node_key is None and workspace_config_path is not None:
                codex_home = (
                    getattr(shell.app.state, "codex_home", None)
                    or resolve_codex_home()
                )
                node_key = load_node_identity_key(
                    node_identity_key_path(codex_home, workspace_config_path)
                )
            hostname = socket.gethostname()

            def make_router():
                nonlocal node_key
                existing = getattr(shell.router, "_identity_key", None)
                if existing is not None:
                    node_key = existing
                client_cls = import_module("pycodex_router.client").RouterClient
                client = client_cls(
                    shell.current_app,
                    listen_to,
                    hostname,
                    actual_port,
                    shell.router_inventory,
                    identity_key=node_key,
                )
                node_key = client._identity_key
                return client

            shell.router_factory = make_router
            shell.router = make_router()
        _configure_agent_access(shell.state, cleanup, listener)
        try:
            server.run(sockets=[listener])
        finally:
            shell.app.state.agent_header_path = None
            shell.app.state.agent_auth_token = None
            shell.app.state.agent_local_hosts = ()
