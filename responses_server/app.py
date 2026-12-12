import argparse
import asyncio
import json
import socket
import threading
import time
import typing
from dataclasses import replace
from typing import Iterator

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .config import CompatServerConfig
from .request_translation import InvalidAudioInput, UnsupportedIncommingFeature
from .server import PreparedResponse, ResponseServer
from .transport import OutcommingChatError


def _run_uvicorn_server(server) -> "None":
    asyncio.set_event_loop(asyncio.new_event_loop())
    server.run()


async def _http_exception_response(request: "Request", exc: "HTTPException"):
    return JSONResponse(
        {"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers
    )


def _format_sse_event(
    event_name: "typing.Union[str, None]", payload: "typing.Dict[str, object]"
) -> "bytes":
    if event_name is None:
        return b": keep-alive\n\n"
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {data}\n\n".encode("utf-8")


def _stream_events(
    response_server: "ResponseServer",
    prepared: "PreparedResponse",
    request_headers: "typing.Dict[str, str]",
) -> "Iterator[bytes]":
    try:
        event_iter = response_server.start_response_stream(
            prepared, request_headers
        )
        for event_name, payload in event_iter:
            yield _format_sse_event(event_name, payload)
    except OutcommingChatError as exc:
        error = {
            "message": str(exc),
        }
        error_type = getattr(exc, "error_type", None)
        if error_type:
            error["type"] = error_type
        if exc.error_code is not None:
            error["code"] = exc.error_code
        if exc.http_status is not None:
            error["http_status"] = exc.http_status
        yield _format_sse_event(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    "error": error,
                },
            },
        )


def build_parser() -> "argparse.ArgumentParser":
    parser = argparse.ArgumentParser(
        prog="python -m responses_server",
        description=(
            "Standalone localhost `/v1/responses` server that translates the "
            "Codex/Responses subset onto an outcomming `/v1/chat/completions` "
            "or `/v1/messages` backend."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--outcomming-base-url", required=True)
    parser.add_argument(
        "--outcomming-api",
        default="chat_completions",
        choices=["chat_completions", "messages"],
    )
    parser.add_argument("--outcomming-api-key-env", default=None)
    parser.add_argument("--model-provider", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    return parser


def run_server(config: "CompatServerConfig") -> "None":
    uvicorn.run(
        ManagedResponseServer.build_app(config),
        host=config.host,
        port=config.port,
        log_level="info",
    )


def launch_chat_completion_compat_server(
    base_url: "str",
    api_key_env: "typing.Union[str, None]" = None,
    model_provider: "typing.Union[str, None]" = None,
    outcomming_api: "str" = "chat_completions",
    http_headers: "typing.Union[typing.Dict[str, str], None]" = None,
):
    config = CompatServerConfig.from_base_url(
        base_url,
        api_key_env,
        outcomming_api=outcomming_api,
        model_provider=model_provider,
        http_headers=http_headers,
    )
    server = ManagedResponseServer(config)
    server.start()
    return server


class ManagedResponseServer:
    @staticmethod
    def build_app(
        config: "CompatServerConfig",
        session_store=None,
        stream_router=None,
    ) -> "Starlette":
        response_server = ResponseServer(
            config,
            session_store=session_store,
            stream_router=stream_router,
        )

        async def health(request: "Request"):
            return JSONResponse({"ok": True})

        async def list_models(request: "Request"):
            try:
                return JSONResponse(response_server.list_models())
            except OutcommingChatError as exc:
                return JSONResponse(
                    {"error": {"message": str(exc)}},
                    status_code=502,
                )

        async def responses(request: "Request"):
            try:
                request_body = await request.json()
            except Exception as exc:
                return JSONResponse(
                    {"error": {"message": f"invalid JSON body: {exc}"}},
                    status_code=400,
                )
            if not isinstance(request_body, dict):
                return JSONResponse(
                    {"error": {"message": "request body must be a JSON object"}},
                    status_code=400,
                )

            request_headers = {
                str(key).lower(): str(value) for key, value in request.headers.items()
            }
            try:
                prepared = await run_in_threadpool(response_server.prepare_response, request_body)
            except InvalidAudioInput as exc:
                return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
            except UnsupportedIncommingFeature as exc:
                return JSONResponse(
                    {"error": {"message": str(exc)}},
                    status_code=501,
                )

            return StreamingResponse(
                _stream_events(response_server, prepared, request_headers),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "close",
                },
            )

        app = Starlette(
            routes=[
                Route("/health", health, methods=["GET"]),
                Route("/healthz", health, methods=["GET"]),
                Route("/models", list_models, methods=["GET"]),
                Route("/v1/models", list_models, methods=["GET"]),
                Route("/responses", responses, methods=["POST"]),
                Route("/v1/responses", responses, methods=["POST"]),
            ],
            exception_handlers={HTTPException: _http_exception_response},
        )
        app.state.response_server = response_server
        return app

    def __init__(self, config: "CompatServerConfig") -> "None":
        port = config.port or _reserve_free_port()
        self._config = replace(config, port=port)
        self._app = self.build_app(self._config)
        self._uvicorn_config = uvicorn.Config(
            self._app,
            host=self._config.host,
            port=self._config.port,
            loop="asyncio",
            log_level="error",
            access_log=False,
        )
        self._server = uvicorn.Server(self._uvicorn_config)
        self._thread = threading.Thread(
            target=_run_uvicorn_server,
            args=(self._server,),
            daemon=True,
        )

    @property
    def base_url(self) -> "str":
        return f"http://{self._config.host}:{self._config.port}/v1"

    def start(self, timeout_seconds: "float" = 10.0) -> "None":
        self._thread.start()
        deadline = time.time() + timeout_seconds
        while not self._server.started:
            if time.time() >= deadline:
                raise RuntimeError(
                    "timed out waiting for managed responses server to start"
                )
            time.sleep(0.01)

    def stop(self, timeout_seconds: "float" = 5.0) -> "None":
        self._server.should_exit = True
        self._thread.join(timeout=timeout_seconds)
        if self._thread.is_alive():
            raise RuntimeError("timed out waiting for managed responses server to stop")


def main() -> "None":
    args = build_parser().parse_args()
    run_server(
        CompatServerConfig(
            host=args.host,
            port=args.port,
            outcomming_base_url=args.outcomming_base_url,
            outcomming_api=args.outcomming_api,
            outcomming_api_key_env=args.outcomming_api_key_env,
            model_provider=args.model_provider,
            timeout_seconds=args.timeout_seconds,
        )
    )


if __name__ == "__main__":
    main()


def _reserve_free_port() -> "int":
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])
    finally:
        sock.close()
