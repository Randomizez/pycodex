import http.client
import io
import json
import socket
import threading
import typing
import urllib.error
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests
from starlette.testclient import TestClient

from responses_server import CompatServerConfig, ManagedResponseServer, ResponseServer
from responses_server.payload_processors import (
    PAYLOAD_POST_PROCESSORS,
    post_process_outcomming_request,
)
from responses_server.request_translation import build_outcomming_request, inline_history_instructions
from responses_server.tools.custom_adapter import (
    APPLY_PATCH_CHAT_DESCRIPTION,
    APPLY_PATCH_CHAT_INPUT_DESCRIPTION,
)
from tests.responses_server.fake_chat_completions_server import CaptureStore
from tests.fakes import wav_audio_part
from tests.responses_server.fake_chat_completions_server import (
    build_messages_server as build_fake_messages_server,
)
from tests.responses_server.fake_chat_completions_server import (
    build_messages_text_events,
    build_messages_tool_use_events,
)
from tests.responses_server.fake_chat_completions_server import (
    build_test_server as build_fake_chat_server,
)
from tests.responses_server.fake_chat_completions_server import (
    build_text_chunks,
    build_tool_call_chunks,
)


@pytest.mark.parametrize("prefix", ["", "/v1"])
def test_responses_server_http_routes(monkeypatch, prefix):
    app = ManagedResponseServer.build_app(
        CompatServerConfig(outcomming_base_url="https://example.invalid/v1")
    )
    models = {"object": "list", "data": [{"id": "test", "object": "model"}]}
    monkeypatch.setattr(app.state.response_server, "list_models", lambda: models)

    with TestClient(app) as client:
        for path in ("/health", "/healthz"):
            assert client.get(path).json() == {"ok": True}
        response = client.get(prefix + "/models")
        assert response.status_code == 200
        assert response.json() == models
        for body in (b"{", b"[]", b"null"):
            response = client.post(
                prefix + "/responses",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 400
            assert "message" in response.json()["error"]
        response = client.get(prefix + "/responses")
        assert response.status_code == 405
        assert response.json() == {"detail": "Method Not Allowed"}
        assert response.headers["allow"] == "POST"
        response = client.get("/missing")
        assert response.status_code == 404
        assert response.json() == {"detail": "Not Found"}


def test_responses_server_streams_text_from_chat_backend(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("Hello"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    assert "event: response.created" in body
    assert '"type": "response.output_text.delta", "delta": "Hello"' in body
    assert '"type": "response.output_item.done"' in body
    assert '"type": "message"' in body
    assert '"text": "Hello"' in body
    assert "event: response.completed" in body

    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["stream"] is True
    assert request["body"]["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "hi"},
    ]


def test_chat_gateway_forwards_user_and_tool_wav(tmp_path):
    audio = wav_audio_part()
    caption = {"type": "input_text", "text": "Listen"}
    capture = tmp_path / "capture"
    backend = build_fake_chat_server(CaptureStore(capture), build_text_chunks("ok"))
    backend.start()
    try:
        app = ManagedResponseServer.build_app(CompatServerConfig(
            outcomming_base_url="http://127.0.0.1:{}/v1".format(backend.server_port),
        ))
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={"model": "gpt-6.3-astra", "input": [
                {"type": "message", "role": "user", "content": [audio, caption]},
                {"type": "function_call", "name": "record", "arguments": "{}", "call_id": "clip"},
                {"type": "function_call_output", "call_id": "clip", "output": [audio]},
            ]})
        assert response.status_code == 200
        request = json.loads(next(capture.glob("*_POST_*.json")).read_text())
        messages = request["body"]["messages"]
        expected = {"type": "input_audio", "input_audio": {
            "format": "wav", "data": audio["audio_url"].split(",")[1],
        }}
        assert messages[0]["content"] == [expected, {"type": "text", "text": "Listen"}]
        assert messages[-2] == {"role": "tool", "tool_call_id": "clip", "content": ""}
        assert messages[-1] == {"role": "user", "content": [expected]}
    finally:
        backend.stop()


@pytest.mark.parametrize("audio", [{"file_id": "file-123"}, {"audio_url": "data:audio/wav;base64,!"}])
def test_chat_gateway_rejects_unreadable_audio_as_invalid_input(audio):
    app = ManagedResponseServer.build_app(CompatServerConfig())
    with TestClient(app) as client:
        response = client.post("/v1/responses", json={"model": "gpt-6.3-astra", "input": [
            {"type": "message", "role": "user", "content": [dict(audio, type="input_audio")]},
        ]})
    assert response.status_code == 400
    assert response.json()["error"]["message"]


@pytest.mark.parametrize("outcomming_api", ["chat_completions", "messages"])
@pytest.mark.parametrize("encrypted", [False, True])
def test_agent_messages_cross_compat_only_as_plaintext(tmp_path, outcomming_api, encrypted):
    capture_path = tmp_path / "capture"
    store = CaptureStore(capture_path)
    arguments = '{"target":"/root","message":"reply"}'
    if outcomming_api == "messages":
        backend = build_fake_messages_server(
            store, build_messages_tool_use_events("reply", "send_message", [arguments]),
        )
    else:
        backend = build_fake_chat_server(
            store, build_tool_call_chunks("reply", "send_message", [arguments]),
        )
    backend.start()
    app = ManagedResponseServer.build_app(CompatServerConfig(
        outcomming_base_url="http://127.0.0.1:{0}/v1".format(backend.server_port),
        outcomming_api=outcomming_api,
    ))
    content = (
        [{"type": "encrypted_content", "encrypted_content": "opaque-fixture"}]
        if encrypted else [{"type": "input_text", "text": "task payload"}]
    )
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "fixture",
                "input": [{
                    "type": "agent_message", "id": "amsg_fixture",
                    "author": "/root", "recipient": "/root/worker", "content": content,
                }],
                "tools": [{
                    "type": "function", "name": "send_message",
                    "parameters": {"type": "object"}, "strict": False,
                }],
                "stream": True,
            })
        request_files = list(capture_path.glob("*_POST_*.json"))
        if encrypted:
            assert response.status_code == 501
            assert "opaque-fixture" not in response.text
            assert request_files == []
        else:
            assert response.status_code == 200
            assert len(request_files) == 1
            request = json.loads(request_files[0].read_text(encoding="utf-8"))
            text = "Agent message from /root to /root/worker:\ntask payload"
            expected_content = (
                [{"type": "text", "text": text}] if outcomming_api == "messages" else text
            )
            assert request["body"]["messages"] == [
                {"role": "user", "content": expected_content}
            ]
            events = [
                json.loads(line[len("data: "):])
                for line in response.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            call = next(
                event["item"] for event in events
                if event["type"] == "response.output_item.done"
            )
            assert call["type"] == "function_call"
            assert call["encrypted_function_args"] == []
            assert call["arguments"] == arguments
    finally:
        backend.stop()


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_responses_server_dumps_forwarded_chat_token_trajectory(
    tmp_path,
    monkeypatch,
    finish_reason,
) -> "None":
    dump_root = tmp_path / "dump"
    monkeypatch.setenv("PYCODEX_DUMP", str(dump_root))
    capture_store = CaptureStore(tmp_path / "chat_capture")
    usage = {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 2},
    }
    chunks = build_text_chunks(
        "Hello",
        prompt_token_ids=[101, 102, 103],
        decode_token_ids=[201, 202],
    )
    chunks[-1]["usage"] = usage
    chunks[-1]["choices"][0]["finish_reason"] = finish_reason
    fake_chat_server = build_fake_chat_server(capture_store, chunks)
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200

    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["return_token_ids"] is True

    dump_file = dump_root / "dump.jsonl"
    assert dump_file.exists()
    dump_records = [
        json.loads(line) for line in dump_file.read_text().splitlines() if line.strip()
    ]
    assert dump_records == [
        {
            "request": request["body"],
            "usage": usage,
            "finish_reason": finish_reason,
            "tokens": {
                "prefill": [101, 102, 103],
                "decode": [201, 202],
            },
            "send_timestamp": dump_records[0]["send_timestamp"],
            "stream_completed": True,
            "stream_error_type": None,
            "stream_error_cause_type": None,
            "stream_error_http_status": None,
        }
    ]
    assert isinstance(dump_records[0]["send_timestamp"], float)


def test_responses_server_streams_text_from_messages_backend(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "messages_capture")
    fake_messages_server = build_fake_messages_server(
        capture_store,
        build_messages_text_events("Hello"),
    )
    fake_messages_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=(
                f"http://127.0.0.1:{fake_messages_server.server_port}/v1"
            ),
            outcomming_api="messages",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "max_output_tokens": 7,
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_messages_server.stop()

    assert status == 200
    assert "event: response.created" in body
    assert '"type": "response.output_text.delta", "delta": "Hello"' in body
    assert '"type": "response.output_item.done"' in body
    assert '"type": "message"' in body
    assert '"text": "Hello"' in body
    assert "event: response.completed" in body

    request_files = sorted((tmp_path / "messages_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["path"] == "/v1/messages"
    assert request["body"] == {
        "model": "gpt-5.4",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hi"}],
            }
        ],
        "system": [{"type": "text", "text": "Be concise."}],
        "max_tokens": 7,
        "stream": True,
    }


def test_responses_server_vllm_translates_chat_reasoning_to_incomming_items(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            {
                "id": "chatcmpl_reasoning",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "reasoning": "inspect ",
                            "reasoning_content": "inspect ",
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl_reasoning",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_content": "repo",
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl_reasoning",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "done",
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl_reasoning",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
            },
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="vllm",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    events = [
        json.loads(line[len("data: ") :])
        for line in body.splitlines()
        if line.startswith("data: ")
    ]
    reasoning_deltas = [
        event
        for event in events
        if event.get("type") == "response.reasoning_text.delta"
    ]
    assert [event["delta"] for event in reasoning_deltas] == ["inspect ", "repo"]
    assert all(event["content_index"] == 0 for event in reasoning_deltas)
    assert [event["type"] for event in events[:4]] == [
        "response.created",
        "response.output_item.added",
        "response.reasoning_text.delta",
        "response.reasoning_text.delta",
    ]
    reasoning_items = [
        event["item"]
        for event in events
        if event.get("type") == "response.output_item.done"
        and isinstance(event.get("item"), dict)
        and event["item"].get("type") == "reasoning"
    ]
    assert reasoning_items == [
        {
            "type": "reasoning",
            "id": reasoning_deltas[0]["item_id"],
            "status": "completed",
            "summary": [],
            "content": [
                {
                    "type": "reasoning_text",
                    "text": "inspect repo",
                }
            ],
        }
    ]
    assert '"type": "message"' in body
    assert '"text": "done"' in body

    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["path"] == "/v1/chat/completions"


def test_responses_server_forwards_reasoning_effort_to_outcomming_chat() -> "None":
    base_request = {
        "model": "gpt-5.4",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}],
            }
        ],
        "stream": True,
    }

    for effort in ("none", "low", "medium", "high"):
        request = dict(base_request)
        request["reasoning"] = {"effort": effort}
        outgoing = build_outcomming_request(request)
        assert outgoing["chat_template_kwargs"] == {
            "reasoning_effort": effort,
        }

    without_reasoning = build_outcomming_request(base_request)
    assert "chat_template_kwargs" not in without_reasoning


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max", None])
def test_stepfun_chat_serializes_reasoning_effort(effort):
    server = ResponseServer(CompatServerConfig(model_provider="StepFun"))
    body = {
        "model": "step-5",
        "input": [
            {"type": "message", "role": "developer", "content": "Be concise."},
            {"type": "message", "role": "user", "content": "Hello"},
        ],
    }
    if effort is not None:
        body["reasoning"] = {"effort": effort}
    prepared = server.prepare_response(body)
    original = deepcopy(prepared.outcomming_request)
    with patch.object(
        server.stream_router.transport, "_read_outcomming_chat_stream", return_value=(),
    ) as read:
        list(server.start_response_stream(prepared, {}))

    read.assert_called_once()
    request, _ = read.call_args[0]
    assert request.full_url.endswith("/v1/chat/completions")
    sent = json.loads(request.data)
    assert sent["model"] == "step-5"
    assert sent["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
    ]
    if effort is None:
        assert "reasoning_effort" not in sent
    else:
        assert sent["reasoning_effort"] == effort
    assert "chat_template_kwargs" not in sent
    assert prepared.outcomming_request == original


@pytest.mark.parametrize("top_level", [{}, {"reasoning_effort": "low"}], ids=["translated", "explicit"])
def test_stepfun_chat_preserves_other_template_options_and_existing_effort(top_level):
    request = build_outcomming_request({"model": "step-5", "reasoning": {"effort": "xhigh"}})
    request["chat_template_kwargs"]["other"] = True
    request.update(top_level)
    original = deepcopy(request)
    result = post_process_outcomming_request(request, "stepfun")
    assert result["chat_template_kwargs"] == {"other": True}
    assert result["reasoning_effort"] == top_level.get("reasoning_effort", "xhigh")
    assert request == original


@pytest.mark.parametrize("provider, api", [
    ("stepfun", "gemini"), ("stepfun", "messages"), ("vllm", "chat_completions"),
    ("gemini", "chat_completions"), ("other", "chat_completions"), (None, "chat_completions"),
])
def test_other_adapters_keep_canonical_reasoning_effort(provider, api):
    server = ResponseServer(CompatServerConfig(model_provider=provider, outcomming_api=api))
    prepared = server.prepare_response({"model": "test", "reasoning": {"effort": "xhigh"}})
    with patch.object(server.stream_router.transport, "open_stream", return_value=()) as send:
        list(server.start_response_stream(prepared, {}))
    send.assert_called_once()
    outgoing = send.call_args[0][0]
    assert outgoing["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
    assert "reasoning_effort" not in outgoing


def test_responses_server_vllm_requests_and_returns_usage(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            {
                "id": "chatcmpl_usage",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "done"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl_usage",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [],
                "usage": {
                    "prompt_tokens": 11,
                    "prompt_tokens_details": {
                        "cached_tokens": 3,
                    },
                    "completion_tokens": 7,
                    "completion_tokens_details": {
                        "reasoning_tokens": 5,
                    },
                    "total_tokens": 18,
                },
            },
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="vllm",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    assert '"usage"' in body
    assert '"input_tokens": 11' in body
    assert '"output_tokens": 7' in body
    assert '"total_tokens": 18' in body
    assert '"input_tokens_details"' in body
    assert '"cached_tokens": 3' in body
    assert '"output_tokens_details"' in body
    assert '"reasoning_tokens": 5' in body

    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["stream_options"] == {"include_usage": True}


def test_responses_server_stepfun_uses_latest_usage_snapshot_instead_of_summing(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            {
                "id": "chatcmpl_usage",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 0,
                    "total_tokens": 25,
                },
            },
            {
                "id": "chatcmpl_usage",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "OK"},
                        "finish_reason": None,
                    }
                ],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 92,
                    "total_tokens": 117,
                },
            },
            {
                "id": "chatcmpl_usage",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 93,
                    "total_tokens": 118,
                },
            },
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="stepfun",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    assert '"input_tokens": 25' in body
    assert '"output_tokens": 93' in body
    assert '"total_tokens": 118' in body
    assert '"input_tokens": 75' not in body
    assert '"output_tokens": 185' not in body
    assert '"total_tokens": 260' not in body


def test_responses_server_vllm_reconstructs_reasoning_history_for_outcomming_chat(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("done"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="vllm",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        },
                        {
                            "type": "reasoning",
                            "summary": [],
                            "content": [
                                {
                                    "type": "reasoning_text",
                                    "text": "inspect repo",
                                }
                            ],
                        },
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "echo",
                            "arguments": '{"text":"hello"}',
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": "hello",
                        },
                    ],
                    "reasoning": {"effort": "low"},
                    "tools": [
                        {
                            "type": "function",
                            "name": "echo",
                            "description": "Echo text.",
                            "parameters": {"type": "object"},
                            "strict": False,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning": "inspect repo",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "echo",
                        "arguments": '{"text":"hello"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "hello",
        },
    ]
    assert request["body"]["chat_template_kwargs"] == {
        "reasoning_effort": "low",
    }


def test_responses_server_stepfun_reconstructs_reasoning_history_for_outcomming_chat(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("done"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="stepfun",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        },
                        {
                            "type": "reasoning",
                            "summary": [],
                            "content": [
                                {
                                    "type": "reasoning_text",
                                    "text": "inspect repo",
                                }
                            ],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "done"}],
                        },
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "continue"}],
                        },
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning": "inspect repo",
            "content": "done",
        },
        {"role": "user", "content": "continue"},
    ]


@pytest.mark.parametrize("retry_reasoning", ["", "new plan"])
def test_responses_server_retries_terminal_reasoning_only_chat_output_once(
    tmp_path,
    retry_reasoning,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    reasoning_only_chunks = [
        {
            "id": "chatcmpl_reasoning_only",
            "object": "chat.completion.chunk",
            "model": "gpt-5.4",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning": "inspect repo",
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl_reasoning_only",
            "object": "chat.completion.chunk",
            "model": "gpt-5.4",
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "length",
                }
            ],
        },
    ]
    successful_chunks = build_text_chunks("done")
    successful_chunks[0]["choices"][0]["delta"]["reasoning"] = retry_reasoning
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            reasoning_only_chunks,
            successful_chunks,
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="stepfun",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        },
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    events = [
        json.loads(line[len("data: ") :])
        for line in body.splitlines()
        if line.startswith("data: ")
    ]
    assert [
        event["delta"]
        for event in events
        if event.get("type") == "response.reasoning_text.delta"
    ] == ["inspect repo"] + ([retry_reasoning] if retry_reasoning else [])
    reasoning_items = [
        event["item"]
        for event in events
        if event.get("type") == "response.output_item.done"
        and event["item"].get("type") == "reasoning"
    ]
    assert [item["content"][0]["text"] for item in reasoning_items] == (
        [retry_reasoning] if retry_reasoning else []
    )
    assert '"text": "done"' in body
    assert "event: response.completed" in body
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 2
    first_request = json.loads(request_files[0].read_text())
    second_request = json.loads(request_files[1].read_text())
    assert "max_tokens" not in first_request["body"]
    assert second_request["body"] == first_request["body"]


def test_responses_server_fails_terminal_reasoning_only_chat_output_after_retry(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            {
                "id": "chatcmpl_reasoning_only",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "reasoning": "inspect repo",
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl_reasoning_only",
                "object": "chat.completion.chunk",
                "model": "gpt-5.4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "length",
                    }
                ],
            },
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="stepfun",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        },
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    assert "event: response.failed" in body
    assert "model_output_invalid" in body
    assert "ended without assistant content or tool calls" in body
    assert "event: response.completed" not in body
    assert body.count("event: response.reasoning_text.delta") == 2
    assert "event: response.output_item.done" not in body
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 2


def test_responses_server_preserves_request_model_without_default_override(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("Hello"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["model"] == "gpt-5.4"


@pytest.mark.parametrize("content", [
    "Later developer instruction",
    [{"type": "text", "text": "Later developer instruction"},
     {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}],
])
def test_inline_history_instructions_keeps_prefix_and_message_positions(content):
    messages = [
        {"role": "system", "content": "Base rules"},
        {"role": "developer", "content": "Developer rules"},
        {"role": "user", "content": "First task"},
        {"role": "developer", "content": content},
        {"role": "assistant", "content": "First result"},
        {"role": "system", "content": "Later system instruction"},
        {"role": "user", "content": "Next task"},
    ]
    original = deepcopy(messages)
    translated = inline_history_instructions(messages)
    assert messages == original
    assert translated[:3] == messages[:3]
    assert [item["role"] for item in translated] == [
        "system", "developer", "user", "user", "assistant", "user", "user",
    ]
    if isinstance(content, list):
        assert translated[3]["content"] == [
            {"type": "text", "text": "<system-reminder>\n"},
        ] + content + [{"type": "text", "text": "\n</system-reminder>"}]
    else:
        assert translated[3]["content"] == "<system-reminder>\n" + content + "\n</system-reminder>"
    assert translated[4] == messages[4]
    assert translated[5]["content"] == "<system-reminder>\nLater system instruction\n</system-reminder>"
    assert translated[6] == messages[6]


@pytest.mark.parametrize("tool_choice", ["auto", "none"])
def test_messages_keeps_history_instruction_after_tool_result(tmp_path, tool_choice):
    capture_path = tmp_path / "capture"
    backend = build_fake_messages_server(
        CaptureStore(capture_path), build_messages_text_events("Hello"),
    )
    request = {
        "model": "test-model", "instructions": "Base rules", "stream": True,
        "input": [
            {"type": "message", "role": "user", "content": "Continue the task."},
            {"type": "function_call", "call_id": "inspect", "name": "inspect", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "inspect", "output": "Inspection complete."},
            {"type": "message", "role": "developer", "content": "Context usage has reached 90%."},
        ],
        "tools": [{
            "type": "function", "name": "inspect", "description": "Inspect the task.",
            "parameters": {"type": "object", "properties": {}},
        }],
        "tool_choice": tool_choice,
    }
    backend.start()
    try:
        app = ManagedResponseServer.build_app(CompatServerConfig(
            outcomming_base_url=backend.base_url + "/v1", outcomming_api="messages",
            model_provider="claude",
        ))
        with TestClient(app) as client:
            response = client.post("/v1/responses", json=request)
            assert response.status_code == 200
            assert "event: response.completed" in response.text
    finally:
        backend.stop()
    captures = sorted(capture_path.glob("*_POST_*.json"))
    assert len(captures) == 1
    capture = json.loads(captures[0].read_text())
    body = capture["body"]
    assert capture["path"] == "/v1/messages"
    assert body["tools"]
    assert body["tool_choice"] == {"type": tool_choice}
    assert body["system"] == [{"type": "text", "text": "Base rules"}]
    assert [message["role"] for message in body["messages"]] == ["user", "assistant", "user", "user"]
    assert body["messages"][-2]["content"] == [{
        "type": "tool_result", "tool_use_id": "inspect", "content": "Inspection complete.",
    }]
    assert body["messages"][-1]["content"] == [{
        "type": "text", "text": "<system-reminder>\nContext usage has reached 90%.\n</system-reminder>",
    }]


def test_responses_server_stepfun_drops_developer_messages(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("Hello"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="stepfun",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "hi"},
    ]


def test_responses_server_unknown_provider_falls_back_to_vllm_processor(
    tmp_path,
    monkeypatch,
) -> "None":
    def _tag_vllm_payload(
        outcomming_request: "typing.Dict[str, object]",
    ) -> "typing.Dict[str, object]":
        outcomming_request["provider_tag"] = "vllm"
        return outcomming_request

    monkeypatch.setitem(
        PAYLOAD_POST_PROCESSORS,
        "vllm",
        _tag_vllm_payload,
    )

    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("Hello"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="unknown-provider",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["provider_tag"] == "vllm"
    assert request["body"]["stream_options"] == {"include_usage": True}


def test_responses_server_unknown_provider_reconstructs_reasoning_history_like_vllm(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("done"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="unknown-provider",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        },
                        {
                            "type": "reasoning",
                            "summary": [],
                            "content": [
                                {
                                    "type": "reasoning_text",
                                    "text": "inspect repo",
                                }
                            ],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "done"}],
                        },
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "continue"}],
                        },
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning": "inspect repo",
            "content": "done",
        },
        {"role": "user", "content": "continue"},
    ]


def test_responses_server_uses_model_provider_payload_processor_for_each_request(
    tmp_path,
    monkeypatch,
) -> "None":
    def _tag_demo_payload(
        outcomming_request: "typing.Dict[str, object]",
    ) -> "typing.Dict[str, object]":
        outcomming_request["provider_tag"] = "demo"
        return outcomming_request

    monkeypatch.setitem(
        PAYLOAD_POST_PROCESSORS,
        "demo",
        _tag_demo_payload,
    )

    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            build_tool_call_chunks(
                "ws_1",
                "web_search",
                ['{"query":"demo"}'],
            ),
            build_text_chunks("done"),
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
            model_provider="demo",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "Search the web, then answer.",
                                }
                            ],
                        }
                    ],
                    "tools": [
                        {
                            "type": "web_search",
                            "external_web_access": True,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 2
    first_request = json.loads(request_files[0].read_text())
    second_request = json.loads(request_files[1].read_text())
    assert first_request["body"]["provider_tag"] == "demo"
    assert second_request["body"]["provider_tag"] == "demo"


def test_responses_server_translates_chat_tool_calls_to_incomming_items(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_tool_call_chunks("call_1", "echo", ['{"text":"', 'hello"}']),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "call echo"}],
                        }
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "name": "echo",
                            "description": "Echo text.",
                            "parameters": {"type": "object"},
                            "strict": False,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    assert '"type": "function_call"' in body
    assert '"call_id": "call_1"' in body
    assert '"name": "echo"' in body
    assert '\\"text\\":\\"hello\\"' in body


@pytest.mark.parametrize("outcomming_api", ["chat_completions", "messages"])
@pytest.mark.parametrize(
    "arguments_parts",
    [
        ['{"session_id":1073 ', '"yield_time_ms":80000}'],
        ['{"text":"', "unfinished"],
    ],
)
def test_responses_server_rejects_invalid_function_arguments(
    tmp_path, outcomming_api, arguments_parts
) -> "None":
    capture_dir = tmp_path / "capture"
    capture_store = CaptureStore(capture_dir)
    if outcomming_api == "messages":
        fake_server = build_fake_messages_server(
            capture_store,
            build_messages_tool_use_events("invalid", "echo", arguments_parts),
        )
    else:
        fake_server = build_fake_chat_server(
            capture_store,
            build_tool_call_chunks("invalid", "echo", arguments_parts),
        )
    fake_server.start()
    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"{fake_server.base_url}/v1",
            outcomming_api=outcomming_api,
        )
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "demo",
                    "input": [],
                    "stream": True,
                    "tools": [
                        {
                            "type": "function",
                            "name": "echo",
                            "parameters": {"type": "object"},
                        }
                    ],
                },
            )
    finally:
        fake_server.stop()

    assert response.status_code == 200
    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [event["type"] for event in events] == [
        "response.created",
        "response.failed",
    ]
    error = events[-1]["response"]["error"]
    assert error["type"] == "server_error"
    assert "'echo' contain invalid JSON" in error["message"]
    assert "line 1 column" in error["message"]
    assert "".join(arguments_parts) not in error["message"]
    assert "Traceback" not in error["message"]
    assert len(list(capture_dir.glob("*.json"))) == 1


def test_responses_server_reconstructs_tool_history_for_outcomming_chat(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("done"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        },
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "echo",
                            "arguments": '{"text":"hello"}',
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": "hello",
                        },
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "name": "echo",
                            "description": "Echo text.",
                            "parameters": {"type": "object"},
                            "strict": False,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "echo",
                        "arguments": '{"text":"hello"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "hello",
        },
    ]


def test_responses_server_forwards_input_images_to_outcomming_chat(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("done"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )
    image_url = "data:image/png;base64,AAA"

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "look"},
                                {
                                    "type": "input_image",
                                    "image_url": image_url,
                                    "detail": "high",
                                },
                            ],
                        },
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "view_image",
                            "arguments": '{"path":"a.png"}',
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": [
                                {"type": "input_text", "text": "attached"},
                                {
                                    "type": "input_image",
                                    "image_url": image_url,
                                    "detail": "original",
                                },
                            ],
                        },
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "name": "view_image",
                            "description": "View an image.",
                            "parameters": {"type": "object"},
                            "strict": False,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {"role": "system", "content": "Be concise."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image_url",
                    "image_url": {"url": image_url, "detail": "high"},
                },
            ],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "view_image",
                        "arguments": '{"path":"a.png"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "attached"},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": image_url}}],
        },
    ]


def test_responses_server_forwards_input_images_to_outcomming_messages(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "messages_capture")
    fake_messages_server = build_fake_messages_server(
        capture_store,
        build_messages_text_events("Hello"),
    )
    fake_messages_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=(
                f"http://127.0.0.1:{fake_messages_server.server_port}/v1"
            ),
            outcomming_api="messages",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "max_output_tokens": 7,
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "look"},
                                {
                                    "type": "input_image",
                                    "image_url": "data:image/png;base64,AAA",
                                },
                            ],
                        },
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "view_image",
                            "arguments": '{"path":"a.png"}',
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": [
                                {"type": "input_text", "text": "attached"},
                                {
                                    "type": "input_image",
                                    "image_url": "data:image/png;base64,BBB",
                                },
                            ],
                        },
                    ],
                    "tools": [],
                    "tool_choice": "auto",
                    "parallel_tool_calls": True,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_messages_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "messages_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "AAA",
                    },
                },
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "view_image",
                    "input": {"path": "a.png"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "attached"}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "BBB",
                    },
                }
            ],
        },
    ]


def test_responses_server_adapts_custom_tools_for_chat_backend(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("done"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "patch it"}],
                        }
                    ],
                    "tools": [
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Use apply_patch.",
                            "format": {
                                "type": "grammar",
                                "syntax": "lark",
                                "definition": "start: PATCH",
                            },
                        }
                    ],
                    "tool_choice": {"type": "custom", "name": "apply_patch"},
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["tool_choice"] == {
        "type": "function",
        "function": {"name": "apply_patch"},
    }
    assert request["body"]["tools"] == [
        {
            "type": "function",
            "name": "apply_patch",
            "function": {
                "name": "apply_patch",
                "description": APPLY_PATCH_CHAT_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": APPLY_PATCH_CHAT_INPUT_DESCRIPTION,
                        }
                    },
                    "required": ["input"],
                    "additionalProperties": False,
                },
                "strict": False,
            },
        }
    ]


def test_responses_server_adapts_custom_tools_for_messages_backend(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "messages_capture")
    fake_messages_server = build_fake_messages_server(
        capture_store,
        build_messages_text_events("done"),
    )
    fake_messages_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=(
                f"http://127.0.0.1:{fake_messages_server.server_port}/v1"
            ),
            outcomming_api="messages",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "patch it"}],
                        }
                    ],
                    "tools": [
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Use apply_patch.",
                            "format": {
                                "type": "grammar",
                                "syntax": "lark",
                                "definition": "start: PATCH",
                            },
                        }
                    ],
                    "tool_choice": {"type": "custom", "name": "apply_patch"},
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_messages_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "messages_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["tool_choice"] == {
        "type": "tool",
        "name": "apply_patch",
        "disable_parallel_tool_use": True,
    }
    assert request["body"]["max_tokens"] == 32000
    assert request["body"]["tools"] == [
        {
            "name": "apply_patch",
            "description": APPLY_PATCH_CHAT_DESCRIPTION,
            "input_schema": {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": APPLY_PATCH_CHAT_INPUT_DESCRIPTION,
                    }
                },
                "required": ["input"],
                "additionalProperties": False,
            },
        }
    ]


def test_responses_server_reconstructs_custom_tool_history_for_outcomming_chat(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_text_chunks("done"),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "patch it"}],
                        },
                        {
                            "type": "custom_tool_call",
                            "call_id": "call_1",
                            "name": "apply_patch",
                            "input": "*** Begin Patch\n*** End Patch\n",
                        },
                        {
                            "type": "custom_tool_call_output",
                            "call_id": "call_1",
                            "name": "apply_patch",
                            "output": "patched",
                        },
                    ],
                    "tools": [
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Use apply_patch.",
                            "format": {
                                "type": "grammar",
                                "syntax": "lark",
                                "definition": "start: PATCH",
                            },
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200
    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    assert request["body"]["messages"] == [
        {"role": "user", "content": "patch it"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "apply_patch",
                        "arguments": ('{"input":"*** Begin Patch\\n*** End Patch\\n"}'),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "patched",
        },
    ]


@pytest.mark.parametrize(
    "arguments_parts, valid",
    [
        (['{"input":"', '*** Begin Patch\\n*** End Patch\\n"}'], True),
        (["*** Begin Patch\n", "*** End Patch\n"], False),
    ],
)
def test_responses_server_validates_adapted_custom_call_arguments(
    tmp_path, arguments_parts, valid
) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        build_tool_call_chunks(
            "call_1",
            "apply_patch",
            arguments_parts,
        ),
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "patch it"}],
                        }
                    ],
                    "tools": [
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Use apply_patch.",
                            "format": {
                                "type": "grammar",
                                "syntax": "lark",
                                "definition": "start: PATCH",
                            },
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    if not valid:
        assert '"type": "response.failed"' in body
        assert "expected JSON arguments containing an `input` string" in body
        assert '"type": "response.completed"' not in body
        return
    assert '"type": "custom_tool_call"' in body
    assert '"call_id": "call_1"' in body
    assert '"name": "apply_patch"' in body
    assert '"input": "*** Begin Patch\\n*** End Patch\\n"' in body


def test_responses_server_mocks_web_search_and_continues_chat(tmp_path) -> "None":
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            [
                {
                    "id": "chatcmpl_mock",
                    "object": "chat.completion.chunk",
                    "model": "gpt-5.4",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "ws_1",
                                        "type": "function",
                                        "function": {
                                            "arguments": '{"query":"github codex"}'
                                        },
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl_mock",
                    "object": "chat.completion.chunk",
                    "model": "gpt-5.4",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            ],
            build_text_chunks("done"),
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "Search the web, then answer.",
                                }
                            ],
                        }
                    ],
                    "tools": [
                        {
                            "type": "web_search",
                            "external_web_access": True,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_chat_server.stop()

    assert status == 200
    assert '"type": "web_search_call"' in body
    assert '"id": "ws_1"' in body
    assert '"query": "github codex"' in body
    assert '"text": "done"' in body

    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 2
    first_request = json.loads(request_files[0].read_text())
    second_request = json.loads(request_files[1].read_text())

    assert first_request["body"]["tools"] == [
        {
            "type": "function",
            "name": "web_search",
            "function": {
                "name": "web_search",
                "description": (
                    "Mock web search tool for Responses compatibility. "
                    "Returns empty results."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Primary search query.",
                        },
                        "queries": {
                            "type": "array",
                            "description": "Optional batch of search queries.",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["query"],
                },
                "strict": False,
            },
        }
    ]
    assert second_request["body"]["messages"][-2] == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "ws_1",
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": '{"query":"github codex"}',
                },
            }
        ],
    }
    assert second_request["body"]["messages"][-1]["role"] == "tool"
    assert second_request["body"]["messages"][-1]["tool_call_id"] == "ws_1"
    assert json.loads(second_request["body"]["messages"][-1]["content"]) == {
        "query": "github codex",
        "queries": ["github codex"],
        "results": [],
        "mock": True,
    }


def test_responses_server_dumps_all_forwarded_requests_for_mock_web_search(
    tmp_path,
    monkeypatch,
) -> "None":
    dump_root = tmp_path / "dump"
    monkeypatch.setenv("PYCODEX_DUMP", str(dump_root))
    capture_store = CaptureStore(tmp_path / "chat_capture")
    fake_chat_server = build_fake_chat_server(
        capture_store,
        [
            [
                {
                    "id": "chatcmpl_mock",
                    "object": "chat.completion.chunk",
                    "model": "gpt-5.4",
                    "prompt_token_ids": [11, 12],
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "ws_1",
                                        "type": "function",
                                        "function": {
                                            "arguments": '{"query":"github codex"}'
                                        },
                                    }
                                ]
                            },
                            "token_ids": [21, 22],
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chatcmpl_mock",
                    "object": "chat.completion.chunk",
                    "model": "gpt-5.4",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            ],
            build_text_chunks(
                "done",
                prompt_token_ids=[31, 32, 33],
                decode_token_ids=[41, 42],
            ),
        ],
    )
    fake_chat_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "Search the web, then answer.",
                                }
                            ],
                        }
                    ],
                    "tools": [
                        {
                            "type": "web_search",
                            "external_web_access": True,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
    finally:
        fake_chat_server.stop()

    assert status == 200

    request_files = sorted((tmp_path / "chat_capture").glob("*_POST_*.json"))
    assert len(request_files) == 2
    for request_file in request_files:
        request = json.loads(request_file.read_text())
        assert request["body"]["return_token_ids"] is True

    dump_records = [
        json.loads(line)
        for line in (dump_root / "dump.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(dump_records) == 2
    assert dump_records[0]["tokens"] == {
        "prefill": [11, 12],
        "decode": [21, 22],
    }
    assert dump_records[1]["tokens"] == {
        "prefill": [31, 32, 33],
        "decode": [41, 42],
    }
    assert dump_records[0]["send_timestamp"] <= dump_records[1]["send_timestamp"]


def test_responses_server_turns_mock_web_search_calls_into_messages_followup(
    tmp_path,
) -> "None":
    capture_store = CaptureStore(tmp_path / "messages_capture")
    fake_messages_server = build_fake_messages_server(
        capture_store,
        [
            build_messages_tool_use_events(
                "ws_1",
                "web_search",
                ['{"query":"github codex"}'],
            ),
            build_messages_text_events("done"),
        ],
    )
    fake_messages_server.start()

    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=(
                f"http://127.0.0.1:{fake_messages_server.server_port}/v1"
            ),
            outcomming_api="messages",
        )
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5.4",
                    "instructions": "Be concise.",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "Search the web, then answer.",
                                }
                            ],
                        }
                    ],
                    "tools": [
                        {
                            "type": "web_search",
                            "external_web_access": True,
                        }
                    ],
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                    "stream": True,
                },
                headers={"Accept": "text/event-stream"},
            )
            status = response.status_code
            body = response.text
    finally:
        fake_messages_server.stop()

    assert status == 200
    assert '"type": "web_search_call"' in body
    assert '"id": "ws_1"' in body
    assert '"query": "github codex"' in body
    assert '"text": "done"' in body

    request_files = sorted((tmp_path / "messages_capture").glob("*_POST_*.json"))
    assert len(request_files) == 2
    first_request = json.loads(request_files[0].read_text())
    second_request = json.loads(request_files[1].read_text())

    assert first_request["body"]["tools"] == [
        {
            "name": "web_search",
            "description": (
                "Mock web search tool for Responses compatibility. "
                "Returns empty results."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Primary search query.",
                    },
                    "queries": {
                        "type": "array",
                        "description": "Optional batch of search queries.",
                        "items": {"type": "string"},
                    },
                },
                "required": ["query"],
            },
        }
    ]
    assert first_request["body"]["max_tokens"] == 32000
    assert second_request["body"]["messages"][-2] == {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "ws_1",
                "name": "web_search",
                "input": {"query": "github codex"},
            }
        ],
    }
    assert second_request["body"]["messages"][-1]["role"] == "user"
    assert second_request["body"]["messages"][-1]["content"][0]["type"] == "tool_result"
    assert second_request["body"]["messages"][-1]["content"][0]["tool_use_id"] == "ws_1"
    assert json.loads(
        second_request["body"]["messages"][-1]["content"][0]["content"]
    ) == {
        "query": "github codex",
        "queries": ["github codex"],
        "results": [],
        "mock": True,
    }


@pytest.mark.parametrize("partial", [False, True])
def test_responses_server_preserves_downstream_sse_error(
    tmp_path, monkeypatch, partial
):
    monkeypatch.setenv("PYCODEX_DUMP", str(tmp_path / "trajectory"))
    chunks = []
    if partial:
        chunks.append(
            {
                "prompt_token_ids": [11, 12],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "partial"},
                        "token_ids": [21],
                        "finish_reason": None,
                    }
                ],
            }
        )
    chunks.append({"error": {"message": "backend failed", "type": "server_error"}})
    fake_chat_server = build_fake_chat_server(
        CaptureStore(tmp_path / "chat_capture"), chunks
    )
    fake_chat_server.start()
    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{fake_chat_server.server_port}/v1",
        )
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={"model": "test", "input": [], "stream": True},
            )
    finally:
        fake_chat_server.stop()
    assert response.status_code == 200
    assert "event: response.failed" in response.text
    assert "backend failed" in response.text
    assert "event: response.completed" not in response.text
    records = [
        json.loads(line)
        for line in (tmp_path / "trajectory" / "dump.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(records) == 1
    assert records[0]["tokens"] == (
        {"prefill": [11, 12], "decode": [21]}
        if partial
        else {"prefill": [], "decode": []}
    )
    assert records[0]["stream_completed"] is False
    assert records[0]["stream_error_type"] == "OutcommingChatError"


def test_responses_server_turns_truncated_downstream_stream_into_response_failed() -> (
    "None"
):
    def serve_truncated_stream(listener: "socket.socket") -> "None":
        conn, _addr = listener.accept()
        try:
            # Read request headers (up to the empty line)
            request_bytes = b""
            while b"\r\n\r\n" not in request_bytes:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                request_bytes += chunk

            # Separate headers and any body bytes already read
            sep_idx = request_bytes.find(b"\r\n\r\n")
            if sep_idx == -1:
                header_bytes = request_bytes
                body_so_far = b""
            else:
                header_bytes = request_bytes[:sep_idx]
                body_so_far = request_bytes[sep_idx + 4 :]

            # Parse Content-Length to consume the exact request body
            content_length = 0
            try:
                header_text = header_bytes.decode("latin-1")
                for line in header_text.split("\r\n"):
                    if ":" in line:
                        key, value = line.split(":", 1)
                        if key.strip().lower() == "content-length":
                            content_length = int(value.strip())
                            break
            except Exception:
                content_length = 0

            # Already read some body bytes? Consume the rest if needed
            already = len(body_so_far)
            remaining = content_length - already
            if remaining > 0:
                while remaining > 0:
                    chunk = conn.recv(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)

            body = (
                b'data: {"id":"chatcmpl_mock","object":"chat.completion.chunk",'
                b'"model":"gpt-5.4","choices":[{"index":0,"delta":{"content":"hi"},'
                b'"finish_reason":null}]}\n\n'
            )
            conn.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
            )
            conn.sendall(f"{len(body):X}\r\n".encode("ascii"))
            conn.sendall(body)
            conn.sendall(b"\r\n")
            # Proper chunked termination so clients on older Python (e.g. 3.8)
            # don't raise ChunkedEncodingError before we can read the partial body.
            conn.sendall(b"0\r\n\r\n")
        finally:
            conn.close()
            listener.close()

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    downstream_port = int(listener.getsockname()[1])
    downstream_thread = threading.Thread(
        target=serve_truncated_stream,
        args=(listener,),
        daemon=True,
    )
    downstream_thread.start()

    server = ManagedResponseServer(
        CompatServerConfig(
            outcomming_base_url=f"http://127.0.0.1:{downstream_port}/v1",
        )
    )
    server.start()
    try:
        response = requests.post(
            f"{server.base_url}/responses",
            json={
                "model": "gpt-5.4",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hi"}],
                    }
                ],
                "stream": True,
            },
            headers={"Accept": "text/event-stream"},
            stream=True,
            timeout=10,
        )
        with response:
            status = response.status_code
            # Collect SSE lines manually to avoid ChunkedEncodingError on Python 3.8
            # when the downstream stream is truncated. requests may raise after we've
            # already consumed some chunks, so we read iter_lines() and stop on error.
            lines = []
            try:
                for line in response.iter_lines(decode_unicode=True):
                    lines.append(line)
            except requests.exceptions.ChunkedEncodingError:
                pass  # Expected on truncated stream, partial lines already collected
            body = "\n".join(lines)
    finally:
        server.stop()
        downstream_thread.join(timeout=5)

    assert status == 200
    assert "event: response.created" in body
    assert '"type": "response.output_text.delta", "delta": "hi"' in body
    assert "event: response.failed" in body
    assert (
        "outcomming chat stream failed while reading response body" in body
        or "outcomming chat stream ended before [DONE]" in body
    )
    assert "event: response.completed" not in body


def test_responses_server_turns_initial_downstream_timeout_into_response_failed(
    monkeypatch,
) -> "None":
    def raise_timeout(*args, **kwargs):
        del args, kwargs
        raise TimeoutError("read operation timed out")

    monkeypatch.setattr(
        "responses_server.transport.urllib.request.urlopen",
        raise_timeout,
    )
    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url="https://example.invalid/v1",
            timeout_seconds=12.5,
        )
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/responses",
            json={
                "model": "step-5-preview",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "continue"}],
                    }
                ],
                "stream": True,
            },
            headers={"Accept": "text/event-stream"},
        )

    assert response.status_code == 200
    assert "event: response.failed" in response.text
    assert "outcomming chat request timed out after 12.5s" in response.text


@pytest.mark.parametrize("outcomming_api", ["chat_completions", "messages"])
@pytest.mark.parametrize(
    "error_class",
    [http.client.RemoteDisconnected, ConnectionResetError, EOFError],
)
def test_responses_server_turns_initial_downstream_disconnect_into_response_failed(
    monkeypatch, tmp_path, outcomming_api, error_class
) -> "None":
    monkeypatch.setenv("PYCODEX_DUMP", str(tmp_path / "trajectory"))
    clock = [100.0]
    monkeypatch.setattr(
        "responses_server.transport.time",
        SimpleNamespace(monotonic=lambda: clock[0]),
    )

    def raise_disconnect(*args, **kwargs):
        clock[0] = 160.25
        raise error_class("connection closed before response")

    monkeypatch.setattr(
        "responses_server.transport.urllib.request.urlopen",
        raise_disconnect,
    )
    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url="https://example.invalid/v1",
            outcomming_api=outcomming_api,
        )
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/responses",
            json={"model": "step-5-preview", "input": [], "stream": True},
        )

    assert response.status_code == 200
    assert "event: response.created" in response.text
    assert "event: response.failed" in response.text
    assert "failed while opening response" in response.text
    assert error_class.__name__ in response.text
    assert "phase=waiting_response_headers, elapsed=60.25s, timeout=300s" in response.text
    assert "headers=not_received, first_chunk=not_received, chunks=0" in response.text
    assert "Traceback" not in response.text
    assert "event: response.completed" not in response.text
    record = json.loads(
        (tmp_path / "trajectory" / "dump.jsonl").read_text(encoding="utf-8")
    )
    assert record["stream_completed"] is False
    assert record["stream_error_type"] == "OutcommingChatError"
    assert record["stream_error_cause_type"] == error_class.__name__
    assert record["tokens"] == {"prefill": [], "decode": []}


@pytest.mark.parametrize("outcomming_api", ["chat_completions", "messages"])
@pytest.mark.parametrize("partial", [False, True])
def test_responses_server_includes_stream_failure_timing(
    monkeypatch, outcomming_api, partial
) -> "None":
    clock = [100.0]
    monkeypatch.setattr(
        "responses_server.transport.time",
        SimpleNamespace(monotonic=lambda: clock[0]),
    )

    class StreamResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def __iter__(self):
            yield b": heartbeat\n"
            yield b"\n"
            if partial:
                clock[0] = 102.0
                chunk = (
                    {"choices": [{"delta": {"content": "partial"}}]}
                    if outcomming_api == "chat_completions"
                    else {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "partial"},
                    }
                )
                yield ("data: " + json.dumps(chunk) + "\n").encode("utf-8")
                yield b"\n"
            clock[0] = 160.0
            raise ConnectionResetError("connection lost")

    def open_response(*args, **kwargs):
        clock[0] = 101.0
        return StreamResponse()

    monkeypatch.setattr(
        "responses_server.transport.urllib.request.urlopen", open_response
    )
    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url="https://example.invalid/v1",
            outcomming_api=outcomming_api,
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/responses",
            json={"model": "test", "input": [], "stream": True},
        )

    assert "event: response.failed" in response.text
    assert "elapsed=60.00s, timeout=300s" in response.text
    assert "headers=1.00s" in response.text
    assert "status=200" in response.text
    assert "exception=ConnectionResetError" in response.text
    if partial:
        assert "phase=reading_stream" in response.text
        assert "first_chunk=2.00s, chunks=1, idle=58.00s" in response.text
    else:
        assert "phase=waiting_first_chunk" in response.text
        assert "first_chunk=not_received, chunks=0" in response.text


@pytest.mark.parametrize("outcomming_api, terminal, chunk", [
    ("chat_completions", "[DONE]", {"choices": [{"delta": {"content": "partial"}}]}),
    ("messages", "`message_stop`", {
        "type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"},
    }),
    ("gemini", "`finishReason`", {"candidates": [{"content": {"parts": [{"text": "partial"}]}}]}),
])
def test_missing_stream_terminator_reports_bad_gateway(monkeypatch, outcomming_api, terminal, chunk):
    stream = io.BytesIO(("data: " + json.dumps(chunk) + "\n\n").encode())
    stream.status = 200
    monkeypatch.setattr(
        "responses_server.transport.urllib.request.urlopen", lambda *args, **kwargs: stream,
    )
    app = ManagedResponseServer.build_app(CompatServerConfig(
        outcomming_base_url="https://example.invalid/v1", outcomming_api=outcomming_api,
    ))
    with TestClient(app) as client:
        response = client.post("/v1/responses", json={"model": "test", "input": [], "stream": True})

    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "response.failed"
    assert not any(event["type"] == "response.completed" for event in events)
    error = events[-1]["response"]["error"]
    assert error["code"] == "502"
    assert "http_status" not in error
    assert "ended before " + terminal in error["message"]
    assert "status=200" in error["message"]
    assert "chunks=1" in error["message"]


@pytest.mark.parametrize("outcomming_api", ["chat_completions", "messages", "gemini"])
@pytest.mark.parametrize("status", [502, 504])
def test_responses_server_includes_downstream_http_error_status(monkeypatch, outcomming_api, status) -> "None":
    def open_response(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://example.invalid/v1/chat/completions",
            status,
            "Gateway Timeout",
            {},
            io.BytesIO(b"upstream timed out"),
        )

    monkeypatch.setattr(
        "responses_server.transport.urllib.request.urlopen", open_response
    )
    app = ManagedResponseServer.build_app(
        CompatServerConfig(
            outcomming_base_url="https://example.invalid/v1",
            outcomming_api=outcomming_api,
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/responses",
            json={"model": "test", "input": [], "stream": True},
        )

    assert "event: response.failed" in response.text
    assert "upstream timed out" in response.text
    assert "phase=reading_error_body" in response.text
    assert "status={0}".format(status) in response.text
    assert "exception=HTTPError" in response.text
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["response"]["error"]["http_status"] == status


def test_responses_server_turns_initial_models_disconnect_into_bad_gateway(
    monkeypatch,
) -> "None":
    def raise_disconnect(*args, **kwargs):
        raise http.client.RemoteDisconnected("connection closed before response")

    monkeypatch.setattr(
        "responses_server.transport.urllib.request.urlopen",
        raise_disconnect,
    )
    app = ManagedResponseServer.build_app(
        CompatServerConfig(outcomming_base_url="https://example.invalid/v1")
    )

    with TestClient(app) as client:
        response = client.get("/v1/models")

    assert response.status_code == 502
    assert "RemoteDisconnected" in response.json()["error"]["message"]


def test_managed_response_server_forces_asyncio_loop() -> "None":
    server = ManagedResponseServer(
        CompatServerConfig(
            outcomming_base_url="http://127.0.0.1:8000/v1",
        )
    )
    assert server._uvicorn_config.loop == "asyncio"
