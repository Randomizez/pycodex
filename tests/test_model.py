import asyncio
import http.client
import json
import re
import threading
import time
import typing
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest
import requests

import pycodex.utils.get_env as get_env
from pycodex import (
    NOOP_MODEL_STREAM_EVENT_HANDLER,
    AssistantMessage,
    BaseTool,
    ContextConfig,
    ContextMessage,
    ModelEvent,
    ModelResponse,
    Prompt,
    ReasoningItem,
    ResponsesIncompleteError,
    ResponsesModelClient,
    ResponsesProviderConfig,
    ToolCall,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from pycodex.utils.compat import ThreadingHTTPServer
from pycodex.events import (
    AssistantDeltaEvent,
    EventScope,
    ModelRequestTimingEvent,
    RuntimeUpdatedEvent,
    TokenCountEvent,
    ToolCalledEvent,
)
from pycodex.model import (
    ContextLengthExceeded,
    RESPONSES_LITE_HEADER,
    ResponsesApiError,
    ResponsesRetryableError,
)
from pycodex.utils.session_persist import (
    SessionRolloutRecorder,
    load_resumed_session_path,
)
from tests.fake_responses_server import CaptureStore, build_handler
from tests.fakes import make_agent, make_runtime

EXPECTED_RESPONSES_REQUEST_BODY_JSON = """{
  "model": "demo-model",
  "input": [
    {
      "type": "message",
      "id": "msg_e7555c33-ec11-5ccb-a610-0958049677ff",
      "role": "developer",
      "content": [{"type": "input_text", "text": "Be concise."}]
    },
    {
      "type": "message",
      "role": "developer",
      "content": [
        {
          "type": "input_text",
          "text": "first developer block"
        },
        {
          "type": "input_text",
          "text": "second developer block"
        }
      ]
    },
    {
      "type": "message",
      "role": "user",
      "content": [
        {
          "type": "input_text",
          "text": "hi"
        }
      ]
    },
    {
      "type": "message",
      "role": "assistant",
      "content": [
        {
          "type": "output_text",
          "text": "hello"
        }
      ]
    },
    {
      "type": "function_call",
      "name": "echo",
      "arguments": "{\\"text\\":\\"hello\\"}",
      "call_id": "call_1"
    },
    {
      "type": "function_call_output",
      "call_id": "call_1",
      "output": "{\\"text\\":\\"hello\\"}"
    },
    {
      "type": "custom_tool_call",
      "name": "apply_patch",
      "input": "*** Begin Patch\\n*** End Patch",
      "call_id": "call_2"
    },
    {
      "type": "custom_tool_call_output",
      "call_id": "call_2",
      "output": "patched",
      "name": "apply_patch"
    }
  ],
  "tools": [
    {
      "type": "function",
      "name": "echo",
      "description": "Echo text.",
      "parameters": {
        "type": "object"
      },
      "strict": false
    },
    {
      "type": "custom",
      "name": "apply_patch",
      "description": "Apply a patch.",
      "format": {
        "type": "grammar",
        "syntax": "lark",
        "definition": "start: /.+/"
      }
    },
    {
      "type": "web_search",
      "external_web_access": true
    }
  ],
  "tool_choice": "auto",
  "parallel_tool_calls": true,
  "store": false,
  "stream": true,
  "include": [
    "reasoning.encrypted_content"
  ],
  "prompt_cache_key": "00000000-0000-7000-8000-000000000000",
  "reasoning": {
    "effort": "medium",
    "summary": "detailed"
  },
  "text": {
    "verbosity": "low"
  }
}"""


def _normalized_headers(headers: "typing.Dict[str, str]") -> "typing.Dict[str, str]":
    return {key.lower(): value for key, value in headers.items()}


@pytest.mark.asyncio
async def test_concurrent_turns_route_global_emits_from_provider_threads_and_parallel_tools():
    owner = threading.get_ident()
    overlap = threading.Barrier(2)

    class LocalClient(ResponsesModelClient):
        def _complete_sync(self, prompt):
            if any(isinstance(item, ToolResult) for item in prompt.input):
                return ModelResponse([AssistantMessage("done")])
            assert threading.get_ident() != owner
            overlap.wait(timeout=5)
            name = prompt.input[-1].text
            EventScope.emit(AssistantDeltaEvent(name))
            return ModelResponse([
                ToolCall(str(index), "report", {"label": name + str(index)}) for index in range(2)
            ])

    class Report(BaseTool):
        name = "report"
        description = "Report from the tool task."

        async def run(self, context, args):
            await asyncio.sleep(0)
            EventScope.emit(RuntimeUpdatedEvent(args["label"]))
            return "reported"

    async def run(name):
        tools = ToolRegistry()
        tools.register(Report())
        client = LocalClient(ResponsesProviderConfig(name, name, "https://example.invalid/v1", None))
        runtime = make_runtime(make_agent(client, tools, ContextConfig()))
        seen = []
        runtime.attach(lambda event: seen.append((threading.get_ident(), event)))
        try:
            await runtime.agent.run_turn([UserMessage(name)], turn_id="same-turn-id")
        finally:
            await runtime.close()
        assert all(thread == owner for thread, event in seen)
        assert [event.delta for _, event in seen if isinstance(event, AssistantDeltaEvent)] == [name]
        assert sorted(event.reason for _, event in seen if isinstance(event, RuntimeUpdatedEvent)
                      and event.reason[-1:].isdigit()) == [name + "0", name + "1"]

    await asyncio.wait_for(asyncio.gather(run("left"), run("right")), 10)


@pytest.mark.asyncio
async def test_cancelled_provider_stream_cannot_deliver_late_events():
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    callback_threads = []
    owner_thread = threading.get_ident()

    class LocalClient(ResponsesModelClient):
        def _complete_sync(self, prompt):
            if prompt.turn_id == "old":
                loop.call_soon_threadsafe(started.set)
                if not release.wait(3):
                    raise RuntimeError("test stream was not released")
                EventScope.emit(TokenCountEvent({"total_tokens": 777}))
                EventScope.emit(AssistantDeltaEvent("stale"))
                loop.call_soon_threadsafe(finished.set)
            else:
                EventScope.emit(TokenCountEvent({"total_tokens": 22}))
            return ModelResponse([AssistantMessage("answer")])

    client = LocalClient(
        ResponsesProviderConfig(
            model="test",
            provider_name="test",
            base_url="https://example.invalid/v1",
            api_key_env=None,
        )
    )
    events = []

    def observe(event):
        callback_threads.append(threading.get_ident())
        events.append(event)

    old_task = asyncio.create_task(
        client.complete(Prompt([], [], turn_id="old"), observe)
    )
    try:
        await asyncio.wait_for(started.wait(), 1)
        old_task.cancel()
        await asyncio.gather(old_task, return_exceptions=True)
        await client.complete(Prompt([], [], turn_id="new"), observe)
        assert [
            event.usage["total_tokens"]
            for event in events
            if event.kind == "token_count"
        ] == [22]
        events_after_new = len(events)
        release.set()
        await asyncio.wait_for(finished.wait(), 1)
        assert len(events) == events_after_new
        assert set(callback_threads) == {owner_thread}
    finally:
        release.set()
        await asyncio.gather(old_task, return_exceptions=True)
        await asyncio.wait_for(finished.wait(), 1)


def test_provider_config_reads_codex_style_config_with_profile_override(
    tmp_path, monkeypatch
) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                'model = "base-model"',
                'model_provider = "primary"',
                'model_reasoning_effort = "high"',
                'model_verbosity = "medium"',
                'service_tier = "fast"',
                "",
                "[model_providers.primary]",
                'base_url = "https://example.com/v1"',
                'env_key = "PRIMARY_KEY"',
                'wire_api = "responses"',
                "",
                "[model_providers.backup]",
                'base_url = "https://backup.example.com/openai"',
                'env_key = "BACKUP_KEY"',
                'wire_api = "responses"',
                "",
                "[model_providers.backup.query_params]",
                'api_version = "2026-03-01"',
                "",
                "[features]",
                "guardian_approval = true",
            ]
        )
    )
    (tmp_path / "fast.config.toml").write_text(
        'model = "fast-model"\nmodel_provider = "backup"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("BACKUP_KEY", "test-key")

    provider = ResponsesProviderConfig.from_codex_config(config_path, "fast")
    client = ResponsesModelClient(provider)

    assert provider.model == "fast-model"
    assert provider.provider_name == "backup"
    assert provider.api_key() == "test-key"
    assert (
        client.responses_url()
        == "https://backup.example.com/openai/responses?api_version=2026-03-01"
    )
    assert provider.reasoning_effort == "high"
    assert provider.verbosity == "medium"
    assert provider.service_tier == "fast"
    assert provider.beta_features_header == "guardian_approval"


@pytest.mark.parametrize("selection", ["", 'model_provider = "openai"\n'])
def test_provider_config_defaults_to_builtin_openai(
    tmp_path, monkeypatch, selection
) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        'model = "gpt-5.4"\n' + selection,
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    provider = ResponsesProviderConfig.from_codex_config(config_path)
    client = ResponsesModelClient(provider)

    assert provider.model == "gpt-5.4"
    assert provider.provider_name == "openai"
    assert client.responses_url() == "https://api.openai.com/v1/responses"
    assert provider.api_key_env == "OPENAI_API_KEY"
    assert provider.api_key() == "test-key"


def test_provider_config_uses_openai_default_with_unselected_custom_provider(
    tmp_path,
) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        'model = "gpt-5.4"\n'
        "[model_providers.local]\n"
        'base_url = "http://localhost:8000/v1"\n',
        encoding="utf-8",
    )

    provider = ResponsesProviderConfig.from_codex_config(config_path)

    assert provider.provider_name == "openai"
    assert provider.base_url == "https://api.openai.com/v1"


def test_provider_config_profile_selects_builtin_openai(tmp_path) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        'model = "base-model"\n'
        'model_provider = "local"\n'
        "[model_providers.local]\n"
        'base_url = "http://localhost:8000/v1"\n',
        encoding="utf-8",
    )
    (tmp_path / "openai.config.toml").write_text(
        'model = "gpt-5.4"\n'
        'model_provider = "openai"\n'
        'openai_base_url = "https://example.invalid/v1"\n',
        encoding="utf-8",
    )

    provider = ResponsesProviderConfig.from_codex_config(config_path, "openai")

    assert provider.model == "gpt-5.4"
    assert provider.provider_name == "openai"
    assert provider.base_url == "https://example.invalid/v1"
    assert provider.api_key_env == "OPENAI_API_KEY"


def test_provider_config_preserves_explicit_openai_provider(tmp_path) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        'model = "local-model"\n'
        'model_provider = "openai"\n'
        "[model_providers.openai]\n"
        'base_url = "http://localhost:8000/v1"\n',
        encoding="utf-8",
    )

    provider = ResponsesProviderConfig.from_codex_config(config_path)

    assert provider.base_url == "http://localhost:8000/v1"
    assert provider.api_key_env is None
    assert provider.api_key() is None


def test_provider_config_rejects_unknown_provider(tmp_path) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        'model = "gpt-5.4"\nmodel_provider = "missing"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown Codex model provider: missing"):
        ResponsesProviderConfig.from_codex_config(config_path)


@pytest.mark.parametrize("model", ["gpt-test", "gpt-5.6-sol"])
def test_user_message_names_survive_rollouts_but_never_enter_model_payload(tmp_path, model):
    history = [
        UserMessage("first", name="reviewer"), UserMessage("unnamed"),
        UserMessage("empty name", name=""), AssistantMessage("done"),
    ]
    recorder = SessionRolloutRecorder.create(
        tmp_path, "00000000-0000-7000-8000-000000000000", tmp_path, "test", None, "",
    )
    recorder.append_history_items(history)
    resumed = load_resumed_session_path(recorder.rollout_path)["history"]
    assert resumed == tuple(history)
    recorder.append_compacted_history(history)
    tail = UserMessage("after checkpoint", name="planner")
    recorder.append_history_items([tail])
    restored = load_resumed_session_path(recorder.rollout_path)["history"]
    assert restored == tuple(history + [tail])
    client = ResponsesModelClient(ResponsesProviderConfig(
        model=model, provider_name="demo", base_url="https://example.com/v1", api_key_env=None,
    ))
    plain = [replace(item, name="user") if isinstance(item, UserMessage) else item for item in restored]
    assert client._build_payload(Prompt(input=list(restored), tools=[])) == client._build_payload(
        Prompt(input=plain, tools=[])
    )


def test_build_payload_omits_tool_choice_when_no_tools() -> "None":
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="gpt-test",
            provider_name="demo",
            base_url="https://example.com/v1",
            api_key_env=None,
        ),
        session_id="00000000-0000-7000-8000-000000000000",
    )

    payload = client._build_payload(
        Prompt(
            input=[UserMessage(text="hello")],
            tools=[],
            parallel_tool_calls=False,
            base_instructions="Be concise.",
        )
    )

    assert "tool_choice" not in payload


def test_provider_config_allows_provider_without_env_key(tmp_path) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                'model = "demo-model"',
                'model_provider = "local"',
                "",
                "[model_providers.local]",
                'base_url = "http://localhost:8000/v1"',
                'wire_api = "responses"',
                "",
                "[model_providers.example-chat]",
                'base_url = "https://provider.example.invalid/v1"',
                'wire_api = "responses"',
            ]
        )
    )
    (tmp_path / "step.config.toml").write_text(
        'model = "step-3.5-flash-2603"\nmodel_provider = "example-chat"\n',
        encoding="utf-8",
    )

    provider = ResponsesProviderConfig.from_codex_config(config_path, "step")

    assert provider.provider_name == "example-chat"
    assert provider.base_url == "https://provider.example.invalid/v1"
    assert provider.api_key_env is None
    assert provider.api_key() is None


@pytest.mark.parametrize(
    ("model", "expected_effort"),
    [
        ("gpt-5.6-sol", "low"),
        ("gpt-5.6-terra", "medium"),
        ("gpt-5.6-luna", "medium"),
    ],
)
def test_provider_config_uses_gpt56_model_metadata_defaults(
    model,
    expected_effort,
) -> "None":
    provider = ResponsesProviderConfig(
        model=model,
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
    )

    assert provider.use_responses_lite() is True
    assert provider.effective_reasoning_effort() == expected_effort
    assert provider.effective_reasoning_summary() is None
    assert provider.effective_verbosity() == "low"


@pytest.mark.parametrize("model", [
    "step4pro-v2-final",
    "step5-merge492mm-2315g56-b300-1113",
])
def test_explicit_model_slug_preserves_request_model(model):
    provider = ResponsesProviderConfig(
        model, "demo", "http://localhost:8000/v1", None, model_slug="step-5-preview",
    )
    client = ResponsesModelClient(provider)

    payload = client._build_payload(Prompt(input=(UserMessage("hello"),), tools=()))

    assert provider.metadata()["slug"] == "step-5-preview"
    assert client.model == model
    assert payload["model"] == model
    assert "model_slug" not in payload

    child = client.with_overrides(model="different-deployment")
    assert child._config.metadata() is provider.metadata()
    assert child._build_payload(Prompt(input=(), tools=()))["model"] == "different-deployment"


def test_vllm_provider_does_not_override_model_metadata():
    provider = ResponsesProviderConfig("gpt-6-astra", "vllm", "http://localhost:8000/v1", None)
    assert provider.metadata()["slug"] == "gpt-6-astra"


@pytest.mark.parametrize(
    ("service_tier", "expected"),
    [
        ("fast", "priority"),
        ("priority", "priority"),
        ("default", None),
        ("flex", None),
        ("unsupported", None),
    ],
)
def test_provider_config_resolves_supported_service_tier(
    service_tier,
    expected,
) -> "None":
    provider = ResponsesProviderConfig(
        model="gpt-5.6-sol",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        service_tier=service_tier,
    )

    assert provider.effective_service_tier() == expected


def test_provider_config_omits_service_tier_for_unknown_model() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        service_tier="fast",
    )

    assert provider.effective_service_tier() is None


def test_effort_updates_preserve_client_identity_and_child_overrides():
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            "gpt-6-astra",
            "demo",
            "https://example.invalid/v1",
            None,
            reasoning_effort="medium",
        )
    )
    headers = client._build_headers(Prompt(input=[], tools=[]))
    existing_child = client.with_overrides()
    client.reasoning_effort = "high"
    assert existing_child.reasoning_effort == "medium"
    assert client.with_overrides().reasoning_effort == "high"
    assert client.with_overrides(reasoning_effort="low").reasoning_effort == "low"
    assert client._build_headers(Prompt(input=[], tools=[])) == headers
    client.reasoning_effort = None
    assert client.reasoning_effort == "low"
    assert client.with_overrides(model="gpt-oss-120b").reasoning_effort == "medium"
    client.model = "custom-model"
    assert client.reasoning_effort is None


@pytest.mark.parametrize(
    "base_url,expected",
    [
        (
            "https://user:example-password@example.invalid/v1?key=example-key#private",
            "https://example.invalid/v1",
        ),
        ("http://user:example-password@[::1]:8000/v1", "http://[::1]:8000/v1"),
    ],
)
def test_client_endpoint_omits_credentials(base_url, expected):
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            "custom-model",
            "demo",
            base_url,
            None,
            query_params={"api-key": "example-query-key"},
        )
    )
    assert client.endpoint == expected
    assert client._config.base_url == base_url


def test_responses_model_client_builds_responses_payload() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
        reasoning_effort="medium",
        reasoning_summary="detailed",
        verbosity="low",
    )
    client = ResponsesModelClient(provider)
    prompt = Prompt(
        input=[
            ContextMessage(
                role="developer",
                content_items=(
                    {"type": "input_text", "text": "first developer block"},
                    {"type": "input_text", "text": "second developer block"},
                ),
            ),
            UserMessage(text="hi"),
            AssistantMessage(text="hello"),
            ToolCall(call_id="call_1", name="echo", arguments={"text": "hello"}),
            ToolResult(
                call_id="call_1", name="echo", output={"text": "hello"}, success=True
            ),
            ToolCall(
                call_id="call_2",
                name="apply_patch",
                arguments="*** Begin Patch\n*** End Patch",
                tool_type="custom",
            ),
            ToolResult(
                call_id="call_2",
                name="apply_patch",
                output="patched",
                success=False,
                tool_type="custom",
            ),
        ],
        tools=[
            ToolSpec(
                name="echo",
                description="Echo text.",
                input_schema={"type": "object"},
                output_schema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            ),
            ToolSpec(
                name="apply_patch",
                description="Apply a patch.",
                tool_type="custom",
                format={
                    "type": "grammar",
                    "syntax": "lark",
                    "definition": "start: /.+/",
                },
            ),
            ToolSpec(
                name="web_search",
                description="Web search.",
                tool_type="web_search",
                options={"external_web_access": True},
            ),
        ],
        parallel_tool_calls=True,
        base_instructions="Be concise.",
    )

    payload = client._build_payload(prompt)

    assert payload["model"] == "demo-model"
    assert "instructions" not in payload
    assert payload["parallel_tool_calls"] is True
    assert payload["prompt_cache_key"] is not None
    assert payload["reasoning"] == {"effort": "medium", "summary": "detailed"}
    assert payload["text"] == {"verbosity": "low"}
    assert payload["input"][0]["role"] == "developer"
    assert payload["input"][0]["content"][0]["type"] == "input_text"
    assert payload["input"][0]["content"][0]["text"] == "Be concise."
    assert payload["input"][0]["id"].startswith("msg_")
    assert payload["input"][1]["content"][0]["text"] == "first developer block"
    assert payload["input"][1]["content"][1]["text"] == "second developer block"
    assert payload["input"][1]["content"][0]["type"] == "input_text"
    assert payload["input"][2]["content"][0]["type"] == "input_text"
    assert payload["input"][3]["content"][0]["type"] == "output_text"
    assert payload["input"][4]["type"] == "function_call"
    assert json.loads(payload["input"][4]["arguments"]) == {"text": "hello"}
    assert payload["input"][5] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": '{"text":"hello"}',
    }
    assert payload["input"][6] == {
        "type": "custom_tool_call",
        "name": "apply_patch",
        "input": "*** Begin Patch\n*** End Patch",
        "call_id": "call_2",
    }
    assert payload["input"][7] == {
        "type": "custom_tool_call_output",
        "call_id": "call_2",
        "name": "apply_patch",
        "output": "patched",
    }
    assert payload["tools"][0]["type"] == "function"
    assert "output_schema" not in payload["tools"][0]
    assert payload["tools"][1] == {
        "type": "custom",
        "name": "apply_patch",
        "description": "Apply a patch.",
        "format": {
            "type": "grammar",
            "syntax": "lark",
            "definition": "start: /.+/",
        },
    }
    assert payload["tools"][2] == {
        "type": "web_search",
        "external_web_access": True,
    }


def test_responses_model_client_builds_responses_lite_payload() -> "None":
    provider = ResponsesProviderConfig(
        model="gpt-5.6-sol",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        service_tier="fast",
    )
    client = ResponsesModelClient(
        provider,
        session_id="00000000-0000-7000-8000-000000000000",
    )
    prompt = Prompt(
        input=[
            ContextMessage(
                role="user",
                content_items=(
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,abc",
                        "detail": "high",
                    },
                ),
            ),
            UserMessage(text="hi"),
        ],
        tools=[
            ToolSpec(
                name="echo",
                description="Echo text.",
                input_schema={"type": "object"},
            ),
        ],
        parallel_tool_calls=True,
        base_instructions="Be concise.",
    )

    payload = client._build_payload(prompt)
    headers = client._build_headers(prompt)

    assert "instructions" not in payload
    assert "tools" not in payload
    assert payload["parallel_tool_calls"] is False
    assert payload["tool_choice"] == "auto"
    assert payload["reasoning"] == {"effort": "low", "context": "all_turns"}
    assert payload["text"] == {"verbosity": "low"}
    assert payload["service_tier"] == "priority"
    assert payload["input"][0] == {
        "type": "additional_tools",
        "id": payload["input"][0]["id"],
        "role": "developer",
        "tools": [
            {
                "type": "namespace",
                "name": "functions",
                "description": "",
                "tools": [{
                    "type": "function",
                    "name": "echo",
                    "description": "Echo text.",
                    "parameters": {"type": "object"},
                    "strict": False,
                }],
            }
        ],
    }
    assert payload["input"][1] == {
        "type": "message",
        "id": payload["input"][1]["id"],
        "role": "developer",
        "content": [{"type": "input_text", "text": "Be concise."}],
    }
    assert payload["input"][2]["content"][0] == {
        "type": "input_image",
        "image_url": "data:image/png;base64,abc",
    }
    assert payload["input"][3]["content"][0]["text"] == "hi"
    assert headers[RESPONSES_LITE_HEADER] == "true"
    namespace = uuid.uuid5(uuid.NAMESPACE_OID, client._session_id)
    assert payload["input"][0]["id"] == "at_" + str(
        uuid.uuid5(
            namespace,
            json.dumps(
                payload["input"][0]["tools"], ensure_ascii=False, separators=(",", ":")
            ),
        )
    )
    assert payload["input"][1]["id"] == "msg_" + str(
        uuid.uuid5(namespace, "Be concise.")
    )
    assert client._build_payload(prompt) == payload
    changed = client._build_payload(
        replace(prompt, base_instructions="Different instructions.")
    )
    assert changed["input"][0] == payload["input"][0]
    assert changed["input"][1]["id"] != payload["input"][1]["id"]
    resumed = ResponsesModelClient(provider, session_id=client._session_id)
    assert resumed._build_payload(prompt) == payload


def test_suffixed_model_keeps_wire_name_and_uses_matching_metadata():
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="gpt-6-astra:caishi-azure",
            provider_name="capture",
            base_url="http://127.0.0.1:1/v1",
            api_key_env=None,
            reasoning_effort="xhigh",
        )
    )
    payload = client._build_payload(
        Prompt(input=[], tools=[], base_instructions="Fixture.")
    )
    assert payload["model"] == "gpt-6-astra:caishi-azure"
    assert "instructions" not in payload and "tools" not in payload
    assert payload["input"][0]["type"] == "additional_tools"
    assert payload["input"][1]["content"] == [
        {"type": "input_text", "text": "Fixture."}
    ]
    assert payload["reasoning"] == {"effort": "xhigh", "context": "all_turns"}
    assert payload["text"] == {"verbosity": "low"}


def test_model_items_replay_metadata_and_raw_arguments_after_resume(tmp_path):
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="gpt-5.4",
            provider_name="capture",
            base_url="http://127.0.0.1:1/v1",
            api_key_env=None,
        )
    )
    payloads = [
        {
            "type": "message",
            "role": "assistant",
            "id": "msg_comment",
            "phase": "commentary",
            "content": [
                {"type": "output_text", "text": "First."},
                {"type": "output_text", "text": "Second."},
            ],
        },
        {
            "type": "reasoning",
            "id": "rs_fixture",
            "summary": [],
            "encrypted_content": "fixture-only",
            "content": None,
        },
        {
            "type": "function_call",
            "id": "fc_fixture",
            "namespace": "functions",
            "call_id": "call_fixture",
            "name": "exec_command",
            "arguments": '{ "cmd": "printf 测试", "max_output_tokens": 100 }',
        },
        {
            "type": "custom_tool_call",
            "id": "ctc_fixture",
            "status": "completed",
            "call_id": "custom_fixture",
            "name": "apply_patch",
            "input": "*** Begin Patch\n*** End Patch",
        },
        {
            "type": "message",
            "role": "assistant",
            "id": "msg_answer",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": "Done."}],
        },
    ]
    items = [client._parse_output_item(payload) for payload in payloads]
    assert [item.serialize() for item in items] == payloads
    assert items[0].text == "First.Second."
    assert items[2].arguments == {"cmd": "printf 测试", "max_output_tokens": 100}
    history = (
        [UserMessage("start")]
        + items[:3]
        + [
            ToolResult("call_fixture", "exec_command", "result", id="fco_fixture"),
            items[3],
            ToolResult(
                "custom_fixture",
                "apply_patch",
                "patched",
                tool_type="custom",
                id="cto_fixture",
            ),
            items[4],
        ]
    )
    recorder = SessionRolloutRecorder.create(
        tmp_path,
        "00000000-0000-7000-8000-000000000000",
        tmp_path,
        "codex_exec",
        "capture",
        "Fixture instructions.",
    )
    recorder.append_history_items(history)
    resumed = load_resumed_session_path(recorder.rollout_path)
    assert [item.serialize() for item in resumed["history"]] == [
        item.serialize() for item in history
    ]
    recorder.append_compacted_history(history)
    compacted = load_resumed_session_path(recorder.rollout_path)
    assert [item.serialize() for item in compacted["history"]] == [
        item.serialize() for item in history
    ]


@pytest.mark.parametrize(
    "content, retained",
    [
        (None, True),
        ([], False),
        ([{"type": "reasoning_text", "text": "Fixture"}], True),
    ],
)
def test_reasoning_replay_matches_upstream_optional_fields(content, retained):
    original = {"type": "reasoning", "summary": [], "content": content}
    serialized = ReasoningItem(original).serialize()
    assert ("content" in serialized) is retained
    assert serialized["encrypted_content"] is None
    assert "encrypted_content" not in original
    assert (
        ReasoningItem({"type": "reasoning", "summary": []}).serialize()["content"]
        is None
    )


def test_responses_model_client_can_disable_lite_for_compat_transport() -> "None":
    provider = ResponsesProviderConfig(
        model="gpt-6-astra",
        provider_name="vllm",
        base_url="http://127.0.0.1:18000/v1",
        api_key_env=None,
        responses_lite_override=False,
    )
    client = ResponsesModelClient(provider)

    prompt = Prompt(
        input=[UserMessage(text="hi")],
        tools=[],
        base_instructions="Be concise.",
    )
    payload = client._build_payload(prompt)
    headers = client._build_headers(prompt)

    assert provider.use_responses_lite() is False
    assert "instructions" not in payload
    assert payload["tools"] == []
    assert payload["input"][0]["type"] == "message"
    assert payload["input"][0]["role"] == "developer"
    assert payload["input"][0]["content"] == [
        {"type": "input_text", "text": "Be concise."}
    ]
    assert RESPONSES_LITE_HEADER not in headers


def test_responses_lite_payload_respects_explicit_reasoning_and_verbosity() -> "None":
    provider = ResponsesProviderConfig(
        model="gpt-5.6-sol",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        reasoning_effort="ultra",
        reasoning_summary="auto",
        verbosity="medium",
    )
    client = ResponsesModelClient(provider)

    payload = client._build_payload(
        Prompt(
            input=[UserMessage(text="hi")],
            tools=[],
            base_instructions="Be concise.",
        )
    )

    assert payload["reasoning"] == {
        "effort": "ultra",
        "summary": "auto",
        "context": "all_turns",
    }
    assert payload["text"] == {"verbosity": "medium"}


@pytest.mark.parametrize("selected, wire", [
    (None, "low"), ("low", "low"), ("medium", "medium"), ("high", "high"),
    ("xhigh", "xhigh"), ("max", "max"), ("ultra", "xhigh"),
    ("persistent", "disabled"), ("gateway-custom", "gateway-custom"),
])
def test_gpt63_astra_responses_effort_for_deployment_alias(selected, wire):
    client = ResponsesModelClient(ResponsesProviderConfig(
        "my-deployment", "demo", "https://example.invalid/v1", None,
        model_slug="gpt-6.3-astra", reasoning_effort=selected,
    ))
    payload = client._build_payload(Prompt(input=[UserMessage("hi")], tools=[]))
    assert client.reasoning_effort == (selected or "low")
    assert payload["model"] == "my-deployment"
    assert payload["reasoning"] == {"effort": wire, "context": "all_turns"}
    assert payload["text"] == {"verbosity": "low"}
    assert payload["input"][0]["type"] == "additional_tools"


@pytest.mark.parametrize("lite", [False, True])
def test_user_input_images_keep_order_and_respect_lite_detail(lite):
    from tests.fakes import png_image_part

    image = png_image_part()
    content = [dict(image, detail="high"), {"type": "input_text", "text": "compare"},
               {"type": "input_image", "file_id": "file-123"},
               {"type": "input_image", "image_url": "https://example.org/photo.jpg"}]
    msg = UserMessage.from_content(content)
    client = ResponsesModelClient(ResponsesProviderConfig(
        "gpt-6.3-astra", "demo", "https://example.invalid/v1", None, responses_lite_override=lite,
    ))
    actual = client._build_payload(Prompt(input=[msg], tools=[]))["input"][-1]["content"]
    assert actual == [image if lite else content[0], *content[1:]]
    assert msg.serialize()["content"] == content


def test_gpt63_astra_retains_audio_in_responses_input_and_tool_output():
    from tests.fakes import wav_audio_part

    audio = wav_audio_part()
    prompt = Prompt(input=[
        UserMessage.from_content([audio]),
        ToolResult("call-1", "exec", "", content_items=(audio,), tool_type="custom"),
    ], tools=[])
    provider = ResponsesProviderConfig(
        "gpt-6.3-astra", "demo", "https://example.invalid/v1", None,
    )
    for model in ("gpt-6.2-astra", "gpt-6.3-astra"):
        client = ResponsesModelClient(replace(provider, model=model))
        user, result = client._build_payload(prompt)["input"][-2:]
        assert user["content"] == result["output"]
        if model == "gpt-6.3-astra":
            assert user["content"] == [audio]
        else:
            assert user["content"][0]["type"] == "input_text"


def test_responses_payload_omits_default_service_tier() -> "None":
    provider = ResponsesProviderConfig(
        model="gpt-5.6-sol",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        service_tier="default",
    )
    client = ResponsesModelClient(provider)

    payload = client._build_payload(
        Prompt(
            input=[UserMessage(text="hi")],
            tools=[],
        )
    )

    assert "service_tier" not in payload


@pytest.mark.asyncio
async def test_responses_model_client_lists_models_from_provider(monkeypatch) -> "None":
    requests_seen: "typing.List[str]" = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: "str", *args) -> "None":
            del format, args

        def do_GET(self) -> "None":
            requests_seen.append(self.path)
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {"id": "demo-model", "object": "model"},
                        {"id": "alt-model", "object": "model"},
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()
    monkeypatch.setenv("DUMMY_KEY", "test-key")

    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="demo-model",
            provider_name="demo",
            base_url=f"http://127.0.0.1:{httpd.server_port}/v1",
            api_key_env="DUMMY_KEY",
        )
    )

    try:
        models = await client.list_models()
    finally:
        httpd.shutdown()
        server_thread.join(timeout=5)
        httpd.server_close()

    assert models == ["demo-model", "alt-model"]
    assert requests_seen == ["/v1/models"]


def test_responses_model_client_payload_matches_hardcoded_reference() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
        reasoning_effort="medium",
        reasoning_summary="detailed",
        verbosity="low",
    )
    client = ResponsesModelClient(
        provider,
        session_id="00000000-0000-7000-8000-000000000000",
    )
    prompt = Prompt(
        input=[
            ContextMessage(
                role="developer",
                content_items=(
                    {"type": "input_text", "text": "first developer block"},
                    {"type": "input_text", "text": "second developer block"},
                ),
            ),
            UserMessage(text="hi"),
            AssistantMessage(text="hello"),
            ToolCall(call_id="call_1", name="echo", arguments={"text": "hello"}),
            ToolResult(call_id="call_1", name="echo", output={"text": "hello"}),
            ToolCall(
                call_id="call_2",
                name="apply_patch",
                arguments="*** Begin Patch\n*** End Patch",
                tool_type="custom",
            ),
            ToolResult(
                call_id="call_2",
                name="apply_patch",
                output="patched",
                tool_type="custom",
            ),
        ],
        tools=[
            ToolSpec(
                name="echo",
                description="Echo text.",
                input_schema={"type": "object"},
                output_schema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            ),
            ToolSpec(
                name="apply_patch",
                description="Apply a patch.",
                tool_type="custom",
                format={
                    "type": "grammar",
                    "syntax": "lark",
                    "definition": "start: /.+/",
                },
            ),
            ToolSpec(
                name="web_search",
                description="Web search.",
                tool_type="web_search",
                options={"external_web_access": True},
            ),
        ],
        parallel_tool_calls=True,
        base_instructions="Be concise.",
    )

    payload = client._build_payload(prompt)

    assert payload == json.loads(EXPECTED_RESPONSES_REQUEST_BODY_JSON)


def test_responses_model_client_builds_codex_headers_and_stable_session_id(
    monkeypatch,
) -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
        sandbox_mode="danger-full-access",
        beta_features_header="guardian_approval",
    )
    monkeypatch.setenv("DUMMY_KEY", "test-key")
    client = ResponsesModelClient(provider, originator="codex_exec")
    prompt = Prompt(
        input=[UserMessage(text="hi")],
        tools=[],
        turn_id="turn_123",
        turn_metadata={"turn_id": "turn_123", "sandbox": "none"},
    )

    headers = client._build_headers(prompt)
    payload = client._build_payload(prompt)
    overridden = client.with_overrides(model="other-model")
    subagent = client.with_overrides(
        model="other-model",
        session_id="agent_123",
        openai_subagent="collab_spawn",
    )
    overridden_headers = overridden._build_headers(prompt)
    subagent_headers = subagent._build_headers(prompt)
    subagent_payload = subagent._build_payload(prompt)

    assert headers["x-client-request-id"] == payload["prompt_cache_key"]
    assert headers["session_id"] == payload["prompt_cache_key"]
    assert headers["originator"] == "codex_exec"
    assert headers["x-codex-beta-features"] == "guardian_approval"
    assert headers["x-codex-turn-metadata"] == '{"turn_id":"turn_123","sandbox":"none"}'
    assert re.match(
        r"^codex_exec/0\.153\.4 \(.+; .+\) .+ \(codex-exec; 0\.153\.4\)$",
        headers["user-agent"],
    )
    assert "accept-encoding" not in headers
    assert "connection" not in headers
    assert overridden_headers["x-client-request-id"] == headers["x-client-request-id"]
    assert subagent_headers["x-client-request-id"] == "agent_123"
    assert subagent_headers["session_id"] == "agent_123"
    assert subagent_headers["x-openai-subagent"] == "collab_spawn"
    assert subagent_payload["prompt_cache_key"] == "agent_123"


def test_responses_model_client_omits_authorization_when_provider_has_no_env_key() -> (
    "None"
):
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
    )
    client = ResponsesModelClient(provider)
    prompt = Prompt(
        input=[UserMessage(text="hi")],
        tools=[],
        turn_id="turn_123",
        turn_metadata={"turn_id": "turn_123", "sandbox": "none"},
    )

    headers = client._build_headers(prompt)
    model_headers = client._build_model_list_headers()

    assert "authorization" not in headers
    assert "authorization" not in model_headers


@pytest.mark.parametrize("resumed", [False, True])
def test_responses_model_client_wire_headers_and_body_match_builders(
    tmp_path,
    monkeypatch,
    resumed,
) -> "None":
    capture_root = tmp_path / "capture"
    capture_store = CaptureStore(capture_root)
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        build_handler(capture_store, "demo-model", "OK"),
    )
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url=f"http://127.0.0.1:{httpd.server_port}/v1",
        api_key_env="DUMMY_KEY",
        sandbox_mode="danger-full-access",
        beta_features_header="guardian_approval",
        http_headers={"X-Static": "static"},
        env_http_headers={"X-Custom-Token": "DUMMY_KEY"},
    )
    monkeypatch.setenv("DUMMY_KEY", "test-key")
    client = ResponsesModelClient(
        provider,
        session_id="00000000-0000-7000-8000-000000000000",
        originator="codex_exec",
    )
    answers = '{"answers":{"choice":{"answers":["Alpha"]}}}'
    history = [
        UserMessage(text="Ask me to choose"),
        ToolCall(
            "call_question",
            "request_user_input",
            {
                "questions": [
                    {
                        "id": "choice",
                        "header": "Choice",
                        "question": "Choose a path",
                        "options": [{"label": "Alpha", "description": "Path A"}],
                    }
                ]
            },
        ),
        ToolResult("call_question", "request_user_input", answers, success=True),
    ]
    if resumed:
        entries = [
            {"type": "session_meta", "payload": {"id": client._session_id}},
            {
                "type": "event_msg",
                "payload": {"type": "user_message", "message": history[0].text},
            },
        ] + [
            {"type": "response_item", "payload": item.serialize()}
            for item in history[1:]
        ]
        # Old rollouts included this local field in the serialized response item.
        entries[-1]["payload"]["success"] = True
        rollout = tmp_path / "legacy.jsonl"
        original = "\n".join(json.dumps(entry) for entry in entries) + "\n"
        rollout.write_text(original, encoding="utf-8")
        history = load_resumed_session_path(rollout)["history"]
        assert rollout.read_text(encoding="utf-8") == original
    prompt = Prompt(
        input=history,
        tools=[],
        turn_id="turn_123",
        turn_metadata={"turn_id": "turn_123", "sandbox": "none"},
        base_instructions="Be concise.",
    )

    try:
        assert client.list_models_sync() == ["demo-model"]
        response = client._complete_sync(prompt)
    finally:
        httpd.shutdown()
        server_thread.join(timeout=5)
        httpd.server_close()

    assert response.items == [AssistantMessage(text="OK")]

    request_files = sorted(capture_root.glob("*_POST_*.json"))
    assert len(request_files) == 1
    request = json.loads(request_files[0].read_text())
    headers = _normalized_headers(request["headers"])

    assert request["body"] == client._build_payload(prompt)
    assert request["body"]["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call_question",
        "output": answers,
    }
    assert prompt.input[-1].success is True
    for key, value in client._build_headers(prompt).items():
        assert headers[key.lower()] == value
    assert headers.get("accept-encoding") == "identity"
    assert "connection" not in headers
    captures = [json.loads(path.read_text()) for path in capture_root.glob("*_*.json")]
    assert len(captures) == 2
    for capture in captures:
        captured_headers = _normalized_headers(capture["headers"])
        assert captured_headers["x-static"] == "static"
        assert captured_headers["x-custom-token"] == "test-key"


def test_client_and_rollout_use_pinned_codex_version_without_probe(
    monkeypatch, tmp_path
) -> "None":
    def reject_subprocess(*args, **kwargs):
        raise AssertionError("version metadata must not launch a subprocess")

    monkeypatch.setenv("TERM_PROGRAM", "")
    monkeypatch.setattr(get_env.subprocess, "run", reject_subprocess)
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    monkeypatch.setenv("DUMMY_KEY", "test-key")
    client = ResponsesModelClient(provider, originator="codex-tui")

    headers = client._build_headers(Prompt(input=[UserMessage(text="hi")], tools=[]))

    assert headers["originator"] == "codex-tui"
    assert re.match(
        r"^codex-tui/0\.153\.4 \(.+; .+\) .+ \(codex-tui; 0\.153\.4\)$",
        headers["user-agent"],
    )
    recorder = SessionRolloutRecorder.create(
        tmp_path, client._session_id, tmp_path, "codex-tui", "demo", "Be concise."
    )
    recorder.append_history_items([UserMessage("hi")])
    metadata = json.loads(
        recorder.rollout_path.read_text(encoding="utf-8").splitlines()[0]
    )
    assert metadata["payload"]["cli_version"] == "0.153.4"


def test_responses_model_client_serializes_prompt_turn_metadata(monkeypatch) -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
        sandbox_mode="danger-full-access",
    )
    monkeypatch.setenv("DUMMY_KEY", "test-key")
    client = ResponsesModelClient(provider, originator="codex-tui")

    headers = client._build_headers(
        Prompt(
            input=[UserMessage(text="hi")],
            tools=[],
            turn_id="turn_123",
            turn_metadata={
                "turn_id": "turn_123",
                "sandbox": "none",
                "workspaces": {
                    "/repo": {
                        "latest_git_commit_hash": "abc123",
                        "associated_remote_urls": {
                            "origin": "git@example.com:repo.git"
                        },
                        "has_changes": True,
                    }
                },
            },
        )
    )
    metadata = json.loads(headers["x-codex-turn-metadata"])

    assert metadata == {
        "turn_id": "turn_123",
        "sandbox": "none",
        "workspaces": {
            "/repo": {
                "latest_git_commit_hash": "abc123",
                "associated_remote_urls": {"origin": "git@example.com:repo.git"},
                "has_changes": True,
            }
        },
    }


def test_responses_model_client_serializes_reasoning_item_in_input() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(
        provider, session_id="00000000-0000-7000-8000-000000000000"
    )
    prompt = Prompt(
        input=[
            ReasoningItem(
                payload={
                    "type": "reasoning",
                    "summary": [],
                    "content": None,
                    "encrypted_content": "encrypted-token",
                }
            )
        ],
        tools=[],
    )

    payload = client._build_payload(prompt)

    assert payload["input"] == [
        {
            "type": "reasoning",
            "summary": [],
            "content": None,
            "encrypted_content": "encrypted-token",
        }
    ]


def test_responses_model_client_parses_sse_stream() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(provider)
    events: "typing.List[ModelEvent]" = []
    stream = [
        b"event: response.created\n",
        b'data: {"type":"response.created"}\n',
        b"\n",
        b"event: response.output_item.done\n",
        b'data: {"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_1","name":"echo","arguments":"{\\"text\\":\\"hello\\"}"}}\n',
        b"\n",
        b"event: response.output_item.done\n",
        b'data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}}\n',
        b"\n",
        b"event: response.completed\n",
        b'data: {"type":"response.completed","response":{"usage":{"input_tokens":11,"output_tokens":7,"total_tokens":18}}}\n',
        b"\n",
    ]

    with EventScope.observe(events.append):
        response = client._parse_stream(stream)

    assert len(response.items) == 2
    assert isinstance(response.items[0], ToolCall)
    assert response.items[0].arguments == {"text": "hello"}
    assert isinstance(response.items[1], AssistantMessage)
    assert response.items[1].text == "done"
    assert events[-1] == TokenCountEvent(
        {
            "input_tokens": 11,
            "output_tokens": 7,
            "total_tokens": 18,
        }
    )
    assert response.usage == events[-1].usage
    events[-1].usage.clear()
    assert response.usage["total_tokens"] == 18


def test_responses_model_client_formats_transport_stream_errors(monkeypatch) -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="http://127.0.0.1:8000/v1",
        api_key_env=None,
    )
    client = ResponsesModelClient(
        provider,
        session_id="00000000-0000-7000-8000-000000000000",
    )

    class _BrokenResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.created"
            yield b'data: {"type":"response.created"}'
            yield b""
            yield b"event: response.output_text.delta"
            yield b'data: {"type":"response.output_text.delta","delta":"partial"}'
            yield b""
            raise requests.exceptions.ChunkedEncodingError("Response ended prematurely")

    def fake_send(self, request, timeout, allow_redirects, **settings):
        del self, request, timeout, allow_redirects, settings
        return _BrokenResponse()

    monkeypatch.setattr(requests.Session, "send", fake_send)

    with pytest.raises(RuntimeError) as exc_info:
        client._complete_sync(
            Prompt(input=[UserMessage(text="hi")], tools=[]),
        )

    message = str(exc_info.value)
    assert message.startswith("responses request failed while reading the HTTP stream")
    assert "- provider: demo" in message
    assert "- model: demo-model" in message
    assert "- request: POST http://127.0.0.1:8000/v1/responses" in message
    assert "- session_id: 00000000-0000-7000-8000-000000000000" in message
    assert "- raw_lines_received: 6" in message
    assert "- sse_events_received: 2" in message
    assert "- output_items_received: 0" in message
    assert "- last_sse_event: response.output_text.delta" in message
    assert "- last_event_type: response.output_text.delta" in message
    assert (
        '- last_payload_excerpt: {"type":"response.output_text.delta","delta":"partial"}'
        in message
    )
    assert "- exception: ChunkedEncodingError" in message
    assert "- detail: Response ended prematurely" in message
    assert "local `responses_server`" in message


def test_responses_model_client_formats_incomplete_stream_errors() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(provider)
    stream = [
        b"event: response.output_text.delta\n",
        b'data: {"type":"response.output_text.delta","delta":"partial"}\n',
        b"\n",
    ]

    with pytest.raises(RuntimeError) as exc_info:
        client._parse_stream(stream)

    message = str(exc_info.value)
    assert message.startswith("responses stream ended before `response.completed`")
    assert "- provider: demo" in message
    assert "- model: demo-model" in message
    assert "- request: POST https://example.com/v1/responses" in message
    assert "- last_event: response.output_text.delta" in message
    assert "- output_items_received: 0" in message
    assert "the stream ended without a terminal `response.completed` event" in message


def test_responses_model_client_raises_response_incomplete_with_partial_items() -> (
    "None"
):
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(provider)
    events: "typing.List[ModelEvent]" = []
    stream = [
        b"event: response.output_text.delta\n",
        b'data: {"type":"response.output_text.delta","delta":"partial summary"}\n',
        b"\n",
        b"event: response.output_item.done\n",
        b'data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"partial summary"}]}}\n',
        b"\n",
        b"event: response.incomplete\n",
        b'data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}\n',
        b"\n",
    ]

    with pytest.raises(ResponsesIncompleteError) as exc_info:
        with EventScope.observe(events.append):
            client._parse_stream(stream)

    message = str(exc_info.value)
    assert message.startswith("responses stream ended with `response.incomplete`")
    assert "- reason: max_output_tokens" in message
    assert exc_info.value.reason == "max_output_tokens"
    assert "- output_items_received: 1" in message
    assert [
        item.text
        for item in exc_info.value.partial_items
        if isinstance(item, AssistantMessage)
    ] == ["partial summary"]
    assert events == [AssistantDeltaEvent("partial summary")]


def test_responses_model_client_incomplete_does_not_promote_text_deltas_to_items() -> (
    "None"
):
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(provider)
    events: "typing.List[ModelEvent]" = []
    stream = [
        b"event: response.output_text.delta\n",
        b'data: {"type":"response.output_text.delta","delta":"partial delta only"}\n',
        b"\n",
        b"event: response.incomplete\n",
        b'data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}\n',
        b"\n",
    ]

    with pytest.raises(ResponsesIncompleteError) as exc_info:
        with EventScope.observe(events.append):
            client._parse_stream(stream)

    assert "- output_items_received: 0" in str(exc_info.value)
    assert exc_info.value.partial_items == ()
    assert events == [AssistantDeltaEvent("partial delta only")]


def test_responses_provider_default_stream_max_retries_is_five() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
    )

    assert provider.effective_stream_max_retries() == 5


@pytest.mark.asyncio
async def test_responses_model_client_retries_retryable_stream_failures() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        stream_max_retries=1,
    )
    client = ResponsesModelClient(provider)
    send_calls: "typing.List[int]" = []

    class _RetryableFailureResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.failed"
            yield (
                b'data: {"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded",'
                b'"message":"Please try again in 0ms."}}}'
            )
            yield b""

    class _SuccessfulResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.output_item.done"
            yield (
                b'data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant",'
                b'"content":[{"type":"output_text","text":"done"}]}}'
            )
            yield b""
            yield b"event: response.completed"
            yield b'data: {"type":"response.completed"}'
            yield b""

    original_send = requests.Session.send

    def fake_send(self, request, timeout, allow_redirects, **settings):
        del self, request, timeout, allow_redirects, settings
        send_calls.append(1)
        if len(send_calls) == 1:
            return _RetryableFailureResponse()
        return _SuccessfulResponse()

    requests.Session.send = fake_send
    try:
        events: "typing.List[ModelEvent]" = []
        response = await client.complete(
            Prompt(input=[UserMessage(text="hi")], tools=[]),
            events.append,
        )
    finally:
        requests.Session.send = original_send

    assert [
        item.text for item in response.items if isinstance(item, AssistantMessage)
    ] == ["done"]
    assert len(send_calls) == 2
    timings = [event for event in events if isinstance(event, ModelRequestTimingEvent)]
    assert [event.outcome for event in timings] == ["failed", "completed"]
    events = [
        event for event in events if not isinstance(event, ModelRequestTimingEvent)
    ]
    assert len(events) == 2
    assert events[0].kind == "stream_error"
    assert events[0].message == "Reconnecting... 1/1"
    assert events[1] == TokenCountEvent(None)


@pytest.mark.asyncio
async def test_responses_model_client_does_not_retry_function_argument_parse_errors(
    monkeypatch,
) -> "None":
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="demo",
            provider_name="demo",
            base_url="https://example.invalid/v1",
            api_key_env=None,
            stream_max_retries=1,
        )
    )
    requests_seen = []
    events = []

    def send_response(session, request, **kwargs):
        requests_seen.append(request.body)
        payload = {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": "invalid",
                "name": "echo",
                "arguments": '{"text":',
            },
        }
        response = requests.Response()
        response.status_code = 200
        response._content = (
            "data: "
            + json.dumps(payload)
            + "\n\n"
            + 'data: {"type":"response.completed"}\n\n'
        ).encode("utf-8")
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "send", send_response)
    with pytest.raises(json.JSONDecodeError):
        await client.complete(
            Prompt(input=[UserMessage(text="call echo")], tools=[]),
            events.append,
        )
    assert len(requests_seen) == 1
    assert not [event for event in events if event.kind == "stream_error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, recover, max_retries, expected_error",
    [
        ('{"session_id":1073 "yield_time_ms":80000}', True, 1, None),
        (
            '{"session_id":1073 "yield_time_ms":80000}',
            False,
            1,
            ResponsesRetryableError,
        ),
        (
            '{"session_id":1073 "yield_time_ms":80000}',
            False,
            0,
            ResponsesRetryableError,
        ),
        ("[]", False, 1, ResponsesApiError),
    ],
)
async def test_responses_model_client_retries_compat_function_argument_errors(
    tmp_path, monkeypatch, arguments, recover, max_retries, expected_error
):
    from responses_server import CompatServerConfig, ManagedResponseServer
    from tests.responses_server.fake_chat_completions_server import (
        CaptureStore as ChatCaptureStore,
        build_test_server,
        build_text_chunks,
    )

    executed = []
    requests_seen = []
    events = []

    class RecordingTool(BaseTool):
        name = "echo"
        description = "Record tool execution."
        input_schema = {"type": "object"}

        async def run(self, context, args):
            executed.append(args["text"])
            return args["text"]

    def echo_call(text):
        return {
            "index": 0,
            "type": "function",
            "id": text,
            "function": {
                "name": "echo",
                "arguments": json.dumps({"text": text}),
            },
        }

    def tool_chunks(calls):
        return [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": calls},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ]

    streams = [
        tool_chunks([echo_call("previous")]),
        tool_chunks(
            [
                echo_call("discarded"),
                {
                    "index": 1,
                    "type": "function",
                    "id": "invalid",
                    "function": {
                        "name": "write_stdin",
                        "arguments": arguments,
                    },
                },
            ]
        ),
    ]
    if recover:
        streams.extend(
            [
                tool_chunks([echo_call("recovered")]),
                build_text_chunks("done"),
            ]
        )
    capture_dir = tmp_path / "chat_capture"
    fake_chat_server = build_test_server(ChatCaptureStore(capture_dir), streams)
    compat_server = ManagedResponseServer(
        CompatServerConfig(
            outcomming_base_url=f"{fake_chat_server.base_url}/v1",
        )
    )
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="demo",
            provider_name="demo",
            base_url=compat_server.base_url,
            api_key_env=None,
            stream_max_retries=max_retries,
        )
    )
    monkeypatch.setattr(client, "_retry_delay_seconds", lambda retries: 0)
    original_send = requests.Session.send

    def send_response(session, request, **kwargs):
        requests_seen.append((request.body, request.headers["session_id"]))
        return original_send(session, request, **kwargs)

    monkeypatch.setattr(requests.Session, "send", send_response)
    tools = ToolRegistry()
    tools.register(RecordingTool())
    from tests.fakes import make_agent

    agent = make_agent(
        client,
        tools,
        ContextConfig(base_instructions="Fixture.", codex_home=tmp_path, cwd=tmp_path),
        event_handler=events.append,
    )
    fake_chat_server.start()
    try:
        compat_server.start()
        try:
            if recover:
                result = await agent.run_turn([UserMessage("continue")])
                assert result.output_text == "done"
                assert result.iterations == 3
            else:
                with pytest.raises(expected_error) as exc_info:
                    await agent.run_turn([UserMessage("continue")])
                if expected_error is ResponsesRetryableError:
                    assert "response.failed" in str(exc_info.value)
                    assert "server_error" in str(exc_info.value)
        finally:
            compat_server.stop()
    finally:
        agent.shutdown()
        fake_chat_server.stop()

    if recover:
        retries = 1
    elif expected_error is ResponsesRetryableError:
        retries = max_retries
    else:
        retries = 0
    assert len(requests_seen) == (4 if recover else 2 + retries)
    downstream_requests = [
        json.loads(path.read_text(encoding="utf-8"))["body"]
        for path in sorted(capture_dir.glob("*.json"))
    ]
    assert len(downstream_requests) == len(requests_seen)
    if retries:
        assert requests_seen[1] == requests_seen[2]
        assert downstream_requests[1] == downstream_requests[2]
    expected_calls = ["previous", "recovered"] if recover else ["previous"]
    assert executed == expected_calls
    assert [
        item.call_id for item in agent.history if isinstance(item, ToolCall)
    ] == expected_calls
    assert [
        item.call_id for item in agent.history if isinstance(item, ToolResult)
    ] == expected_calls
    assert [item.text for item in agent.history if isinstance(item, UserMessage)] == [
        "continue"
    ]
    stream_errors = [event for event in events if event.kind == "stream_error"]
    assert len(stream_errors) == retries
    for event in stream_errors:
        assert "response.failed" in event.error
        assert "server_error" in event.error
        assert "write_stdin" in event.error
        assert "Expecting ',' delimiter" in event.error
        assert arguments not in event.error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcomming_api, reasoning_field",
    [
        ("chat_completions", "reasoning"),
        ("chat_completions", "reasoning_content"),
        ("messages", "thinking"),
    ],
)
async def test_responses_model_client_receives_long_compat_reasoning_without_idle_timeout(
    tmp_path, outcomming_api, reasoning_field
) -> "None":
    from responses_server import CompatServerConfig, ManagedResponseServer
    from tests.responses_server.fake_chat_completions_server import (
        CaptureStore as ChatCaptureStore,
        build_messages_server,
        build_messages_text_events,
        build_test_server,
        build_text_chunks,
    )

    model = "step-5-preview"
    reasoning_parts = ["思考%d " % index for index in range(15)]
    capture_dir = tmp_path / "chat_capture"
    capture_store = ChatCaptureStore(capture_dir)
    if outcomming_api == "messages":
        messages_events = build_messages_text_events("done", model_id=model)
        for event in messages_events[1:]:
            if "index" in event["data"]:
                event["data"]["index"] = 1
        messages_events[1:1] = [
            {
                "event": "content_block_start",
                "data": {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            },
            *[
                {
                    "event": "content_block_delta",
                    "data": {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": part},
                    },
                }
                for part in reasoning_parts
            ],
            {
                "event": "content_block_stop",
                "data": {"type": "content_block_stop", "index": 0},
            },
        ]
        fake_server = build_messages_server(
            capture_store, messages_events, model_id=model, chunk_delay_seconds=0.1
        )
    else:
        chunks = [
            {"choices": [{"index": 0, "delta": {reasoning_field: part}}]}
            for part in reasoning_parts
        ]
        chunks.extend(build_text_chunks("done", model_id=model))
        fake_server = build_test_server(
            capture_store, chunks, model_id=model, chunk_delay_seconds=0.1
        )

    compat_server = ManagedResponseServer(
        CompatServerConfig(
            outcomming_base_url=f"{fake_server.base_url}/v1",
            outcomming_api=outcomming_api,
            model_provider="stepfun",
        )
    )
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model=model,
            provider_name="stepfun",
            base_url=compat_server.base_url,
            api_key_env=None,
            stream_idle_timeout_ms=1000,
            stream_max_retries=1,
        )
    )
    events = []
    fake_server.start()
    try:
        compat_server.start()
        try:
            started = time.monotonic()
            response = await client.complete(
                Prompt(input=[UserMessage(text="hi")], tools=[]),
                lambda event: events.append((time.monotonic() - started, event)),
            )
        finally:
            compat_server.stop()
    finally:
        fake_server.stop()

    assistant_deltas = [
        (elapsed, event.delta)
        for elapsed, event in events
        if isinstance(event, AssistantDeltaEvent)
    ]
    assert len(assistant_deltas) == 1
    assert assistant_deltas[0][0] > 1.0
    assert assistant_deltas[0][1] == "done"
    assert [
        item.text for item in response.items if isinstance(item, AssistantMessage)
    ] == ["done"]
    assert [
        item.payload["content"][0]["text"]
        for item in response.items
        if isinstance(item, ReasoningItem)
    ] == ["".join(reasoning_parts)]
    assert not [event for _, event in events if event.kind == "stream_error"]
    assert len(list(capture_dir.glob("*_POST_*.json"))) == 1


@pytest.mark.asyncio
async def test_responses_model_client_retries_initial_compat_backend_disconnect(
    tmp_path, monkeypatch
) -> "None":
    import responses_server.transport as transport
    from responses_server import CompatServerConfig, ManagedResponseServer
    from tests.responses_server.fake_chat_completions_server import (
        CaptureStore as ChatCaptureStore,
        build_test_server,
        build_text_chunks,
    )

    fake_chat_server = build_test_server(
        ChatCaptureStore(tmp_path / "chat_capture"),
        build_text_chunks("done"),
    )
    fake_chat_server.start()
    compat_server = ManagedResponseServer(
        CompatServerConfig(
            outcomming_base_url=f"{fake_chat_server.base_url}/v1",
        )
    )
    compat_server.start()
    urlopen = transport.urllib.request.urlopen
    requests_seen = []

    def open_response(request, **kwargs):
        requests_seen.append(request.data)
        if len(requests_seen) == 1:
            raise http.client.RemoteDisconnected(
                "Remote end closed connection without response"
            )
        return urlopen(request, **kwargs)

    monkeypatch.setattr(transport.urllib.request, "urlopen", open_response)
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="demo-model",
            provider_name="demo",
            base_url=compat_server.base_url,
            api_key_env=None,
            stream_max_retries=1,
        )
    )
    events = []
    try:
        response = await client.complete(
            Prompt(input=[UserMessage(text="hi")], tools=[]),
            events.append,
        )
    finally:
        compat_server.stop()
        fake_chat_server.stop()

    assert [
        item.text for item in response.items if isinstance(item, AssistantMessage)
    ] == ["done"]
    assert len(requests_seen) == 2
    assert requests_seen[0] == requests_seen[1]
    stream_errors = [event for event in events if event.kind == "stream_error"]
    assert len(stream_errors) == 1
    assert stream_errors[0].message == "Reconnecting... 1/1"
    assert "RemoteDisconnected" in stream_errors[0].error
    assert "response.failed" in stream_errors[0].error
    assert "phase=waiting_response_headers" in stream_errors[0].error
    assert (
        "headers=not_received, first_chunk=not_received, chunks=0"
        in stream_errors[0].error
    )


@pytest.mark.asyncio
async def test_responses_model_client_retries_truncated_stream_without_changing_session() -> (
    "None"
):
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        stream_max_retries=1,
    )
    client = ResponsesModelClient(
        provider,
        session_id="00000000-0000-7000-8000-000000000000",
    )
    requests_seen: "typing.List[typing.Tuple[str, str]]" = []

    class _IncompleteResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.output_text.delta"
            yield (b'data: {"type":"response.output_text.delta","delta":"partial"}')
            yield b""

    class _SuccessfulResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.output_item.done"
            yield (
                b'data: {"type":"response.output_item.done","item":{"type":"message",'
                b'"role":"assistant","content":[{"type":"output_text","text":"done"}]}}'
            )
            yield b""
            yield b"event: response.completed"
            yield b'data: {"type":"response.completed"}'
            yield b""

    original_send = requests.Session.send

    def fake_send(self, request, timeout, allow_redirects, **settings):
        del self, timeout, allow_redirects, settings
        body = json.loads(request.body.decode("utf-8"))
        requests_seen.append((request.headers["session_id"], body["prompt_cache_key"]))
        if len(requests_seen) == 1:
            return _IncompleteResponse()
        return _SuccessfulResponse()

    requests.Session.send = fake_send
    try:
        events: "typing.List[ModelEvent]" = []
        response = await client.complete(
            Prompt(input=[UserMessage(text="hi")], tools=[]),
            events.append,
        )
    finally:
        requests.Session.send = original_send

    assert [
        item.text for item in response.items if isinstance(item, AssistantMessage)
    ] == ["done"]
    assert requests_seen == [
        (
            "00000000-0000-7000-8000-000000000000",
            "00000000-0000-7000-8000-000000000000",
        ),
        (
            "00000000-0000-7000-8000-000000000000",
            "00000000-0000-7000-8000-000000000000",
        ),
    ]
    stream_errors = [event for event in events if event.kind == "stream_error"]
    assert len(stream_errors) == 1
    assert stream_errors[0].message == "Reconnecting... 1/1"
    assert "response.completed" in stream_errors[0].error


@pytest.mark.asyncio
async def test_responses_model_client_does_not_retry_terminal_incomplete(monkeypatch):
    client = ResponsesModelClient(
        ResponsesProviderConfig(
            model="demo",
            provider_name="demo",
            base_url="https://example.invalid/v1",
            api_key_env=None,
            stream_max_retries=1,
        )
    )
    calls = []
    events = []

    def complete_sync(prompt):
        calls.append(prompt)
        raise ResponsesIncompleteError(
            "terminal response.incomplete",
            [AssistantMessage("done item")],
            "max_output_tokens",
        )

    monkeypatch.setattr(client, "_complete_sync", complete_sync)
    monkeypatch.setattr(client, "_retry_delay_seconds", lambda retries: 0)
    with pytest.raises(ResponsesIncompleteError):
        await client.complete(Prompt(input=[], tools=[]), events.append)
    assert len(calls) == 1
    assert events == []


@pytest.mark.asyncio
async def test_responses_model_client_does_not_retry_context_length_failed_stream() -> (
    "None"
):
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        stream_max_retries=5,
    )
    client = ResponsesModelClient(provider)
    send_calls: "typing.List[int]" = []

    class _ContextLengthFailureResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.failed"
            yield (
                b'data: {"type":"response.failed","response":{"error":{"message":'
                b"\"This model's maximum context length is 262144 tokens. However, "
                b"you requested 264568 tokens (264568 in the messages, 0 in the "
                b'completion). Please reduce the length of the messages or completion.",'
                b'"type":"context_length_exceeded"}}}'
            )
            yield b""

    original_send = requests.Session.send

    def fake_send(self, request, timeout, allow_redirects, **settings):
        del self, request, timeout, allow_redirects, settings
        send_calls.append(1)
        return _ContextLengthFailureResponse()

    requests.Session.send = fake_send
    try:
        events: "typing.List[ModelEvent]" = []
        with pytest.raises(RuntimeError, match="maximum context length"):
            await client.complete(
                Prompt(input=[UserMessage(text="hi")], tools=[]),
                events.append,
            )
    finally:
        requests.Session.send = original_send

    assert len(send_calls) == 1
    assert len(events) == 1
    assert isinstance(events[0], ModelRequestTimingEvent)
    assert events[0].outcome == "failed"


@pytest.mark.asyncio
async def test_responses_model_client_preserves_response_failed_error_code() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        stream_max_retries=5,
    )
    client = ResponsesModelClient(provider)

    class _ContextWindowFailureResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.failed"
            yield (
                b'data: {"type":"response.failed","response":{"error":{"message":'
                b'"Your input exceeds the context window of this model. Please adjust '
                b'your input and try again.","type":"context_length_exceeded"}}}'
            )
            yield b""

    original_send = requests.Session.send

    def fake_send(self, request, timeout, allow_redirects, **settings):
        del self, request, timeout, allow_redirects, settings
        return _ContextWindowFailureResponse()

    requests.Session.send = fake_send
    try:
        with pytest.raises(RuntimeError) as excinfo:
            await client.complete(
                Prompt(input=[UserMessage(text="hi")], tools=[]),
                NOOP_MODEL_STREAM_EVENT_HANDLER,
            )
    finally:
        requests.Session.send = original_send

    assert "- code: context_length_exceeded" in str(excinfo.value)


@pytest.mark.asyncio
async def test_responses_model_client_does_not_retry_invalid_model_output_stream() -> (
    "None"
):
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env=None,
        stream_max_retries=5,
    )
    client = ResponsesModelClient(provider)
    send_calls: "typing.List[int]" = []

    class _InvalidModelOutputFailureResponse:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.failed"
            yield (
                b'data: {"type":"response.failed","response":{"error":{"message":'
                b'"outcomming chat completion ended without assistant content",'
                b'"type":"model_output_invalid"}}}'
            )
            yield b""

    original_send = requests.Session.send

    def fake_send(self, request, timeout, allow_redirects, **settings):
        del self, request, timeout, allow_redirects, settings
        send_calls.append(1)
        return _InvalidModelOutputFailureResponse()

    requests.Session.send = fake_send
    try:
        events: "typing.List[ModelEvent]" = []
        with pytest.raises(RuntimeError, match="without assistant content"):
            await client.complete(
                Prompt(input=[UserMessage(text="hi")], tools=[]),
                events.append,
            )
    finally:
        requests.Session.send = original_send

    assert len(send_calls) == 1
    assert len(events) == 1
    assert isinstance(events[0], ModelRequestTimingEvent)
    assert events[0].outcome == "failed"


def test_responses_model_client_parses_reasoning_output_item() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(provider)

    item = client._parse_output_item(
        {
            "type": "reasoning",
            "summary": [],
            "content": None,
            "encrypted_content": "encrypted-token",
        }
    )

    assert isinstance(item, ReasoningItem)
    assert item.serialize() == {
        "type": "reasoning",
        "summary": [],
        "content": None,
        "encrypted_content": "encrypted-token",
    }


def test_responses_model_client_parses_custom_tool_call_item() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(provider)

    item = client._parse_output_item(
        {
            "type": "custom_tool_call",
            "call_id": "call_custom",
            "name": "apply_patch",
            "input": "*** Begin Patch\n*** End Patch",
        }
    )

    assert isinstance(item, ToolCall)
    assert item.tool_type == "custom"
    assert item.arguments == "*** Begin Patch\n*** End Patch"


def test_responses_model_client_emits_event_for_web_search_call() -> "None":
    provider = ResponsesProviderConfig(
        model="demo-model",
        provider_name="demo",
        base_url="https://example.com/v1",
        api_key_env="DUMMY_KEY",
    )
    client = ResponsesModelClient(provider)
    seen = []
    stream = [
        b"event: response.output_item.done\n",
        b'data: {"type":"response.output_item.done","item":{"type":"web_search_call","id":"ws_1","action":{"type":"search","query":"github codex","queries":["github codex"]}}}\n',
        b"\n",
        b"event: response.output_item.done\n",
        b'data: {"type":"response.output_item.done","item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}}\n',
        b"\n",
        b"event: response.completed\n",
        b'data: {"type":"response.completed"}\n',
        b"\n",
    ]

    with EventScope.observe(seen.append):
        response = client._parse_stream(stream)

    assert response.items == [AssistantMessage(text="done")]
    assert (
        ToolCalledEvent(
            "ws_1",
            "web_search",
            "search",
            "github codex",
            ("github codex",),
        )
        in seen
    )


@pytest.mark.asyncio
async def test_responses_model_client_classifies_gemini_token_limit_error_without_retry() -> (
    "None"
):
    provider = ResponsesProviderConfig(
        model="gemini-4-carbon-high",
        provider_name="gemini-pool",
        base_url="https://example.com/v1",
        api_key_env=None,
        stream_max_retries=5,
    )
    client = ResponsesModelClient(provider)
    send_calls: "typing.List[int]" = []

    class _GeminiTokenLimitFailedStream:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            del exc_type, exc, tb
            return None

        def iter_lines(self, chunk_size=1, decode_unicode=False):
            del chunk_size, decode_unicode
            yield b"event: response.failed"
            yield (
                b'data: {"type":"response.failed","response":{"error":{"message":'
                b'"downstream request failed with HTTP 400: {\\"error\\":{\\"code\\":400,'
                b'\\"message\\":\\"The input token count exceeds the maximum number of '
                b'tokens allowed (1048576); input token count: 1113435.\\"}}",'
                b'"type":"server_error"}}}'
            )
            yield b""

    original_send = requests.Session.send

    def fake_send(self, request, timeout, allow_redirects, **settings):
        del self, request, timeout, allow_redirects, settings
        send_calls.append(1)
        return _GeminiTokenLimitFailedStream()

    requests.Session.send = fake_send
    try:
        with pytest.raises(ContextLengthExceeded) as exc_info:
            await client.complete(
                Prompt(input=[UserMessage(text="hi")], tools=[]),
                NOOP_MODEL_STREAM_EVENT_HANDLER,
            )
    finally:
        requests.Session.send = original_send

    assert len(send_calls) == 1
    assert exc_info.value.token_limit == 1048576
    assert exc_info.value.usage == {
        "total_tokens": 1113435,
        "input_tokens": 1113435,
    }
