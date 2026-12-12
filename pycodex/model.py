import asyncio
import json
import os
import re
import typing
import urllib.parse
import uuid
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import Callable

import requests
from urllib3.exceptions import ReadTimeoutError

from .utils.compat import Literal, Protocol
from .utils.codex_config import DEFAULT_CODEX_CONFIG_PATH, read_codex_config
from .utils.http_headers import build_http_headers

from .events import (
    BASE_EVENT_HANDLER,
    AssistantDeltaEvent,
    EventScope,
    ModelEvent,
    ModelRequestInterrupted,
    ModelRequestTimingEvent,
    ReasoningEvent,
    StreamErrorEvent,
    TokenCountEvent,
    ToolCalledEvent,
)
from .utils.event_helpers import reasoning_item_text
from .utils.model_metadata import load_models_by_slug, model_metadata
from .utils.audio import read_audio_url
from .protocol import (
    AssistantMessage,
    JSONDict,
    ModelOutputItem,
    ModelResponse,
    Prompt,
    ReasoningItem,
    ToolCall,
    ToolSpec,
    qualified_tool_name,
)
from .utils import build_user_agent, uuid7_string

DEFAULT_ORIGINATOR = "pycodex"
RESPONSES_LITE_HEADER = "x-openai-internal-codex-responses-lite"
ModelStreamEventHandler = Callable[[ModelEvent], None]
RetryCodes = typing.Union[int, typing.FrozenSet[int], Literal["*"]]
NOOP_MODEL_STREAM_EVENT_HANDLER: "ModelStreamEventHandler" = BASE_EVENT_HANDLER
DEFAULT_STREAM_MAX_RETRIES = 5
DEFAULT_STREAM_IDLE_TIMEOUT_MS = 300_000
INITIAL_RETRY_DELAY_SECONDS = 0.2
RETRY_BACKOFF_FACTOR = 2.0
RATE_LIMIT_RETRY_AFTER_RE = re.compile(
    r"(?i)(?:try again in|retry after)\s*(\d+(?:\.\d+)?)\s*(ms|seconds?|s)"
)


@dataclass(frozen=True)
class ModelRecordingMetadata:
    originator: "str"
    provider_name: "typing.Union[str, None]"


class ModelClient(Protocol):
    model: "str"
    reasoning_effort: "typing.Union[str, None]"
    recording_metadata: "ModelRecordingMetadata"

    def with_overrides(
        self,
        model: "typing.Union[str, None]",
        reasoning_effort: "typing.Union[str, None]",
        session_id: "typing.Union[str, None]" = None,
        openai_subagent: "typing.Union[str, None]" = None,
    ) -> "ModelClient":
        """Construct an independent client for a child Agent."""

    def stop_retry(self) -> "None":
        """Stop retrying after the issued request completes."""

    async def complete(
        self,
        prompt: "Prompt",
    ) -> "ModelResponse":
        """Return the output items and any provider usage for this request."""


class ModelControl(ModelClient, Protocol):
    retry_error_code: "typing.Optional[RetryCodes]"
    last_error: "typing.Optional[Exception]"

    def set_retry_error_code(self, code: "typing.Optional[RetryCodes]") -> "None":
        """Select error codes or '*' for infinite retries. None restores normal retries."""

    @property
    def endpoint(self) -> "str":
        """Return the active API base URL, safe for display."""

    async def list_models(self) -> "typing.List[str]":
        """List the models available to an interactive session."""


@dataclass(
    frozen=True,
)
class ResponsesProviderConfig:
    model: "str"
    provider_name: "str"
    base_url: "str"
    api_key_env: "typing.Union[str, None]"
    wire_api: "str" = "responses"
    query_params: "typing.Dict[str, str]" = field(default_factory=dict)
    reasoning_effort: "typing.Union[str, None]" = None
    reasoning_summary: "typing.Union[str, None]" = None
    verbosity: "typing.Union[str, None]" = None
    sandbox_mode: "typing.Union[str, None]" = None
    beta_features_header: "typing.Union[str, None]" = None
    stream_max_retries: "typing.Union[int, None]" = None
    stream_idle_timeout_ms: "typing.Union[int, None]" = None
    service_tier: "typing.Union[str, None]" = None
    responses_lite_override: "typing.Union[bool, None]" = None
    fallback_models: "typing.Tuple[str, ...]" = ()
    fallback_cooldown_seconds: "int" = 900
    stream_first_data_timeout_ms: "typing.Union[int, None]" = None
    compat_api: "str" = "none"
    model_slug: "typing.Union[str, None]" = None
    http_headers: "typing.Dict[str, str]" = field(default_factory=dict, repr=False)
    env_http_headers: "typing.Dict[str, str]" = field(default_factory=dict)
    model_catalog: "typing.Dict[str, JSONDict]" = field(
        default_factory=load_models_by_slug, repr=False, compare=False,
    )

    def __post_init__(self):
        for name in ("http_headers", "env_http_headers"):
            headers = getattr(self, name)
            if not isinstance(headers, dict) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in headers.items()
            ):
                raise ValueError(name + " must be a table of strings")
        if self.model_slug is not None and (
            not isinstance(self.model_slug, str) or self.model_slug not in self.model_catalog
        ):
            raise ValueError("model_slug must name an entry in models.json")
        if self.compat_api not in ("none", "chat_completions", "messages", "gemini"):
            raise ValueError("compat_api must be none, chat_completions, messages or gemini")
        cooldown = self.fallback_cooldown_seconds
        if isinstance(cooldown, bool) or not isinstance(cooldown, int) or cooldown < 0:
            raise ValueError("fallback_cooldown_seconds must be a non-negative integer")
        value = self.stream_first_data_timeout_ms
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError("stream_first_data_timeout_ms must be a positive integer")

    @classmethod
    def from_codex_config(
        cls,
        config_path: "typing.Union[str, Path]" = DEFAULT_CODEX_CONFIG_PATH,
        profile: "typing.Union[str, None]" = None,
        use_default_profile: "bool" = True,
    ) -> "ResponsesProviderConfig":
        return cls.from_mapping(
            read_codex_config(config_path, profile, use_default_profile)
        )

    @classmethod
    def from_mapping(
        cls, selected: "typing.Mapping[str, typing.Any]",
        model_catalog: "typing.Union[typing.Dict[str, JSONDict], None]" = None,
    ) -> "ResponsesProviderConfig":
        provider_name = selected.get("model_provider", "openai")
        provider = selected.get("model_providers", {}).get(provider_name)
        if provider is None:
            if provider_name != "openai":
                raise ValueError(f"unknown Codex model provider: {provider_name}")
            provider = {
                "base_url": (
                    selected.get("openai_base_url") or "https://api.openai.com/v1"
                ),
                "env_key": "OPENAI_API_KEY",
            }
        wire_api = provider.get("wire_api", "responses")
        if wire_api != "responses":
            raise ValueError(f"unsupported wire_api for Python client: {wire_api}")

        api_key_env = provider.get("env_key")

        query_params = {
            str(key): str(value)
            for key, value in provider.get("query_params", {}).items()
        }
        features = selected.get("features", {})
        beta_features: "typing.List[str]" = []
        if isinstance(features, dict) and features.get("guardian_approval") is True:
            beta_features.append("guardian_approval")
        for key in ("use_messages", "use_gemini"):
            if key in selected or key in provider:
                raise ValueError(f"{key} has been removed; use compat_api instead")
        compat_api = "none"
        for source in (selected, provider):
            if "compat_api" in source:
                compat_api = source["compat_api"]
                break
            use_chat_completion = _optional_bool(source.get("use_chat_completion"))
            if use_chat_completion is not None:
                compat_api = "chat_completions" if use_chat_completion else "none"
                break
        fallback_models = provider.get("fallback_models", [])
        if not isinstance(fallback_models, list) or any(
            not isinstance(model, str) or not model or any(c.isspace() for c in model)
            for model in fallback_models
        ):
            raise ValueError("fallback_models must be an array of non-empty model IDs")
        return cls(
            model=selected["model"],
            model_catalog=load_models_by_slug() if model_catalog is None else model_catalog,
            model_slug=selected.get("model_slug"),
            provider_name=provider_name,
            base_url=provider["base_url"],
            api_key_env=api_key_env,
            http_headers=provider.get("http_headers", {}),
            env_http_headers=provider.get("env_http_headers", {}),
            compat_api=compat_api,
            wire_api=wire_api,
            query_params=query_params,
            reasoning_effort=selected.get("model_reasoning_effort"),
            reasoning_summary=selected.get("model_reasoning_summary"),
            verbosity=selected.get("model_verbosity"),
            service_tier=selected.get("service_tier"),
            sandbox_mode=selected.get("sandbox_mode"),
            beta_features_header=",".join(beta_features) or None,
            stream_max_retries=_optional_int(provider.get("stream_max_retries")),
            stream_idle_timeout_ms=_optional_int(
                provider.get("stream_idle_timeout_ms")
            ),
            fallback_models=tuple(dict.fromkeys(fallback_models)),
            fallback_cooldown_seconds=provider.get("fallback_cooldown_seconds", 900),
            stream_first_data_timeout_ms=provider.get("stream_first_data_timeout_ms"),
        )

    def api_key(self) -> "typing.Union[str, None]":
        if not self.api_key_env:
            return None
        value = os.environ.get(self.api_key_env, "")
        if not value:
            raise RuntimeError(
                f"missing API key environment variable: {self.api_key_env}"
            )
        return value

    def effective_stream_max_retries(self) -> "int":
        if self.stream_max_retries is None:
            return DEFAULT_STREAM_MAX_RETRIES
        return max(int(self.stream_max_retries), 0)

    def effective_stream_idle_timeout_seconds(self) -> "float":
        if self.stream_idle_timeout_ms is None:
            return DEFAULT_STREAM_IDLE_TIMEOUT_MS / 1000.0
        return max(int(self.stream_idle_timeout_ms), 1) / 1000.0

    def metadata(self) -> "typing.Union[JSONDict, None]":
        return model_metadata(self.model_slug or self.model, self.model_catalog)

    def use_responses_lite(self) -> "bool":
        if self.responses_lite_override is not None:
            return self.responses_lite_override
        metadata = self.metadata()
        if metadata is None:
            return False
        return metadata.get("use_responses_lite") is True

    def effective_reasoning_effort(self) -> "typing.Union[str, None]":
        if self.reasoning_effort is not None:
            return str(self.reasoning_effort)
        metadata = self.metadata()
        if not _metadata_supports_reasoning(metadata):
            return None
        return _optional_metadata_string(metadata, "default_reasoning_level")

    def effective_reasoning_summary(self) -> "typing.Union[str, None]":
        summary = self.reasoning_summary
        if summary is None:
            metadata = self.metadata()
            if not _metadata_supports_reasoning(metadata):
                return None
            summary = _optional_metadata_string(metadata, "default_reasoning_summary")
        if summary is None:
            return None
        if str(summary).strip().lower() == "none":
            return None
        return str(summary)

    def effective_verbosity(self) -> "typing.Union[str, None]":
        if self.verbosity is not None:
            return str(self.verbosity)
        metadata = self.metadata()
        if metadata is None or metadata.get("support_verbosity") is not True:
            return None
        return _optional_metadata_string(metadata, "default_verbosity")

    def effective_service_tier(self) -> "typing.Union[str, None]":
        service_tier = self.service_tier
        if service_tier is None:
            return None
        service_tier = str(service_tier).strip()
        if service_tier == "fast":
            service_tier = "priority"
        if not service_tier or service_tier == "default":
            return None

        metadata = self.metadata()
        if metadata is None:
            return None
        supported = metadata.get("service_tiers")
        if not isinstance(supported, list):
            return None
        for tier in supported:
            if isinstance(tier, dict) and tier.get("id") == service_tier:
                return service_tier
        return None


def _optional_bool(
    value: "typing.Union[bool, str, int, None]",
) -> "typing.Union[bool, None]":
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"invalid boolean config value: {value!r}")


def _metadata_supports_reasoning(
    metadata: "typing.Union[JSONDict, None]",
) -> "bool":
    return metadata is not None and metadata.get("supports_reasoning_summaries") is True


def _optional_metadata_string(
    metadata: "typing.Union[JSONDict, None]",
    key: "str",
) -> "typing.Union[str, None]":
    if metadata is None:
        return None
    value = metadata.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _strip_image_details(items: "typing.Iterable[object]") -> "None":
    for item in items:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if isinstance(content, list):
            _strip_image_detail_from_content_items(content)
        output = item.get("output")
        if isinstance(output, list):
            _strip_image_detail_from_content_items(output)


def _strip_image_detail_from_content_items(items: "typing.Iterable[object]") -> "None":
    for item in items:
        if isinstance(item, dict) and item.get("type") == "input_image":
            item.pop("detail", None)


def _filter_audio_inputs(items, metadata):
    supported = metadata is None or "audio" in metadata.get("input_modalities", ())
    for item in items:
        for key in ("content", "output"):
            content = item.get(key)
            if not isinstance(content, list):
                continue
            for index, part in enumerate(content):
                if part.get("type") != "input_audio":
                    continue
                if supported:
                    if "file_id" in part:
                        continue
                    url = part.get("audio_url")
                    try:
                        url, _, _ = read_audio_url(url)
                    except ValueError as exc:
                        reason = str(exc)
                    else:
                        content[index] = {"type": "input_audio", "audio_url": url}
                        continue
                else:
                    reason = "audio content omitted because you do not support audio input"
                content[index] = {"type": "input_text", "text": reason}


class ResponsesApiError(RuntimeError):
    def __init__(
        self,
        message: "str",
        http_status: "typing.Union[int, None]" = None,
        error_code: "typing.Union[str, int, None]" = None,
    ) -> "None":
        super().__init__(message)
        self.http_status = http_status
        self.error_code = error_code

    def matches_code(self, code: "int") -> "bool":
        return self.http_status == code or str(self.error_code) == str(code)


def matches_retry_codes(error: "Exception", codes: "RetryCodes") -> "bool":
    if codes == "*":
        return True
    selected = (codes,) if isinstance(codes, int) else codes
    return isinstance(error, ResponsesApiError) and any(
        error.matches_code(code) for code in selected
    )


class ContextLengthExceeded(ResponsesApiError):
    def __init__(
        self,
        message: "str",
        http_status: "typing.Union[int, None]" = None,
        error_code: "typing.Union[str, int, None]" = None,
    ) -> "None":
        super().__init__(message, http_status, error_code)
        self.usage: "typing.Union[typing.Dict[str, int], None]" = None
        self.token_limit: "typing.Union[int, None]" = None
        requested = re.search(r"requested\s+([0-9,]+)\s+tokens", message, re.IGNORECASE)
        if requested is None:
            requested = re.search(
                r"input\s+token\s+count(?:\s*:\s*|\s*\()([0-9,]+)",
                message,
                re.IGNORECASE,
            )
        if requested is not None:
            total = int(requested.group(1).replace(",", ""))
            self.usage = {"total_tokens": total, "input_tokens": total}
            split = re.search(
                r"\(([0-9,]+)\s+in\s+the\s+messages,\s+([0-9,]+)\s+in\s+the\s+completion\)",
                message,
                re.IGNORECASE,
            )
            if split is not None:
                self.usage["input_tokens"] = int(split.group(1).replace(",", ""))
                self.usage["output_tokens"] = int(split.group(2).replace(",", ""))
        limit = re.search(
            r"maximum\s+context\s+length\s+is\s+([0-9,]+)\s+tokens",
            message,
            re.IGNORECASE,
        )
        if limit is None:
            limit = re.search(
                r"maximum\s+number\s+of\s+tokens\s+allowed\s*(?:is\s*|\()([0-9,]+)",
                message,
                re.IGNORECASE,
            )
        if limit is not None:
            self.token_limit = int(limit.group(1).replace(",", ""))


class ResponsesIncompleteError(ResponsesApiError):
    def __init__(
        self,
        message: "str",
        partial_items: "typing.Sequence[ModelOutputItem]",
        reason: "str" = "",
    ) -> "None":
        super().__init__(message)
        self.partial_items = tuple(partial_items)
        self.reason = reason


class ResponsesRetryableError(ResponsesApiError):
    def __init__(
        self,
        message: "str",
        retry_delay_seconds: "typing.Union[float, None]" = None,
        http_status: "typing.Union[int, None]" = None,
        error_code: "typing.Union[str, int, None]" = None,
    ) -> "None":
        super().__init__(message, http_status, error_code)
        self.retry_delay_seconds = retry_delay_seconds


class ResponsesModelUnavailableError(ResponsesApiError):
    """The selected model cannot serve this request; another model may work."""


class ResponsesFirstDataTimeout(ResponsesRetryableError):
    """The configured wait for initial response data has expired."""


@dataclass
class _StreamDiagnostics:
    raw_lines_received: "int" = 0
    sse_events_received: "int" = 0
    output_items_received: "int" = 0
    last_sse_event_name: "str" = ""
    last_event_type: "str" = ""
    last_payload_excerpt: "str" = ""
    started_at: "float" = field(default_factory=monotonic)
    first_data_seconds: "typing.Union[float, None]" = None


def normalize_single_token(value: object, label: "str") -> "str":
    if not isinstance(value, str) or any(ord(char) < 32 for char in value):
        raise ValueError("{0} must be a single non-empty value".format(label))
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("{0} must be valid UTF-8".format(label))
    normalized = value.strip()
    if not normalized or len(normalized.split()) != 1:
        raise ValueError("{0} must be a single non-empty value".format(label))
    return normalized


class ResponsesModelClient:
    """Minimal OpenAI-compatible Responses API client.

    This implementation is intentionally narrow: it supports the subset needed
    by the current Agent abstraction, namely assistant text and function
    tool calls over the streaming `/responses` endpoint.
    """

    def __init__(
        self,
        config: "ResponsesProviderConfig",
        timeout_seconds: "float" = 120.0,
        session_id: "typing.Union[str, None]" = None,
        originator: "str" = DEFAULT_ORIGINATOR,
        user_agent: "typing.Union[str, None]" = None,
        openai_subagent: "typing.Union[str, None]" = None,
    ) -> "None":
        self._config = config
        self._provider_headers = build_http_headers(
            config.http_headers, config.env_http_headers,
        )
        self._timeout_seconds = timeout_seconds
        self._session_id = session_id or uuid7_string()
        self.recording_metadata = ModelRecordingMetadata(originator, config.provider_name)
        self._user_agent = user_agent or build_user_agent(originator)
        self._openai_subagent = openai_subagent
        self._model_cooldowns: "typing.Dict[str, float]" = {}
        self.retry_error_code: "typing.Optional[RetryCodes]" = None
        self.last_error: "typing.Optional[Exception]" = None
        self._retry_wakeup: "typing.Union[asyncio.Event, None]" = None
        self._retry_stopped = False

    def set_retry_error_code(self, code: "typing.Optional[RetryCodes]") -> "None":
        if code != self.retry_error_code:
            self.retry_error_code = code
            if self._retry_wakeup is not None:
                self._retry_wakeup.set()

    def stop_retry(self) -> "None":
        if self._retry_wakeup is not None:
            self._retry_stopped = True
            self._retry_wakeup.set()

    @property
    def model(self) -> "str":
        return self._config.model

    @model.setter
    def model(self, model: "str") -> "None":
        normalized = normalize_single_token(model, "model")
        self._config = replace(self._config, model=normalized)
        self._model_cooldowns.clear()

    @property
    def reasoning_effort(self) -> "typing.Union[str, None]":
        """Return the effective effort; assign None to restore the model default."""
        return self._config.effective_reasoning_effort()

    @reasoning_effort.setter
    def reasoning_effort(self, effort: "typing.Union[str, None]") -> "None":
        if effort is not None:
            effort = normalize_single_token(effort, "reasoning effort")
        self._config = replace(self._config, reasoning_effort=effort)

    @property
    def endpoint(self) -> "str":
        """Return the active API base URL without credentials, query or fragment."""
        url = urllib.parse.urlsplit(self._config.base_url)
        return urllib.parse.urlunsplit(
            (url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", "")
        )

    @classmethod
    def from_codex_config(
        cls,
        config_path: "typing.Union[str, Path]" = DEFAULT_CODEX_CONFIG_PATH,
        profile: "typing.Union[str, None]" = None,
        timeout_seconds: "float" = 120.0,
        originator: "str" = DEFAULT_ORIGINATOR,
        user_agent: "typing.Union[str, None]" = None,
    ) -> "ResponsesModelClient":
        config = ResponsesProviderConfig.from_codex_config(config_path, profile)
        return cls(
            config, timeout_seconds, originator=originator, user_agent=user_agent
        )

    def with_overrides(
        self,
        model: "typing.Union[str, None]" = None,
        reasoning_effort: "typing.Union[str, None]" = None,
        session_id: "typing.Union[str, None]" = None,
        openai_subagent: "typing.Union[str, None]" = None,
    ) -> "ResponsesModelClient":
        return ResponsesModelClient(
            replace(
                self._config,
                model=model or self.model,
                reasoning_effort=(
                    self._config.reasoning_effort
                    if reasoning_effort is None else reasoning_effort
                ),
            ),
            self._timeout_seconds,
            session_id=self._session_id if session_id is None else session_id,
            originator=self.recording_metadata.originator,
            user_agent=self._user_agent,
            openai_subagent=(
                self._openai_subagent if openai_subagent is None else openai_subagent
            ),
        )

    def responses_url(self) -> "str":
        base_url = self._config.base_url.rstrip("/")
        url = f"{base_url}/responses"
        if self._config.query_params:
            return f"{url}?{urllib.parse.urlencode(self._config.query_params)}"
        return url

    def models_url(self) -> "str":
        base_url = self._config.base_url.rstrip("/")
        url = f"{base_url}/models"
        if self._config.query_params:
            return f"{url}?{urllib.parse.urlencode(self._config.query_params)}"
        return url

    async def list_models(self) -> "typing.List[str]":
        return await asyncio.to_thread(self.list_models_sync)

    def list_models_sync(self) -> "typing.List[str]":
        return self._list_models_sync()

    async def complete(
        self,
        prompt: "Prompt",
        event_handler: "typing.Optional[ModelStreamEventHandler]" = None,
    ) -> "ModelResponse":
        retries = 0
        max_retries = self._config.effective_stream_max_retries()
        self.last_error = None
        self._retry_stopped = False
        self._retry_wakeup = asyncio.Event()
        models = tuple(dict.fromkeys((self.model,) + self._config.fallback_models))
        now = monotonic()
        self._model_cooldowns = {
            model: deadline
            for model, deadline in self._model_cooldowns.items()
            if model in models and deadline > now
        }
        available_models = [
            model for model in models if model not in self._model_cooldowns
        ]
        if not available_models:
            self._model_cooldowns.clear()
            available_models = list(models)
        fallback_models = iter(available_models)
        first_model = next(fallback_models)
        request_client = (
            self
            if first_model == self.model
            else self.with_overrides(model=first_model)
        )
        with EventScope.worker_events(event_handler) as worker_context:
            try:
                while True:
                    if self._retry_stopped:
                        raise ModelRequestInterrupted()
                    was_infinite = self.retry_error_code is not None
                    try:
                        response = await asyncio.to_thread(
                            worker_context.run, request_client._complete_sync, prompt,
                        )
                    except (asyncio.CancelledError, ModelRequestInterrupted):
                        raise
                    except Exception as exc:
                        self.last_error = exc
                        if self._retry_stopped:
                            raise ModelRequestInterrupted() from exc
                        infinite = self.retry_error_code is not None
                        if was_infinite and not infinite:
                            raise
                        if infinite:
                            if not matches_retry_codes(exc, self.retry_error_code):
                                raise
                        elif not isinstance(exc, (ResponsesRetryableError, ResponsesModelUnavailableError)):
                            raise
                        elif (
                            isinstance(exc, ResponsesModelUnavailableError)
                            or (isinstance(exc, ResponsesFirstDataTimeout) and len(models) > 1)
                            or retries >= max_retries
                        ):
                            cooldown = self._config.fallback_cooldown_seconds
                            if len(models) > 1 and cooldown > 0:
                                self._model_cooldowns[request_client.model] = (
                                    monotonic() + cooldown
                                )
                            fallback_model = next(fallback_models, None)
                            if fallback_model is None:
                                raise
                            EventScope.emit(
                                StreamErrorEvent(
                                    f"Falling back: {request_client.model} -> {fallback_model}",
                                    0,
                                    max_retries,
                                    0.0,
                                    str(exc),
                                )
                            )
                            request_client = self.with_overrides(model=fallback_model)
                            retries = 0
                            continue
                        retries += 1
                        delay_seconds = (
                            exc.retry_delay_seconds
                            if isinstance(exc, ResponsesRetryableError) else None
                        )
                        if delay_seconds is None:
                            delay_seconds = self._retry_delay_seconds(retries)
                        self._retry_wakeup.clear()
                        EventScope.emit(
                            StreamErrorEvent(
                                f"Reconnecting... {retries}/∞"
                                if infinite else f"Reconnecting... {retries}/{max_retries}",
                                retries,
                                0 if infinite else max_retries,
                                delay_seconds,
                                str(exc),
                            )
                        )
                        if delay_seconds > 0:
                            waiter = asyncio.ensure_future(self._retry_wakeup.wait())
                            try:
                                await asyncio.wait({waiter}, timeout=delay_seconds)
                            finally:
                                if not waiter.done():
                                    waiter.cancel()
                                    try:
                                        await waiter
                                    except asyncio.CancelledError:
                                        pass
                        if self._retry_stopped:
                            raise ModelRequestInterrupted() from exc
                        if infinite and self.retry_error_code is None:
                            raise
                        if (
                            self.retry_error_code is not None
                            and not matches_retry_codes(exc, self.retry_error_code)
                        ):
                            raise
                    else:
                        self._model_cooldowns.pop(request_client.model, None)
                        self.last_error = None
                        return response
            finally:
                self._retry_wakeup = None

    def _complete_sync(
        self,
        prompt: "Prompt",
    ) -> "ModelResponse":
        payload = self._build_payload(prompt)
        session_id = payload["prompt_cache_key"]
        body = json.dumps(payload).encode("utf-8")
        url = self.responses_url()
        prepared = requests.PreparedRequest()
        prepared.prepare(
            method="POST",
            url=url,
            headers=self._build_headers(prompt),
            data=body,
        )
        diagnostics = _StreamDiagnostics()
        completed = False
        first_data_ms = self._config.stream_first_data_timeout_ms
        first_timeout = first_data_ms / 1000.0 if first_data_ms is not None else None
        try:
            with requests.Session() as session:
                settings = session.merge_environment_settings(
                    prepared.url,
                    proxies={},
                    stream=True,
                    verify=None,
                    cert=None,
                )
                verify = _requests_verify_setting()
                if verify is not None:
                    settings["verify"] = verify
                timeout = (
                    min(max(self._timeout_seconds, 1.0), first_timeout)
                    if first_timeout is not None else max(self._timeout_seconds, 1.0),
                    first_timeout if first_timeout is not None
                    else self._config.effective_stream_idle_timeout_seconds(),
                )
                response = session.send(
                    prepared,
                    timeout=timeout,
                    allow_redirects=False,
                    **settings,
                )
                with response:
                    if response.status_code >= 400:
                        error_body = response.text
                        message = (
                            f"responses request failed with status {response.status_code}: "
                            f"{error_body[:500]}"
                        )
                        if _is_context_length_error_message(error_body):
                            raise ContextLengthExceeded(message, http_status=response.status_code)
                        if response.status_code >= 500 or response.status_code in (408, 429):
                            raise ResponsesRetryableError(
                                message,
                                retry_delay_seconds=self._try_parse_retry_after_seconds(
                                    "rate_limit_exceeded" if response.status_code == 429 else "",
                                    error_body,
                                ),
                                http_status=response.status_code,
                            )
                        if response.status_code in (403, 404):
                            raise ResponsesModelUnavailableError(message, http_status=response.status_code)
                        raise ResponsesApiError(message, http_status=response.status_code)
                    if first_timeout is not None:
                        remaining = first_timeout - (monotonic() - diagnostics.started_at)
                        if remaining <= 0:
                            raise ResponsesFirstDataTimeout(
                                "responses first-data timeout after {:.1f}s".format(first_timeout)
                            )
                        _set_response_read_timeout(response, remaining)
                        lines = _stream_lines(self._track_stream_chunks(
                            response.iter_content(chunk_size=1, decode_unicode=False),
                            diagnostics, response,
                        ))
                    else:
                        lines = response.iter_lines(chunk_size=1, decode_unicode=False)
                    tracked_lines = self._track_stream_lines(lines, diagnostics)
                    result = self._parse_stream(
                        tracked_lines,
                        diagnostics=diagnostics,
                        session_id=session_id,
                    )
                    completed = True
                    return result
        except requests.RequestException as exc:
            error_type = ResponsesRetryableError
            if (
                first_timeout is not None and diagnostics.first_data_seconds is None
                and (
                    isinstance(exc, requests.Timeout)
                    or isinstance(exc.__context__, ReadTimeoutError)
                    or any(isinstance(arg, ReadTimeoutError) for arg in exc.args)
                )
            ):
                error_type = ResponsesFirstDataTimeout
            error = error_type(self._format_transport_error(url, exc, diagnostics, session_id))
            error.elapsed_seconds = monotonic() - diagnostics.started_at
            error.first_data_seconds = diagnostics.first_data_seconds
            raise error from exc
        except ResponsesApiError as exc:
            exc.elapsed_seconds = monotonic() - diagnostics.started_at
            exc.first_data_seconds = diagnostics.first_data_seconds
            raise
        finally:
            EventScope.emit(ModelRequestTimingEvent(
                self.model, monotonic() - diagnostics.started_at,
                diagnostics.first_data_seconds, "completed" if completed else "failed",
            ))

    @staticmethod
    def _serialize_tools(
        tools: "typing.Iterable[ToolSpec]", use_responses_lite: "bool",
    ) -> "typing.List[JSONDict]":
        declarations = []
        namespaces = {}
        for tool in tools:
            declaration = tool.serialize()
            if not tool.namespace:
                declarations.append(declaration)
                continue
            if tool.tool_type not in ("function", "custom"):
                raise ValueError("tool namespaces only contain function/custom tools")
            if tool.namespace not in namespaces:
                namespace = {
                    "type": "namespace",
                    "name": tool.namespace,
                    "description": tool.namespace_description,
                    "tools": [],
                }
                namespaces[tool.namespace] = namespace
                declarations.append(namespace)
            namespace = namespaces[tool.namespace]
            if not namespace["description"].strip():
                namespace["description"] = tool.namespace_description
            namespace["tools"].append(declaration)
        for namespace in namespaces.values():
            namespace["tools"].sort(key=lambda tool: tool["name"])
        if not use_responses_lite:
            return declarations

        functions = {
            "type": "namespace", "name": "functions", "description": "", "tools": [],
        }
        functions_index = None
        payload = []
        for declaration in declarations:
            if declaration["type"] in ("function", "custom"):
                functions["tools"].append(declaration)
            elif (
                declaration["type"] == "namespace"
                and declaration["name"] == "functions"
            ):
                functions["tools"].extend(declaration["tools"])
                if declaration["description"].strip():
                    functions["description"] = declaration["description"]
            else:
                payload.append(declaration)
                continue
            if functions_index is None:
                functions_index = len(payload)
        if functions["tools"]:
            payload.insert(functions_index, functions)
        return payload

    def _build_payload(self, prompt: "Prompt") -> "typing.Dict[str, object]":
        session_id = self._session_id if prompt.session_id is None else prompt.session_id
        use_responses_lite = self._config.use_responses_lite()
        input_items = [item.serialize() for item in prompt.input]
        metadata = self._config.metadata()
        _filter_audio_inputs(input_items, metadata)
        if use_responses_lite:
            _strip_image_details(input_items)

        tools = self._serialize_tools(prompt.tools, use_responses_lite)
        payload: "typing.Dict[str, object]" = {
            "model": self.model,
            "input": input_items,
            "parallel_tool_calls": prompt.parallel_tool_calls
            and not use_responses_lite,
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": session_id,
        }
        prefix_namespace = uuid.uuid5(uuid.NAMESPACE_OID, session_id)
        prefix: "typing.List[typing.Dict[str, object]]" = []
        if use_responses_lite:
            prefix.append(
                {
                    "type": "additional_tools",
                    "id": "at_"
                    + str(
                        uuid.uuid5(
                            prefix_namespace,
                            json.dumps(
                                tools, ensure_ascii=False, separators=(",", ":")
                            ),
                        )
                    ),
                    "role": "developer",
                    "tools": tools,
                }
            )
        if prompt.base_instructions:
            prefix.append(
                {
                    "type": "message",
                    "id": "msg_"
                    + str(uuid.uuid5(prefix_namespace, prompt.base_instructions)),
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt.base_instructions,
                        }
                    ],
                }
            )
        payload["input"] = prefix + input_items
        if not use_responses_lite:
            payload["tools"] = tools

        if prompt.tools or use_responses_lite:
            payload["tool_choice"] = "auto"

        reasoning: "typing.Dict[str, str]" = {}
        reasoning_effort = self._config.effective_reasoning_effort()
        reasoning_summary = self._config.effective_reasoning_summary()
        if reasoning_effort is not None:
            aliases = metadata.get("responses_reasoning_effort_aliases", {}) if metadata else {}
            reasoning["effort"] = aliases.get(reasoning_effort, reasoning_effort)
        if reasoning_summary is not None:
            reasoning["summary"] = reasoning_summary
        if use_responses_lite and reasoning:
            reasoning["context"] = "all_turns"
        if reasoning:
            payload["reasoning"] = reasoning

        text = None
        verbosity = self._config.effective_verbosity()
        if verbosity is not None:
            text = {"verbosity": verbosity}
        if text is not None:
            payload["text"] = text

        service_tier = self._config.effective_service_tier()
        if service_tier is not None:
            payload["service_tier"] = service_tier

        return payload

    def _list_models_sync(self) -> "typing.List[str]":
        prepared = requests.PreparedRequest()
        prepared.prepare(
            method="GET",
            url=self.models_url(),
            headers=self._build_model_list_headers(),
        )
        try:
            with requests.Session() as session:
                settings = session.merge_environment_settings(
                    prepared.url,
                    proxies={},
                    stream=False,
                    verify=None,
                    cert=None,
                )
                verify = _requests_verify_setting()
                if verify is not None:
                    settings["verify"] = verify
                response = session.send(
                    prepared,
                    timeout=self._timeout_seconds,
                    allow_redirects=False,
                    **settings,
                )
                with response:
                    if response.status_code >= 400:
                        raise ResponsesApiError(
                            f"models request failed with status {response.status_code}: "
                            f"{response.text[:500]}"
                        )
                    payload = response.json()
        except requests.RequestException as exc:
            raise ResponsesApiError(f"models request failed: {exc}") from exc

        data = payload.get("data")
        if not isinstance(data, list):
            raise ResponsesApiError("models response is missing `data` list")
        models: "typing.List[str]" = []
        for item in data:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id", "")).strip()
            if model_id:
                models.append(model_id)
        return models

    def _build_headers(self, prompt: "Prompt") -> "typing.Dict[str, str]":
        session_id = self._session_id if prompt.session_id is None else prompt.session_id
        headers = {
            "content-type": "application/json",
            "originator": self.recording_metadata.originator,
            "user-agent": self._user_agent,
        }
        headers.update(self._provider_headers)
        headers.update({
            "accept": "text/event-stream",
            "x-client-request-id": session_id,
            "session_id": session_id,
        })
        api_key = self._config.api_key()
        if api_key is not None:
            headers["authorization"] = f"Bearer {api_key}"
        if self._config.beta_features_header is not None:
            headers["x-codex-beta-features"] = self._config.beta_features_header
        if self._config.use_responses_lite():
            headers[RESPONSES_LITE_HEADER] = "true"
        if self._openai_subagent is not None:
            headers["x-openai-subagent"] = self._openai_subagent
        if prompt.turn_metadata is not None:
            headers["x-codex-turn-metadata"] = json.dumps(
                prompt.turn_metadata,
                separators=(",", ":"),
            )
        return headers

    def _build_model_list_headers(self) -> "typing.Dict[str, str]":
        headers = {
            "originator": self.recording_metadata.originator,
            "user-agent": self._user_agent,
        }
        headers.update(self._provider_headers)
        headers["accept"] = "application/json"
        api_key = self._config.api_key()
        if api_key is not None:
            headers["authorization"] = f"Bearer {api_key}"
        if self._config.beta_features_header is not None:
            headers["x-codex-beta-features"] = self._config.beta_features_header
        if self._openai_subagent is not None:
            headers["x-openai-subagent"] = self._openai_subagent
        return headers

    def _parse_stream(
        self,
        response,
        diagnostics: "typing.Union[_StreamDiagnostics, None]" = None,
        session_id: "typing.Union[str, None]" = None,
    ) -> "ModelResponse":
        items: "typing.List[typing.Union[typing.Union[AssistantMessage, ToolCall], ReasoningItem]]" = ([])
        last_event_type = ""
        reasoning_item_id: "typing.Union[object, None]" = None
        raw_reasoning_chunks: "typing.List[str]" = []
        summary_index: "typing.Union[object, None]" = None
        summary_chunks: "typing.List[str]" = []
        last_reasoning = ""
        last_reasoning_emit_at: "typing.Union[float, None]" = None

        def flush_reasoning(force: "bool" = True) -> "None":
            nonlocal last_reasoning, last_reasoning_emit_at
            if not raw_reasoning_chunks and not summary_chunks:
                return
            now = monotonic()
            if (
                not force
                and last_reasoning_emit_at is not None
                and now - last_reasoning_emit_at < 0.08
            ):
                return
            raw_text = "".join(raw_reasoning_chunks)
            text = raw_text if raw_text.strip() else "".join(summary_chunks)
            if text.strip() and text != last_reasoning:
                last_reasoning = text
                last_reasoning_emit_at = now
                EventScope.emit(ReasoningEvent(text))

        def clear_reasoning_state() -> "None":
            nonlocal reasoning_item_id, summary_index, last_reasoning, last_reasoning_emit_at
            reasoning_item_id = None
            raw_reasoning_chunks.clear()
            summary_index = None
            summary_chunks.clear()
            last_reasoning = ""
            last_reasoning_emit_at = None

        for event_name, data in self._iter_sse_events(response, diagnostics):
            if not data:
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ResponsesRetryableError(
                    self._format_invalid_event_error(event_name, data, exc, session_id)
                ) from exc
            event_type = payload.get("type", event_name)
            last_event_type = str(event_type)
            if diagnostics is not None:
                diagnostics.last_event_type = last_event_type

            if event_type == "response.output_text.delta":
                flush_reasoning()
                clear_reasoning_state()
                EventScope.emit(AssistantDeltaEvent(str(payload.get("delta", ""))))
                continue

            if event_type in (
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            ):
                item_id = payload.get("item_id")
                if item_id != reasoning_item_id:
                    flush_reasoning()
                    clear_reasoning_state()
                    reasoning_item_id = item_id

                if event_type == "response.reasoning_text.delta":
                    raw_reasoning_chunks.append(str(payload.get("delta", "")))
                else:
                    part_index = payload.get("summary_index", 0)
                    if part_index != summary_index:
                        flush_reasoning()
                        summary_index = part_index
                        summary_chunks.clear()
                        if not raw_reasoning_chunks:
                            last_reasoning_emit_at = None
                    summary_chunks.append(str(payload.get("delta", "")))
                flush_reasoning(force=False)
                continue

            if event_type == "response.output_item.done":
                flush_reasoning()
                item_payload = payload.get("item", {})
                if (
                    isinstance(item_payload, dict)
                    and item_payload.get("type") == "web_search_call"
                ):
                    action_payload = item_payload.get("action")
                    action_type = None
                    if isinstance(action_payload, dict):
                        action_type = str(action_payload.get("type", ""))
                    else:
                        action_payload = {}
                    queries = action_payload.get("queries")
                    EventScope.emit(
                        ToolCalledEvent(
                            call_id=str(item_payload.get("id", "web_search")),
                            tool_name="web_search",
                            action_type=action_type,
                            query=(
                                str(action_payload["query"])
                                if "query" in action_payload
                                else None
                            ),
                            queries=(
                                tuple(
                                    str(query)
                                    for query in queries
                                    if str(query).strip()
                                )
                                if isinstance(queries, list)
                                else None
                            ),
                            url=(
                                str(action_payload["url"])
                                if "url" in action_payload
                                else None
                            ),
                            pattern=(
                                str(action_payload["pattern"])
                                if "pattern" in action_payload
                                else None
                            ),
                        )
                    )
                    continue

                parsed = self._parse_output_item(item_payload)
                if parsed is not None:
                    if isinstance(parsed, ReasoningItem):
                        streamed_raw = "".join(raw_reasoning_chunks) if item_payload.get("id") == reasoning_item_id else ""
                        text = reasoning_item_text(parsed, streamed_raw)
                        if text and text != last_reasoning:
                            EventScope.emit(ReasoningEvent(text))
                        clear_reasoning_state()
                    elif isinstance(parsed, ToolCall):
                        EventScope.emit(ToolCalledEvent(parsed.call_id, parsed.name))
                    items.append(parsed)
                    if diagnostics is not None:
                        diagnostics.output_items_received += 1
                continue

            if event_type == "response.completed":
                flush_reasoning()
                response_payload = payload.get("response")
                usage = None
                if isinstance(response_payload, dict):
                    response_usage = response_payload.get("usage")
                    if isinstance(response_usage, dict):
                        usage = dict(response_usage)
                elif isinstance(payload.get("usage"), dict):
                    usage = dict(payload["usage"])
                EventScope.emit(TokenCountEvent(usage))
                return ModelResponse(items=items, usage=usage)

            if event_type == "response.incomplete":
                flush_reasoning()
                partial_items = tuple(items)
                reason = self._response_incomplete_reason(payload)
                raise ResponsesIncompleteError(
                    self._format_response_incomplete_error(
                        payload,
                        len(partial_items),
                        reason,
                        session_id,
                    ),
                    partial_items,
                    reason=reason,
                )

            if event_type == "response.failed":
                self._raise_response_failed_error(payload, session_id)

        raise ResponsesRetryableError(
            self._format_incomplete_stream_error(last_event_type, len(items), session_id)
        )

    @staticmethod
    def _parse_output_item(
        item: "typing.Dict[str, object]",
    ) -> "typing.Union[typing.Union[typing.Union[AssistantMessage, ToolCall], ReasoningItem], None]":
        item_type = item.get("type")
        if item_type == "reasoning":
            return ReasoningItem(payload=dict(item))

        if item_type == "message" and item.get("role") == "assistant":
            return AssistantMessage.from_response_item(item)

        if item_type in ("function_call", "custom_tool_call"):
            name = str(item["name"])
            if "." in name:
                raise ResponsesApiError("tool call names must not contain '.'")
            namespace = item.get("namespace")
            name = qualified_tool_name(name, namespace)

        if item_type == "function_call":
            raw_arguments = item["arguments"]
            arguments = json.loads(raw_arguments)
            if not isinstance(arguments, dict):
                raise ResponsesApiError(
                    f"function call arguments must decode to an object, got {type(arguments).__name__}"
                )
            return ToolCall(
                call_id=str(item["call_id"]),
                name=name,
                arguments=arguments,
                id=item.get("id"),
                raw_arguments=raw_arguments,
                namespace=item.get("namespace"),
                encrypted_function_args=deepcopy(item.get("encrypted_function_args")),
            )

        if item_type == "custom_tool_call":
            return ToolCall(
                call_id=str(item["call_id"]),
                name=name,
                arguments=str(item.get("input", "")),
                tool_type="custom",
                id=item.get("id"),
                namespace=item.get("namespace"),
                status=item.get("status"),
            )

        return None

    def _iter_sse_events(
        self,
        response,
        diagnostics: "typing.Union[_StreamDiagnostics, None]" = None,
    ):
        event_name: "typing.Union[str, None]" = None
        data_lines: "typing.List[str]" = []

        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if data_lines:
                    resolved_event_name = event_name or "message"
                    payload = "\n".join(data_lines)
                    if diagnostics is not None:
                        diagnostics.sse_events_received += 1
                        diagnostics.last_sse_event_name = resolved_event_name
                        diagnostics.last_payload_excerpt = self._truncate_excerpt(
                            payload,
                            240,
                        )
                    yield resolved_event_name, payload
                event_name = None
                data_lines = []
                continue

            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].lstrip()
                continue
            if line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].lstrip())

        if data_lines:
            resolved_event_name = event_name or "message"
            payload = "\n".join(data_lines)
            if diagnostics is not None:
                diagnostics.sse_events_received += 1
                diagnostics.last_sse_event_name = resolved_event_name
                diagnostics.last_payload_excerpt = self._truncate_excerpt(
                    payload,
                    240,
                )
            yield resolved_event_name, payload

    def _track_stream_lines(
        self,
        response,
        diagnostics: "_StreamDiagnostics",
    ):
        for raw_line in response:
            if diagnostics.first_data_seconds is None:
                diagnostics.first_data_seconds = monotonic() - diagnostics.started_at
            diagnostics.raw_lines_received += 1
            yield raw_line

    def _track_stream_chunks(self, chunks, diagnostics, response):
        for chunk in chunks:
            if chunk and diagnostics.first_data_seconds is None:
                diagnostics.first_data_seconds = monotonic() - diagnostics.started_at
                _set_response_read_timeout(
                    response, self._config.effective_stream_idle_timeout_seconds()
                )
            yield chunk

    def _base_error_details(
        self,
        url: "str",
        session_id: "typing.Union[str, None]" = None,
    ) -> "typing.List[typing.Tuple[str, str]]":
        return [
            ("provider", self._config.provider_name),
            ("model", self.model),
            ("request", f"POST {url}"),
            ("session_id", self._session_id if session_id is None else session_id),
        ]

    @staticmethod
    def _format_error_message(
        summary: "str",
        details: "typing.Iterable[typing.Tuple[str, str]]",
    ) -> "str":
        lines = [summary]
        for label, value in details:
            text = str(value).strip()
            if not text:
                continue
            lines.append(f"- {label}: {text}")
        return "\n".join(lines)

    def _format_transport_error(
        self,
        url: "str",
        exc: "BaseException",
        diagnostics: "typing.Union[_StreamDiagnostics, None]" = None,
        session_id: "typing.Union[str, None]" = None,
    ) -> "str":
        details = self._base_error_details(url, session_id)
        if diagnostics is not None:
            details.extend(self._transport_diagnostics_details(diagnostics))
            details.append(("elapsed_seconds", round(monotonic() - diagnostics.started_at, 3)))
            details.append(("first_data_seconds", diagnostics.first_data_seconds))
        details.append(("exception", type(exc).__name__))
        details.append(("detail", str(exc) or repr(exc)))
        details.append(
            (
                "meaning",
                "the HTTP response body ended before the SSE stream finished",
            )
        )
        details.append(
            (
                "hint",
                "the server or a proxy likely closed the connection before sending "
                "`response.completed` or `response.failed`",
            )
        )
        hostname = urllib.parse.urlparse(url).hostname or ""
        if hostname in {"127.0.0.1", "localhost"}:
            details.append(
                (
                    "hint",
                    "if this goes through local `responses_server`, inspect that "
                    "server's stderr/logs for the downstream backend failure",
                )
            )
        return self._format_error_message(
            "responses request failed while reading the HTTP stream",
            details,
        )

    def _format_response_failed_error(
        self,
        message: "str",
        code: "str" = "",
        session_id: "typing.Union[str, None]" = None,
    ) -> "str":
        details = self._base_error_details(self.responses_url(), session_id)
        details.append(("detail", message))
        if code:
            details.append(("code", code))
        details.append(
            (
                "meaning",
                "the server accepted the request but emitted a terminal "
                "`response.failed` event",
            )
        )
        return self._format_error_message(
            "responses stream failed on the server side",
            details,
        )

    def _format_response_incomplete_error(
        self,
        payload: "typing.Dict[str, object]",
        output_item_count: "int",
        reason: "typing.Union[str, None]" = None,
        session_id: "typing.Union[str, None]" = None,
    ) -> "str":
        details = self._base_error_details(self.responses_url(), session_id)
        if reason:
            details.append(("reason", reason))
        details.append(("output_items_received", str(output_item_count)))
        details.append(
            (
                "meaning",
                "the server ended the response with `response.incomplete` before "
                "a terminal `response.completed` event",
            )
        )
        return self._format_error_message(
            "responses stream ended with `response.incomplete`",
            details,
        )

    def _response_incomplete_reason(self, payload: "typing.Dict[str, object]") -> "str":
        response = payload.get("response")
        incomplete_details = (
            response.get("incomplete_details") if isinstance(response, dict) else None
        )
        if not isinstance(incomplete_details, dict):
            return ""
        return str(incomplete_details.get("reason") or "").strip()

    def _raise_response_failed_error(
        self, payload: "typing.Dict[str, object]", session_id=None,
    ) -> "None":
        response = payload.get("response")
        error = response.get("error") if isinstance(response, dict) else None
        if not isinstance(error, dict):
            raise ResponsesRetryableError(
                self._format_response_failed_error("responses stream failed", session_id=session_id)
            )

        message = str(error.get("message") or "responses stream failed")
        error_code = error.get("code")
        if error_code is None:
            error_code = error.get("type")
        http_status = error.get("http_status")
        code = str(error_code or "").strip()
        formatted = self._format_response_failed_error(message, code, session_id)
        if code == "context_length_exceeded" or _is_context_length_error_message(
            message
        ):
            raise ContextLengthExceeded(formatted, http_status=http_status, error_code=error_code)
        if code in {"model_not_found", "model_not_available", "permission_denied"}:
            raise ResponsesModelUnavailableError(formatted, http_status=http_status, error_code=error_code)
        if code in {
            "insufficient_quota",
            "invalid_prompt",
            "model_output_invalid",
            "usage_not_included",
        }:
            raise ResponsesApiError(formatted, http_status=http_status, error_code=error_code)

        raise ResponsesRetryableError(
            formatted,
            retry_delay_seconds=self._try_parse_retry_after_seconds(code, message),
            http_status=http_status,
            error_code=error_code,
        )

    def _format_incomplete_stream_error(
        self,
        last_event_type: "str",
        output_item_count: "int",
        session_id: "typing.Union[str, None]" = None,
    ) -> "str":
        details = self._base_error_details(self.responses_url(), session_id)
        if last_event_type:
            details.append(("last_event", last_event_type))
        details.append(("output_items_received", str(output_item_count)))
        details.append(
            (
                "meaning",
                "the stream ended without a terminal `response.completed` event",
            )
        )
        details.append(
            (
                "hint",
                "the server should emit `response.failed` on mid-stream errors; "
                "an abrupt end usually points to a backend, proxy, or server bug",
            )
        )
        return self._format_error_message(
            "responses stream ended before `response.completed`",
            details,
        )

    def _format_invalid_event_error(
        self,
        event_name: "str",
        raw_data: "str",
        exc: "json.JSONDecodeError",
        session_id: "typing.Union[str, None]" = None,
    ) -> "str":
        details = self._base_error_details(self.responses_url(), session_id)
        details.append(("event", event_name or "message"))
        details.append(("exception", type(exc).__name__))
        details.append(("detail", str(exc)))
        excerpt = raw_data if len(raw_data) <= 240 else f"{raw_data[:240]}..."
        details.append(("data_excerpt", excerpt))
        return self._format_error_message(
            "responses stream contained an invalid JSON event",
            details,
        )

    def _transport_diagnostics_details(
        self,
        diagnostics: "_StreamDiagnostics",
    ) -> "typing.List[typing.Tuple[str, str]]":
        details: "typing.List[typing.Tuple[str, str]]" = [
            ("raw_lines_received", str(diagnostics.raw_lines_received)),
            ("sse_events_received", str(diagnostics.sse_events_received)),
            ("output_items_received", str(diagnostics.output_items_received)),
        ]
        if diagnostics.last_sse_event_name:
            details.append(("last_sse_event", diagnostics.last_sse_event_name))
        if diagnostics.last_event_type:
            details.append(("last_event_type", diagnostics.last_event_type))
        if diagnostics.last_payload_excerpt:
            details.append(("last_payload_excerpt", diagnostics.last_payload_excerpt))
        return details

    def _truncate_excerpt(self, text: "str", limit: "int") -> "str":
        if len(text) <= limit:
            return text
        return f"{text[:limit]}..."

    def _retry_delay_seconds(self, attempt: "int") -> "float":
        return INITIAL_RETRY_DELAY_SECONDS * (
            RETRY_BACKOFF_FACTOR ** max(min(attempt - 1, 10), 0)
        )  # 200s max

    def _try_parse_retry_after_seconds(
        self,
        code: "str",
        message: "str",
    ) -> "typing.Union[float, None]":
        if code != "rate_limit_exceeded":
            return None
        match = RATE_LIMIT_RETRY_AFTER_RE.search(message)
        if match is None:
            return None
        value = float(match.group(1))
        unit = match.group(2).lower()
        if unit == "ms":
            return value / 1000.0
        return value


def _set_response_read_timeout(response, seconds):
    # Keep-alive responses expose the socket on the urllib3 connection. For
    # Connection: close, http.client retains it on the response file instead.
    raw = getattr(response, "raw", None)
    connection = getattr(raw, "connection", None)
    sock = getattr(connection, "sock", None)
    if sock is None:
        fp = getattr(getattr(raw, "_fp", None), "fp", None)
        sock = getattr(getattr(fp, "raw", None), "_sock", None)
    if sock is not None:
        sock.settimeout(seconds)


def _stream_lines(chunks):
    pending = None
    for chunk in chunks:
        if pending is not None:
            chunk = pending + chunk
        lines = chunk.splitlines()
        if lines and lines[-1] and chunk and lines[-1][-1] == chunk[-1]:
            pending = lines.pop()
        else:
            pending = None
        yield from lines
    if pending is not None:
        yield pending


def _optional_int(value: "object") -> "typing.Union[int, None]":
    if value is None:
        return None
    return int(value)


def _is_context_length_error_message(message: "str") -> "bool":
    lower = message.lower()
    return (
        "context_length_exceeded" in lower
        or "maximum context length" in lower
        or "exceeds the context window" in lower
        or "exceeded the context window" in lower
        or "exceeds the maximum number of tokens" in lower
        or "exceeded the maximum number of tokens" in lower
    )


def _requests_verify_setting() -> "typing.Union[typing.Union[str, bool], None]":
    for env_name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    return None
