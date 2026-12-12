"""AGY interaction & placeholder tools: update_steps, search_web, ask_question, run_workflow, swarm, generate_image."""

import asyncio
import gzip
import json
import ssl
import typing
import urllib.error
import urllib.request

from pycodex.protocol import JSONDict, JSONValue
from pycodex.tools.base_tool import ToolContext
from responses_server.transport import (
    encode_gemini_request_body,
    is_gzip_request_rejected_http_error,
    mark_gzip_unsupported,
    should_gzip_gemini_request,
)

from ..models import AGY_USER_AGENT
from . import (
    AgyBaseTool,
    AgyToolError,
    AgyToolRegistry,
    AgyToolValidationError,
    SearchHandler,
    json_type_name,
)

if typing.TYPE_CHECKING:
    from responses_server.config import CompatServerConfig


DEFAULT_SEARCH_WEB_MODEL = "gemini-3.1-flash-lite"

SEARCH_WEB_SYSTEM_INSTRUCTION = (
    "You are a search engine bot. You will be given a query from a user. "
    "Your task is to search the web for relevant information that will help the user. "
    "You MUST perform a web search. Do not respond or interact with the user, "
    "please respond as if they typed the query into a search bar."
)

_VALID_STEP_STATUSES = ("pending", "in_progress", "done", "skipped", "failed")


def _unary_gemini_url(compat_config: "CompatServerConfig", api_model: "str") -> "str":
    stream_url = compat_config.outcomming_gemini_url(api_model)
    if ":streamGenerateContent?alt=sse" in stream_url:
        return stream_url.replace(":streamGenerateContent?alt=sse", ":generateContent")
    if ":streamGenerateContent" in stream_url:
        return stream_url.replace(":streamGenerateContent", ":generateContent")
    return stream_url


def _execute_gemini_web_search_sync(
    compat_config: "CompatServerConfig",
    fallback_api_model: "str",
    query: "str",
    domain: "typing.Optional[str]",
) -> "str":
    query_text = f"{query} site:{domain}" if domain else query
    headers: "typing.Dict[str, str]" = {
        "Content-Type": "application/json",
        "User-agent": AGY_USER_AGENT,
        "x-goog-api-client": AGY_USER_AGENT,
        "Accept-Encoding": "gzip",
    }
    for k, v in compat_config.outcomming_http_headers.items():
        if k.lower() in ("user-agent", "x-goog-api-client"):
            continue
        headers[k] = v
    api_key = compat_config.outcomming_api_key()
    if api_key is not None:
        headers["x-goog-api-key"] = api_key

    def _send_post(url: "str", raw_body: "bytes", compress: "bool") -> "bytes":
        req_headers = dict(headers)
        if compress:
            req_headers["Content-Encoding"] = "gzip"
        req = urllib.request.Request(
            url,
            data=encode_gemini_request_body(raw_body, compress),
            headers=req_headers,
            method="POST",
        )
        with urllib.request.urlopen(
            req,
            context=ssl.create_default_context(),
            timeout=compat_config.timeout_seconds,
        ) as resp:
            raw = resp.read()
            if (resp.headers.get("Content-Encoding") or "").strip().lower() == "gzip":
                raw = gzip.decompress(raw)
            return raw

    def _call_once(target_model: "str", use_google_search: "bool") -> "str":
        url = _unary_gemini_url(compat_config, target_model)
        payload: "typing.Dict[str, object]" = {
            "contents": [{"parts": [{"text": query_text}], "role": "user"}],
            "generationConfig": {},
            "systemInstruction": {
                "parts": [{"text": SEARCH_WEB_SYSTEM_INSTRUCTION}],
                "role": "user",
            },
        }
        if use_google_search:
            payload["tools"] = [{"googleSearch": {}}]
        body_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        use_gzip = should_gzip_gemini_request(compat_config.outcomming_base_url)
        try:
            raw = _send_post(url, body_bytes, use_gzip)
        except urllib.error.HTTPError as exc:
            err_raw = exc.read()
            if (exc.headers.get("Content-Encoding") or "").strip().lower() == "gzip":
                try:
                    err_raw = gzip.decompress(err_raw)
                except OSError:
                    pass
            err_text = err_raw.decode("utf-8", errors="replace")
            if use_gzip and is_gzip_request_rejected_http_error(exc.code, err_text):
                mark_gzip_unsupported(compat_config.outcomming_base_url)
                raw = _send_post(url, body_bytes, False)
            else:
                exc._pyagy_cached_err_text = err_text  # type: ignore[attr-defined]
                raise

        decoded = raw.decode("utf-8", errors="replace").strip()
        chunks: "typing.List[typing.Dict[str, object]]" = []
        if decoded.startswith("{"):
            parsed_unary = json.loads(decoded)
            if isinstance(parsed_unary, dict):
                chunks.append(parsed_unary)
        else:
            for line in decoded.splitlines():
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                parsed_chunk = json.loads(data_str)
                if isinstance(parsed_chunk, dict):
                    chunks.append(parsed_chunk)

        text_chunks: "typing.List[str]" = []
        sources: "typing.List[typing.Tuple[str, str]]" = []
        for chunk in chunks:
            for cand in chunk.get("candidates") or []:
                for part in (cand.get("content") or {}).get("parts") or []:
                    if not part.get("thought") and isinstance(part.get("text"), str):
                        text_chunks.append(part["text"])
                grounding = cand.get("groundingMetadata") or {}
                for gchunk in grounding.get("groundingChunks") or []:
                    web = gchunk.get("web") if isinstance(gchunk, dict) else None
                    if isinstance(web, dict):
                        uri = str(web.get("uri") or "").strip()
                        raw_title = web.get("title")
                        title = (
                            str(raw_title).strip()
                            if isinstance(raw_title, str) and str(raw_title).strip()
                            else "Untitled"
                        )
                        if uri:
                            sources.append((title, uri))
        summary = "".join(text_chunks).strip()
        output = f'The search for "{query}" returned the following summary:\n{summary}'
        if sources:
            src_lines = [
                f"[{idx}] [{title}]({uri})"
                for idx, (title, uri) in enumerate(sources, 1)
            ]
            output += "\n\nSources:\n" + "\n".join(src_lines)
        output += "\n\nNote: Source URLs are HTTP redirects; check where they resolve if you need the direct link."
        return output

    active_model = DEFAULT_SEARCH_WEB_MODEL
    try:
        return _call_once(active_model, True)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and fallback_api_model and fallback_api_model != active_model:
            active_model = fallback_api_model
            try:
                return _call_once(active_model, True)
            except urllib.error.HTTPError as retry_exc:
                if retry_exc.code in (400, 501):
                    return _call_once(active_model, False)
                exc = retry_exc
        elif exc.code in (400, 501):
            return _call_once(active_model, False)
        cached_text = getattr(exc, "_pyagy_cached_err_text", None)
        if cached_text is None:
            err_raw = exc.read()
            if (exc.headers.get("Content-Encoding") or "").strip().lower() == "gzip":
                err_raw = gzip.decompress(err_raw)
            cached_text = err_raw.decode("utf-8", errors="replace")
        raise AgyToolError(f"search_web HTTP {exc.code}: {cached_text[:300]}") from exc
    except Exception as exc:
        raise AgyToolError(f"search_web failed: {exc}") from exc


class UpdateStepsTool(AgyBaseTool):
    """Implements AGY `update_steps`."""

    async def run(self, context: "ToolContext", args: "JSONValue") -> "str":
        params = self.require_dict_args(args)
        extra_top = sorted(k for k in params if k not in ("steps",))
        if extra_top:
            joined = ", ".join(f"'{k}'" for k in extra_top)
            raise AgyToolValidationError(
                f"invalid arguments:\n- additional properties {joined} not allowed"
            )
        if "steps" not in params:
            raise AgyToolValidationError("invalid arguments:\n- missing property 'steps'")
        raw_steps = params["steps"]
        if not isinstance(raw_steps, list):
            raise AgyToolValidationError(
                f"invalid arguments:\n- at '/steps': got {json_type_name(raw_steps)}, want array"
            )
        if len(raw_steps) > 12:
            raise AgyToolValidationError(
                f"invalid arguments:\n- at '/steps': maxItems: got {len(raw_steps)}, want 12"
            )
        normalized: "typing.List[typing.Dict[str, str]]" = []
        for idx, item in enumerate(raw_steps):
            if not isinstance(item, dict):
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/steps/{idx}': got {json_type_name(item)}, want object"
                )
            extra_keys = sorted(k for k in item if k not in ("title", "status"))
            if extra_keys:
                joined = ", ".join(f"'{k}'" for k in extra_keys)
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/steps/{idx}': additional properties {joined} not allowed"
                )
            if "title" not in item:
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/steps/{idx}': missing property 'title'"
                )
            if "status" not in item:
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/steps/{idx}': missing property 'status'"
                )
            title = item.get("title")
            status = item.get("status")
            if not isinstance(title, str):
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/steps/{idx}/title': got {json_type_name(title)}, want string"
                )
            if not isinstance(status, str):
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/steps/{idx}/status': got {json_type_name(status)}, want string"
                )
            if status not in _VALID_STEP_STATUSES:
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/steps/{idx}/status': "
                    "value must be one of 'pending', 'in_progress', 'done', 'skipped', 'failed'"
                )
            normalized.append({"title": title, "status": str(status)})

        if len(normalized) == 0:
            raise AgyToolError("steps must not be empty")
        for step_no, step in enumerate(normalized, 1):
            if not step["title"].strip():
                raise AgyToolError(f"step {step_no} has an empty title")

        self._registry.steps = normalized
        return "OK"


class SearchWebTool(AgyBaseTool):
    """Implements AGY `search_web`."""

    def __init__(
        self,
        declaration: "JSONDict",
        registry: "AgyToolRegistry",
        compat_config: "typing.Optional[CompatServerConfig]" = None,
        api_model_getter: "typing.Optional[typing.Callable[[], str]]" = None,
        search_handler: "typing.Optional[SearchHandler]" = None,
    ) -> "None":
        super().__init__(declaration, registry)
        self._compat_config = compat_config
        self._api_model_getter = api_model_getter
        self._search_handler = search_handler

    async def run(self, context: "ToolContext", args: "JSONValue") -> "str":
        params = self.require_dict_args(args)
        query = params.get("query")
        if not isinstance(query, str) or not query.strip():
            raise AgyToolError("query must be a non-empty string")
        domain = params.get("domain")
        if domain is not None and not isinstance(domain, str):
            raise AgyToolError("domain must be a string")
        clean_domain = domain.strip() if isinstance(domain, str) and domain.strip() else None

        if self._search_handler is not None:
            return await self._search_handler(query.strip(), clean_domain)
        if self._compat_config is not None:
            fallback_model = (
                self._api_model_getter()
                if self._api_model_getter is not None
                else DEFAULT_SEARCH_WEB_MODEL
            )
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                _execute_gemini_web_search_sync,
                self._compat_config,
                fallback_model,
                query.strip(),
                clean_domain,
            )
        raise AgyToolError("search_web backend is not configured")


class AskQuestionPlaceholderTool(AgyBaseTool):
    """Schema-preserving placeholder for disabled `ask_question`."""

    async def run(self, context: "ToolContext", args: "JSONValue") -> "str":
        raise AgyToolError("ask_question is disabled")


class RunWorkflowPlaceholderTool(AgyBaseTool):
    """Schema-preserving placeholder for `run_workflow` in CLI mode."""

    async def run(self, context: "ToolContext", args: "JSONValue") -> "str":
        raise AgyToolError("tool is not enabled in pyagy CLI mode")


class SwarmPlaceholderTool(AgyBaseTool):
    """Schema-preserving placeholder for `swarm` in CLI mode."""

    async def run(self, context: "ToolContext", args: "JSONValue") -> "str":
        raise AgyToolError("tool is not enabled in pyagy CLI mode")


class GenerateImagePlaceholderTool(AgyBaseTool):
    """Schema-preserving placeholder for subagent `generate_image` in CLI mode."""

    async def run(self, context: "ToolContext", args: "JSONValue") -> "str":
        raise AgyToolError("tool is not enabled in pyagy CLI mode")
