"""Unit and integration tests for pyagy 12+2 tools, models, config, resume, and CLI."""

import asyncio
import base64
from datetime import datetime, timezone
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import subprocess
import threading
import typing

import pytest

from pycodex.protocol import ToolCall, UserMessage
from pycodex.tools.base_tool import ToolContext
from tests.fakes import png_image_part, wav_audio_part

from pyagy import __version__
from pyagy.bootstrap import build_agy_session
from pyagy.cli import main as pyagy_main
from pyagy.context import (
    AGY_AUTO_COMPACTION_PROMPT,
    AGY_MANUAL_COMPACTION_PROMPT,
    SpawnedSubagentSummary,
    format_checkpoint_transcript_text,
    format_wire_context_summary,
    normalize_agy_usage,
)
from pyagy.models import (
    OFFICIAL_MODELS,
    normalize_effort_level,
    resolve_agy_model,
    resolve_subagent_model,
)
from pyagy.task_manager import cron_matches, next_cron_fire_time, parse_cron_expression
from pyagy.tools import load_official_declarations
from pyagy.transcript import (
    AGY_TOOL_OUTPUT_MAX_BYTES,
    AgyTranscriptStore,
    truncate_agy_tool_output,
)


def _write_codex_gemini_config(
    root: "Path",
    base_url: "str",
    compat_api: "str" = "gemini",
    stream_max_retries: "typing.Optional[int]" = None,
) -> "Path":
    cfg = root / "config.toml"
    retry_line = (
        f"stream_max_retries = {int(stream_max_retries)}\n"
        if stream_max_retries is not None
        else ""
    )
    cfg.write_text(
        'model = "gemini-4-carbon-high"\n'
        'model_provider = "gmock"\n\n'
        "[model_providers.gmock]\n"
        'name = "Gemini Mock"\n'
        f'base_url = "{base_url}/v1beta"\n'
        'env_key = "PYAGY_UNIT_API_KEY"\n'
        f'compat_api = "{compat_api}"\n'
        f"{retry_line}\n"
        "[profiles.alt]\n"
        'model = "gemini-3.8-flash-low"\n'
        'model_provider = "gmock"\n',
        encoding="utf-8",
    )
    return cfg


class _LocalGeminiResponder:
    """Minimal local HTTP server for Gemini SSE and search_web tests."""

    def __init__(
        self,
        handler_fn: "typing.Callable[[str, typing.Dict[str, object]], typing.Tuple[int, bytes, bool]]",
        reject_gzip_status: "typing.Optional[int]" = None,
    ) -> "None":
        self.requests: "typing.List[typing.Tuple[str, typing.Dict[str, object]]]" = []
        self.request_encodings: "typing.List[str]" = []
        lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: "str", *args: "object") -> "None":
                return

            def do_POST(self) -> "None":
                length = int(self.headers.get("Content-Length") or 0)
                raw_bytes = self.rfile.read(length)
                req_enc = (self.headers.get("Content-Encoding") or "").strip().lower()
                with lock:
                    outer.request_encodings.append(req_enc)
                if req_enc == "gzip":
                    if reject_gzip_status is not None:
                        err_payload = b'{"error":{"code":400,"message":"Invalid JSON payload: unexpected character"}}'
                        self.send_response(reject_gzip_status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err_payload)))
                        self.end_headers()
                        self.wfile.write(err_payload)
                        return
                    raw_bytes = gzip.decompress(raw_bytes)
                body = json.loads(raw_bytes.decode("utf-8"))
                with lock:
                    outer.requests.append((self.path, body))
                    status, payload_bytes, is_gzip = handler_fn(self.path, body)
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                if is_gzip:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> "str":
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __enter__(self) -> "_LocalGeminiResponder":
        self._thread.start()
        return self

    def __exit__(self, exc_type: "object", exc: "object", tb: "object") -> "None":
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


def _sse_bytes(
    parts: "typing.Sequence[typing.Dict[str, object]]",
    extra_cand: "typing.Optional[typing.Dict[str, object]]" = None,
) -> "bytes":
    cand: "typing.Dict[str, object]" = {
        "content": {"role": "model", "parts": list(parts)},
        "finishReason": "STOP",
    }
    if extra_cand:
        cand.update(extra_cand)
    event = {
        "candidates": [cand],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 8},
    }
    return ("data: " + json.dumps(event, separators=(",", ":")) + "\n\n").encode("utf-8")


def _make_tool_context(cwd: "Path", conv_id: "str", call_id: "str") -> "ToolContext":
    return ToolContext(
        turn_id="turn-1",
        history=(),
        cwd=cwd,
        agent_id="root",
        encrypted_messages=False,
        call_id=call_id,
        session_id=conv_id,
    )


def test_agy_rejects_audio_without_inline_bytes():
    from starlette.testclient import TestClient
    from pyagy.gemini_wire import AgyManagedResponseServer
    from responses_server.config import CompatServerConfig

    app = AgyManagedResponseServer.build_app(CompatServerConfig(outcomming_api="gemini"))
    with TestClient(app) as client:
        response = client.post("/v1/responses", json={
            "model": "gemini-4-neon-low", "input": [
                UserMessage.from_content([{"type": "input_audio", "file_id": "file-123"}]).serialize(),
            ],
        })
    assert response.status_code == 400
    assert "audio_url" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_audio_user_turn_replays_with_original_metadata_and_compacts(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "fake")
    audio = wav_audio_part(0.05)
    recording = {"inlineData": {"mimeType": "audio/wav", "data": audio["audio_url"].split(",")[1]}}
    now = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
    with _LocalGeminiResponder(lambda path, body: (200, _sse_bytes([{"text": "ok"}]), False)) as server:
        config = _write_codex_gemini_config(tmp_path, server.base_url, stream_max_retries=0)
        options = dict(config_path=config, cwd=tmp_path, app_data_dir=tmp_path / "agy", clock=lambda: now)
        session = build_agy_session(**options)
        try:
            node = session.root_node
            await node.start()
            await (await node.runtime.submit_input([audio])).future
            first = server.requests[0][1]["contents"][0]
            begin, clip, end = first["parts"]
            assert begin == {"text": "<USER_REQUEST>\n"}
            assert clip == recording
            assert end["text"].startswith("\n</USER_REQUEST>\n<ADDITIONAL_METADATA>")
            assert "2026-12-01T12:00:00+00:00" in end["text"]
            assert "<USER_SETTINGS_CHANGE>" in end["text"]
            assert node.agent.history[0].serialize()["content"] == [audio]
        finally:
            await session.close()

        now = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
        session = build_agy_session(resume_conversation_id=node.conversation_id, **options)
        try:
            node = session.root_node
            assert node.agent.history[0].serialize()["content"] == [audio]
            await node.start()
            node.set_model("gemini-4-neon-low")
            image = png_image_part()
            mixed = [{"type": "input_text", "text": "/compact literal "}, audio, image,
                     {"type": "input_text", "text": " then "}, audio]
            await (await node.runtime.submit_input(mixed)).future
            assert len(server.requests) == 2
            contents = server.requests[1][1]["contents"]
            assert contents[0] == first
            parts = contents[2]["parts"]
            assert [p for p in parts if "inlineData" in p] == [
                recording, {"inlineData": {"mimeType": "image/png", "data": image["image_url"].split(",")[1]}},
                recording,
            ]
            restored = AgyTranscriptStore.load_conversation(options["app_data_dir"], node.conversation_id)
            literal = next(m for m in restored.history
                           if isinstance(m, UserMessage) and m.text.startswith("/compact"))
            assert literal.serialize()["content"] == mixed
            text = "".join(p.get("text", "") for p in parts)
            assert text.startswith("<USER_REQUEST>\n/compact literal  then \n</USER_REQUEST>")
            assert "2026-12-02T12:00:00+00:00" in text
            assert "from Gemini 4 Carbon (High) to Gemini 4 Neon (Low)" in text
            await (await node.runtime.submit_input("/compact")).future
            assert server.requests[2][1]["contents"][:3] == contents[:3]
            assert "[Audio]" in node.agent.history[0].text
            assert "[Image]" in node.agent.history[0].text
            assert image["image_url"] not in node.agent.history[0].text
            assert audio["audio_url"] not in node.agent.history[0].text
        finally:
            await session.close()


def test_models_efforts_and_subagent_tiers() -> "None":
    assert len(OFFICIAL_MODELS) == 25
    for slug, expected_display in OFFICIAL_MODELS:
        spec = resolve_agy_model(slug)
        assert spec.display_name == expected_display
        gen_cfg = spec.generation_config()
        if "3.1-pro" in slug:
            assert spec.api_model == "gemini-3.1-pro-preview"
            assert gen_cfg["maxOutputTokens"] == 65535
            expected_budget = 1024 if slug.endswith("-low") else -1
            assert gen_cfg["thinkingConfig"] == {
                "includeThoughts": True,
                "thinkingBudget": expected_budget,
            }
        else:
            assert gen_cfg["maxOutputTokens"] == 65536
            assert gen_cfg["thinkingConfig"]["includeThoughts"] is True
            assert gen_cfg["thinkingConfig"]["thinkingLevel"] in ("LOW", "MEDIUM", "HIGH", "XHIGH")

    overridden = resolve_agy_model("gemini-4-neon-low", explicit_effort="xhigh")
    assert overridden.display_name == "Gemini 4 Neon (XHigh)"
    assert overridden.generation_config()["thinkingConfig"]["thinkingLevel"] == "XHIGH"

    max_spec = resolve_agy_model("gemini-4-carbon-low", explicit_effort="max")
    assert max_spec.display_name == "Gemini 4 Carbon (High)"
    routed_spec = resolve_agy_model(
        "gemini-4-argon:huayi-vertex-dst", config_effort="xhigh"
    )
    assert routed_spec.api_model == "gemini-4-argon:huayi-vertex-dst"
    assert routed_spec.display_name == "Gemini 4 Argon (High)"
    assert routed_spec.generation_config()["thinkingConfig"]["thinkingLevel"] == "HIGH"
    assert normalize_effort_level("minimal") == "low"
    with pytest.raises(ValueError, match="unsupported reasoning effort"):
        normalize_effort_level("turbo")

    assert resolve_subagent_model(None, "gemini-4-neon-xhigh") == "gemini-4-neon-xhigh"
    assert resolve_subagent_model("inherit", "gemini-3.1-pro-low") == "gemini-3.1-pro-low"
    assert resolve_subagent_model("flash_lite", "gemini-4-carbon-high") == "gemini-3.1-flash-lite"
    assert resolve_subagent_model("flash", "gemini-4-carbon-high") == "gemini-3.8-flash-medium"
    assert resolve_subagent_model("pro", "gemini-3.6-flash-low") == "gemini-4-argon-high"
    lite_spec = resolve_agy_model("gemini-3.1-flash-lite")
    assert lite_spec.generation_config() == {
        "maxOutputTokens": 65536,
        "thinkingConfig": {"includeThoughts": True, "thinkingBudget": -1},
    }
    with pytest.raises(ValueError, match="unsupported subagent Model tier"):
        resolve_subagent_model("ultra", "gemini-4-carbon-high")


def test_pyagy_config_example_loads(tmp_path: "Path") -> "None":
    from pycodex.config import CodexConfig

    repo_root = Path(__file__).resolve().parents[3]
    example_path = repo_root / "config_examples" / "pyagy.config.toml"
    assert example_path.is_file()

    standalone = CodexConfig.from_env(example_path)
    assert standalone.harness == "pyagy"
    assert standalone.provider.compat_api == "gemini"
    assert standalone.provider.model == "gemini-4-carbon-high"
    assert standalone.provider.api_key_env == "GEMINI_API_KEY"

    base_cfg = tmp_path / "config.toml"
    base_cfg.write_text('model = "gpt-5.4"\nmodel_provider = "openai"\n', encoding="utf-8")
    (tmp_path / "pyagy.config.toml").write_text(
        example_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    overlay = CodexConfig.from_env(base_cfg, profile="pyagy")
    assert overlay.profile == "pyagy"
    assert overlay.harness == "pyagy"
    assert overlay.provider.compat_api == "gemini"
    assert overlay.provider.model == "gemini-4-carbon-high"


def test_cron_parser_and_next_fire_time() -> "None":
    parsed = parse_cron_expression("*/15 9-17 * * 1-5,7")
    assert 0 in parsed.days_of_week  # Sunday 7 normalized to 0
    assert 15 in parsed.minutes and 45 in parsed.minutes

    monday_morning = datetime(2026, 11, 16, 8, 50, tzinfo=timezone.utc)
    nxt = next_cron_fire_time(parsed, monday_morning)
    assert (nxt.hour, nxt.minute) == (9, 0)
    assert cron_matches(parsed, nxt)

    with pytest.raises(ValueError, match="5 fields"):
        parse_cron_expression("* * * *")
    with pytest.raises(ValueError, match="out of bounds"):
        parse_cron_expression("61 * * * *")


@pytest.mark.asyncio
async def test_file_tools_and_placeholders(tmp_path: "Path", monkeypatch: "pytest.MonkeyPatch") -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    cfg = _write_codex_gemini_config(tmp_path, "http://127.0.0.1:9")
    app_data = tmp_path / "appdata"
    ws = tmp_path / "ws"
    ws.mkdir()

    session = build_agy_session(config_path=cfg, cwd=ws, app_data_dir=app_data)
    try:
        reg = session.root_node.tool_registry
        conv_id = session.root_node.conversation_id
        official_order, _ = load_official_declarations()
        assert "ask_question" in official_order
        assert "update_steps" in official_order
        assert [s.name for s in reg.model_visible_specs()] == list(official_order)
        assert len(official_order) == 15

        async def _exec(name: "str", args: "typing.Dict[str, object]", cid: "str") -> "typing.Tuple[bool, str]":
            res = await reg.execute(
                ToolCall(call_id=cid, name=name, arguments=args),
                _make_tool_context(ws, conv_id, cid),
            )
            return bool(res.is_error), str(res.output)

        # Disabled tool (`ask_question`) remains in declarations and returns disabled when called
        is_err, out = await _exec(
            "ask_question",
            {"questions": [{"question": "Pick one", "options": ["A", "B"]}]},
            "c_aq",
        )
        assert is_err is True
        assert out == "Encountered error in tool execution: ask_question is disabled"

        # Placeholders
        for ph in ("run_workflow", "swarm"):
            is_err, out = await _exec(ph, {}, f"c_{ph}")
            assert is_err is True
            assert "tool is not enabled in pyagy CLI mode" in out

        # write_file: create, overwrite guard, append, overwrite, artifact metadata
        target = ws / "sub" / "notes.txt"
        err, out = await _exec("write_file", {"Path": str(target), "Content": "a\nb\nc\n"}, "w1")
        assert not err and out.endswith("Created file.")

        err, out = await _exec("write_file", {"Path": str(target), "Content": "dup"}, "w_dup")
        assert err and "already exists" in out

        err, out = await _exec(
            "write_file",
            {"Path": str(target), "Content": "x", "Overwrite": True, "Append": True},
            "w_both",
        )
        assert err and "Overwrite and Append cannot both be true" in out

        err, _ = await _exec(
            "write_file",
            {"Path": str(target), "Content": "d\ne\n", "Append": True},
            "w_app",
        )
        assert not err

        artifact_path = session.root_node.transcript_store.brain_dir / "plan.md"
        session.root_node.transcript_store.ensure_dirs()
        err, _ = await _exec(
            "write_file",
            {
                "Path": str(artifact_path),
                "Content": "# Plan\n",
                "ArtifactMetadata": {"ArtifactType": "implementation_plan", "Summary": "Plan doc"},
            },
            "w_art",
        )
        assert not err
        meta_file = (
            session.root_node.transcript_store.system_dir / "artifacts" / "plan.md.metadata.json"
        )
        assert json.loads(meta_file.read_text(encoding="utf-8"))["Summary"] == "Plan doc"

        # edit_file: multiple occurrences & missing target
        err, out = await _exec(
            "edit_file",
            {"Path": str(target), "Target": "\n", "Replacement": "!\n"},
            "e_multi",
        )
        assert not err
        assert "Made 5 replacements" in out

        err, out = await _exec(
            "edit_file",
            {"Path": str(target), "Target": "nonexistent", "Replacement": "z"},
            "e_miss",
        )
        assert err and "target content not found in the file" in out

        # edit_file: multi-edit Edits (atomic multi-spot, mutual exclusion, overlap & missing errors)
        multi_file = ws / "multi_edit.txt"
        multi_file.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
        err, out = await _exec(
            "edit_file",
            {
                "Path": str(multi_file),
                "Target": "alpha",
                "Replacement": "A",
                "Edits": [{"Target": "beta", "Replacement": "B"}],
            },
            "e_both_modes",
        )
        assert err and "set either Edits or Target and Replacement, not both" in out

        err, out = await _exec(
            "edit_file",
            {
                "Path": str(multi_file),
                "Edits": [
                    {"Target": "beta\ngamma", "Replacement": "BG"},
                    {"Target": "gamma\ndelta", "Replacement": "GD"},
                ],
            },
            "e_overlap",
        )
        assert err and "- edits 1 and 2 overlap at line 3; combine them into one edit" in out
        assert multi_file.read_text(encoding="utf-8") == "alpha\nbeta\ngamma\ndelta\n"

        err, out = await _exec(
            "edit_file",
            {
                "Path": str(multi_file),
                "Edits": [
                    {"Target": "alpha", "Replacement": "ALPHA"},
                    {"Target": "missing_tok", "Replacement": "X"},
                ],
            },
            "e_partial_fail",
        )
        assert err and "no edits were applied" in out and "- edit 2:" in out
        assert multi_file.read_text(encoding="utf-8") == "alpha\nbeta\ngamma\ndelta\n"

        err, out = await _exec(
            "edit_file",
            {
                "Path": str(multi_file),
                "Edits": [
                    {"Target": "alpha", "Replacement": "ALPHA"},
                    {"Target": "delta", "Replacement": "DELTA\nEPSILON"},
                ],
            },
            "e_multi_ok",
        )
        assert not err
        assert out == f"Applied 2 edits (2 replacements) in {multi_file} (+3/-2 lines)."
        assert multi_file.read_text(encoding="utf-8") == "ALPHA\nbeta\ngamma\nDELTA\nEPSILON\n"

        # update_steps: valid checklist & validation errors
        err, out = await _exec(
            "update_steps",
            {
                "steps": [
                    {"title": "Inspect wire format", "status": "done"},
                    {"title": "Implement tool updates", "status": "in_progress"},
                    {"title": "Run parity suite", "status": "pending"},
                ]
            },
            "u_ok",
        )
        assert not err and out == "OK"
        assert len(reg.steps) == 3 and reg.steps[1]["status"] == "in_progress"

        err, out = await _exec("update_steps", {"steps": []}, "u_empty")
        assert err and "steps must not be empty" in out

        err, out = await _exec(
            "update_steps",
            {"steps": [{"title": f"s{i}", "status": "pending"} for i in range(13)]},
            "u_13",
        )
        assert err and out.startswith("Encountered error in tool validation: invalid arguments:\n- at '/steps': maxItems: got 13, want 12")

        err, out = await _exec(
            "update_steps",
            {"steps": [{"title": "   ", "status": "pending"}]},
            "u_blank_title",
        )
        assert err and out == "Encountered error in tool execution: step 1 has an empty title"

        audio = wav_audio_part(0.05)
        clip = ws / "clip.WAV"
        clip.write_bytes(base64.b64decode(audio["audio_url"].split(",")[1]))
        result = await reg.execute(
            ToolCall("r_audio", "read_file", {"Path": str(clip)}),
            _make_tool_context(ws, conv_id, "r_audio"),
        )
        assert not result.is_error
        assert result.content_items[1] == audio

        # read_file: StartLine/EndLine, ByteOffset, directory error, >800 lines, >46KB single line
        err, out = await _exec(
            "read_file",
            {"Path": str(target), "StartLine": 2, "EndLine": 4},
            "r_slice",
        )
        assert not err
        assert "Showing lines 2-4 of 5\n2: b!\n3: c!\n4: d!" in out

        err, out = await _exec(
            "read_file",
            {"Path": str(target), "StartLine": 1, "EndLine": 3, "ByteOffset": 3},
            "r_byte",
        )
        assert not err
        assert (
            out
            == "Partial read (lines 1-3 of 5). Showing bytes 3-17 of 17 in this line range.\na!\n2: b!\n3: c!"
        )

        err, out = await _exec("read_file", {"Path": str(ws)}, "r_dir")
        assert err and "path is a directory, not a file" in out

        big_lines = ws / "many.txt"
        big_lines.write_text("".join(f"line-{i}\n" for i in range(1, 951)), encoding="utf-8")
        err, out = await _exec("read_file", {"Path": str(big_lines)}, "r_many")
        assert not err and "Showing lines 1-800 of 950\n" in out

        huge_single = ws / "huge.txt"
        huge_single.write_text("X" * 60000, encoding="utf-8")
        err, out = await _exec("read_file", {"Path": str(huge_single)}, "r_huge")
        assert (
            not err
            and "Partial read (lines 1-1 of 1). Showing bytes 0-46080 of 60003 in this line range, truncated at the 46080-byte limit."
            in out
        )
        assert "ByteOffset=46080.\n1: " in out
        assert len(out.encode("utf-8")) < 47000
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_command_schedule_and_subagent_lifecycle(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")

    def _responder(_path: "str", _body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        return 200, _sse_bytes([{"text": "Subagent finished.", "thoughtSignature": "c3Vi"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        app_data = tmp_path / "appdata"
        ws = tmp_path / "repo"
        ws.mkdir()
        subprocess.run(["git", "init", str(ws)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(ws), "config", "user.email", "t@example.com"], check=True)
        subprocess.run(["git", "-C", str(ws), "config", "user.name", "Tester"], check=True)
        (ws / "seed.txt").write_text("seed\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(ws), "add", "seed.txt"], check=True)
        subprocess.run(["git", "-C", str(ws), "commit", "-m", "init"], check=True, capture_output=True)

        session = build_agy_session(config_path=cfg, cwd=ws, app_data_dir=app_data)
        try:
            await session.root_node.start()
            reg = session.root_node.tool_registry
            conv_id = session.root_node.conversation_id

            async def _exec(name: "str", args: "typing.Dict[str, object]", cid: "str") -> "typing.Tuple[bool, str]":
                res = await reg.execute(
                    ToolCall(call_id=cid, name=name, arguments=args),
                    _make_tool_context(ws, conv_id, cid),
                )
                return bool(res.is_error), str(res.output)

            # Interactive background command + status + send_input + kill
            env = reg.runtime_environment
            assert env.background_work_count(False) == 0
            assert env.background_work_snapshot() == []

            err, bg_out = await _exec(
                "run_command",
                {
                    "CommandLine": 'read line && echo "GOT:$line" && sleep 10',
                    "WaitMsBeforeAsync": 500,
                    "toolSummary": "interactive read",
                },
                "cmd_bg",
            )
            assert not err and "Tool is running as a background task with task id: " in bg_out
            bg_task_id = bg_out.splitlines()[0].split("task id: ", 1)[1].strip()
            assert env.background_work_count(False) == 1
            assert env.background_work_count(True) == 1
            bg_snap = env.background_work_snapshot()
            assert len(bg_snap) == 1
            assert bg_snap[0]["tool"] == "run_command"
            assert bg_snap[0]["kind"] == "exec"
            assert bg_snap[0]["task_id"] == bg_task_id
            assert bg_snap[0]["is_daemon"] is False
            assert bg_snap[0]["status"] == "running"
            assert bg_snap[0]["tty"] is True
            assert bg_snap[0]["exit_code"] is None
            assert "description" not in bg_snap[0]
            assert "log_path" not in bg_snap[0]
            assert isinstance(bg_snap[0]["pid"], int) and bg_snap[0]["pid"] > 0

            err, send_out = await _exec(
                "manage_task",
                {"Action": "send_input", "TaskId": bg_task_id, "Input": "hello_pty\n"},
                "mt_in",
            )
            assert not err and f'Input sent to task "{bg_task_id}".' in send_out

            await asyncio.sleep(0.25)
            err, st_out = await _exec(
                "manage_task",
                {"Action": "status", "TaskId": bg_task_id},
                "mt_st",
            )
            assert not err and "Status: RUNNING" in st_out and "GOT:hello_pty" in st_out

            err, kill_out = await _exec(
                "manage_task",
                {"Action": "kill", "TaskId": bg_task_id},
                "mt_kill",
            )
            assert not err and f'Task "{bg_task_id}" cancelled.' in kill_out
            err, kill_again = await _exec(
                "manage_task",
                {"Action": "kill", "TaskId": bg_task_id},
                "mt_kill_again",
            )
            assert (
                not err
                and kill_again
                == f'Task "{bg_task_id}" is not running (status: CANCELED); nothing to kill.'
            )
            assert env.background_work_count(False) == 0
            assert env.background_work_snapshot() == []

            # A daemon does not hold print mode open, but its exit can wake an idle agent.
            err, daemon_out = await _exec(
                "run_command",
                {
                    "CommandLine": "read line",
                    "WaitMsBeforeAsync": 500,
                    "IsDaemon": True,
                    "toolSummary": "dev daemon",
                },
                "cmd_daemon",
            )
            assert not err
            daemon_tid = daemon_out.splitlines()[0].split("task id: ", 1)[1].strip()
            assert env.background_work_count(False) == 1
            assert env.background_work_count(True) == 1
            await session.root_node.wait_until_settled(timeout_seconds=1)
            daemon_snap = env.background_work_snapshot()
            assert len(daemon_snap) == 1 and daemon_snap[0]["is_daemon"] is True
            finished = asyncio.Event()
            session.root_node.add_event_listener(
                lambda event: finished.set() if event.kind == "turn_completed" else None
            )
            err, _ = await _exec("manage_task", {"Action": "send_input", "TaskId": daemon_tid, "Input": "exit\n"}, "mt_exit")
            assert not err
            await asyncio.wait_for(finished.wait(), 5)
            assert any(
                daemon_tid + '" finished' in msg.text
                for msg in session.root_node.agent.history if isinstance(msg, UserMessage)
            )
            assert env.background_work_snapshot() == []

            # Schedule mutual exclusion & TimerCondition="any" early cancel on incoming message
            err, bad1 = await _exec(
                "schedule",
                {"DurationSeconds": 10, "MaxIterations": 2, "Prompt": "bad"},
                "sc_bad1",
            )
            assert err and "MaxIterations cannot be used with DurationSeconds" in bad1

            err, bad2 = await _exec(
                "schedule",
                {"CronExpression": "* * * * *", "TimerCondition": "any", "Prompt": "bad"},
                "sc_bad2",
            )
            assert err and "TimerCondition cannot be used with CronExpression" in bad2

            err, cond_out = await _exec(
                "schedule",
                {"DurationSeconds": 60, "TimerCondition": "any", "Prompt": "cond timer"},
                "sc_cond",
            )
            assert not err
            cond_tid = cond_out.splitlines()[0].split("task id: ", 1)[1].strip()
            assert env.background_work_count(True) == 1
            assert env.background_work_snapshot()[0]["kind"] == "schedule"
            assert "description" not in env.background_work_snapshot()[0]
            assert "log_path" not in env.background_work_snapshot()[0]
            session.root_node.deliver_system_message("peer ping", sender="peer-1", wake_if_idle=False)
            timer = session.root_node.task_manager._tasks[cond_tid]
            assert timer.status == "DONE"
            assert not timer.log_path.with_suffix(".schedule.json").exists()
            assert env.background_work_count(True) == 0
            assert env.background_work_snapshot() == []

            # Waking TimerCondition message sets runtime busy BEFORE emitting background_work update
            err, wake_cond_out = await _exec(
                "schedule",
                {"DurationSeconds": 60, "TimerCondition": "any", "Prompt": "wake timer"},
                "sc_wake_cond",
            )
            assert not err
            busy_on_bg_update: "typing.List[bool]" = []
            obs_id = session.root_node.runtime.attach(
                lambda ev: busy_on_bg_update.append(session.root_node.runtime.is_busy)
                if getattr(ev, "kind", "") == "runtime_updated"
                and getattr(ev, "reason", "") == "background_work"
                else None,
                interactive=False,
            )
            try:
                session.root_node.deliver_system_message(
                    "peer wake", sender="peer-2", wake_if_idle=True
                )
                assert busy_on_bg_update == [True]
                await session.root_node.wait_until_settled(timeout_seconds=5.0)
            finally:
                session.root_node.runtime.detach(obs_id)

            # task_manager.restart() cancels running tasks and resets count/snapshot
            err, _ = await _exec(
                "schedule",
                {"DurationSeconds": 60, "Prompt": "restart timer"},
                "sc_restart",
            )
            assert not err and env.background_work_count(True) == 1
            session.root_node.task_manager.restart()
            assert env.background_work_count(True) == 0
            assert env.background_work_snapshot() == []

            # define_subagent, invoke_subagent (branch & share), send_message, manage_subagents
            err, builtin_err = await _exec(
                "define_subagent",
                {"Name": "research", "Description": "d", "SystemPrompt": "s"},
                "def_bad",
            )
            assert err and 'agent "research" is a reserved or built-in name' in builtin_err

            err, def_out = await _exec(
                "define_subagent",
                {
                    "Name": "writer_bot",
                    "Description": "Writer",
                    "SystemPrompt": "Write code.",
                    "EnableWriteTools": True,
                    "EnableSubagentTools": True,
                },
                "def_ok",
            )
            assert not err and 'Subagent "writer_bot" defined successfully.' in def_out

            err, inv_branch = await _exec(
                "invoke_subagent",
                {
                    "TypeName": "writer_bot",
                    "Role": "BranchWorker",
                    "Prompt": "Work in branch",
                    "Model": "flash",
                    "Workspace": "branch",
                },
                "inv_b",
            )
            assert not err and '"conversationId":' in inv_branch
            branch_cid = json.loads(
                inv_branch[inv_branch.index("{") : inv_branch.rindex("}") + 1]
            )["conversationId"]
            branch_node = session.controller.get_node(branch_cid)
            assert (branch_node.cwd / "seed.txt").is_file()
            assert env.background_work_count(True) == 1
            sub_snap = env.background_work_snapshot()
            assert len(sub_snap) == 1 and sub_snap[0]["kind"] == "subagent"
            assert sub_snap[0]["conversation_id"] == branch_cid

            err, inv_share = await _exec(
                "invoke_subagent",
                {
                    "TypeName": "writer_bot",
                    "Role": "ShareWorker",
                    "Prompt": "Work in git worktree",
                    "Workspace": "share",
                },
                "inv_s",
            )
            assert not err
            share_cid = json.loads(
                inv_share[inv_share.index("{") : inv_share.rindex("}") + 1]
            )["conversationId"]
            share_node = session.controller.get_node(share_cid)
            assert share_node._git_worktree_repo == ws.resolve()

            await branch_node.wait_until_settled(timeout_seconds=5.0)
            await share_node.wait_until_settled(timeout_seconds=5.0)
            assert env.background_work_count(True) == 0
            assert env.background_work_snapshot() == []

            assert branch_node.runtime.can_close_for_capacity() is True
            await branch_node.task_manager.schedule(
                prompt="hold capacity",
                step_index=999,
                duration_seconds=60,
                timer_condition="any",
            )
            assert branch_node.runtime.can_close_for_capacity() is False
            branch_node.task_manager.kill(f"{branch_cid}/task-999")
            assert branch_node.runtime.can_close_for_capacity() is True

            branch_node.deliver_system_message("status update", wake_if_idle=False)
            assert branch_node.state == "idle"
            assert not branch_node.runtime.is_busy
            assert env.background_work_count(True) == 0

            err, sm_out = await _exec(
                "send_message",
                {"Recipient": branch_cid, "Message": "Follow-up task"},
                "sm_1",
            )
            assert not err and f'Message sent to "{branch_cid}".' in sm_out
            assert env.background_work_count(True) == 1
            await branch_node.wait_until_settled(timeout_seconds=5.0)
            assert env.background_work_count(True) == 0

            err, kill_sub = await _exec(
                "manage_subagents",
                {"Action": "kill", "ConversationIds": [branch_cid]},
                "ms_kill",
            )
            assert not err and "Killed roles: BranchWorker" in kill_sub
            assert not branch_node.cwd.exists()

            err, kill_all = await _exec(
                "manage_subagents",
                {"Action": "kill_all"},
                "ms_killall",
            )
            assert not err and "Killed roles: ShareWorker" in kill_all
            assert not share_node.cwd.exists()
        finally:
            await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", ["conversation", "rollout"])
async def test_schedule_wakes_after_resume(tmp_path, monkeypatch, resume):
    from pyagy import task_manager

    now = 1000.0
    cron_times = iter([now, now + 120])
    monkeypatch.setattr(task_manager, "time", lambda: now)
    monkeypatch.setattr(task_manager, "_next_cron_deadline", lambda expr, exact: next(cron_times))
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    with _LocalGeminiResponder(lambda path, body: (200, _sse_bytes([{"text": "ok"}]), False)) as srv:
        options = dict(
            config_path=_write_codex_gemini_config(tmp_path, srv.base_url), cwd=tmp_path,
            app_data_dir=tmp_path / "appdata", enable_rollout_recording=(resume == "rollout"),
        )
        session = build_agy_session(**options)
        root = session.root_node
        try:
            await root.run_user_prompt("start")
            conversation_id = root.conversation_id
            rollout = root.agent.recorded_session_file_path
            fired = asyncio.Event()
            root.add_event_listener(lambda event: fired.set() if event.kind == "turn_completed" else None)
            await root.task_manager.schedule("tick", 100, cron_expression="* * * * *", is_daemon=True, max_iterations=2)
            await asyncio.wait_for(fired.wait(), 5)
            await root.task_manager.schedule("one-shot", 101, duration_seconds=60)
            await root.task_manager.schedule("cancelled", 102, duration_seconds=60)
            root.task_manager.kill(f"{conversation_id}/task-102")
            assert root.runtime.state_snapshot()["background_work_count"] == 2
        finally:
            await session.close()

        now += 300
        if resume == "conversation":
            options["resume_conversation_id"] = conversation_id
        restored = build_agy_session(**options)
        root = restored.root_node
        try:
            await root.start()
            if resume == "rollout":
                assert root.runtime.state_snapshot()["background_work_count"] == 0
                root.runtime.resume(rollout)
            assert not root.runtime.is_busy
            assert {row["task_id"] for row in root.runtime.background_work_snapshot()} == {
                f"{conversation_id}/task-100", f"{conversation_id}/task-101",
            }
            await root.wait_until_settled(timeout_seconds=5)
            assert root.runtime.state_snapshot()["background_work_count"] == 0
            messages = [msg.text for msg in root.agent.history if isinstance(msg, UserMessage)]
            assert sum(" content=tick\n" in text for text in messages) == 2
            assert sum(" content=one-shot\n" in text for text in messages) == 1
            assert not list(root.task_manager.tasks_dir.glob("*.schedule.json"))
        finally:
            await restored.close()


@pytest.mark.asyncio
async def test_search_web_grounding_and_fallback(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    attempt = [0]

    def _responder(_path: "str", body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        attempt[0] += 1
        if attempt[0] == 1:
            assert body.get("tools") == [{"googleSearch": {}}]
            sse = _sse_bytes(
                [{"text": "Python 3.13 released."}],
                extra_cand={
                    "groundingMetadata": {
                        "groundingChunks": [
                            {"web": {"uri": "https://docs.python.org/3/", "title": "Python Docs"}}
                        ]
                    }
                },
            )
            return 200, gzip.compress(sse), True
        if body.get("tools") == [{"googleSearch": {}}]:
            return 400, b'{"error":"googleSearch unsupported"}', False
        return 200, _sse_bytes([{"text": "Fallback search answer."}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        session = build_agy_session(
            config_path=cfg,
            cwd=tmp_path,
            app_data_dir=tmp_path / "appdata",
        )
        try:
            reg = session.root_node.tool_registry
            cid = session.root_node.conversation_id
            r1 = await reg.execute(
                ToolCall(
                    call_id="sw1",
                    name="search_web",
                    arguments={"query": "python release", "domain": "python.org"},
                ),
                _make_tool_context(tmp_path, cid, "sw1"),
            )
            assert not r1.is_error
            assert 'The search for "python release" returned the following summary:\nPython 3.13 released.' in str(r1.output)
            assert "[1] [Python Docs](https://docs.python.org/3/)" in str(r1.output)
            assert "Note: Source URLs are HTTP redirects" in str(r1.output)

            r2 = await reg.execute(
                ToolCall(call_id="sw2", name="search_web", arguments={"query": "fallback test"}),
                _make_tool_context(tmp_path, cid, "sw2"),
            )
            assert not r2.is_error
            assert "Fallback search answer." in str(r2.output)
        finally:
            await session.close()


def test_config_validation_transcript_fallback_and_cli_modes(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")

    # Reject non-gemini provider
    bad_cfg = _write_codex_gemini_config(tmp_path, "http://127.0.0.1:9", compat_api="chat_completions")
    with pytest.raises(ValueError, match="compat_api='gemini'"):
        build_agy_session(config_path=bad_cfg, cwd=tmp_path, app_data_dir=tmp_path / "appdata")

    # CLI subcommands: models, agents, help, --version
    out = io.StringIO()
    err = io.StringIO()
    assert pyagy_main(["models"], stdout=out, stderr=err) == 0
    model_lines = out.getvalue().strip().splitlines()
    assert model_lines[0] == "Fetching available models..."
    assert len(model_lines) == 26

    out = io.StringIO()
    assert pyagy_main(["agents"], stdout=out, stderr=err) == 0
    assert "research\t" in out.getvalue() and "self\t" in out.getvalue()

    out = io.StringIO()
    assert pyagy_main(["help"], stdout=out, stderr=err) == 0
    assert "--output-format" in out.getvalue()

    out = io.StringIO()
    assert pyagy_main(["--version"], stdout=out, stderr=err) == 0
    assert __version__ in out.getvalue()

    # Transcript fallback reconstruction from transcript_full.jsonl (without pyagy_session.json)
    app_data = tmp_path / "appdata_fb"
    store = AgyTranscriptStore(app_data_dir=app_data, conversation_id="conv-fb", cwd=tmp_path)
    store.append_transcript_step(
        source="USER_EXPLICIT",
        step_type="USER_INPUT",
        content=(
            "<USER_REQUEST>\nhi\n</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\nThe current local time is: 2026-11-20T10:00:00+08:00.\n</ADDITIONAL_METADATA>\n"
            "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Carbon (High). "
            "No need to comment on this change if the user doesn't ask about it. "
            "If reporting what model you are, please use a human readable name instead of the exact string.\n</USER_SETTINGS_CHANGE>"
        ),
    )
    store.append_transcript_step(
        source="MODEL",
        step_type="PLANNER_RESPONSE",
        content="hello!",
        thinking="pondering",
        model="gemini-4-carbon-high",
    )
    restored = AgyTranscriptStore.load_conversation(app_data, "conv-fb")
    assert restored.model == "gemini-4-carbon-high"
    assert restored.last_reported_model_display == "Gemini 4 Carbon (High)"
    assert len(restored.history) == 3

    # CLI json output, piped stdin, and interactive REPL with slash commands
    turn_counter = [0]

    def _cli_responder(_path: "str", _body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        turn_counter[0] += 1
        return 200, _sse_bytes([{"text": f"Reply #{turn_counter[0]}", "thoughtSignature": "c2ln"}]), False

    with _LocalGeminiResponder(_cli_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url)
        cli_appdata = tmp_path / "cli_appdata"

        # 1. --output-format json with --profile alt and piped prompt
        json_out = io.StringIO()
        json_err = io.StringIO()
        rc = pyagy_main(
            [
                "--config",
                str(cfg),
                "--profile",
                "alt",
                "--app-data-dir",
                str(cli_appdata),
                "--output-format",
                "json",
                "-p",
            ],
            stdin=io.StringIO("piped hello\n"),
            stdout=json_out,
            stderr=json_err,
            cwd=tmp_path,
        )
        assert rc == 0, json_err.getvalue()
        parsed_json = json.loads(json_out.getvalue())
        assert parsed_json["status"] == "SUCCESS"
        assert parsed_json["response"] == "Reply #1\n"

        # 2. interactive REPL: /help, /status, /model, /effort, normal prompt, /exit
        repl_in = io.StringIO(
            "/help\n"
            "/status\n"
            "/model gemini-3.8-flash-medium\n"
            "/effort low\n"
            "hello repl\n"
            "/exit\n"
        )
        repl_out = io.StringIO()
        repl_err = io.StringIO()
        rc = pyagy_main(
            [
                "--config",
                str(cfg),
                "--app-data-dir",
                str(cli_appdata),
            ],
            stdin=repl_in,
            stdout=repl_out,
            stderr=repl_err,
            cwd=tmp_path,
        )
        assert rc == 0, repl_err.getvalue()
        rendered = repl_out.getvalue()
        assert "Model set to gemini-3.8-flash-medium" in rendered
        assert "Reasoning effort set to low" in rendered
        assert "Reply #2" in rendered


def test_compaction_thresholds_formatting_and_repl(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")

    # 1. Exact prompt lengths & per-model compaction generationConfig / thresholds
    assert len(AGY_AUTO_COMPACTION_PROMPT) == 3931
    assert len(AGY_AUTO_COMPACTION_PROMPT.encode("utf-8")) == 3937
    assert len(AGY_MANUAL_COMPACTION_PROMPT) == 4051

    carbon = resolve_agy_model("gemini-4-carbon-high")
    assert carbon.compaction_generation_config()["maxOutputTokens"] == 32768
    assert carbon.resolve_auto_compact_threshold() == 512000
    assert carbon.resolve_auto_compact_threshold("50%") == 524288
    assert carbon.resolve_auto_compact_threshold("80%") == 838860
    assert carbon.resolve_auto_compact_threshold("10%") == 104857
    assert carbon.resolve_auto_compact_threshold("12345") == 12345
    assert carbon.resolve_auto_compact_threshold("800K") == 800000
    assert carbon.resolve_auto_compact_threshold("0.5M") == 500000
    assert carbon.resolve_auto_compact_threshold("1.5k") == 1500

    for slug_16k in (
        "gemini-4-argon-high",
        "gemini-4-hydrogen-high",
        "gemini-3.8-flash-medium",
        "gemini-3.7-flash-low",
        "gemini-3.6-flash-low",
        "gemini-3.1-pro-low",
    ):
        spec_16k = resolve_agy_model(slug_16k)
        assert spec_16k.compaction_generation_config()["maxOutputTokens"] == 16384
        assert spec_16k.resolve_auto_compact_threshold() == 512000
        assert spec_16k.resolve_auto_compact_threshold("50%") == 524288

    custom = resolve_agy_model("custom-exp-model")
    assert custom.compaction_generation_config()["maxOutputTokens"] == 32768
    assert custom.resolve_auto_compact_threshold() is None
    assert custom.resolve_auto_compact_threshold("50%") == 500000

    for bad_override in ("0", "0%", "101%", "-5", "abc", "50.5%", "0K", "-2M", "1.2345K"):
        with pytest.raises(ValueError, match="invalid AGY_CLI_AUTO_COMPACT_OVERRIDE"):
            carbon.resolve_auto_compact_threshold(bad_override)

    # 2. Multi-subagent sorting, double-space formatting, and [-10:] slicing
    subs = [
        SpawnedSubagentSummary(
            type_name="self",
            role="Zeta",
            conversation_id="ffff0000-0000-0000-0000-000000000002",
            log_absolute_uri="file:///tmp/z/transcript.jsonl",
            workspace_uris=("file:///tmp/ws",),
        ),
        SpawnedSubagentSummary(
            type_name="research",
            role="Alpha",
            conversation_id="00001111-0000-0000-0000-000000000001",
            log_absolute_uri="file:///tmp/a/transcript.jsonl",
            workspace_uris=("file:///tmp/ws",),
        ),
    ]
    twelve_reqs = [f"req-{i}" for i in range(1, 13)]
    wire_sum = format_wire_context_summary(
        summary_text="<summary>ok</summary>",
        local_iso="2026-11-20T12:00:00+08:00",
        user_requests=twelve_reqs,
        subagents=subs,
        is_subagent=False,
    )
    assert "1. req-3\n" in wire_sum and "10. req-12\n" in wire_sum
    assert "req-1\n" not in wire_sum
    assert "# Subagents (2 total)\n" in wire_sum
    assert "communicate with them.\n\n{\n" in wire_sum
    assert wire_sum.index("00001111-") < wire_sum.index("ffff0000-")
    assert '"typeName":  "research"' in wire_sum
    assert '"running":  false' in wire_sum

    sub_ckpt = format_checkpoint_transcript_text(
        summary_text="<summary>sub</summary>",
        parent_messages=[f"pm-{i}" for i in range(1, 13)],
        is_subagent=True,
    )
    assert (
        "The following were messages from your parent agent in the truncated conversation in chronological order:\n1. pm-3"
        in sub_ckpt
    )

    # 3. Transcript CHECKPOINT fallback without pyagy_session.json
    fb_appdata = tmp_path / "ckpt_fb"
    fb_store = AgyTranscriptStore(app_data_dir=fb_appdata, conversation_id="conv-ckpt", cwd=tmp_path)
    fb_store.append_transcript_step(source="USER_EXPLICIT", step_type="USER_INPUT", content="before compact")
    fb_store.append_transcript_step(
        source="MODEL", step_type="PLANNER_RESPONSE", content="old reply", model="gemini-4-carbon-high"
    )
    fb_store.append_transcript_step(
        source="SYSTEM", step_type="CHECKPOINT", content="# Resuming from a compaction\n\n<summary>saved</summary>"
    )
    fb_store.append_transcript_step(source="USER_EXPLICIT", step_type="USER_INPUT", content="after compact")
    restored_ckpt = AgyTranscriptStore.load_conversation(fb_appdata, "conv-ckpt")
    assert restored_ckpt.user_requests == ("before compact", "after compact")
    assert len(restored_ckpt.history) == 2
    assert restored_ckpt.history[0].text.startswith("<CONTEXT_SUMMARY>")
    assert restored_ckpt.history[1].text == "after compact"

    # 4. Interactive REPL /compact commands (empty history guard, bare /compact, /compact <arg>)
    def _responder(_path: "str", body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        last_txt = json.dumps(body["contents"][-1])
        if "ON-DEMAND COMPACTION" in last_txt:
            return 200, _sse_bytes([{"text": "<summary>REPL summary</summary>"}]), False
        return 200, _sse_bytes([{"text": "REPL normal reply"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        repl_in = io.StringIO(
            "/compact\n"
            "first turn in repl\n"
            "/compact\n"
            "/compact follow up in repl\n"
            "/exit\n"
        )
        repl_out = io.StringIO()
        repl_err = io.StringIO()
        rc = pyagy_main(
            [
                "--config",
                str(cfg),
                "--app-data-dir",
                str(tmp_path / "repl_cmp_appdata"),
            ],
            stdin=repl_in,
            stdout=repl_out,
            stderr=repl_err,
            cwd=tmp_path,
        )
        assert rc == 0, repl_err.getvalue()
        repl_rendered = repl_out.getvalue()
        assert "Nothing to compact yet.\n" in repl_rendered
        assert "Conversation compacted.\n" in repl_rendered
        assert repl_rendered.count("REPL normal reply\n") == 2


@pytest.mark.asyncio
async def test_subagent_idle_fallback_and_parent_report_suppression(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    sub_step = [0]

    def _responder(_path: "str", body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        sys_txt = "".join(
            str(p.get("text", ""))
            for p in (body.get("systemInstruction") or {}).get("parts", [])
        )
        contents_dump = json.dumps(body["contents"])
        if "<subagent_reminder>" in sys_txt:
            if "SilentCheck" in contents_dump:
                return 200, _sse_bytes([{"text": ""}]), False
            sub_step[0] += 1
            if sub_step[0] == 1:
                root_id = sys_txt.split('id: "', 1)[1].split('"', 1)[0]
                return (
                    200,
                    _sse_bytes(
                        [
                            {
                                "functionCall": {
                                    "id": "sm_parent",
                                    "name": "send_message",
                                    "args": {"Recipient": root_id, "Message": "Direct report to root"},
                                },
                                "thoughtSignature": "c2lnX3Nt",
                            }
                        ]
                    ),
                    False,
                )
            return 200, _sse_bytes([{"text": "Local sub note"}]), False
        return 200, _sse_bytes([{"text": "Root ack"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        session = build_agy_session(
            config_path=cfg,
            cwd=tmp_path,
            app_data_dir=tmp_path / "sub_idle_appdata",
        )
        try:
            await session.root_node.start()
            # 1. Silent subagent without send_message -> emits empty-output idle fallback
            inv1 = await session.controller.invoke_subagent(
                caller_conversation_id=session.root_node.conversation_id,
                type_name="research",
                role="SilentSub",
                prompt="SilentCheck",
            )
            cid1 = json.loads(inv1[inv1.index("{") : inv1.rindex("}") + 1])["conversationId"]
            await session.controller.get_node(cid1).wait_until_settled(timeout_seconds=5.0)
            await session.root_node.wait_until_settled(timeout_seconds=5.0)

            # 2. Subagent calling send_message(Recipient=root) -> delivers message, suppresses idle notice
            inv2 = await session.controller.invoke_subagent(
                caller_conversation_id=session.root_node.conversation_id,
                type_name="self",
                role="ReportingSub",
                prompt="ReportViaSendMessage",
            )
            cid2 = json.loads(inv2[inv2.index("{") : inv2.rindex("}") + 1])["conversationId"]
            await session.controller.get_node(cid2).wait_until_settled(timeout_seconds=5.0)
            await session.root_node.wait_until_settled(timeout_seconds=5.0)

            root_texts = [
                it.text for it in session.root_node.agent.history if hasattr(it, "text")
            ]
            assert any(
                f"Subagent {cid1} went idle without reporting anything back." in txt
                for txt in root_texts
            )
            assert any("Direct report to root" in txt for txt in root_texts)
            assert not any(f"Subagent {cid2} has gone idle." in txt for txt in root_texts)
        finally:
            await session.close()


@pytest.mark.asyncio
async def test_tool_output_truncation_and_step_persistence(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")

    # 1. UTF-8 multibyte boundary safety and byte cap in truncate_agy_tool_output
    step_out = tmp_path / "steps" / "7" / "output.txt"
    chinese_payload = "前缀\n" + ("中文测试" * 2000) + "\n后缀"
    truncated = truncate_agy_tool_output(chinese_payload, output_path=step_out)
    assert len(truncated.encode("utf-8")) <= AGY_TOOL_OUTPUT_MAX_BYTES
    assert f"file://{step_out}" in truncated
    assert "<truncated " in truncated and " bytes from the middle of the output>" in truncated
    assert step_out.read_text(encoding="utf-8") == chinese_payload

    def _responder(_path: "str", _body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        return 200, _sse_bytes([{"text": "Ack.", "thoughtSignature": "c2ln"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        app_data = tmp_path / "trunc_appdata"
        ws = tmp_path / "ws"
        ws.mkdir()
        session = build_agy_session(config_path=cfg, cwd=ws, app_data_dir=app_data)
        try:
            await session.root_node.start()
            reg = session.root_node.tool_registry
            conv_id = session.root_node.conversation_id
            store = session.root_node.transcript_store

            # 2. Small sync run_command (<10 KiB) persists steps/<idx>/output.txt without truncating
            r_small = await reg.execute(
                ToolCall(
                    call_id="cmd_small",
                    name="run_command",
                    arguments={
                        "CommandLine": "echo hello_small",
                        "WaitMsBeforeAsync": 5000,
                        "toolSummary": "small echo",
                    },
                ),
                _make_tool_context(ws, conv_id, "cmd_small"),
            )
            assert not r_small.is_error
            assert "<truncated " not in str(r_small.output)
            assert store.step_output_path(0).is_file()
            assert "hello_small" in store.step_output_path(0).read_text(encoding="utf-8")

            # 3. Large sync run_command (>10 KiB) truncates at <=10 KiB and writes full output.txt
            r_big_sync = await reg.execute(
                ToolCall(
                    call_id="cmd_big_sync",
                    name="run_command",
                    arguments={
                        "CommandLine": "python3 -c 'print(\"S\" * 18000)'",
                        "WaitMsBeforeAsync": 5000,
                        "toolSummary": "big sync",
                    },
                ),
                _make_tool_context(ws, conv_id, "cmd_big_sync"),
            )
            sync_txt = str(r_big_sync.output)
            assert len(sync_txt.encode("utf-8")) <= AGY_TOOL_OUTPUT_MAX_BYTES
            assert f"file://{store.step_output_path(1)}" in sync_txt
            assert len(store.step_output_path(1).read_bytes()) > 18000

            # 4. Large async background run_command (>10 KiB) truncates <SYSTEM_MESSAGE> body
            finished = asyncio.Event()
            session.root_node.add_event_listener(
                lambda ev: finished.set() if ev.kind == "turn_completed" else None
            )
            r_big_bg = await reg.execute(
                ToolCall(
                    call_id="cmd_big_bg",
                    name="run_command",
                    arguments={
                        "CommandLine": "sleep 0.7 && python3 -c 'print(\"B\" * 25000)'",
                        "WaitMsBeforeAsync": 500,
                        "toolSummary": "big bg",
                    },
                ),
                _make_tool_context(ws, conv_id, "cmd_big_bg"),
            )
            assert "Tool is running as a background task" in str(r_big_bg.output)
            await asyncio.wait_for(finished.wait(), timeout=8.0)

            sys_msgs = [
                it.text
                for it in session.root_node.agent.history
                if isinstance(it, UserMessage) and "finished with result:" in it.text
            ]
            assert len(sys_msgs) == 1
            assert len(sys_msgs[0].encode("utf-8")) < 11200
            assert f"file://{store.step_output_path(2)}" in sys_msgs[0]
            assert "<truncated " in sys_msgs[0]
            assert len(store.step_output_path(2).read_bytes()) > 25000
            assert len((store.tasks_dir / "task-2.log").read_bytes()) >= 25000

            # 5. read_file keeps its own 46,080-byte limit (not truncated at 10 KiB)
            twenty_kb = ws / "twenty_kb.txt"
            twenty_kb.write_text(("0123456789abcdef" * 4 + "\n") * 300, encoding="utf-8")
            r_read = await reg.execute(
                ToolCall(
                    call_id="read_20k",
                    name="read_file",
                    arguments={"Path": str(twenty_kb)},
                ),
                _make_tool_context(ws, conv_id, "read_20k"),
            )
            assert not r_read.is_error
            assert len(str(r_read.output).encode("utf-8")) > 19000
            assert "The tool's output was truncated" not in str(r_read.output)
        finally:
            await session.close()


@pytest.mark.asyncio
async def test_legacy_anchor_resume_and_compaction_overflow_recovery(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")

    # Verify cached_tokens accounting matches official agy
    norm_cached = normalize_agy_usage(
        {
            "input_tokens": 520000,
            "input_tokens_details": {"cached_tokens": 400000},
            "output_tokens": 21000,
            "output_tokens_details": {"reasoning_tokens": 20000},
            "total_tokens": 541000,
        }
    )
    assert norm_cached == {
        "input_tokens": 120000,
        "output_tokens": 21000,
        "thinking_tokens": 20000,
        "cache_read_tokens": 400000,
        "total_tokens": 141000,
    }

    overflow_err = json.dumps(
        {
            "error": {
                "code": 400,
                "message": (
                    "The input token count exceeds the maximum number of tokens allowed "
                    "(1048576); input token count: 1113435."
                ),
                "status": "INVALID_ARGUMENT",
            }
        }
    ).encode("utf-8")

    compaction_attempts = [0]

    def _responder(_path: "str", body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        dumped = json.dumps(body["contents"], ensure_ascii=False)
        if "Wrap your response in <summary></summary> tags." in dumped:
            compaction_attempts[0] += 1
            # First compaction attempt has the legacy 300 KB <SYSTEM_MESSAGE> -> return Gemini 400!
            if "X" * 50000 in dumped:
                return 400, overflow_err, False
            # Second compaction attempt has truncated the oversized <SYSTEM_MESSAGE> -> succeeds!
            return 200, _sse_bytes([{"text": "<summary>Recovered Carbon summary</summary>"}]), False

        # Normal turn: return high promptTokenCount (432,476) on turn 1
        if "seed turn" in dumped and "<CONTEXT_SUMMARY>" not in dumped:
            ev = {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Seed reply"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 432400,
                    "candidatesTokenCount": 76,
                    "totalTokenCount": 432476,
                },
            }
            return 200, ("data: " + json.dumps(ev) + "\n\n").encode("utf-8"), False

        return 200, _sse_bytes([{"text": "Post-recovery reply"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        app_data = tmp_path / "carbon_appdata"
        codex_home = tmp_path / "codex_home"
        monkeypatch.setenv("CODEX_HOME", str(codex_home))

        # Step 1: Run initial session with rollout recording enabled (simulating pycodex-ws Carbon)
        s1 = build_agy_session(
            config_path=cfg,
            cwd=tmp_path,
            app_data_dir=app_data,
            enable_rollout_recording=True,
        )
        try:
            await s1.root_node.run_user_prompt("seed turn")
            conv_id = s1.root_node.conversation_id
            rollout_path = s1.root_node.agent.recorded_session_file_path
            assert rollout_path is not None and rollout_path.is_file()
            assert s1.root_node.agent.anchor_tokens == 432476

            # Inject a legacy un-truncated 300 KB <SYSTEM_MESSAGE> AFTER the anchor (like task-874)
            s1.root_node.deliver_system_message(
                'Task id "legacy/task-874" finished with result:\n' + ("X" * 300000),
                sender="legacy/task-874",
                wake_if_idle=False,
            )
            # Commit pending message into rollout & pyagy_session.json, then strip anchor_history_len
            # to simulate legacy pyagy_session.json written before this fix.
            s1.root_node.agent.receive_messages(
                (s1.root_node.runtime._pending[0].messages[0],)
                if getattr(s1.root_node.runtime, "_pending", ())
                else ()
            )
            from pyagy.context import make_system_user_message

            legacy_big_msg = make_system_user_message(
                content='Task id "legacy/task-874" finished with result:\n' + ("X" * 300000),
                sender="legacy/task-874",
            )
            s1.root_node.agent._append_history([legacy_big_msg])
            s1.root_node.save_session_state()
            state_path = s1.root_node.transcript_store.session_state_path
            raw_state = json.loads(state_path.read_text(encoding="utf-8"))
            assert raw_state["anchor_history_len"] < len(raw_state["history"])
            del raw_state["anchor_history_len"]
            state_path.write_text(json.dumps(raw_state, ensure_ascii=False), encoding="utf-8")
        finally:
            await s1.close()

        # Step 2: Resume via runtime.resume(rollout_path) (exact pycodex-ws reboot path!)
        s2 = build_agy_session(
            config_path=cfg,
            cwd=tmp_path,
            app_data_dir=app_data,
            enable_rollout_recording=True,
        )
        try:
            await s2.root_node.start()
            s2.root_node.runtime.resume(rollout_path)
            assert s2.root_node.agent.anchor_tokens == 432476
            # Legacy 300 KB <SYSTEM_MESSAGE> MUST sit after anchor_history_len, pushing estimate > 512,000!
            assert s2.root_node.agent.anchor_history_len < len(s2.root_node.agent.history)
            assert (
                s2.root_node.agent.anchor_tokens + s2.root_node.agent._estimate_delta_tokens()
                >= 512000
            )

            summary = await s2.root_node.run_user_prompt("continue")
            assert summary.final_response == "Post-recovery reply"
            # Compaction hit Gemini 400 once, truncated the 300 KB <SYSTEM_MESSAGE>, and succeeded on attempt 2!
            assert compaction_attempts[0] == 2
        finally:
            await s2.close()


@pytest.mark.asyncio
async def test_sample_overflow_fallback_and_tool_pruning_compaction(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")

    overflow_err = json.dumps(
        {
            "error": {
                "code": 400,
                "message": (
                    "The input token count exceeds the maximum number of tokens allowed "
                    "(1048576); input token count: 1090000."
                ),
            }
        }
    ).encode("utf-8")

    big_file_1 = tmp_path / "f1.txt"
    big_file_2 = tmp_path / "f2.txt"
    big_file_1.write_text("OLD_READ_CONTENT_" * 400, encoding="utf-8")
    big_file_2.write_text("NEW_READ_CONTENT_" * 400, encoding="utf-8")

    step = [0]

    def _responder(_path: "str", body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        dumped = json.dumps(body["contents"], ensure_ascii=False)
        if "Wrap your response in <summary></summary> tags." in dumped:
            # Force pruning of the oldest read_file tool result before compaction fits!
            if "OLD_READ_CONTENT_" in dumped:
                return 400, overflow_err, False
            assert "NEW_READ_CONTENT_" in dumped
            return 200, _sse_bytes([{"text": "<summary>Pruned oldest tool and compacted</summary>"}]), False

        step[0] += 1
        if step[0] == 1:
            return (
                200,
                _sse_bytes(
                    [
                        {
                            "functionCall": {
                                "id": "rf1",
                                "name": "read_file",
                                "args": {"Path": str(big_file_1)},
                            },
                            "thoughtSignature": "c2lnMQ==",
                        },
                        {
                            "functionCall": {
                                "id": "rf2",
                                "name": "read_file",
                                "args": {"Path": str(big_file_2)},
                            },
                        },
                    ]
                ),
                False,
            )
        if step[0] == 2:
            # Simulate unexpected context overflow during normal _sample (e.g. unestimated tokens)
            return 400, overflow_err, False
        return 200, _sse_bytes([{"text": "Recovered from sample overflow"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        session = build_agy_session(
            config_path=cfg,
            cwd=tmp_path,
            app_data_dir=tmp_path / "overflow_appdata",
        )
        try:
            res = await session.root_node.run_user_prompt("read both files")
            assert res.final_response == "Recovered from sample overflow"
            text_items = [
                it.text for it in session.root_node.agent.history if hasattr(it, "text")
            ]
            assert "<CONTEXT_SUMMARY>" in str(text_items[0])
            assert text_items[-1] == "Recovered from sample overflow"
        finally:
            await session.close()


@pytest.mark.asyncio
async def test_windows_no_pty_import_pipe_execution_and_taskkill(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    import os
    import sys
    from pyagy import task_manager
    from pyagy import tools as agy_tools

    # 1. Verify fresh Python interpreter with `pty` and `termios` blocked imports pyagy cleanly.
    check_code = (
        "import sys; sys.modules['pty'] = None; sys.modules['termios'] = None; "
        "import pyagy.cli, pyagy.task_manager, pyagy.tools; "
        "assert pyagy.task_manager.pty is None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    # 2. Verify Windows case-insensitive env deduplication & UTF-8 / non-interactive env defaults.
    win_env = task_manager.build_agy_command_env(
        base_env={
            "Path": r"C:\Windows\System32",
            "git_pager": "less -R",
            "Term": "xterm-256color",
            "pythonutf8": "0",
        },
        conversation_id="conv-win-1",
        is_windows=True,
    )
    assert "git_pager" not in win_env
    assert win_env["GIT_PAGER"] == "cat"
    assert win_env["PAGER"] == "cat"
    assert win_env["JJ_PAGER"] == "cat"
    assert win_env["GIT_EDITOR"] == "false"
    assert win_env["HGEDITOR"] == "false"
    assert win_env["JJ_EDITOR"] == "false"
    assert win_env["GIT_TERMINAL_PROMPT"] == "0"
    assert "Term" not in win_env and win_env["TERM"] == "dumb"
    assert win_env["ANTIGRAVITY_AGENT"] == "1"
    assert win_env["ANTIGRAVITY_CONVERSATION_ID"] == "conv-win-1"
    # Existing `pythonutf8` is preserved case-insensitively on Windows; unset gets PYTHONUTF8=1.
    assert win_env["pythonutf8"] == "0" and "PYTHONUTF8" not in win_env
    win_env_default_utf8 = task_manager.build_agy_command_env(
        base_env={"SystemRoot": r"C:\Windows"},
        is_windows=True,
    )
    assert win_env_default_utf8["PYTHONUTF8"] == "1"

    # 3. Verify Windows shell resolution (including PowerShell UTF-8 OutputEncoding) & tool declaration.
    class _WinOS:
        name = "nt"

        def __getattr__(self, attr: "str") -> "object":
            return getattr(os, attr)

    win_os = _WinOS()
    ps_exe = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    cmd_exe = r"C:\Windows\System32\cmd.exe"
    git_bash = r"C:\Program Files\Git\bin\bash.exe"

    with monkeypatch.context() as mp:
        mp.setattr(task_manager, "os", win_os)
        mp.setattr(agy_tools, "os", win_os)
        mp.delenv("SHELL", raising=False)
        mp.setenv("COMSPEC", cmd_exe)

        mp.setattr(
            task_manager.shutil,
            "which",
            lambda name: ps_exe if name == "powershell.exe" else None,
        )
        label, argv = task_manager.resolve_agy_shell_command("Get-ChildItem")
        assert label == "powershell"
        assert argv == [
            ps_exe,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            f"{task_manager._POWERSHELL_UTF8_PRELUDE}Get-ChildItem",
        ]
        _, decls_ps = agy_tools.load_official_declarations()
        assert "Operating System: windows. Shell: powershell." in str(
            decls_ps["run_command"]["description"]
        )

        mp.setattr(task_manager.shutil, "which", lambda _name: None)
        label_cmd, argv_cmd = task_manager.resolve_agy_shell_command("ver")
        assert label_cmd == "cmd"
        assert argv_cmd == [cmd_exe, "/C", "ver"]
        _, decls_cmd = agy_tools.load_official_declarations()
        assert "Operating System: windows. Shell: cmd." in str(
            decls_cmd["run_command"]["description"]
        )

        mp.setenv("SHELL", "/nonexistent/msys/bash")
        mp.setattr(
            task_manager.shutil,
            "which",
            lambda name: git_bash if name == "bash" else None,
        )
        label_bash, argv_bash = task_manager.resolve_agy_shell_command("ls -la")
        assert label_bash == "bash"
        assert argv_bash == [git_bash, "-c", "ls -la"]

    # 4. Verify pipe execution (pty=None), Windows creationflags, closed-stdin error, and taskkill.
    monkeypatch.setattr(task_manager, "pty", None)
    mgr = task_manager.AgyTaskManager(
        conversation_id="win-conv",
        tasks_dir=tmp_path / "tasks",
        api_model_getter=lambda: "gemini-4-carbon",
        notify_callback=lambda *_a, **_kw: True,
    )
    try:
        completed, out = await mgr.run_command(
            command_line='read line && echo "PIPE:$line" && sleep 10',
            tool_summary="pipe test",
            wait_ms=500,
            is_daemon=False,
            cwd=tmp_path,
            step_index=1,
        )
        assert completed is False
        tid = "win-conv/task-1"
        snap = mgr.background_work_snapshot()
        assert len(snap) == 1 and snap[0]["tty"] is False
        mgr.send_input(tid, "ok_win\n")
        await asyncio.sleep(0.25)
        assert "PIPE:ok_win" in mgr.status(tid)

        # Verify Windows Popen creationflags include CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        captured_popen_kwargs: "typing.Dict[str, object]" = {}
        real_popen = subprocess.Popen

        def _spy_popen(argv_in: "typing.Sequence[str]", **kw: "object") -> "subprocess.Popen[bytes]":
            captured_popen_kwargs.update(kw)
            clean_kw = dict(kw)
            clean_kw.pop("creationflags", None)
            clean_kw["start_new_session"] = True
            return real_popen(["bash", "-c", "echo win_spawn_ok"], **clean_kw)  # type: ignore[arg-type]

        with monkeypatch.context() as mp:
            mp.setattr(task_manager, "os", win_os)
            mp.setattr(task_manager.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, raising=False)
            mp.setattr(task_manager.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
            mp.setattr(task_manager.subprocess, "Popen", _spy_popen)
            sync_done, sync_out = await mgr.run_command(
                command_line="Write-Output win_spawn_ok",
                tool_summary="win flags check",
                wait_ms=2000,
                is_daemon=False,
                cwd=tmp_path,
                step_index=2,
            )
            assert sync_done is True and "win_spawn_ok" in sync_out
            assert captured_popen_kwargs["creationflags"] == (0x200 | 0x08000000)

        taskkill_calls: "typing.List[typing.Tuple[typing.List[str], typing.Dict[str, object]]]" = []
        handle = mgr._tasks[tid].command_handle
        assert handle is not None

        def _fake_taskkill(cmd: "typing.List[str]", **kwargs: "object") -> "None":
            taskkill_calls.append((list(cmd), dict(kwargs)))
            handle.proc.kill()

        with monkeypatch.context() as mp:
            mp.setattr(task_manager, "os", win_os)
            mp.setattr(task_manager.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
            mp.setattr(task_manager.subprocess, "run", _fake_taskkill)
            mgr.kill(tid)

        assert len(taskkill_calls) == 1
        assert taskkill_calls[0][0] == ["taskkill", "/F", "/T", "/PID", str(handle.proc.pid)]
        assert taskkill_calls[0][1].get("creationflags") == 0x08000000
        assert taskkill_calls[0][1].get("timeout") == 5.0

        # Verify closed-stdin child raises clean ValueError instead of raw OSError/EINVAL on Windows/POSIX
        closed_sync, _ = await mgr.run_command(
            command_line=f'exec "{sys.executable}" -c "import os, time; os.close(0); time.sleep(5)"',
            tool_summary="closed stdin test",
            wait_ms=600,
            is_daemon=False,
            cwd=tmp_path,
            step_index=3,
        )
        assert closed_sync is False
        with pytest.raises(ValueError, match="stdin"):
            mgr.send_input("win-conv/task-3", "late_input\n")
        mgr.kill("win-conv/task-3")
    finally:
        await mgr.close()


@pytest.mark.asyncio
async def test_run_command_non_interactive_pager_and_orphan_grandchild_drain(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    import os
    import signal
    import sys
    import time

    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    # Simulate hostile interactive pager/editor environment in parent process
    hang_cmd = f"{sys.executable} -c 'import time; time.sleep(60)'"
    monkeypatch.setenv("PAGER", hang_cmd)
    monkeypatch.setenv("GIT_PAGER", hang_cmd)
    monkeypatch.setenv("JJ_PAGER", hang_cmd)
    monkeypatch.setenv("GIT_EDITOR", hang_cmd)
    monkeypatch.setenv("TERM", "xterm-256color")

    def _responder(_path: "str", _body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        return 200, _sse_bytes([{"text": "Woken after orphan.", "thoughtSignature": "c2ln"}]), False

    spawned_pids: "typing.List[int]" = []
    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        repo = tmp_path / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "core.pager", hang_cmd], check=True)
        (repo / "f.txt").write_text("line1\nline2\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "initial"], check=True, capture_output=True)
        (repo / "f.txt").write_text("line1\nline2_modified\n", encoding="utf-8")

        session = build_agy_session(config_path=cfg, cwd=repo, app_data_dir=tmp_path / "appdata")
        try:
            await session.root_node.start()
            reg = session.root_node.tool_registry
            conv_id = session.root_node.conversation_id

            # 1. Even inside a real POSIX PTY (isatty=True), GIT_PAGER=cat / PAGER=cat overrides
            # prevent git log / git diff from hanging in an interactive pager!
            t0 = time.monotonic()
            r_git = await reg.execute(
                ToolCall(
                    call_id="c_git",
                    name="run_command",
                    arguments={
                        "CommandLine": (
                            f'"{sys.executable}" -c "import os, sys; '
                            "assert sys.stdout.isatty(); "
                            "assert os.environ['GIT_PAGER'] == 'cat' and os.environ['TERM'] == 'dumb'\" "
                            "&& git log -n 1 && git diff"
                        ),
                        "WaitMsBeforeAsync": 5000,
                        "toolSummary": "git diff check",
                    },
                ),
                _make_tool_context(repo, conv_id, "c_git"),
            )
            assert not r_git.is_error
            assert (time.monotonic() - t0) < 3.0
            assert "line2_modified" in str(r_git.output)

            # 2. Sync command that spawns an orphan grandchild inheriting PTY slave FD completes in <2.5s!
            pid_file_1 = tmp_path / "orphan1.pid"
            orphan_sync_script = (
                "import subprocess, sys; "
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                f"open({str(pid_file_1)!r}, 'w').write(str(p.pid)); "
                "print('SYNC_ORPHAN_PARENT_DONE', flush=True)"
            )
            t1 = time.monotonic()
            r_sync_orphan = await reg.execute(
                ToolCall(
                    call_id="c_orphan_sync",
                    name="run_command",
                    arguments={
                        "CommandLine": f'"{sys.executable}" -c "{orphan_sync_script}"',
                        "WaitMsBeforeAsync": 5000,
                        "toolSummary": "sync orphan test",
                    },
                ),
                _make_tool_context(repo, conv_id, "c_orphan_sync"),
            )
            elapsed_sync = time.monotonic() - t1
            if pid_file_1.is_file():
                spawned_pids.append(int(pid_file_1.read_text(encoding="utf-8").strip()))
            assert not r_sync_orphan.is_error
            assert elapsed_sync < 2.5
            assert "Command exited with code 0." in str(r_sync_orphan.output)
            assert "SYNC_ORPHAN_PARENT_DONE" in str(r_sync_orphan.output)

            # 3. Background command that exits after 0.7s while leaving an orphan grandchild STILL wakes agent!
            pid_file_2 = tmp_path / "orphan2.pid"
            orphan_bg_script = (
                "import subprocess, sys, time; "
                "time.sleep(0.7); "
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                f"open({str(pid_file_2)!r}, 'w').write(str(p.pid)); "
                "print('BG_ORPHAN_PARENT_DONE', flush=True)"
            )
            woken_done = asyncio.Event()
            session.root_node.add_event_listener(
                lambda ev: woken_done.set() if ev.kind == "turn_completed" else None
            )
            r_bg_orphan = await reg.execute(
                ToolCall(
                    call_id="c_orphan_bg",
                    name="run_command",
                    arguments={
                        "CommandLine": f'"{sys.executable}" -c "{orphan_bg_script}"',
                        "WaitMsBeforeAsync": 500,
                        "toolSummary": "bg orphan test",
                    },
                ),
                _make_tool_context(repo, conv_id, "c_orphan_bg"),
            )
            assert "Tool is running as a background task" in str(r_bg_orphan.output)
            await asyncio.wait_for(woken_done.wait(), timeout=4.0)
            if pid_file_2.is_file():
                spawned_pids.append(int(pid_file_2.read_text(encoding="utf-8").strip()))
            assert any(
                "BG_ORPHAN_PARENT_DONE" in msg.text
                for msg in session.root_node.agent.history
                if isinstance(msg, UserMessage)
            )

            # 4. Windows pipe mode (pty=None): orphan grandchild inheriting stdout/stderr pipe also drains in <2.5s!
            from pyagy import task_manager as tm_mod

            pid_file_3 = tmp_path / "orphan3.pid"
            orphan_pipe_script = (
                "import subprocess, sys; "
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                f"open({str(pid_file_3)!r}, 'w').write(str(p.pid)); "
                "print('PIPE_ORPHAN_PARENT_DONE', flush=True)"
            )
            with monkeypatch.context() as mp_pipe:
                mp_pipe.setattr(tm_mod, "pty", None)
                t_pipe = time.monotonic()
                r_pipe_orphan = await reg.execute(
                    ToolCall(
                        call_id="c_orphan_pipe",
                        name="run_command",
                        arguments={
                            "CommandLine": f'"{sys.executable}" -c "{orphan_pipe_script}"',
                            "WaitMsBeforeAsync": 5000,
                            "toolSummary": "pipe orphan test",
                        },
                    ),
                    _make_tool_context(repo, conv_id, "c_orphan_pipe"),
                )
                elapsed_pipe = time.monotonic() - t_pipe
            if pid_file_3.is_file():
                spawned_pids.append(int(pid_file_3.read_text(encoding="utf-8").strip()))
            assert not r_pipe_orphan.is_error
            assert elapsed_pipe < 2.5
            assert "PIPE_ORPHAN_PARENT_DONE" in str(r_pipe_orphan.output)
        finally:
            await session.close()
            for pid in spawned_pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


@pytest.mark.asyncio
async def test_subagent_turn_failure_and_background_settlement_wake_parent(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    sub_err_step = [0]

    def _responder(_path: "str", body: "typing.Dict[str, object]") -> "typing.Tuple[int, bytes, bool]":
        sys_txt = "".join(
            str(p.get("text", ""))
            for p in (body.get("systemInstruction") or {}).get("parts", [])
        )
        dumped = json.dumps(body["contents"])
        if "<subagent_reminder>" in sys_txt:
            if "FailAfterProgress" in dumped:
                sub_err_step[0] += 1
                if sub_err_step[0] == 1:
                    root_id = sys_txt.split('id: "', 1)[1].split('"', 1)[0]
                    return (
                        200,
                        _sse_bytes(
                            [
                                {
                                    "functionCall": {
                                        "id": "sm_prog",
                                        "name": "send_message",
                                        "args": {
                                            "Recipient": root_id,
                                            "Message": "Progress step 1; step 2 next",
                                        },
                                    },
                                    "thoughtSignature": "c2lnX3Byb2c=",
                                }
                            ]
                        ),
                        False,
                    )
                return 400, b'{"error":{"code":400,"message":"simulated fatal subagent API error"}}', False
            if "TimerSettleSub" in dumped:
                if "functionResponse" not in dumped:
                    return (
                        200,
                        _sse_bytes(
                            [
                                {
                                    "functionCall": {
                                        "id": "sc_sub",
                                        "name": "schedule",
                                        "args": {
                                            "DurationSeconds": 120,
                                            "TimerCondition": "any",
                                            "Prompt": "sub timer",
                                        },
                                    },
                                    "thoughtSignature": "c2lnX3Nj",
                                }
                            ]
                        ),
                        False,
                    )
                return 200, _sse_bytes([{"text": "Subagent waiting on timer"}]), False
        return 200, _sse_bytes([{"text": "Root handled subagent event"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        session = build_agy_session(
            config_path=cfg,
            cwd=tmp_path,
            app_data_dir=tmp_path / "sub_fail_appdata",
        )
        try:
            await session.root_node.start()
            env = session.root_node.tool_registry.runtime_environment

            # Case 1: Subagent sends progress message (_reported_to_parent=True) then crashes with TurnFailedEvent.
            # Parent MUST still be notified of the failure and not left waiting forever!
            inv_err = await session.controller.invoke_subagent(
                caller_conversation_id=session.root_node.conversation_id,
                type_name="self",
                role="CrashWorker",
                prompt="FailAfterProgress",
            )
            cid_err = json.loads(inv_err[inv_err.index("{") : inv_err.rindex("}") + 1])["conversationId"]
            sub_err_node = session.controller.get_node(cid_err)
            await sub_err_node.wait_until_settled(timeout_seconds=5.0)
            await session.root_node.wait_until_settled(timeout_seconds=5.0)
            assert sub_err_node.state == "idle"
            assert env.background_work_count(True) == 0
            root_msgs = [
                it.text for it in session.root_node.agent.history if isinstance(it, UserMessage)
            ]
            assert any("Progress step 1; step 2 next" in m for m in root_msgs)
            assert any(
                f"Subagent {cid_err} has gone idle." in m
                and "simulated fatal subagent API error" in m
                for m in root_msgs
            )

            # Case 2: Subagent finishes turn while holding a TimerCondition="any" timer, then timer is
            # cancelled without waking subagent (simulating Web mode where wait_until_settled isn't polling).
            inv_tmr = await session.controller.invoke_subagent(
                caller_conversation_id=session.root_node.conversation_id,
                type_name="self",
                role="TimerWorker",
                prompt="TimerSettleSub",
            )
            cid_tmr = json.loads(inv_tmr[inv_tmr.index("{") : inv_tmr.rindex("}") + 1])["conversationId"]
            sub_tmr_node = session.controller.get_node(cid_tmr)
            for _ in range(50):
                if not sub_tmr_node.runtime.is_busy and sub_tmr_node.task_manager.has_active_non_daemon_tasks():
                    break
                await asyncio.sleep(0.05)
            assert sub_tmr_node.state == "running"
            assert env.background_work_count(True) == 1

            # Deliver non-waking message to cancel TimerCondition="any" without calling sub_tmr_node.wait_until_settled!
            sub_tmr_node.deliver_system_message("cancel timer", sender="peer", wake_if_idle=False)
            assert sub_tmr_node.state == "idle"
            assert env.background_work_count(True) == 0
            await session.root_node.wait_until_settled(timeout_seconds=5.0)
            root_msgs_after = [
                it.text for it in session.root_node.agent.history if isinstance(it, UserMessage)
            ]
            assert any(
                f"Subagent {cid_tmr} has gone idle." in m and "Subagent waiting on timer" in m
                for m in root_msgs_after
            )
        finally:
            await session.close()


@pytest.mark.asyncio
async def test_gemini_request_gzip_compression_and_fallback(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    from responses_server import transport as rs_transport

    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    monkeypatch.delenv("PYCODEX_DISABLE_REQUEST_GZIP", raising=False)

    def _ok_responder(
        _path: "str", _body: "typing.Dict[str, object]"
    ) -> "typing.Tuple[int, bytes, bool]":
        return 200, gzip.compress(_sse_bytes([{"text": "Compressed OK."}])), True

    # 1. Default behavior: both main turn and search_web compress outbound body with Content-Encoding: gzip.
    with _LocalGeminiResponder(_ok_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url)
        session = build_agy_session(
            config_path=cfg,
            cwd=tmp_path,
            app_data_dir=tmp_path / "gzip_ok_appdata",
        )
        try:
            res = await session.root_node.run_user_prompt("hello compressed")
            assert res.final_response == "Compressed OK."
            sw = await session.root_node.tool_registry.execute(
                ToolCall(call_id="sw_gz", name="search_web", arguments={"query": "gzip test"}),
                _make_tool_context(tmp_path, session.root_node.conversation_id, "sw_gz"),
            )
            assert not sw.is_error and "Compressed OK." in str(sw.output)
            assert srv.request_encodings == ["gzip", "gzip"]
        finally:
            await session.close()

    # 2. Proxy rejecting Content-Encoding: gzip (400 Invalid JSON / 415) falls back and caches endpoint.
    with _LocalGeminiResponder(_ok_responder, reject_gzip_status=415) as srv415:
        base_v1 = f"{srv415.base_url}/v1beta"
        rs_transport._GZIP_UNSUPPORTED_BASE_URLS.discard(base_v1)
        cfg415 = _write_codex_gemini_config(tmp_path / "p415", srv415.base_url) if (tmp_path / "p415").mkdir() is None else tmp_path / "p415" / "config.toml"
        session415 = build_agy_session(
            config_path=cfg415,
            cwd=tmp_path,
            app_data_dir=tmp_path / "gzip_415_appdata",
        )
        try:
            r1 = await session415.root_node.run_user_prompt("turn 1")
            assert r1.final_response == "Compressed OK."
            r2 = await session415.root_node.run_user_prompt("turn 2")
            assert r2.final_response == "Compressed OK."
            sw2 = await session415.root_node.tool_registry.execute(
                ToolCall(call_id="sw_415", name="search_web", arguments={"query": "cached plain"}),
                _make_tool_context(tmp_path, session415.root_node.conversation_id, "sw_415"),
            )
            assert not sw2.is_error and "Compressed OK." in str(sw2.output)
            # First request tried gzip -> got 415 -> retried uncompressed (""); subsequent turns & search_web went straight to ""!
            assert srv415.request_encodings == ["gzip", "", "", ""]
        finally:
            await session415.close()
            rs_transport._GZIP_UNSUPPORTED_BASE_URLS.discard(base_v1)

    # 3. PYCODEX_DISABLE_REQUEST_GZIP=1 disables request compression explicitly.
    monkeypatch.setenv("PYCODEX_DISABLE_REQUEST_GZIP", "1")
    with _LocalGeminiResponder(_ok_responder) as srv_off:
        d_off = tmp_path / "poff"
        d_off.mkdir()
        cfg_off = _write_codex_gemini_config(d_off, srv_off.base_url)
        session_off = build_agy_session(
            config_path=cfg_off,
            cwd=tmp_path,
            app_data_dir=tmp_path / "gzip_off_appdata",
        )
        try:
            r_off = await session_off.root_node.run_user_prompt("plain turn")
            assert r_off.final_response == "Compressed OK."
            assert srv_off.request_encodings == [""]
        finally:
            await session_off.close()


@pytest.mark.asyncio
async def test_claude_opus_models_wire_and_background_task(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    from pyagy.gemini_wire import SKIP_THOUGHT_SIGNATURE_VALIDATOR, build_agy_gemini_request
    from pyagy.models import OFFICIAL_CLAUDE_MODELS
    from pyagy.task_manager import format_background_task_started

    # 1. Model & alias resolution + 128K output + 1M window (500K default auto-compact)
    assert len(OFFICIAL_MODELS) == 25
    assert len(OFFICIAL_CLAUDE_MODELS) == 6
    for slug, expected_display in OFFICIAL_CLAUDE_MODELS:
        spec = resolve_agy_model(slug)
        assert spec.api_model == slug
        assert spec.display_name == expected_display
        assert spec.max_output_tokens == 128000
        assert spec.auto_compact_threshold == 500000
        assert spec.resolve_auto_compact_threshold("80%") == 800000
        gen_cfg = spec.generation_config()
        assert gen_cfg["maxOutputTokens"] == 128000
        assert "thinkingBudget" not in gen_cfg["thinkingConfig"]
        assert gen_cfg["thinkingConfig"]["includeThoughts"] is True
        assert gen_cfg["thinkingConfig"]["thinkingLevel"] in ("HIGH", "MEDIUM", "LOW")

    assert resolve_agy_model("opus").api_model == "claude-opus-5-5-high"
    assert resolve_agy_model("opus", config_effort="low").api_model == "claude-opus-5-5-low"
    assert resolve_agy_model("claude-opus-5.5-medium").api_model == "claude-opus-5-5-medium"
    assert resolve_agy_model("claude-opus-5-5", explicit_effort="xhigh").api_model == "claude-opus-5-5-high"
    assert resolve_agy_model("claude-opus-5-5-max").api_model == "claude-opus-5-5-high"
    assert resolve_subagent_model("inherit", "claude-opus-5-5-high") == "claude-opus-5-5-high"

    # 2. Background task formatting omits action guidance on Claude models
    bg_claude = format_background_task_started(
        task_id="cid/task-1",
        log_path=tmp_path / "t1.log",
        api_model="claude-opus-5-5-high",
    )
    assert "YOU MUST TAKE ONE OF THE FOLLOWING TWO ACTIONS" not in bg_claude
    bg_gemini = format_background_task_started(
        task_id="cid/task-2",
        log_path=tmp_path / "t2.log",
        api_model="gemini-4-carbon-high",
    )
    assert "YOU MUST TAKE ONE OF THE FOLLOWING TWO ACTIONS" in bg_gemini

    # 3. build_agy_gemini_request with Claude signature_delta (tool turn, text+tool turn, text turn, unsigned fallback)
    api_m, wire_body = build_agy_gemini_request(
        {
            "model": "claude-opus-5-5-high",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "toolu_01",
                            "type": "function",
                            "function": {"name": "run_command", "arguments": '{"CommandLine":"echo ok"}'},
                        }
                    ],
                    "provider_data": [
                        {"provider": "gemini", "part": {"thought": True, "text": "Thinking step 1."}},
                        {"provider": "gemini", "part": {"thought": True, "text": "", "thoughtSignature": "c2lnX2RlbHRh"}},
                        {
                            "provider": "gemini",
                            "call_id": "toolu_01",
                            "part": {"functionCall": {"id": "toolu_01", "name": "run_command", "args": {"CommandLine": "echo ok"}}},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "toolu_01", "content": "ok"},
                {
                    "role": "assistant",
                    "content": "Done!",
                    "provider_data": [
                        {"provider": "gemini", "part": {"thought": True, "text": "Final thought."}},
                        {"provider": "gemini", "part": {"thought": True, "text": "", "thoughtSignature": "c2lnX2ZpbmFs"}},
                        {"provider": "gemini", "part": {"text": "Done!"}},
                    ],
                },
                {"role": "user", "content": "next"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "fallback reasoning",
                    "tool_calls": [
                        {
                            "id": "toolu_02",
                            "type": "function",
                            "function": {"name": "manage_task", "arguments": '{"Action":"list"}'},
                        }
                    ],
                },
            ],
        }
    )
    assert api_m == "claude-opus-5-5-high"
    c_list = wire_body["contents"]
    # Tool-only assistant turn: thought unsigned + thoughtSignature lifted to fc_parts[0]
    assert c_list[1] == {
        "role": "model",
        "parts": [
            {"text": "Thinking step 1.", "thought": True},
            {
                "functionCall": {"args": {"CommandLine": "echo ok"}, "id": "toolu_01", "name": "run_command"},
                "thoughtSignature": "c2lnX2RlbHRh",
            },
        ],
    }
    # Tool response outer role is "user" on Claude
    assert c_list[2]["role"] == "user"
    assert c_list[2]["parts"][0]["functionResponse"]["id"] == "toolu_01"
    # Text-only assistant turn: thought unsigned + thoughtSignature lifted to text part
    assert c_list[3] == {
        "role": "model",
        "parts": [
            {"text": "Final thought.", "thought": True},
            {"text": "Done!", "thoughtSignature": "c2lnX2ZpbmFs"},
        ],
    }
    # Unsigned fallback assistant turn: NO SKIP_THOUGHT_SIGNATURE_VALIDATOR on Claude
    assert SKIP_THOUGHT_SIGNATURE_VALIDATOR not in json.dumps(c_list[5])

    # 4. End-to-end session on claude-opus-5-5-high: <USER_SETTINGS_CHANGE> & multi-turn subagent signature round-trip
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    seen_paths: "typing.List[str]" = []
    seen_bodies: "typing.List[typing.Dict[str, object]]" = []
    lock = threading.Lock()

    class _OpusHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: "str", *args: "object") -> "None":
            return

        def do_POST(self) -> "None":
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if (self.headers.get("Content-Encoding") or "").strip().lower() == "gzip":
                raw = gzip.decompress(raw)
            body = json.loads(raw.decode("utf-8"))
            with lock:
                seen_paths.append(self.path)
                seen_bodies.append(body)
            sys_txt = "".join(
                str(p.get("text", ""))
                for p in (body.get("systemInstruction") or {}).get("parts", [])
            )
            if "<subagent_reminder>" in sys_txt:
                events = [
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "Sub thinking."}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "", "thoughtSignature": "c3ViX3NpZw=="}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"text": "SUB_OPUS_DONE"}]}, "finishReason": "STOP"}]},
                ]
            elif len(body.get("contents", [])) == 1:
                events = [
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "Spawning subagent."}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "", "thoughtSignature": "cm9vdF9zaWc="}]}}]},
                    {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "id": "toolu_sub_1",
                                                "name": "invoke_subagent",
                                                "args": {"TypeName": "self", "Role": "Checker", "Prompt": "verify opus"},
                                            }
                                        }
                                    ],
                                },
                                "finishReason": "STOP",
                            }
                        ]
                    },
                ]
            elif len(body.get("contents", [])) == 3:
                events = [
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "Waiting for subagent."}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "", "thoughtSignature": "d2FpdF9zaWc="}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"text": "Waiting."}]}, "finishReason": "STOP"}]},
                ]
            else:
                events = [
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "All done."}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"thought": True, "text": "", "thoughtSignature": "ZmluX3NpZw=="}]}}]},
                    {"candidates": [{"content": {"role": "model", "parts": [{"text": "OPUS_E2E_OK"}]}, "finishReason": "STOP"}]},
                ]
            sse_payload = "".join("data: " + json.dumps(ev, separators=(",", ":")) + "\n\n" for ev in events).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse_payload)))
            self.end_headers()
            self.wfile.write(sse_payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _OpusHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        opus_cfg = tmp_path / "opus.toml"
        opus_cfg.write_text(
            'harness = "pyagy"\n'
            'model = "claude-opus-5-5-high"\n'
            'model_provider = "gmock"\n\n'
            "[model_providers.gmock]\n"
            'name = "Mock"\n'
            f'base_url = "http://127.0.0.1:{httpd.server_address[1]}/v1beta"\n'
            'env_key = "PYAGY_UNIT_API_KEY"\n'
            'compat_api = "gemini"\n',
            encoding="utf-8",
        )
        session = build_agy_session(
            config_path=opus_cfg,
            cwd=tmp_path,
            app_data_dir=tmp_path / "opus_appdata",
        )
        try:
            assert "claude-opus-5-5-high" in session.controller._root_model_client.list_models_sync()
            await session.root_node.run_user_prompt("run opus e2e")
            await session.root_node.wait_until_settled(timeout_seconds=5.0)
            assert any("claude-opus-5-5-high:streamGenerateContent" in p for p in seen_paths)
            first_user_txt = json.dumps(seen_bodies[0]["contents"][0])
            assert "Claude Opus 5.5 (High)" in first_user_txt
            # Root turn 2 sent thoughtSignature on invoke_subagent functionCall and role="user" on functionResponse
            root_t2_bodies = [
                b for b in seen_bodies if len(b.get("contents", [])) == 3
            ]
            assert root_t2_bodies
            assert root_t2_bodies[0]["contents"][1]["parts"][1]["thoughtSignature"] == "cm9vdF9zaWc="
            assert root_t2_bodies[0]["contents"][2]["role"] == "user"
        finally:
            await session.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=5.0)


def test_resume_cli_aliases_override_fallback_and_daemon_notification(
    tmp_path: "Path",
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    monkeypatch.setenv("PYAGY_UNIT_API_KEY", "dummy")
    # Invalid AGY_CLI_AUTO_COMPACT_OVERRIDE in environment falls back to model default
    monkeypatch.setenv("AGY_CLI_AUTO_COMPACT_OVERRIDE", "bogus_not_a_number")

    def _responder(
        _path: "str", _body: "typing.Dict[str, object]"
    ) -> "typing.Tuple[int, bytes, bool]":
        return 200, _sse_bytes([{"text": "Resume OK.", "thoughtSignature": "c2ln"}]), False

    with _LocalGeminiResponder(_responder) as srv:
        cfg = _write_codex_gemini_config(tmp_path, srv.base_url, stream_max_retries=0)
        app_data = tmp_path / "resume_appdata"

        # Missing conversation ID returns non-zero exit code 1 with exact error text
        miss_out = io.StringIO()
        miss_err = io.StringIO()
        rc_miss = pyagy_main(
            [
                "--config",
                str(cfg),
                "--app-data-dir",
                str(app_data),
                "-c",
                "-r",
                "missing-conv-999",
                "-p",
                "hi",
            ],
            stdin=io.StringIO(""),
            stdout=miss_out,
            stderr=miss_err,
            cwd=tmp_path,
        )
        assert rc_miss == 1
        assert 'conversation "missing-conv-999" not found' in miss_err.getvalue()

        # Seed two conversations, then verify `-c --resume <first_id>` resumes first_id (-r wins over -c)
        j1_out = io.StringIO()
        assert (
            pyagy_main(
                [
                    "--config",
                    str(cfg),
                    "--app-data-dir",
                    str(app_data),
                    "--output-format",
                    "json",
                    "-p",
                    "seed 1",
                ],
                stdin=io.StringIO(""),
                stdout=j1_out,
                stderr=io.StringIO(),
                cwd=tmp_path,
            )
            == 0
        )
        conv1_id = json.loads(j1_out.getvalue())["conversation_id"]

        j2_out = io.StringIO()
        assert (
            pyagy_main(
                [
                    "--config",
                    str(cfg),
                    "--app-data-dir",
                    str(app_data),
                    "--output-format",
                    "json",
                    "-p",
                    "seed 2",
                ],
                stdin=io.StringIO(""),
                stdout=j2_out,
                stderr=io.StringIO(),
                cwd=tmp_path,
            )
            == 0
        )
        conv2_id = json.loads(j2_out.getvalue())["conversation_id"]
        assert conv1_id != conv2_id

        j_res_out = io.StringIO()
        assert (
            pyagy_main(
                [
                    "--config",
                    str(cfg),
                    "--app-data-dir",
                    str(app_data),
                    "--output-format",
                    "json",
                    "-c",
                    "--resume",
                    conv1_id,
                    "-p",
                    "resumed turn",
                ],
                stdin=io.StringIO(""),
                stdout=j_res_out,
                stderr=io.StringIO(),
                cwd=tmp_path,
            )
            == 0
        )
        assert json.loads(j_res_out.getvalue())["conversation_id"] == conv1_id

        # Daemon run_command with NotificationTimeoutSeconds still emits notification
        async def _check_daemon_notification() -> "None":
            session = build_agy_session(config_path=cfg, cwd=tmp_path, app_data_dir=app_data)
            try:
                assert session.root_node.current_auto_compact_threshold() == 512000
                await session.root_node.start()
                notified = asyncio.Event()
                session.root_node.add_event_listener(
                    lambda ev: notified.set() if ev.kind == "turn_completed" else None
                )
                res = await session.root_node.tool_registry.execute(
                    ToolCall(
                        call_id="d_notif",
                        name="run_command",
                        arguments={
                            "CommandLine": "sleep 10",
                            "WaitMsBeforeAsync": 500,
                            "IsDaemon": True,
                            "NotificationTimeoutSeconds": 1,
                            "toolSummary": "Daemon with timeout",
                        },
                    ),
                    _make_tool_context(tmp_path, session.root_node.conversation_id, "d_notif"),
                )
                assert not res.is_error
                await asyncio.wait_for(notified.wait(), timeout=5.0)
                assert any(
                    "Background command is still running after 1s: sleep 10" in it.text
                    for it in session.root_node.agent.history
                    if isinstance(it, UserMessage)
                )
            finally:
                await session.close()

        asyncio.run(_check_daemon_notification())
