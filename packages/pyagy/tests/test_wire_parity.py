"""Live side-by-side wire parity tests: official `agy 1.5.30` vs `pyagy`."""

import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gzip
import difflib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import typing

import pytest

from pyagy.cli import main as pyagy_main
from pyagy.models import AGY_USER_AGENT

def _resolve_agy_bin() -> "Path":
    override = (os.environ.get("AGY_BIN") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path(shutil.which("agy") or (Path.home() / ".local" / "bin" / "agy"))


def _is_compatible_agy_bin(bin_path: "Path") -> "bool":
    if not bin_path.is_file():
        return False
    try:
        proc = subprocess.run(
            [str(bin_path), "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and "1.5.30" in proc.stdout


AGY_BIN = _resolve_agy_bin()

PNG_1X1_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)
LOCAL_ISO_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2})"
)
UTC_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z")
WORKTREE_HEX_RE = re.compile(r"(subagent-[A-Za-z0-9-]+-)[0-9a-f]{8}(-[A-Za-z0-9-]+)?")

REQUIRED_WIRE_HEADERS = (
    "content-type",
    "user-agent",
    "x-goog-api-client",
    "accept-encoding",
    "x-goog-api-key",
)


def encode_sse_frames(
    frames: "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]",
    gzip_compress: "bool" = False,
    prompt_tokens: "int" = 12,
    candidates_tokens: "int" = 6,
) -> "bytes":
    chunks: "typing.List[str]" = []
    total = len(frames)
    for idx, parts in enumerate(frames):
        candidate: "typing.Dict[str, object]" = {
            "content": {"role": "model", "parts": list(parts)},
        }
        payload: "typing.Dict[str, object]" = {"candidates": [candidate]}
        if idx == total - 1:
            candidate["finishReason"] = "STOP"
            payload["usageMetadata"] = {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": candidates_tokens,
                "totalTokenCount": prompt_tokens + candidates_tokens,
            }
        chunks.append(
            "data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"
        )
    raw = "".join(chunks).encode("utf-8")
    return gzip.compress(raw) if gzip_compress else raw


class MockGeminiServer:
    """Local HTTP server capturing Gemini `streamGenerateContent` requests."""

    def __init__(
        self,
        responder: "typing.Callable[[typing.Dict[str, object], bool, int], typing.Sequence[typing.Sequence[typing.Dict[str, object]]]]",
        gzip_responses: "bool" = False,
        usage_responder: "typing.Optional[typing.Callable[[typing.Dict[str, object], bool, int], typing.Tuple[int, int]]]" = None,
        before_request: "typing.Optional[typing.Callable[[typing.Dict[str, object], bool], None]]" = None,
        after_response: "typing.Optional[typing.Callable[[typing.Dict[str, object], bool, int], None]]" = None,
    ) -> "None":
        self._responder = responder
        self._gzip = gzip_responses
        self._usage_responder = usage_responder
        self._before_request = before_request
        self._after_response = after_response
        self._lock = threading.Lock()
        self._parent_idx = 0
        self._sub_idx = 0
        self.agent_requests: "typing.List[typing.Dict[str, object]]" = []
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: "str", *args: "object") -> "None":
                return

            def do_POST(self) -> "None":
                length = int(self.headers.get("Content-Length") or 0)
                raw_bytes = self.rfile.read(length)
                lower_headers = {str(k).lower(): str(v) for k, v in self.headers.items()}
                if lower_headers.get("content-encoding", "").strip().lower() == "gzip":
                    raw_bytes = gzip.decompress(raw_bytes)
                body = json.loads(raw_bytes.decode("utf-8"))

                if not body.get("tools"):
                    # Official `agy` safety-rater side-call (`tools` omitted).
                    sse = encode_sse_frames(
                        [[{"text": '{"reason":"routine","severity":0,"confidence":10}'}]]
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                if any(
                    isinstance(t, dict) and "googleSearch" in t
                    for t in (body.get("tools") or [])
                ):
                    with server_ref._lock:
                        server_ref.agent_requests.append(
                            {
                                "path": self.path,
                                "headers": lower_headers,
                                "is_subagent": False,
                                "top_keys": list(body.keys()),
                                "body": body,
                            }
                        )
                    unary_resp = {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "Go 1.28 release overview."}],
                                },
                                "finishReason": "STOP",
                                "groundingMetadata": {
                                    "groundingChunks": [
                                        {
                                            "web": {
                                                "title": "Go Release Notes",
                                                "uri": "https://go.dev/doc/go1.28",
                                            }
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                    raw_unary = json.dumps(unary_resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw_unary)))
                    self.end_headers()
                    self.wfile.write(raw_unary)
                    return

                sys_txt = "".join(
                    str(p.get("text", ""))
                    for p in (body.get("systemInstruction") or {}).get("parts", [])
                )
                is_subagent = "<subagent_reminder>" in sys_txt
                if server_ref._before_request is not None:
                    server_ref._before_request(body, is_subagent)
                with server_ref._lock:
                    if is_subagent:
                        turn_idx = server_ref._sub_idx
                        server_ref._sub_idx += 1
                    else:
                        turn_idx = server_ref._parent_idx
                        server_ref._parent_idx += 1
                    server_ref.agent_requests.append(
                        {
                            "path": self.path,
                            "headers": lower_headers,
                            "is_subagent": is_subagent,
                            "top_keys": list(body.keys()),
                            "body": body,
                        }
                    )
                    frames = server_ref._responder(body, is_subagent, turn_idx)
                    prompt_tok, cand_tok = (
                        server_ref._usage_responder(body, is_subagent, turn_idx)
                        if server_ref._usage_responder is not None
                        else (12, 6)
                    )

                sse_bytes = encode_sse_frames(
                    frames,
                    gzip_compress=server_ref._gzip,
                    prompt_tokens=prompt_tok,
                    candidates_tokens=cand_tok,
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if server_ref._gzip:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(sse_bytes)))
                self.end_headers()
                self.wfile.write(sse_bytes)
                if server_ref._after_response is not None:
                    server_ref._after_response(body, is_subagent, turn_idx)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> "str":
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __enter__(self) -> "MockGeminiServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: "object", exc: "object", tb: "object") -> "None":
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


def _prepare_isolated_tree(
    root_dir: "Path",
    mock_base_url: "str",
) -> "typing.Tuple[Path, Path, Path]":
    home_dir = root_dir / "home"
    work_dir = root_dir / "work"
    app_data = home_dir / ".gemini" / "antigravity-cli"
    app_data.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (app_data / "settings.json").write_text(
        json.dumps({"modelProvider": "gemini"}),
        encoding="utf-8",
    )
    codex_dir = home_dir / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    config_toml = codex_dir / "config.toml"
    config_toml.write_text(
        'model = "gemini-4-carbon-high"\n'
        'model_provider = "gemini-mock"\n\n'
        "[model_providers.gemini-mock]\n"
        'name = "Gemini Mock"\n'
        f'base_url = "{mock_base_url}/v1beta"\n'
        'env_key = "PYAGY_MOCK_API_KEY"\n'
        'compat_api = "gemini"\n',
        encoding="utf-8",
    )
    return home_dir, work_dir, config_toml


def normalize_request_sequence(
    requests: "typing.Sequence[typing.Dict[str, object]]",
    tmp_root: "Path",
) -> "typing.List[typing.Dict[str, object]]":
    uuid_map: "typing.Dict[str, str]" = {}
    root_str = str(tmp_root.resolve())

    def _norm_str(val: "str") -> "str":
        text = val.replace(root_str, "<TMP_ROOT>")
        text = LOCAL_ISO_RE.sub("<LOCAL_TS>", text)
        text = UTC_ISO_RE.sub("<UTC_TS>", text)
        text = WORKTREE_HEX_RE.sub(
            lambda m: f"{m.group(1)}<WT_HEX>{m.group(2) or ''}", text
        )

        def _sub_uuid(match: "re.Match[str]") -> "str":
            raw_u = match.group(0)
            if raw_u not in uuid_map:
                uuid_map[raw_u] = f"<UUID_{len(uuid_map)}>"
            return uuid_map[raw_u]

        return UUID_RE.sub(_sub_uuid, text)

    def _norm_obj(obj: "object") -> "object":
        if isinstance(obj, str):
            return _norm_str(obj)
        if isinstance(obj, list):
            return [_norm_obj(item) for item in obj]
        if isinstance(obj, dict):
            return {k: _norm_obj(v) for k, v in obj.items()}
        return deepcopy(obj)

    normalized: "typing.List[typing.Dict[str, object]]" = []
    for req in requests:
        raw_headers = req["headers"]
        assert isinstance(raw_headers, dict)
        selected_headers = {h: raw_headers.get(h) for h in REQUIRED_WIRE_HEADERS}
        assert selected_headers["user-agent"] == AGY_USER_AGENT
        assert selected_headers["x-goog-api-client"] == AGY_USER_AGENT

        body = req["body"]
        assert isinstance(body, dict)
        fr_key_orders: "typing.List[typing.List[str]]" = []
        for content_entry in body.get("contents", []):
            if isinstance(content_entry, dict):
                for part in content_entry.get("parts", []):
                    if isinstance(part, dict) and "functionResponse" in part:
                        fr_key_orders.append(list(part["functionResponse"].keys()))

        normalized.append(
            {
                "path": req["path"],
                "headers": selected_headers,
                "is_subagent": req["is_subagent"],
                "top_keys": req["top_keys"],
                "fr_key_orders": fr_key_orders,
                "body": _norm_obj(body),
            }
        )
    return normalized


def _collect_json_diffs(
    actual: "object",
    expected: "object",
    path: "str" = "root",
    diffs: "typing.Optional[typing.List[str]]" = None,
) -> "typing.List[str]":
    out = [] if diffs is None else diffs
    if len(out) >= 20:
        return out
    if type(actual) is not type(expected):
        out.append(f"TYPE MISMATCH at {path}: pyagy={type(actual).__name__} ({actual!r:.120}) vs agy={type(expected).__name__} ({expected!r:.120})")
        return out
    if isinstance(actual, dict):
        assert isinstance(expected, dict)
        actual_keys = list(actual.keys())
        expected_keys = list(expected.keys())
        if actual_keys != expected_keys:
            missing = [k for k in expected_keys if k not in actual]
            extra = [k for k in actual_keys if k not in expected]
            out.append(f"DICT KEYS at {path}: missing_in_pyagy={missing}, extra_in_pyagy={extra}, pyagy_order={actual_keys}, agy_order={expected_keys}")
        for key in expected_keys:
            if key in actual:
                _collect_json_diffs(actual[key], expected[key], f"{path}.{key}", out)
        return out
    if isinstance(actual, list):
        assert isinstance(expected, list)
        if len(actual) != len(expected):
            out.append(f"LIST LEN at {path}: pyagy={len(actual)} vs agy={len(expected)}")
        for idx in range(min(len(actual), len(expected))):
            _collect_json_diffs(actual[idx], expected[idx], f"{path}[{idx}]", out)
        return out
    if actual != expected:
        if isinstance(actual, str) and isinstance(expected, str) and (len(actual) > 120 or "\n" in actual or "\n" in expected):
            udiff = "".join(
                difflib.unified_diff(
                    expected.splitlines(keepends=True),
                    actual.splitlines(keepends=True),
                    fromfile="agy",
                    tofile="pyagy",
                    n=2,
                )
            )
            out.append(f"STR DIFF at {path}:\n{udiff[:1500]}")
        else:
            out.append(f"VALUE DIFF at {path}: pyagy={actual!r} vs agy={expected!r}")
    return out


def assert_wire_equal(actual: "object", expected: "object") -> "None":
    diffs = _collect_json_diffs(actual, expected)
    if diffs or actual != expected:
        raise AssertionError("Wire parity mismatch:\n" + "\n".join(diffs))


def _run_official_agy(
    args: "typing.Sequence[str]",
    home_dir: "Path",
    cwd: "Path",
    mock_base_url: "str",
    stdin_text: "typing.Optional[str]" = None,
) -> "subprocess.CompletedProcess[str]":
    env = {
        "HOME": str(home_dir),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GOOGLE_GEMINI_BASE_URL": mock_base_url,
        "GEMINI_API_KEY": "dummy",
    }
    proc = subprocess.run(
        [str(AGY_BIN), "--dangerously-skip-permissions", *args],
        input=stdin_text,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert proc.returncode == 0, f"agy failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
    return proc


def _run_pyagy_cli(
    args: "typing.Sequence[str]",
    home_dir: "Path",
    config_toml: "Path",
    cwd: "Path",
    stdin_text: "typing.Optional[str]" = None,
) -> "str":
    app_data = home_dir / ".gemini" / "antigravity-cli"
    in_buf = io.StringIO(stdin_text or "")
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    prev_key = os.environ.get("PYAGY_MOCK_API_KEY")
    os.environ["PYAGY_MOCK_API_KEY"] = "dummy"
    try:
        rc = pyagy_main(
            argv=[
                "--config",
                str(config_toml),
                "--app-data-dir",
                str(app_data),
                *args,
            ],
            stdin=in_buf,
            stdout=out_buf,
            stderr=err_buf,
            cwd=cwd,
        )
    finally:
        if prev_key is None:
            os.environ.pop("PYAGY_MOCK_API_KEY", None)
        else:
            os.environ["PYAGY_MOCK_API_KEY"] = prev_key
    assert rc == 0, f"pyagy failed ({rc}): {err_buf.getvalue()}\n{out_buf.getvalue()}"
    return out_buf.getvalue()


pytestmark = pytest.mark.skipif(
    not _is_compatible_agy_bin(AGY_BIN),
    reason="official agy 1.5.30 binary not found (set AGY_BIN or upgrade agy)",
)


def test_first_turn_models_rules_skills_and_workspaces_parity(tmp_path: "Path") -> "None":
    def _setup_rich_workspace(root_dir: "Path", mock_url: "str") -> "typing.Tuple[Path, Path, Path, Path]":
        home_dir, work_dir, cfg = _prepare_isolated_tree(root_dir, mock_url)
        global_skill = home_dir / ".gemini" / "config" / "skills" / "global_helper"
        global_skill.mkdir(parents=True)
        (global_skill / "SKILL.md").write_text(
            "---\nname: global-helper\ndescription: Global skill description.\n---\nBody\n",
            encoding="utf-8",
        )
        repo_dir = work_dir / "repo"
        sub_dir = repo_dir / "packages" / "sub"
        extra_dir = work_dir / "extra_ws"
        (repo_dir / ".git").mkdir(parents=True)
        ((repo_dir / ".git") / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        sub_dir.mkdir(parents=True)
        extra_dir.mkdir(parents=True)

        (repo_dir / "AGENTS.md").write_text("# Root Agents Rule\nFollow root.\n", encoding="utf-8")
        (repo_dir / "GEMINI.md").write_text("# Root Gemini Rule\nBe concise.\n", encoding="utf-8")
        (sub_dir / "AGENTS.md").write_text("# Subdir Rule\nScoped rule.\n", encoding="utf-8")

        ws_skill = repo_dir / ".agents" / "skills" / "alpha"
        ws_skill.mkdir(parents=True)
        (ws_skill / "SKILL.md").write_text(
            "---\nname: alpha-skill\ndescription: Workspace alpha skill.\n---\nAlpha\n",
            encoding="utf-8",
        )
        disabled_skill = sub_dir / ".agent" / "skills" / "hidden"
        disabled_skill.mkdir(parents=True)
        (disabled_skill / "SKILL.md").write_text(
            "---\nname: hidden-skill\ndescription: Hidden.\ndisable-model-invocation: true\n---\n",
            encoding="utf-8",
        )
        return home_dir, sub_dir, extra_dir, cfg

    def _simple_responder(
        _body: "typing.Dict[str, object]",
        _is_sub: "bool",
        _idx: "int",
    ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
        return [[{"text": "Hello back!", "thoughtSignature": "c2lnMA=="}]]

    # Run both subcases (3.1-pro-low empty workspace & 4-carbon-high rich git workspace + gzip SSE).
    def _capture_agy_empty() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "agy_empty"
        with MockGeminiServer(_simple_responder) as srv:
            home_d, work_d, _ = _prepare_isolated_tree(root, srv.base_url)
            _run_official_agy(["--model", "gemini-3.1-pro-low", "-p", "ping 3.1"], home_d, work_d, srv.base_url)
            return normalize_request_sequence(srv.agent_requests, root)

    def _capture_pyagy_empty() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "pyagy_empty"
        with MockGeminiServer(_simple_responder) as srv:
            home_d, work_d, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(["--model", "gemini-3.1-pro-low", "-p", "ping 3.1"], home_d, cfg, work_d)
            return normalize_request_sequence(srv.agent_requests, root)

    def _capture_agy_rich() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "agy_rich"
        with MockGeminiServer(_simple_responder, gzip_responses=True) as srv:
            home_d, sub_d, extra_d, _ = _setup_rich_workspace(root, srv.base_url)
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "--add-dir", str(extra_d), "-p", "inspect repo"],
                home_d,
                sub_d,
                srv.base_url,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    def _capture_pyagy_rich() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "pyagy_rich"
        with MockGeminiServer(_simple_responder, gzip_responses=True) as srv:
            home_d, sub_d, extra_d, cfg = _setup_rich_workspace(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "--add-dir", str(extra_d), "-p", "inspect repo"],
                home_d,
                cfg,
                sub_d,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_agy_empty = pool.submit(_capture_agy_empty)
        f_agy_rich = pool.submit(_capture_agy_rich)
        pyagy_empty = _capture_pyagy_empty()
        pyagy_rich = _capture_pyagy_rich()
        agy_empty = f_agy_empty.result()
        agy_rich = f_agy_rich.result()

    assert_wire_equal(pyagy_empty, agy_empty)
    assert_wire_equal(pyagy_rich, agy_rich)


def test_multiturn_thoughts_signatures_parallel_errors_and_png_parity(tmp_path: "Path") -> "None":
    def _build_responder(work_dir: "Path"):
        png_path = work_dir / "dot.png"
        empty_path = work_dir / "empty.txt"
        png_path.write_bytes(PNG_1X1_BYTES)
        empty_path.write_bytes(b"")

        def _responder(
            _body: "typing.Dict[str, object]",
            _is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if idx == 0:
                return [
                    [
                        {"text": "Signed thought. ", "thought": True, "thoughtSignature": "dGhvdWdodDE="},
                        {"text": "Trailing thought.", "thought": True},
                        {
                            "functionCall": {
                                "id": "c_png",
                                "name": "read_file",
                                "args": {"Path": str(png_path)},
                            },
                            "thoughtSignature": "c2lnX3BuZw==",
                        },
                        {
                            "functionCall": {
                                "id": "c_empty",
                                "name": "read_file",
                                "args": {"Path": str(empty_path)},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "c_err",
                                "name": "read_file",
                                "args": {"Path": "rel.txt"},
                            }
                        },
                    ]
                ]
            if idx == 1:
                # Unsigned thought before functionCall -> dropped; fc2 unsigned -> kept unsigned
                return [
                    [{"text": "Ephemeral tool thought.", "thought": True}],
                    [
                        {
                            "functionCall": {
                                "id": "fc1",
                                "name": "read_file",
                                "args": {"Path": str(empty_path)},
                            },
                            "thoughtSignature": "c2lnX2ZjMQ==",
                        },
                        {
                            "functionCall": {
                                "id": "fc2",
                                "name": "read_file",
                                "args": {"Path": "bad_rel.py"},
                            }
                        },
                    ],
                ]
            if idx == 2:
                # Completely unsigned tool-call turn -> SKIP_THOUGHT_SIGNATURE_VALIDATOR on first call
                return [
                    [
                        {
                            "functionCall": {
                                "id": "fc_unsigned_1",
                                "name": "read_file",
                                "args": {"Path": str(empty_path)},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "fc_unsigned_2",
                                "name": "read_file",
                                "args": {"Path": str(empty_path)},
                            }
                        },
                    ]
                ]
            if idx == 3:
                # Multi-chunk streamed thought + multi-chunk text with signature
                return [
                    [{"text": "Final ", "thought": True}],
                    [{"text": "reasoning.", "thought": True}],
                    [{"text": "Turn 1 "}],
                    [{"text": "complete.", "thoughtSignature": "c2lnX3Qxfg=="}],
                ]
            return [[{"text": "Turn 2 complete.", "thoughtSignature": "c2lnX3Qyfg=="}]]

        return _responder

    ndjson_turns = (
        json.dumps({"event": "user", "message": {"content": "run checks"}})
        + "\n"
        + json.dumps({"event": "user", "message": {"content": "follow up"}})
        + "\n"
    )

    def _run_agy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "agy_mt"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        with MockGeminiServer(_build_responder(work_d)) as srv:
            _run_official_agy(
                [
                    "--model",
                    "gemini-4-carbon-high",
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                    "-p=",
                ],
                home_d,
                work_d,
                srv.base_url,
                stdin_text=ndjson_turns,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    def _run_pyagy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "pyagy_mt"
        home_d, work_d, cfg = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        with MockGeminiServer(_build_responder(work_d)) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                [
                    "--model",
                    "gemini-4-carbon-high",
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                    "-p=",
                ],
                home_d,
                cfg,
                work_d,
                stdin_text=ndjson_turns,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_reqs = _run_pyagy()
        agy_reqs = fut.result()

    assert len(pyagy_reqs) == 5
    assert_wire_equal(pyagy_reqs, agy_reqs)


def test_stateful_tools_background_tasks_and_research_subagent_parity(tmp_path: "Path") -> "None":
    def _build_responder(work_dir: "Path"):
        hello_py = work_dir / "hello.py"

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                return [[{"text": "Verified hello.py looks clean.", "thoughtSignature": "c3ViX29r"}]]

            if idx == 0:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "w1",
                                "name": "write_file",
                                "args": {"Path": str(hello_py), "Content": "x = 1\ny = 2\n"},
                            },
                            "thoughtSignature": "c2lnX3cx",
                        },
                        {
                            "functionCall": {
                                "id": "d1",
                                "name": "define_subagent",
                                "args": {
                                    "Name": "helper",
                                    "Description": "Helper agent",
                                    "SystemPrompt": "You are a helper.",
                                    "EnableWriteTools": False,
                                },
                            }
                        },
                    ]
                ]
            if idx == 1:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "e1",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(hello_py),
                                    "Target": "x = 1",
                                    "Replacement": "x = 42\nz = 99",
                                },
                            },
                            "thoughtSignature": "c2lnX2Ux",
                        },
                        {
                            "functionCall": {
                                "id": "r1",
                                "name": "read_file",
                                "args": {"Path": str(hello_py)},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sync_cmd",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "true",
                                    "WaitMsBeforeAsync": 5000,
                                    "toolSummary": "No-op command",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "bg_cmd",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "sleep 2",
                                    "WaitMsBeforeAsync": 500,
                                    "toolSummary": "Background sleep",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sched1",
                                "name": "schedule",
                                "args": {
                                    "DurationSeconds": 120,
                                    "Prompt": "Later reminder",
                                },
                            }
                        },
                    ]
                ]
            if idx == 2:
                sched_task_id = ""
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            fr = part.get("functionResponse") if isinstance(part, dict) else None
                            if isinstance(fr, dict) and fr.get("id") == "sched1":
                                out_txt = str((fr.get("response") or {}).get("output", ""))
                                for ln in out_txt.splitlines():
                                    if "task id: " in ln:
                                        sched_task_id = ln.split("task id: ", 1)[1].strip()
                return [
                    [
                        {
                            "functionCall": {
                                "id": "mt_list",
                                "name": "manage_task",
                                "args": {"Action": "list"},
                            },
                            "thoughtSignature": "c2lnX210",
                        },
                        {
                            "functionCall": {
                                "id": "mt_kill",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": sched_task_id},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "inv_res",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "research",
                                    "Role": "Code Checker",
                                    "Prompt": "Check hello.py",
                                },
                            }
                        },
                    ]
                ]
            if idx == 3:
                return [[{"text": "Waiting for subagent and task.", "thoughtSignature": "c2lnXzM="}]]
            if idx == 4:
                return [[{"text": "Subagent noted; waiting for sleep.", "thoughtSignature": "c2lnXzQ="}]]
            return [[{"text": "All async work finished.", "thoughtSignature": "c2lnXzU="}]]

        return _responder

    def _run_agy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "agy_stateful"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        with MockGeminiServer(_build_responder(work_d)) as srv:
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "-p", "orchestrate tools"],
                home_d,
                work_d,
                srv.base_url,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    def _run_pyagy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "pyagy_stateful"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        with MockGeminiServer(_build_responder(work_d)) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "-p", "orchestrate tools"],
                home_d,
                cfg,
                work_d,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent, pyagy_sub = _run_pyagy()
        agy_parent, agy_sub = fut.result()

    assert len(pyagy_sub) == 1
    assert_wire_equal(pyagy_sub, agy_sub)
    assert len(pyagy_parent) == 6
    assert_wire_equal(pyagy_parent, agy_parent)


def test_cross_process_continue_and_model_switch_parity(tmp_path: "Path") -> "None":
    def _responder(
        _body: "typing.Dict[str, object]",
        _is_sub: "bool",
        idx: "int",
    ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
        return [
            [
                {"text": f"thought-{idx}", "thought": True, "thoughtSignature": "dGhpbms="},
                {"text": f"answer-{idx}", "thoughtSignature": "YW5z"},
            ]
        ]

    def _run_agy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "agy_cont"
        with MockGeminiServer(_responder) as srv:
            home_d, work_d, _ = _prepare_isolated_tree(root, srv.base_url)
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "-p", "first question"],
                home_d,
                work_d,
                srv.base_url,
            )
            _run_official_agy(
                ["--model", "gemini-3.1-pro-low", "--continue", "-p", "second question"],
                home_d,
                work_d,
                srv.base_url,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    def _run_pyagy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "pyagy_cont"
        with MockGeminiServer(_responder) as srv:
            home_d, work_d, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "-p", "first question"],
                home_d,
                cfg,
                work_d,
            )
            _run_pyagy_cli(
                ["--model", "gemini-3.1-pro-low", "--continue", "-p", "second question"],
                home_d,
                cfg,
                work_d,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_reqs = _run_pyagy()
        agy_reqs = fut.result()

    assert len(pyagy_reqs) == 2
    assert_wire_equal(pyagy_reqs, agy_reqs)


def test_compaction_auto_manual_and_subagent_to_root_message_parity(tmp_path: "Path") -> "None":
    def _make_scenario_hooks(work_dir: "Path"):
        note_file = work_dir / "note.txt"
        note_file.write_text("ok\n", encoding="utf-8")
        root_idle_after_spawn = threading.Event()
        root_idle_after_ping = threading.Event()
        root_idle_after_final = threading.Event()
        sub_seen = [0]
        sub_seen_lock = threading.Lock()

        def _before(body: "typing.Dict[str, object]", is_sub: "bool") -> "None":
            if not is_sub:
                return
            with sub_seen_lock:
                cur = sub_seen[0]
                sub_seen[0] += 1
            if cur == 0:
                root_idle_after_spawn.wait(timeout=5.0)
                time.sleep(0.08)
            elif cur == 1:
                root_idle_after_ping.wait(timeout=5.0)
                time.sleep(0.08)
            elif cur == 3:
                root_idle_after_final.wait(timeout=5.0)
                time.sleep(0.08)

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                sys_txt = "".join(
                    str(p.get("text", ""))
                    for p in (body.get("systemInstruction") or {}).get("parts", [])
                )
                caller_match = UUID_RE.search(sys_txt.split("<subagent_reminder>", 1)[1])
                assert caller_match is not None
                caller_id = caller_match.group(0)
                if idx == 0:
                    return [
                        [
                            {
                                "functionCall": {
                                    "id": "sub_sm1",
                                    "name": "send_message",
                                    "args": {
                                        "Recipient": caller_id,
                                        "Message": "Progress ping from subagent",
                                    },
                                },
                                "thoughtSignature": "c3ViX3NtMQ==",
                            }
                        ]
                    ]
                if idx == 1:
                    return [
                        [
                            {
                                "text": "<summary>\nSubagent auto summary.\n</summary>",
                                "thoughtSignature": "c3ViX2NtcA==",
                            }
                        ]
                    ]
                if idx == 2:
                    return [
                        [
                            {
                                "functionCall": {
                                    "id": "sub_sm2",
                                    "name": "send_message",
                                    "args": {
                                        "Recipient": caller_id,
                                        "Message": "Final report after subagent compact",
                                    },
                                },
                                "thoughtSignature": "c3ViX3NtMg==",
                            }
                        ]
                    ]
                return [[{"text": "Subagent done.", "thoughtSignature": "c3ViX2RvbmU="}]]

            if idx == 0:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "inv1",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "self",
                                    "Role": "Worker",
                                    "Prompt": "Check status and ping root",
                                },
                            },
                            "thoughtSignature": "cm9vdF9pbnYx",
                        }
                    ]
                ]
            if idx == 1:
                return [[{"text": "Waiting for worker.", "thoughtSignature": "cm9vdF93YWl0"}]]
            if idx == 2:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "root_cmd1",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "true",
                                    "WaitMsBeforeAsync": 5000,
                                    "toolSummary": "verify",
                                },
                            },
                            "thoughtSignature": "cm9vdF9jbWQx",
                        }
                    ]
                ]
            if idx == 3:
                return [
                    [
                        {
                            "text": "<summary>\nRoot auto summary.\n</summary>",
                            "thoughtSignature": "cm9vdF9jbXAx",
                        }
                    ]
                ]
            if idx == 4:
                return [
                    [
                        {
                            "text": "Got progress ping after root auto-compact.",
                            "thoughtSignature": "cm9vdF9waW5n",
                        }
                    ]
                ]
            if idx == 5:
                return [
                    [
                        {
                            "text": "All worker updates received.",
                            "thoughtSignature": "cm9vdF90MWRvbmU=",
                        }
                    ]
                ]
            if idx == 6:
                return [
                    [
                        {
                            "text": "<summary>\nManual bare summary.\n</summary>",
                            "thoughtSignature": "cm9vdF9tY21wMQ==",
                        }
                    ]
                ]
            if idx == 7:
                return [
                    [
                        {
                            "text": "<summary>\nManual arg summary.\n</summary>",
                            "thoughtSignature": "cm9vdF9tY21wMg==",
                        }
                    ]
                ]
            if idx == 8:
                return [[{"text": "Status summarized.", "thoughtSignature": "cm9vdF90M2RvbmU="}]]
            if idx == 9:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "r_note",
                                "name": "read_file",
                                "args": {"Path": str(note_file)},
                            },
                            "thoughtSignature": "cm9vdF9ybm90ZQ==",
                        }
                    ]
                ]
            if idx == 10:
                return [
                    [
                        {
                            "text": "<summary>\nPro 3.1 compact summary.\n</summary>",
                            "thoughtSignature": "cm9vdF9wcm9fY21w",
                        }
                    ]
                ]
            return [
                [
                    {
                        "text": "Continued and compacted on 3.1 Pro.",
                        "thoughtSignature": "cm9vdF9jb250X2RvbmU=",
                    }
                ]
            ]

        def _usage(
            _body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Tuple[int, int]":
            if is_sub and idx == 0:
                return (512000, 50)
            if not is_sub and idx == 2:
                return (512000, 80)
            if not is_sub and idx == 9:
                return (512000, 40)
            return (12, 6)

        def _after(_body: "typing.Dict[str, object]", is_sub: "bool", idx: "int") -> "None":
            if not is_sub:
                if idx == 1:
                    root_idle_after_spawn.set()
                elif idx == 4:
                    root_idle_after_ping.set()
                elif idx == 5:
                    root_idle_after_final.set()

        return _responder, _usage, _before, _after

    ndjson_in = (
        json.dumps({"event": "user", "message": {"content": "start task with worker"}})
        + "\n"
        + json.dumps({"event": "user", "message": {"content": "/compact"}})
        + "\n"
        + json.dumps({"event": "user", "message": {"content": "/compact now summarize status"}})
        + "\n"
    )
    stream_args = [
        "--model",
        "gemini-4-carbon-high",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "-p=",
    ]
    cont_args = [
        "--model",
        "gemini-3.1-pro-low",
        "--continue",
        "-p",
        "final check after continue",
    ]

    def _run_agy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]], str, str]":
        root = tmp_path / "agy_cmp"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        resp_fn, usage_fn, before_fn, after_fn = _make_scenario_hooks(work_d)
        with MockGeminiServer(
            resp_fn,
            usage_responder=usage_fn,
            before_request=before_fn,
            after_response=after_fn,
        ) as srv:
            p1 = _run_official_agy(stream_args, home_d, work_d, srv.base_url, stdin_text=ndjson_in)
            p2 = _run_official_agy(cont_args, home_d, work_d, srv.base_url)
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
                p1.stdout,
                p2.stdout,
            )

    def _run_pyagy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]], str, str]":
        root = tmp_path / "pyagy_cmp"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        resp_fn, usage_fn, before_fn, after_fn = _make_scenario_hooks(work_d)
        with MockGeminiServer(
            resp_fn,
            usage_responder=usage_fn,
            before_request=before_fn,
            after_response=after_fn,
        ) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            out1 = _run_pyagy_cli(stream_args, home_d, cfg, work_d, stdin_text=ndjson_in)
            out2 = _run_pyagy_cli(cont_args, home_d, cfg, work_d)
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
                out1,
                out2,
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent, pyagy_sub, pyagy_out1, pyagy_out2 = _run_pyagy()
        agy_parent, agy_sub, _agy_out1, agy_out2 = fut.result()

    assert len(pyagy_sub) == 4
    assert_wire_equal(pyagy_sub, agy_sub)
    assert len(pyagy_parent) == 12
    assert_wire_equal(pyagy_parent, agy_parent)
    assert pyagy_out2 == agy_out2 == "Continued and compacted on 3.1 Pro.\n"

    events = [json.loads(ln) for ln in pyagy_out1.strip().splitlines() if ln.strip()]
    checkpoint_updates = [
        ev["step_update"]
        for ev in events
        if ev.get("event") == "step_update"
        and ev.get("step_update", {}).get("step_type") == "checkpoint"
    ]
    assert len(checkpoint_updates) == 3
    result_responses = [
        ev["result"]["response"] for ev in events if ev.get("event") == "result"
    ]
    assert result_responses == [
        "All worker updates received.\n",
        "",
        "Status summarized.\n",
    ]


def test_oversized_sync_and_background_run_command_truncation_parity(tmp_path: "Path") -> "None":
    sync_cmd = (
        "python3 -c 'import sys; "
        'sys.stdout.write("SYNC_HEAD_" + "A" * 8000 + "中文段落" * 600 + "_SYNC_TAIL\\n")\''
    )
    bg_cmd = (
        "sleep 1.1 && python3 -c 'import sys; "
        'sys.stdout.write("BG_HEAD_" + "B" * 9000 + "异步输出" * 600 + "_BG_TAIL\\n")\''
    )

    def _responder(
        _body: "typing.Dict[str, object]",
        _is_sub: "bool",
        idx: "int",
    ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
        if idx == 0:
            return [
                [
                    {
                        "functionCall": {
                            "id": "cmd_sync_big",
                            "name": "run_command",
                            "args": {
                                "CommandLine": sync_cmd,
                                "WaitMsBeforeAsync": 5000,
                                "toolSummary": "Sync big output",
                            },
                        },
                        "thoughtSignature": "c2lnX3N5bmM=",
                    },
                    {
                        "functionCall": {
                            "id": "cmd_bg_big",
                            "name": "run_command",
                            "args": {
                                "CommandLine": bg_cmd,
                                "WaitMsBeforeAsync": 500,
                                "toolSummary": "Background big output",
                            },
                        },
                    },
                ]
            ]
        if idx == 1:
            return [[{"text": "Waiting for background task.", "thoughtSignature": "c2lnX3dhaXQ="}]]
        return [[{"text": "Both truncated outputs verified.", "thoughtSignature": "c2lnX2RvbmU="}]]

    def _run_agy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "agy_trunc"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        with MockGeminiServer(_responder) as srv:
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "-p", "run oversized commands"],
                home_d,
                work_d,
                srv.base_url,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    def _run_pyagy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "pyg_trunc"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        with MockGeminiServer(_responder) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "-p", "run oversized commands"],
                home_d,
                cfg,
                work_d,
            )
            return normalize_request_sequence(srv.agent_requests, root)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_reqs = _run_pyagy()
        agy_reqs = fut.result()

    assert len(pyagy_reqs) == 3
    assert_wire_equal(pyagy_reqs, agy_reqs)


def test_v1530_update_steps_multi_edit_notification_timeout_subagents_and_search_web_parity(
    tmp_path: "Path",
) -> "None":
    def _setup_v1530_tree(root_dir: "Path", mock_url: "str") -> "typing.Tuple[Path, Path, Path]":
        home_d, work_d, cfg = _prepare_isolated_tree(root_dir, mock_url)
        # ~/.agents/skills discovery + nameless SKILL.md defaulting to folder name
        nameless_skill = home_d / ".agents" / "skills" / "folder_named_helper"
        nameless_skill.mkdir(parents=True)
        (nameless_skill / "SKILL.md").write_text(
            "---\ndescription: Skill discovered from ~/.agents/skills without frontmatter name.\n---\nBody\n",
            encoding="utf-8",
        )
        # .jj repository root rule discovery from nested working directory
        jj_repo = work_d / "jj_repo"
        sub_pkg = jj_repo / "services" / "api"
        (jj_repo / ".jj").mkdir(parents=True)
        sub_pkg.mkdir(parents=True)
        (jj_repo / "AGENTS.md").write_text("Follow .jj root rule.\n", encoding="utf-8")
        (sub_pkg / "target.txt").write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
        return home_d, sub_pkg, cfg

    def _build_responder(sub_pkg: "Path"):
        target_txt = sub_pkg / "target.txt"
        turn_2_done = threading.Event()
        sub_img_done = threading.Event()

        def _before(body: "typing.Dict[str, object]", is_sub: "bool") -> "None":
            if not is_sub:
                return
            turn_2_done.wait(timeout=5.0)
            tools_dump = json.dumps(body.get("tools", []))
            if '"write_file"' in tools_dump:
                sub_img_done.wait(timeout=5.0)
                time.sleep(0.12)
            else:
                time.sleep(0.04)

        def _after(body: "typing.Dict[str, object]", is_sub: "bool", idx: "int") -> "None":
            if is_sub:
                tools_dump = json.dumps(body.get("tools", []))
                if '"write_file"' not in tools_dump:
                    sub_img_done.set()
            elif idx == 2:
                turn_2_done.set()

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                return [[{"text": "Subagent v1.5.30 finished.", "thoughtSignature": "c3ViXzE1MzA="}]]
            if idx == 0:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "u_ok",
                                "name": "update_steps",
                                "args": {
                                    "steps": [
                                        {"title": "Edit target file", "status": "in_progress"},
                                        {"title": "Search docs and verify", "status": "pending"},
                                    ]
                                },
                            },
                            "thoughtSignature": "c2lnX3Ux",
                        },
                        {
                            "functionCall": {
                                "id": "u_empty",
                                "name": "update_steps",
                                "args": {"steps": []},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "e_overlap",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(target_txt),
                                    "Edits": [
                                        {"Target": "beta\ngamma", "Replacement": "BG"},
                                        {"Target": "gamma\ndelta", "Replacement": "GD"},
                                    ],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "e_multi",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(target_txt),
                                    "Edits": [
                                        {"Target": "alpha", "Replacement": "ALPHA"},
                                        {"Target": "delta", "Replacement": "DELTA\nEPSILON"},
                                    ],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sw_1",
                                "name": "search_web",
                                "args": {"query": "golang 1.28", "domain": "go.dev"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "def_custom",
                                "name": "define_subagent",
                                "args": {
                                    "Name": "custom_worker",
                                    "Description": "Custom worker with write and subagent tools",
                                    "SystemPrompt": "Inspect and report.",
                                    "EnableWriteTools": True,
                                    "EnableSubagentTools": True,
                                },
                            }
                        },
                    ]
                ]
            if idx == 1:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "inv_img",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "image-generator",
                                    "Role": "Icon Maker",
                                    "Prompt": "Check brief",
                                },
                            },
                            "thoughtSignature": "c2lnX2ludg==",
                        },
                        {
                            "functionCall": {
                                "id": "inv_custom",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "custom_worker",
                                    "Role": "Custom Helper",
                                    "Prompt": "Check custom tools",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "bg_notif",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "python3 -c 'import time; print(\"boot_ok\", flush=True); time.sleep(2.2); print(\"done_ok\")'",
                                    "WaitMsBeforeAsync": 500,
                                    "NotificationTimeoutSeconds": 1,
                                    "toolSummary": "Timed <check>",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sc_once",
                                "name": "schedule",
                                "args": {"DurationSeconds": 120, "Prompt": "unused timer"},
                            }
                        },
                    ]
                ]
            if idx == 2:
                sc_tid = ""
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            fr = part.get("functionResponse") if isinstance(part, dict) else None
                            if isinstance(fr, dict) and fr.get("id") == "sc_once":
                                out_txt = str((fr.get("response") or {}).get("output", ""))
                                for ln in out_txt.splitlines():
                                    if "task id: " in ln:
                                        sc_tid = ln.split("task id: ", 1)[1].strip()
                return [
                    [
                        {
                            "functionCall": {
                                "id": "mt_list_esc",
                                "name": "manage_task",
                                "args": {"Action": "list"},
                            },
                            "thoughtSignature": "c2lnX210Mg==",
                        },
                        {
                            "functionCall": {
                                "id": "mt_kill_1",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": sc_tid},
                            }
                        },
                    ]
                ]
            if idx == 3:
                return [[{"text": "Waiting for notifications.", "thoughtSignature": "c2lnX3cx"}]]
            all_dump = json.dumps(body.get("contents", []))
            if "done_ok" not in all_dump:
                return [[{"text": "Still waiting for command completion.", "thoughtSignature": "c2lnX3cy"}]]
            return [[{"text": "v1.5.30 parity verified.", "thoughtSignature": "c2lnX2Zpbg=="}]]

        return _responder, _before, _after

    def _run_agy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "agy_1530"
        home_d, sub_pkg, _ = _setup_v1530_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(sub_pkg)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "-p", "verify 1.5.30 features"],
                home_d,
                sub_pkg,
                srv.base_url,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    def _run_pyagy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "pyg_1530"
        home_d, sub_pkg, _ = _setup_v1530_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(sub_pkg)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "-p", "verify 1.5.30 features"],
                home_d,
                cfg,
                sub_pkg,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent, pyagy_sub = _run_pyagy()
        agy_parent, agy_sub = fut.result()

    assert len(pyagy_sub) == 2
    assert_wire_equal(pyagy_sub, agy_sub)
    assert_wire_equal(pyagy_parent, agy_parent)


def test_round1_fresh_eye_edge_cases_parity(tmp_path: "Path") -> "None":
    def _setup_edge_tree(root_dir: "Path", mock_url: "str") -> "typing.Tuple[Path, Path, Path, Path]":
        home_d, work_d, cfg = _prepare_isolated_tree(root_dir, mock_url)

        def _write_skill(path: "Path", name: "str", desc: "str") -> "None":
            path.mkdir(parents=True, exist_ok=True)
            (path / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {desc}\n---\nBody\n",
                encoding="utf-8",
            )

        # Home skill precedence: ~/.gemini/skills > ~/.gemini/config/skills > ~/.agents/skills > builtin
        _write_skill(home_d / ".agents" / "skills" / "p_home", "p-home", "from .agents")
        _write_skill(home_d / ".gemini" / "config" / "skills" / "p_home", "p-home", "from .gemini/config")
        _write_skill(home_d / ".gemini" / "skills" / "p_home", "p-home", "from .gemini/skills")

        repo = work_d / "a_repo"
        sub_cwd = repo / "nested"
        extra_ws = work_d / "z_extra"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        sub_cwd.mkdir(parents=True)
        extra_ws.mkdir(parents=True)

        # Ancestor precedence (repo_root > sub_cwd), folder precedence (.agent > .agents > _agent > _agents),
        # and workspace sort precedence (a_repo > z_extra)
        _write_skill(repo / ".agents" / "skills" / "p_anc", "p-anc", "from repo_root")
        _write_skill(sub_cwd / ".agents" / "skills" / "p_anc", "p-anc", "from sub_cwd")
        _write_skill(sub_cwd / ".agents" / "skills" / "p_dir", "p-dir", "from .agents")
        _write_skill(sub_cwd / ".agent" / "skills" / "p_dir", "p-dir", "from .agent")
        _write_skill(sub_cwd / "_agents" / "skills" / "p_udir", "p-udir", "from _agents")
        _write_skill(sub_cwd / "_agent" / "skills" / "p_udir", "p-udir", "from _agent")
        _write_skill(repo / ".agents" / "skills" / "p_ws", "p-ws", "from a_repo")
        _write_skill(extra_ws / ".agents" / "skills" / "p_ws", "p-ws", "from z_extra")

        (sub_cwd / "e1.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        (sub_cwd / "e2.txt").write_text("foo and bar\nL2\nL3\n", encoding="utf-8")
        return home_d, sub_cwd, extra_ws, cfg

    def _build_responder(sub_cwd: "Path"):
        e1 = sub_cwd / "e1.txt"
        e2 = sub_cwd / "e2.txt"
        sub_settled = threading.Event()

        def _after(_body: "typing.Dict[str, object]", is_sub: "bool", _idx: "int") -> "None":
            if is_sub:
                sub_settled.set()

        def _before(_body: "typing.Dict[str, object]", is_sub: "bool") -> "None":
            if not is_sub and sub_settled.is_set():
                time.sleep(0.08)

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                return [[{"text": "Img pro done.", "thoughtSignature": "c3ViX2ltZw=="}]]
            if idx == 0:
                # Gemini turn with signed thought + unsigned text + unsigned functionCall!
                return [
                    [{"text": "Thinking with text...", "thought": True, "thoughtSignature": "dGhvdWdodDE="}],
                    [{"text": "Running edge checks now."}],
                    [
                        {
                            "functionCall": {
                                "id": "e_omit_repl",
                                "name": "edit_file",
                                "args": {"Path": str(e1), "Target": "beta"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "e_dedup_line",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(e2),
                                    "Edits": [
                                        {"Target": "foo", "Replacement": "FOO"},
                                        {"Target": "bar", "Replacement": "BAR"},
                                        {"Target": "L2", "Replacement": "SAME"},
                                        {"Target": "L2", "Replacement": "SAME"},
                                    ],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "e_same_diff",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(e2),
                                    "Edits": [
                                        {"Target": "L3", "Replacement": "A"},
                                        {"Target": "L3", "Replacement": "B"},
                                    ],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "e_contained",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(e2),
                                    "Edits": [
                                        {"Target": "FOO and BAR", "Replacement": "ALL"},
                                        {"Target": "FOO", "Replacement": "ONE"},
                                    ],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "u_val_err",
                                "name": "update_steps",
                                "args": {"steps": [{"title": "x", "status": "bogus"}]},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "u_blank",
                                "name": "update_steps",
                                "args": {"steps": [{"title": "  ", "status": "pending"}]},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ms_kill0",
                                "name": "manage_subagents",
                                "args": {"Action": "kill_all"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "inv_img_pro",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "image-generator",
                                    "Role": "Img <A&B>",
                                    "Prompt": "test model pin",
                                    "Model": "pro",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "mt_bad_fmt",
                                "name": "manage_task",
                                "args": {"Action": "status", "TaskId": "not_a_task"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "mt_other_conv",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": "other/task-9"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sc_status",
                                "name": "schedule",
                                "args": {"DurationSeconds": 120, "Prompt": "check status"},
                            }
                        },
                    ],
                ]
            if idx == 1:
                return [[{"text": "Waiting for image subagent.", "thoughtSignature": "c2lnX3cx"}]]
            if idx == 2:
                sc_tid = ""
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            fr = part.get("functionResponse") if isinstance(part, dict) else None
                            if isinstance(fr, dict) and fr.get("id") == "sc_status":
                                out_txt = str((fr.get("response") or {}).get("output", ""))
                                for ln in out_txt.splitlines():
                                    if "task id: " in ln:
                                        sc_tid = ln.split("task id: ", 1)[1].strip()
                return [
                    [
                        {
                            "functionCall": {
                                "id": "ms_list_idle",
                                "name": "manage_subagents",
                                "args": {"Action": "list"},
                            },
                            "thoughtSignature": "c2lnX21z",
                        },
                        {
                            "functionCall": {
                                "id": "ms_kill_bad",
                                "name": "manage_subagents",
                                "args": {"Action": "kill", "ConversationIds": ["missing-sub-id"]},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "mt_sc_st",
                                "name": "manage_task",
                                "args": {"Action": "status", "TaskId": sc_tid},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "mt_sc_in",
                                "name": "manage_task",
                                "args": {"Action": "send_input", "TaskId": sc_tid, "Input": "noop\n"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "mt_sc_k1",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": sc_tid},
                            }
                        },
                    ]
                ]
            if idx == 3:
                sc_tid = ""
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            fr = part.get("functionResponse") if isinstance(part, dict) else None
                            if isinstance(fr, dict) and fr.get("id") == "sc_status":
                                out_txt = str((fr.get("response") or {}).get("output", ""))
                                for ln in out_txt.splitlines():
                                    if "task id: " in ln:
                                        sc_tid = ln.split("task id: ", 1)[1].strip()
                return [
                    [
                        {
                            "functionCall": {
                                "id": "mt_sc_k2",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": sc_tid},
                            },
                            "thoughtSignature": "c2lnX2sy",
                        },
                        {
                            "functionCall": {
                                "id": "mt_sc_in_dead",
                                "name": "manage_task",
                                "args": {"Action": "send_input", "TaskId": sc_tid, "Input": "late\n"},
                            }
                        },
                    ]
                ]
            return [[{"text": "All Round 1 edge cases verified.", "thoughtSignature": "c2lnX3IxX29r"}]]

        return _responder, _before, _after

    def _run_agy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "agy_r1"
        home_d, sub_cwd, extra_ws, _ = _setup_edge_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(sub_cwd)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "--add-dir", str(extra_ws), "-p", "round 1 checks"],
                home_d,
                sub_cwd,
                srv.base_url,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    def _run_pyagy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "pyg_r1"
        home_d, sub_cwd, extra_ws, _ = _setup_edge_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(sub_cwd)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "--add-dir", str(extra_ws), "-p", "round 1 checks"],
                home_d,
                cfg,
                sub_cwd,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent, pyagy_sub = _run_pyagy()
        agy_parent, agy_sub = fut.result()

    assert len(pyagy_sub) == 1
    assert_wire_equal(pyagy_sub, agy_sub)
    assert_wire_equal(pyagy_parent, agy_parent)


def test_round2_fresh_eye_edge_cases_parity(tmp_path: "Path") -> "None":
    def _setup_r2_tree(root_dir: "Path", mock_url: "str") -> "typing.Tuple[Path, Path, Path, Path]":
        home_d, work_d, cfg = _prepare_isolated_tree(root_dir, mock_url)
        a_extra = work_d / "a_extra"
        z_repo = work_d / "z_repo"
        a_extra.mkdir(parents=True)
        z_repo.mkdir(parents=True)
        subprocess.run(["git", "init", str(z_repo)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(z_repo), "config", "user.email", "t@e.com"], check=True)
        subprocess.run(["git", "-C", str(z_repo), "config", "user.name", "T"], check=True)
        (z_repo / "small.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
        (z_repo / "big60.txt").write_text(
            "".join(f"L{i:02d}:" + ("Y" * 1000) + "\n" for i in range(1, 61)),
            encoding="utf-8",
        )
        subprocess.run(["git", "-C", str(z_repo), "add", "small.txt", "big60.txt"], check=True)
        subprocess.run(["git", "-C", str(z_repo), "commit", "-m", "init"], check=True, capture_output=True)
        return home_d, z_repo, a_extra, cfg

    def _build_responder(z_repo: "Path"):
        small = z_repo / "small.txt"
        big60 = z_repo / "big60.txt"
        missing_f = z_repo / "gone.txt"
        turn_1_done = threading.Event()
        sub_settled = threading.Event()

        def _after(_body: "typing.Dict[str, object]", is_sub: "bool", idx: "int") -> "None":
            if is_sub:
                sub_settled.set()
            elif idx == 1:
                turn_1_done.set()

        def _before(_body: "typing.Dict[str, object]", is_sub: "bool") -> "None":
            if is_sub:
                turn_1_done.wait(timeout=5.0)
                time.sleep(0.05)
            elif sub_settled.is_set():
                time.sleep(0.08)

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                return [[{"text": "Share subagent ok.", "thoughtSignature": "c3ViX3No"}]]
            if idx == 0:
                # Unsigned thought + signed text + unsigned functionCall!
                return [
                    [{"text": "T_unsigned_thought", "thought": True}],
                    [{"text": "X_signed_text", "thoughtSignature": "c2lnWDI="}],
                    [
                        # read_file Partial read (>46080), ByteOffset continuation, clamping & error wordings
                        {
                            "functionCall": {
                                "id": "rf_big",
                                "name": "read_file",
                                "args": {"Path": str(big60)},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "rf_bo",
                                "name": "read_file",
                                "args": {"Path": str(small), "StartLine": 1, "EndLine": 2, "ByteOffset": 3},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "rf_clamp",
                                "name": "read_file",
                                "args": {"Path": str(small), "StartLine": 10},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "rf_bad_range",
                                "name": "read_file",
                                "args": {"Path": str(small), "StartLine": 3, "EndLine": 2},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "rf_bad_bo",
                                "name": "read_file",
                                "args": {"Path": str(small), "StartLine": 1, "EndLine": 2, "ByteOffset": 999},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "rf_dir",
                                "name": "read_file",
                                "args": {"Path": str(z_repo)},
                            }
                        },
                        # write_file & edit_file exact error wordings
                        {
                            "functionCall": {
                                "id": "wf_exists",
                                "name": "write_file",
                                "args": {"Path": str(small), "Content": "dup"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "wf_both",
                                "name": "write_file",
                                "args": {"Path": str(small), "Content": "x", "Overwrite": True, "Append": True},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ef_missing",
                                "name": "edit_file",
                                "args": {"Path": str(missing_f), "Target": "a", "Replacement": "b"},
                            }
                        },
                        # run_command working directory (workspaces[0] = a_extra!) & 1024-byte Log output tail
                        {
                            "functionCall": {
                                "id": "cmd_pwd",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "pwd",
                                    "WaitMsBeforeAsync": 5000,
                                    "toolSummary": "Check command cwd",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "cmd_bg_tail",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": (
                                        "python3 -c 'import time\n"
                                        "for i in range(1, 11):\n"
                                        "    print(f\"{i:02d}:\" + \"X\"*195, flush=True)\n"
                                        "time.sleep(1.5)'"
                                    ),
                                    "WaitMsBeforeAsync": 500,
                                    "toolSummary": "Tail 1024 preview",
                                },
                            }
                        },
                        # schedule errors & subagent Workspace="share" + bogus fallback + error wordings
                        {
                            "functionCall": {
                                "id": "sc_both",
                                "name": "schedule",
                                "args": {"DurationSeconds": 10, "CronExpression": "* * * * *", "Prompt": "p"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sc_zero",
                                "name": "schedule",
                                "args": {"DurationSeconds": 0, "Prompt": "p"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "def_reserved",
                                "name": "define_subagent",
                                "args": {"Name": "self", "Description": "d", "SystemPrompt": "s"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "inv_unknown",
                                "name": "invoke_subagent",
                                "args": {"TypeName": "no_such_agent", "Role": "R", "Prompt": "p"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sm_unknown",
                                "name": "send_message",
                                "args": {"Recipient": "unknown-rec-id", "Message": "hi"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "inv_share",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "research",
                                    "Role": "Share Runner",
                                    "Prompt": "inspect worktree",
                                    "Workspace": "share",
                                },
                            }
                        },
                    ],
                ]
            if idx == 1:
                # Also check manage_task status on 1024-byte bg task & on non-bg step task-0!
                bg_tid = ""
                conv_prefix = ""
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            fr = part.get("functionResponse") if isinstance(part, dict) else None
                            if isinstance(fr, dict) and fr.get("id") == "cmd_bg_tail":
                                out_txt = str((fr.get("response") or {}).get("output", ""))
                                for ln in out_txt.splitlines():
                                    if "task id: " in ln:
                                        bg_tid = ln.split("task id: ", 1)[1].strip()
                                        conv_prefix = bg_tid.split("/task-", 1)[0]
                return [
                    [
                        {
                            "functionCall": {
                                "id": "mt_st_tail",
                                "name": "manage_task",
                                "args": {"Action": "status", "TaskId": bg_tid},
                            },
                            "thoughtSignature": "c2lnX3IyXzE=",
                        },
                        {
                            "functionCall": {
                                "id": "mt_st_step0",
                                "name": "manage_task",
                                "args": {"Action": "status", "TaskId": f"{conv_prefix}/task-0"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "mt_kill_step0",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": f"{conv_prefix}/task-0"},
                            }
                        },
                    ]
                ]
            all_dump = json.dumps(body.get("contents", []))
            if "finished with result:" not in all_dump or not sub_settled.is_set():
                return [[{"text": "Waiting for bg task and share subagent.", "thoughtSignature": "c2lnX3c="}]]
            return [[{"text": "All Round 2 edge cases verified.", "thoughtSignature": "c2lnX3IyX29r"}]]

        return _responder, _before, _after

    def _run_agy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "agy_r2"
        home_d, z_repo, a_extra, _ = _setup_r2_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(z_repo)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "--add-dir", str(a_extra), "-p", "round 2 checks"],
                home_d,
                z_repo,
                srv.base_url,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    def _run_pyagy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "pyg_r2"
        home_d, z_repo, a_extra, _ = _setup_r2_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(z_repo)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "--add-dir", str(a_extra), "-p", "round 2 checks"],
                home_d,
                cfg,
                z_repo,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent, pyagy_sub = _run_pyagy()
        agy_parent, agy_sub = fut.result()

    assert len(pyagy_sub) == 1
    assert_wire_equal(pyagy_sub, agy_sub)
    assert_wire_equal(pyagy_parent, agy_parent)


def test_round3_daemon_tasks_and_killed_subagents_compaction_parity(
    tmp_path: "Path",
) -> "None":
    def _make_hooks(work_dir: "Path"):
        f_txt = work_dir / "f.txt"
        f_txt.write_text("ok\n", encoding="utf-8")
        turn_1_done = threading.Event()
        sub1_done = threading.Event()
        subs_settled = [0]
        sub_lock = threading.Lock()
        all_subs_done = threading.Event()

        def _before(body: "typing.Dict[str, object]", is_sub: "bool") -> "None":
            if is_sub:
                turn_1_done.wait(timeout=5.0)
                if "check 2" in json.dumps(body.get("contents", [])):
                    sub1_done.wait(timeout=5.0)
                    time.sleep(0.10)
                else:
                    time.sleep(0.04)

        def _after(body: "typing.Dict[str, object]", is_sub: "bool", idx: "int") -> "None":
            if is_sub:
                if "check 1" in json.dumps(body.get("contents", [])):
                    sub1_done.set()
                with sub_lock:
                    subs_settled[0] += 1
                    if subs_settled[0] >= 2:
                        all_subs_done.set()
            elif idx == 1:
                turn_1_done.set()

        def _usage(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            _idx: "int",
        ) -> "typing.Tuple[int, int]":
            # Trigger auto-compaction right on the turn that calls mt_list_daemons + ms_kill_one!
            if not is_sub:
                dumped = json.dumps(body.get("contents", []))
                if dumped.count("has gone idle") >= 2 and "mt_list_daemons" not in dumped and "<CONTEXT_SUMMARY>" not in dumped:
                    return (512000, 50)
            return (12, 6)

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                return [[{"text": "Subagent finished cleanly.", "thoughtSignature": "c3ViX3Iz"}]]
            contents_dump = json.dumps(body.get("contents", []))
            last_dump = json.dumps((body.get("contents") or [{}])[-1])
            if "continuation summary" in last_dump:
                return [[{"text": "<summary>\nR3 summary.\n</summary>", "thoughtSignature": "Y21wX3Iz"}]]
            if idx == 0:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "inv_keep",
                                "name": "invoke_subagent",
                                "args": {"TypeName": "research", "Role": "Kept Sub", "Prompt": "check 1"},
                            },
                            "thoughtSignature": "c2lnX3IzXzA=",
                        },
                        {
                            "functionCall": {
                                "id": "inv_kill",
                                "name": "invoke_subagent",
                                "args": {"TypeName": "research", "Role": "Killed Sub", "Prompt": "check 2"},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "cmd_daemon",
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "sleep 60",
                                    "WaitMsBeforeAsync": 500,
                                    "IsDaemon": True,
                                    "toolSummary": "Daemon sleep",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "sc_daemon",
                                "name": "schedule",
                                "args": {
                                    "CronExpression": "0 0 1 1 *",
                                    "IsDaemon": True,
                                    "Prompt": "yearly daemon cron",
                                },
                            }
                        },
                    ]
                ]
            if "<CONTEXT_SUMMARY>" not in contents_dump and contents_dump.count("has gone idle") < 2:
                return [[{"text": f"Waiting ({idx}).", "thoughtSignature": "c2lnX3IzXzE="}]]
            if "mt_list_daemons" not in contents_dump and "<CONTEXT_SUMMARY>" not in contents_dump:
                kill_cid = ""
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            fr = part.get("functionResponse") if isinstance(part, dict) else None
                            if isinstance(fr, dict) and fr.get("id") == "inv_kill":
                                out_txt = str((fr.get("response") or {}).get("output", ""))
                                kill_cid = json.loads(
                                    out_txt[out_txt.index("{") : out_txt.rindex("}") + 1]
                                )["conversationId"]
                return [
                    [
                        {
                            "functionCall": {
                                "id": "mt_list_daemons",
                                "name": "manage_task",
                                "args": {"Action": "list"},
                            },
                            "thoughtSignature": "c2lnX3IzXzI=",
                        },
                        {
                            "functionCall": {
                                "id": "ms_kill_one",
                                "name": "manage_subagents",
                                "args": {"Action": "kill", "ConversationIds": [kill_cid]},
                            }
                        },
                    ]
                ]
            if "# Running Background Tasks" in contents_dump and "mt_kill_cmd_daemon" not in contents_dump:
                # Post-compaction turn in session 1: kill both daemon tasks before session 1 ends
                tids: "typing.List[str]" = []
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            txt = str(part.get("text", ""))
                            if "# Running Background Tasks" in txt:
                                tids = re.findall(r"[0-9a-f-]+/task-\d+", txt)
                return [
                    [
                        {
                            "functionCall": {
                                "id": "mt_kill_cmd_daemon",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": tids[0]},
                            },
                            "thoughtSignature": "c2lnX3IzXzQ=",
                        },
                        {
                            "functionCall": {
                                "id": "mt_kill_sc_daemon",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": tids[1]},
                            }
                        },
                    ]
                ]
            if "/compact check kept subagent" not in contents_dump and "R3 summary." in contents_dump and "# Running Background Tasks" in contents_dump:
                return [[{"text": "Session 1 finished.", "thoughtSignature": "c2lnX3IzXzU="}]]
            return [[{"text": "Session 2 after continue finished.", "thoughtSignature": "c2lnX3IzX2NvbnQ="}]]

        return _responder, _usage, _before, _after

    ndjson_s2 = (
        json.dumps({"event": "user", "message": {"content": "/compact check kept subagent"}})
        + "\n"
    )
    cont_stream_args = [
        "--model",
        "gemini-4-carbon-high",
        "--continue",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "-p=",
    ]

    def _run_agy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "agy_r3"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        resp_fn, usage_fn, before_fn, after_fn = _make_hooks(work_d)
        with MockGeminiServer(
            resp_fn,
            usage_responder=usage_fn,
            before_request=before_fn,
            after_response=after_fn,
        ) as srv:
            _run_official_agy(
                ["--model", "gemini-4-carbon-high", "-p", "round 3 session 1"],
                home_d,
                work_d,
                srv.base_url,
            )
            _run_official_agy(
                cont_stream_args,
                home_d,
                work_d,
                srv.base_url,
                stdin_text=ndjson_s2,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            return normalize_request_sequence(parent_reqs, root)

    def _run_pyagy() -> "typing.List[typing.Dict[str, object]]":
        root = tmp_path / "pyg_r3"
        home_d, work_d, _ = _prepare_isolated_tree(root, "http://127.0.0.1:1")
        resp_fn, usage_fn, before_fn, after_fn = _make_hooks(work_d)
        with MockGeminiServer(
            resp_fn,
            usage_responder=usage_fn,
            before_request=before_fn,
            after_response=after_fn,
        ) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon-high", "-p", "round 3 session 1"],
                home_d,
                cfg,
                work_d,
            )
            _run_pyagy_cli(
                cont_stream_args,
                home_d,
                cfg,
                work_d,
                stdin_text=ndjson_s2,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            return normalize_request_sequence(parent_reqs, root)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent = _run_pyagy()
        agy_parent = fut.result()

    assert_wire_equal(pyagy_parent, agy_parent)


def test_round4_fresh_eye_tiers_rules_read_file_and_worktrees_parity(
    tmp_path: "Path",
) -> "None":
    def _setup_r4_tree(root_dir: "Path", mock_url: "str") -> "typing.Tuple[Path, Path, Path]":
        home_d, work_d, cfg = _prepare_isolated_tree(root_dir, mock_url)
        # Global rules in ~/.gemini and ~/.gemini/config
        (home_d / ".gemini" / "AGENTS.md").write_text("Global AGENTS rule.", encoding="utf-8")
        (home_d / ".gemini" / "config").mkdir(parents=True, exist_ok=True)
        (home_d / ".gemini" / "config" / "GEMINI.md").write_text("Global config GEMINI rule.", encoding="utf-8")

        # CRLF + EOF frontmatter SKILL.md
        sk_crlf = home_d / ".agents" / "skills" / "crlf_skill"
        sk_crlf.mkdir(parents=True)
        (sk_crlf / "SKILL.md").write_bytes(
            b"---\r\nname: crlf-skill\r\ndescription: CRLF skill.\r\n---\r\nBody\r\n"
        )
        sk_eof = home_d / ".agents" / "skills" / "eof_skill"
        sk_eof.mkdir(parents=True)
        (sk_eof / "SKILL.md").write_bytes(
            b"---\nname: eof-skill\ndescription: EOF frontmatter skill.\n---"
        )

        # Git repo with nested subdir + .agent/rules/*.md (always_on vs manual)
        repo = work_d / "myrepo"
        sub = repo / "pkg"
        sub.mkdir(parents=True)
        subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
        (repo / "AGENTS.md").write_text("Repo root rule.", encoding="utf-8")
        (repo / ".agent" / "rules").mkdir(parents=True)
        (repo / ".agent" / "rules" / "always.md").write_text(
            "---\ntrigger: always_on\n---\n\nAlways on rule body.\n", encoding="utf-8"
        )
        (repo / ".agent" / "rules" / "manual.md").write_text(
            "---\ntrigger: manual\n---\nIgnored manual rule.\n", encoding="utf-8"
        )
        (sub / "no_nl.txt").write_bytes(b"line1\nline2")
        (sub / "crlf_cr.txt").write_bytes(b"a\r\nb\rc\n")
        (sub / "ed.txt").write_text("x\ny\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
        return home_d, sub, cfg

    def _build_responder(sub: "Path"):
        no_nl = sub / "no_nl.txt"
        crlf_cr = sub / "crlf_cr.txt"
        ed_txt = sub / "ed.txt"
        turn_1_done = threading.Event()
        sub_done_events = [threading.Event(), threading.Event(), threading.Event()]

        def _before(body: "typing.Dict[str, object]", is_sub: "bool") -> "None":
            if not is_sub:
                return
            turn_1_done.wait(timeout=5.0)
            dumped = json.dumps(body.get("contents", []))
            if "tier_flash_lite" in dumped:
                time.sleep(0.03)
            elif "tier_flash_mid" in dumped:
                sub_done_events[0].wait(timeout=5.0)
                time.sleep(0.06)
            elif "tier_pro" in dumped:
                sub_done_events[1].wait(timeout=5.0)
                time.sleep(0.06)

        def _after(body: "typing.Dict[str, object]", is_sub: "bool", idx: "int") -> "None":
            if is_sub:
                dumped = json.dumps(body.get("contents", []))
                if "tier_flash_lite" in dumped:
                    sub_done_events[0].set()
                elif "tier_flash_mid" in dumped:
                    sub_done_events[1].set()
                elif "tier_pro" in dumped:
                    sub_done_events[2].set()
            elif idx == 1:
                turn_1_done.set()

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                return [[{"text": "Tier sub ok.", "thoughtSignature": "c3ViX3I0"}]]
            contents_dump = json.dumps(body.get("contents", []))
            if idx == 0:
                return [
                    [
                        {
                            "functionCall": {
                                "id": "rf_no_nl",
                                "name": "read_file",
                                "args": {"Path": str(no_nl)},
                            },
                            "thoughtSignature": "c2lnX3I0XzA=",
                        },
                        {
                            "functionCall": {
                                "id": "rf_no_nl_l1",
                                "name": "read_file",
                                "args": {"Path": str(no_nl), "StartLine": 1, "EndLine": 1},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "rf_crlf",
                                "name": "read_file",
                                "args": {"Path": str(crlf_cr)},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ef_empty_target_edits",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(ed_txt),
                                    "Target": "",
                                    "Edits": [{"Target": "x", "Replacement": "X"}],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ef_empty_repl_edits",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(ed_txt),
                                    "Replacement": "",
                                    "Edits": [{"Target": "y", "Replacement": "Y"}],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ef_null_repl_edits",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(ed_txt),
                                    "Replacement": None,
                                    "Edits": [{"Target": "y", "Replacement": "Y"}],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ms_kill_empty",
                                "name": "manage_subagents",
                                "args": {"Action": "kill", "ConversationIds": []},
                            }
                        },
                        # On gemini-4-neon-high: schedule must NOT include Carbon action guidance!
                        {
                            "functionCall": {
                                "id": "sc_neon",
                                "name": "schedule",
                                "args": {"DurationSeconds": 120, "Prompt": "neon timer"},
                            }
                        },
                        # All 3 subagent tiers + single-workspace git-subdir Workspace="branch"
                        {
                            "functionCall": {
                                "id": "inv_fl",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "research",
                                    "Role": "Lite Worker",
                                    "Prompt": "tier_flash_lite",
                                    "Model": "flash_lite",
                                    "Workspace": "branch",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "inv_f",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "research",
                                    "Role": "Flash Worker",
                                    "Prompt": "tier_flash_mid",
                                    "Model": "flash",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "inv_p",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "research",
                                    "Role": "Pro Worker",
                                    "Prompt": "tier_pro",
                                    "Model": "pro",
                                },
                            }
                        },
                    ]
                ]
            if idx == 1:
                sc_tid = ""
                for entry in body.get("contents", []):
                    if isinstance(entry, dict):
                        for part in entry.get("parts", []):
                            fr = part.get("functionResponse") if isinstance(part, dict) else None
                            if isinstance(fr, dict) and fr.get("id") == "sc_neon":
                                out_txt = str((fr.get("response") or {}).get("output", ""))
                                for ln in out_txt.splitlines():
                                    if "task id: " in ln:
                                        sc_tid = ln.split("task id: ", 1)[1].strip()
                return [
                    [
                        {
                            "functionCall": {
                                "id": "mt_kill_sc_neon",
                                "name": "manage_task",
                                "args": {"Action": "kill", "TaskId": sc_tid},
                            },
                            "thoughtSignature": "c2lnX3I0XzE=",
                        }
                    ]
                ]
            if contents_dump.count("has gone idle") < 3:
                return [[{"text": f"Waiting tiers ({idx}).", "thoughtSignature": "c2lnX3I0X3c="}]]
            return [[{"text": "Round 4 parity verified.", "thoughtSignature": "c2lnX3I0X29r"}]]

        return _responder, _before, _after

    def _run_agy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "agy_r4"
        home_d, sub, _ = _setup_r4_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(sub)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            # Also exercises -c with zero prior conversations starting a new session!
            _run_official_agy(
                ["--model", "gemini-4-neon-high", "-c", "-p", "round 4 checks"],
                home_d,
                sub,
                srv.base_url,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    def _run_pyagy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "pyg_r4"
        home_d, sub, _ = _setup_r4_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(sub)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-neon-high", "-c", "-p", "round 4 checks"],
                home_d,
                cfg,
                sub,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent, pyagy_sub = _run_pyagy()
        agy_parent, agy_sub = fut.result()

    assert len(pyagy_sub) == 3
    assert_wire_equal(pyagy_sub, agy_sub)
    assert_wire_equal(pyagy_parent, agy_parent)


def test_round5_fresh_eye_effort_isolation_skills_rules_and_null_validation_parity(
    tmp_path: "Path",
) -> "None":
    def _setup_r5_tree(root_dir: "Path", mock_url: "str") -> "typing.Tuple[Path, Path, Path, Path]":
        home_d, work_d, cfg = _prepare_isolated_tree(root_dir, mock_url)

        def _write_skill(path: "Path", name: "str", desc: "str", disabled: "bool" = False) -> "None":
            path.mkdir(parents=True, exist_ok=True)
            dis_line = "disable-model-invocation: true\n" if disabled else ""
            (path / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {desc}\n{dis_line}---\nBody\n",
                encoding="utf-8",
            )

        ws1 = work_d / "ws1"
        ws1_sub = ws1 / "a" / "b"
        ws2 = work_d / "ws2"
        ws2_sub = ws2 / "c"
        (ws1 / ".git").mkdir(parents=True)
        (ws1 / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (ws2 / ".git").mkdir(parents=True)
        (ws2 / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        ws1_sub.mkdir(parents=True)
        ws2_sub.mkdir(parents=True)

        # Skill precedence (~/.gemini/skills > workspace > ~/.gemini/config/skills > ~/.agents/skills > builtin)
        # + disable-model-invocation: true shadowing lower-precedence & builtin skills!
        _write_skill(home_d / ".gemini" / "skills" / "p_top", "p-top", "from ~/.gemini/skills")
        _write_skill(ws1 / ".agent" / "skills" / "p_top", "p-top", "from workspace")
        _write_skill(ws1 / ".agent" / "skills" / "hide_builtin", "conversations", "hidden", disabled=True)
        _write_skill(ws1 / ".agent" / "skills" / "hide_cfg", "cfg-hidden", "hidden", disabled=True)
        _write_skill(home_d / ".gemini" / "config" / "skills" / "hide_cfg", "cfg-hidden", "must be shadowed")
        # Frontmatter edge cases: unquoted colons, malformed YAML, empty name, missing description, trailing-space delimiters
        (ws1 / ".agent" / "skills" / "s_colon").mkdir(parents=True)
        (ws1 / ".agent" / "skills" / "s_colon" / "SKILL.md").write_text(
            "---   \nname: s-colon\ndescription: Use when: foo: bar\n---   \nbody\n",
            encoding="utf-8",
        )
        (ws1 / ".agent" / "skills" / "s_bad").mkdir(parents=True)
        (ws1 / ".agent" / "skills" / "s_bad" / "SKILL.md").write_text(
            "---\n: : :\n[\n---\nbody\n",
            encoding="utf-8",
        )
        (ws1 / ".agent" / "skills" / "s_empty_name").mkdir(parents=True)
        (ws1 / ".agent" / "skills" / "s_empty_name" / "SKILL.md").write_text(
            '---\nname: ""\ndescription: Empty name fallback\n---\nbody\n',
            encoding="utf-8",
        )
        (ws1 / ".agent" / "skills" / "s_nodesc").mkdir(parents=True)
        (ws1 / ".agent" / "skills" / "s_nodesc" / "SKILL.md").write_text(
            "---\nname: s-nodesc\n---\nbody\n",
            encoding="utf-8",
        )

        # Rules across global config rules, multiple workspaces, nested subdirs, .agents/_agents rules, and CRLF body!
        cfg_rules = home_d / ".gemini" / "config" / "rules"
        cfg_rules.mkdir(parents=True)
        (cfg_rules / "g_rule.md").write_bytes(
            b"---\r\ntrigger: always_on\r\n---\r\n\r\nCRLF_GLOBAL_1\r\nCRLF_GLOBAL_2\r\n"
        )
        (ws1 / "AGENTS.md").write_text("WS1 root rule", encoding="utf-8")
        (ws1_sub / "AGENTS.md").write_text("WS1 deep rule", encoding="utf-8")
        (ws2 / "AGENTS.md").write_text("WS2 root rule", encoding="utf-8")
        (ws1 / ".agents" / "rules").mkdir(parents=True)
        (ws1 / ".agents" / "rules" / "r1.md").write_text(
            "---  \ntrigger: always_on\ndescription: a: b: c\n---  \nWS1 .agents rule",
            encoding="utf-8",
        )
        (ws2_sub / "_agents" / "rules").mkdir(parents=True)
        (ws2_sub / "_agents" / "rules" / "r2.md").write_text("---\ntrigger: always_on\n---\nWS2 _agents rule", encoding="utf-8")

        (ws1_sub / "v.txt").write_text("baz\n", encoding="utf-8")
        return home_d, ws1_sub, ws2_sub, cfg

    def _build_responder(ws1_sub: "Path"):
        v_txt = ws1_sub / "v.txt"
        turn_1_done = threading.Event()
        sub_done = [threading.Event(), threading.Event()]

        def _before(body: "typing.Dict[str, object]", is_sub: "bool") -> "None":
            if not is_sub:
                return
            turn_1_done.wait(timeout=5.0)
            dumped = json.dumps(body.get("contents", []))
            if "sub_pro" in dumped:
                time.sleep(0.03)
            elif "sub_img" in dumped:
                sub_done[0].wait(timeout=5.0)
                time.sleep(0.06)

        def _after(body: "typing.Dict[str, object]", is_sub: "bool", idx: "int") -> "None":
            if is_sub:
                dumped = json.dumps(body.get("contents", []))
                if "sub_pro" in dumped:
                    sub_done[0].set()
                elif "sub_img" in dumped:
                    sub_done[1].set()
            elif idx == 1:
                turn_1_done.set()

        def _responder(
            body: "typing.Dict[str, object]",
            is_sub: "bool",
            idx: "int",
        ) -> "typing.Sequence[typing.Sequence[typing.Dict[str, object]]]":
            if is_sub:
                return [[{"text": "Effort isolated ok.", "thoughtSignature": "c3ViX3I1"}]]
            contents_dump = json.dumps(body.get("contents", []))
            if idx == 0:
                return [
                    [
                        # Null / additionalProperties validation edge cases
                        {
                            "functionCall": {
                                "id": "ef_null_target",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(v_txt),
                                    "Target": None,
                                    "Edits": [{"Target": "baz", "Replacement": "BAZ"}],
                                },
                            },
                            "thoughtSignature": "c2lnX3I1XzA=",
                        },
                        {
                            "functionCall": {
                                "id": "ef_null_edits",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(v_txt),
                                    "Edits": None,
                                    "Target": "baz",
                                    "Replacement": "BAZ",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "u_null_steps",
                                "name": "update_steps",
                                "args": {"steps": None},
                            }
                        },
                        {
                            "functionCall": {
                                "id": "u_extra_prop",
                                "name": "update_steps",
                                "args": {
                                    "steps": [{"title": "Step A", "status": "pending", "extra": 1}]
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "u_top_extra",
                                "name": "update_steps",
                                "args": {
                                    "steps": [{"title": "Step A", "status": "pending"}],
                                    "extra": 1,
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "u_null_status",
                                "name": "update_steps",
                                "args": {
                                    "steps": [{"title": "Step A", "status": None}],
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ef_top_extra",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(v_txt),
                                    "Target": "baz",
                                    "Replacement": "BAZ",
                                    "Extra": 1,
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "ef_edit_extra",
                                "name": "edit_file",
                                "args": {
                                    "Path": str(v_txt),
                                    "Edits": [{"Target": "baz", "Replacement": "BAZ", "Extra": 1}],
                                },
                            }
                        },
                        # Fixed-tier subagents under root `--effort low` must NOT inherit low effort!
                        {
                            "functionCall": {
                                "id": "inv_pro_under_low",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "research",
                                    "Role": "Pro Under Low",
                                    "Prompt": "sub_pro",
                                    "Model": "pro",
                                },
                            }
                        },
                        {
                            "functionCall": {
                                "id": "inv_img_under_low",
                                "name": "invoke_subagent",
                                "args": {
                                    "TypeName": "image-generator",
                                    "Role": "Img Under Low",
                                    "Prompt": "sub_img",
                                },
                            }
                        },
                    ]
                ]
            if contents_dump.count("has gone idle") < 2:
                return [[{"text": f"Waiting r5 ({idx}).", "thoughtSignature": "c2lnX3I1X3c="}]]
            return [[{"text": "Round 5 parity verified.", "thoughtSignature": "c2lnX3I1X29r"}]]

        return _responder, _before, _after

    def _run_agy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "agy_r5"
        home_d, ws1_sub, ws2_sub, _ = _setup_r5_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(ws1_sub)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _run_official_agy(
                ["--model", "gemini-4-carbon", "--effort", "low", "--add-dir", str(ws2_sub), "-p", "round 5 checks"],
                home_d,
                ws1_sub,
                srv.base_url,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    def _run_pyagy() -> "typing.Tuple[typing.List[typing.Dict[str, object]], typing.List[typing.Dict[str, object]]]":
        root = tmp_path / "pyg_r5"
        home_d, ws1_sub, ws2_sub, _ = _setup_r5_tree(root, "http://127.0.0.1:1")
        resp_fn, before_fn, after_fn = _build_responder(ws1_sub)
        with MockGeminiServer(resp_fn, before_request=before_fn, after_response=after_fn) as srv:
            _, _, cfg = _prepare_isolated_tree(root, srv.base_url)
            _run_pyagy_cli(
                ["--model", "gemini-4-carbon", "--effort", "low", "--add-dir", str(ws2_sub), "-p", "round 5 checks"],
                home_d,
                cfg,
                ws1_sub,
            )
            parent_reqs = [r for r in srv.agent_requests if not r["is_subagent"]]
            sub_reqs = [r for r in srv.agent_requests if r["is_subagent"]]
            return (
                normalize_request_sequence(parent_reqs, root),
                normalize_request_sequence(sub_reqs, root),
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_run_agy)
        pyagy_parent, pyagy_sub = _run_pyagy()
        agy_parent, agy_sub = fut.result()

    assert len(pyagy_sub) == 2
    assert_wire_equal(pyagy_sub, agy_sub)
    assert_wire_equal(pyagy_parent, agy_parent)
