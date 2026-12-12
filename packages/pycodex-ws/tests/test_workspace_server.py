import asyncio
import json
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from pycodex.bootstrap import ModelBootstrapResult
from pycodex import (
    AssistantMessage,
    BaseTool,
    ContextConfig,
    ModelRecordingMetadata,
    ModelResponse,
    ToolCall,
    ToolRegistry,
    UserMessage,
)
from pycodex.events import (
    AssistantDeltaEvent,
    AutoCompactCompletedEvent,
    CommandCompletedEvent,
    CompactCompletedEvent,
    InputRequestedEvent,
    MessagesAddedEvent,
    SessionClosedEvent,
    SessionStateEvent,
    TokenCountEvent,
    ToolCompletedEvent,
    ToolStartedEvent,
    TurnCompletedEvent,
    TurnFailedEvent,
    TurnInterruptedEvent,
    TurnStartedEvent,
)
from pycodex.protocol import ToolResult
from pycodex.model import ContextLengthExceeded, ResponsesIncompleteError
from pycodex.runtime import SubmissionInterrupted
from pycodex.utils import uuid7_string
from pycodex.utils.history import conversation_history_to_turns
from pycodex.utils.session_persist import resolve_codex_home, rollout_path_for_session
from tests.fakes import ScriptedModelClient, make_agent, make_runtime
from workspace_server import (
    ThreadedWorkspaceInteractiveSession,
    WebSessionView,
    WorkspaceDefinition,
    WorkspaceEntry,
    WorkspaceInteractiveSession,
    WorkspaceRegistry,
    WorkspaceSessionManager,
    WorkspaceStateStore,
    build_parser,
    create_app,
    create_multi_workspace_app,
    load_workspace_definitions,
    parse_listen,
)
from workspace_server.app import _build_workspace_entry, _event_data
from workspace_server.workspaces import save_workspace_definitions


def make_session(model=None, tools=None, cwd=None):
    if model is None:
        model = ScriptedModelClient(
            response_factory=lambda prompt, count: ModelResponse(
                [AssistantMessage("done")]
            )
        )
    session_id = uuid7_string()
    return WorkspaceInteractiveSession(
        make_runtime(
            make_agent(
                model,
                ToolRegistry() if tools is None else tools,
                ContextConfig(cwd=cwd),
                session_file_path=rollout_path_for_session(
                    resolve_codex_home(), session_id
                ),
                session_id=session_id,
            )
        )
    )


def make_entry(definition, persist_callback=None):
    return WorkspaceEntry(
        definition,
        WorkspaceSessionManager(
            make_session,
            definition.state_path,
            persist_callback=persist_callback,
        ),
    )


def wait_snapshot(client, predicate, path="/api/session"):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get(path)
        assert response.status_code == 200
        snapshot = response.json()["snapshot"]
        if predicate(snapshot):
            return snapshot
        time.sleep(0.01)
    raise AssertionError("session did not reach expected state")


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("fields", [
    {"title": "Project review", "prompt": "请检查这个项目"},
    {"title": "Notes"},
    {"prompt": "Summarize the project"},
])
def test_new_session_accepts_title_and_initial_prompt(tmp_path, multi, fields):
    model = ScriptedModelClient(
        response_factory=lambda prompt, count: ModelResponse([AssistantMessage("done")])
    )
    factory = lambda: make_session(model, cwd=tmp_path)
    manager = WorkspaceSessionManager(factory, tmp_path / "state")
    if multi:
        app = create_multi_workspace_app(WorkspaceRegistry([WorkspaceEntry(
            WorkspaceDefinition("test", tmp_path / "state", tmp_path, False), manager,
        )]))
    else:
        app = create_app(manager, tmp_path / "state", work_dir=tmp_path, enable_board=False)
    prefix = "/w/test" if multi else ""
    with TestClient(app) as browser:
        original = browser.get(prefix + "/api/session").json()["session_id"]
        response = browser.post(prefix + "/api/sessions", json=fields)
        assert response.status_code == 200
        payload = response.json()
        assert payload["ok"]
        assert payload["session_id"] != original
        assert len(payload["sessions"]) == 2
        path = prefix + "/api/session?session_id=" + payload["session_id"]
        if fields.get("prompt"):
            snapshot = wait_snapshot(
                browser, lambda state: state["turns"] and state["turns"][-1]["status"] == "completed", path
            )
            assert snapshot["turns"][0]["prompt"] == fields["prompt"]
            assert [item.text for item in model.prompts[0].input if isinstance(item, UserMessage)] == [
                fields["prompt"]
            ]
        else:
            snapshot = browser.get(path).json()["snapshot"]
            assert snapshot["turns"] == []
            assert model.call_count == 0
        if "title" in fields:
            assert snapshot["title"] == fields["title"]
        assert browser.get(prefix + "/api/session?session_id=" + original).json()["snapshot"]["turns"] == []


@pytest.mark.parametrize("threaded", [False, True])
def test_untriggered_messages_wait_in_mailbox_without_rollout_until_turn(tmp_path, threaded):
    model = ScriptedModelClient(
        response_factory=lambda prompt, count: ModelResponse([AssistantMessage("done")])
    )

    def factory():
        if threaded:
            return ThreadedWorkspaceInteractiveSession(
                lambda: make_session(model, cwd=tmp_path), asyncio.get_running_loop(),
            )
        return make_session(model, cwd=tmp_path)

    context = "Use this workspace's optional feature catalog."
    state_path = tmp_path / "state"
    with TestClient(create_app(factory, state_path)) as browser:
        created = browser.post("/api/sessions", json={
            "title": "Customize interface", "prompt": context, "name": "setup", "trigger": False,
        })
        assert created.status_code == 200
        payload = created.json()
        assert payload["snapshot"]["running"] is False
        assert payload["snapshot"]["spinner"] == ""
        assert payload["snapshot"]["recorded_rollout_path"] is None
        assert payload["snapshot"]["turns"] == []
        submission = browser.get(
            f"/api/sessions/{payload['session_id']}/submissions/{payload['submission_id']}"
        )
        assert submission.status_code == 200
        assert submission.json()["submission"]["kind"] == "message"
        assert model.call_count == 0
        ordinary, custom = browser.get("/api/sessions").json()["sessions"]
        assert custom["running"] is False
        assert custom["unread"] is False

        injected = browser.post("/api/session/message", json={
            "session_id": ordinary["id"], "prompt": "ordinary note", "name": "note", "trigger": False,
        })
        assert injected.status_code == 200
        with browser.websocket_connect("/ws/session?session_id=" + ordinary["id"]) as ws:
            ws.receive_json()
            ws.send_json({"type": "send", "prompt": "bad", "trigger": 1})
            while True:
                msg = ws.receive_json()
                if msg.get("type") == "send_result":
                    assert msg["result"] == {"ok": False, "error": "trigger must be a boolean"}
                    break
            ws.send_json({"type": "send", "prompt": "ws note", "name": "ws", "trigger": False})
            while True:
                msg = ws.receive_json()
                if msg.get("type") == "send_result":
                    assert msg["result"]["ok"] is True
                    break
        assert model.call_count == 0

        task = "Apply exec-status"
        for tab, expected in [
            (custom, [("setup", context), ("user", task)]),
            (ordinary, [("note", "ordinary note"), ("ws", "ws note"), ("user", task)]),
        ]:
            path = "/api/session?session_id=" + tab["id"]
            assert browser.get(path).json()["snapshot"]["turns"] == []
            response = browser.post("/api/session/message", json={
                "session_id": tab["id"], "prompt": task,
            })
            assert response.status_code == 200
            snapshot = wait_snapshot(
                browser, lambda state: state["turns"] and state["turns"][-1]["response"] == "done", path,
            )
            assert snapshot["recorded_rollout_path"] is not None
            assert [(m["name"], m["text"]) for m in snapshot["turns"][0]["messages"]] == expected
            inputs = model.prompts[-1].input
            assert [(item.name, item.text) for item in inputs if isinstance(item, UserMessage)] == expected
        assert model.call_count == 2

    with TestClient(create_app(factory, state_path)) as browser:
        ordinary, custom = browser.get("/api/sessions").json()["sessions"]
        restored = browser.get("/api/session?session_id=" + custom["id"]).json()["snapshot"]
        assert [m["text"] for m in restored["turns"][0]["messages"]] == [context, task]


@pytest.mark.parametrize("field", ["title", "prompt"])
@pytest.mark.parametrize("value", [None, 7, ["text"]])
def test_new_session_rejects_non_string_fields(field, value):
    with TestClient(create_app(make_session, None)) as browser:
        before = browser.get("/api/sessions").json()["sessions"]
        assert browser.post("/api/sessions", json={field: value}).status_code == 422
        assert browser.get("/api/sessions").json()["sessions"] == before


@pytest.mark.parametrize("value", [None, 1, "false", []])
def test_session_endpoints_reject_non_boolean_trigger(value):
    with TestClient(create_app(make_session, None)) as browser:
        before = browser.get("/api/sessions").json()["sessions"]
        assert browser.post("/api/sessions", json={"prompt": "hi", "trigger": value}).status_code == 422
        assert browser.post("/api/session/message", json={"prompt": "hi", "trigger": value}).status_code == 422
        assert browser.get("/api/sessions").json()["sessions"] == before


def test_message_and_session_endpoints_reject_missing_prompt_and_unknown_fields():
    model = ScriptedModelClient([])
    with TestClient(create_app(lambda: make_session(model), None)) as browser:
        before = browser.get("/api/sessions").json()["sessions"]
        session_id = before[0]["id"]

        # Common multi-agent key mismatch: 'message' instead of 'prompt' must fail loudly (422), not 200.
        mismatch = browser.post(
            "/api/session/message",
            json={"session_id": session_id, "name": "reviewer", "message": "hello"},
        )
        assert mismatch.status_code == 422
        detail = mismatch.json()["detail"]
        assert "prompt" in detail and "message" in detail

        # Omitting prompt altogether or passing non-string / extra keys returns 422.
        for bad_payload, expected in [
            ({}, "prompt"),
            ({"session_id": session_id}, "prompt"),
            ({"session_id": session_id, "text": "hello"}, "text"),
            ({"session_id": session_id, "prompt": "hi", "message": "dup"}, "message"),
            ({"session_id": session_id, "prompt": None}, "prompt must be a string"),
            ({"session_id": session_id, "prompt": 123}, "prompt must be a string"),
            ({"session_id": 123, "prompt": "hi"}, "session_id must be a string"),
            ({"session_id": session_id, "prompt": "hi", "sender": 42}, "sender must be a string"),
            ({"request_id": "req-1", "answer": "yes", "prompt": "mixed"}, "prompt"),
        ]:
            resp = browser.post("/api/session/message", json=bad_payload)
            assert resp.status_code == 422, bad_payload
            assert expected in resp.json()["detail"]

        # Explicit empty string prompt remains allowed (e.g. browser Enter answering an input request).
        explicit_empty = browser.post(
            "/api/session/message", json={"session_id": session_id, "prompt": ""},
        )
        assert explicit_empty.status_code == 200

        # POST /api/sessions rejects unknown keys like 'message' without creating a session.
        create_mismatch = browser.post(
            "/api/sessions", json={"title": "Worker", "message": "start"},
        )
        assert create_mismatch.status_code == 422
        assert "message" in create_mismatch.json()["detail"]
        assert "prompt" in create_mismatch.json()["detail"]
        assert browser.post("/api/sessions", json={"extra": 1}).status_code == 422
        assert browser.get("/api/sessions").json()["sessions"] == before

        # WebSocket send/answer enforce the same validation without closing the connection.
        with browser.websocket_connect("/ws/session?session_id=" + session_id) as ws:
            ws.receive_json()
            for ws_payload, expected in [
                ({"type": "send", "message": "hello"}, "prompt"),
                ({"type": "send"}, "prompt"),
                ({"type": "send", "prompt": 99}, "prompt must be a string"),
                ({"type": "send", "prompt": "hi", "message": "dup"}, "message"),
                ({"type": "answer", "answer": "yes"}, "request_id"),
                ({"type": "answer", "request_id": "r1", "extra": 1}, "extra"),
            ]:
                ws.send_json(ws_payload)
                while True:
                    msg = ws.receive_json()
                    if msg.get("type") == "send_result":
                        assert msg["result"]["ok"] is False
                        assert expected in msg["result"]["error"]
                        break
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}

        assert model.call_count == 0


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("password", [None, "workspace-test-password"])
def test_runtime_info_uses_current_identity_and_local_frontend_api(tmp_path, multi, password):
    model = ScriptedModelClient(
        response_factory=lambda prompt, count: ModelResponse([AssistantMessage("noted")])
    )
    factory = lambda: make_session(model, cwd=tmp_path)
    if multi:
        registry = WorkspaceRegistry([WorkspaceEntry(
            WorkspaceDefinition("alpha", tmp_path / "board", tmp_path),
            WorkspaceSessionManager(factory, None),
        )])
        app = create_multi_workspace_app(registry, password)
        prefix = "/w/alpha"
    else:
        app = create_app(factory, None, password, tmp_path)
        prefix = ""
    app.state.local_api_url = "http://127.0.0.1:12345"
    (tmp_path / "changed").mkdir()
    with TestClient(app) as browser:
        if password:
            assert browser.get(prefix + "/api/session", params={
                "runtime_info": "true",
            }).status_code == 401
            assert browser.get("/api/help").status_code == 401
            assert browser.get(prefix + "/api/help").status_code == 401
            assert browser.post("/login", json={"password": password}).status_code == 200
        own = browser.get(prefix + "/api/session").json()["session_id"]
        # A different default tab must not receive this tab's information.
        other = browser.post(prefix + "/api/sessions").json()["session_id"]
        for prompt in ["/cd changed", "/title runtime test"]:
            assert browser.post(prefix + "/api/session/message", json={
                "session_id": own, "prompt": prompt,
            }).status_code == 200
        result = browser.get(prefix + "/api/session", params={
            "session_id": own, "runtime_info": "true",
        })
        assert result.status_code == 200
        assert "submission_id" not in result.json()
        assert model.call_count == 0
        text = result.json()["runtime_info"]
        assert len(text.splitlines()) == 2
        assert (
            "Collaboration info: GET http://127.0.0.1:12345" + prefix + "/api/help?session_id=" + own
            in text
        )
        assert "Source: pycodex=" in text and "workspace_server=" in text
        assert "router" not in text.lower()
        assert "login" not in text.lower()
        assert "cookie" not in text.lower()
        assert "workspace-test-password" not in text
        assert not text.startswith("/queue")

        help_resp = browser.get(prefix + "/api/help", params={"session_id": own})
        assert help_resp.status_code == 200
        assert help_resp.headers["content-type"].startswith("text/plain")
        help_text = help_resp.text
        assert "Runtime: pycodex / pycodex-ws" in help_text
        assert "Source: pycodex=" in help_text
        assert "session: runtime test" in help_text
        assert "API ID: " + own in help_text
        assert str(tmp_path / "changed") in help_text
        assert "L=http://127.0.0.1:12345; current workspace=L" + prefix in help_text
        example = next(line for line in help_text.splitlines()
                       if line.startswith("POST B/api/session/message "))
        message = json.loads(example.split(" ", 2)[2].rsplit(" -> ", 1)[0])
        assert message == {"session_id": "<target>", "name": "runtime test", "prompt": "<message>"}
        assert browser.get(prefix + "/api/help", params={"session_id": "missing"}).status_code == 404
        if multi:
            root_help = browser.get("/api/help")
            assert root_help.status_code == 200
            assert "GET L/api/workspaces" in root_help.text
            assert browser.get("/w/missing/api/help").status_code == 404
        assert ("GET L/api/workspaces" in help_text) == multi
        assert "B/api/session/message" in help_text
        assert "B/api/session?session_id=" in help_text
        assert "workspace-test-password" not in help_text
        message.update(session_id=other, prompt=text)
        sent = browser.post(prefix + "/api/session/message", json=message)
        assert sent.status_code == 200
        submission_id = sent.json()["submission_id"]
        snapshot = wait_snapshot(
            browser, lambda s: any(
                turn["submission_id"] == submission_id and turn["response"] == "noted"
                for turn in s["turns"]
            ), prefix + "/api/session?session_id=" + other,
        )
        turn = next(t for t in snapshot["turns"] if t["submission_id"] == submission_id)
        assert turn["prompt"] == text
        assert turn["messages"][0]["name"] == "runtime test"
        assert any(isinstance(item, UserMessage) and item.text == text
                   for item in model.prompts[-1].input)
        sender_snapshot = browser.get(prefix + "/api/session?session_id=" + own).json()["snapshot"]
        assert sender_snapshot["turns"] == result.json()["snapshot"]["turns"]


@pytest.mark.parametrize("connected,api_url", [
    (False, None), (False, "https://router.example/proxy"),
    (True, None), (True, "https://router.example/proxy"),
])
def test_runtime_info_router_state_contains_no_credentials(connected, api_url):
    from pycodex_router.client import RouterClient

    app = create_app(make_session, None)
    client = RouterClient(app, "123456789ABCDEFGH@router.example:6000", "test", 12345, lambda: [])
    client.connected = connected
    client.api_url = api_url
    app.state.router_client = client
    app.state.local_api_url = "http://127.0.0.1:12345"
    with TestClient(app) as browser:
        response = browser.get("/api/session", params={"runtime_info": "true"})
        assert response.status_code == 200
        assert response.json()["snapshot"]["turns"] == []
        help_text = browser.get("/api/help").text
        assert '"name": "<your agent name>"' in help_text
    text = response.json()["runtime_info"]
    assert len(text.splitlines()) == 2
    assert ("router" in help_text.lower()) == connected
    assert ("R=" in help_text) == bool(connected and api_url)
    if connected and api_url:
        assert "R=" + api_url in help_text
        assert "GET R/api/workspaces" in help_text
        assert "device=/n/" + client.node_id in help_text
        client.route_id = client.node_id[:5]
        with TestClient(app) as browser_short:
            short_help_text = browser_short.get("/api/help").text
        assert "device=/n/" + client.node_id[:5] in short_help_text
        assert "device=/n/" + client.node_id not in short_help_text
    assert "http://127.0.0.1:12345/api/help?session_id=" in text
    assert "http://127.0.0.1:12345" in help_text
    assert "123456789ABCDEFGH" not in text
    assert client._identity_key not in text
    assert "123456789ABCDEFGH" not in help_text
    assert client._identity_key not in help_text


@pytest.mark.parametrize("header_path,expected_curl", [
    ("/tmp/pyco-agent-test/api.header", 'curl -H "@/tmp/pyco-agent-test/api.header"'),
    (r"C:\Users\Alice Smith\AppData\Local\Temp\pyco-agent-test\api.header",
     r'curl.exe -H "@C:\Users\Alice Smith\AppData\Local\Temp\pyco-agent-test\api.header"'),
])
def test_runtime_info_header_file_includes_access_and_router_bridge_without_token(
    header_path, expected_curl
):
    from pycodex_router.client import RouterClient

    app = create_app(make_session, None, password="workspace-test-password")
    client = RouterClient(app, "123456789ABCDEFGH@router.example:6000", "test", 12345, lambda: [])
    client.connected = True
    client.api_url = "https://router.example/proxy"
    app.state.router_client = client
    app.state.local_api_url = "http://127.0.0.1:12345"
    app.state.agent_header_path = header_path
    app.state.agent_auth_token = "secret-agent-token-value"
    with TestClient(app) as browser:
        assert browser.post("/login", json={"password": "workspace-test-password"}).status_code == 200
        response = browser.get("/api/session", params={"runtime_info": "true"})
        assert response.status_code == 200
        own = response.json()["session_id"]
        help_resp = browser.get("/api/help", params={"session_id": own})
        assert help_resp.status_code == 200
    text = response.json()["runtime_info"]
    help_text = help_resp.text
    assert len(text.splitlines()) == 2
    assert (
        'Collaboration info: {0} "http://127.0.0.1:12345/api/help?session_id={1}"'.format(
            expected_curl, own
        )
        in text
    )
    assert "Source: pycodex=" in text
    assert "Access: {0} URL ...".format(expected_curl) in help_text
    assert "X-Pycodex-Agent-Token: <token>" in help_text
    assert "G=L/router; GET G/proxy/api/workspaces -> workspaces[].url; B=G+url (same header)." in help_text
    for body in (text, help_text):
        assert "secret-agent-token-value" not in body
        assert "workspace-test-password" not in body
        assert "123456789ABCDEFGH" not in body
        assert client._identity_key not in body


def test_runtime_info_read_does_not_queue_during_active_turn():
    release = threading.Event()
    started = threading.Event()

    async def respond(prompt, count):
        if count == 1:
            started.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
        return ModelResponse([AssistantMessage("done")])

    model = ScriptedModelClient(response_factory=respond)
    with TestClient(create_app(lambda: make_session(model), None)) as browser:
        try:
            browser.post("/api/session/message", json={"prompt": "active task"})
            assert started.wait(2)
            response = browser.get("/api/session", params={"runtime_info": "true"})
            assert response.status_code == 200
            assert response.json()["runtime_info"]
            assert response.json()["snapshot"]["queued_inputs"] == []
        finally:
            release.set()
        snapshot = wait_snapshot(
            browser, lambda s: s["turns"][-1]["status"] == "completed"
        )
        assert [t["status"] for t in snapshot["turns"]] == ["completed"]
        assert model.call_count == 1


@pytest.mark.parametrize("late_poll", ["none", "success", "error"])
@pytest.mark.parametrize("initial_pane", ["chat", "board"])
def test_closing_active_tab_restores_visited_tab(late_poll, initial_pane):
    script = Path(__file__).with_name("workspace_session_switch.mjs")
    result = subprocess.run(
        ["node", str(script), late_poll, initial_pane],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_session_order_tracks_user_input_and_keeps_mobile_dots_stable():
    script = Path(__file__).with_name("workspace_session_switch.mjs")
    subprocess.run(["node", str(script), "ordering"], check=True, timeout=10)


def test_typed_event_wire_preserves_existing_fields():
    call = ToolCall("call", "echo", {"text": "hello"})
    result = ToolResult("call", "echo", "hello")
    messages = (UserMessage("first", turn_id="turn"), UserMessage("second", turn_id="turn"))
    assert _event_data(TurnStartedEvent("turn", messages, "submission")) == {
        "kind": "turn_started",
        "turn_id": "turn",
        "payload": {
            "user_text": "first\nsecond",
            "messages": [asdict(message) for message in messages],
            "submission_id": "submission",
            "turn_id": "turn",
        },
    }
    assert _event_data(ToolStartedEvent("turn", call))["payload"] == {
        "tool_name": "echo",
        "call_id": "call",
        "call": asdict(call),
    }
    assert _event_data(ToolCompletedEvent("turn", call, result))["payload"] == {
        "tool_name": "echo",
        "call_id": "call",
        "call": asdict(call),
        "result": asdict(result),
        "is_error": False,
    }
    assert _event_data(TokenCountEvent(None))["payload"] == {"usage": None}
    assert _event_data(
        AutoCompactCompletedEvent(
            "turn",
            "pre_turn",
            None,
            None,
            10,
            1,
            0,
        )
    )["payload"] == {
        "phase": "pre_turn",
        "original_item_count": 10,
        "retained_item_count": 1,
        "summary": "compact(10 items) -> 1 item + [summary]",
    }
    assert _event_data(TurnFailedEvent("turn", 1, "failed", "ValueError", None))[
        "payload"
    ] == {
        "iteration": 1,
        "error": "failed",
        "error_type": "ValueError",
    }
    question = {
        "id": "choice",
        "header": "Choice",
        "question": "Choose a path",
        "options": [{"label": "Alpha", "description": "Path A"}],
    }
    request = InputRequestedEvent("request", "questions", False, question=question)
    request_data = {
        "request_id": "request",
        "kind": "questions",
        "other": False,
        "question": question,
        "text": request.visualize(),
    }
    assert _event_data(request)["payload"] == request_data
    assert _event_data(SessionStateEvent("attach", {"input_request": request}))[
        "payload"
    ] == {
        "reason": "attach",
        "state": {"input_request": request_data},
    }
    assert _event_data(
        CommandCompletedEvent("command", "/help", {"kind": "help"}, "web")
    ) == {
        "kind": "command_completed",
        "turn_id": "command",
        "payload": {"command": "/help", "result": {"kind": "help"}, "sender": "web"},
    }
    assert _event_data(SessionClosedEvent()) == {
        "kind": "session_closed",
        "turn_id": "",
        "payload": {},
    }


@pytest.mark.asyncio
async def test_history_command_publishes_one_control_turn():
    view = WebSessionView()
    pairs = tuple(
        ("question {}".format(index), "answer {}".format(index)) for index in range(40)
    )
    history = conversation_history_to_turns(
        item for prompt, response in pairs
        for item in (UserMessage(prompt), AssistantMessage(response))
    )
    view.load_session_history("history", history)
    subscriber = view.subscribe()
    subscriber.get_nowait()
    try:
        view.handle_event(
            CommandCompletedEvent(
                "command",
                "/history",
                {"kind": "history", "state": {"title": "history", "history": history}},
                "web",
            )
        )
        turns = view.snapshot()["turns"]
        assert len(turns) == 41
        assert [(turn["prompt"], turn["response"]) for turn in turns[:-1]] == list(
            pairs
        )
        assert len(turns[-1]["response"].splitlines()) == 81
        assert turns[-1]["response"].endswith("[40]A> answer 39")
        assert subscriber.qsize() == 2
    finally:
        view.unsubscribe(subscriber)
        view.close()


def test_workspace_configuration_and_entrypoint(tmp_path):
    config = tmp_path / "workspaces.json"
    assert load_workspace_definitions(config) == []
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    config.write_text(
        json.dumps(
            {
                "workspaces": [
                    {"id": "first", "work_dir": "first", "state_path": "first/board"},
                    {"work_dir": "second", "state_path": "second/board"},
                ]
            }
        ),
        encoding="utf-8",
    )
    definitions = load_workspace_definitions(config)
    assert [item.workspace_id for item in definitions] == ["first", "workspace-1"]
    assert definitions[0].work_dir == tmp_path / "first"
    assert definitions[1].board_path == tmp_path / "second/board.html"
    args = build_parser().parse_args(
        [
            "--listen",
            "0.0.0.0:6007",
            "--workspace-config",
            str(config),
            "--password",
            "test",
        ]
    )
    assert parse_listen(args.listen) == ("0.0.0.0", 6007)
    assert (args.workspace_config, args.password) == (str(config), "test")
    assert "--board" not in build_parser().format_help()
    with pytest.raises(ValueError):
        parse_listen("not-a-port")


@pytest.mark.parametrize("board", ["saved.board.html", False])
def test_legacy_workspace_config_restores_original_state(tmp_path, board):
    config = tmp_path / "workspaces.json"
    legacy = {"id": "saved", "work_dir": ".", "board": board}
    config.write_text(json.dumps({"workspaces": [legacy]}), encoding="utf-8")
    state_path = tmp_path / ("saved.board" if board else "workspaces.saved")
    saved_file = tmp_path / "saved.txt"
    saved_file.write_text("saved view", encoding="utf-8")
    with TestClient(create_app(make_session, state_path, enable_board=bool(board))) as browser:
        browser.post("/api/session/message", json={"prompt": "saved conversation"})
        original = wait_snapshot(
            browser,
            lambda state: state["turns"] and state["turns"][-1]["response"] == "done",
        )
        opened = browser.post("/api/views/open", json={"href": str(saved_file)}).json()
    rollout = Path(original["rollout_path"])
    original_bytes = rollout.read_bytes()
    definition = load_workspace_definitions(config)[0]
    assert definition.state_path == state_path
    assert definition.enable_board is bool(board)
    assert definition.board_path == (tmp_path / board if board else None)
    with TestClient(create_multi_workspace_app(WorkspaceRegistry([make_entry(definition)]))) as browser:
        restored = browser.get("/w/saved/api/session").json()["snapshot"]
        assert restored["rollout_path"] == original["rollout_path"]
        assert [(turn["prompt"], turn["response"]) for turn in restored["turns"]] == [
            ("saved conversation", "done")
        ]
        assert browser.get("/w/saved/api/views").json()["views"][0]["id"] == opened["view"]["id"]
    assert rollout.read_bytes() == original_bytes
    assert json.loads(config.read_text(encoding="utf-8"))["workspaces"] == [legacy]
    save_workspace_definitions(config, [definition])
    saved = json.loads(config.read_text(encoding="utf-8"))["workspaces"][0]
    assert saved == {
        "id": "saved",
        "work_dir": ".",
        "state_path": state_path.name,
        "enable_board": bool(board),
    }
    assert load_workspace_definitions(config) == [definition]


@pytest.mark.parametrize(
    "fields",
    [
        {"board": "saved.html", "state_path": "saved"},
        {"board": False, "enable_board": False},
        {"board": "saved.htm"},
        {"board": True},
        {"state_path": "saved", "enable_board": "false"},
        {"state_path": ""},
        {"state_path": False},
    ],
)
def test_workspace_config_rejects_invalid_or_ambiguous_paths(tmp_path, fields):
    config = tmp_path / "workspaces.json"
    config.write_text(
        json.dumps({"workspaces": [{"id": "saved", "work_dir": ".", **fields}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_workspace_definitions(config)


@pytest.mark.parametrize("multi", [False, True])
def test_canvas_toggle_preserves_sessions_and_file_views(tmp_path, multi):
    state_path = tmp_path / "saved.workspace"
    board = tmp_path / "saved.workspace.html"
    board.write_text("saved Canvas", encoding="utf-8")
    source = tmp_path / "saved.txt"
    source.write_text("saved file view", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"image")
    prefix = "/w/saved" if multi else ""
    original = None
    for enable_board in (True, False, True):
        if multi:
            definition = WorkspaceDefinition("saved", state_path, tmp_path, enable_board)
            app = create_multi_workspace_app(WorkspaceRegistry([make_entry(definition)]))
        else:
            app = create_app(make_session, state_path, work_dir=tmp_path, enable_board=enable_board)
        with TestClient(app) as browser:
            shell = browser.get(prefix + "/").text
            assert 'data-enable-board="{}"'.format(str(enable_board).lower()) in shell
            assert 'src="{}" title="Canvas"'.format("board" if enable_board else "about:blank") in shell
            for route in ("/board", "/api/board", "/image.png"):
                assert browser.get(prefix + route).status_code == (200 if enable_board else 404)
            if original is None:
                browser.post(prefix + "/api/session/message", json={"prompt": "keep this conversation"})
                original = wait_snapshot(
                    browser,
                    lambda state: state["turns"] and state["turns"][-1]["response"] == "done",
                    prefix + "/api/session",
                )
                opened = browser.post(
                    prefix + "/api/views/open", json={"href": str(source)}
                ).json()["view"]
            else:
                restored = browser.get(prefix + "/api/session").json()["snapshot"]
                assert restored["rollout_path"] == original["rollout_path"]
                assert [(turn["prompt"], turn["response"]) for turn in restored["turns"]] == [
                    ("keep this conversation", "done")
                ]
                assert browser.get(prefix + "/api/views").json()["views"][0]["id"] == opened["id"]
                polled = browser.get(prefix + "/api/session?workspace=true").json()
                assert polled["views"] == browser.get(prefix + "/api/views").json()["views"]
                if enable_board:
                    assert polled["board"] == browser.get(prefix + "/api/board").json()
                else:
                    assert polled["board"] is None
                view = browser.get(prefix + "/api/views/" + opened["id"]).json()
                assert view["documents"][0]["text"] == "saved file view"
    assert board.read_text(encoding="utf-8") == "saved Canvas"
    assert (tmp_path / "saved.workspace.pycodex-ws.json").is_file()
    assert (tmp_path / "saved.workspace.pycodex-views.json").is_file()


def test_dotted_state_prefixes_keep_independent_histories(tmp_path):
    for name in ("saved.one", "saved.two"):
        with TestClient(create_app(make_session, tmp_path / name, enable_board=False)) as browser:
            browser.post("/api/session/message", json={"prompt": name})
            wait_snapshot(
                browser,
                lambda state: state["turns"] and state["turns"][-1]["response"] == "done",
            )
    for name in ("saved.one", "saved.two"):
        with TestClient(create_app(make_session, tmp_path / name, enable_board=False)) as browser:
            snapshot = browser.get("/api/session").json()["snapshot"]
            assert [(turn["prompt"], turn["response"]) for turn in snapshot["turns"]] == [
                (name, "done")
            ]
    assert not (tmp_path / "saved.pycodex-ws.json").exists()


@pytest.mark.parametrize("multi", [False, True])
def test_board_routes_enforce_image_boundaries(tmp_path, multi):
    board_dir = tmp_path / "board"
    board_dir.mkdir()
    board = board_dir / "board.html"
    board.write_text('<!doctype html><img src="plot.png">', encoding="utf-8")
    image = board_dir / "plot.png"
    image.write_bytes(b"board image")
    (board_dir / "notes.txt").write_text("private notes", encoding="utf-8")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    (board_dir / "linked.png").symlink_to(outside)
    if multi:
        definition = WorkspaceDefinition("first", board.with_suffix(""), board_dir)
        app = create_multi_workspace_app(WorkspaceRegistry([make_entry(definition)]))
        prefix = "/w/first"
    else:
        app = create_app(make_session, board.with_suffix(""))
        prefix = ""
    with TestClient(app) as browser:
        assert browser.get(prefix + "/board").text == board.read_text(encoding="utf-8")
        response = browser.get(prefix + "/plot.png")
        assert response.content == b"board image"
        assert response.headers["content-type"] == "image/png"
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert browser.head(prefix + "/plot.png").content == b""
        for path in ("notes.txt", "linked.png", "%2e%2e/outside.png"):
            assert browser.get(prefix + "/" + path).status_code == 404
        assert browser.get(prefix + "/api/session").status_code == 200
        if multi:
            assert browser.get("/w/missing/api/session").status_code == 404


def test_markdown_images_use_the_open_document_directory(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    readme = docs / "README.md"
    readme.write_text("![Screenshot](preview.png)", encoding="utf-8")
    (docs / "preview.png").write_bytes(b"document image")
    (tmp_path / "preview.png").write_bytes(b"other image")
    (docs / "outside.png").symlink_to(tmp_path / "preview.png")
    with TestClient(create_app(make_session, None, enable_board=False)) as browser:
        view = browser.post("/api/views/open", json={"href": str(readme)}).json()["view"]
        base = "/api/views/" + view["id"]
        image = base + "/images/preview.png"
        response = browser.get(image)
        assert response.headers["content-type"] == "image/png"
        assert response.content == b"document image"
        assert browser.head(image).status_code == 200
        for name in ("README.md", "missing.png", "outside.png", "%2e%2e/preview.png"):
            assert browser.get(base + "/images/" + name).status_code == 404
        assert len(browser.get("/api/views").json()["views"]) == 1
        assert browser.delete(base).status_code == 200
        assert browser.get(image).status_code == 404


def test_absolute_inline_image_without_canvas_or_view_tab(tmp_path):
    from PIL import Image

    image = tmp_path / "图 #1&2+3%.png"
    Image.new("RGB", (3, 2)).save(str(image))
    disguised = tmp_path / "text.png"
    disguised.write_bytes(b"plain text")
    params = {"path": str(image)}
    with TestClient(create_app(make_session, None, password="test-password", enable_board=False)) as browser:
        assert browser.get("/api/images", params=params).status_code == 401
        assert browser.post("/login", json={"password": "test-password"}).status_code == 200
        response = browser.get("/api/images", params=params)
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content == image.read_bytes()
        assert browser.head("/api/images", params=params).headers["content-length"] == str(image.stat().st_size)
        assert browser.get("/api/images", params={"path": str(disguised)}).status_code == 400
        assert browser.get("/api/images", params={"path": "relative.png"}).status_code == 404
        assert browser.get("/api/views").json()["views"] == []


@pytest.mark.parametrize("multi", [False, True])
def test_password_protects_http_and_websocket(tmp_path, multi):
    board = tmp_path / "board.html"
    board.write_text("board", encoding="utf-8")
    if multi:
        app = create_multi_workspace_app(
            WorkspaceRegistry(
                [
                    make_entry(WorkspaceDefinition("first", board.with_suffix(""), tmp_path)),
                ]
            ),
            password="test-password",
        )
        prefix = "/w/first"
    else:
        app = create_app(make_session, board.with_suffix(""), password="test-password")
        prefix = ""
    with TestClient(app) as browser:
        target = prefix + "/?session=saved&view=chat"
        response = browser.get(target)
        assert response.status_code == 200
        assert len(response.history) == 1
        assert response.history[0].status_code == 303
        assert "<h1>Log in to pycodex workspace</h1>" in response.text
        assert "<code>http://testserver/</code>" in response.text
        login_url = response.history[0].headers["location"]
        assert browser.get(prefix + "/api/session").status_code == 401
        assert browser.post(
            prefix + "/api/sessions/missing/read", json={"final_id": "final"}
        ).status_code == 401
        assert browser.post(login_url, json={"password": "wrong"}).status_code == 401
        with pytest.raises(WebSocketDisconnect):
            with browser.websocket_connect(prefix + "/ws/session"):
                pass
        response = browser.post(login_url, json={"password": "test-password"})
        assert response.status_code == 200
        assert response.json() == {"ok": True, "redirect": target}
        assert browser.get(response.json()["redirect"]).status_code == 200
        assert browser.get(prefix + "/board").status_code == 200
        assert browser.get(prefix + "/api/session").status_code == 200
        with browser.websocket_connect(prefix + "/ws/session") as websocket:
            assert websocket.receive_json()["type"] == "hello"
            websocket.send_json({"type": "ping"})
            assert websocket.receive_json()["type"] == "pong"


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("password", [None, "test-password"])
def test_workspace_websocket_rejects_cross_origin(tmp_path, multi, password):
    if multi:
        app = create_multi_workspace_app(
            WorkspaceRegistry([
                make_entry(WorkspaceDefinition("first", tmp_path / "state", tmp_path)),
            ]),
            password=password,
        )
        prefix = "/w/first"
    else:
        app = create_app(make_session, None, password=password)
        prefix = ""
    with TestClient(app) as browser:
        if password:
            assert browser.post("/login", json={"password": password}).status_code == 200
        for origin in (
            "https://outside.example",
            "http://testserver:6007",
            "https://testserver",
            "null",
            "",
        ):
            with pytest.raises(WebSocketDisconnect) as rejected:
                with browser.websocket_connect(
                    prefix + "/ws/session", headers={"Origin": origin},
                ):
                    pass
            assert rejected.value.code == 1008
        assert browser.get(prefix + "/api/session").json()["snapshot"]["turns"] == []


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("scheme, host, origin", [
    ("ws", "127.0.0.1:6007", "http://127.0.0.1:6007"),
    ("ws", "LOCALHOST:80", "http://localhost"),
    ("wss", "router.example:443", "https://router.example"),
    ("wss", "[::1]:8443", "https://[::1]:8443"),
    ("ws", "testserver", None),
])
def test_workspace_websocket_accepts_its_origin(tmp_path, multi, scheme, host, origin):
    if multi:
        app = create_multi_workspace_app(WorkspaceRegistry([
            make_entry(WorkspaceDefinition("first", tmp_path / "state", tmp_path)),
        ]))
        prefix = "/w/first"
    else:
        app = create_app(make_session, None)
        prefix = ""
    headers = {"Host": host}
    if origin is not None:
        headers["Origin"] = origin
    with TestClient(app) as browser:
        with browser.websocket_connect(
            scheme + "://testserver" + prefix + "/ws/session?session_id=",
            headers=headers,
        ) as websocket:
            assert websocket.receive_json()["type"] == "hello"
            websocket.send_json({"type": "ping"})
            assert websocket.receive_json()["type"] == "pong"


@pytest.mark.parametrize("multi", [False, True])
def test_workspace_json_body_validation(tmp_path, multi):
    if multi:
        registry = WorkspaceRegistry([
            make_entry(WorkspaceDefinition("first", tmp_path / "state", tmp_path, False)),
        ])
        app = create_multi_workspace_app(registry, password="test-password")
        prefix = "/w/first"
    else:
        app = create_app(make_session, None, password="test-password")
        prefix = ""
    with TestClient(app) as browser:
        invalid_bodies = [
            (b"", "application/json"),
            (b'{"password":"request-body-marker"', "application/json"),
            (b"[]", "application/json"),
            (b"null", "application/json"),
            (b'"text"', "application/json"),
            (b"1", "application/json"),
            (b"{}", "text/plain"),
            (b"{}", None),
        ]
        endpoints = [
            "/login", prefix + "/api/views/open", prefix + "/api/session/message",
            prefix + "/api/sessions/missing/read",
        ]
        if multi:
            endpoints.append("/api/workspaces")
        for endpoint in endpoints:
            for body, media_type in invalid_bodies:
                headers = {} if media_type is None else {"Content-Type": media_type}
                response = browser.post(endpoint, data=body, headers=headers)
                assert response.status_code == 422, (endpoint, body, media_type)
                assert "detail" in response.json()
                assert "request-body-marker" not in response.text
            if endpoint == "/login":
                response = browser.post(
                    "/login",
                    data=b'{"password":"test-password"}',
                    headers={"Content-Type": "application/vendor+json; charset=utf-8"},
                )
                assert response.status_code == 200
        assert browser.get(prefix + "/api/session").json()["snapshot"]["turns"] == []
        assert browser.get(prefix + "/api/views").json() == {"views": []}
        if multi:
            assert len(registry.list_workspaces()) == 1


@pytest.mark.parametrize("multi", [False, True])
def test_login_limits_body_without_limiting_messages(tmp_path, multi):
    if multi:
        app = create_multi_workspace_app(
            WorkspaceRegistry([
                make_entry(WorkspaceDefinition("first", tmp_path / "state", tmp_path)),
            ]),
            password="test-password",
        )
        prefix = "/w/first"
    else:
        app = create_app(make_session, None, password="test-password")
        prefix = ""
    body = b'{"password":"test-password"}'
    at_limit = body + b" " * (4096 - len(body))
    multibyte_body = json.dumps(
        {"password": "test-password", "padding": "é" * 2048}, ensure_ascii=False,
    ).encode("utf-8")
    with TestClient(app) as browser:
        for oversized in (at_limit + b" ", b"[" * 4097, multibyte_body):
            response = browser.post(
                "/login", content=oversized,
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 413
            assert response.headers["connection"] == "close"
            assert "set-cookie" not in response.headers
        assert browser.post(
            "/login", content=at_limit,
            headers={"Content-Type": "application/json"},
        ).status_code == 200
        prompt = "message body " * 1024 + "end"
        response = browser.post(
            prefix + "/api/session/message", json={"prompt": prompt},
        )
        assert response.status_code == 200
        snapshot = wait_snapshot(
            browser,
            lambda state: state["turns"] and state["turns"][-1]["status"] == "completed",
            path=prefix + "/api/session",
        )
        assert snapshot["turns"][-1]["prompt"] == prompt


@pytest.mark.parametrize("multi", [False, True])
def test_workspace_http_errors_remain_json(tmp_path, multi):
    if multi:
        app = create_multi_workspace_app(WorkspaceRegistry([
            make_entry(WorkspaceDefinition("first", tmp_path / "state", tmp_path, False)),
        ]))
        prefix = "/w/first"
    else:
        app = create_app(make_session, None)
        prefix = ""
    with TestClient(app) as browser:
        response = browser.get(
            prefix + "/api/session", params={"session_id": "missing"}
        )
        assert response.status_code == 404
        assert response.json() == {"detail": "session not found"}
        assert browser.post(prefix + "/api/sessions").status_code == 200
        response = browser.delete(prefix + "/api/sessions/missing")
        assert response.status_code == 404
        assert response.json() == {"detail": "session not found"}
        response = browser.options(prefix + "/api/session/message")
        assert response.status_code == 405
        assert response.json() == {"detail": "Method Not Allowed"}
        assert response.headers["allow"] == "POST"
        if multi:
            response = browser.get("/w/missing/api/session")
            assert response.status_code == 404
            assert response.json() == {"detail": "workspace not found"}


@pytest.mark.parametrize(
    "target",
    [None, "https://example.com", "//example.com", "/\\example.com", "/\t/example.com"],
)
def test_login_redirect_stays_on_server(target):
    with TestClient(
        create_app(make_session, None, password="test-password")
    ) as browser:
        response = browser.post(
            "/login",
            params={} if target is None else {"next": target},
            json={"password": "test-password"},
        )
        assert response.status_code == 200
        assert response.json()["redirect"] == "/"


def test_workspace_registry_crud_and_duplicate_state_path(tmp_path):
    config = tmp_path / "workspaces.json"
    registry = WorkspaceRegistry([], config_path=config, entry_factory=make_entry)
    with TestClient(create_multi_workspace_app(registry)) as browser:
        added = browser.post(
            "/api/workspaces",
            json={
                "name": "alpha",
                "dir": "repos/alpha",
                "state_path": "boards/alpha",
            },
        )
        assert added.status_code == 200
        assert (tmp_path / "repos/alpha").is_dir()
        duplicate = browser.post(
            "/api/workspaces",
            json={
                "name": "beta",
                "dir": "repos/beta",
                "state_path": "boards/alpha",
                "enable_board": False,
            },
        )
        assert duplicate.status_code == 400
        assert "state_path already exists" in duplicate.json()["error"]
        generated = browser.post("/api/workspaces", json={"dir": "repos/generated"})
        assert generated.status_code == 200
        workspace = generated.json()["workspace"]
        assert workspace["id"]
        generated_state = Path(workspace["state_path"])
        assert generated_state.parent == (Path.home() / ".pycodex" / "workspaces").resolve()
        assert generated_state.name.startswith("pcws-")
        assert workspace["board_path"] == workspace["state_path"] + ".html"
        assert workspace["enable_board"] is True
        assert (
            "Canvas pending" in browser.get("/w/{}/board".format(workspace["id"])).text
        )
        sw = browser.get("/w/alpha/sw.js")
        assert sw.status_code == 200
        assert "notificationclick" in sw.text
        manifest = browser.get("/w/alpha/manifest.webmanifest")
        assert manifest.status_code == 200
        assert manifest.json()["display"] == "standalone"
        assert browser.get("/w/alpha/").status_code == 200
        assert browser.delete("/api/workspaces/alpha").status_code == 200
        assert browser.get("/w/alpha/api/session").status_code == 404
    definitions = load_workspace_definitions(config)
    assert len(definitions) == 1
    assert definitions[0].workspace_id == workspace["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("compat_api", ["chat_completions", "messages", "gemini"])
async def test_workspace_selects_compat_transport_per_profile(tmp_path, monkeypatch, compat_api):
    from types import SimpleNamespace

    config = tmp_path / "config.toml"
    config.write_text(
        'model = "base"\nmodel_provider = "proxy"\n'
        '[model_providers.proxy]\nbase_url = "https://example.invalid/v1"\n'
        '[profiles.selected]\nmodel = "selected-model"\n'
        'compat_api = "{}"\n'.format(compat_api), encoding="utf-8",
    )
    launches = []

    def launch(*args, **kwargs):
        launches.append(kwargs["outcomming_api"])
        return SimpleNamespace(base_url="http://127.0.0.1:18083/v1", stop=lambda: None)

    monkeypatch.setattr("pycodex.bootstrap.launch_chat_completion_compat_server", launch)
    args = build_parser().parse_args(["--config", str(config), "--toolset"])
    for flag in ("--use-chat-completion", "--use-messages", "--use-gemini"):
        with pytest.raises(SystemExit):
            build_parser().parse_args([flag])
    assert build_parser().parse_args(["--vllm-endpoint", "http://localhost:8000"]).vllm_endpoint == "http://localhost:8000"
    entry = _build_workspace_entry(WorkspaceDefinition("test", None, tmp_path, False), args)
    try:
        await entry.manager.start()
        assert launches == []
        await entry.manager.create_session(profile="selected")
        assert launches == [compat_api]
        await entry.manager.create_session()
        assert launches == [compat_api]
    finally:
        await entry.manager.close()


@pytest.mark.parametrize("toolset", [["exec_command", "apply_patch"], []])
@pytest.mark.parametrize("state_path", [None, "workspaces.alpha"])
def test_boardless_workspace_preserves_context_and_tools(
    tmp_path, monkeypatch, toolset, state_path
):
    config = tmp_path / "workspaces.json"
    model_config = tmp_path / "model.toml"
    model_config.write_text('model = "test"\n', encoding="utf-8")
    model = ScriptedModelClient([ModelResponse([AssistantMessage("done")])])
    monkeypatch.setattr("workspace_server.sessions.build_model", lambda config, **kwargs: ModelBootstrapResult(model))
    args = build_parser().parse_args(
        [
            "--workspace-config",
            str(config),
            "--config",
            str(model_config),
            "--system-prompt",
            "Fix the task.",
            "--toolset",
        ]
        + toolset
    )
    registry = WorkspaceRegistry(
        [],
        config_path=config,
        entry_factory=lambda definition, persist_callback: _build_workspace_entry(
            definition,
            args,
            persist_callback,
        ),
    )
    with TestClient(create_multi_workspace_app(registry)) as browser:
        response = browser.post(
            "/api/workspaces",
            json={
                "name": "alpha",
                "dir": "repo",
                "state_path": state_path,
                "enable_board": False,
            },
        )
        assert response.status_code == 200
        assert response.json()["workspace"]["board_path"] == ""
        saved_prefix = response.json()["workspace"]["state_path"]
        alpha_id = response.json()["workspace"]["sessions"][0]["id"]
        browser.post("/w/alpha/api/session/message", json={"prompt": "fix"})
        state = wait_snapshot(
            browser,
            lambda state: state["turns"] and state["turns"][-1]["response"] == "done",
            "/w/alpha/api/session",
        )
    prompt = model.prompts[0]
    assert prompt.base_instructions == "Fix the task."
    assert str(tmp_path / "repo") in repr(prompt.input)
    assert "Current workspace Canvas file:" not in repr(prompt.input)
    assert [tool.name for tool in prompt.tools] == toolset
    assert load_workspace_definitions(config)[0].board_path is None
    store = WorkspaceStateStore(Path(saved_prefix + ".pycodex-ws.json"))
    assert store.load_tabs() == [
        {"id": alpha_id, "title": "fix", "rollout_path": state["rollout_path"], "cwd": str(tmp_path / "repo"), "profile": None}
    ]
    restored_registry = WorkspaceRegistry(
        [
            _build_workspace_entry(definition, args)
            for definition in load_workspace_definitions(config)
        ],
        config_path=config,
    )
    with TestClient(create_multi_workspace_app(restored_registry)) as browser:
        restored_payload = browser.get("/w/alpha/api/session").json()
        assert restored_payload["session_id"] == alpha_id
        restored = restored_payload["snapshot"]
        assert restored["title"] == "fix"
        assert [
            (turn["prompt"], turn["response"]) for turn in restored["turns"]
        ] == [("fix", "done")]
    assert len(model.prompts) == 1


@pytest.mark.parametrize("explicit_title", [False, True])
@pytest.mark.parametrize("threaded", [False, True])
def test_sessions_persist_titles_and_restore_history(
    tmp_path, explicit_title, threaded
):
    board = tmp_path / "board.html"
    board.write_text("unchanged board", encoding="utf-8")
    store = WorkspaceStateStore(board.with_suffix(".pycodex-ws.json"))

    def session_factory():
        if threaded:
            return ThreadedWorkspaceInteractiveSession(
                make_session, asyncio.get_running_loop()
            )
        return make_session()

    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        first_id = browser.get("/api/sessions").json()["sessions"][0]["id"]
        browser.post(
            "/api/session/message",
            json={"session_id": first_id, "prompt": "saved prompt"},
        )
        state = wait_snapshot(
            browser,
            lambda item: item["turns"] and item["turns"][-1]["response"] == "done",
        )
        assert store.load_tabs() == [
            {"id": first_id, "title": "saved prompt", "rollout_path": state["rollout_path"], "cwd": str(Path.cwd()), "profile": None}
        ]
        if explicit_title:
            response = browser.post(
                "/api/session/message",
                json={"session_id": first_id, "prompt": "/title saved"},
            )
            assert response.status_code == 200
        second_id = browser.post("/api/sessions").json()["session_id"]
        assert len(browser.get("/api/sessions").json()["sessions"]) == 2
        assert browser.delete("/api/sessions/" + second_id).status_code == 200
        assert browser.delete("/api/sessions/" + first_id).status_code == 400
    assert board.read_text(encoding="utf-8") == "unchanged board"
    title = "saved" if explicit_title else "saved prompt"
    assert store.load_tabs() == [
        {"id": first_id, "title": title, "rollout_path": state["rollout_path"], "cwd": str(Path.cwd()), "profile": None}
    ]
    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        restored_resp = browser.get("/api/session").json()
        assert restored_resp["session_id"] == first_id
        restored = restored_resp["snapshot"]
        assert restored["title"] == title
        assert [(turn["prompt"], turn["response"]) for turn in restored["turns"]] == [
            ("saved prompt", "done")
        ]
        assert (
            browser.post(
                "/api/session/message", json={"prompt": "/resume 1"}
            ).status_code
            == 200
        )
        assert len(browser.get("/api/session").json()["snapshot"]["turns"]) == 1


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("continue_after_error", [False, True])
def test_workspace_rejects_fork_and_restores_original_session(tmp_path, threaded, continue_after_error):
    board = tmp_path / "board.html"
    store = WorkspaceStateStore(board.with_suffix(".pycodex-ws.json"))

    def session_factory():
        if threaded:
            return ThreadedWorkspaceInteractiveSession(
                make_session, asyncio.get_running_loop()
            )
        return make_session()

    def send(browser, prompt):
        response = browser.post("/api/session/message", json={"prompt": prompt})
        assert response.status_code == 200
        return response.json()["snapshot"]

    def wait_reply(browser, prompt):
        return wait_snapshot(
            browser,
            lambda state: any(
                turn["prompt"] == prompt and turn["response"] == "done"
                for turn in state["turns"]
            ),
        )

    def conversation(state):
        return [
            (turn["prompt"], turn["response"])
            for turn in state["turns"]
            if turn["kind"] != "control"
        ]

    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        first_id = browser.get("/api/session").json()["session_id"]
        send(browser, "saved prompt")
        state = wait_reply(browser, "saved prompt")
        original_path = Path(state["rollout_path"])
        original_bytes = original_path.read_bytes()
        send(browser, "/title saved")
        state = send(browser, "/fork")
        assert state["turns"][-1]["error"] == "Unknown command: /fork"
        assert Path(state["rollout_path"]) == original_path
        assert original_path.read_bytes() == original_bytes
        if continue_after_error:
            send(browser, "after error")
            wait_reply(browser, "after error")

    expected = [("saved prompt", "done")]
    if continue_after_error:
        expected.append(("after error", "done"))
    assert store.load_tabs() == [
        {"id": first_id, "title": "saved", "rollout_path": str(original_path), "cwd": str(Path.cwd()), "profile": None}
    ]

    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        state = browser.get("/api/session").json()["snapshot"]
        assert state["title"] == "saved"
        assert conversation(state) == expected
        restored_path = Path(state["rollout_path"])
        assert restored_path == original_path
        send(browser, "after restart")
        assert conversation(wait_reply(browser, "after restart")) == expected + [
            ("after restart", "done")
        ]

    assert original_path.read_bytes().startswith(original_bytes)
    assert store.load_tabs() == [
        {"id": first_id, "title": "saved", "rollout_path": str(restored_path), "cwd": str(Path.cwd()), "profile": None}
    ]


@pytest.mark.parametrize("threaded", [False, True])
def test_empty_workspace_tabs_survive_restart(tmp_path, threaded):
    board = tmp_path / "board.html"
    store = WorkspaceStateStore(board.with_suffix(".pycodex-ws.json"))

    def empty_tab(tab_id):
        return {"id": tab_id, "title": "", "rollout_path": "", "cwd": str(Path.cwd()), "profile": None}

    def session_factory():
        if threaded:
            return ThreadedWorkspaceInteractiveSession(
                make_session, asyncio.get_running_loop()
            )
        return make_session()

    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        first_id = browser.get("/api/sessions").json()["sessions"][0]["id"]
        assert store.load_tabs() == [empty_tab(first_id)]
        second_id = browser.post("/api/sessions").json()["session_id"]
        third_id = browser.post("/api/sessions").json()["session_id"]
        assert store.load_tabs() == [empty_tab(first_id), empty_tab(second_id), empty_tab(third_id)]
        assert browser.delete("/api/sessions/" + second_id).status_code == 200
        assert store.load_tabs() == [empty_tab(first_id), empty_tab(third_id)]
        snapshot = browser.get(
            "/api/session", params={"session_id": first_id}
        ).json()["snapshot"]
        assert not Path(snapshot["rollout_path"]).exists()

    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        tabs = browser.get("/api/sessions").json()["sessions"]
        assert [tab["id"] for tab in tabs] == [first_id, third_id]
        assert store.load_tabs() == [empty_tab(first_id), empty_tab(third_id)]
        for tab in tabs:
            snapshot = browser.get(
                "/api/session", params={"session_id": tab["id"]}
            ).json()["snapshot"]
            assert snapshot["title"] == ""
            assert not snapshot["turns"]
            assert not Path(snapshot["rollout_path"]).exists()


def test_titled_empty_workspace_tab_survives_restart(tmp_path):
    board = tmp_path / "board.html"
    store = WorkspaceStateStore(board.with_suffix(".pycodex-ws.json"))
    with TestClient(create_app(make_session, board.with_suffix(""))) as browser:
        tab_id = browser.get("/api/session").json()["session_id"]
        response = browser.post("/api/session/message", json={"prompt": "/title empty"})
        assert response.status_code == 200
        path = Path(response.json()["snapshot"]["rollout_path"])
        assert not path.exists()
    assert store.load_tabs() == [{"id": tab_id, "title": "empty", "rollout_path": "", "cwd": str(Path.cwd()), "profile": None}]

    with TestClient(create_app(make_session, board.with_suffix(""))) as browser:
        state = browser.get("/api/session").json()["snapshot"]
        assert state["title"] == "empty"
        assert not state["turns"]
        browser.post("/api/session/message", json={"prompt": "first prompt"})
        state = wait_snapshot(
            browser,
            lambda item: item["turns"] and item["turns"][-1]["response"] == "done",
        )
    assert store.load_tabs() == [
        {"id": tab_id, "title": "empty", "rollout_path": state["rollout_path"], "cwd": str(Path.cwd()), "profile": None}
    ]


@pytest.mark.parametrize("threaded", [False, True])
def test_session_directories_are_independent_and_restored(tmp_path, threaded):
    original = Path.cwd()
    target = tmp_path / "other project"
    target.mkdir()
    (tmp_path / "file.txt").write_text("default", encoding="utf-8")
    (target / "file.txt").write_text("changed", encoding="utf-8")
    state_path = tmp_path / "board"
    store = WorkspaceStateStore(tmp_path / "board.pycodex-ws.json")
    # Older state files have no cwd; these sessions inherit the workspace default.
    store.save_tabs([{"title": "saved", "rollout_path": ""}])

    def factory():
        if threaded:
            return ThreadedWorkspaceInteractiveSession(
                lambda: make_session(cwd=tmp_path), asyncio.get_running_loop()
            )
        return make_session(cwd=tmp_path)

    with TestClient(create_app(factory, state_path, work_dir=tmp_path)) as browser:
        first = browser.get("/api/sessions").json()["sessions"][0]
        assert first["cwd"] == str(tmp_path)
        response = browser.post("/api/session/message", json={
            "session_id": first["id"], "prompt": "/cd other project",
        })
        assert response.status_code == 200
        assert response.json()["snapshot"]["cwd"] == str(target)
        second_id = browser.post("/api/sessions").json()["session_id"]
        assert [s["cwd"] for s in browser.get("/api/sessions").json()["sessions"]] == [
            str(target), str(tmp_path),
        ]
        views = []
        for identity, text in [(first["id"], "changed"), (second_id, "default")]:
            response = browser.post("/api/views/open", json={
                "href": "file.txt", "session_id": identity,
            })
            assert response.status_code == 200
            view = response.json()["view"]
            assert view["documents"][0]["text"] == text
            views.append(view["id"])
        assert views[0] != views[1]
        assert browser.post("/api/views/open", json={
            "href": "file.txt", "session_id": "missing",
        }).status_code == 404
        assert browser.post("/api/views/open", json={
            "href": "file.txt", "session_id": [],
        }).status_code == 400
        # Keep one empty session and one recorded session across restart.
        browser.post("/api/session/message", json={
            "session_id": second_id, "prompt": "hello",
        })
        wait_snapshot(browser, lambda s: s["turns"] and s["turns"][-1]["response"] == "done",
                      "/api/session?session_id=" + second_id)
    assert [tab["cwd"] for tab in store.load_tabs()] == [str(target), str(tmp_path)]
    assert store.load_tabs()[0]["rollout_path"] == ""
    assert store.load_tabs()[1]["rollout_path"]
    with TestClient(create_app(factory, state_path, work_dir=tmp_path)) as browser:
        sessions = browser.get("/api/sessions").json()["sessions"]
        assert [tab["cwd"] for tab in sessions] == [str(target), str(tmp_path)]
        for tab in sessions:
            snapshot = browser.get("/api/session", params={"session_id": tab["id"]}).json()["snapshot"]
            assert snapshot["cwd"] == tab["cwd"]
    assert Path.cwd() == original


@pytest.mark.parametrize("command", ["/title saved prompt", "/resume 1"])
def test_workspace_explicit_save_keeps_unchanged_state(tmp_path, command):
    board = tmp_path / "board.html"
    store = WorkspaceStateStore(board.with_suffix(".pycodex-ws.json"))
    with TestClient(create_app(make_session, board.with_suffix(""))) as browser:
        tab_id = browser.get("/api/session").json()["session_id"]
        browser.post("/api/session/message", json={"prompt": "saved prompt"})
        state = wait_snapshot(
            browser, lambda s: s["turns"] and s["turns"][-1]["response"] == "done"
        )
        assert store.load_tabs() == [
            {"id": tab_id, "title": "saved prompt", "rollout_path": state["rollout_path"], "cwd": str(Path.cwd()), "profile": None}
        ]
        response = browser.post("/api/session/message", json={"prompt": command})
        assert response.status_code == 200
    assert store.load_tabs() == [
        {"id": tab_id, "title": "saved prompt", "rollout_path": state["rollout_path"], "cwd": str(Path.cwd()), "profile": None}
    ]


@pytest.mark.parametrize("next_input", ["/compact", "failed turn"])
def test_workspace_keeps_recorded_target_after_compact_or_failure(tmp_path, next_input):
    board = tmp_path / "board.html"
    store = WorkspaceStateStore(board.with_suffix(".pycodex-ws.json"))

    def respond(prompt, count):
        if count == 2 and next_input == "failed turn":
            raise RuntimeError("offline model failure")
        return ModelResponse([AssistantMessage("done")])

    def session_factory():
        return make_session(ScriptedModelClient(response_factory=respond))

    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        tab_id = browser.get("/api/session").json()["session_id"]
        browser.post("/api/session/message", json={"prompt": "saved prompt"})
        state = wait_snapshot(
            browser, lambda s: s["turns"] and s["turns"][-1]["response"] == "done"
        )
        original_path = Path(state["rollout_path"])
        browser.post("/api/session/message", json={"prompt": "/title saved"})
        browser.post("/api/session/message", json={"prompt": next_input})
        if next_input == "failed turn":
            wait_snapshot(browser, lambda s: s["turns"][-1]["status"] == "error")
    assert original_path.is_file()
    assert store.load_tabs() == [{"id": tab_id, "title": "saved", "rollout_path": str(original_path), "cwd": str(Path.cwd()), "profile": None}]
    with TestClient(create_app(session_factory, board.with_suffix(""))) as browser:
        assert browser.get("/api/session").json()["snapshot"]["rollout_path"] == str(
            original_path
        )


@pytest.mark.asyncio
async def test_workspace_close_persists_session_after_stopping_turn(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def respond(prompt, count):
        if count == 2:
            entered.set()
            await release.wait()
        return ModelResponse([AssistantMessage("done")])

    session = make_session(ScriptedModelClient(response_factory=respond))
    board = tmp_path / "board.html"
    manager = WorkspaceSessionManager(lambda: session, board.with_suffix(""))
    await manager.start()
    tab_id = manager.list_sessions()[0]["id"]
    first = await session.runtime.submit_input("first")
    await first.future
    await session.submit("/title saved")
    rollout_path = session.runtime.agent.session_file_path
    second = await session.runtime.submit_input("second")
    await entered.wait()
    closing = asyncio.create_task(manager.close())
    try:
        await asyncio.sleep(0)
        assert not closing.done()
    finally:
        release.set()
        await closing
    with pytest.raises(SubmissionInterrupted):
        await second.future
    assert WorkspaceStateStore(board.with_suffix(".pycodex-ws.json")).load_tabs() == [
        {"id": tab_id, "title": "saved", "rollout_path": str(rollout_path), "cwd": str(Path.cwd()), "profile": None}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contents",
    ["", "{}", '{"tabs": {}}', '{"tabs": [{"title": "saved"}]}'],
)
async def test_invalid_workspace_state_fails_without_replacing_history(tmp_path, contents):
    path = tmp_path / "saved.pycodex-ws.json"
    path.write_text(contents, encoding="utf-8")
    manager = WorkspaceSessionManager(make_session, tmp_path / "saved")
    with pytest.raises((ValueError, KeyError)):
        await manager.start()
    assert not manager.list_sessions()
    assert path.read_text(encoding="utf-8") == contents


@pytest.mark.asyncio
async def test_workspace_missing_saved_directory_fails_without_rewriting_state(tmp_path):
    session = make_session(cwd=tmp_path)
    store = WorkspaceStateStore(tmp_path / "saved.pycodex-ws.json")
    tabs = [{"title": "", "rollout_path": "", "cwd": str(tmp_path / "missing")}]
    store.save_tabs(tabs)
    manager = WorkspaceSessionManager(lambda: session, tmp_path / "saved")
    with pytest.raises(FileNotFoundError):
        await manager.start()
    assert session.runtime.agent.is_shutdown
    assert not manager.list_sessions()
    assert store.load_tabs() == tabs


@pytest.mark.asyncio
async def test_workspace_missing_restore_path_still_fails_and_closes_session(tmp_path):
    session = make_session()
    board = tmp_path / "board.html"
    missing_path = str(tmp_path / "missing-rollout.jsonl")
    WorkspaceStateStore(board.with_suffix(".pycodex-ws.json")).save_tabs(
        [{"title": "saved", "rollout_path": missing_path}]
    )
    manager = WorkspaceSessionManager(lambda: session, board.with_suffix(""))
    with pytest.raises(FileNotFoundError):
        await manager.start()
    assert session.runtime.agent.is_shutdown
    assert not manager.list_sessions()


@pytest.mark.asyncio
async def test_workspace_failed_restore_keeps_the_full_saved_tab_list(
    tmp_path, monkeypatch
):
    session = await make_session().start()
    try:
        receipt = await session.runtime.submit_input("saved prompt")
        await receipt.future
        rollout_path = session.runtime.agent.session_file_path
    finally:
        await session.close()
    monkeypatch.chdir(rollout_path.parent)
    board = tmp_path / "board.html"
    store = WorkspaceStateStore(board.with_suffix(".pycodex-ws.json"))
    tabs = [
        {"title": "", "rollout_path": ""},
        {"title": "saved", "rollout_path": rollout_path.name},
        {"title": "missing", "rollout_path": str(tmp_path / "missing.jsonl")},
    ]
    store.save_tabs(tabs)
    manager = WorkspaceSessionManager(make_session, board.with_suffix(""))
    try:
        with pytest.raises(FileNotFoundError):
            await manager.start()
        assert store.load_tabs() == tabs
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_workspace_rejects_legacy_pending_fork_without_replacing_state(tmp_path):
    path = tmp_path / "saved.pycodex-ws.json"
    contents = json.dumps({"tabs": [{
        "title": "saved", "rollout_path": str(tmp_path / "source.jsonl"), "fork": True,
    }]})
    path.write_text(contents, encoding="utf-8")
    manager = WorkspaceSessionManager(make_session, tmp_path / "saved")
    with pytest.raises(ValueError, match="fork"):
        await manager.start()
    assert path.read_text(encoding="utf-8") == contents
    assert not manager.list_sessions()


@pytest.mark.parametrize("old_turns,pretty", [(1, False), (85, True)])
def test_workspace_resume_hides_compact_handoff_and_keeps_real_reply(
    tmp_path, old_turns, pretty
):
    prompts = ["original prompt"] + [
        "old " + str(index) for index in range(old_turns - 1)
    ]
    model = ScriptedModelClient(
        [ModelResponse([AssistantMessage("old answer")]) for _ in prompts]
        + [
            ModelResponse([AssistantMessage("handoff summary")]),
            ModelResponse([AssistantMessage("continued answer")]),
        ]
    )
    session_id = uuid7_string()
    source = make_agent(
        model,
        ToolRegistry(),
        ContextConfig(),
        session_file_path=rollout_path_for_session(resolve_codex_home(), session_id),
        session_id=session_id,
    )
    for prompt in prompts:
        source.ask(prompt)
    asyncio.run(source.compact())
    asyncio.run(source.run_turn([]))
    source.shutdown()
    if pretty:
        path = source.session_file_path
        entries = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        path.write_text(
            "\n".join(json.dumps(entry, indent=2) for entry in entries)
            + '\n{"type":"unfinished"',
            encoding="utf-8",
        )

    expected = [(prompt, "old answer") for prompt in prompts] + [
        ("", ""),
        ("", "continued answer"),
    ]
    next_model = ScriptedModelClient([ModelResponse([AssistantMessage("done")])])
    with TestClient(create_app(lambda: make_session(next_model), None)) as browser:
        response = browser.post("/api/session/message", json={"prompt": "/resume 1"})
        assert response.status_code == 200
        restored = browser.get("/api/session").json()["snapshot"]
        assert restored["title"] == "original prompt"
        assert [
            (turn["prompt"], turn["response"]) for turn in restored["turns"]
        ] == expected[-80:]
        assert restored["turns"][-2]["kind"] == "compaction"
        assert (
            browser.post(
                "/api/session/message", json={"prompt": "next prompt"}
            ).status_code
            == 200
        )
        state = wait_snapshot(
            browser, lambda item: item["turns"][-1]["response"] == "done"
        )
        assert [
            (turn["prompt"], turn["response"]) for turn in state["turns"]
        ] == (expected + [("next prompt", "done")])[-80:]
        assert [
            item.text
            for item in next_model.prompts[-1].input
            if isinstance(item, UserMessage)
        ] == ["next prompt"]


@pytest.mark.asyncio
async def test_manual_compact_keeps_existing_web_conversation():
    session = await make_session(
        ScriptedModelClient(
            [
                ModelResponse([AssistantMessage("answer")]),
                ModelResponse([AssistantMessage("hidden summary")]),
            ]
        )
    ).start()
    try:
        receipt = await session.runtime.submit_input("question")
        await receipt.future
        receipt = await session.runtime.submit_input("/compact")
        await receipt.future
        assert [
            (turn["kind"], turn["prompt"], turn["response"])
            for turn in session.snapshot()["turns"]
        ] == [("assistant", "question", "answer"), ("compaction", "", "")]
    finally:
        await session.close()


@pytest.mark.parametrize("multi", [False, True])
def test_recent_session_poll_limits_summaries_without_losing_old_sessions(tmp_path, multi):
    manager = WorkspaceSessionManager(lambda: make_session(cwd=tmp_path))
    if multi:
        app = create_multi_workspace_app(WorkspaceRegistry([WorkspaceEntry(
            WorkspaceDefinition("test", tmp_path / "state", tmp_path, False), manager,
        )]))
    else:
        app = create_app(manager, None, work_dir=tmp_path, enable_board=False)
    prefix = "/w/test" if multi else ""
    path = prefix + "/api/session"
    with TestClient(app) as browser:
        first = browser.get(path).json()["session_id"]
        old = browser.post(prefix + "/api/sessions").json()["session_id"]
        for index in range(22):
            browser.post(prefix + "/api/sessions", json={"title": "New " + str(index)})
        assert browser.post(path + "/message", json={
            "session_id": first, "prompt": "Recent activity in an old tab",
        }).status_code == 200
        snapshot = wait_snapshot(
            browser, lambda state: state["turns"] and state["turns"][-1]["status"] == "completed",
            path + "?session_id=" + first,
        )
        full = browser.get(prefix + "/api/sessions").json()["sessions"]
        assert len(full) == 24
        assert len(browser.get(path).json()["sessions"]) == 24
        expected = sorted(full, key=lambda row: (row["last_user_at"], row["id"]), reverse=True)
        recent = browser.get(path, params={"recent": "true"}).json()
        assert recent["session_id"] == first
        assert recent["sessions"] == expected[:20]
        assert recent["workspace_running"] is False
        assert 0 < recent["sessions"][0]["last_user_at"] <= recent["sessions"][0]["last_message_at"]
        selected = browser.get(path, params={"recent": "true", "session_id": old}).json()
        assert selected["sessions"][:19] == expected[:19]
        assert selected["sessions"][19]["id"] == selected["session_id"] == old
        assert selected["snapshot"]["turns"] == []
        assert len(browser.get(prefix + "/api/sessions").json()["sessions"]) == 24


def test_session_list_uses_lightweight_summary(monkeypatch):
    def build():
        session = make_session()

        def no_snapshot():
            raise AssertionError("list should not build a full transcript")

        monkeypatch.setattr(session, "snapshot", no_snapshot)
        return session

    with TestClient(create_app(build, None)) as browser:
        response = browser.get("/api/sessions")
        assert response.status_code == 200
        assert response.json()["sessions"][0]["turn_count"] == 0


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_unread_is_shared_and_old_read_cannot_clear_new_final(tmp_path, multi, failure):
    def respond(prompt, count):
        if failure:
            raise RuntimeError("same error")
        return ModelResponse([AssistantMessage("same reply")])

    model = ScriptedModelClient(response_factory=respond)
    manager = WorkspaceSessionManager(lambda: make_session(model), tmp_path / "state")
    if multi:
        app = create_multi_workspace_app(WorkspaceRegistry([
            WorkspaceEntry(WorkspaceDefinition("first", tmp_path / "state", tmp_path), manager),
        ]))
        prefix = "/w/first"
    else:
        app = create_app(manager, tmp_path / "state")
        prefix = ""
    with TestClient(app) as desktop:
        # A second client shares the running app without starting its lifespan again.
        phone = TestClient(app)
        try:
            assert not desktop.get(prefix + "/api/sessions").json()["sessions"][0]["unread"]
            desktop.post(prefix + "/api/session/message", json={"prompt": "first"})
            first = wait_snapshot(desktop, lambda s: s["last_final_id"], prefix + "/api/session")
            session_id = desktop.get(prefix + "/api/session").json()["session_id"]
            read_path = prefix + "/api/sessions/" + session_id + "/read"
            first_id = first["last_final_id"]
            assert first["turns"][-1]["final_id"] == first_id
            assert phone.get(prefix + "/api/sessions").json()["sessions"][0]["unread"]
            assert not phone.post(read_path, json={"final_id": first_id}).json()["sessions"][0]["unread"]
            assert not desktop.get(prefix + "/api/sessions").json()["sessions"][0]["unread"]

            desktop.post(prefix + "/api/session/message", json={"prompt": "second"})
            second = wait_snapshot(
                desktop, lambda s: s["last_final_id"] != first_id, prefix + "/api/session"
            )
            second_id = second["last_final_id"]
            assert second["turns"][-1]["response"] == first["turns"][-1]["response"]
            if failure:
                assert second["turns"][-1]["error"] == first["turns"][-1]["error"]
                assert "same error" in second["turns"][-1]["error"]
            assert second_id != first_id
            state_path = tmp_path / "state.pycodex-ws.json"
            saved = state_path.read_bytes()
            stamp = state_path.stat().st_mtime_ns
            assert phone.post(read_path, json={"final_id": first_id}).json()["sessions"][0]["unread"]
            assert not phone.post(read_path, json={"final_id": second_id}).json()["sessions"][0]["unread"]
            phone.post(read_path, json={"final_id": second_id})
            assert state_path.read_bytes() == saved
            assert state_path.stat().st_mtime_ns == stamp
            assert not desktop.get(prefix + "/api/sessions").json()["sessions"][0]["unread"]
            if multi:
                assert not desktop.get("/api/workspaces").json()["workspaces"][0]["sessions"][0]["unread"]
            for value in (None, "", 1, [], "x" * 129):
                assert phone.post(read_path, json={"final_id": value}).status_code == 400
            assert phone.post(
                prefix + "/api/sessions/missing/read", json={"final_id": second_id}
            ).status_code == 404
            assert model.call_count == 2
        finally:
            phone.close()


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("read", [False, True])
def test_unread_survives_compact_but_clears_on_restart(tmp_path, threaded, read):
    def factory():
        if threaded:
            return ThreadedWorkspaceInteractiveSession(make_session, asyncio.get_running_loop())
        return make_session()

    state_path = tmp_path / "state"
    store = WorkspaceStateStore(tmp_path / "state.pycodex-ws.json")
    with TestClient(create_app(factory, state_path)) as browser:
        browser.post("/api/session/message", json={"prompt": "question"})
        state = wait_snapshot(browser, lambda s: s["last_final_id"])
        final_id = state["last_final_id"]
        session_id = browser.get("/api/session").json()["session_id"]
        if read:
            browser.post("/api/sessions/" + session_id + "/read", json={"final_id": final_id})
        browser.post("/api/session/message", json={"prompt": "/compact"})
        state = wait_snapshot(browser, lambda s: s["turns"][-1]["kind"] == "compaction")
        assert state["last_final_id"] == final_id
        assert browser.get("/api/sessions").json()["sessions"][0]["unread"] is (not read)
        assert store.load_tabs() == [
            {"id": session_id, "title": "question", "rollout_path": state["rollout_path"], "cwd": str(Path.cwd()), "profile": None}
        ]
    with TestClient(create_app(factory, state_path)) as browser:
        payload = browser.get("/api/session").json()
        assert payload["session_id"] == session_id
        assert payload["snapshot"]["last_final_id"] == ""
        assert all(not turn["final_id"] for turn in payload["snapshot"]["turns"])
        assert not payload["sessions"][0]["unread"]
        browser.post("/api/session/message", json={"prompt": "another question"})
        state = wait_snapshot(browser, lambda s: s["last_final_id"])
        assert state["last_final_id"] != final_id
        assert browser.get("/api/sessions").json()["sessions"][0]["unread"]


def test_failed_partial_response_creates_unread(tmp_path):
    def respond(prompt, count):
        if count == 2:
            raise ResponsesIncompleteError(
                "incomplete", [AssistantMessage("partial")], reason="max_output_tokens"
            )
        return ModelResponse([AssistantMessage("final reply")])

    state_path = tmp_path / "state"
    with TestClient(create_app(
        lambda: make_session(ScriptedModelClient(response_factory=respond)), state_path
    )) as browser:
        browser.post("/api/session/message", json={"prompt": "question"})
        first = wait_snapshot(browser, lambda s: s["last_final_id"])
        session_id = browser.get("/api/session").json()["session_id"]
        browser.post(
            "/api/sessions/" + session_id + "/read",
            json={"final_id": first["last_final_id"]},
        )
        browser.post("/api/session/message", json={"prompt": "unfinished"})
        state = wait_snapshot(browser, lambda s: s["turns"][-1]["status"] == "error")
        assert state["last_final_id"] != first["last_final_id"]
        assert state["turns"][-1]["final_id"] == state["last_final_id"]
        assert browser.get("/api/sessions").json()["sessions"][0]["unread"]


@pytest.mark.parametrize("failure", [False, True])
def test_final_or_failure_creates_unread_independently_of_running(failure):
    session = make_session()
    manager = WorkspaceSessionManager(lambda: session)
    view = session.view
    with TestClient(create_app(manager, None)) as browser:
        view.handle_event(TurnStartedEvent("first", (UserMessage("question", turn_id="first"),)))
        view.handle_event(AssistantDeltaEvent("commentary", "first"))
        assert not manager.list_sessions()[0]["unread"]
        view.handle_event(TurnCompletedEvent("first", 1, "final", 1))
        assert manager.list_sessions()[0]["running"]
        assert manager.list_sessions()[0]["unread"]
        session_id = manager.list_sessions()[0]["id"]
        browser.post("/api/sessions/" + session_id + "/read", json={"final_id": "first"})
        assert manager.list_sessions()[0]["running"]
        for event in (
            TurnStartedEvent("next", (UserMessage("next question", turn_id="next"),)),
            AssistantDeltaEvent("thinking", "next"),
            ToolStartedEvent("next", ToolCall("call", "echo", {})),
            ToolCompletedEvent(
                "next", ToolCall("call", "echo", {}), ToolResult("call", "echo", "tool result")
            ),
            TurnInterruptedEvent("next", 1, "partial", 1),
            TurnCompletedEvent("next", 1, None, 0),
            CompactCompletedEvent("compact", "manual", None, None, 10, 1, 0, 0),
        ):
            view.handle_event(event)
            assert not manager.list_sessions()[0]["unread"]
            assert manager.list_sessions()[0]["last_final_id"] == "first"
        view.handle_event(TurnStartedEvent("last", (UserMessage("last question", turn_id="last"),)))
        view.handle_event(
            TurnFailedEvent("last", 1, "failed", "RuntimeError", 0)
            if failure
            else TurnCompletedEvent("last", 1, "final", 0)
        )
        assert manager.list_sessions()[0]["unread"]
        assert manager.list_sessions()[0]["last_final_id"] == "last"
        assert not manager.list_sessions()[0]["running"]


@pytest.mark.asyncio
async def test_web_view_projects_context_tool_and_stream_events():
    view = WebSessionView()
    runtime = make_runtime(
        make_agent(
            ScriptedModelClient([]),
            ToolRegistry(),
            ContextConfig(
                model_context_window=100000, model_auto_compact_token_limit=80000
            ),
        )
    )
    view.handle_event(SessionStateEvent("attach", runtime.snapshot()))
    view.handle_event(TokenCountEvent({"total_tokens": 56000}, "turn"))
    view.handle_event(TokenCountEvent(None, "turn"))
    view.handle_event(TurnStartedEvent("turn", (UserMessage("hello", turn_id="turn"),)))
    view.handle_event(AssistantDeltaEvent("part", "turn"))
    assert view.snapshot()["context_remaining_percent"] == 30
    assert view.snapshot()["turns"][-1]["thinking"] == "part"
    view.handle_event(MessagesAddedEvent("turn", (
        AssistantMessage("partial", turn_id="turn", phase="commentary"),
    )))
    assert view.snapshot()["turns"][-1]["response_phase"] == "commentary"
    assert view.snapshot()["turns"][-1]["thinking"] == ""
    view.handle_event(TurnInterruptedEvent("turn", 1, "partial", 0))
    assert view.snapshot()["turns"][-1]["response"] == "partial"
    assert not view.snapshot()["turns"][-1]["error"]
    view.handle_event(TurnCompletedEvent("turn", 1, None, 1))
    assert view.snapshot()["spinner"] == "idle: sleeping"
    view.load_session_history("restored", conversation_history_to_turns((
        UserMessage("old"), AssistantMessage("answer"),
    )))
    assert len(view.snapshot()["turns"]) == 1
    subscriber = view.subscribe()
    hello = await subscriber.get()
    assert not any(event.get("kind") == "assistant_delta" for event in hello["events"])
    view.close()


@pytest.mark.parametrize(
    "compact_limit,max_len,current,remaining",
    [
        (80000, 100000, None, 100),
        (80000, 100000, 0, 100),
        (80000, 100000, 60000, 25),
        (80000, 100000, 79999, 1),
        (80000, 100000, 80000, 0),
        (80000, 100000, 81000, 0),
        (80000, None, 60000, 25),
        (None, 100000, 60000, 40),
        (None, None, 60000, None),
    ],
)
def test_web_context_meter_uses_compact_threshold(
    compact_limit, max_len, current, remaining
):
    runtime = make_runtime(
        make_agent(
            ScriptedModelClient([]),
            ToolRegistry(),
            ContextConfig(
                model_context_window=max_len,
                model_auto_compact_token_limit=compact_limit,
            ),
        )
    )
    view = WebSessionView()
    view.handle_event(SessionStateEvent("attach", runtime.snapshot()))
    if current is not None:
        view.handle_event(TokenCountEvent({"total_tokens": current}, "turn"))
    for state in (view.snapshot(), view.summary()):
        assert state["usage_tokens"] == current
        assert state["auto_compact_token_limit"] == compact_limit
        assert state["max_context_window"] == max_len
        assert state["context_remaining_percent"] == remaining


@pytest.mark.parametrize(
    "completed",
    [
        AutoCompactCompletedEvent("turn", "pre_turn", 80000, 80000, 10, 1, 0),
        CompactCompletedEvent("turn", "manual", None, None, 10, 1, 0, 0),
    ],
)
def test_web_context_usage_clears_after_compaction(completed):
    runtime = make_runtime(
        make_agent(
            ScriptedModelClient([]),
            ToolRegistry(),
            ContextConfig(
                model_context_window=100000, model_auto_compact_token_limit=80000
            ),
        )
    )
    view = WebSessionView()
    view.handle_event(SessionStateEvent("attach", runtime.snapshot()))
    view.load_session_history("old", conversation_history_to_turns((
        UserMessage("question"), AssistantMessage("answer"),
    )))
    view.handle_event(TokenCountEvent({"total_tokens": 80000}, "turn"))
    view.handle_event(completed)
    assert view.snapshot()["turns"][0]["response"] == "answer"
    assert view.snapshot()["turns"][-1]["kind"] == "compaction"
    assert view.snapshot()["usage_tokens"] is None
    assert view.snapshot()["context_remaining_percent"] == 100
    view.handle_event(TokenCountEvent({"total_tokens": 8000}, "turn"))
    assert view.snapshot()["usage_tokens"] == 8000
    assert view.snapshot()["context_remaining_percent"] == 90
    view.handle_event(SessionStateEvent("history", runtime.snapshot()))
    assert view.snapshot()["usage_tokens"] is None


@pytest.mark.asyncio
async def test_workspace_displays_steer_and_enqueue_in_execution_order():
    started = [asyncio.Event() for _ in range(3)]
    release = [asyncio.Event() for _ in range(3)]

    async def respond(prompt, call_count):
        started[call_count - 1].set()
        await release[call_count - 1].wait()
        return ModelResponse([AssistantMessage("answer " + str(call_count))])

    model = ScriptedModelClient(response_factory=respond)
    session = await make_session(model).start()
    try:
        first = await session.runtime.submit_input("first", name="owner")
        await asyncio.wait_for(started[0].wait(), 1)
        queued = await session.runtime.submit_input("/queue last", "cli", name="planner")
        steered = await session.runtime.submit_input("steer one", name="reviewer")
        merged = await session.runtime.submit_input("steer two", name="observer")

        assert steered.submission_id == merged.submission_id
        assert [turn["prompt"] for turn in session.snapshot()["turns"]] == ["first"]
        assert session.summary()["turn_count"] == 1
        assert session.snapshot()["queued_inputs"] == [
            {"queue": "steer", "prompt": "steer one\nsteer two"},
            {"queue": "enqueue", "prompt": "last"},
        ]

        release[0].set()
        await asyncio.wait_for(started[1].wait(), 1)
        with pytest.raises(SubmissionInterrupted):
            await first.future
        turns = session.snapshot()["turns"]
        assert [turn["prompt"] for turn in turns] == ["first\nsteer one\nsteer two"]
        assert [message["name"] for message in turns[0]["messages"]] == ["owner", "reviewer", "observer"]
        assert turns[-1]["submission_id"] == steered.submission_id
        assert session.snapshot()["queued_inputs"] == [
            {"queue": "enqueue", "prompt": "last"}
        ]

        release[1].set()
        await asyncio.wait_for(started[2].wait(), 1)
        turns = session.snapshot()["turns"]
        assert [turn["prompt"] for turn in turns] == [
            "first\nsteer one\nsteer two",
            "last",
        ]
        assert turns[-1]["queue"] == "enqueue"
        assert turns[-1]["sender"] == "cli"
        assert session.snapshot()["queued_inputs"] == []
        release[2].set()
        await asyncio.gather(queued.future, steered.future, merged.future)
        assert [(item.text, item.name) for item in session.runtime.agent.history
                if isinstance(item, UserMessage)] == [
            ("first", "owner"), ("steer one", "reviewer"),
            ("steer two", "observer"), ("last", "planner"),
        ]
    finally:
        for event in release:
            event.set()
        await session.close()


@pytest.mark.asyncio
async def test_same_text_preserves_each_author_and_message_across_queue_and_restore():
    entered = asyncio.Event()
    release = asyncio.Event()

    async def respond(prompt, count):
        if count == 1:
            entered.set()
            await release.wait()
        return ModelResponse([AssistantMessage("answer " + str(count))])

    session = await make_session(ScriptedModelClient(response_factory=respond)).start()
    runtime = session.runtime
    events = []
    runtime.event_handler = events.append
    late = WebSessionView()
    subscription = None
    try:
        first = await runtime.submit_input("same", name="Alice")
        await entered.wait()
        queued = await runtime.submit_input("/queue same", name="Bob")
        steered = await runtime.submit_input("same", name="Carol")
        admitted = [event.message for event in events if event.kind == "input_queued"]
        assert len({message.message_id for message in admitted}) == 3
        subscription = runtime.attach(late.handle_event)
        assert late.snapshot()["turns"][0]["messages"] == session.snapshot()["turns"][0]["messages"]
        assert late.snapshot()["queued_inputs"] == session.snapshot()["queued_inputs"]
        release.set()
        with pytest.raises(SubmissionInterrupted):
            await first.future
        await asyncio.gather(queued.future, steered.future)
        messages = [message for turn in session.snapshot()["turns"] for message in turn["messages"]]
        assert [message["name"] for message in messages] == ["Alice", "Carol", "Bob"]
        assert [message["text"] for message in messages] == ["same"] * 3
        originals = {message.name: message for message in admitted}
        for message in messages:
            original = originals[message["name"]]
            assert message["message_id"] == original.message_id
            assert message["created_at"] == original.created_at
        for key in ("turn_id", "messages", "response", "response_at", "status"):
            assert [turn[key] for turn in late.snapshot()["turns"]] == [
                turn[key] for turn in session.snapshot()["turns"]
            ]
        restored = WebSessionView()
        restored.handle_event(SessionStateEvent("attach", runtime.snapshot()))
        assert [turn["messages"] for turn in restored.snapshot()["turns"]] == [
            turn["messages"] for turn in session.snapshot()["turns"]
        ]
        assert [turn["response_at"] for turn in restored.snapshot()["turns"]] == [
            turn["response_at"] for turn in session.snapshot()["turns"]
        ]
    finally:
        release.set()
        if subscription is not None:
            runtime.detach(subscription)
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("steered", [False, True])
async def test_pre_turn_compaction_keeps_live_and_restored_message_order(tmp_path, steered):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def respond(prompt, count):
        if steered and count == 1:
            entered.set()
            await release.wait()
            runtime.agent._last_total_usage_tokens = 100
            return ModelResponse([AssistantMessage("interrupted answer")])
        if count == (2 if steered else 1):
            return ModelResponse([AssistantMessage("summary")])
        return ModelResponse([AssistantMessage("final answer")])

    agent = make_agent(
        ScriptedModelClient(response_factory=respond), ToolRegistry(),
        ContextConfig(model_auto_compact_token_limit=50),
        initial_history=(UserMessage("old", turn_id="old"), AssistantMessage("old answer", turn_id="old")),
        session_file_path=tmp_path / "compaction.jsonl",
    )
    runtime = make_runtime(agent)
    session = await WorkspaceInteractiveSession(runtime).start()
    if not steered:
        agent._last_total_usage_tokens = 100
    try:
        first = await runtime.submit_input("start", name="Alice")
        if steered:
            await entered.wait()
            next_input = await runtime.submit_input("steer", name="Bob")
            release.set()
            with pytest.raises(SubmissionInterrupted):
                await first.future
            await next_input.future
        else:
            await first.future
        restored = WebSessionView()
        restored.handle_event(SessionStateEvent("attach", runtime.snapshot()))
        for key in ("kind", "messages", "response", "prompt_at", "response_at"):
            assert [turn[key] for turn in session.snapshot()["turns"]] == [
                turn[key] for turn in restored.snapshot()["turns"]
            ]
    finally:
        release.set()
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("overflow", [False, True])
async def test_workspace_compaction_divides_a_running_turn(tmp_path, overflow):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def respond(prompt, count):
        if count == 1:
            if overflow:
                raise ContextLengthExceeded("input exceeds context window")
            return ModelResponse([
                AssistantMessage("working", phase="commentary"), ToolCall("call", "lookup", {}),
            ], usage={"total_tokens": 100})
        if count == 2:
            return ModelResponse([AssistantMessage("summary")])
        entered.set()
        await release.wait()
        return ModelResponse([AssistantMessage("answer", phase="final")])

    runtime = make_runtime(make_agent(
        ScriptedModelClient(response_factory=respond), ToolRegistry(),
        ContextConfig(model_auto_compact_token_limit=50),
        session_file_path=tmp_path / "compaction.jsonl",
    ))
    session = await WorkspaceInteractiveSession(runtime).start()
    late = WebSessionView()
    try:
        receipt = await runtime.submit_input("question")
        await asyncio.wait_for(entered.wait(), 3)
        runtime.attach(late.handle_event)
        release.set()
        result = await receipt.future
        restored = WebSessionView()
        restored.handle_event(SessionStateEvent("attach", runtime.snapshot()))
        for view in (session.view, late, restored):
            before, marker, after = view.snapshot()["turns"]
            assert (before["prompt"], before["response"]) == ("question", "" if overflow else "working")
            assert marker["kind"] == "compaction"
            assert (after["prompt"], after["response"]) == ("", "answer")
            assert after["turn_id"] == result.turn_id
            assert after["prompt_at"] == before["prompt_at"]
            assert [row["turn_id"] for row in (before, marker, after)] == [
                row["turn_id"] for row in session.snapshot()["turns"]
            ]
    finally:
        release.set()
        await session.close()


@pytest.mark.asyncio
async def test_tool_failure_remains_a_tool_result():
    class FailingTool(BaseTool):
        name = "fail"
        description = "Fails visibly to the model."

        async def run(self, context, args):
            raise ValueError("tool failed")

    tools = ToolRegistry()
    tools.register(FailingTool())
    model = ScriptedModelClient(
        [
            ModelResponse([ToolCall("call", "fail", {})]),
            ModelResponse([AssistantMessage("handled")]),
        ]
    )
    session = await make_session(model, tools).start()
    try:
        receipt = await session.runtime.submit_input("run")
        await receipt.future
        turn = session.snapshot()["turns"][-1]
        assert turn["response"] == "handled"
        assert not turn["error"]
    finally:
        await session.close()


def test_threaded_sessions_do_not_block_other_sessions():
    owner_thread = threading.get_ident()
    workers = []
    release = threading.Event()
    started = threading.Event()
    sessions = []

    class BlockingClient:
        model = "blocking"
        reasoning_effort = None
        endpoint = "in-process"
        recording_metadata = ModelRecordingMetadata("pycodex", None)

        async def complete(self, prompt):
            workers.append(threading.get_ident())
            started.set()
            assert release.wait(3)
            return ModelResponse([AssistantMessage("done")])

    def build():
        model = BlockingClient() if not sessions else None
        session = ThreadedWorkspaceInteractiveSession(
            lambda: make_session(model),
            asyncio.get_running_loop(),
        )
        sessions.append(session)
        return session

    with TestClient(create_app(build, None)) as browser:
        first_id = browser.get("/api/sessions").json()["sessions"][0]["id"]
        second_id = browser.post("/api/sessions").json()["session_id"]
        try:
            begin = time.monotonic()
            response = browser.post(
                "/api/session/message", json={"session_id": first_id, "prompt": "block"}
            )
            assert response.status_code == 200
            assert time.monotonic() - begin < 0.5
            assert started.wait(1)
            response = browser.get("/api/session", params={"session_id": second_id})
            assert response.status_code == 200
            assert workers and owner_thread not in workers
        finally:
            release.set()
    assert all(session._thread is None for session in sessions)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_http_remains_responsive_while_a_session_thread_is_starting(tmp_path, monkeypatch, cancel):
    loop = asyncio.get_running_loop()
    sessions = []

    def build():
        session = ThreadedWorkspaceInteractiveSession(make_session, loop)
        sessions.append(session)
        return session

    entry = WorkspaceEntry(
        WorkspaceDefinition("work", tmp_path / "state", tmp_path, False),
        WorkspaceSessionManager(build),
    )
    app = create_multi_workspace_app(WorkspaceRegistry([entry]))
    async with app.router.lifespan_context(app):
        started = asyncio.Event()
        release = threading.Event()
        server_thread = threading.get_ident()
        original_start = threading.Thread.start

        def slow_start(thread):
            assert threading.get_ident() != server_thread
            if thread.name == "pycodex-workspace-session":
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
            return original_start(thread)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as browser:
            with monkeypatch.context() as patch:
                patch.setattr(threading.Thread, "start", slow_start)
                create = asyncio.create_task(browser.post("/w/work/api/sessions", json={}))
                try:
                    await asyncio.wait_for(started.wait(), 2)
                    assert (await browser.get("/")).status_code == 200
                    assert (await browser.get("/api/workspaces")).status_code == 200
                    assert not create.done()
                    if cancel:
                        create.cancel()
                finally:
                    release.set()
                    await asyncio.gather(create, return_exceptions=True)
                if cancel:
                    assert create.cancelled()
                else:
                    assert create.result().status_code == 200
            listed = (await browser.get("/w/work/api/sessions")).json()["sessions"]
            assert len(listed) == (1 if cancel else 2)
            if cancel:
                assert sessions[-1]._thread is None


@pytest.mark.parametrize("failure", ["start", "close"])
@pytest.mark.asyncio
async def test_threaded_session_releases_resources_on_lifecycle_failure(failure):
    cleanup_calls = []

    def build():
        session = make_session()

        async def cleanup():
            cleanup_calls.append(True)
            if failure == "close":
                raise RuntimeError("cleanup failed")

        session.runtime.add_close_handler(cleanup)
        if failure == "start":
            original_start = session.start

            async def fail_start():
                await original_start()
                raise RuntimeError("startup failed")

            session.start = fail_start
        return session

    session = ThreadedWorkspaceInteractiveSession(build, asyncio.get_running_loop())
    if failure == "start":
        with pytest.raises(RuntimeError, match="failed to start"):
            await session.start()
    else:
        await session.start()
    thread = session._thread
    try:
        if failure == "close":
            with pytest.raises(RuntimeError, match="cleanup failed"):
                await session.close()
        else:
            await session.close()
        assert not thread.is_alive()
        assert session._worker_loop.is_closed()
        assert session._thread is None
        assert cleanup_calls == [True]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_threaded_close_stops_active_turn_when_caller_is_cancelled():
    started = threading.Event()
    release = threading.Event()
    cancelled = []

    async def respond(prompt, call_count):
        started.set()
        try:
            await asyncio.to_thread(release.wait)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return ModelResponse([AssistantMessage("done")])

    model = ScriptedModelClient(response_factory=respond)
    session = ThreadedWorkspaceInteractiveSession(
        lambda: make_session(model),
        asyncio.get_running_loop(),
    )
    await session.start()
    thread = session._thread
    closing = None
    try:
        await session.submit("finish")
        assert await asyncio.to_thread(started.wait, 1)
        closing = asyncio.create_task(session.close())
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 2)
        assert not cancelled
        assert not thread.is_alive()
        assert session.snapshot()["turns"][-1]["response"] == "done"
    finally:
        release.set()
        if closing is not None:
            await asyncio.gather(closing, return_exceptions=True)
        await session.close()


def test_web_view_records_message_times():
    view = WebSessionView()
    view.load_session_history("old", conversation_history_to_turns((
        UserMessage("restored", created_at="2026-01-02T03:04:05.000+08:00"),
        AssistantMessage("reply", created_at="2026-01-02T03:05:00.000+08:00"),
        UserMessage("legacy", created_at=None), AssistantMessage("reply", created_at=None),
    )))
    restored, legacy = view.snapshot()["turns"]
    assert restored["prompt_at"] == "2026-01-02T03:04:05.000+08:00"
    assert restored["response_at"] == "2026-01-02T03:05:00.000+08:00"
    assert legacy["prompt_at"] is None and legacy["response_at"] is None
    view.handle_event(TurnStartedEvent("live", (UserMessage("question", turn_id="live"),)))
    started = view.snapshot()["turns"][-1]
    assert started["prompt_at"] and started["response_at"] is None
    reply = AssistantMessage("answer", turn_id="live")
    view.handle_event(MessagesAddedEvent("live", (reply,)))
    view.handle_event(TurnCompletedEvent("live", 1, "answer", 0))
    finished = view.snapshot()["turns"][-1]
    assert finished["prompt_at"] == started["prompt_at"]
    assert finished["prompt_at"] <= finished["response_at"]
    assert finished["response_at"] == reply.created_at
    view.handle_event(TurnStartedEvent("broken", (UserMessage("again", turn_id="broken"),)))
    view.handle_event(TurnFailedEvent("broken", 1, "failed", "RuntimeError", 0))
    assert view.snapshot()["turns"][-1]["response_at"] is None


def test_web_view_exposes_tag_visibility_without_polluting_prompt_or_user_order():
    view = WebSessionView()
    human = UserMessage("hello", created_at="2026-01-02T03:00:00.000+08:00", turn_id="t1")
    reply1 = AssistantMessage("world", created_at="2026-01-02T03:00:05.000+08:00", turn_id="t1", phase="final")
    wakeup = UserMessage(
        "<SYSTEM_MESSAGE>\nwake\n</SYSTEM_MESSAGE>",
        name="agy_system_message",
        visible="Wake-up",
        created_at="2026-01-02T04:00:00.000+08:00",
        turn_id="t2",
    )
    reply2 = AssistantMessage("done", created_at="2026-01-02T04:00:02.000+08:00", turn_id="t2", phase="final")
    view.load_session_history("demo", conversation_history_to_turns((human, reply1, wakeup, reply2)))

    snap = view.snapshot()
    t1, t2 = snap["turns"]
    assert t1["prompt"] == "hello"
    assert t1["messages"][0]["visible"] is True
    assert t2["prompt"] == ""
    assert t2["messages"] == [{
        "message_id": wakeup.message_id,
        "text": wakeup.text,
        "name": "agy_system_message",
        "visible": "Wake-up",
        "created_at": "2026-01-02T04:00:00.000+08:00",
    }]
    summary = view.summary()
    assert summary["last_user_at"] < summary["last_message_at"]


@pytest.mark.asyncio
async def test_workspace_tab_id_validation_and_degraded_persistence(tmp_path):
    state_prefix = tmp_path / "tab_ids"
    state_file = tmp_path / "tab_ids.pycodex-ws.json"
    for invalid_tabs in (
        [{"id": "", "title": "t", "rollout_path": ""}],
        [{"id": 123, "title": "t", "rollout_path": ""}],
        [{"id": "bad/id", "title": "t", "rollout_path": ""}],
        [{"id": "bad id", "title": "t", "rollout_path": ""}],
        [{"id": "x" * 129, "title": "t", "rollout_path": ""}],
        [
            {"id": "dup-id", "title": "a", "rollout_path": ""},
            {"id": "dup-id", "title": "b", "rollout_path": ""},
        ],
    ):
        raw = json.dumps({"version": 1, "tabs": invalid_tabs})
        state_file.write_text(raw, encoding="utf-8")
        mgr = WorkspaceSessionManager(make_session, state_prefix)
        with pytest.raises(ValueError, match="tab id"):
            await mgr.start()
        assert state_file.read_text(encoding="utf-8") == raw

    # Degraded startup restores saved tab ID and preserves it across live promotion.
    state_file.unlink()
    store = WorkspaceStateStore(state_file)
    store.save_tabs(
        [
            {
                "id": "stable-degraded-tab-01",
                "title": "Degraded Tab",
                "rollout_path": "",
                "cwd": str(tmp_path),
                "profile": "recover",
            }
        ]
    )
    broken = {"fail": True}

    def loader():
        if broken["fail"]:
            raise ValueError("broken local config")
        return {"recover": lambda: make_session(cwd=tmp_path)}, "recover"

    mgr = WorkspaceSessionManager(
        lambda: make_session(cwd=tmp_path),
        state_prefix,
        profile_loader=loader,
        allow_degraded_startup=True,
    )
    await mgr.start()
    try:
        assert [s["id"] for s in mgr.list_sessions()] == ["stable-degraded-tab-01"]
        assert store.load_tabs()[0]["id"] == "stable-degraded-tab-01"
        broken["fail"] = False
        await mgr._promote_degraded_session("stable-degraded-tab-01")
        assert [s["id"] for s in mgr.list_sessions()] == ["stable-degraded-tab-01"]
        assert store.load_tabs()[0]["id"] == "stable-degraded-tab-01"
    finally:
        await mgr.close()


@pytest.mark.asyncio
async def test_workspace_extra_contextual_user_messages_persistence_and_degraded_promotion(tmp_path):
    from workspace_server.peer_profiles import PeerWorkspaceConfig

    state_prefix = tmp_path / "extra_ctx"
    state_file = tmp_path / "extra_ctx.pycodex-ws.json"

    for bad_extra in ("not-a-list", 123, ["ok", 42], ["ok", None]):
        raw = json.dumps(
            {
                "version": 1,
                "tabs": [
                    {
                        "id": "tab-1",
                        "title": "Bad",
                        "rollout_path": "",
                        "extra_contextual_user_messages": bad_extra,
                    }
                ],
            }
        )
        state_file.write_text(raw, encoding="utf-8")
        mgr = WorkspaceSessionManager(make_session, state_prefix)
        with pytest.raises(ValueError, match="extra_contextual_user_messages"):
            await mgr.start()
        assert state_file.read_text(encoding="utf-8") == raw

    state_file.unlink()
    canvas_context = "Workspace default canvas context"

    def make_canvas_session():
        session = make_session(cwd=tmp_path)
        session.runtime.agent.context_manager.append_extra_contextual_user_messages(
            (canvas_context,)
        )
        return session

    peer_cfg = PeerWorkspaceConfig(
        config_path=tmp_path / "config.toml",
        launch_profile=None,
        work_dir=tmp_path,
        toolset=None,
        workspace_context=canvas_context,
        system_prompt=None,
        timeout_seconds=30.0,
        vllm_endpoint=None,
    )
    mgr = WorkspaceSessionManager(
        make_canvas_session,
        state_prefix,
        peer_config=peer_cfg,
    )
    await mgr.start()
    try:
        default_sid = mgr.list_sessions()[0]["id"]
        custom_sid = await mgr.create_session(
            title="Custom",
            extra_contextual_user_messages=["  session rule 1 ", "   ", "session rule 2"],
        )
        assert mgr.get(default_sid).snapshot()["extra_contextual_user_messages"] == [
            canvas_context
        ]
        assert mgr.get(custom_sid).snapshot()["extra_contextual_user_messages"] == [
            canvas_context,
            "session rule 1",
            "session rule 2",
        ]
        saved_tabs = WorkspaceStateStore(state_file).load_tabs()
        assert "extra_contextual_user_messages" not in saved_tabs[0]
        assert saved_tabs[1]["extra_contextual_user_messages"] == [
            "session rule 1",
            "session rule 2",
        ]
        # Run a turn so custom_sid has a rollout file to restore on restart.
        await mgr.get(custom_sid).submit("hello")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and mgr.get(custom_sid).snapshot()["running"]:
            await asyncio.sleep(0.01)
    finally:
        await mgr.close()

    # Restart and verify restoration preserves order without duplicating workspace default.
    restarted = WorkspaceSessionManager(
        make_canvas_session,
        state_prefix,
        peer_config=peer_cfg,
    )
    await restarted.start()
    try:
        assert restarted.get(default_sid).snapshot()["extra_contextual_user_messages"] == [
            canvas_context
        ]
        assert restarted.get(custom_sid).snapshot()["extra_contextual_user_messages"] == [
            canvas_context,
            "session rule 1",
            "session rule 2",
        ]
    finally:
        await restarted.close()

    # Degraded startup shows combined context and promotes cleanly (including threaded use_view path).
    for threaded_promote in (False, True):
        broken = {"fail": True}

        def loader():
            if broken["fail"]:
                raise ValueError("broken local config")
            return {}, None

        def promote_factory():
            if threaded_promote:
                return ThreadedWorkspaceInteractiveSession(
                    make_canvas_session, asyncio.get_running_loop()
                )
            return make_canvas_session()

        degraded_mgr = WorkspaceSessionManager(
            promote_factory,
            state_prefix,
            profile_loader=loader,
            peer_config=peer_cfg,
            allow_degraded_startup=True,
        )
        await degraded_mgr.start()
        try:
            degraded_session = degraded_mgr.get(custom_sid)
            assert degraded_session.snapshot()["extra_contextual_user_messages"] == [
                canvas_context,
                "session rule 1",
                "session rule 2",
            ]
            degraded_state = (await degraded_session.api_query("state", {}))["state"]
            assert degraded_state is not None
            assert degraded_state["extra_contextual_user_messages"] == [
                canvas_context,
                "session rule 1",
                "session rule 2",
            ]
            with pytest.raises(RuntimeError, match="broken local config"):
                await degraded_session.append_extra_contextual_user_messages(["nope"])
            broken["fail"] = False
            await degraded_mgr._promote_degraded_session(custom_sid)
            assert degraded_mgr.get(custom_sid).snapshot()["extra_contextual_user_messages"] == [
                canvas_context,
                "session rule 1",
                "session rule 2",
            ]
            promoted_tabs = WorkspaceStateStore(state_file).load_tabs()
            custom_tab = next(tab for tab in promoted_tabs if tab["id"] == custom_sid)
            assert custom_tab["extra_contextual_user_messages"] == [
                "session rule 1",
                "session rule 2",
            ]
        finally:
            await degraded_mgr.close()
        if threaded_promote:
            closed_threaded = ThreadedWorkspaceInteractiveSession(
                make_canvas_session, asyncio.get_running_loop()
            )
            with pytest.raises(RuntimeError, match="shutting down"):
                await closed_threaded.append_extra_contextual_user_messages(["too early"])


def test_pyagy_context_manager_supports_append_extra_contextual_user_messages(tmp_path):
    from pyagy.context import AgyContextManager

    manager = AgyContextManager(
        config=ContextConfig(
            cwd=tmp_path,
            include_environment_context=False,
            include_permissions_instructions=False,
            include_skills_instructions=False,
            project_doc_max_bytes=0,
            extra_contextual_user_messages=("workspace canvas",),
        ),
        conversation_id="test-conv-extra-ctx",
        app_data_dir=tmp_path / "agy-app",
        global_config_dir=tmp_path / "agy-global",
    )
    assert manager.append_extra_contextual_user_messages(["  agy extra  "]) == (
        "workspace canvas",
        "agy extra",
    )
    prompt = manager.build_prompt([UserMessage(text="hi")], [], False)
    user_context_texts = [
        part["text"]
        for item in prompt.input
        if getattr(item, "role", None) == "user" and getattr(item, "content_items", None)
        for part in item.content_items
    ]
    assert "workspace canvas" in user_context_texts
    assert "agy extra" in user_context_texts
    assert user_context_texts.index("workspace canvas") < user_context_texts.index("agy extra")


def test_multi_workspace_index_redirect_preserves_session_query(tmp_path):
    definition = WorkspaceDefinition("demo", tmp_path / "state", tmp_path, False)
    registry = WorkspaceRegistry([make_entry(definition)])
    app = create_multi_workspace_app(registry)
    with TestClient(app) as client:
        response = client.get(
            "/w/demo?session=sid-2&keep=1",
            follow_redirects=False,
        )
        assert response.status_code == 307
        assert response.headers["location"] == "/w/demo/?session=sid-2&keep=1"


@pytest.mark.asyncio
async def test_workspace_state_save_atomic_and_rolls_back_on_failure(tmp_path, monkeypatch):
    state_prefix = tmp_path / "atomic"
    state_file = tmp_path / "atomic.pycodex-ws.json"
    mgr = WorkspaceSessionManager(lambda: make_session(cwd=tmp_path), state_prefix)
    await mgr.start()
    try:
        before_bytes = state_file.read_bytes()
        before_ids = [s["id"] for s in mgr.list_sessions()]
        assert len(before_bytes) > 0

        # Invalid UTF-8 surrogate rejected before modifying memory or disk.
        with pytest.raises(ValueError, match="UTF-8"):
            await mgr.create_session(extra_contextual_user_messages=["\ud800"])
        assert [s["id"] for s in mgr.list_sessions()] == before_ids
        assert state_file.read_bytes() == before_bytes

        # Persistence error on save_tabs rolls back registered tab and preserves existing file intact.
        orig_save = mgr._state_store.save_tabs

        def boom(_tabs):
            raise OSError("disk full")

        monkeypatch.setattr(mgr._state_store, "save_tabs", boom)
        with pytest.raises(OSError, match="disk full"):
            await mgr.create_session(title="Will Rollback")
        assert [s["id"] for s in mgr.list_sessions()] == before_ids
        assert state_file.read_bytes() == before_bytes

        # Persistence error on persist_callback (second persistence step) must ALSO leave .pycodex-ws.json
        # untouched so a restarted manager never recovers the failed tab.
        monkeypatch.setattr(mgr._state_store, "save_tabs", orig_save)

        def failing_callback():
            raise IsADirectoryError("workspaces.json is a directory")

        mgr.set_persist_callback(failing_callback)
        with pytest.raises(IsADirectoryError, match="directory"):
            await mgr.create_session(title="Callback Rollback")
        assert [s["id"] for s in mgr.list_sessions()] == before_ids
        assert state_file.read_bytes() == before_bytes
    finally:
        await mgr.close()

    restarted = WorkspaceSessionManager(lambda: make_session(cwd=tmp_path), state_prefix)
    await restarted.start()
    try:
        assert [s["id"] for s in restarted.list_sessions()] == before_ids
    finally:
        await restarted.close()


def test_turn_completed_backfills_empty_response_for_unread_dom_marker():
    view = WebSessionView()
    view.handle_event(TurnStartedEvent("t1", (UserMessage("hi", turn_id="t1"),)))
    view.handle_event(TurnCompletedEvent("t1", 1, "final output", 0))
    snap = view.snapshot()
    assert snap["last_final_id"] == "t1"
    assert snap["turns"][-1]["final_id"] == "t1"
    assert snap["turns"][-1]["response"] == "final output"
