import asyncio
import threading
import time

import pytest
from starlette.testclient import TestClient

from pycodex import AgentsManager, AssistantMessage, ContextConfig, ModelResponse, ToolRegistry, UserMessage
from pycodex.events import AssistantDeltaEvent
from pycodex.tools import ClockManager
from tests.fakes import ScriptedModelClient, png_image_part, wait_for_runtime_idle, wav_audio_part
from workspace_server import (
    ThreadedWorkspaceInteractiveSession, WorkspaceInteractiveSession,
    WebSessionView, WorkspaceDefinition,
    WorkspaceEntry, WorkspaceRegistry, WorkspaceSessionManager,
    create_app, create_multi_workspace_app,
)
from test_workspace_server import make_session


class ModelWithCatalog(ScriptedModelClient):
    async def list_models(self):
        return ["scripted-model", "another-model"]


@pytest.fixture(params=[(False, False), (False, True), (True, False), (True, True)])
def api_setup(request, tmp_path):
    multi, threaded = request.param

    def build(configure=None, password=None):
        def make():
            model = ModelWithCatalog(
                response_factory=lambda prompt, count: ModelResponse([AssistantMessage("done")]),
                model="scripted-model",
            )
            session = make_session(model=model, cwd=tmp_path)
            if configure is not None:
                configure(session)
            return session

        def factory():
            if threaded:
                return ThreadedWorkspaceInteractiveSession(make, asyncio.get_running_loop())
            return make()

        manager = WorkspaceSessionManager(factory, tmp_path / "state")
        if multi:
            definition = WorkspaceDefinition("test", tmp_path / "state", tmp_path, False)
            app = create_multi_workspace_app(
                WorkspaceRegistry([WorkspaceEntry(definition, manager)]), password
            )
        else:
            app = create_app(manager, tmp_path / "state", password, tmp_path, False)
        return app, "/w/test" if multi else ""

    return build


def wait_submission(client, base, submission_id):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get(base + "/submissions/" + submission_id)
        assert response.status_code == 200
        record = response.json()["submission"]
        if record["status"] in {"completed", "failed"}:
            return record
        time.sleep(0.005)
    raise AssertionError("submission did not finish")


def session_base(client, prefix):
    session_id = client.get(prefix + "/api/session").json()["session_id"]
    return prefix + "/api/sessions/" + session_id


def test_user_message_names_in_http_websocket_and_initial_prompt(api_setup):
    app, prefix = api_setup()
    with TestClient(app) as client:
        base = session_base(client, prefix)
        messages = [
            {"prompt": "first", "name": "reviewer"},
            {"prompt": "/queue second", "name": "planner"},
            {"prompt": "third", "name": ""},
            {"prompt": "fourth", "name": "user"},
            {"prompt": "fifth"},
        ]
        for message in messages:
            response = client.post(prefix + "/api/session/message", json=message)
            assert response.status_code == 200
            assert wait_submission(client, base, response.json()["submission_id"])["status"] == "completed"
        with client.websocket_connect(prefix + "/ws/session") as ws:
            ws.receive_json()
            ws.send_json({"type": "send", "prompt": "sixth", "name": "审阅者"})
            while True:
                response = ws.receive_json()
                if response["type"] == "send_result":
                    break
            assert response["result"]["ok"]
            wait_submission(client, base, response["result"]["submission_id"])
        history = client.get(base + "/history").json()["items"]
        users = [item["payload"] for item in history if item["payload"].get("role") == "user"]
        assert [item["name"] for item in users] == ["reviewer", "planner", "", "user", "user", "审阅者"]
        assert [item["content"][0]["text"] for item in users] == [
            "first", "second", "third", "fourth", "fifth", "sixth",
        ]
        created = client.post(prefix + "/api/sessions", json={
            "prompt": "initial", "name": "owner",
        }).json()
        created_base = prefix + "/api/sessions/" + created["session_id"]
        wait_submission(client, created_base, created["submission_id"])
        assert client.get(created_base + "/history").json()["items"][0]["payload"]["name"] == "owner"


def test_multimodal_message_reaches_model_from_http_and_websocket(api_setup):
    models = []
    app, prefix = api_setup(lambda session: models.append(session.runtime.agent.model_client))
    content = [{"type": "input_text", "text": "compare"}, wav_audio_part(), png_image_part()]
    with TestClient(app) as client:
        created = client.post(prefix + "/api/sessions", json={"prompt": content}).json()
        base = prefix + "/api/sessions/" + created["session_id"]
        assert wait_submission(client, base, created["submission_id"])["status"] == "completed"
        model = models[-1]
        assert model.prompts[-1].input[-1].serialize()["content"] == content
        posted = client.post(prefix + "/api/session/message", json={
            "session_id": created["session_id"], "prompt": content[::-1],
        })
        assert posted.status_code == 200
        assert wait_submission(client, base, posted.json()["submission_id"])["status"] == "completed"
        assert model.prompts[-1].input[-1].serialize()["content"] == content[::-1]
        with client.websocket_connect(prefix + "/ws/session?session_id=" + created["session_id"]) as ws:
            ws.receive_json()
            ws.send_json({"type": "send", "session_id": created["session_id"], "prompt": content[1:]})
            while True:
                reply = ws.receive_json()
                if reply["type"] == "send_result":
                    break
            assert wait_submission(client, base, reply["result"]["submission_id"])["status"] == "completed"
        assert model.prompts[-1].input[-1].serialize()["content"] == content[1:]
        for invalid in (
            {"type": "input_audio", "audio_url": "/etc/passwd"},
            {"type": "input_image", "image_url": "/etc/passwd"},
            {"type": "input_image", "image_url": "data:image/png;base64,?"},
            {"type": "input_image", "image_url": "data:text/plain;base64,YQ=="},
            {"type": "input_image", "file_id": ""},
            dict(png_image_part(), file_id="both"),
            dict(png_image_part(), detail="invalid"),
        ):
            assert client.post(prefix + "/api/session/message", json={"prompt": [invalid]}).status_code == 422


def test_user_message_names_reject_invalid_types_without_admitting_input(api_setup):
    app, prefix = api_setup()
    with TestClient(app) as client:
        base = session_base(client, prefix)
        sessions = client.get(prefix + "/api/sessions").json()["sessions"]
        for name in [None, False, 42, [], {}]:
            message = {"prompt": "rejected", "name": name}
            for endpoint in ["/api/session/message", "/api/sessions"]:
                assert client.post(prefix + endpoint, json=message).status_code == 422
        with client.websocket_connect(prefix + "/ws/session") as ws:
            ws.receive_json()
            ws.send_json({"type": "send", "prompt": "rejected", "name": 42})
            result = ws.receive_json()
            assert result["type"] == "send_result"
            assert result["result"]["ok"] is False
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
        assert client.get(base + "/history").json()["items"] == []
        assert client.get(prefix + "/api/sessions").json()["sessions"] == sessions


def test_user_message_names_in_unrecorded_history():
    from workspace_server.session_api import history_page

    history = (UserMessage("named", name="reviewer"), UserMessage("unnamed"))
    items = history_page("memory", None, history, None, 100)["items"]
    assert items[0]["payload"]["name"] == "reviewer"
    assert items[1]["payload"]["name"] == "user"


def test_state_and_models_are_read_only_and_match_websocket(api_setup):
    app, prefix = api_setup()
    with TestClient(app) as client:
        base = session_base(client, prefix)
        payload = client.get(base + "/state").json()
        state = payload["state"]
        assert payload["api_version"] == 1
        assert state["model"] == {"name": "scripted-model", "reasoning_effort": None}
        assert state["plan"] == {"explanation": None, "plan": []}
        assert state["queued_inputs"] == []
        assert state["busy"] is False
        assert "history" not in state
        assert client.get(base + "/models").json()["models"] == ["scripted-model", "another-model"]
        with client.websocket_connect(prefix + "/ws/session?cursor=" + payload["cursor"]) as ws:
            hello = ws.receive_json()
            assert hello["state"] == state
            assert hello["cursor"] == payload["cursor"]
            assert hello["events"] == []
            assert hello["reset_required"] is False
        assert client.get(prefix + "/api/session").json()["snapshot"]["turns"] == []


def test_command_receipt_remains_queryable_while_execution_is_blocked(api_setup):
    entered = threading.Event()
    release = threading.Event()

    def configure(session):
        async def blocked(argument):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.001)
            return {"kind": "blocked", "argument": argument, "lines": ["done"]}
        session.runtime.register_command("blocked", blocked)

    app, prefix = api_setup(configure)
    with TestClient(app) as client:
        try:
            base = session_base(client, prefix)
            response = client.post(base + "/commands", json={"command": "blocked", "argument": "value"})
            assert response.status_code == 202
            submission_id = response.json()["submission_id"]
            assert entered.wait(2)
            record = client.get(base + "/submissions/" + submission_id).json()["submission"]
            assert record["status"] == "running"
            second = client.post(base + "/commands", json={"command": "title", "argument": "changed"})
            assert second.status_code == 202
            assert client.get(base + "/state").status_code == 200
            release.set()
            result = wait_submission(client, base, submission_id)
            assert result["result"] == {"kind": "blocked", "argument": "value", "lines": ["done"]}
            assert wait_submission(client, base, second.json()["submission_id"])["status"] == "completed"
            assert client.get(base + "/state").json()["state"]["title"] == "changed"
        finally:
            release.set()


def test_commands_validate_and_expose_failures(api_setup):
    app, prefix = api_setup()
    with TestClient(app) as client:
        base = session_base(client, prefix)
        for payload in (
            {}, {"command": "queue"}, {"command": "missing"},
            {"command": "title", "argument": {}},
            {"command": "title", "extra": True},
        ):
            assert client.post(base + "/commands", json=payload).status_code == 422
        response = client.post(base + "/commands", json={"command": "compact", "argument": "invalid"})
        result = wait_submission(client, base, response.json()["submission_id"])
        assert result["status"] == "failed"
        assert result["error"]["type"] == "ValueError"
        assert client.get(base + "/submissions/missing").status_code == 404
        assert client.get(base + "/state?agent_id=missing").status_code == 404


def test_history_pages_survive_append_and_reject_a_different_session(api_setup):
    app, prefix = api_setup()
    with TestClient(app) as client:
        base = session_base(client, prefix)
        for prompt in ("first", "second", "third"):
            result = client.post(prefix + "/api/session/message", json={"prompt": prompt}).json()
            assert wait_submission(client, base, result["submission_id"])["result"]["output_text"] == "done"
        latest = client.get(base + "/history?limit=2").json()
        assert latest["source"] == "rollout"
        assert len(latest["items"]) == 2
        assert latest["items"][0]["payload"]["content"][0]["text"] == "third"
        result = client.post(prefix + "/api/session/message", json={"prompt": "fourth"}).json()
        wait_submission(client, base, result["submission_id"])
        older = client.get(base + "/history", params={"limit": 2, "before": latest["next_cursor"]}).json()
        assert older["items"][0]["payload"]["content"][0]["text"] == "second"
        earliest = client.get(base + "/history", params={"limit": 2, "before": older["next_cursor"]}).json()
        assert earliest["items"][0]["payload"]["content"][0]["text"] == "first"
        assert earliest["next_cursor"] is None
        for query in ("limit=0", "limit=201", "limit=no", "before=invalid"):
            assert client.get(base + "/history?" + query).status_code == 422
        other = client.post(prefix + "/api/sessions").json()["session_id"]
        assert client.get(
            prefix + "/api/sessions/" + other + "/history",
            params={"before": latest["next_cursor"]},
        ).status_code == 409


@pytest.mark.asyncio
async def test_event_cursor_replay_expiry_and_restart():
    view = WebSessionView()
    cursor = view.api_snapshot()["cursor"]
    for index in range(505):
        view.handle_event(AssistantDeltaEvent(str(index)))
    expired = view.subscribe(cursor).get_nowait()
    assert expired["reset_required"] is True
    assert expired["events"] == []
    recent = view.subscribe().get_nowait()["events"][-3:]
    replay = view.subscribe(recent[0]["cursor"]).get_nowait()
    assert [event["cursor"] for event in replay["events"]] == [
        event["cursor"] for event in recent[1:]
    ]
    assert WebSessionView().subscribe(replay["cursor"]).get_nowait()["reset_required"]
    with pytest.raises(ValueError, match="cursor"):
        view.subscribe("bad")


def test_active_history_cursor_detects_compaction():
    from workspace_server.session_api import history_page
    from starlette.exceptions import HTTPException

    history = tuple(UserMessage(str(index)) for index in range(5))
    page = history_page("memory-session", None, history, None, 2)
    assert page["next_cursor"]
    appended = history + (AssistantMessage("new answer"),)
    older = history_page("memory-session", None, appended, page["next_cursor"], 2)
    assert [item["index"] for item in older["items"]] == [1, 2]
    with pytest.raises(HTTPException) as caught:
        history_page("memory-session", None, (UserMessage("summary"),), page["next_cursor"], 2)
    assert caught.value.status_code == 409


@pytest.mark.asyncio
async def test_child_queries_and_subscriptions_do_not_enable_interactive_requests(tmp_path):
    children = AgentsManager(
        ScriptedModelClient(response_factory=lambda prompt, count: ModelResponse([
            AssistantMessage("child done"),
        ])),
        ContextConfig(
            cwd=tmp_path,
            codex_home=tmp_path,
            extra_contextual_user_messages=("root extra",),
        ),
        toolset=[],
    )
    session = WorkspaceInteractiveSession(children.create_root_runtime())
    await session.start()
    try:
        root_id = session.runtime.agent.agent_id
        path = await children.spawn_agent(root_id, "worker", "first", fork_turns="none")
        child_id = children._resolve_agent_id(root_id, path)
        child = children.get_runtime(child_id)
        await wait_for_runtime_idle(child)
        listed = await session.api_query("agents", {})
        assert listed["agents"][0]["agent_id"] == child_id
        assert listed["agents"][0]["parent_agent_id"] == root_id
        state = await session.api_query("state", {"agent_id": child_id})
        assert state["state"]["agent_session_id"] == child_id
        assert state["state"]["extra_contextual_user_messages"] == ["root extra"]
        assert await child._request_permissions({"reason": "read-only observer"}) is None
        view = await session.event_view(child_id)
        queue = view.subscribe(state["cursor"])
        queue.get_nowait()
        receipt = await child.submit_input("work")
        await receipt.future
        await asyncio.sleep(0)
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        assert any(event.get("kind") == "assistant_delta" for event in events)
        assert (await session.api_query("history", {"agent_id": child_id, "limit": 10}))["source"] == "active_history"
        assert child.agent.session_file_path is None
        children_state = await session.api_query("state", {"agent_id": child_id})
        assert children_state["state"]["agent_session_id"] == child_id
        assert (await session.api_query("agents", {}))["agents"][0]["agent_id"] == child_id
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_clock_inventory_exposes_deadline_without_changing_tool_output(tmp_path):
    clock = ClockManager()
    tools = ToolRegistry()
    tools.runtime_environment.register_resource("clock", clock)
    session = make_session(tools=tools, cwd=tmp_path)
    await session.start()
    try:
        assert clock.set_period(5) == {"enabled": True, "period_m": 5.0}
        first = await session.api_query("background-work", {})
        assert first["background_work"][0]["status"] == "paused"
        assert session.runtime.state_snapshot()["background_work_count"] == 0
        clock.arm_after_reply()
        armed = (await session.api_query("background-work", {}))["background_work"][0]
        assert armed["status"] == "armed"
        assert armed["next_fire_at"]
        assert session.runtime.state_snapshot()["background_work_count"] == 1
        clock.turn_started()
        assert (await session.api_query("background-work", {}))["background_work"][0]["next_fire_at"] is None
        assert session.runtime.state_snapshot()["background_work_count"] == 0
    finally:
        await session.close()


def test_resource_api_uses_existing_authentication(api_setup):
    app, prefix = api_setup(password="test-password")
    with TestClient(app) as client:
        for suffix in ("state", "models", "history", "agents", "background-work", "submissions/id"):
            assert client.get(prefix + "/api/sessions/id/" + suffix, follow_redirects=False).status_code == 401
        assert client.post(prefix + "/api/sessions/id/commands", json={"command": "title"}).status_code == 401


def test_extra_contextual_user_messages_create_read_and_validation(api_setup):
    captured_models = []

    def configure(session):
        session.runtime.agent.context_manager.append_extra_contextual_user_messages(
            ("workspace default context",)
        )
        captured_models.append(session.runtime.agent.model_client)

    app, prefix = api_setup(configure)
    with TestClient(app) as client:
        existing = client.get(prefix + "/api/sessions").json()["sessions"]
        for bad in (123, True, {"text": "no"}, ["ok", 42], ["ok", None]):
            resp = client.post(
                prefix + "/api/sessions",
                json={"extra_contextual_user_messages": bad},
            )
            assert resp.status_code == 422
        assert client.get(prefix + "/api/sessions").json()["sessions"] == existing

        # String form
        created_str = client.post(
            prefix + "/api/sessions",
            json={
                "title": "Single extra",
                "extra_contextual_user_messages": "  single extra rule  ",
            },
        )
        assert created_str.status_code == 200
        str_body = created_str.json()
        assert str_body["snapshot"]["extra_contextual_user_messages"] == [
            "workspace default context",
            "single extra rule",
        ]

        # List form with blanks filtered + prompt sent to verify dynamic injection without history pollution
        created_list = client.post(
            prefix + "/api/sessions",
            json={
                "title": "List extra",
                "prompt": "check context",
                "extra_contextual_user_messages": ["  first extra ", "   ", "second extra"],
            },
        )
        assert created_list.status_code == 200
        list_body = created_list.json()
        list_sid = list_body["session_id"]
        expected = ["workspace default context", "first extra", "second extra"]
        assert list_body["snapshot"]["extra_contextual_user_messages"] == expected
        wait_submission(client, prefix + "/api/sessions/" + list_sid, list_body["submission_id"])

        session_payload = client.get(
            prefix + "/api/session", params={"session_id": list_sid}
        ).json()
        assert session_payload["snapshot"]["extra_contextual_user_messages"] == expected
        state_payload = client.get(
            prefix + "/api/sessions/" + list_sid + "/state"
        ).json()
        assert state_payload["state"]["extra_contextual_user_messages"] == expected

        with client.websocket_connect(prefix + "/ws/session?session_id=" + list_sid) as ws:
            hello = ws.receive_json()
            assert hello["snapshot"]["extra_contextual_user_messages"] == expected
            assert hello["state"]["extra_contextual_user_messages"] == expected

        # Verify model received all extra contextual messages while history excluded them.
        last_model = captured_models[-1]
        assert last_model.prompts
        context_texts = [
            part["text"]
            for item in last_model.prompts[0].input
            if getattr(item, "role", None) == "user" and getattr(item, "content_items", None)
            for part in item.content_items
        ]
        for expected_item in expected:
            assert expected_item in context_texts
        assert context_texts.index("workspace default context") < context_texts.index("first extra")
        assert context_texts.index("first extra") < context_texts.index("second extra")

        history_items = client.get(prefix + "/api/sessions/" + list_sid + "/history").json()["items"]
        history_user_texts = [
            item["payload"]["content"][0]["text"]
            for item in history_items
            if item["payload"].get("role") == "user"
        ]
        assert history_user_texts == ["check context"]

        # Null and empty list are accepted and keep only workspace default.
        for empty_val in (None, [], "   "):
            res = client.post(
                prefix + "/api/sessions",
                json={"extra_contextual_user_messages": empty_val},
            )
            assert res.status_code == 200
            assert res.json()["snapshot"]["extra_contextual_user_messages"] == [
                "workspace default context"
            ]


def test_create_session_model_and_reasoning_effort_overrides(api_setup):
    seen_calls = []

    class StrictModelClient(ModelWithCatalog):
        @property
        def model(self):
            return self._model_name

        @model.setter
        def model(self, value):
            if value == "unsupported-model":
                raise ValueError("unsupported model: unsupported-model")
            self._model_name = value

        @property
        def reasoning_effort(self):
            return self._effort

        @reasoning_effort.setter
        def reasoning_effort(self, value):
            if value == "turbo":
                raise ValueError("unsupported reasoning effort: 'turbo'")
            self._effort = value

        async def complete(self, prompt):
            seen_calls.append((self.model, self.reasoning_effort))
            return await super().complete(prompt)

    def configure(session):
        strict = StrictModelClient(
            response_factory=lambda prompt, count: ModelResponse([AssistantMessage("done")]),
            model="scripted-model",
        )
        session.runtime.agent.model_client = strict

    app, prefix = api_setup(configure)
    with TestClient(app) as client:
        existing = client.get(prefix + "/api/sessions").json()["sessions"]
        for bad_payload in (
            {"model": 123},
            {"model": True},
            {"model": ""},
            {"model": "   "},
            {"model": "two words"},
            {"model": "bad\nmodel"},
            {"model": "gpt-5\r\n"},
            {"model": "\tgpt-5"},
            {"reasoning_effort": 123},
            {"reasoning_effort": False},
            {"reasoning_effort": ""},
            {"reasoning_effort": "   "},
            {"reasoning_effort": "low high"},
            {"reasoning_effort": "bad\teffort"},
            {"reasoning_effort": "\thigh\n"},
        ):
            resp = client.post(prefix + "/api/sessions", json=bad_payload)
            assert resp.status_code == 422
        for raw_surrogate in (
            b'{"title": "\\ud800"}',
            b'{"extra_contextual_user_messages": ["\\ud800"]}',
            b'{"model": "\\ud800"}',
            b'{"reasoning_effort": "\\ud800"}',
        ):
            resp = client.post(
                prefix + "/api/sessions",
                content=raw_surrogate,
                headers={"Content-Type": "application/json"},
            )
            assert resp.status_code == 422
        assert client.get(prefix + "/api/sessions").json()["sessions"] == existing

        # Unsupported model or unsupported reasoning_effort for known built-in model fails with 400 and leaves ZERO dirty tab.
        rejected = client.post(
            prefix + "/api/sessions",
            json={"title": "Should Not Exist", "model": "unsupported-model"},
        )
        assert rejected.status_code == 400
        assert "unsupported model" in rejected.json()["detail"]
        rejected_effort = client.post(
            prefix + "/api/sessions",
            json={"title": "Bad Effort", "model": "gpt-6.2-sol", "reasoning_effort": "turbo"},
        )
        assert rejected_effort.status_code == 400
        assert "unsupported reasoning effort" in rejected_effort.json()["detail"]
        assert client.get(prefix + "/api/sessions").json()["sessions"] == existing

        # Valid model & reasoning_effort apply BEFORE the optional initial prompt runs.
        created = client.post(
            prefix + "/api/sessions",
            json={
                "title": "Override Test",
                "model": "another-model",
                "reasoning_effort": "high",
                "prompt": "hello override",
            },
        )
        assert created.status_code == 200, created.text
        body = created.json()
        sid = body["session_id"]
        assert body["snapshot"]["model"] == "another-model:high"
        wait_submission(client, prefix + "/api/sessions/" + sid, body["submission_id"])
        assert seen_calls == [("another-model", "high")]

        state = client.get(prefix + "/api/sessions/" + sid + "/state").json()["state"]
        assert state["model"] == {"name": "another-model", "reasoning_effort": "high"}
        snap = client.get(prefix + "/api/session", params={"session_id": sid}).json()["snapshot"]
        assert snap["model"] == "another-model:high"
        assert [t["kind"] for t in snap["turns"]] == ["assistant"]

        # reasoning_effort="default" clears explicit effort; null keeps profile default.
        reset_resp = client.post(
            prefix + "/api/sessions",
            json={"model": "another-model", "reasoning_effort": "default"},
        )
        assert reset_resp.status_code == 200
        assert reset_resp.json()["snapshot"]["model"] == "another-model:default"
        null_resp = client.post(
            prefix + "/api/sessions",
            json={"model": None, "reasoning_effort": None},
        )
        assert null_resp.status_code == 200
        assert null_resp.json()["snapshot"]["model"] == "scripted-model:default"
