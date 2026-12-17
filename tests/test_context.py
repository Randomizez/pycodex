import re
import subprocess
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from pycodex import (
    AssistantMessage,
    ContextConfig,
    ContextManager,
    ContextMessage,
    ModelResponse,
    ResponsesModelClient,
    ResponsesProviderConfig,
    ToolCall,
    ToolRegistry,
    ToolResult,
    UserMessage,
)
from pycodex.context import DEFAULT_MODEL_SLUG
from pycodex.tools import ToolContext
from pycodex.utils.model_metadata import load_models_by_slug, model_metadata
from responses_server.payload_processors import post_process_outcomming_request
from responses_server.request_translation import build_outcomming_request
from tests.fakes import ScriptedModelClient, make_agent, make_tools


@pytest.mark.parametrize("tool_type", ["function", "custom"])
def test_prompt_filters_orphan_outputs_without_changing_history(tool_type):
    other_type = "custom" if tool_type == "function" else "function"
    call = ToolCall("matched", "fixture", "input", tool_type=tool_type)
    result = ToolResult("matched", "fixture", "kept", tool_type=tool_type)
    pending = ToolCall("pending", "fixture", "input", tool_type=tool_type)
    history = [
        UserMessage("hello"), call, result,
        ToolResult("missing", "fixture", "orphan", tool_type=tool_type),
        ToolResult("matched", "fixture", "wrong type", tool_type=other_type),
        pending,
    ]
    original = tuple(history)
    manager = ContextManager(ContextConfig())

    prompt = manager.build_prompt(history, [], False)

    assert [item for item in prompt.input if isinstance(item, (ToolCall, ToolResult))] == [
        call, result, pending,
    ]
    assert tuple(history) == original
    assert manager.build_prompt(history, [], False).input == prompt.input


def test_context_manager_resolves_base_instructions_precedence(tmp_path) -> "None":
    instructions_file = tmp_path / "instructions.md"
    instructions_file.write_text("from model file\n")
    config = ContextConfig(
        model="step-5", code_mode_only=True, model_instructions_file=instructions_file,
    )
    assert ContextManager(config).resolve_base_instructions() == "from model file"
    config = replace(config, base_instructions="from config")
    assert ContextManager(config).resolve_base_instructions() == "from config"
    config = replace(config, base_instructions_override="from override")
    assert ContextManager(config).resolve_base_instructions() == "from override"


def test_context_manager_resolves_model_instructions_from_models_json() -> "None":
    manager = ContextManager(
        config=ContextConfig(model="step-5-preview", personality="pragmatic")
    )

    instructions = manager.resolve_base_instructions()

    assert instructions.startswith("You are Codex, a coding agent based on Step-5 Preview.")
    assert "You are a deeply pragmatic, effective software engineer." in instructions
    assert "Always use apply_patch for manual code edits." in instructions


def test_context_manager_resolves_gpt56_model_metadata() -> "None":
    manager = ContextManager(config=ContextConfig(model="gpt-5.6-sol"))

    instructions = manager.resolve_base_instructions()

    assert instructions.startswith("You are Codex, an agent based on GPT-5.")
    assert "curious, rich personality" in instructions
    assert manager.resolve_model_max_context_window() == 272000
    assert manager.resolve_model_context_window() == 258400


def test_gpt63_astra_catalog_and_prompt():
    manager = ContextManager(ContextConfig(model="my-deployment", model_slug="gpt-6.3-astra"))
    entry = manager.config.model_catalog["gpt-6.3-astra"]
    assert entry["display_name"] == "GPT-6.3-Astra"
    assert [level["effort"] for level in entry["supported_reasoning_levels"]] == [
        "low", "medium", "high", "xhigh", "max", "ultra", "persistent",
    ]
    assert entry["input_modalities"] == ["text", "image", "audio"]
    assert "## Writing for others" in manager.resolve_base_instructions()
    assert manager.resolve_code_mode_only()
    assert manager.resolve_model_max_context_window() == 272000
    assert manager.resolve_model_context_window() == 258400
    assert entry["max_context_window"] == 872000


def test_astra_persistent_deadline_tracks_root_turn_and_renews(monkeypatch, tmp_path):
    now = datetime(2026, 12, 1, 1, 2, 3, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr("pycodex.context.datetime", Clock)
    manager = ContextManager(ContextConfig(
        model="gpt-6.3-astra", cwd=tmp_path, codex_home=tmp_path,
        include_environment_context=False,
    ))
    manager.agent_path = "/root"
    history = [UserMessage("task")]

    def developer_texts(turn_id="first", effort="persistent"):
        prompt = manager.build_prompt(history, [], False, turn_id, effort)
        return [item.text for item in prompt.input if item.role == "developer" and item.text]

    manager.start_turn("first")
    assert not any("<persistent_mode>" in text for text in developer_texts(effort="low"))
    now += timedelta(hours=1)
    manager.start_turn("first")  # A steer can reopen the same logical turn.
    first = developer_texts()
    assert sum("<persistent_mode>" in text for text in first) == 1
    assert first[-2].endswith("The task deadline is 2026-12-02 01:02:03 UTC.")
    assert first[-1] == "<current_time_reminder>It is 2026-12-01 02:02:03 UTC.</current_time_reminder>"
    assert developer_texts() == first
    first_input = manager.build_prompt(history, [], False, "first", "persistent").input
    history.append(AssistantMessage("working"))
    now += timedelta(hours=11)
    preview = manager.build_prompt(history, [], False, "first", "persistent", capture_context=False).input
    renewed = manager.build_prompt(history, [], False, "first", "persistent").input
    assert renewed == preview
    assert renewed[:len(first_input)] == first_input
    assert "2026-12-02 13:02:03 UTC. This replaces the previous task deadline." in renewed[-2].text
    assert "2026-12-01 13:02:03 UTC." in renewed[-1].text
    now += timedelta(days=3, minutes=1)
    assert "The task deadline is 2026-12-05 13:03:03 UTC." in developer_texts()[-2]
    now += timedelta(seconds=20)
    history.append(UserMessage("follow-up"))
    second = manager.build_prompt(history, [], False, "second", "persistent").input
    assert second[:len(renewed)] == renewed
    assert second[-2].text.endswith("The task deadline is 2026-12-05 13:03:23 UTC.")
    assert developer_texts("second", "high")[-1] == "The previous reasoning budget and deadline no longer apply."
    manager.reset_history_context()
    manager.agent_path = "/root/child"
    child = developer_texts("child")
    assert any("<persistent_mode>" in text for text in child)
    assert not any("The task deadline is " in text for text in child)
    manager.set_model("gpt-6.2-astra")
    assert "no longer apply" in developer_texts()[-1]
    assert history == [UserMessage("task"), AssistantMessage("working"), UserMessage("follow-up")]


@pytest.mark.parametrize(
    "slug, expected",
    [
        ("gpt-6-astra:caishi-azure", "gpt-6-astra"),
        ("custom/gpt-6.3-astra:azure", "gpt-6.3-astra"),
        ("custom/gpt-6-astra:azure", "gpt-6-astra"),
        ("step-3.5-flash-2603:local", "step-3.5-flash-2603"),
        ("step4pro-v2-final", None),
        ("step5-merge492mm-2315g56-b300-1113", None),
        ("gemini-4-argon-preview", "gemini-4"),
        ("gemini-4-carbon-high", "gemini-4"),
        ("custom/gemini-4-argon-preview", "gemini-4"),
        ("invalid.namespace/gpt-5.4", None),
        ("provider/nested/gpt-5.4", None),
        ("/gpt-5.4", None),
        ("unknown-model", None),
        (None, None),
    ],
)
def test_metadata_uses_upstream_longest_prefix(slug, expected):
    catalog = load_models_by_slug()
    metadata = model_metadata(slug, catalog)
    if expected is None:
        assert metadata is None
        return
    assert metadata is model_metadata(expected, catalog)
    manager = ContextManager(ContextConfig(model=slug))
    reference = ContextManager(ContextConfig(model=expected))
    assert manager.resolve_base_instructions() == reference.resolve_base_instructions()
    assert (
        manager.resolve_model_max_context_window()
        == reference.resolve_model_max_context_window()
    )
    assert (
        manager.resolve_model_context_window()
        == reference.resolve_model_context_window()
    )
    assert (
        manager.resolve_auto_compact_token_limit()
        == reference.resolve_auto_compact_token_limit()
    )


@pytest.mark.parametrize(
    "model, guidance", [("gpt-5.4", True), ("gpt-6-astra:azure", False)]
)
def test_skills_guidance_follows_model_metadata(tmp_path, model, guidance):
    skill = tmp_path / "skills" / ".system" / "fixture" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: fixture\ndescription: Fixture skill.\n---\n")
    manager = ContextManager(ContextConfig(model=model, codex_home=tmp_path))
    text = manager._build_skills_instructions()
    assert "(file: r0/fixture/SKILL.md)" in text
    assert ("### How to use skills" in text) is guidance
    if guidance:
        assert "read its `SKILL.md` completely" in text
        assert "Do not delegate reading" in text


@pytest.mark.parametrize("implicit", ["true", "false"])
def test_skill_catalog_respects_yaml_invocation_policy(tmp_path, implicit):
    skill = tmp_path / "skills" / "fixture" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        "---\nname: 'fixture'\ndescription: >-\n  First line\n  second line.\n---\n"
    )
    metadata = skill.parent / "agents" / "openai.yaml"
    metadata.parent.mkdir()
    metadata.write_text("policy: {allow_implicit_invocation: " + implicit + "}\n")
    text = ContextManager(
        ContextConfig(codex_home=tmp_path)
    )._build_skills_instructions()
    if implicit == "false":
        assert text is None
    else:
        assert "fixture: First line second line." in text


@pytest.mark.parametrize(
    "sandbox", ["danger-full-access", "read-only", "workspace-write"]
)
def test_environment_filesystem_matches_default_sandbox(tmp_path, sandbox):
    from xml.etree import ElementTree

    workspace = tmp_path / """a&b<"'>"""
    workspace.mkdir()
    manager = ContextManager(ContextConfig(cwd=workspace, sandbox_mode=sandbox))
    text = manager._serialize_environment_context()
    document = ElementTree.fromstring(text)
    assert document.findtext("cwd") == str(workspace)
    assert document.findtext("filesystem/workspace_roots/root") == str(workspace)
    assert "&amp;" in text and "&apos;" in text and "&quot;" in text
    profile = document.find("filesystem/permission_profile")
    if sandbox == "danger-full-access":
        assert profile.attrib == {"type": "disabled"}
        assert profile.find("file_system").attrib == {"type": "unrestricted"}
    else:
        assert profile.attrib == {"type": "managed"}
        entries = profile.findall("file_system/entry")
        assert entries[0].attrib == {"access": "read"}
        assert entries[0].findtext("special") == ":root"
        assert len(entries) == (1 if sandbox == "read-only" else 7)
        if sandbox == "workspace-write":
            assert entries[1].findtext("path") == str(workspace)
            assert [entry.findtext("path") for entry in entries[-3:]] == [
                str(workspace / name) for name in (".git", ".agents", ".codex")
            ]


def test_context_manager_resolves_auto_compact_limit_from_config() -> "None":
    manager = ContextManager(config=ContextConfig(model_auto_compact_token_limit=12345))

    assert manager.resolve_auto_compact_token_limit() == 12345


def test_context_manager_resolves_max_length_override():
    manager = ContextManager(
        ContextConfig(model="gpt-5.6-sol", model_context_window=100000)
    )
    assert manager.resolve_model_max_context_window() == 100000
    assert manager.resolve_model_context_window() == 95000


def test_context_manager_reads_auto_compact_limit_from_codex_config(tmp_path) -> "None":
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                'model = "demo-model"',
                'model_provider = "demo"',
                "model_auto_compact_token_limit = 12345",
                "[model_providers.demo]",
                'base_url = "https://example.com/v1"',
            ]
        )
    )

    manager = ContextManager(
        replace(
            ContextConfig.from_codex_config(config_path),
            include_permissions_instructions=False,
            include_skills_instructions=False,
        )
    )

    assert manager.resolve_auto_compact_token_limit() == 12345


def test_context_manager_accepts_explicit_cwd(tmp_path, monkeypatch) -> "None":
    explicit_cwd = tmp_path / "workspace"
    explicit_cwd.mkdir()
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    manager = ContextManager(ContextConfig(cwd=explicit_cwd))

    assert manager.cwd == explicit_cwd.resolve()


@pytest.mark.parametrize(
    "model",
    ["step-3.5-flash", "step-3.5-flash-2603", "step-3.7-flash", "step-5-preview", "step-5"],
)
def test_context_manager_resolves_model_instructions_from_step_models_json_entry(
    model,
) -> "None":
    manager = ContextManager(config=ContextConfig(model=model, personality="pragmatic"))
    direct = ContextManager(replace(manager.config, code_mode_only=False))
    code = ContextManager(replace(manager.config, code_mode_only=True))
    instructions = direct.resolve_base_instructions()

    assert instructions.startswith("You are Codex, a coding agent based on Step-")
    assert "GPT-5" not in instructions
    assert "You are a deeply pragmatic, effective software engineer." in instructions
    assert "Always use apply_patch for manual code edits." in instructions
    assert "multi_tool_use.parallel" not in instructions

    assert "Python Code Mode" not in instructions
    assert code.resolve_base_instructions().startswith(
        instructions.rstrip() + "\n\n# Python Code Mode"
    )
    assert manager.resolve_code_mode_only() == (model == "step-5")
    expected = code if model == "step-5" else direct
    assert manager.resolve_base_instructions() == expected.resolve_base_instructions()


def test_step_code_mode_follows_selected_metadata():
    config = ContextConfig(model="deployment", model_slug="step-5")
    step = ContextManager(config).resolve_base_instructions()
    assert step == ContextManager(
        ContextConfig(model="vendor/step-5:local")
    ).resolve_base_instructions()
    assert step.count("# Python Code Mode") == 1

    manager = ContextManager(replace(config, model_slug=None))
    assert "# Python Code Mode" not in manager.resolve_base_instructions()
    manager.set_model("step-5")
    assert manager.resolve_base_instructions() == step
    manager.set_model("gpt-6.3-astra")
    assert "# Python Code Mode" not in manager.resolve_base_instructions()


@pytest.mark.asyncio
async def test_step_code_mode_examples_preserve_source_lines_and_apply_patch(tmp_path):
    context = ContextManager(ContextConfig(
        model="step-5", cwd=tmp_path, codex_home=tmp_path,
    ))
    client = ResponsesModelClient(ResponsesProviderConfig(
        "step-5", "stepfun", "https://example.invalid/v1", None,
    ))
    registry = make_tools()
    specs = registry.model_visible_specs(context.resolve_code_mode_only())

    def messages(history):
        prompt = context.build_prompt(history, specs, True)
        request = build_outcomming_request(client._build_payload(prompt))
        return post_process_outcomming_request(request, "stepfun")["messages"]

    source = 'def greet(name):\n    return "Hi " + name\n'
    test_source = 'from app import greet\nassert greet("Sam") == "Hello Sam"\n'
    (tmp_path / "app.py").write_text(source)
    (tmp_path / "test_app.py").write_text(test_source)
    history = [UserMessage("Fix the greeting.")]
    tool_context = ToolContext("test", (), tmp_path)
    try:
        visible = {spec.name for spec in specs}
        assert {"exec", "wait"} <= visible
        assert not {"exec_command", "apply_patch"} & visible
        system = messages(history)[0]
        assert system["role"] == "system"
        guide = system["content"].partition("# Python Code Mode")[2]
        read, edit = re.findall(r"```python\n(.*?)```", guide, re.DOTALL)
        assert "await asyncio.gather(" in read
        for name, example in (("read", read), ("edit", edit)):
            call = ToolCall(name, "exec", example, tool_type="custom")
            result = await registry.execute(call, tool_context)
            assert not result.is_error, result.output
            history.extend([call, result])
        output = next(m["content"] for m in messages(history) if m["role"] == "tool")
        assert source in output and test_source in output
        assert (tmp_path / "app.py").read_text() == source.replace("Hi", "Hello")
    finally:
        await registry.runtime_environment.close()


def test_context_manager_unmatched_model_falls_back_to_default_model_slug() -> "None":
    assert DEFAULT_MODEL_SLUG == "step-5"
    step5_manager = ContextManager(
        config=ContextConfig(model="step-5", personality="pragmatic", code_mode_only=False)
    )
    assert step5_manager.resolve_model_max_context_window() == 512000

    unmatched = ContextManager(
        config=ContextConfig(model="unknown-custom-model", personality="pragmatic")
    )
    assert unmatched.resolve_model_max_context_window() is None
    assert not unmatched.resolve_code_mode_only()
    assert (
        unmatched.resolve_base_instructions()
        == step5_manager.resolve_base_instructions()
    )
    assert ContextManager(ContextConfig()).resolve_base_instructions().startswith(
        "You are Codex, a coding agent based on Step-5."
    )


def test_context_manager_builds_official_style_context_messages(
    tmp_path,
    monkeypatch,
) -> "None":
    codex_home = tmp_path / "codex-home"
    skills_root = codex_home / "skills"
    skills_root.mkdir(parents=True)
    (codex_home / "AGENTS.md").write_text("global rules")
    (skills_root / "alpha").mkdir()
    (skills_root / "alpha" / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                'name: "alpha"',
                'description: "Alpha skill description."',
                "---",
                "",
                "# Alpha",
            ]
        )
    )
    (skills_root / ".system" / "omega").mkdir(parents=True)
    (skills_root / ".system" / "omega" / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                'name: "omega"',
                'description: "Omega skill description."',
                "---",
                "",
                "# Omega",
            ]
        )
    )
    config_path = codex_home / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                'user_instructions = "config rules"',
                'developer_instructions = "developer rules"',
                'base_instructions = "base rules"',
                "project_doc_max_bytes = 1024",
                'approval_policy = "never"',
                'sandbox_mode = "danger-full-access"',
            ]
        )
    )

    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / ".git").mkdir()
    (repo_root / "AGENTS.md").write_text("root project rules")
    nested = repo_root / "pkg"
    nested.mkdir()
    (nested / "AGENTS.md").write_text("nested default rules")
    (nested / "AGENTS.override.md").write_text("nested override rules")
    monkeypatch.chdir(nested)
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.setenv("TZ", "Asia/Hong_Kong")

    manager = ContextManager(
        replace(
            ContextConfig.from_codex_config(config_path),
            base_instructions_override="override rules",
        )
    )

    prompt = manager.build_prompt([UserMessage(text="hello")], [], True)

    assert prompt.base_instructions == "override rules"
    assert [type(item).__name__ for item in prompt.input] == [
        "ContextMessage",
        "ContextMessage",
        "UserMessage",
    ]

    developer_message = prompt.input[0]
    assert isinstance(developer_message, ContextMessage)
    assert developer_message.role == "developer"
    assert developer_message.content_items is not None
    developer_texts = [item["text"] for item in developer_message.content_items]
    assert developer_texts[0] == "developer rules"
    assert len(developer_texts) == 3
    assert developer_texts[1].startswith("<skills_instructions>")
    assert (
        "- alpha: Alpha skill description. (file: r0/alpha/SKILL.md)"
        in developer_texts[1]
    )
    assert (
        "- omega: Omega skill description. (file: r1/omega/SKILL.md)"
        in developer_texts[1]
    )
    assert developer_texts[1].index("- omega:") < developer_texts[1].index("- alpha:")
    assert "- `r0` = `{0}`".format(skills_root) in developer_texts[1]
    assert "- `r1` = `{0}/.system`".format(skills_root) in developer_texts[1]
    assert developer_texts[2].startswith("<permissions instructions>")
    assert "Approval policy is currently never." in developer_texts[2]

    contextual_user_message = prompt.input[1]
    assert isinstance(contextual_user_message, ContextMessage)
    assert contextual_user_message.role == "user"
    assert contextual_user_message.content_items is not None
    user_texts = [item["text"] for item in contextual_user_message.content_items]
    assert len(user_texts) == 2
    assert f"# AGENTS.md instructions for {nested.resolve()}" in user_texts[0]
    assert "config rules" in user_texts[0]
    assert "global rules" in user_texts[0]
    assert "--- project-doc ---" in user_texts[0]
    assert "root project rules" in user_texts[0]
    assert "nested override rules" in user_texts[0]
    assert "nested default rules" not in user_texts[0]
    assert "<environment_context>" in user_texts[1]
    assert "<shell>zsh</shell>" in user_texts[1]
    assert (
        f"<current_date>{datetime.now().date().isoformat()}</current_date>"
        in user_texts[1]
    )
    assert "<timezone>Asia/Hong_Kong</timezone>" in user_texts[1]


@pytest.mark.parametrize("developer_instructions", [None, "developer rules"])
def test_context_manager_only_includes_enabled_developer_instructions(
    developer_instructions,
):
    manager = ContextManager(
        ContextConfig(
            developer_instructions=developer_instructions,
            include_permissions_instructions=False,
            include_skills_instructions=False,
        )
    )
    prompt = manager.build_prompt([UserMessage("hello")], [], True)
    developer_messages = [
        item
        for item in prompt.input
        if isinstance(item, ContextMessage) and item.role == "developer"
    ]
    assert [
        part["text"] for item in developer_messages for part in item.content_items
    ] == ([] if developer_instructions is None else [developer_instructions])


@pytest.mark.parametrize("user_instructions", [None, "user rules"])
def test_context_manager_can_omit_host_environment(tmp_path, monkeypatch, user_instructions):
    def unexpected_workspace_metadata(cwd):
        raise AssertionError("host workspace metadata must not be collected")

    monkeypatch.setattr(
        "pycodex.context.get_workspace_turn_metadata", unexpected_workspace_metadata,
    )
    manager = ContextManager(ContextConfig(
        cwd=tmp_path,
        developer_instructions="developer rules",
        user_instructions=user_instructions,
        extra_contextual_user_messages=("extra context",),
        include_permissions_instructions=False,
        include_skills_instructions=False,
        include_environment_context=False,
    ))
    prompt = manager.build_prompt([UserMessage("hello")], [], True, turn_id="turn_a")
    text = repr(prompt.input)
    assert "<environment_context>" not in text
    assert str(tmp_path) not in text
    assert "developer rules" in text
    assert "extra context" in text
    if user_instructions is not None:
        assert "# User instructions" in text
        assert user_instructions in text
    assert prompt.input[-1] == UserMessage("hello")
    assert prompt.turn_metadata == {"turn_id": "turn_a"}


def test_context_manager_includes_extra_contextual_user_messages() -> "None":
    manager = ContextManager(
        ContextConfig(
            extra_contextual_user_messages=(
                "",
                "Current workspace board file: ./board.html",
            ),
            include_permissions_instructions=False,
            include_skills_instructions=False,
        )
    )

    prompt = manager.build_prompt([UserMessage(text="hello")], [], True)

    contextual_user_message = prompt.input[0]
    assert isinstance(contextual_user_message, ContextMessage)
    assert contextual_user_message.content_items is not None
    texts = [item["text"] for item in contextual_user_message.content_items]
    assert texts[-1] == "Current workspace board file: ./board.html"
    assert prompt.input[-1] == UserMessage(text="hello")


@pytest.mark.asyncio
async def test_agent_injects_context_without_polluting_history(
    tmp_path,
    monkeypatch,
) -> "None":
    model = ScriptedModelClient([ModelResponse(items=[AssistantMessage(text="done")])])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("TZ", "Asia/Hong_Kong")
    config = ContextConfig(
        base_instructions_override="base rules",
        developer_instructions="developer rules",
        user_instructions="user rules",
        approval_policy="never",
        sandbox_mode="danger-full-access",
        include_skills_instructions=False,
    )

    agent = make_agent(model, ToolRegistry(), config)
    result = await agent.run_turn([UserMessage("hello")])

    prompt = model.prompts[0]
    assert prompt.base_instructions == "base rules"
    assert prompt.turn_id == result.turn_id
    assert prompt.turn_metadata == {
        "turn_id": result.turn_id,
        "sandbox": "none",
    }
    assert isinstance(prompt.input[0], ContextMessage)
    assert isinstance(prompt.input[1], ContextMessage)
    assert prompt.input[2] == UserMessage(text="hello")

    developer_message = prompt.input[0]
    assert developer_message.content_items is not None
    assert len(developer_message.content_items) == 2
    assert developer_message.content_items[1]["text"].startswith(
        "<permissions instructions>"
    )
    assert developer_message.content_items[0]["text"] == "developer rules"

    contextual_user_message = prompt.input[1]
    assert contextual_user_message.content_items is not None
    assert len(contextual_user_message.content_items) == 2
    assert contextual_user_message.content_items[0]["text"].startswith(
        f"# AGENTS.md instructions for {tmp_path.resolve()}"
    )
    assert contextual_user_message.content_items[1]["text"].startswith(
        "<environment_context>"
    )

    assert result.history == (
        UserMessage(text="hello"),
        AssistantMessage(text="done"),
    )


@pytest.mark.parametrize("timeout_command", ["rev-parse", "status"])
def test_first_prompt_omits_timed_out_git_metadata(tmp_path, monkeypatch, timeout_command):
    def run_git(command, **options):
        assert command[0] == "git"
        assert options["stdin"] == subprocess.DEVNULL
        assert options["encoding"] == "utf-8"
        assert options["errors"] == "replace"
        assert 0 < options["timeout"] <= 5
        if command[1] == timeout_command:
            raise subprocess.TimeoutExpired(command, options["timeout"])
        stdout = {
            ("rev-parse", "--show-toplevel"): str(tmp_path),
            ("rev-parse", "HEAD"): "abc123",
            ("remote",): "",
        }[tuple(command[1:])]
        return subprocess.CompletedProcess(command, 0, stdout=stdout)

    manager = ContextManager(ContextConfig(cwd=tmp_path, include_skills_instructions=False))
    monkeypatch.setattr("pycodex.utils.get_env.subprocess.run", run_git)
    prompt = manager.build_prompt([UserMessage("hello")], [], False, turn_id="first")
    expected = {"turn_id": "first", "sandbox": "none"}
    if timeout_command == "status":
        expected["workspaces"] = {str(tmp_path): {"latest_git_commit_hash": "abc123"}}
    assert prompt.turn_metadata == expected


def test_context_manager_keeps_workspaces_within_same_turn(
    monkeypatch, tmp_path
) -> "None":
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "pycodex.context.get_workspace_turn_metadata",
        lambda _cwd: {
            "workspaces": {
                str(tmp_path.resolve()): {
                    "latest_git_commit_hash": "abc123",
                    "associated_remote_urls": {"origin": "git@example.com/repo.git"},
                    "has_changes": True,
                }
            }
        },
    )
    manager = ContextManager(
        config=ContextConfig(
            approval_policy="never",
            sandbox_mode="danger-full-access",
            include_skills_instructions=False,
        ),
    )

    first = manager.get_turn_metadata("turn_a")
    second_same_turn = manager.get_turn_metadata("turn_a")
    third_new_turn = manager.get_turn_metadata("turn_b")

    assert list(first) == ["turn_id", "workspaces", "sandbox"]
    assert list(second_same_turn) == ["turn_id", "workspaces", "sandbox"]
    assert second_same_turn["workspaces"] == first["workspaces"]
    assert list(third_new_turn) == ["turn_id", "sandbox"]


def test_context_manager_append_extra_contextual_user_messages(tmp_path) -> "None":
    manager = ContextManager(
        config=ContextConfig(
            cwd=tmp_path,
            include_environment_context=False,
            include_permissions_instructions=False,
            include_skills_instructions=False,
            project_doc_max_bytes=0,
            extra_contextual_user_messages=("workspace canvas",),
        )
    )
    assert manager.extra_contextual_user_messages == ("workspace canvas",)

    updated = manager.append_extra_contextual_user_messages("  session role  ")
    assert updated == ("workspace canvas", "session role")
    updated = manager.append_extra_contextual_user_messages(["", "   ", "extra note"])
    assert updated == ("workspace canvas", "session role", "extra note")
    assert manager.extra_contextual_user_messages == (
        "workspace canvas",
        "session role",
        "extra note",
    )
    assert manager.config.extra_contextual_user_messages == (
        "workspace canvas",
        "session role",
        "extra note",
    )

    prompt = manager.build_prompt([UserMessage(text="hello")], [], False)
    user_context = [
        item for item in prompt.input if isinstance(item, ContextMessage) and item.role == "user"
    ]
    assert len(user_context) == 1
    assert [part["text"] for part in user_context[0].content_items] == [
        "workspace canvas",
        "session role",
        "extra note",
    ]
    assert prompt.input[-1] == UserMessage(text="hello")

    for invalid in (None, 123, b"bytes", {"a": 1}, ["ok", 42], ["ok", None]):
        with pytest.raises(TypeError):
            manager.append_extra_contextual_user_messages(invalid)
