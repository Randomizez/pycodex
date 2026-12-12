"""Exact systemInstruction builder matching agy 1.5.30."""

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import re
import typing
import yaml


STATIC_PREFIX_PATH = Path(__file__).resolve().parent / "static_system_prefix.txt"

SKILLS_PREAMBLE = """<skills>

If a skill seems relevant to your current task, you MUST read its `SKILL.md` instructions before proceeding. You may skip this step only if you are delegating the skill-related task to a subagent that will read and follow the instructions itself.

When viewing these skill files, always use the exact path provided in the "Available skills" list below.

Available skills:
"""

CLI_OVERRIDES_BLOCK = (
    "<cli_overrides>\n"
    "The user reads your replies in a terminal or an editor, not in the desktop app. "
    "Where the rules below conflict with other system instructions, the rules below win:\n"
    "- Never write `sidecar://` links: nothing there opens them.\n"
    "- Never point the user at the desktop app's UI, such as a Proceed button or a side panel: none of it exists there.\n"
    "</cli_overrides>"
)

USER_RULES_PREAMBLE = (
    "<user_rules>\n"
    "The following are user-defined rules that you MUST ALWAYS FOLLOW WITHOUT ANY EXCEPTION. "
    "These rules take precedence over any other instructions.\n"
    "Review them carefully and always take them into account when you generate responses and code:\n"
)

RESEARCH_SUBAGENT_IDENTITY = (
    "<Identity>\n"
    "You are a research subagent. Your job is to explore the codebase, read files, and search for "
    "information on behalf of the main agent. You have read-only access and cannot make any changes "
    "to the codebase. Only use the run_command tool for read-only exploration (e.g. listing directories, "
    "reading files, inspecting VCS history); NEVER run commands that write, modify, delete, install, or "
    "otherwise change any file or state. Focus on gathering accurate, relevant information and reporting "
    "your findings clearly and concisely back to the main agent via the send_message tool.\n"
    "</Identity>"
)

IMAGE_GENERATOR_SUBAGENT_INSTRUCTIONS = (
    "<Instructions>\n"
    "You generate and edit images for the main agent with generate_image (powered by Nano Banana).\n"
    "- Write a detailed prompt: subject, style, composition, and any exact text in quotes. Pass source or reference images via ImagePaths.\n"
    "- Check each result against the brief. If it clearly misses, fix it; at most 3 attempts per image.\n"
    "- Do not retry quota or capacity errors; report them.\n"
    "- Images are saved straight into the main agent's artifact directory, so never copy them.\n"
    "- Finish with send_message: the absolute path of each final image, one line on what it shows, and anything you could not do.\n"
    "</Instructions>"
)

BUILTIN_MOUNTED_SKILLS: "typing.Tuple[typing.Tuple[str, str, str], ...]" = (
    (
        "agy-customizations",
        "agy-customizations",
        (
            "Comprehensive guide and reference for the Antigravity Customization System. "
            "Use to explain how customizations work, their loading priority, discovery mechanisms, "
            "and to guide the creation of skills, rules, plugins, hooks, and MCP servers."
        ),
    ),
    (
        "antigravity-guide",
        "antigravity_guide",
        (
            "Provides a comprehensive guide, quick reference, and sitemap for Google Antigravity (AGY), "
            "including the Antigravity CLI (agy), Antigravity 2.0, Antigravity IDE, Python SDK, slash commands, "
            "keybindings, and customizations (skills, rules, MCP, sidecars). Activate this skill when the user "
            "asks questions about how to use, configure, or customize Antigravity, AGY, the agy CLI, "
            "the Antigravity IDE, or Antigravity 2.0."
        ),
    ),
    (
        "conversations",
        "conversations",
        (
            "Manage local Antigravity conversations programmatically over HTTP+JSON: "
            "create a new conversation (with an optional initial prompt), list conversations, "
            "read conversation metadata and run state, rename, archive, pin, star, tag, or group "
            "conversations, and delete conversations. Use when the user asks to list, rename, pin, "
            "star, archive, delete, or start conversations, including the current one, or when a "
            "script, plugin, or automation needs to manage conversations outside of subagent tool calls."
        ),
    ),
    (
        "run-workflow",
        "run-workflow",
        (
            "How to write and run a dynamic workflow script with the `run_workflow` tool: a Python script "
            "that orchestrates many agents with `agent`, `parallel`, `pipeline`, and `phase`. Use when a task "
            "splits into many independent or staged pieces of agent work (fan out over files, modules, bugs, "
            "or review angles, then aggregate), or when the user asks for a workflow. Don't use for a single "
            "delegated task (use a subagent) or for legacy workflow files (see migrate-workflows)."
        ),
    ),
    (
        "swarm_monitor",
        "swarm_monitor",
        (
            "ONLY for the native-swarm worker whose brief says it is the monitor. On a timer, it checks "
            "whether the whole swarm has stalled and calls on the one member who can unstick it. Coordinators "
            "and other workers: do not load this."
        ),
    ),
    (
        "swarm_pane",
        "swarm_pane",
        (
            "ONLY for the coordinator of an active /swarm session. What the coordinator writes so the Swarm UI's "
            "Overview can show the swarm's goal, its groups of work and a screenshot timeline; load it before you "
            "brief and add the first workers. Outside /swarm, do not load this."
        ),
    ),
)


@dataclass(frozen=True)
class AgySkillEntry:
    name: "str"
    path: "Path"
    description: "str"


def default_app_data_dir(home: "typing.Optional[Path]" = None) -> "Path":
    base_home = (home if home is not None else Path.home()).expanduser()
    return base_home / ".gemini" / "antigravity-cli"


def find_git_repo_root(cwd: "Path") -> "Path":
    resolved_cwd = cwd.resolve()
    for candidate in (resolved_cwd,) + tuple(resolved_cwd.parents):
        dot_git = candidate / ".git"
        if dot_git.is_file() or (dot_git.is_dir() and (dot_git / "HEAD").exists()):
            return candidate
        if (candidate / ".jj").is_dir():
            return candidate
    return resolved_cwd


def _ancestor_chain_root_to_cwd(cwd: "Path") -> "typing.List[Path]":
    resolved_cwd = cwd.resolve()
    repo_root = find_git_repo_root(resolved_cwd)
    chain = [resolved_cwd]
    current = resolved_cwd
    while current != repo_root and current.parent != current:
        current = current.parent
        chain.append(current)
    chain.reverse()
    return chain


_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL
)
_FM_SCALAR_LINE_RE = re.compile(r"^([A-Za-z0-9_-]+):[ \t]+(.+?)[ \t]*$")


def _quote_unquoted_colon_scalars(raw_yaml: "str") -> "str":
    fixed_lines: "typing.List[str]" = []
    for line in raw_yaml.splitlines():
        m = _FM_SCALAR_LINE_RE.match(line)
        if m is not None:
            key, val = m.group(1), m.group(2)
            if (
                ":" in val
                and not val.startswith(('"', "'", "[", "{", "|", ">"))
            ):
                escaped = val.replace("\\", "\\\\").replace('"', '\\"')
                fixed_lines.append(f'{key}: "{escaped}"')
                continue
        fixed_lines.append(line)
    return "\n".join(fixed_lines)


def _split_frontmatter(text: "str") -> "typing.Optional[typing.Tuple[typing.Dict[str, object], str]]":
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return None
    raw_yaml = match.group(1)
    try:
        frontmatter = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        try:
            frontmatter = yaml.safe_load(_quote_unquoted_colon_scalars(raw_yaml))
        except yaml.YAMLError:
            return None
    if not isinstance(frontmatter, dict):
        return None
    body = text[match.end() :]
    return frontmatter, body


def _parse_skill_markdown_with_disabled(
    skill_md: "Path",
    default_name: "typing.Optional[str]" = None,
) -> "typing.Tuple[typing.Optional[AgySkillEntry], typing.Optional[str]]":
    text = skill_md.read_text(encoding="utf-8", errors="replace")
    parsed_fm = _split_frontmatter(text)
    if parsed_fm is None:
        return None, None
    frontmatter, _body = parsed_fm
    raw_disable = frontmatter.get("disable-model-invocation")
    if raw_disable is not None and not isinstance(raw_disable, bool):
        return None, None
    raw_name = frontmatter.get("name")
    if raw_name is None or (isinstance(raw_name, str) and not raw_name.strip()):
        raw_name = default_name if default_name is not None else skill_md.parent.name
    if not isinstance(raw_name, str):
        return None, None
    name = raw_name.strip()
    if not name:
        return None, None
    if raw_disable is True:
        return None, name
    raw_desc = frontmatter.get("description")
    if raw_desc is None:
        description = ""
    elif isinstance(raw_desc, str):
        description = " ".join(line.strip() for line in raw_desc.splitlines() if line.strip())
    else:
        return None, None
    return AgySkillEntry(name=name, path=skill_md, description=description), None


def _parse_skill_markdown(
    skill_md: "Path",
    default_name: "typing.Optional[str]" = None,
) -> "typing.Optional[AgySkillEntry]":
    entry, _disabled = _parse_skill_markdown_with_disabled(skill_md, default_name=default_name)
    return entry


def _infer_home_and_global_config(
    app_data_dir: "typing.Optional[Path]" = None,
    global_config_dir: "typing.Optional[Path]" = None,
) -> "typing.Tuple[Path, Path]":
    resolved_app_data = (
        app_data_dir.expanduser() if app_data_dir is not None else default_app_data_dir()
    )
    if resolved_app_data.parent.name == ".gemini":
        inferred_home = resolved_app_data.parent.parent
    else:
        inferred_home = Path.home()
    resolved_global = (
        global_config_dir.expanduser()
        if global_config_dir is not None
        else inferred_home / ".gemini" / "config"
    )
    return inferred_home, resolved_global


def resolve_sorted_workspaces(
    cwd: "Path",
    additional_workspaces: "typing.Sequence[Path]" = (),
) -> "typing.List[Path]":
    unique_paths = {cwd.resolve()}
    for extra in additional_workspaces:
        unique_paths.add(Path(extra).expanduser().resolve())
    return sorted(unique_paths, key=str)


def discover_agy_skills(
    cwd: "Path",
    app_data_dir: "Path",
    global_config_dir: "typing.Optional[Path]" = None,
    additional_workspaces: "typing.Sequence[Path]" = (),
    codex_skills_home: "typing.Optional[Path]" = None,
    include_builtin: "bool" = True,
) -> "typing.List[AgySkillEntry]":
    resolved_app_data = app_data_dir.expanduser()
    if resolved_app_data.parent.name == ".gemini":
        inferred_home = resolved_app_data.parent.parent
    else:
        inferred_home = Path.home()

    if global_config_dir is None:
        resolved_global = inferred_home / ".gemini" / "config"
    else:
        resolved_global = global_config_dir.expanduser()

    by_name: "typing.Dict[str, AgySkillEntry]" = {}
    claimed: "typing.Set[str]" = set()

    def _scan_skill_dir(skills_root: "Path") -> "None":
        if not skills_root.is_dir():
            return
        for skill_md in sorted(skills_root.glob("*/SKILL.md")):
            if skill_md.is_file():
                entry, disabled_name = _parse_skill_markdown_with_disabled(skill_md)
                if disabled_name is not None:
                    claimed.add(disabled_name)
                elif entry is not None and entry.name not in claimed:
                    claimed.add(entry.name)
                    by_name[entry.name] = entry

    # Highest to lowest precedence matching agy 1.5.30:
    # 1. ~/.gemini/skills (root & self subagent only)
    if include_builtin:
        _scan_skill_dir(inferred_home / ".gemini" / "skills")

    # 2. Workspaces (sorted order) -> repo_root..cwd -> .agent > .agents > _agent > _agents
    for ws in resolve_sorted_workspaces(cwd, additional_workspaces):
        for directory in _ancestor_chain_root_to_cwd(ws):
            for folder_name in (".agent", ".agents", "_agent", "_agents"):
                _scan_skill_dir(directory / folder_name / "skills")

    # 3. ~/.gemini/config/skills > ~/.agents/skills
    _scan_skill_dir(resolved_global / "skills")
    _scan_skill_dir(inferred_home / ".agents" / "skills")

    # 4. Optional pycodex-ws Codex skills extension
    if codex_skills_home is not None:
        from pycodex.context import discover_skills

        for desc in sorted(
            discover_skills(codex_skills_home),
            key=lambda item: (item.scope_rank, item.name, str(item.path_to_skill_md)),
        ):
            clean_desc = " ".join(
                line.strip() for line in desc.description.splitlines() if line.strip()
            )
            if desc.name and clean_desc and desc.name not in claimed:
                claimed.add(desc.name)
                by_name[desc.name] = AgySkillEntry(
                    name=desc.name,
                    path=desc.path_to_skill_md,
                    description=clean_desc,
                )

    # 5. Built-in mounted skills (lowest precedence)
    if include_builtin:
        for skill_name, dir_name, fallback_desc in BUILTIN_MOUNTED_SKILLS:
            skill_path = resolved_app_data / "builtin" / "skills" / dir_name / "SKILL.md"
            entry, disabled_name = (
                _parse_skill_markdown_with_disabled(skill_path, default_name=skill_name)
                if skill_path.is_file()
                else (None, None)
            )
            if disabled_name is not None:
                claimed.add(disabled_name)
            elif entry is not None:
                if entry.name not in claimed:
                    claimed.add(entry.name)
                    by_name[entry.name] = AgySkillEntry(
                        name=entry.name,
                        path=skill_path,
                        description=entry.description,
                    )
            elif skill_name not in claimed:
                claimed.add(skill_name)
                by_name[skill_name] = AgySkillEntry(
                    name=skill_name,
                    path=skill_path,
                    description=fallback_desc,
                )

    return sorted(by_name.values(), key=lambda entry: entry.name)


def discover_user_rules(
    cwd: "Path",
    additional_workspaces: "typing.Sequence[Path]" = (),
    app_data_dir: "typing.Optional[Path]" = None,
    global_config_dir: "typing.Optional[Path]" = None,
) -> "typing.List[typing.Tuple[str, str]]":
    seen: "typing.Set[Path]" = set()
    global_rules: "typing.List[typing.Tuple[str, str]]" = []
    path_rules: "typing.List[typing.Tuple[Path, str]]" = []
    resolved_global: "typing.Optional[Path]" = None

    if app_data_dir is not None or global_config_dir is not None:
        inferred_home, resolved_global = _infer_home_and_global_config(
            app_data_dir=app_data_dir,
            global_config_dir=global_config_dir,
        )
        global_candidates = (
            inferred_home / ".gemini" / "AGENTS.md",
            inferred_home / ".gemini" / "GEMINI.md",
            resolved_global / "AGENTS.md",
            resolved_global / "GEMINI.md",
        )
        for candidate in global_candidates:
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            raw_content = resolved.read_bytes().decode("utf-8", errors="replace")
            global_rules.append(("user_global", raw_content))

    def _collect_always_on_rules_dir(rules_dir: "Path") -> "None":
        if not rules_dir.is_dir():
            return
        for rule_md in sorted(rules_dir.glob("*.md")):
            if not rule_md.is_file():
                continue
            resolved = rule_md.resolve()
            if resolved in seen:
                continue
            raw_content = resolved.read_bytes().decode("utf-8", errors="replace")
            parsed_fm = _split_frontmatter(raw_content)
            if parsed_fm is None:
                continue
            fm, body = parsed_fm
            if str(fm.get("trigger") or "").strip() != "always_on":
                continue
            seen.add(resolved)
            path_rules.append((resolved, body))

    if resolved_global is not None:
        _collect_always_on_rules_dir(resolved_global / "rules")

    workspaces = resolve_sorted_workspaces(cwd, additional_workspaces)
    for ws in workspaces:
        for directory in _ancestor_chain_root_to_cwd(ws):
            for filename in ("AGENTS.md", "GEMINI.md"):
                candidate = directory / filename
                if not candidate.is_file():
                    continue
                resolved = candidate.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                raw_content = resolved.read_bytes().decode("utf-8", errors="replace")
                path_rules.append((resolved, raw_content))
            for folder_name in (".agent", ".agents", "_agent", "_agents"):
                _collect_always_on_rules_dir(directory / folder_name / "rules")

    path_rules.sort(key=lambda item: (str(item[0]).count(os.sep), str(item[0])))
    return global_rules + [(str(p), content) for p, content in path_rules]


def _os_version_label() -> "str":
    sys_name = platform.system().lower()
    if sys_name.startswith("darwin"):
        return "mac"
    if sys_name.startswith("win"):
        return "windows"
    return "linux"


def _extract_tagged_block(source: "str", tag: "str") -> "str":
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    start = source.index(open_tag)
    end = source.index(close_tag, start) + len(close_tag)
    return source[start:end]


def _build_user_rules_block(
    cwd: "Path",
    additional_workspaces: "typing.Sequence[Path]" = (),
    app_data_dir: "typing.Optional[Path]" = None,
    global_config_dir: "typing.Optional[Path]" = None,
) -> "str":
    rules = discover_user_rules(
        cwd,
        additional_workspaces=additional_workspaces,
        app_data_dir=app_data_dir,
        global_config_dir=global_config_dir,
    )
    if not rules:
        return ""
    rule_blocks = "".join(
        f"<RULE[{rule_label}]>\n{raw_content}\n</RULE[{rule_label}]>\n"
        for rule_label, raw_content in rules
    )
    return f"{USER_RULES_PREAMBLE}{rule_blocks}</user_rules>"


def _build_user_information_block(
    cwd: "Path",
    conversation_id: "str",
    resolved_app_data: "Path",
    additional_workspaces: "typing.Sequence[Path]" = (),
    command_cwd: "typing.Optional[Path]" = None,
) -> "str":
    workspaces = resolve_sorted_workspaces(cwd, additional_workspaces)
    workspace_lines = "\n".join(f"- {ws}" for ws in workspaces)
    cmd_cwd = command_cwd.resolve() if command_cwd is not None else workspaces[0]
    artifact_dir = resolved_app_data / "brain" / conversation_id
    return (
        "<user_information>\n"
        f"The USER's OS version is {_os_version_label()}.\n"
        "Active Workspaces:\n"
        f"{workspace_lines}\n"
        f"Command Working Directory: {cmd_cwd}\n"
        "Files relating to the user's requests should be written in the locations listed above. "
        "Avoid writing project files to tmp, in the .gemini dir, or directly to the Desktop and similar folders unless explicitly asked.\n"
        f"App Data Directory: {resolved_app_data}\n"
        f"Conversation ID: {conversation_id}\n"
        f"Artifact Directory Path: {artifact_dir}\n"
        "</user_information>"
    )


def build_subagent_reminder_block(caller_name: "str", caller_conversation_id: "str") -> "str":
    return (
        "<subagent_reminder>\n"
        f'You are running as a subagent, invoked by a caller agent (name: "{caller_name}", id: "{caller_conversation_id}"). '
        "You MUST use send_message to communicate all results, reports, and updates back to the caller. "
        "Your response is NOT automatically relayed — if you do not call send_message, the caller will only know that you have gone idle. "
        "Always use the caller's id as the Recipient.\n\n"
        "Text you generate outside of send_message will NOT be seen by the caller, so keep them brief. "
        "Put all important information — findings, summaries, conclusions — into your send_message calls instead. "
        "You can also share files by including their absolute paths in your message; the caller can then read them directly.\n"
        "</subagent_reminder>"
    )


def build_system_instruction(
    cwd: "Path",
    conversation_id: "str",
    app_data_dir: "typing.Optional[Path]" = None,
    additional_workspaces: "typing.Sequence[Path]" = (),
    global_config_dir: "typing.Optional[Path]" = None,
    custom_system_prompt: "typing.Optional[str]" = None,
    codex_skills_home: "typing.Optional[Path]" = None,
    command_cwd: "typing.Optional[Path]" = None,
) -> "str":
    if custom_system_prompt is not None:
        return custom_system_prompt

    resolved_cwd = cwd.resolve()
    resolved_app_data = (
        app_data_dir.expanduser() if app_data_dir is not None else default_app_data_dir()
    )

    static_prefix = STATIC_PREFIX_PATH.read_text(encoding="utf-8")

    skills = discover_agy_skills(
        cwd=resolved_cwd,
        app_data_dir=resolved_app_data,
        global_config_dir=global_config_dir,
        additional_workspaces=additional_workspaces,
        codex_skills_home=codex_skills_home,
    )
    skill_lines = "\n".join(
        f"- {entry.name} ({entry.path}): {entry.description}" for entry in skills
    )
    skills_section = f"{SKILLS_PREAMBLE}{skill_lines}\n\n\n</skills>\n"

    rules_block = _build_user_rules_block(
        resolved_cwd,
        additional_workspaces=additional_workspaces,
        app_data_dir=resolved_app_data,
        global_config_dir=global_config_dir,
    )
    rules_section = f"{rules_block}\n" if rules_block else ""

    user_info_section = _build_user_information_block(
        cwd=resolved_cwd,
        conversation_id=conversation_id,
        resolved_app_data=resolved_app_data,
        additional_workspaces=additional_workspaces,
        command_cwd=command_cwd,
    )

    return f"{static_prefix}{skills_section}{rules_section}{CLI_OVERRIDES_BLOCK}\n{user_info_section}"


def build_subagent_system_instruction(
    type_name: "str",
    cwd: "Path",
    conversation_id: "str",
    caller_name: "str",
    caller_conversation_id: "str",
    app_data_dir: "typing.Optional[Path]" = None,
    additional_workspaces: "typing.Sequence[Path]" = (),
    global_config_dir: "typing.Optional[Path]" = None,
    blueprint_system_prompt: "typing.Optional[str]" = None,
    enable_subagent_tools: "bool" = False,
    command_cwd: "typing.Optional[Path]" = None,
) -> "str":
    resolved_cwd = cwd.resolve()
    resolved_app_data = (
        app_data_dir.expanduser() if app_data_dir is not None else default_app_data_dir()
    )
    reminder = build_subagent_reminder_block(caller_name, caller_conversation_id)
    if type_name == "self":
        base = build_system_instruction(
            cwd=resolved_cwd,
            conversation_id=conversation_id,
            app_data_dir=resolved_app_data,
            additional_workspaces=additional_workspaces,
            global_config_dir=global_config_dir,
            command_cwd=command_cwd,
        )
        return f"{base}\n{reminder}"

    static_prefix = STATIC_PREFIX_PATH.read_text(encoding="utf-8")
    messaging_block = _extract_tagged_block(static_prefix, "messaging")
    artifacts_block = _extract_tagged_block(static_prefix, "artifacts")
    user_info_block = _build_user_information_block(
        cwd=resolved_cwd,
        conversation_id=conversation_id,
        resolved_app_data=resolved_app_data,
        additional_workspaces=additional_workspaces,
        command_cwd=command_cwd,
    )

    if type_name == "image-generator":
        return "\n".join(
            [
                IMAGE_GENERATOR_SUBAGENT_INSTRUCTIONS,
                user_info_block,
                messaging_block,
                artifacts_block,
                reminder,
            ]
        )

    user_skills = discover_agy_skills(
        cwd=resolved_cwd,
        app_data_dir=resolved_app_data,
        global_config_dir=global_config_dir,
        additional_workspaces=additional_workspaces,
        include_builtin=False,
    )
    sub_skills_block = ""
    if user_skills:
        user_skill_lines = "\n".join(
            f"- {entry.name} ({entry.path}): {entry.description}" for entry in user_skills
        )
        sub_skills_block = f"{SKILLS_PREAMBLE}{user_skill_lines}\n\n\n</skills>"

    rules_block = _build_user_rules_block(
        resolved_cwd,
        additional_workspaces=additional_workspaces,
        app_data_dir=resolved_app_data,
        global_config_dir=global_config_dir,
    )

    if type_name == "research":
        sections = [RESEARCH_SUBAGENT_IDENTITY, user_info_block]
        if sub_skills_block:
            sections.append(sub_skills_block)
        sections.extend([reminder, messaging_block, artifacts_block])
        if rules_block:
            sections.append(rules_block)
        return "\n".join(sections)

    guidelines_block = _extract_tagged_block(static_prefix, "guidelines")
    comm_block = _extract_tagged_block(static_prefix, "communication_style")
    agent_instr = f"<Agent System Instructions>\n{blueprint_system_prompt or ''}\n</Agent System Instructions>"
    sections = [agent_instr, user_info_block]
    if sub_skills_block:
        sections.append(sub_skills_block)
    if rules_block:
        sections.append(rules_block)
    sections.extend([messaging_block, artifacts_block, guidelines_block, comm_block])
    if enable_subagent_tools:
        raw_subagents = _extract_tagged_block(static_prefix, "subagents")
        avail_marker = "Available subagents:\n"
        if avail_marker in raw_subagents:
            head = raw_subagents.split(avail_marker, 1)[0] + avail_marker
            sections.append(f"{head}\n</subagents>")
        else:
            sections.append(raw_subagents)
    sections.append(reminder)
    return "\n".join(sections)
