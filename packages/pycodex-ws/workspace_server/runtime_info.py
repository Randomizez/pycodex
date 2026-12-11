"""Runtime reference text for the user to review and send."""

import json
from pathlib import Path
from urllib.parse import quote, urlsplit

import pycodex
from pycodex.utils.compat import importlib_metadata
from pycodex_router.protocol import normalize_api_url


def _ws_version():
    try:
        return importlib_metadata.version("pycodex-ws")
    except Exception:
        return ""


def _curl_header_command(header_path):
    text = str(header_path)
    is_windows_path = (len(text) >= 2 and text[1] == ":") or "\\" in text
    return '{0} -H "@{1}"'.format("curl.exe" if is_windows_path else "curl", text)


def source_directories():
    return "pycodex={0}; workspace_server={1}".format(
        Path(pycodex.__file__).resolve().parent,
        Path(__file__).resolve().parent,
    )


def runtime_info_prompt(
    session_id, workspace_id, local_url, agent_header_path=None,
):
    path = "/w/" + quote(workspace_id, safe="") if workspace_id else ""
    help_target = "{0}{1}/api/help?session_id={2}".format(
        normalize_api_url(local_url) if local_url is not None else "",
        path,
        quote(session_id, safe=""),
    )
    access = (
        '{0} "{1}"'.format(_curl_header_command(agent_header_path), help_target)
        if agent_header_path is not None
        else "GET {0}".format(help_target)
    )
    return "Collaboration info: {0}\nSource: {1}".format(access, source_directories())


def agent_help_text(
    multi, local_url, router, agent_header_path=None,
    workspace_id=None, session_id=None, summary=None,
):
    ws_ver = _ws_version()
    runtime_label = (
        "Runtime: pycodex / pycodex-ws {0} (reference only).".format(ws_ver)
        if ws_ver
        else "Runtime: pycodex / pycodex-ws (reference only)."
    )
    lines = [
        runtime_label,
        "Source: {0}".format(source_directories()),
    ]
    if session_id is not None and summary is not None:
        lines.append(
            "Workspace: {0}; session: {1}; API ID: {2}\ncwd: {3}".format(
                workspace_id or "(single)",
                summary["title"] or "(untitled)",
                session_id,
                summary["cwd"],
            )
        )
    if local_url is not None:
        path = "/w/" + quote(workspace_id, safe="") if workspace_id else ""
        if workspace_id or not multi:
            lines.append("Local L={0}; current workspace=L{1}".format(normalize_api_url(local_url), path))
        else:
            lines.append("Local L={0}".format(normalize_api_url(local_url)))
        if multi:
            lines.append("GET L/api/workspaces -> workspaces[].id/sessions; B=L/w/<id> (case-sensitive).")
    if agent_header_path is not None:
        lines.append(
            "Access: {0} URL ... (header file: X-Pycodex-Agent-Token: <token>)".format(
                _curl_header_command(agent_header_path)
            )
        )
    if router is not None and router.connected:
        if router.api_url is None:
            lines.append("Router connected. Agent API unavailable. Remote access requires HTTPS.")
        else:
            url = normalize_api_url(router.api_url)
            device_route = getattr(router, "route_id", None) or router.node_id
            lines.append("Router: R={0}; device=/n/{1}".format(url, device_route))
            if agent_header_path is not None:
                lines.append(
                    "G=L/router; GET G{0}/api/workspaces -> workspaces[].url; B=G+url (same header). "
                    "Add ?include_sessions=1 for lightweight workspaces[].sessions.".format(
                        urlsplit(url).path
                    )
                )
            else:
                lines.append(
                    "GET R/api/workspaces -> workspaces[].url; resolve against R to get B. "
                    "Add ?include_sessions=1 for lightweight workspaces[].sessions."
                )
        lines.append(
            "GET B/api/peer-nodes -> peer_nodes[].id/short_id/route; "
            "GET B/api/peer-nodes/<id>/profiles -> peer profiles."
        )
    sender_name = (summary["title"] if summary else "") or "<your agent name>"
    lines += [
        "B=target workspace URL (no trailing /); use its session_id.",
        "GET B/api/sessions -> sessions[].id/title/profile, profiles, default_profile",
        "POST B/api/sessions "
        + json.dumps(
            {"profile": "<profile>", "title": "<title>", "name": sender_name},
            ensure_ascii=False,
        )
        + " -> session_id (optional model, reasoning_effort, extra_contextual_user_messages: str or [str], injected dynamically on every turn; DELETE B/api/sessions/<id> closes a non-last tab)",
        "Set name to your username on each message. Use your session title by default, "
        "or choose a short name if untitled. Start prompt with the message itself.",
        "POST B/api/session/message "
        + json.dumps(
            {"session_id": "<target>", "name": sender_name, "prompt": "<message>"},
            ensure_ascii=False,
        )
        + " -> submission_id (accepted)",
        "If the recipient needs a reply address, include it at the end of the message.",
        "Use plain messages (steer) by default. Add /queue only for an independent follow-up task "
        "that should wait for current work to finish.",
        "GET B/api/session?session_id=<target> -> snapshot.turns, snapshot.extra_contextual_user_messages; match submission_id for status/response/error.",
        'POST B/api/sessions/<target>/read {"final_id": "<last_final_id>"} marks a reply read.',
        "Read each message's author from snapshot.turns[].messages[].name.",
    ]
    return "\n".join(lines) + "\n"
