"""`shell_command` tool for the Python Codex prototype.

Original Codex mapping:
- Corresponds to the original Codex `shell_command` tool.

Expected behavior:
- Execute a shell-script string in the user's shell context.
- Accept the same core input shape as Codex: `command: string`, plus `workdir`,
  `timeout_ms`, and `login`.
- Return a concise text summary including working directory, exit status,
  stdout, and stderr.
"""

import asyncio
import os

from ..protocol import JSONDict, JSONValue
from ..utils.get_env import build_shell_command
from ..utils.process import communicate_with_timeout
from .base_tool import BaseTool, ToolContext

DEFAULT_SHELL_TIMEOUT_MS = 10_000
MAX_OUTPUT_CHARS = 12_000


class ShellCommandTool(BaseTool):
    name = "shell_command"
    description = (
        "Runs a shell command and returns its output.\n"
        "- Always set the `workdir` param when using the shell_command "
        "function. Do not use `cd` unless absolutely necessary."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell script to run in the user's default shell.",
            },
            "workdir": {
                "type": "string",
                "description": "Working directory for the command. Defaults to the turn cwd.",
            },
            "timeout_ms": {
                "type": "integer",
                "description": "Maximum command runtime. Defaults to 10000 ms.",
            },
            "login": {
                "type": "boolean",
                "description": "True runs with login shell semantics; false disables them. Defaults to true.",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    }
    supports_parallel = False

    async def run(self, context: "ToolContext", args: "JSONDict") -> "JSONValue":
        command = str(args.get("command", "")).strip()
        timeout_ms = int(args.get("timeout_ms", DEFAULT_SHELL_TIMEOUT_MS))
        if not command:
            return "Error: `command` is required."

        login = bool(args.get("login", True))
        workdir_arg = args.get("workdir")
        working_directory = context.resolve_path(workdir_arg)
        if os.name == "nt":
            shell_args = build_shell_command(command, login=login)
        else:
            shell_args = ["bash", "-lc" if login else "-c", command]

        process = await asyncio.create_subprocess_exec(
            *shell_args,
            cwd=str(working_directory),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout_bytes, stderr_bytes, timed_out = await communicate_with_timeout(
            process, max(timeout_ms, 1) / 1000.0,
        )

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        pieces = [f"Working directory: {working_directory}"]

        if timed_out:
            pieces.append(f"Timeout: exceeded {timeout_ms} ms")
        else:
            pieces.append(f"Exit code: {process.returncode}")

        stdout = self._clip_output(stdout)
        stderr = self._clip_output(stderr)

        if stdout:
            pieces.append("Stdout:")
            pieces.append(stdout)

        if stderr:
            pieces.append("Stderr:")
            pieces.append(stderr)

        return "\n".join(pieces)

    def _clip_output(self, text: "str") -> "str":
        if len(text) <= MAX_OUTPUT_CHARS:
            return text
        return text[:MAX_OUTPUT_CHARS] + "\n...[truncated]..."
