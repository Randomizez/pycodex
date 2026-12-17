"""Shared runtime for `exec_command` / `write_stdin`.

Original Codex mapping:
- Corresponds to the shared unified-exec session manager behind the original
  Codex `exec_command` and `write_stdin` tools.

Expected behavior:
- Start a long-lived command session for `exec_command`.
- Preserve unread output between calls.
- Accept follow-up stdin writes and polling through `write_stdin`.
- Return structured results for nested exec tool calls.
"""

import asyncio
import os
import shlex
import signal
import threading
import typing
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from ..protocol import JSONValue
from ..utils.compat import shlex_join, stream_writer_is_closing
from ..utils.get_env import build_shell_command
from ..utils.process import kill_windows_process_tree
from ..utils.truncation import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    approx_token_count,
    formatted_truncate_text,
)

DEFAULT_EXEC_YIELD_TIME_MS = 10_000
DEFAULT_WRITE_STDIN_YIELD_TIME_MS = 250
DEFAULT_LOGIN = True
DEFAULT_TTY = False
DEFAULT_WAKE_ME_UP_WHEN_DONE = False
DEFAULT_SESSION_ID_START = 1000
UNIFIED_EXEC_OUTPUT_MAX_BYTES = 1024 * 1024
# Match upstream unified exec's short post-exit output close wait.
UNIFIED_EXEC_POST_EXIT_CLOSE_WAIT_SECONDS = 0.050
UNIFIED_EXEC_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "chunk_id": {
            "type": "string",
            "description": "Chunk identifier included when the response reports one.",
        },
        "wall_time_seconds": {
            "type": "number",
            "description": "Elapsed wall time spent waiting for output in seconds.",
        },
        "exit_code": {
            "type": "number",
            "description": "Process exit code when the command finished during this call.",
        },
        "session_id": {
            "type": "number",
            "description": "Session identifier to pass to write_stdin when the process is still running.",
        },
        "original_token_count": {
            "type": "number",
            "description": "Approximate token count before output truncation.",
        },
        "output": {
            "type": "string",
            "description": "Command output text, possibly truncated.",
        },
    },
    "required": ["wall_time_seconds", "output"],
    "additionalProperties": False,
}


@dataclass
class _HeadTailBuffer:
    max_bytes: "int" = UNIFIED_EXEC_OUTPUT_MAX_BYTES
    head: "bytearray" = field(default_factory=bytearray)
    tail: "bytearray" = field(default_factory=bytearray)

    def push_chunk(self, chunk: "bytes") -> "None":
        if not chunk or self.max_bytes <= 0:
            return

        head_budget = self.max_bytes // 2
        tail_budget = self.max_bytes - head_budget
        remaining = bytes(chunk)

        if len(self.head) < head_budget:
            head_room = head_budget - len(self.head)
            head_part = remaining[:head_room]
            self.head.extend(head_part)
            remaining = remaining[len(head_part) :]

        if not remaining or tail_budget <= 0:
            return

        self.tail.extend(remaining)
        if len(self.tail) > tail_budget:
            excess = len(self.tail) - tail_budget
            del self.tail[:excess]

    def drain_bytes(self) -> "bytes":
        combined = bytes(self.head) + bytes(self.tail)
        self.head.clear()
        self.tail.clear()
        return combined

    def has_data(self) -> "bool":
        return bool(self.head or self.tail)


@dataclass
class UnifiedExecSession:
    session_id: "int"
    process: "asyncio.subprocess.Process"
    start_time: "float"
    command_display: "str"
    tty: "bool"
    unread_output: "_HeadTailBuffer" = field(default_factory=_HeadTailBuffer)
    reader_task: "typing.Union[asyncio.Task, None]" = None
    output_event: "asyncio.Event" = field(default_factory=asyncio.Event)


class UnifiedExecManager:
    def __init__(self) -> "None":
        self._next_session_id = DEFAULT_SESSION_ID_START
        self._sessions: "typing.Dict[int, UnifiedExecSession]" = {}
        self._lock = threading.Lock()
        self._state_listener = None
        self._notify_hook: "typing.Union[typing.Callable[[typing.Dict[str, object]], typing.Awaitable[typing.Any]], None]" = (None)

    def bind(self, invoke, output, state_changed):
        self._notify_hook = invoke
        self._state_listener = state_changed

    def shutdown(self):
        self._notify_hook = None

    async def close(self):
        """Terminate command process trees left running when the session closes."""
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        if sessions:
            await asyncio.gather(*(self._stop_session(session) for session in sessions))
            self._state_changed()

    async def _stop_session(self, session):
        process = session.process
        if process.returncode is None:
            if os.name == "nt":
                await asyncio.to_thread(kill_windows_process_tree, process)
            else:
                # Each command starts in its own process group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if not stream_writer_is_closing(process.stdin):
            process.stdin.transport.abort()
        # Process.wait() can itself wait for pipe EOF on asyncio transports.
        await self._drain_reader_after_exit(session, UNIFIED_EXEC_POST_EXIT_CLOSE_WAIT_SECONDS)
        await asyncio.wait_for(process.wait(), timeout=5)

    def background_work_count(self, after_reply) -> "int":
        return sum(
            1
            for session in self._sessions.values()
            if session.process.returncode is None
        )

    def set_state_listener(self, listener):
        self._state_listener = listener

    def _state_changed(self):
        if self._state_listener is not None:
            self._state_listener()

    def background_work_snapshot(self):
        with self._lock:
            return [
                {
                    "kind": "exec",
                    "session_id": session.session_id,
                    "pid": session.process.pid,
                    "tty": session.tty,
                    "status": (
                        "running" if session.process.returncode is None else "exited"
                    ),
                    "exit_code": session.process.returncode,
                }
                for session in self._sessions.values()
            ]

    async def exec_command(
        self,
        cmd: "str",
        cwd: "Path",
        shell: "typing.Union[str, None]" = None,
        login: "bool" = DEFAULT_LOGIN,
        tty: "bool" = DEFAULT_TTY,
        yield_time_ms: "int" = DEFAULT_EXEC_YIELD_TIME_MS,
        max_output_tokens: "typing.Union[int, None]" = None,
        wake_me_up_when_done: "bool" = DEFAULT_WAKE_ME_UP_WHEN_DONE,
    ) -> "JSONValue":
        session_id = await self._allocate_session_id()
        command = self._build_shell_command(cmd, shell, login)
        logger.debug(
            "exec_command start session_id={} shell_command={} cwd={}",
            session_id,
            command,
            cwd,
        )

        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            # Keep interactive shells launched by tools from stealing the CLI
            # terminal's foreground process group.
            start_new_session=True,
        )
        session = UnifiedExecSession(
            session_id=session_id,
            process=process,
            start_time=asyncio.get_running_loop().time(),
            command_display=shlex_join(command),
            tty=tty,
        )
        session.reader_task = asyncio.create_task(self._pump_output(session))

        with self._lock:
            self._sessions[session_id] = session
        self._state_changed()

        output = await self._wait_and_snapshot(
            session_id,
            max(yield_time_ms, 1),
            max_output_tokens,
        )
        session = await self._get_session(session_id)
        if session is not None:
            asyncio.create_task(
                self._notify_when_session_completes(
                    session_id, wake_me_up_when_done=wake_me_up_when_done
                )
            )
        return output

    async def write_stdin(
        self,
        session_id: "int",
        chars: "str" = "",
        yield_time_ms: "int" = DEFAULT_WRITE_STDIN_YIELD_TIME_MS,
        max_output_tokens: "typing.Union[int, None]" = None,
    ) -> "JSONValue":
        return await self._wait_and_snapshot(
            session_id,
            max(yield_time_ms, 1),
            max_output_tokens,
            chars,
        )

    async def _allocate_session_id(self) -> "int":
        with self._lock:
            session_id = self._next_session_id
            self._next_session_id += 1
            return session_id

    async def _get_session(
        self, session_id: "int"
    ) -> "typing.Union[UnifiedExecSession, None]":
        with self._lock:
            return self._sessions.get(session_id)

    async def _wait_and_snapshot(
        self,
        session_id: "int",
        yield_time_ms: "int",
        max_output_tokens: "typing.Union[int, None]",
        chars: "str" = "",
    ) -> "JSONValue":
        session = await self._get_session(session_id)
        if session is None:
            return f"Error: session_id {session_id} is not running."

        loop = asyncio.get_running_loop()
        start_wait = loop.time()
        if chars:
            logger.debug("write_stdin session_id={} chars_len={}", session_id, len(chars))
            if session.tty:
                session.unread_output.push_chunk(self._tty_echo(chars))
            session.process.stdin.write(chars.encode("utf-8"))

        async def wait_for_command():
            # Cancelling drain only stops the wait. The transport retains queued bytes.
            if chars:
                await session.process.stdin.drain()
            await session.process.wait()

        try:
            await asyncio.wait_for(
                wait_for_command(), timeout=yield_time_ms / 1000.0
            )
        except asyncio.TimeoutError:
            remaining_seconds = (yield_time_ms / 1000.0) - (loop.time() - start_wait)
            if (
                session.process.returncode is None
                and not session.unread_output.has_data()
                and remaining_seconds > 0
            ):
                session.output_event.clear()
                try:
                    await asyncio.wait_for(
                        session.output_event.wait(), timeout=remaining_seconds
                    )
                except asyncio.TimeoutError:
                    pass

        if session.reader_task is not None and session.process.returncode is not None:
            elapsed_seconds = loop.time() - start_wait
            remaining_seconds = max(0.0, (yield_time_ms / 1000.0) - elapsed_seconds)
            await self._drain_reader_after_exit(
                session,
                min(remaining_seconds, UNIFIED_EXEC_POST_EXIT_CLOSE_WAIT_SECONDS),
            )

        wall_time = asyncio.get_running_loop().time() - start_wait
        output_bytes = session.unread_output.drain_bytes()
        output_text = output_bytes.decode("utf-8", errors="replace")
        original_token_count = approx_token_count(output_text)
        output_text = self._truncate_output(output_text, max_output_tokens)

        result = {
            "chunk_id": uuid.uuid4().hex[:6],
            "wall_time_seconds": wall_time,
            "output": output_text,
        }
        if session.process.returncode is None:
            result["session_id"] = session_id
        else:
            result["exit_code"] = session.process.returncode
        result["original_token_count"] = original_token_count

        if session.process.returncode is not None:
            await self._close_session(session_id)

        return result

    async def _close_session(self, session_id: "int") -> "None":
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return
        self._state_changed()
        if not stream_writer_is_closing(session.process.stdin):
            session.process.stdin.transport.abort()

    async def _drain_reader_after_exit(
        self,
        session: "UnifiedExecSession",
        timeout_seconds: "float",
    ) -> "None":
        reader_task = session.reader_task
        if reader_task is None:
            return
        done, _pending = await asyncio.wait(
            [reader_task],
            timeout=timeout_seconds,
        )
        if done:
            await reader_task
            return

        logger.warning(
            "exec session {} process exited but stdout reader did not finish",
            session.session_id,
        )
        # A grandchild may outlive the command and hold the write end indefinitely.
        # Cancelling our read alone leaves the pipe and Process.wait() open.
        session.process._transport.get_pipe_transport(1).close()
        reader_task.cancel()
        await asyncio.gather(reader_task, return_exceptions=True)
        session.output_event.set()

    async def _pump_output(self, session: "UnifiedExecSession") -> "None":
        stream = session.process.stdout
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                break
            session.unread_output.push_chunk(chunk)
            session.output_event.set()
        session.output_event.set()

    async def _notify_when_session_completes(
        self,
        session_id: "int",
        wake_me_up_when_done: "bool" = True,
    ) -> "None":
        from ..runtime import SubmissionInterrupted

        if self._notify_hook is None and self._state_listener is None:
            return
        session = await self._get_session(session_id)
        if session is None:
            return
        await session.process.wait()
        self._state_changed()
        if not wake_me_up_when_done:
            return
        with self._lock:
            if self._sessions.get(session_id) is not session:
                return
        callback = self._notify_hook
        if callback is None:
            return
        try:
            await callback(
                {
                    "type": "exec_command_completed",
                    "session_id": session_id,
                    "exit_code": session.process.returncode,
                    "command": session.command_display,
                }
            )
        except SubmissionInterrupted:
            # A steer ended the notification turn at a safe boundary.
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            asyncio.get_running_loop().call_exception_handler(
                {
                    "message": "Exec completion notification failed",
                    "exception": exc,
                }
            )

    def _build_shell_command(
        self,
        cmd: "str",
        shell: "typing.Union[str, None]",
        login: "bool",
    ) -> "typing.List[str]":
        return build_shell_command(
            cmd,
            shell=shell,
            login=login,
            default_posix="/bin/bash",
        )

    def _truncate_output(
        self, output: "str", max_output_tokens: "typing.Union[int, None]"
    ) -> "str":
        token_budget = (
            DEFAULT_MAX_OUTPUT_TOKENS
            if max_output_tokens is None
            else max_output_tokens
        )
        return formatted_truncate_text(output, max(token_budget, 0))

    def _tty_echo(self, chars: "str") -> "bytes":
        normalized = chars.replace("\n", "\r\n")
        return normalized.encode("utf-8")
