"""Background command and schedule task manager matching agy 1.5.30."""

import asyncio
from concurrent.futures import Future, TimeoutError as WriteTimeout
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path, PureWindowsPath
import random
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import threading
from time import monotonic, time
import typing

from pycodex.utils.process import kill_windows_process_tree

if os.name != "nt":
    try:
        import pty
    except ImportError:  # pragma: no cover
        pty = None  # type: ignore[assignment]
else:
    pty = None  # type: ignore[assignment]

from .context import format_utc_iso
from .transcript import _utf8_suffix_bytes, truncate_agy_tool_output

if typing.TYPE_CHECKING:
    from .transcript import AgyTranscriptStore


NotifyCallback = typing.Callable[..., typing.Optional[bool]]

_POST_EXIT_IDLE_DRAIN_SECONDS = 0.2
_POST_EXIT_MAX_DRAIN_SECONDS = 1.0

_POWERSHELL_UTF8_PRELUDE = (
    "try { $OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
    "[Console]::OutputEncoding = $OutputEncoding } catch {}; "
)

_FORCED_COMMAND_ENV: "typing.Tuple[typing.Tuple[str, str], ...]" = (
    ("TERM", "dumb"),
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("JJ_PAGER", "cat"),
    ("GIT_EDITOR", "false"),
    ("HGEDITOR", "false"),
    ("JJ_EDITOR", "false"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("ANTIGRAVITY_AGENT", "1"),
)

_DEFAULT_COMMAND_ENV: "typing.Tuple[typing.Tuple[str, str], ...]" = (
    ("PYTHONUTF8", "1"),
)


def build_agy_command_env(
    base_env: "typing.Optional[typing.Mapping[str, str]]" = None,
    conversation_id: "str" = "",
    is_windows: "typing.Optional[bool]" = None,
) -> "typing.Dict[str, str]":
    """Build non-interactive, UTF-8-safe child environment matching official agy."""
    source = os.environ if base_env is None else base_env
    win_mode = (os.name == "nt") if is_windows is None else bool(is_windows)
    if not win_mode:
        env = {str(k): str(v) for k, v in source.items()}
        for key, val in _DEFAULT_COMMAND_ENV:
            env.setdefault(key, val)
        for key, val in _FORCED_COMMAND_ENV:
            env[key] = val
        if conversation_id:
            env["ANTIGRAVITY_CONVERSATION_ID"] = conversation_id
        return env

    env = {}
    upper_to_actual: "typing.Dict[str, str]" = {}
    for raw_k, raw_v in source.items():
        key_str = str(raw_k)
        upper_k = key_str.upper()
        prev_actual = upper_to_actual.get(upper_k)
        if prev_actual is not None and prev_actual != key_str:
            env.pop(prev_actual, None)
        env[key_str] = str(raw_v)
        upper_to_actual[upper_k] = key_str

    for key, val in _DEFAULT_COMMAND_ENV:
        if key.upper() not in upper_to_actual:
            env[key] = val
            upper_to_actual[key.upper()] = key

    forced_items = list(_FORCED_COMMAND_ENV)
    if conversation_id:
        forced_items.append(("ANTIGRAVITY_CONVERSATION_ID", conversation_id))
    for key, val in forced_items:
        upper_k = key.upper()
        prev_actual = upper_to_actual.get(upper_k)
        if prev_actual is not None and prev_actual != key:
            env.pop(prev_actual, None)
        env[key] = val
        upper_to_actual[upper_k] = key
    return env


@dataclass(frozen=True)
class ParsedCron:
    minutes: "typing.FrozenSet[int]"
    hours: "typing.FrozenSet[int]"
    days_of_month: "typing.FrozenSet[int]"
    months: "typing.FrozenSet[int]"
    days_of_week: "typing.FrozenSet[int]"
    dom_wildcard: "bool"
    dow_wildcard: "bool"


def _parse_cron_field(
    field_str: "str",
    min_val: "int",
    max_val: "int",
    normalize_sunday: "bool" = False,
) -> "typing.Tuple[typing.FrozenSet[int], bool]":
    raw = field_str.strip()
    if not raw:
        raise ValueError("empty cron field")
    is_wildcard = raw == "*"
    values: "typing.Set[int]" = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"invalid cron token in {field_str!r}")
        step = 1
        if "/" in token:
            range_part, step_part = token.split("/", 1)
            step = int(step_part)
            if step <= 0:
                raise ValueError(f"cron step must be positive: {token!r}")
        else:
            range_part = token

        if range_part == "*":
            start, end = min_val, max_val
        elif "-" in range_part:
            lo_s, hi_s = range_part.split("-", 1)
            start, end = int(lo_s), int(hi_s)
            if start > end:
                raise ValueError(f"invalid cron range: {token!r}")
        else:
            val = int(range_part)
            start = val
            end = max_val if "/" in token else val

        if start < min_val or end > max_val:
            raise ValueError(
                f"cron value out of bounds [{min_val}, {max_val}]: {token!r}"
            )
        for current in range(start, end + 1, step):
            values.add(0 if (normalize_sunday and current == 7) else current)
    if not values:
        raise ValueError(f"cron field matched no values: {field_str!r}")
    return frozenset(values), is_wildcard


def parse_cron_expression(expr: "str") -> "ParsedCron":
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError(
            f"cron expression must have exactly 5 fields, got {len(parts)}: {expr!r}"
        )
    minutes, _ = _parse_cron_field(parts[0], 0, 59)
    hours, _ = _parse_cron_field(parts[1], 0, 23)
    dom, dom_wild = _parse_cron_field(parts[2], 1, 31)
    months, _ = _parse_cron_field(parts[3], 1, 12)
    dow, dow_wild = _parse_cron_field(parts[4], 0, 7, normalize_sunday=True)
    return ParsedCron(
        minutes=minutes,
        hours=hours,
        days_of_month=dom,
        months=months,
        days_of_week=dow,
        dom_wildcard=dom_wild,
        dow_wildcard=dow_wild,
    )


def cron_matches(parsed: "ParsedCron", dt: "datetime") -> "bool":
    if dt.minute not in parsed.minutes:
        return False
    if dt.hour not in parsed.hours:
        return False
    if dt.month not in parsed.months:
        return False
    cron_dow = (dt.weekday() + 1) % 7
    dom_ok = dt.day in parsed.days_of_month
    dow_ok = cron_dow in parsed.days_of_week
    if not parsed.dom_wildcard and not parsed.dow_wildcard:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def next_cron_fire_time(parsed: "ParsedCron", now: "datetime") -> "datetime":
    candidate = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
    # Search up to 4 years + leap day (minutes = 2_103_840); step by day/hour when mismatched.
    limit = candidate + timedelta(days=366 * 4)
    while candidate <= limit:
        if candidate.month not in parsed.months:
            if candidate.month == 12:
                candidate = candidate.replace(year=candidate.year + 1, month=1, day=1, hour=0, minute=0)
            else:
                candidate = candidate.replace(month=candidate.month + 1, day=1, hour=0, minute=0)
            continue
        cron_dow = (candidate.weekday() + 1) % 7
        dom_ok = candidate.day in parsed.days_of_month
        dow_ok = cron_dow in parsed.days_of_week
        day_ok = (dom_ok or dow_ok) if (not parsed.dom_wildcard and not parsed.dow_wildcard) else (dom_ok and dow_ok)
        if not day_ok:
            candidate = (candidate + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if candidate.hour not in parsed.hours:
            candidate = (candidate + timedelta(hours=1)).replace(minute=0)
            continue
        if candidate.minute not in parsed.minutes:
            candidate = candidate + timedelta(minutes=1)
            continue
        return candidate
    raise ValueError("cron expression has no matching occurrence within 4 years")


def format_command_result_body(exit_code: "int", output: "str") -> "str":
    if not output:
        return f"Command exited with code {exit_code}.\n\nNo output from the command."
    return f"Command exited with code {exit_code}.\n\nCommand output:\n{output}"


def format_schedule_duration_label(total_seconds: "int") -> "str":
    hours, rem = divmod(int(total_seconds), 3600)
    mins, secs = divmod(rem, 60)
    parts: "typing.List[str]" = []
    if hours:
        parts.append(f"{hours}h")
    if mins:
        parts.append(f"{mins}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)


def format_cron_summary(expr: "str") -> "str":
    cleaned = " ".join(expr.strip().split())
    tokens = cleaned.split(" ")
    if len(tokens) == 5:
        minute, hour, dom, month, dow = tokens
        if cleaned == "* * * * *":
            return "cron (every minute)"
        if minute.startswith("*/") and hour == "*" and dom == "*" and month == "*" and dow == "*":
            n = minute[2:]
            return "cron (every minute)" if n == "1" else f"cron (every {n} minutes)"
        if minute == "0" and hour == "*" and dom == "*" and month == "*" and dow == "*":
            return "cron (every hour)"
    return f"cron ({cleaned})"


def _format_progress_ago_label(elapsed_seconds: "float") -> "str":
    total_secs = max(0, int(elapsed_seconds))
    hours, rem = divmod(total_secs, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{mins}m{secs}s"
    if mins:
        return f"{mins}m{secs}s"
    return f"{secs}s"


def format_command_duration_label(elapsed_seconds: "float") -> "str":
    clamped = max(0.0, float(elapsed_seconds))
    if clamped < 1.0:
        ms = int(clamped * 10.0 + 0.5) * 100
        if ms >= 1000:
            return "1s"
        if ms <= 0:
            return "0s"
        return f"{ms}ms"
    total_secs = int(clamped + 0.5)
    hours, rem = divmod(total_secs, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{mins}m{secs}s"
    if mins:
        return f"{mins}m{secs}s"
    return f"{secs}s"


TASK_LOG_PREVIEW_MAX_BYTES = 1024


def format_task_log_preview(
    text: "str",
    max_bytes: "int" = TASK_LOG_PREVIEW_MAX_BYTES,
) -> "str":
    if not text:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    lines = text.splitlines(keepends=True)
    kept: "typing.List[str]" = []
    kept_bytes = 0
    for line in reversed(lines):
        lb = len(line.encode("utf-8"))
        if kept_bytes + lb > max_bytes:
            break
        kept.append(line)
        kept_bytes += lb
    if kept:
        kept.reverse()
        dropped = len(lines) - len(kept)
        return f"<truncated {dropped} lines>\n" + "".join(kept)
    tail_str = _utf8_suffix_bytes(raw, max_bytes)
    return f"<truncated {len(lines)} lines>\n{tail_str}"


def format_background_task_started(
    task_id: "str",
    log_path: "Path",
    api_model: "str",
    initial_output: "str" = "",
) -> "str":
    base = (
        f"Tool is running as a background task with task id: {task_id}\n"
        f"Task logs are available at: file://{log_path}"
    )
    if initial_output:
        preview = format_task_log_preview(initial_output)
        base += f"\nLog output:\n{preview}"
    base_api_model = api_model.partition(":")[0].lower()
    if not base_api_model.startswith("gemini-4-carbon"):
        return base
    return (
        base
        + "\nYOU MUST TAKE ONE OF THE FOLLOWING TWO ACTIONS: A) either proceed to other "
        "relevant work (if any) or, B) simply update the user with a short message "
        "(that you have launched the command and will wait for it to finish) and end the turn.\n"
        " DO NOTHING ELSE.\n"
        " When updating the user, always respond in the language of the user "
        "(defaulting to English). Never mix two or more languages in the same response."
    )


class _CommandProcessHandle:
    """Manages PTY/pipe IO and process lifecycle for one shell command."""

    def __init__(
        self,
        proc: "subprocess.Popen[bytes]",
        loop: "asyncio.AbstractEventLoop",
        master_fd: "typing.Optional[int]" = None,
    ) -> "None":
        self.proc = proc
        self._master_fd: "typing.Optional[int]" = master_fd
        self.tty: "bool" = master_fd is not None
        self._loop = loop
        self._lock = threading.Lock()
        self._buffer = bytearray()
        self._output_seq = 0
        self._last_progress_mono = monotonic()
        self._finished = False
        self._stdin_closed = False
        self._input_write = None
        self._log_path: "typing.Optional[Path]" = None
        self.done_event = asyncio.Event()
        self.exit_code: "typing.Optional[int]" = None

    @property
    def output_seq(self) -> "int":
        with self._lock:
            return self._output_seq

    @property
    def last_progress_mono(self) -> "float":
        with self._lock:
            return self._last_progress_mono

    def attach_log_file(self, log_path: "Path") -> "None":
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._log_path = log_path
            log_path.write_bytes(bytes(self._buffer))

    def append_chunk(self, data: "bytes") -> "None":
        if not data:
            return
        with self._lock:
            if self._finished:
                return
            self._buffer.extend(data)
            self._output_seq += 1
            self._last_progress_mono = monotonic()
            if self._log_path is not None:
                with self._log_path.open("ab") as fh:
                    fh.write(data)

    def output_text(self) -> "str":
        with self._lock:
            return bytes(self._buffer).decode("utf-8", errors="replace")

    def write_input(self, data: "str") -> "bool":
        """Return False if the write is still pending after the acknowledgement wait."""
        with self._lock:
            if self._finished or self._stdin_closed:
                raise ValueError("task stdin is already closed")
            if self._input_write is not None:
                if not self._input_write.done():
                    raise ValueError("task stdin still has a pending write")
                self._input_write.result()
            fd = self._master_fd
            if fd is None:
                if self.proc.stdin is None:
                    raise ValueError("task stdin is already closed")
                fd = self.proc.stdin.fileno()
            # A blocked Windows write holds its CRT descriptor lock. Give the
            # writer its own descriptor so output, close and kill can proceed.
            writer = os.fdopen(os.dup(fd), "wb")
            pending = self._input_write = Future()

        def write():
            try:
                with writer:
                    writer.write(data.encode("utf-8"))
            except (OSError, ValueError) as exc:
                pending.set_exception(ValueError(f"failed to write to task stdin: {exc}"))
            else:
                pending.set_result(True)

        threading.Thread(target=write, daemon=True).start()
        try:
            return pending.result(timeout=0.25)
        except WriteTimeout:
            return False

    def _close_master_fd(self) -> "None":
        with self._lock:
            fd = self._master_fd
            self._master_fd = None
            self._stdin_closed = True
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close_stdin(self) -> "None":
        with self._lock:
            if self._stdin_closed:
                return
            self._stdin_closed = True
            if self._master_fd is None and self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except (OSError, ValueError):
                    pass

    def terminate_group(self) -> "None":
        self.close_stdin()
        if self.proc.poll() is not None:
            return
        if os.name == "nt":
            kill_windows_process_tree(self.proc)
            try:
                self.proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=0.3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                self.proc.kill()

    def mark_finished(self, code: "int") -> "None":
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self.exit_code = code
        self.close_stdin()
        try:
            self._loop.call_soon_threadsafe(self.done_event.set)
        except RuntimeError:
            pass


@dataclass
class AgyTaskRecord:
    task_id: "str"
    step_index: "int"
    tool_name: "str"
    tool_summary: "str"
    description: "str"
    start_time_utc: "str"
    log_path: "Path"
    is_daemon: "bool"
    status: "str" = "RUNNING"
    timer_condition: "typing.Optional[str]" = None
    command_handle: "typing.Optional[_CommandProcessHandle]" = None
    async_task: "typing.Optional[asyncio.Task[None]]" = None

    def to_list_item(self) -> "typing.Dict[str, object]":
        item: "typing.Dict[str, object]" = {
            "taskId": self.task_id,
            "toolName": self.tool_name,
            "toolSummary": self.tool_summary,
            "description": self.description,
            "startTime": self.start_time_utc,
            "logUri": f"file://{self.log_path}",
        }
        if self.is_daemon:
            item["isDaemon"] = True
        return item


@dataclass
class _Schedule:
    step_index: int
    prompt: str
    start_time_utc: str
    next_fire_at: float
    duration_seconds: "typing.Optional[int]" = None
    timer_condition: "typing.Optional[str]" = None
    cron_expression: "typing.Optional[str]" = None
    exact_timing: bool = False
    is_daemon: bool = False
    max_iterations: "typing.Optional[int]" = None
    fired: int = 0

    def save(self, path: Path) -> None:
        file = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False)
        temporary = Path(file.name)
        try:
            with file:
                json.dump(asdict(self), file, ensure_ascii=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(str(temporary), str(path))
        finally:
            if temporary.exists():
                temporary.unlink()


def resolve_agy_shell_command(
    command_line: "str",
) -> "typing.Tuple[str, typing.List[str]]":
    """Return `(shell_label, argv)` for executing `command_line` on the host OS."""
    if os.name != "nt":
        return "bash", ["bash", "-c", command_line]

    ps_script = f"{_POWERSHELL_UTF8_PRELUDE}{command_line}" if command_line else ""
    env_shell = (os.environ.get("SHELL") or "").strip()
    resolved_env: "typing.Optional[str]" = None
    if env_shell:
        if env_shell.startswith("/"):
            if os.path.isfile(env_shell):
                resolved_env = env_shell
            else:
                resolved_env = shutil.which(PureWindowsPath(env_shell).name)
        else:
            resolved_env = shutil.which(env_shell) or env_shell

    if resolved_env:
        env_name = PureWindowsPath(resolved_env).name.lower()
        if env_name in {"cmd", "cmd.exe"}:
            return "cmd", [resolved_env, "/C", command_line]
        if "powershell" in env_name or env_name in {"pwsh", "pwsh.exe"}:
            label = "pwsh" if env_name in {"pwsh", "pwsh.exe"} else "powershell"
            return label, [
                resolved_env,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                ps_script,
            ]
        stem = env_name[:-4] if env_name.endswith(".exe") else env_name
        return (stem or "bash"), [resolved_env, "-c", command_line]

    for candidate in ("powershell.exe", "powershell", "pwsh.exe", "pwsh"):
        found = shutil.which(candidate)
        if found:
            found_name = PureWindowsPath(found).name.lower()
            label = "pwsh" if found_name in {"pwsh", "pwsh.exe"} else "powershell"
            return label, [
                found,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                ps_script,
            ]

    comspec = os.environ.get("COMSPEC") or "cmd.exe"
    return "cmd", [comspec, "/C", command_line]


def _next_cron_deadline(expression: str, exact_timing: bool) -> float:
    now = datetime.now().astimezone()
    target = next_cron_fire_time(parse_cron_expression(expression), now).timestamp()
    delay = target - now.timestamp()
    if not exact_timing and delay > 10:
        target += random.uniform(0.0, min(5.0, delay * 0.05))
    return target


class AgyTaskManager:
    """Conversation-scoped background task manager."""

    def __init__(
        self,
        conversation_id: "str",
        tasks_dir: "Path",
        api_model_getter: "typing.Callable[[], str]",
        notify_callback: "NotifyCallback",
        transcript_store: "typing.Optional[AgyTranscriptStore]" = None,
        clock: "typing.Optional[typing.Callable[[], datetime]]" = None,
    ) -> "None":
        self.conversation_id = conversation_id
        self.tasks_dir = tasks_dir
        self._api_model_getter = api_model_getter
        self._notify_callback = notify_callback
        self.transcript_store = transcript_store
        self._clock = clock
        self._tasks: "typing.Dict[str, AgyTaskRecord]" = {}
        self._state_change_event: "typing.Optional[asyncio.Event]" = None
        self._state_listener: "typing.Optional[typing.Callable[[], None]]" = None
        self._closed = False

    def bind(
        self,
        invoke: "typing.Any",
        output: "typing.Any",
        state_changed: "typing.Optional[typing.Callable[[], None]]",
    ) -> "None":
        del invoke, output
        self._state_listener = state_changed

    def set_state_listener(
        self,
        listener: "typing.Optional[typing.Callable[[], None]]",
    ) -> "None":
        self._state_listener = listener

    def shutdown(self) -> "None":
        self._state_listener = None

    def restart(self) -> "None":
        had_tasks = bool(self._tasks)
        for rec in list(self._tasks.values()):
            if rec.status == "RUNNING":
                rec.status = "DONE" if rec.tool_name == "schedule" else "CANCELED"
                if rec.command_handle is not None:
                    rec.command_handle.terminate_group()
            if rec.async_task is not None and not rec.async_task.done():
                rec.async_task.cancel()
        self._tasks.clear()
        self._closed = False
        if had_tasks:
            self._signal_state_change()
        elif self._state_change_event is not None:
            self._state_change_event.set()

    def background_work_count(self, after_reply: "bool") -> "int":
        del after_reply
        return sum(rec.status == "RUNNING" for rec in self._tasks.values())

    def background_work_snapshot(self) -> "typing.List[typing.Dict[str, object]]":
        items: "typing.List[typing.Dict[str, object]]" = []
        for rec in sorted(self._tasks.values(), key=lambda r: r.step_index):
            if rec.status != "RUNNING":
                continue
            entry: "typing.Dict[str, object]" = {
                "kind": "exec" if rec.tool_name == "run_command" else "schedule",
                "session_id": rec.step_index,
                "task_id": rec.task_id,
                "summary": rec.tool_summary,
                "start_time": rec.start_time_utc,
                "is_daemon": rec.is_daemon,
                "status": "running",
            }
            if rec.command_handle is not None:
                entry["pid"] = rec.command_handle.proc.pid
                entry["tty"] = rec.command_handle.tty
                entry["exit_code"] = None
            items.append(entry)
        return items

    def _now(self) -> "typing.Optional[datetime]":
        return self._clock() if self._clock is not None else None

    def _step_output_path(self, step_index: "int") -> "Path":
        if self.transcript_store is not None:
            return self.transcript_store.step_output_path(step_index)
        return self.tasks_dir.parent / "steps" / str(int(step_index)) / "output.txt"

    def _signal_state_change(self) -> "None":
        if self._state_change_event is not None:
            self._state_change_event.set()
        if self._state_listener is not None:
            self._state_listener()

    def has_active_non_daemon_tasks(self) -> "bool":
        return any(
            rec.status == "RUNNING" and not rec.is_daemon
            for rec in self._tasks.values()
        )

    async def wait_state_change(self, timeout_seconds: "float" = 1.0) -> "None":
        if self._state_change_event is None:
            self._state_change_event = asyncio.Event()
        self._state_change_event.clear()
        if not self.has_active_non_daemon_tasks():
            return
        try:
            await asyncio.wait_for(self._state_change_event.wait(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            return

    def notify_incoming_message(self, sender: "str") -> "None":
        """Cancel any one-shot timer whose TimerCondition matches `sender`."""
        for rec in list(self._tasks.values()):
            if rec.status != "RUNNING" or rec.tool_name != "schedule":
                continue
            cond = (rec.timer_condition or "never").strip()
            if cond in ("", "never"):
                continue
            if cond == "any" or cond == sender:
                self.kill(rec.task_id)

    def _spawn_shell_process(
        self,
        command_line: "str",
        cwd: "Path",
        loop: "asyncio.AbstractEventLoop",
    ) -> "_CommandProcessHandle":
        _, shell_argv = resolve_agy_shell_command(command_line)
        child_env = build_agy_command_env(conversation_id=self.conversation_id)
        reader_done = threading.Event()
        stop_reader = threading.Event()

        if pty is not None and os.name != "nt":
            master_fd, slave_fd = pty.openpty()
            try:
                proc = subprocess.Popen(
                    shell_argv,
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    cwd=str(cwd),
                    env=child_env,
                    start_new_session=True,
                    close_fds=True,
                )
            except Exception:
                try:
                    os.close(master_fd)
                except OSError:
                    pass
                raise
            finally:
                try:
                    os.close(slave_fd)
                except OSError:
                    pass

            handle = _CommandProcessHandle(proc=proc, loop=loop, master_fd=master_fd)

            def _read_pty() -> "None":
                sel = selectors.DefaultSelector()
                try:
                    sel.register(master_fd, selectors.EVENT_READ)
                    while True:
                        timeout = 0.0 if stop_reader.is_set() else 0.1
                        events = sel.select(timeout=timeout)
                        if not events:
                            if stop_reader.is_set():
                                break
                            continue
                        try:
                            chunk = os.read(master_fd, 4096)
                        except OSError:
                            break
                        if not chunk:
                            break
                        handle.append_chunk(chunk)
                        if stop_reader.is_set():
                            break
                finally:
                    try:
                        sel.close()
                    except OSError:
                        pass
                    reader_done.set()
                    handle._close_master_fd()

            reader_target = _read_pty
        else:
            popen_kwargs: "typing.Dict[str, typing.Any]" = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "bufsize": 0,
                "cwd": str(cwd),
                "close_fds": True,
                "env": child_env,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = (
                    getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
            else:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(shell_argv, **popen_kwargs)
            handle = _CommandProcessHandle(proc=proc, loop=loop)

            def _read_pipe() -> "None":
                stdout = proc.stdout
                try:
                    if stdout is not None:
                        while True:
                            try:
                                chunk = stdout.read(4096)
                            except (OSError, ValueError):
                                break
                            if not chunk:
                                break
                            handle.append_chunk(chunk)
                            if stop_reader.is_set():
                                break
                finally:
                    reader_done.set()
                    if stdout is not None:
                        try:
                            stdout.close()
                        except (OSError, ValueError):
                            pass

            reader_target = _read_pipe

        def _wait_process() -> "None":
            code = proc.wait()
            deadline = monotonic() + _POST_EXIT_MAX_DRAIN_SECONDS
            while not reader_done.is_set():
                before_seq = handle.output_seq
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                if reader_done.wait(timeout=min(_POST_EXIT_IDLE_DRAIN_SECONDS, remaining)):
                    break
                if handle.output_seq == before_seq:
                    break
            stop_reader.set()
            handle.mark_finished(code)

        threading.Thread(target=reader_target, daemon=True).start()
        threading.Thread(target=_wait_process, daemon=True).start()
        return handle

    async def run_command(
        self,
        command_line: "str",
        tool_summary: "str",
        wait_ms: "int",
        is_daemon: "bool",
        cwd: "Path",
        step_index: "int",
        notification_timeout_seconds: "typing.Optional[int]" = None,
    ) -> "typing.Tuple[bool, str]":
        """Run `command_line`. Returns `(completed_synchronously, formatted_body)`."""
        if self._closed:
            raise RuntimeError("task manager is closed")
        clamped_ms = max(500, min(10000, int(wait_ms)))
        loop = asyncio.get_running_loop()
        started_mono = monotonic()
        handle = self._spawn_shell_process(command_line=command_line, cwd=cwd, loop=loop)

        try:
            await asyncio.wait_for(handle.done_event.wait(), timeout=clamped_ms / 1000.0)
            code = 0 if handle.exit_code is None else int(handle.exit_code)
            return True, format_command_result_body(code, handle.output_text())
        except asyncio.TimeoutError:
            pass

        if self._closed:
            handle.terminate_group()
            raise RuntimeError("task manager is closed")

        task_id = f"{self.conversation_id}/task-{step_index}"
        log_path = self.tasks_dir / f"task-{step_index}.log"
        handle.attach_log_file(log_path)
        initial_output = handle.output_text()
        record = AgyTaskRecord(
            task_id=task_id,
            step_index=step_index,
            tool_name="run_command",
            tool_summary=tool_summary,
            description=command_line,
            start_time_utc=format_utc_iso(self._now()),
            log_path=log_path,
            is_daemon=bool(is_daemon),
            status="RUNNING",
            command_handle=handle,
        )

        async def _watch_completion() -> "None":
            try:
                if (
                    notification_timeout_seconds is not None
                    and notification_timeout_seconds > 0
                ):
                    try:
                        await asyncio.wait_for(
                            handle.done_event.wait(),
                            timeout=float(notification_timeout_seconds),
                        )
                    except asyncio.TimeoutError:
                        if not self._closed and record.status == "RUNNING":
                            still_running_msg = (
                                f"Background command is still running after "
                                f"{int(notification_timeout_seconds)}s: {command_line}"
                            )
                            self._notify_callback(
                                still_running_msg,
                                task_id,
                                "MESSAGE_PRIORITY_HIGH",
                                True,
                                "System",
                            )
                        await handle.done_event.wait()
                else:
                    await handle.done_event.wait()
                if self._closed or record.status != "RUNNING":
                    return
                record.status = "DONE"
                elapsed_label = format_command_duration_label(monotonic() - started_mono)
                code = 0 if handle.exit_code is None else int(handle.exit_code)
                raw_result_body = (
                    f"Duration: {elapsed_label}\n"
                    f"{format_command_result_body(code, handle.output_text())}"
                )
                try:
                    result_body = truncate_agy_tool_output(
                        raw_result_body,
                        output_path=self._step_output_path(step_index),
                        always_persist=True,
                    )
                except OSError:
                    result_body = truncate_agy_tool_output(raw_result_body)
                msg_content = (
                    f'Task id "{task_id}" finished with result:\n'
                    f"{result_body}\n"
                    f"Log: file://{log_path}"
                )
                self._notify_callback(
                    msg_content,
                    task_id,
                    "MESSAGE_PRIORITY_HIGH",
                    True,
                    "Task done",
                )
            finally:
                self._signal_state_change()

        self._tasks[task_id] = record
        record.async_task = asyncio.create_task(_watch_completion())
        self._signal_state_change()
        return False, format_background_task_started(
            task_id=task_id,
            log_path=log_path,
            api_model=self._api_model_getter(),
            initial_output=initial_output,
        )

    async def schedule(
        self,
        prompt: "str",
        step_index: "int",
        duration_seconds: "typing.Optional[int]" = None,
        cron_expression: "typing.Optional[str]" = None,
        exact_timing: "bool" = False,
        is_daemon: "bool" = False,
        max_iterations: "typing.Optional[int]" = None,
        timer_condition: "typing.Optional[str]" = None,
    ) -> "str":
        has_nonzero_duration = duration_seconds is not None and int(duration_seconds) != 0
        has_positive_duration = duration_seconds is not None and int(duration_seconds) > 0
        has_cron = cron_expression is not None and bool(cron_expression.strip())
        if has_nonzero_duration and has_cron:
            raise ValueError("DurationSeconds and CronExpression are mutually exclusive")
        if not has_positive_duration and not has_cron:
            raise ValueError(
                "exactly one of DurationSeconds (a positive integer) or CronExpression is required"
            )
        if self._closed:
            raise RuntimeError("task manager is closed")

        task_id = f"{self.conversation_id}/task-{step_index}"
        log_path = self.tasks_dir / f"task-{step_index}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        if has_positive_duration:
            assert duration_seconds is not None
            if max_iterations is not None:
                raise ValueError("MaxIterations cannot be used with DurationSeconds")
            secs = int(duration_seconds)
            cond = (timer_condition or "never").strip() or "never"
            schedule = _Schedule(
                step_index, prompt, format_utc_iso(self._now()), time() + secs,
                duration_seconds=secs, timer_condition=cond,
            )
        else:
            assert cron_expression is not None
            if timer_condition is not None and timer_condition.strip():
                raise ValueError("TimerCondition cannot be used with CronExpression")
            if max_iterations is not None:
                max_iterations = int(max_iterations)
                if max_iterations <= 0:
                    raise ValueError("MaxIterations must be a positive integer")
            schedule = _Schedule(
                step_index, prompt, format_utc_iso(self._now()), _next_cron_deadline(cron_expression, exact_timing),
                cron_expression=cron_expression.strip(), exact_timing=exact_timing,
                is_daemon=is_daemon, max_iterations=max_iterations,
            )

        log_path.write_text("", encoding="utf-8")
        schedule.save(log_path.with_suffix(".schedule.json"))
        self._arm_schedule(schedule)
        self._signal_state_change()
        return format_background_task_started(task_id, log_path, self._api_model_getter())

    def restore_schedules(self) -> None:
        pending = []
        for path in self.tasks_dir.glob("task-*.schedule.json"):
            schedule = _Schedule(**json.loads(path.read_text(encoding="utf-8")))
            if path.name != f"task-{schedule.step_index}.schedule.json" or type(schedule.step_index) is not int:
                raise ValueError(f"invalid schedule ID in {path}")
            task_id = f"{self.conversation_id}/task-{schedule.step_index}"
            if task_id not in self._tasks:
                pending.append(schedule)
        for schedule in sorted(pending, key=lambda s: (s.next_fire_at, s.step_index)):
            self._arm_schedule(schedule)
            if self.transcript_store is not None:
                self.transcript_store.set_step_index(schedule.step_index + 1)
        if pending:
            self._signal_state_change()

    def _arm_schedule(self, schedule: _Schedule) -> None:
        if schedule.duration_seconds is not None:
            duration = format_schedule_duration_label(schedule.duration_seconds)
            summary = f"{duration} timer"
            description = f"Timer: {duration}, Prompt: {schedule.prompt}"
        else:
            summary = format_cron_summary(schedule.cron_expression)
            description = f"Cron: {schedule.cron_expression}, Prompt: {schedule.prompt}"
        task_id = f"{self.conversation_id}/task-{schedule.step_index}"
        record = AgyTaskRecord(
            task_id=task_id, step_index=schedule.step_index, tool_name="schedule",
            tool_summary=summary, description=description, start_time_utc=schedule.start_time_utc,
            log_path=self.tasks_dir / f"task-{schedule.step_index}.log",
            is_daemon=schedule.is_daemon, timer_condition=schedule.timer_condition,
        )
        self._tasks[task_id] = record
        record.async_task = asyncio.create_task(self._run_schedule(record, schedule))

    async def _run_schedule(self, record: AgyTaskRecord, schedule: _Schedule) -> None:
        path = record.log_path.with_suffix(".schedule.json")
        while not self._closed and record.status == "RUNNING":
            await asyncio.sleep(max(0.0, schedule.next_fire_at - time()))
            schedule.fired += 1
            final = schedule.cron_expression is None or schedule.fired == schedule.max_iterations
            if final:
                # An expiring one-shot must not cancel itself on its own notification.
                record.status = "DONE"
            accepted = self._notify_callback(
                schedule.prompt,
                record.task_id,
                "MESSAGE_PRIORITY_HIGH",
                True,
                "Wake-up",
            )
            if accepted is False:
                return  # Admission closed. Leave the saved occurrence for resume.
            if final:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            else:
                schedule.next_fire_at = _next_cron_deadline(schedule.cron_expression, schedule.exact_timing)
                schedule.save(path)
            event = "Fired" if schedule.cron_expression is None else f"Cron trigger #{schedule.fired}"
            with record.log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{event} at {format_utc_iso(self._now())}: {schedule.prompt}\n")
            self._signal_state_change()

    def running_task_summaries(self):
        from .context import RunningBackgroundTaskSummary

        running_records = sorted(
            (rec for rec in self._tasks.values() if rec.status == "RUNNING"),
            key=lambda r: r.step_index,
        )
        return [
            RunningBackgroundTaskSummary(
                task_id=rec.task_id,
                tool_name=rec.tool_name,
                tool_summary=rec.tool_summary,
                description=rec.description,
                start_time_utc=rec.start_time_utc,
                step_index=rec.step_index,
                log_uri=f"file://{rec.log_path}",
                is_daemon=rec.is_daemon,
            )
            for rec in running_records
        ]

    def list_tasks(self) -> "str":
        running_records = sorted(
            (rec for rec in self._tasks.values() if rec.status == "RUNNING"),
            key=lambda r: r.step_index,
        )
        running = [rec.to_list_item() for rec in running_records]
        if not running:
            return "No background tasks are currently running."
        encoded = (
            json.dumps(running, ensure_ascii=False, separators=(",", ":"))
            .replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )
        return f"You have {len(running)} background task(s) currently running:\n{encoded}"

    def _resolve_task_record(self, task_id: "str") -> "typing.Optional[AgyTaskRecord]":
        match = re.fullmatch(r"([^/]+)/task-(\d+)", task_id)
        if match is None:
            raise ValueError(f'invalid task ID format: "{task_id}"')
        conv_part = match.group(1)
        step_part = int(match.group(2))
        if conv_part != self.conversation_id:
            raise ValueError(f'task "{task_id}" belongs to a different conversation')
        rec = self._tasks.get(task_id)
        if rec is None:
            total_steps = (
                self.transcript_store.step_index
                if self.transcript_store is not None
                else 0
            )
            if step_part >= total_steps:
                raise ValueError(
                    f'task "{task_id}" refers to a non-existent step index {step_part} '
                    f"(total steps: {total_steps})"
                )
            return None
        return rec

    def status(self, task_id: "str") -> "str":
        rec = self._resolve_task_record(task_id)
        if rec is None:
            return f"Task: {task_id}\nStatus: DONE\n"
        header = (
            f"Task: {task_id}\n"
            f"Status: {rec.status}\n"
            f"Log: file://{rec.log_path}\n"
        )
        if rec.command_handle is not None:
            raw_output = rec.command_handle.output_text()
            if raw_output:
                preview = format_task_log_preview(raw_output)
                ago = _format_progress_ago_label(
                    monotonic() - rec.command_handle.last_progress_mono
                )
                return f"{header}Log output:\n{preview}\nLast progress: {ago} ago\n"
        return header

    def send_input(self, task_id: "str", data: "typing.Optional[str]") -> "str":
        rec = self._resolve_task_record(task_id)
        if rec is None:
            raise ValueError(
                f'cannot send_input task "{task_id}": task is not running (status: DONE)'
            )
        if rec.status != "RUNNING":
            raise ValueError(
                f'cannot send_input task "{task_id}": task is not running (status: {rec.status})'
            )
        if data is None or not isinstance(data, str):
            raise ValueError('Input is required for the "send_input" action')
        if rec.command_handle is not None and not rec.command_handle.write_input(data):
            return f'Input queued for task "{task_id}". Do not resend it.'
        return f'Input sent to task "{task_id}".'

    def kill(self, task_id: "str") -> "str":
        rec = self._resolve_task_record(task_id)
        if rec is None:
            raise ValueError(
                f'cannot kill task "{task_id}": task is not running (status: DONE)'
            )
        was_running = rec.status == "RUNNING"
        if not was_running:
            return f'Task "{task_id}" is not running (status: {rec.status}); nothing to kill.'
        if rec.tool_name == "schedule":
            try:
                rec.log_path.with_suffix(".schedule.json").unlink()
            except FileNotFoundError:
                pass  # A timer created before schedule persistence has only a log.
            rec.status = "DONE"
        else:
            rec.status = "CANCELED"
        if rec.command_handle is not None:
            rec.command_handle.terminate_group()
        if rec.async_task is not None and not rec.async_task.done():
            rec.async_task.cancel()
        self._signal_state_change()
        if rec.tool_name == "run_command":
            cancel_content = (
                f'Task id "{task_id}" was canceled with result:\n'
                "Tool execution was canceled\n"
                f"Log: file://{rec.log_path}"
            )
            self._notify_callback(
                cancel_content,
                task_id,
                "MESSAGE_PRIORITY_LOW",
                False,
                "Task canceled",
            )
        return f'Task "{task_id}" cancelled.'

    async def close(self) -> "None":
        self._closed = True
        had_running = False
        pending_tasks: "typing.List[asyncio.Task[None]]" = []
        for rec in self._tasks.values():
            if rec.status == "RUNNING":
                rec.status = "DONE" if rec.tool_name == "schedule" else "CANCELED"
                had_running = True
                if rec.command_handle is not None:
                    rec.command_handle.terminate_group()
            if rec.async_task is not None and not rec.async_task.done():
                rec.async_task.cancel()
                pending_tasks.append(rec.async_task)
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        if had_running:
            self._signal_state_change()
        elif self._state_change_event is not None:
            self._state_change_event.set()
