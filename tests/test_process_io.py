"""Process I/O tests using the current Python executable on Windows and POSIX."""

import asyncio
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pycodex.tools import GrepFilesTool, ShellTool, ToolContext, UnifiedExecManager
from pycodex.utils import audio, get_env
from pycodex.utils.process import kill_windows_process_tree


@pytest.fixture
def python_commands(monkeypatch):
    manager = UnifiedExecManager()
    monkeypatch.setattr(
        manager, "_build_shell_command", lambda cmd, shell, login: [sys.executable, "-c", cmd],
    )
    return manager


@pytest.mark.asyncio
async def test_close_after_exit_does_not_wait_for_descendant_stdout(python_commands, tmp_path):
    manager = python_commands
    child = """
import time
from pathlib import Path
deadline = time.monotonic() + 10
while not Path("release").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
Path("finished").touch()
"""
    command = """
import subprocess, sys, time
time.sleep(0.2)
subprocess.Popen([sys.executable, "-c", {0!r}], stdin=subprocess.DEVNULL,
                 stdout=sys.stdout, stderr=sys.stderr)
""".format(child)
    result = await manager.exec_command(command, tmp_path, yield_time_ms=10)
    session = await manager._get_session(result["session_id"])
    try:
        for _ in range(250):
            if session.process.returncode is not None:
                break
            await asyncio.sleep(0.02)
        assert session.process.returncode == 0
        assert not session.reader_task.done()
        await asyncio.wait_for(manager.close(), 2)
        assert session.reader_task.done()
        assert not (tmp_path / "finished").exists()
    finally:
        (tmp_path / "release").touch()
        await manager.close()
    for _ in range(250):
        if (tmp_path / "finished").exists():
            break
        await asyncio.sleep(0.02)
    assert (tmp_path / "finished").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_large_stdin_yields_before_child_reads(python_commands, tmp_path, resume):
    manager = python_commands
    command = """
import sys, time
from pathlib import Path
deadline = time.monotonic() + 10
while not Path("read").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
assert sys.stdin.buffer.read(1024 * 1024) == b"abcd" * (256 * 1024)
print("received")
"""
    start = await manager.exec_command(command, tmp_path, yield_time_ms=10)
    session_id = start["session_id"]
    try:
        result = await asyncio.wait_for(
            manager.write_stdin(session_id, "abcd" * (256 * 1024), yield_time_ms=100), 2,
        )
        assert result["session_id"] == session_id
        if resume:
            (tmp_path / "read").touch()
            final = await manager.write_stdin(session_id, yield_time_ms=5000)
            assert final["exit_code"] == 0
            assert "received" in final["output"]
    finally:
        await asyncio.wait_for(manager.close(), 7)


@pytest.mark.asyncio
async def test_noninteractive_tools_use_null_input(tmp_path, monkeypatch):
    async def create(*command, **options):
        assert options["stdin"] == subprocess.DEVNULL
        return SimpleNamespace(communicate=communicate, returncode=0)

    async def communicate():
        return b"", b""

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    context = ToolContext("test", (), tmp_path)
    await ShellTool().run(context, {"command": ["fixture"]})
    await GrepFilesTool().run(context, {"pattern": "fixture"})


def test_noninteractive_helpers_handle_timeout(monkeypatch):
    def timeout(command, **options):
        assert options["stdin"] == subprocess.DEVNULL
        assert 0 < options["timeout"] <= 60
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    assert get_env._tmux_display_message("term") is None
    assert audio._mp4_duration(["ffmpeg"]) is None
    killed = []
    kill_windows_process_tree(SimpleNamespace(pid=42, kill=lambda: killed.append(42)))
    assert killed == [42]
