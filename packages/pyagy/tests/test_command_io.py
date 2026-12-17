import asyncio
import subprocess
import sys

import pytest

from pyagy import task_manager
from pyagy.multi_agents import _git_subprocess_kwargs
from pyagy.tools import AgyToolError, load_official_declarations
from pyagy.tools.command_tools import ManageTaskTool


def test_worktree_git_does_not_inherit_stdin():
    assert _git_subprocess_kwargs()["stdin"] == subprocess.DEVNULL


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [True, False])
async def test_large_pipe_input_preserves_output_and_allows_close(tmp_path, monkeypatch, resume):
    monkeypatch.setattr(task_manager, "pty", None)
    monkeypatch.setattr(
        task_manager, "resolve_agy_shell_command",
        lambda script: ("python", [sys.executable, "-c", script]),
    )
    manager = task_manager.AgyTaskManager(
        "chat", tmp_path / "tasks", lambda: "model", lambda *args: True,
    )
    _, declarations = load_official_declarations()
    tool = ManageTaskTool(declarations["manage_task"], None, manager)
    script = """
from pathlib import Path
import time, sys
deadline = time.monotonic() + 10
while not Path("read").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
assert sys.stdin.buffer.read(1024 * 1024) == b"abcd" * (256 * 1024)
print("received")
"""
    try:
        completed, _ = await manager.run_command(script, "pipe", 500, False, tmp_path, 1)
        assert not completed
        task_id = "chat/task-1"
        handle = manager._tasks[task_id].command_handle
        request = {"Action": "send_input", "TaskId": task_id, "Input": "abcd" * (256 * 1024)}
        response = await asyncio.wait_for(tool.run(None, request), timeout=2)
        assert "queued" in response
        with pytest.raises(AgyToolError, match="pending write"):
            await tool.run(None, request)
        assert manager.status(task_id)
        if resume:
            (tmp_path / "read").touch()
            await asyncio.wait_for(handle.done_event.wait(), timeout=5)
            assert handle.exit_code == 0 and "received" in handle.output_text()
    finally:
        await asyncio.wait_for(manager.close(), timeout=7)
    await asyncio.wait_for(handle.done_event.wait(), timeout=3)
    assert handle.proc.poll() is not None
