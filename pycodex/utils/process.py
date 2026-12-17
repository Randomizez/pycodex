"""Process cleanup shared by command tools and workspace helpers."""

import asyncio
import os
import subprocess


def kill_windows_process_tree(process):
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        try:
            process.kill()
        except ProcessLookupError:
            pass


async def communicate_with_timeout(process, timeout):
    """Bound the final drain too, in case a descendant kept an output pipe."""
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
        return stdout, stderr, False
    except asyncio.TimeoutError:
        if process.returncode is None:
            if os.name == "nt":
                await asyncio.to_thread(kill_windows_process_tree, process)
            else:
                process.kill()
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), 1)
        except asyncio.TimeoutError:
            # asyncio.Process has no public close for its read pipes.
            process._transport.close()
            stdout = stderr = b""
        return stdout, stderr, True
