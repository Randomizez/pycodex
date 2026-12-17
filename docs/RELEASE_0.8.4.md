# 0.8.4 release notes

## Windows upgrade

When upgrading from 0.8.3 or earlier, stop the workspace server and run the
following command with the Python interpreter used by your launcher.

```sh
python -m pip install --upgrade pycodex-ws==0.8.4
```

Start the server again with your usual launcher. This one-time process
restart loads the new stdin handling. The web **Update & reboot** action
reloads the application inside the existing process.

## Changes

- **Background sessions.** The workspace server reserves the launcher's
  stdin pipe for its EOF watcher. Git can collect first-turn metadata while
  the pipe stays open. Each probe has a five-second timeout and decodes UTF-8
  paths. A failed probe omits the corresponding metadata.
- **Upgrades and restarts.** Windows upgrades restore `pycodex-ws.exe` when
  pip leaves no replacement, including when the installed version is already
  current. Package installation and import checks now have time limits.
- **Command I/O.** Slow stdin readers can yield control while input remains
  queued. Closing a session bounds the wait for output pipes held open by
  descendant processes.
- **CI.** Both the test and publish workflows run process and launcher
  regressions on Windows with Python 3.12.

See the [0.8.3 release notes](https://github.com/Randomizez/pycodex/blob/v0.8.3/docs/RELEASE_0.8.3.md)
for previous changes.

For a core-only installation, run

```sh
python -m pip install --upgrade python-codex==0.8.4
```
