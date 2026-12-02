# 0.7.9 release notes

Changes since 0.7.8:

- Align `pyagy` Claude Opus / Sonnet 5.5 wire protocol and model configuration
  with Antigravity CLI `1.5.21`.
- Display the current `pycodex-ws` package version in the browser workspace
  **Settings** dialog.
- Remove browser HTTP direct handoff from the router shortcut listener so
  `pycodex-ws` keeps the `6000–6016` listener dedicated to backend peer-to-peer
  `WebSocket /tunnel/peer-direct` connections while browser sessions stay on the
  router origin.

To upgrade the workspace and its matching `pyagy` and `python-codex`
dependencies, run the following command with the Python interpreter that runs
the workspace:

```sh
python -m pip install --upgrade pycodex-ws==0.7.9
```

Existing running `pycodex-ws` nodes can also upgrade directly from the browser
using **Settings → Update & reboot** and refreshing the page.
