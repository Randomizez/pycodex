# 0.7.7 release notes

Changes since 0.7.6:

- Fix inline `$...$` math detection in the browser workspace Markdown renderer so
  currency amounts (such as `$5`, `$49.99`, `$3–$5/月`), shell variables,
  Markdown tables, and fenced or streaming code blocks are no longer mistakenly
  paired into broken multi-line KaTeX blocks; fall back to plain source text
  when inline `$...$` fails KaTeX parsing instead of rendering red error walls.
- Strictly validate JSON payload fields on `POST /api/session/message`,
  `POST /api/sessions`, and WebSocket `send`/`answer` frames: require string
  `prompt` for message submissions and reject missing or unknown fields (such as
  `message`) with HTTP 422 (or a failed `send_result`) and an explicit hint
  instead of silently accepting an empty submission.

To upgrade the workspace and its matching `pyagy` and `python-codex`
dependencies, run the following command with the Python interpreter that runs
the workspace:

```sh
python -m pip install --upgrade pycodex-ws==0.7.7
```

Existing running `pycodex-ws` nodes can also upgrade directly from the browser
using **Settings → Update & reboot** and refreshing the page.
