# 0.7.8 release notes

Changes since 0.7.7:

- Add automatic peer-to-peer direct WebSocket shortcut (`/tunnel/peer-direct`)
  for `pycodex-ws` nodes connected to `pycodex-router`: nodes bind a free port
  in `6001–6016` (falling back to an OS-assigned port when occupied), verify
  short-lived `HMAC-SHA256` tickets and mutual `X-Pycodex-Peer-Ack` headers to
  prevent private-IP collisions, reuse pooled direct channels, and fall back
  transparently to `/tunnel/peer` router relay.
- Support automatic browser direct connections over the same `6001–6016`
  listener without modifying `pycodex-router` or passing `--listen 0.0.0.0`:
  top-level `http://` entry navigations probe reachable local and
  router-observed IPv4 addresses, exchange a one-time HMAC ticket for a
  per-node `HttpOnly` session cookie, preserve the bound port and session across
  in-process **Reboot** (`POST api/reload`), and fall back to router relay when
  unreachable.

To upgrade the workspace and its matching `pyagy` and `python-codex`
dependencies, run the following command with the Python interpreter that runs
the workspace:

```sh
python -m pip install --upgrade pycodex-ws==0.7.8
```

Existing running `pycodex-ws` nodes can also upgrade directly from the browser
using **Settings → Update & reboot** and refreshing the page.
