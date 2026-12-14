# 0.8.2 release notes

- **Faster cross-ocean peer-direct tunnels.** Direct WebSocket probes now allow
  long-RTT TLS handshakes (`3.0s` open / `5.0s` probe timeout) and classify
  Python 3.11+ `TimeoutError` and synthetic loopback refusals accurately so
  peers connect directly instead of staying on relay. Upgraded peers also enable
  `TCP_NODELAY` on both ends, negotiate WebSocket `permessage-deflate`
  compression with automatic fallback for older peers, and pipeline `open` +
  `http.request` frames without waiting an extra round-trip for `open.ack`.
- **Generic Peer Tunnel Delta Proxy v1.** Repeated `POST`, `PUT`, and `PATCH`
  uploads to `/api/peer-proxy`—both `X-Peer-Profile` and arbitrary
  `X-Peer-Target-Url`, across the profile loopback bridge,
  `RouterClient.peer_request`, and streaming `RouterClient.forward_peer`—now
  automatically send exact byte deltas (`PXD1`) once a baseline is confirmed and
  the patch saves more than 30%. Includes single-shot `428` fallback,
  authenticated caller cache isolation, and full backward compatibility with
  older peers.
- **Tunable in-memory delta cache budgets.** Both sides expose optional
  environment variables (`0` disables caching with zero buffering/hashing
  overhead): `PYCODEX_PEER_DELTA_SERVER_MAX_MB` (default `64`),
  `PYCODEX_PEER_DELTA_SERVER_MAX_ENTRIES` (default `32`),
  `PYCODEX_PEER_DELTA_SERVER_TTL_SECONDS` (default `900`),
  `PYCODEX_PEER_DELTA_CLIENT_MAX_MB` (default `32`), and
  `PYCODEX_PEER_DELTA_CLIENT_MAX_PER_KEY` (default `6`).

Previous changes:
[0.8.1 release notes](https://github.com/Randomizez/pycodex/blob/v0.8.1/docs/RELEASE_0.8.1.md)

## Upgrade

To upgrade the browser workspace and its matching `python-codex` and `pyagy`
dependencies, run

```sh
python -m pip install --upgrade pycodex-ws==0.8.2
```

For a core-only installation, run

```sh
python -m pip install --upgrade python-codex==0.8.2
```
