# 0.7.10 release notes

Changes since 0.7.9:

- Encrypt `pycodex-router` device tunnels and peer-to-peer `/tunnel/peer-direct`
  shortcuts with zero-dependency self-signed ECDSA P-256 TLS (TLS 1.2+,
  negotiating TLS 1.3 when supported) and pre-Upgrade SHA-256 certificate
  fingerprint pinning:
  - `pycodex-router` persists `<codex-home>/router-tunnel.pem` and `0600`
    `router-tunnel.key`, runs `--tunnel-listen` in dual mode by default (serving
    both pinned `wss://KEY.<cert_sha256>@host:port` and legacy `ws://` on the
    same port without changing the browser `--listen` HTTP port), advertises
    the pinned `wss://` connect command in CLI startup output and **Connect a
    device**, and adds `--require-tunnel-tls` to disable plaintext `ws://`.
  - Peer-to-peer `/tunnel/peer-direct` listeners now enforce pinned self-signed
    TLS with `cert_sha256` bound into the target HMAC ack, verify the peer
    certificate before sending `Authorization: Bearer <ticket>`, rotate their
    ephemeral certificate on in-process reload, and degrade gracefully across
    mixed-version router/node upgrades.
- Add `step-5` model metadata and default instruction slug in core context
  assembly and example configs.

To upgrade the workspace and its matching `pyagy` and `python-codex`
dependencies, run the following command with the Python interpreter that runs
the workspace:

```sh
python -m pip install --upgrade pycodex-ws==0.7.10
```

Existing running `pycodex-ws` nodes can also upgrade directly from the browser
using **Settings → Update & reboot** and refreshing the page.
