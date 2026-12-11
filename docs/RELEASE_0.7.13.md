# 0.7.13 release notes

- **Remote Agent API connections require verified HTTPS.** Before sending its
  device credential, a workspace verifies the router certificate fingerprint
  received over pinned WSS. For a reverse proxy, set `--api-url` to its public
  HTTPS URL so the workspace can verify the certificate and hostname through
  its trusted CAs.
- **Router management requires a fresh password check.** The browser login
  still grants access to verified workspaces. To verify or rename a device,
  save device order, or view the device connection command, enter the router
  password in the isolated management form. Management API clients must send
  a JSON object with a `password` field to `POST /manage/login` and pass the
  returned `token` in the `X-Pycodex-Router-Management` header. Use HTTPS for
  remote management.
- **The router writes a security audit log.** Sign-ins, device connections,
  Agent API authentication and peer access are recorded in
  `<CODEX_HOME>/router-audit.jsonl`. The file rotates at 1 MiB and the router
  keeps four backups.

## Upgrade

Run this command in each router and workspace Python environment, then restart
the corresponding processes. It also installs the matching `python-codex` and
`pyagy` packages.

```sh
python -m pip install --upgrade pycodex-ws==0.7.13
```

Existing device tunnels can reconnect after the router restarts. For remote
Agent API forwarding through the built-in self-signed HTTPS endpoint,
reconnect older device configurations using the router's pinned `wss://`
connection command. Forwarding through this endpoint can return HTTP 503
while the device uses a legacy plaintext tunnel.
