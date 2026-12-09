# 0.7.12 release notes

Changes since 0.7.11:

- **Short 5-character device IDs across Agent, peer, and Router APIs**:
  - Router `GET /api/workspaces` (including Agent discovery via
    `/router/api/workspaces`) now uniformly returns unambiguous 5-character
    `/n/<short_id>/` URLs for both `nodes[].url` and `workspaces[].url`, and
    exposes `nodes[].short_id` (falling back to the full 52-character identity
    whenever a prefix collides across saved online or offline devices; full
    52-character paths remain permanently valid).
  - Router registration replies include `route_id`, and `RouterClient` opts into
    live `route_id` control updates (`route_updates: true`) so `GET /api/help`
    prints short `device=/n/<short_id>` paths and automatically switches to the
    canonical 52-character path if a colliding prefix registers while online.
  - Peer profile discovery and session creation now support router-confirmed
    5-character short IDs: `GET /api/peer-nodes` exposes `short_id`,
    `agent_api_request` permits 5-character `peer-nodes/<id>/profiles`, and both
    `GET /api/peer-nodes/{node_id}/profiles` and `POST /api/sessions`
    (`peer:<id>`, `peer:<id>@base`, `peer:<id>:<profile>`) resolve unambiguous
    short IDs while pinning canonical 52-character IDs in saved tab state and
    manifest caches (rejecting ambiguous, offline-colliding, self-targeting, or
    older-router unconfirmed short IDs with HTTP 400).
  - Router management endpoints (`POST /api/nodes/{node_id}/verify`,
    `POST /api/nodes/{node_id}/alias`, and `POST /api/nodes/order`) now accept
    both unique 5-character short IDs and full 52-character IDs while persisting
    canonical 52-character identities.

To upgrade the workspace and its matching `pyagy` and `python-codex`
dependencies, run the following command with the Python interpreter that runs
the workspace:

```sh
python -m pip install --upgrade pycodex-ws==0.7.12
```

Existing running `pycodex-ws` nodes can also upgrade directly from the browser
using **Settings → Update & reboot** and refreshing the page.
