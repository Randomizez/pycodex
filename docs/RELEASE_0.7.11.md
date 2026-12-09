# 0.7.11 release notes

Changes since 0.7.10:

- **Agent API & session creation enhancements**:
  - `POST /api/sessions` now supports creation-time
    `extra_contextual_user_messages` (`str`, `list[str]`, or `null`, immutable
    after conversation start, appended after workspace defaults, persisted in
    `.pycodex-ws.json` across restarts and degraded-session promotion, and
    exposed in `GET /api/session`, `GET /api/sessions/{id}/state`, and WS
    snapshots across `pycodex`, `pyagy`, and `peer:` profiles).
  - `POST /api/sessions` now supports optional `model` and `reasoning_effort`
    overrides applied before any initial `prompt` using the same validation and
    runtime semantics as `/model` and `/effort` (including catalog validation
    for known `supported_reasoning_levels` and clean rollback with zero leftover
    tabs on rejection).
  - `agent_api_request` now allows `POST .../api/sessions/{id}/read` alongside
    profile-aware session creation (`POST /api/sessions`), cleanup
    (`DELETE /api/sessions/{id}`), and peer discovery (`GET /api/peer-nodes*`).
  - Workspace tab IDs persist across restarts and reloads, and `.pycodex-ws.json`
    writes are atomic with transactional rollback on persistence failure.
- **Workspace UI improvements**:
  - Add a read-only **Extra context** modal inside the bottom-left context ring
    popover to inspect and copy active `extra_contextual_user_messages`.
  - Support direct session deep links via `?session=<session_id>` (and
    `#session=<session_id>`) across single-workspace, multi-workspace, Router
    `/n/<node>/w/<ws>/`, and visitor share-login redirects, removing the
    `session` parameter via `history.replaceState` once applied.
  - Improve unread red-dot clearing with a coalesced read tracker: explicit
    in-chat gestures (wheel/touch/click/typing) clear visible or scrolled-past
    replies even in unfocused split-screen windows without mis-clearing on
    unfocused auto-scroll, unloaded cached tabs, or off-screen replies.
- **Router reliability & lightweight session summaries**:
  - Trusted `pycodex.agent_access` callers can query
    `GET /api/workspaces?include_sessions=1` (and
    `GET /router/api/workspaces?include_sessions=1`) to retrieve bounded,
    preview-truncated session summaries per online workspace in one request,
    preserving compact default responses and the two-password browser boundary
    (older outer shells stay connected on 7-field inventory and enable inline
    summaries after one process restart).
  - Harden `/tunnel/peer` buffered chunk replay, cross-loop cancellation,
    peer offline transient 503 absorption, node metadata/direct route reporting,
    and `RouterClient` rebuild on `POST /api/reload`.

To upgrade the workspace and its matching `pyagy` and `python-codex`
dependencies, run the following command with the Python interpreter that runs
the workspace:

```sh
python -m pip install --upgrade pycodex-ws==0.7.11
```

Existing running `pycodex-ws` nodes can also upgrade directly from the browser
using **Settings → Update & reboot** and refreshing the page.
