# Workspace resource API

This reference ships with `pycodex-ws`, beside `workspace.html`. The interface
customization prompt includes its absolute path so the Agent can read the
installed API contract without a repository checkout.

Custom frontends use the same authenticated backend as the built-in workspace.
Paths below are workspace-relative: use `api/...` from its page, or prefix with
`/w/{workspace_id}/` on a multi-workspace server. Existing endpoints remain
available. Resource responses include `api_version: 1` and use
`Cache-Control: no-store`.

## Workspace sharing

`GET api/share`, `PUT api/share` and `DELETE api/share` require the server's
administrator identity. PUT takes `{"password": "..."}`; the password must be
nonempty and differ from the configured workspace server administrator password.
Sharing is unavailable when that administrator password is unset.

The response is `{enabled, available, url}`. `url` is the workspace's existing
page path including any mount prefix. GET never returns a password or token.
DELETE disables sharing; PUT rotates its password and visitor grant.
These endpoints require a JSON object for PUT and return `Cache-Control: no-store`.

`POST /login?next=<workspace-path>` reuses the normal login form. The administrator
password grants administrator access; a matching share password grants access
only to that workspace. The server checks the cookie's grant on every HTTP and
WebSocket request. Visitor login redirects are restricted to the granted
workspace. Passwords and tokens have no persistence, and password changes,
revocation or process restart invalidate old grants. Revocation closes existing
visitor WebSockets without cancelling accepted Agent work.

The rendered page has `data-access-role="admin"` or `"visitor"` on its body.
Custom frontends can use `__ACCESS_ROLE__` to hide management controls; authorization
is enforced on the server regardless of UI visibility. Sharing does not reduce
Agent execution permissions, and does not replace Router authentication.

## External Call

Administrators create a temporary conversation with `POST api/external-call-sessions`
and an object containing an optional `profile`. Omission or `null` uses the workspace
default. Each successful POST creates a new tab and returns `{binding, profiles,
default_profile}` with `Cache-Control: no-store`. The binding contains `session_id`,
`url` (the session's `b/<code>` endpoint URL for the current request) and
`one_liners: {linux, windows}` for that session. `GET api/external-call-sessions?session_id=<id>`
returns the same binding for an open external session in this workspace. With an
ordinary, missing or closed session it returns `binding: null`. Browser administrator
`GET api/session` responses also include `external_call: binding` when the selected
session is an open external session; ordinary sessions, visitors and
`pycodex.agent_access` requests omit `external_call` and cannot read or create bindings.
`GET api/session?workspace=true` additionally returns `views` (the `GET api/views`
list, or a `views_error` string) and `board` (the `GET api/board` status, or `null`
when Canvas is disabled); the built-in page uses it as its only polling request.

Send tasks through the normal Web message or WebSocket interface. `exec_command`
and the other configured host tools operate in the workspace. `client_exec_command`
accepts `{"cmd": "<shell command>"}`, executes it noninteractively in the connected
terminal, and returns `{output, exit_code, wall_time_seconds}`. Parent and
child calls share the terminal in sequence. External Call sessions append
`<external_call_context>` to `extra_contextual_user_messages` (preserving existing
workspace contextual messages such as Canvas, inherited by child Agents and
retained across compaction without writing connection credentials to prompts or
rollouts) so the model distinguishes the host workspace machine from the connected
client machine. Assistant replies are displayed in the conversation.

Each session exposes workspace-relative `b/<code>`, where `<code>` is a random
10-character lowercase unambiguous credential (`[a-hjkmnp-z2-9]`). The credential
is independent of browser cookies and the tab ID, grants access only to this
command exchange, and is invalidated when the session closes. Any executable or
runtime can drive the endpoint; the supplied Bash and PowerShell one-liners are
built-in client examples.

- `GET b/<code>` (with neither `o` nor `e` query parameters) waits for and
  returns the next raw `cmd` as `200 text/plain; charset=utf-8`. Reconnecting
  replaces any previous waiting `GET` with HTTP 409 and redelivers an
  unacknowledged in-flight command. Idle requests remain pending; there is no
  empty completion response and no model turn is started by `b/<code>`.
- `POST b/<code>` (with optional integer query `e=<exit_code>`) or `GET b/<code>`
  supplying `o` and/or `e` query parameters submits the result of the in-flight
  `client_exec_command` and returns `204 No Content`. `POST` reads UTF-8 output
  from the request body (falling back to `o` when the body is empty); `GET`
  reads `o` (default `""`). `e` defaults to `0`.

Reporting a result when no command is waiting returns 409, invalid UTF-8 or a
non-integer `e` returns 422, and output is limited to 1 MiB (413; `GET` URLs are
also bounded by HTTP server/proxy request-line limits). Closing the tab releases
waiting calls and HTTP requests (410 for active waiters, 401 thereafter). The
ordinary rollout is retained. Tabs, credentials and pending calls are scoped to
the lifetime of the server.

## Creating sessions

`GET api/sessions` returns `{sessions, profiles, default_profile}`. `profiles`
contains only names from the server's Codex config; no provider configuration
or credentials are returned. The catalog combines adjacent `*.config.toml` files
and embedded `[profiles.NAME]` tables and rejects duplicate names. It is reloaded
on every catalog request and session creation; additions, edits and removals
take effect without restarting the server. Responses use `Cache-Control: no-store`.
`default_profile` is the launch `--profile`, then the current top-level config
`profile`, or `null` for the base configuration. Invalid catalog configuration
or duplicate names return HTTP 400 rather than a stale catalog.
Each session list entry includes its effective `profile` name or `null`.
When connected to `pycodex-router` (browser requests without `pycodex.agent_access`),
`GET api/sessions` returns the local catalog immediately with `router_connected: true`
(no router RPC) and surfaces `local_profile_error` instead of failing HTTP 400 when
local configuration cannot be loaded; `GET api/peer-nodes` returns `{peer_nodes: [{id, short_id?, name, alias, route?}]}` in router
alias order (`short_id` is the unambiguous 5-character route prefix or the full 52-character ID on collision; `route` reports `{mode: "direct"}` or `{mode: "relay", reason}` once
probed), and `GET api/peer-nodes/{node_id}/profiles` accepts either the full 52-character identity or a router-confirmed unambiguous 5-character short ID (returning HTTP 400 if ambiguous, targeting the current device, or connected to an older router without `short_id`) and returns
`{profiles, default_profile}` for that online peer node. Trusted
`pycodex.agent_access` callers can also query `GET api/peer-nodes*`, create
profile-selected sessions with `POST api/sessions`, mark replies read with
`POST api/sessions/{session_id}/read`, and close non-last tabs with
`DELETE api/sessions/{session_id}`.

`POST api/sessions` accepts `{title?, prompt?, profile?, name?, trigger?, model?, reasoning_effort?, extra_contextual_user_messages?}`.
Title is a string. The initial prompt accepts the same text or content array as
`POST api/session/message`. Both default to an empty string. Profile is a string name (local profile name, or
`peer:<node_id>`, `peer:<node_id>@base` or `peer:<node_id>:<profile>` for an online router peer, where `<node_id>` may be the full 52-character identity or an unambiguous 5-character short ID);
omission or `null` uses the current server default, and peer profiles resolve and pin the
canonical 52-character peer ID and active profile (`peer:<full_node_id>:<profile>` or `peer:<full_node_id>@base`) at creation time. An
unknown or removed name returns HTTP 400; invalid field types or unknown fields (such as `message`) return HTTP 422. An empty body still creates a default session.
`model` and `reasoning_effort` are optional single-token strings or `null` (invalid types, empty strings, whitespace or control characters return HTTP 422). When supplied, they are applied after the session starts and before any optional initial `prompt` is submitted, using the same validation and runtime-only (non-persisted in `.pycodex-ws.json`) state semantics as `/model` and `/effort` across `pycodex`, `pyagy` and `peer:<node>...` profiles (`reasoning_effort: "default"` resets to the provider/profile default). If the session or profile rejects an unsupported `model` or `reasoning_effort`, creation fails with HTTP 400 and closes the temporary session without leaving a tab behind.
`extra_contextual_user_messages` is an optional string, array of strings, or `null` (blank/whitespace-only entries are dropped; invalid types return HTTP 422). Nonempty entries are appended after the workspace's default contextual messages (such as Canvas), dynamically injected as contextual user messages on every turn without being written to conversation history or rollouts, and persisted in the saved tab state (`.pycodex-ws.json`) across restarts and degraded-session promotion. They are fixed at creation time and cannot be mutated once a conversation starts.
The selected profile configures both the model and Agent instructions; CLI
overrides still apply. A nonempty prompt is submitted through Runtime.
`name` and `trigger` (boolean, default `true`) follow the message contract below:
`trigger: false` places the user message in the Runtime mailbox without starting
a turn or creating a rollout file, leaving the new session idle until a real turn runs.
The response contains `ok`, `session_id`, `sessions`, and `snapshot`, plus the
submission receipt when a prompt was supplied.

The saved tab stores its `id`, selected `profile` name (including an explicit `null` for the
base configuration), and any nonempty session-specific `extra_contextual_user_messages`. Restart preserves the tab's `session_id` and resolves that profile name against the current config,
even when the launch default changed. Older tabs without an `id` or `profile` allocate a new tab ID and use the
launch default. A missing saved profile fails restoration. Existing sessions
keep their configuration; this API does not switch profiles in a running tab.

The built-in page also supports opening a specific session directly via
`?session=<session_id>` (or `#session=<session_id>`), taking precedence over the
tab remembered in `sessionStorage`. Once matched and applied, the `session`
parameter is removed via `history.replaceState` while preserving unrelated query
parameters and hash fragments; an unknown ID falls back smoothly to the normal
saved/default session.

## Markdown images

`GET/HEAD api/views/{id}/images/{path}` serves an image relative to an open
local Markdown file. The resolved path must stay within the document's directory.
The image loads inline in the existing tab and works with Canvas disabled.
`GET/HEAD api/images?path=...` serves an absolute local PNG, JPEG, GIF or WebP
through the workspace's authenticated routes, with the image viewer's 10 MiB
and 20 megapixel limits. Loading an image leaves the view list untouched.

## PDF previews

`POST api/views/open` with `{"href": "report.pdf"}` opens a local PDF using the
normal file-view path resolution. Its document has `media_type: "application/pdf"`
and source metadata, without text or embedded file bytes.
`GET/HEAD api/views/{id}/pdf` streams that view's current file with
`Content-Type: application/pdf` and inline disposition; `?download=true`
selects attachment disposition. These routes require workspace authentication.
Closing the view removes access through that ID. They accept no file-path input.
PDF files do not use the text/image snapshot size limit; invalid headers are
rejected. `revision` in the iframe URL changes when file metadata changes.

## State and resources

| Method and path | Response fields |
| --- | --- |
| `GET api/sessions/{id}/state` | `state`, `cursor` |
| `GET api/sessions/{id}/models` | `model`, `models` |
| `GET api/sessions/{id}/history?limit=100&before=...` | `source`, `items`, `next_cursor` |
| `GET api/sessions/{id}/agents` | `root`, `agents` |
| `GET api/sessions/{id}/background-work` | `background_work` |
| `POST api/sessions/{id}/commands` | `submission_id`, `submission` |
| `GET api/sessions/{id}/submissions/{submission_id}` | `submission` |

`id` is the tab ID from `GET api/sessions`. It remains stable across `/resume`.
`state.agent_id` and `state.agent_path` identify the registered Agent;
`state.agent_session_id` identifies its current rollout session. Session `/fork`
is no longer available.

State includes:

- `model: {name, reasoning_effort}`, `title`, and `cwd`;
- `busy`, `running`, `closed`, and `accepts_input`;
- `active_turn`: IDs, complete `messages` passed to the current execution,
  accumulated `assistant_text`, current `reasoning` (raw `reasoning_text` when
  present, otherwise the latest `summary_text`), and `model_errors`,
  or `null`; completed history is excluded;
- `last_reasoning`: after a successful turn or resume, the latest readable
  reasoning since the last visible message, if any. During a turn the live
  value is in `active_turn.reasoning`;
- `queued_inputs`: `submission_id`, `turn_id`, `queue` (`steer` or `enqueue`)
  and visible input `messages`, in execution order; merged steer inputs share one
  submission ID while each message retains its own ID, author and creation time;
- `commands`: currently queued/running commands with their submission IDs;
- `input_request`, `plan`, and `background_work_count`;
- `extra_contextual_user_messages`: full ordered list of dynamic contextual user
  messages active for this session (also included in `GET api/session` `snapshot`);
- `context_window`, `max_context_window`, `auto_compact_token_limit`,
  and the latest `usage_tokens`.

`running` describes Agent execution; `busy` additionally includes queued turns
and draining. Command status is separate, so a custom command can run while the
Agent is idle. State/model queries do not add control messages or invoke a model
completion.
Workspace model clients implement `ModelControl`, including an explicit
`reasoning_effort` (possibly `None`) and `list_models()`. The core Agent's
`ModelClient` also supplies effective reasoning effort for context assembly.

The response's `root` is the selected Agent and `agents` is its flattened
descendant tree. Each row includes `agent_id`, `parent_agent_id`, canonical
`agent_path`, `status`, `elapsed_seconds` and `last_message`. Status is `pending_init`, `running`,
`interrupted`, `shutdown`, `{completed: text}` or `{errored: text}`.
`last_message` and the session list's `last_assistant` show the latest assistant
text, including streamed text. When creating views for `harness = "pyagy"`,
the workspace enables `preview_reasoning` for the root and its subagents.
Their previews temporarily show the full current reasoning text or summary with
its original paragraph breaks. The next assistant delta restores the accumulated
reply. Completed replies contain assistant text. Polling does not start turns,
change history or grant interactive permissions to descendants.
`elapsed_seconds` measures the current or most recent turn with the Runtime's
monotonic clock. It starts at turn start, freezes on completion, failure or
interruption, and resets on the next turn. It is zero before the first turn;
opening the panel or attaching a frontend does not reset it.
Closing a child, including capacity reclamation, unregisters it after cleanup.
Its row and cached view are removed, and its subscriptions are closed. Requests
using the old Agent ID return 404. Reusing its task name creates a new Agent ID;
messages already delivered to the parent remain in that conversation.
Registered IDs remain fixed across resume. Add `?agent_id=...` to state,
models, history, agents, background-work or commands to target an owned child.

The built-in context popover uses these rows to render the tree beneath
`To compact: N/limit` and an `Extra context` trigger showing the active count
of `extra_contextual_user_messages` (opening a read-only modal to inspect and
copy each entry). Its `n running · m failed` summary counts running and
errored Agents across all displayed Agents, including the root. Each name is
followed by `for x min`, showing `elapsed_seconds` in minutes to one decimal place.
Errored rows display the error text from `status.errored` in place
of `last_message`, with wrapping and a tooltip containing the full error.
Within each sibling group, running and initializing Agents
appear first, preserving source order within active and inactive groups; polling
updates the order as statuses change. Usage comes from the latest provider token
count and the limit is the auto-compaction threshold; unknown usage is `—`, and an unset
threshold is `Off`. The tree exists only for the live root runtime; restoring a
saved workspace does not restore child runtimes.

Background records have `tool` and `kind`. Exec records include `session_id`,
`pid`, `tty`, `status` (`running` or `exited`) and `exit_code`. They omit shell
arguments, environment and process output. Entries disappear when the exec
manager releases them; this is an inventory, not an execution archive.
Clock records include `enabled`, `period_m`, `status` (`disabled`, `paused`,
or `armed`) and timezone-aware `next_fire_at` (`null` when not armed).
In `pyagy` profiles, `schedule` records include `session_id`, `task_id`,
`summary`, `start_time`, `is_daemon` and `status` (`running`, omitting raw
prompts), and `subagent` records include `conversation_id`, `role`,
`type_name` and `status` (`running`).

## Commands and results

Commands use a name without the slash and an optional string argument:

```js
const response = await fetch(`api/sessions/${sessionId}/commands`, {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({command: "effort", argument: "high"}),
});
if (!response.ok) throw new Error((await response.json()).detail);
const {submission_id} = await response.json();
const result = await fetch(
  `api/sessions/${sessionId}/submissions/${submission_id}`,
).then(response => response.json());
```

Accepted requests return HTTP **202**, including fast commands. Records contain
`submission_id`, `agent_id`, `kind`, `status`, `result`, and `error`; commands
also have `command`. Status progresses through `queued`, `running`, then
`completed` or `failed`. Failures have `error: {type, message}`. Query until
terminal or consume WS `submission` notifications. A 202 receipt does not imply
execution succeeded.

Names come from Runtime's command registry, including workspace commands.
`queue` is excluded here: send `/queue <message>` through the message endpoint.
Operations retain their idle/admission requirements. Runtime owns serialization
and draining. HTTP request completion or disconnect does not cancel an accepted
command. This adds no turn cancellation, queue editing or arbitrary tool execution.

`GET api/session?session_id=<id>&runtime_info=true` returns a two-line pointer
with the `GET api/help?session_id=<id>` command and the installed `pycodex` /
`workspace_server` package directories. `GET api/help` (with optional
`session_id`, and also mounted at root `GET /api/help` on multi-workspace
servers) returns the plain-text session identity and cross-Agent communication
guide (`api/workspaces`, `api/sessions`, `api/sessions/{id}/read`, `api/session/message`, `api/session`
and `/router` bridge). For Agent messages, set `name` to the sending Agent's
username. The example uses the sending session's title when available. An untitled
Agent can choose a short name. `session_id` addresses the recipient and `prompt`
starts with the message text. Include a reply address at the end if needed.
Plain text steers by default. Use `/queue <message>` for an independent follow-up
turn. The same behavior applies through the router. These requests reuse the
frontend input contract, so plain text answers a pending input request when one
exists.
When launched by `pycodex-ws`, same-user local Agent access uses a temporary
owner-only header file (`api.header` containing `X-Pycodex-Agent-Token` for
direct local HTTP), keeping passwords, cookies and router keys out of
`runtime_info`, `api/help` and rollouts.

`POST api/session/message` accepts optional `name` and `trigger` fields alongside
`session_id`, `prompt` and `sender`, for example:

```json
{"session_id":"<target>","prompt":"Review this change","name":"reviewer","trigger":false}
```

For multimodal sessions, `prompt` can contain any ordered combination of
`input_text`, `input_image` and `input_audio`, including an image or recording alone.
The same payload works as the initial prompt and in a WebSocket `send`.

```json
{"session_id":"<target>","prompt":[{"type":"input_text","text":"Compare these"},{"type":"input_image","image_url":"data:image/png;base64,<encoded bytes>"},{"type":"input_audio","audio_url":"data:audio/wav;base64,<encoded bytes>"}]}
```

Use base64 data URLs for images and recordings with Gemini, including pyagy.
Images may specify `detail` (`auto`, `low`, `high`, `original`). Responses Lite omits
this hint. Gemini sends the image bytes and WAV, MP3, M4A, Ogg or WebM audio
as `inlineData` without transcoding. Each recording can be up to 50 MiB.
Native Responses also accepts an HTTP(S) `image_url` or an uploaded `file_id`
in place of `image_url` or `audio_url`. Workspace never fetches remote images.
Content arrays are delivered literally, including text beginning with `/`.

Unless answering a pending input request (`request_id`, with optional `answer`,
`session_id` and `name`), `prompt` must be a string or a nonempty content array. Omitting `prompt`,
passing invalid field types, or supplying unexpected fields (such as `message`)
returns HTTP 422 with an explicit error instead of submitting an empty message.
`name` is a string and defaults to `"user"` when omitted. Strings are preserved
as supplied, including empty strings. `null` and other non-string values return
HTTP 422. `trigger` is a boolean and defaults to `true`; non-boolean values return
HTTP 422. When `trigger` is `false`, a nonempty `prompt` is delivered literally as
a `UserMessage` (bypassing slash-command parsing and pending input requests) to
the Runtime mailbox with `kind: "message"`, without starting or interrupting a
turn and without creating a rollout file while idle; it is committed with the
next turn or sampling boundary.
WebSocket `send` and `answer` enforce the same field and type validation; invalid
payloads return a failed `send_result` without closing the connection. Names apply to user messages
from ordinary input, `trigger: false` delivery and `/queue`, including merged batches.
They do not apply to slash-command results, empty input or input-request answers.

This is local metadata, separate from transport `sender` and the `user` role.
It is returned as `payload.name` on user messages in the history API; old records
without the field use `"user"`. Recording-enabled sessions persist it in the
rollout and restore it on resume, including retained messages in compaction
checkpoints. Unrecorded sessions keep it in memory. Model request serialization omits `name`, including
after resume and during compaction.

The display snapshot at `GET api/session` exposes `turns[].messages` as an ordered
array of `{message_id, text, name, visible, created_at}`. `visible` is `true` for
ordinary inputs or a non-empty tag label string (such as `"Wake-up"`) for
automatic wake-ups and system notifications, which the built-in page renders as
compact expandable dividers instead of user bubbles (`false` entries are omitted
from display turns). Each ordinary input appears separately
with a header showing its time and, when `name` is non-empty and not `"user"`,
its author, including inputs with identical text. `prompt` is
derived by joining `visible === true` texts, and `prompt_at` is the first input's creation
time. `response_at` is the committed assistant message's creation time. These
timestamps survive queueing, steer and resume; unknown legacy times stay `null`.
`response_phase` carries the latest committed assistant message's phase. While
the turn is running, the built-in page displays `thinking` or, when empty, the
committed `response` in one animated Markdown block. A final-phase response
takes precedence immediately and uses the same block.
Temporary replies omit the displayed timestamp and duration; their stored
creation time remains available in the snapshot and rollout.
Local message IDs are distinct from provider response-item `id` values and are
not sent to the model. Legacy display messages receive stable IDs on read.
Restoration reads backwards from the rollout tail for the latest 80 complete
display rows, including compaction markers. This display limit does not truncate
the active model context restored by resume.

Wire events carry complete message data in `input_queued.payload.message`,
`turn_started.payload.messages` and `messages_added.payload.messages`.
`messages_added` means history was committed, including retained partial replies;
terminal events update execution status. Attach/history snapshots restore the
view directly without replaying turn or stream events.

Regular workspace message receipts are also queryable. Their successful result
contains `turn_id`, `output_text`, and `iterations`. Command events observed
from other frontends are retained as well. Retention is **all pending submissions
plus the last 500 completed submissions** in the workspace session's memory,
shared across its observed agents. Restart/deletion clears this store;
expired/unknown IDs return 404. Submission lookup does not need `agent_id`.

Malformed input returns 422, missing resources return 404, and admission rejected
because the Agent is shutting down returns 409. Execution failures after
admission appear in the submission record.

## History pagination

`limit` is between 1 and 200. The initial page contains the newest records;
each page is chronological. Pass `next_cursor` as `before` for older records;
stop at `next_cursor: null`. Cursors are opaque.

Items contain `index`, `type`, and `payload`. A `response_item` carries the
serialized conversation item, including tool calls/results and available
reasoning records. This does not decrypt reasoning or reconstruct unrecorded
output. Both harnesses forward live `reasoning` events with raw `reasoning_text`
when available and otherwise the latest `summary_text`. In native pycodex,
the display snapshot's `thinking` field contains streamed assistant text.
Pyagy also displays readable reasoning there and in Feishu's working output.
Conversation history and final replies retain their original item types.
A `compacted` item contains its summary in `payload.message`; it does
not duplicate the checkpoint's replacement history.

Recorded sessions use `source: "rollout"` and retain pre-compaction records.
Session metadata and duplicate display events are excluded. Reading uses bounded
page memory and scans the rollout up to the requested record; no separate
database/index is maintained. File I/O runs off the session loop.

Unrecorded sessions and forks before their first write use
`source: "active_history"`; only current in-memory history is available.
Appending preserves older cursors. Compaction, a changed session/source, or
the transition from unwritten to recorded history can invalidate a cursor;
HTTP 409 directs the client to restart pagination. Sources are append-only;
external rollout edits are not a supported pagination workflow.

## WebSocket state and replay

Connect to `ws/session?session_id=...`, optionally with `cursor=...` and
`agent_id=...`. Existing authentication and same-origin checks apply.

`hello` retains `snapshot` and `events` and adds `api_version`, `state`, `cursor`,
and `reset_required`. Subsequent events include a cursor and lightweight state.
The legacy display snapshot remains on its existing event types.

- Without a cursor, hello contains the last 200 cached events.
- A valid cursor replays events strictly after it, up to the 500-event window.
- An expired cursor, different stream or future sequence returns
  `reset_required: true`, no replay events and a fresh snapshot/cursor.
- Invalid cursor syntax produces a WS error and closes the connection.

Hello's state is authoritative at its cursor; older events fill the timeline
and should not overwrite that state. Process live events in cursor order and
save the last processed cursor for reconnecting. State snapshots, cursor
allocation, hello subscription and publication share a lock across worker/server
threads.

The stream includes structured Runtime/tool/model events, `runtime_updated`
notifications for plan, queue, command and resource changes, and `submission`
notifications containing result records. Agent/background change notifications
tell clients to re-query the inventory.

Events are memory-only and retained by count. Replay guarantees apply inside
that window; a rollout is not a persistent timing/retry/WS log. Child streams
are created when first observed and have separate cursors, excluding earlier
events. Their WS connection is read-only: `ping` works; `send`/`answer` is rejected.
Observing a child does not enable interactive requests or rollout recording.

## Skill catalog

`GET api/skills` returns `{skills: [{name, description}]}` with `Cache-Control:
no-store`. It uses the workspace's configured Codex home and the shared
`list_skills` discovery operation. Workspace authentication and URL scoping apply;
no model session is created, and file paths or skill bodies are not returned.
Optional frontend code performs matching and insertion through the existing
extension host. The default page makes no automatic skill catalog requests.

## Built-in page extension host

An optional `mount(host)` export in `~/.pycodex/frontend/custom.js` is called
once when the built-in page initializes. Side-effect-only modules still load
normally. Initialization failures are shown in the page. `?builtin=1` disables
loading and mounting. A complete HTML replacement owns its initialization.

```js
export function mount(host) {
  const update = async sessionId => {
    if (!sessionId) return;
    const {state} = await host.request(`api/sessions/${sessionId}/state`);
    if (host.getActiveSessionId() === sessionId) {
      document.body.dataset.agentBusy = String(state.busy);
    }
  };
  update(host.getActiveSessionId()).catch(console.error);
  host.onSessionChanged(id => update(id).catch(console.error));
}
```

The frozen host has `apiVersion: 1`:

| Method | Contract |
| --- | --- |
| `getActiveSessionId()` | Current tab ID; initially may be empty |
| `selectSession(id)` | Switch to an existing tab; returns a promise |
| `onSessionChanged(handler)` | Subscribe; returns an unsubscribe function |
| `getDraft()` | Structured composer draft, including context parts |
| `replaceDraftText(start, end, text)` | Undoable text replacement using draft offsets; context parts count as one position |
| `setDraft(draft)` | Replace current draft; `draft.parts` must be an array |
| `setBanner(id, banner)` | Set or update a top-of-chat banner (`null` removes it); returns an unsubscribe/remove function |
| `openView(href, srcPath)` | Open a file/Git/workspace link for the current session |
| `request(path, options)` | Fetch workspace-relative JSON; HTTP failures reject |

`setBanner(id, banner)` accepts a non-empty string `id` and an object with at
least `label` or `text`, plus optional `icon` (`"terminal"`, `"customize"`, or
`"info"`), `sessionId` (scoped to one tab when set, or shown across the
workspace when omitted), `adminOnly` (boolean, hidden from share visitors),
`actions` (`{label, href?, target?, copyText?, copyLabel?, viewHref?, srcPath?, onClick?}[]`),
and `details` (a plain-text note string or `{label, value?, copyable?, copyLabel?, actionLabel?, href?, target?, viewHref?, srcPath?, onClick?}[]` rows).
`href` values are restricted to `http:`, `https:`, and `mailto:` URLs. Server
wrappers rendering `workspace.html` (including with `?builtin=1`) can also
embed declarative JSON banners via `<script type="application/json" data-pycodex-banner="id">{...}</script>`,
using the same non-callback fields.

Tab-change callbacks run after the synchronous draft/view switch. Check the
current session when applying asynchronous results. Host state is browser-local;
this does not add cross-device draft storage.
