# pycodex-ws

Browser conversations, a live HTML Canvas, read-only file/diff viewers and
optional Feishu integration for
[`python-codex`](https://pypi.org/project/python-codex/).
Requires Python 3.7+ and installs the matching core version.

For recent changes, see the
[0.8.4 release notes](https://github.com/Randomizez/pycodex/blob/v0.8.4/docs/RELEASE_0.8.4.md).

## Quick start

```bash
python3 -m pip install --upgrade pycodex-ws
pycodex-ws
```

Open `http://127.0.0.1:6007` and click **Create workspace** (this creates and
saves `./workspaces.json` automatically). Model configuration is automatically
inherited from `~/.codex/config.toml` and `~/.codex/.env`. Use
`python3 -m workspace_server` if `pycodex-ws` is not on `PATH`.

Keep stdin open while the server runs. EOF initiates graceful shutdown. On
Windows you can leave the console idle and press Ctrl+Z followed by Enter to
send EOF, or close the stdin pipe if using a launcher. Only the server's EOF
watcher reads the launcher pipe. Commands that need input use their own pipes.
First-turn Git metadata checks decode UTF-8 and time out after five seconds
per command. Restart the server process once when upgrading from a version
that shared the launcher pipe with child processes.

To pre-configure workspaces or customize the bind address, create
`workspaces.json` and pass `--listen` / `--workspace-config`:

```json
{
  "workspaces": [
    {"id": "demo", "work_dir": ".", "state_path": "demo", "enable_board": true}
  ]
}
```

```bash
pycodex-ws --listen 127.0.0.1:6007 --workspace-config workspaces.json
```

Start the router with `pycodex-router --password` and enter the browser login
password at the hidden prompt. With redirected stdin, the router reads one line.
`pycodex-router --password VALUE` also accepts the password as a command-line argument.

With `pycodex-ws --listen-to wss://KEY.PIN@router:6000` (copied from the router
CLI or the **Connect a device** panel; legacy `KEY@router:6000` also remains
accepted unless `--require-tunnel-tls` is set on the router), the OS assigns a
free local loopback port. The CLI prints the local URL and registers that port
with the router over pinned TLS (1.2+, TLS 1.3 when supported); peer-to-peer
direct shortcuts also use automatic pinned self-signed TLS. Add
`--listen 127.0.0.1:6007` to use a fixed port.

The router advertises HTTPS on its browser port for the Agent API. Devices
using the WSS connection above verify the router certificate fingerprint before
sending their identity key. For a reverse proxy, set `--api-url` to its public
HTTPS base URL, including the path prefix. Devices verify that endpoint using
the normal HTTPS CA and hostname checks. The local workspace API and loopback
IP addresses can still use HTTP.

To upgrade an existing installation, restart the router and workspace
processes with the updated package. For the built-in HTTPS endpoint, reconnect
legacy devices using the pinned WSS address from the router. Updated devices
disable Agent forwarding when an older router advertises remote HTTP.

New devices appear as **Unverified** in the router directory. Sign in and
choose **Verify and unfold** on the device group (or **Verify** in Online
devices) to verify the device in place and enable workspace forwarding
and peer access. The router remembers the full node ID across reconnects,
workspace reloads and router restarts. Devices first seen before upgrading
also need this one-time verification.

The browser login lets you browse verified workspaces. Verifying or renaming
a device, saving device order, and showing the device connection command each
open an isolated form. Enter the router password in that form to confirm the
displayed action. The command and management credentials stay inside the form.
Use HTTPS for remote management. A local loopback connection also works.
Upgrading the router applies this boundary to already connected workspaces.

### Router security log

The router CLI writes one JSON record per event to
`<codex-home>/router-audit.jsonl`. It rotates at 1 MiB and keeps four backups,
with `.1` the most recent. Follow the current file across rotations with
`tail -F ~/.codex/router-audit.jsonl` when using the default Codex home.

Look for `login` to see successful sign-ins, password failures and IP lockouts.
`management_login` records password checks for the isolated management form.
`device_connect`, `device_verify` and `device_disconnect` trace a device by its
public `node_id`. `agent_api` records the authentication outcome, HTTP status,
method and route template. `tunnel`, `peer_grant` and `peer_relay` cover tunnel
rejections and peer access. Each record includes UTC time, source IP, transport
and a `loopback` flag for the client address the router used for authentication.
Behind a proxy this depends on Uvicorn's trusted proxy configuration. The
router uses a shared browser password, so a login identifies a source IP.
Requests handled entirely on a workspace device are visible only to that device.

## Conversations and views

The session sidebar starts collapsed. Hover to preview it, click to keep it
open, and click the toggle or empty space again to close it. Expansion narrows
the conversation while keeping the board fixed. On phones, use the header
buttons to switch between chat and board.

Use the expanded sidebar to create, rename or close sessions. Click ×, then
choose **Close** in the same row. **Cancel** or Escape dismisses the confirmation.
The last session stays open. Status dots show running sessions and unread
replies. `/cd <directory>` changes the current
session's working directory while idle; `/model`, `/resume`, `/compact` and
other core session commands are also available.

Use **New session** for the default profile, or its **+** button to choose one.
When connected to a router (`--listen-to`), the chooser first selects a **Node**
(**This device** or another verified online device on the same router) and then selects a
**Profile** from that node. Choosing a peer node runs the Agent, tools, files,
Canvas and rollout recording locally while proxying upstream provider HTTP
requests through the router (`/api/peer-proxy`) using the selected peer node's
profile; API keys and upstream endpoints stay on the peer node and reload on
each request.
The peer tunnel uses [Delta Proxy](../../docs/RUNTIME.md#delta-proxy-v1) for
eligible `POST`, `PUT` and `PATCH` requests to profiles and arbitrary target
URLs with 16 KiB to 32 MiB of plaintext. It sends a patch when the peer has
confirmed an earlier request and the patch saves more than 30%. In-memory
caches default to 128 MiB on the client and 256 MiB on the provider.
Provider entries expire one hour after storage. Tune or disable caching
with `PYCODEX_PEER_DELTA_SERVER_MAX_MB`,
`PYCODEX_PEER_DELTA_SERVER_MAX_ENTRIES`, `PYCODEX_PEER_DELTA_SERVER_TTL_SECONDS`,
`PYCODEX_PEER_DELTA_CLIENT_MAX_MB`, and `PYCODEX_PEER_DELTA_CLIENT_MAX_PER_KEY`.
Setting a value to `0` disables caching on that side.
Older peers continue to receive full requests.
Profiles reload when you open the chooser or create a session, so config changes
apply to new sessions without restarting the server. Existing sessions keep their configuration.

Administrators can use **Settings → Reload PyCodex** and choose **Reboot** or
**Update & reboot** to restart on updated code without restarting the process.
On Windows the launcher is restored if pip leaves no replacement, including
when the installed version is already current.
Idle sessions close at once and running turns finish first (no new turns start
meanwhile); background exec processes are terminated, clock periods resume, and
sessions are restored from disk. Logins and share passwords are cleared; refresh
the page afterwards. The endpoint `POST api/reload` accepts `{"upgrade": true}`
or `{"upgrade": "VERSION"}`, which runs `pip install --no-input --upgrade pycodex-ws` with
the server's Python first. The router connection (`--listen-to`) stays up.

Consecutive model reconnection diagnostics share one collapsed `Model retries`
row per sequence. The summary shows the number of recorded retries, the latest
attempt and its HTTP status when available. Expand it to read the original errors
in a scrollable log. New retries update the same row and preserve its open state;
refreshing starts collapsed. Other model diagnostics and final errors stay visible.

Click Markdown links to open files and comparisons, for example
`[source](app.py:42)` or `[changes](diff:HEAD:app.py)`. A Markdown link such as
`[source](file:///data/project/app.py#L42-L48)` opens the workspace file at line 42.
In a local Markdown preview, `![Screenshot](preview.png)` displays the image beside the Markdown file.
Clicking an `.svg` file opens the image. A link such as `diagram.svg#L5` opens its source at line 5.
Assistant replies can embed a local plot by absolute path, such as `![Plot](/data/results/plot.png)`.
In a code or diff view, select text and choose **Insert into chat** to add editable context to the draft.
Click a context block to edit or remove it before sending.
See [view links and supported formats](../../docs/RUNTIME.md#workspace-content-views).

With embedded VS Code enabled, clicking a file or diff link opens it in the
current browser tab's workbench. You can open the same folder in several tabs
and use each editor independently. Git comparisons display symbolic links as
their target paths. VS Code handles large files using its own editor limits.

When using a router, its directory groups workspaces by device and lists unread
workspaces at the top. Device handles reorder the list; pencil buttons edit
device names.

When messaging another workspace Agent, set `name` to your username (by default,
your session title), put the recipient's ID in `session_id`, and start `prompt`
with the message itself. Plain messages steer active work at the next safe
boundary. Use `/queue` for an independent task that should wait.

The workspace displays the author above the message and retains `name` in session
history across resume. Omitting `name` uses the default `"user"` for ordinary input.
See the [message API contract](workspace_server/WORKSPACE_API.md#commands-and-results).

## Customize the interface

Choose **Settings → Customize Agent** from the conversation header to open a
conversation and the
[optional feature catalog](workspace_server/optional_features/README.md), with
a **Customize Agent** banner at the top of the chat for reopening the catalog,
switching to `?builtin=1`, copying the frontend directory or opening `WORKSPACE_API.md`.
Browse the feature descriptions, then send a feature name, ID or your own
interface request in chat. The Agent starts with that message.
Custom files live in the server user's `~/.pycodex/frontend/`:

- `custom.css` and `custom.js`: optional styles and an ES module, loaded automatically.
- `workspace.html`: optional full-page override; otherwise the packaged page is used.
- Other files: available at workspace-relative `frontend/<path>` URLs.

The frontend build embeds the page styles and JavaScript in the packaged `workspace.html`.
Once the updated files are on the server, refresh the browser to load the new interface.

Refresh to apply changes and keep the selected conversation. Open the workspace
with `?builtin=1` to bypass all customizations; click “Re-enable customizations”
to return. Changes apply to all workspaces for that OS user.
See the [customization contract](../../docs/RUNTIME.md#frontend-customization).
For custom interfaces, the [resource API](../../docs/WORKSPACE_API.md) exposes
state, model catalogs, asynchronous command results, paginated history, event
replay and sub-agent/background-work inventories. A `mount(host)` export in
`custom.js` can access the built-in page's session, draft, banner (`host.setBanner`)
and view controls, and host wrappers can embed `<script type="application/json" data-pycodex-banner>` banners.

Backend module ownership and the preserved session interfaces are documented in
the [runtime guide](../../docs/RUNTIME.md#workspace-session-api).
File/Git source resolution and view storage retain their existing public classes;
see [content views](../../docs/RUNTIME.md#workspace-content-views).

The Agent adapts the selected feature's source into your frontend.
To share a local change, ask it to publish a
feature PR on GitHub; the [contribution guide](workspace_server/optional_features/CONTRIBUTING.md)
specifies the source, documentation, validation and PR format.

## Share a workspace

Start the workspace server with an administrator password (`--password`), then
choose **Settings → Share** in a workspace. Set a different share password and
send the displayed workspace link and password to the recipient.

The existing login page accepts either the administrator password or the share
password for the workspace being opened. Visitors can use all its conversations,
Canvas, files, APIs and WebSocket connections, but cannot access workspace
management, another workspace or sharing settings. The settings button and
management navigation are hidden for visitors.

Passwords, verification values and visitor tokens are kept only in process
memory. Changing the password or stopping sharing invalidates existing visitor
logins and disconnects their WebSockets. Restarting the process clears all
shares. Already accepted Agent work continues.

This restricts web access; Agent tools retain their existing file and execution
permissions. An unprotected server must configure its administrator password
before enabling sharing. Router authentication is unchanged: a link through a
router still requires its normal login.

## External Call

Open **Settings → External Call**, pick a profile and click
**Create session**. The workspace selects the new conversation and pins an
**External Call** banner at the top of the chat with **Copy Bash**,
**Copy PowerShell** and expandable **Details** for the full commands and
endpoint URL. Copy the command for your client machine and run it in a terminal.

Send the task from the Web conversation. External Call sessions inject
contextual guidance distinguishing the host workspace machine (`exec_command`
and other standard tools, `<environment_context>`, `AGENTS.md`, skills) from the
connected client machine (`client_exec_command`). The terminal prints each
command and its output, and returns the output and exit status to the
conversation. The Bash and PowerShell commands are client examples over the
session's `b/<code>` HTTP endpoint; custom scripts or executables (such as Python
or `cmd`) can pull commands with `GET` and return results with `POST` or `GET`.

Each new session gets its own connection code. Closing its tab invalidates that
code, releases pending requests and stops the terminal loop. After a server
restart, create a new session to reconnect a terminal. Previous conversations
retain their recorded history.

## Storage

Paths in `workspaces.json` resolve from the configuration directory.
`state_path` is a unique filename prefix: the example saves sessions in
`demo.pycodex-ws.json`, file views in `demo.pycodex-views.json`, and Canvas in
`demo.html`. Suffixes are appended to the complete prefix, including any dots.
When creating a workspace from the browser without specifying a state prefix,
it defaults to `~/.pycodex/workspaces/pcws-<id>`.

Set `enable_board` to `false` to disable Canvas while retaining conversations
and file views. Session directories and history survive server restarts;
changing a session's directory does not move Canvas or workspace state files.
Configuration and restoration details are in the [runtime guide](../../docs/RUNTIME.md).

## Feishu

Install the optional SDK in the workspace's Python environment, then authorize:

```bash
python3 -m pip install lark-oapi
python3 -m pycodex_ws.feishu_oauth
```

Authorization reads app credentials from `~/.codex/.env` and stores the refresh
token in `~/.codex/.feishu_refresh_token`. In a workspace session, use
`/link <feishu-email|open_id|chat_id>` to connect a card and `/unlink` to disconnect.
Other workspace features work without the SDK.

The adapter separates card rendering, refresh-token storage and SDK connections.
`PycodexCard` and `PycodexRuntimeLink` keep their existing imports and interfaces;
see [connection lifecycle](../../docs/RUNTIME.md#feishu-connection-lifecycle)
and [event presentation](../../docs/RUNTIME.md#observation).

## Development

From the repository root:

```bash
uv sync --dev
uv run pycodex-ws --help
uv run --dev pytest packages/pycodex-ws/tests
uv build packages/pycodex-ws
```

Python integrations construct a runtime through `AgentsManager.create_root_runtime()`
and call `pycodex_ws.register_feishu_commands(runtime)` to include `/link` and
`/unlink`. The context indicator shows tokens against the auto-compaction limit;
its expandable Agent tree shows each task's status and latest assistant text.
See [runtime contracts](../../docs/RUNTIME.md) and
[test documentation](../../tests/TESTS.md).
