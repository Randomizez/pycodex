# 0.8.0 release notes

This release adds **GPT-6.3-Astra** support with persistent reasoning mode,
end-to-end **audio input** across Runtime, Responses compatibility, and
Workspace APIs, and brings **`pyagy`** up to wire parity with Antigravity CLI
**`agy 1.5.30`**. It also rolls up the multi-device router, `pyagy`, and
workspace enhancements shipped across `0.7.1`–`0.7.13`.

## GPT-6.3-Astra and persistent reasoning mode

- **Model catalog & reasoning levels.** Set `model = "gpt-6.3-astra"` (or
  `model_slug = "gpt-6.3-astra"` when the deployment name differs) to use the
  upstream base prompt, Responses Lite, Code Mode, and text/image/audio inputs
  (272,000 default context window, 258,400 effective window, 872,000 catalog
  maximum). Seven reasoning levels are supported: `low` (default), `medium`,
  `high`, `xhigh`, `max`, `ultra` (enables proactive delegation and sends
  `xhigh`), and `persistent` (sends `disabled` and injects the continuous-work
  instructions).
  [Model settings](https://github.com/Randomizez/pycodex/blob/v0.8.0/docs/CONTEXT.md#gpt-63-astra)
- **Append-only deadlines and UTC time reminders.** A root agent's `persistent`
  turn receives a 24-hour budget that renews for another 24 hours on the next
  sampling pass after 12 hours have elapsed. Initial deadlines, renewals, new
  turn deadlines, and UTC time reminders (injected before the first sample in a
  fresh context window and at most once per second thereafter) are appended at
  the tail of history so prior request prefixes remain cacheable. Full forks
  see the parent turn's recorded deadline; sub-agents do not add separate
  budgets.

## Audio inputs in Runtime, Responses compat, and Workspace APIs

- **Ordered `input_text` / `input_audio` messages.**
  `AgentRuntime.submit_input`, `POST api/sessions` (initial `prompt`),
  `POST api/session/message`, and WebSocket `send` accept ordered arrays of
  `input_text` and `input_audio` content items. Supported inline formats are
  WAV, MP3, M4A, WebM, and Ogg up to 50 MiB per recording via base64 data URLs;
  native Responses also accepts an uploaded `file_id`. Content arrays are
  delivered literally, including text starting with `/`.
  [Workspace API](https://github.com/Randomizez/pycodex/blob/v0.8.0/packages/pycodex-ws/workspace_server/WORKSPACE_API.md)
- **Tool audio budgeting and Chat Completions transcoding.** Tool-returned
  audio counts against the tool output budget at `ceil(10 tokens/sec)` and
  falls back to a text notice when the budget is exceeded. In
  `responses_server`, Chat Completions compatibility forwards WAV and MP3 bytes
  directly, transcodes M4A, WebM, and Ogg to MP3 via `imageio-ffmpeg` (now a
  core dependency of `python-codex`), preserves text/audio order in user
  messages, and places tool audio in a follow-up `user` message.
  [Responses Server](https://github.com/Randomizez/pycodex/blob/v0.8.0/docs/responses_server/README.md)

## `pyagy` alignment with Antigravity CLI `agy 1.5.30`

- **Wire protocol, prompts, and 15 main-session tools.** Updated client
  fingerprint (`google-genai-sdk/1.82.0`), main and sub-agent
  `systemInstruction` assembly (including `<cli_overrides>` and exact section
  order for `self`, `research`, `image-generator`, and custom sub-agents), and
  all 15 main-session tool schemas—adding `update_steps` plus the sub-agent
  `generate_image` placeholder declaration.
  [pyagy alignment](https://github.com/Randomizez/pycodex/blob/v0.8.0/packages/pyagy/ALIGNMENT.md)
- **Tool execution, search, and compaction parity.**
  - `search_web` targets `/v1beta/models/gemini-3.1-flash-lite:generateContent`
    with Google Search grounding and automatic fallback to the active session
    model or plain generation when unsupported by a proxy.
  - `read_file` aligns `ByteOffset` and line/byte truncation headers;
    `edit_file` aligns single-edit and atomic multi-edit `Edits` behavior;
    `run_command`, `manage_task`, `manage_subagents`, and `schedule` match
    `agy 1.5.30` output formatting and lifecycle behavior.
  - Gemini auto-compaction thresholds unify at `512000` (with `K`/`M` and
    percentage support in `AGY_CLI_AUTO_COMPACT_OVERRIDE`), compaction output
    caps align per model (`32768` vs `16384`), and `<CONTEXT_SUMMARY>` now
    includes `# Running Background Tasks` and `"running"` flags on sub-agents.
  - Sub-agent model tiers update to `flash_lite -> gemini-3.1-flash-lite`,
    `flash -> gemini-3.8-flash-medium`, and `pro -> gemini-4-argon-high`.
  - Skill and rule discovery aligns `.git`/`.jj` repository roots, global
    `~/.gemini` precedence, `always_on` rule sorting, and `-r` / `--resume` CLI
    flags.

## Also included since 0.7.0 (`0.7.1`–`0.7.13`)

- **`pyagy` package & multi-harness support.** Published `pyagy` alongside
  `python-codex` and `pycodex-ws`, with Claude Opus/Sonnet 5.5 alignment,
  Windows shell/process support, persistent background schedules and idle
  wake-ups, 10 KiB middle truncation, and streamed reasoning previews in Web
  and Feishu.
- **Router security and peer relay.** Added device verification, isolated
  password-protected router management (`POST /manage/login`), pinned
  self-signed TLS and verified HTTPS for remote Agent APIs, peer profiles and
  outbound HTTP proxy relay, direct peer tunnel shortcuts, router audit logging
  (`router-audit.jsonl`), and graceful in-process workspace reload.
- **Workspace & provider improvements.** Moved default workspace state to
  `~/.pycodex/workspaces`, added `step-5` default model metadata, gzip-compressed
  Gemini requests with automatic fallback, strict Workspace session payload
  validation, local image and SVG previews, raw Markdown copy, and scrollable
  wide tables.

## Upgrade

Run this command in each router and workspace Python environment (Python 3.7+),
then restart the corresponding processes. It also installs the matching
`python-codex==0.8.0` and `pyagy==0.8.0` packages.

```sh
python3 -m pip install --upgrade pycodex-ws==0.8.0
```

For a standalone `pyagy` installation (Python 3.7+):

```sh
python3 -m pip install --upgrade pyagy==0.8.0
```

For a core-only installation on Python 3.6.2+:

```sh
python3 -m pip install --upgrade python-codex==0.8.0
```

Note: `python-codex==0.8.0` adds `imageio-ffmpeg` as a dependency for audio
transcoding.
