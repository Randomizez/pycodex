# pyagy 对齐说明

本文档记录 `pyagy` 与官方 Antigravity CLI（**`agy 1.5.30`**，客户端指纹 `google-genai-sdk/1.82.0 gl-go/go1.28-20261207-RC00 cl/1038649476 +747bcf6f41 X:fieldtrack,boringcrypto,nogolistexportnewformat,noruntimecgopurego`）的对齐现状。

对照基准通过同一个本地 HTTP Capture Server 抓取双端真实发出的 Gemini `streamGenerateContent` / `generateContent` 请求、工具往返与多轮会话轨迹核验（最新 `agy 1.5.30` 抓包核验日期：`2026-12-12`）。下文先列出当前**未对齐或仅形式对齐**的部分，再列出**已对齐**的部分。

---

## 一、未对齐与仅形式对齐部分

### 1.1 纯形式对齐的禁用/占位工具（主会话 3 个 + 子 Agent 1 个）

以下工具完整保留了官方名称、描述与 `parametersJsonSchema`（主会话与 `self` 子 Agent 看到的 15 个工具声明、`image-generator` 与自定义子 Agent 看到的 `generate_image` 声明均与官方完全一致），但本地仅注册为禁用/占位类，调用时直接返回错误：

| 工具名 | 实现位置 | 调用返回与说明 |
| --- | --- | --- |
| `ask_question` | `pyagy/tools/interaction_tools.py` (`AskQuestionPlaceholderTool`) | 固定返回 `Encountered error in tool execution: ask_question is disabled`；保留工具声明但不触发交互提问或弹窗。 |
| `run_workflow` | `pyagy/tools/interaction_tools.py` (`RunWorkflowPlaceholderTool`) | 固定返回 `Encountered error in tool execution: tool is not enabled in pyagy CLI mode`；未实现 Python 工作流脚本宿主与多智能体编排原语。 |
| `swarm` | `pyagy/tools/interaction_tools.py` (`SwarmPlaceholderTool`) | 固定返回 `Encountered error in tool execution: tool is not enabled in pyagy CLI mode`；未实现共享消息板、成员名册及集群协作生命周期。 |
| `generate_image` | `pyagy/tools/interaction_tools.py` (`GenerateImagePlaceholderTool`) | 仅挂载于 `image-generator` 与自定义子 Agent（与官方一致不出现在主会话 15 个声明中），调用时返回 `Encountered error in tool execution: tool is not enabled in pyagy CLI mode`。 |

### 1.2 已实现工具中的局部形式对齐与行为差异（5 项）

主会话其余 12 个已实现工具已对齐主体执行逻辑与返回格式，但以下参数或子能力目前仅在 Schema / 提示词层面对齐，运行时存在简化或忽略：

1. **`edit_file` 的 `ArtifactMetadata` 与 `update_steps` 的终端/Web 专属清单渲染**
   - `edit_file` 的 Schema 包含 `ArtifactMetadata`（`Summary`、`UserFacing`、`RequestFeedback`），但 `EditFileTool` 未读取该参数，传入时会被静默忽略（`write_file` 则会将其写入 `.system_generated/artifacts/<name>.metadata.json`）。
   - `update_steps` 已完整校验参数（非空、最多 12 步、5 种状态枚举）、在 `AgyToolRegistry.steps` 记录最新步骤列表并返回 `"OK"`，但 CLI 与 `pycodex-ws` 前端目前未单独渲染悬浮步骤面板。
2. **`read_file` 的二进制多模态支持范围**
   - 工具描述声明可读取 `text, image, pdf, video, or audio file`。
   - 本地 `ReadFileTool` 支持 PNG、JPEG、GIF、WebP 图片及 WAV、MP3、M4A、Ogg、WebM 录音，按工具结果发送媒体。工具音频沿用 core 时长和输出预算校验，压缩格式的时长检测仍需 FFmpeg。尚未实现 PDF 和视频的专用读取。
3. **`define_subagent` 的 `EnableMCPTools` 参数**
   - `EnableMCPTools` 仅保存在 `SubagentBlueprint` 中，`_resolve_subagent_prompt_and_tools` 组装子 Agent 工具集时未读取该字段（`pyagy` 当前未接入 MCP Server 工具）。
4. **`search_web` 的无 Grounding / 单模型网关降级行为**
   - `SearchWebTool` 对齐官方默认向 `/v1beta/models/gemini-3.1-flash-lite:generateContent` 发送带 `search engine bot` `systemInstruction`、`query [site:domain]` 与 `tools: [{"googleSearch": {}}]` 的请求，并兼容解析单次 JSON 与 SSE 响应。
   - 若下游代理未路由 `gemini-3.1-flash-lite`（返回 HTTP `404`），自动回退至当前会话模型；若下游返回 HTTP `400` 或 `501`（不支持 Google Search Grounding），回退为不带 `googleSearch` 的普通生成请求。
5. **`research` 子 Agent 沙箱与 CLI 权限/模式开关**
   - 遵循仓库整体不做 OS 沙箱强制和命令审批拦截的约定：`research` 子 Agent 的“无网络只读沙箱”仅由系统提示词与只读工具集约束，其 `run_command` 仍在宿主 `bash` 中直接执行。
   - CLI 参数 `--mode`（`accept-edits` / `auto` / `plan`）与 `--dangerously-skip-permissions` 仅做命令行兼容解析，不触发独立的权限审批弹窗或 Plan 状态切换。

### 1.3 旁路请求、HTTP 传输层与本地持久化差异

1. **省略官方 `SAFETY_RATER` 旁路请求与本地 Conversation Management HTTP Server**
   - 官方 `agy` 在执行 `run_command` 前会发送一条无 `tools` 的安全评估旁路请求，并在后台启动本地 HTTP+JSON 会话管理服务（配合内置 `conversations` 技能）；`pyagy` 不发送安全评估旁路请求，也不单独启动 `agy` 本地会话管理端口。
2. **JSON 原始字节转义、上行 `gzip` 压缩与 HTTP 连接头**
   - 双端请求体解压并解析后的 JSON 结构、键顺序与字段值完全一致；但官方基于 Go `encoding/json.Encoder`，会将 `<`、`>`、`&` 转义为 `\u003c`、`\u003e`、`\u0026` 并在请求体末尾追加 `\n`，且默认明文发送请求体、复用 HTTP/1.1 长连接（注：`manage_task(Action="list")` 返回字符串内的内嵌 JSON 已在 `pyagy` 中同步转义 `\u003c`/`\u003e`/`\u0026` 以保持 `functionResponse` 文本 0 diff）。
   - `pyagy` 使用 Python `json.dumps(..., ensure_ascii=False, separators=(",", ":"))` 直接输出原字符且无末尾换行，并默认附带 `Content-Encoding: gzip` 压缩上行请求体（下游若返回 `415` 或 JSON 解码 `400` 则自动回退为明文重发并缓存，也可设 `PYCODEX_DISABLE_REQUEST_GZIP=1` 禁用）；底层 `urllib.request` 会附带 `Connection: close`。
3. **本地会话存储格式与 `transcript.jsonl` 详略度**
   - 官方使用内部 protobuf 会话文件，并在 `transcript.jsonl` / `transcript_full.jsonl` 的 `PLANNER_RESPONSE` 步骤中写入完整 `thinking`、`content` 与 `tool_calls` 字段。
   - `pyagy` 使用 `.system_generated/pyagy_session.json` 保存完整历史与恢复元数据（含 `anchor_tokens` 与对应的 `anchor_history_len` 锚定边界）；运行时实时追加的 `PLANNER_RESPONSE` 步骤目前仅记录 `step_index`、`created_at` 与 `model`。

### 1.4 `pycodex-ws` Web 模式下的显式上下文扩展

在 `pycodex-ws` 配置 `harness = "pyagy"` 后，Web 会话支持以下扩展。前两项按 `ContextConfig` 注入，纯 `pyagy` CLI 模式默认关闭。

1. **`contents[0]` 前置工作区上下文消息**：注入 `<environment_context>` 及（当 `enable_board=True` 时）实时 Canvas 画布路径说明，首条真实 `<USER_REQUEST>` 顺移至 `contents[1]`。
2. **合并 Codex 技能目录**：当 `include_skills_instructions=True` 且提供 `codex_home` 时，`systemInstruction` 的 `<skills>` 会合并挂载 `~/.codex/skills` 下的技能条目。
3. **多模态指令**支持按顺序提交文字、图片与音频，Gemini 4 直接接收 `inlineData`。这是本地输入扩展，未对照官方 CLI 的附件交互。

---

## 二、已对齐部分

在纯 CLI 默认模式下，将官方 `agy 1.5.30` 与 `pyagy` 同时指向同一个本地 Capture Server，多轮主 Agent、子 Agent 及 `search_web` 请求解析后的 JSON 负载及关键协议头已实现逐字段一致（由 `packages/pyagy/tests/test_wire_parity.py` 12 组端到端抓包回归覆盖）。

### 2.1 Gemini Wire 请求结构与客户端指纹

- **端点路径**：对话请求发送 `POST /v1beta/models/{api_model}:streamGenerateContent?alt=sse`；`search_web` 发送 `POST /v1beta/models/gemini-3.1-flash-lite:generateContent`。
- **请求头与传输压缩**：固定发送 `Content-Type: application/json`、`Accept-Encoding: gzip`、`x-goog-api-key`，默认启用 `Content-Encoding: gzip` 上行压缩（带不支持网关注册回退）及响应流 `gzip` 解压，并将 `User-agent` 与 `x-goog-api-client` 锁定为 `agy 1.5.30` 的 `google-genai-sdk/1.82.0 ...` 指纹（自动忽略 provider 配置中旧版本的同名 header 覆盖）。
- **顶层字段顺序**：固定按 `['contents', 'generationConfig', 'systemInstruction', 'tools']` 顺序序列化（显式指定 `tool_choice` 时追加 `toolConfig`）。

### 2.2 模型目录与 `generationConfig` 映射

- **官方 Gemini 与 Claude 模型**：完整对齐 25 个 `OFFICIAL_MODELS` 及 6 个 `OFFICIAL_CLAUDE_MODELS`（`claude-opus-5-5-{high,medium,low}`、`claude-sonnet-5-5-{high,medium,low}` 及别名）的 slug、人类可读显示名及底层 `api_model` 映射，支持 `model:route` 路由后缀原样透传。
- **推理配置与压缩参数分档**：
  - Gemini 4（Neon / Carbon / Hydrogen / Argon）与 Gemini 3.8 / 3.7 / 3.6 Flash：`maxOutputTokens: 65536`，`auto_compact_threshold: 512000`（1M 窗口的 50%），`thinkingConfig: {"includeThoughts": true, "thinkingLevel": "LOW|MEDIUM|HIGH|XHIGH"}`（仅 `neon` 与 `hydrogen` 保留 `XHIGH`，其余自动收敛至 `HIGH`）；压缩请求 `maxOutputTokens` 在 Neon / Carbon 下为 `32768`，在 Hydrogen / Argon / 3.8 / 3.7 / 3.6 Flash 下为 `16384`。
  - Claude Opus 5.5 / Claude Sonnet 5.5（基于 `agy 1.5.21` Consumer OAuth 抓包核验，验证日期：`2026-12-02`）：`api_model` 展开为 `claude-{opus|sonnet}-5-5-{low|medium|high}`，`maxOutputTokens: 128000`，`auto_compact_threshold: 500000`，`compaction_max_output_tokens: 32768`，`thinkingConfig: {"includeThoughts": true, "thinkingLevel": "LOW|MEDIUM|HIGH"}`。
  - `gemini-3.1-pro-high` / `gemini-3.1-pro-low`：映射至 `gemini-3.1-pro-preview`，`maxOutputTokens: 65535`，`auto_compact_threshold: 512000`，`compaction_max_output_tokens: 16384`，`thinkingConfig` 使用 `thinkingBudget`（`low -> 1024`，`high -> -1`）。
  - 子 Agent 模型分档：`inherit` 继承父模型与显式 effort，`flash_lite -> gemini-3.1-flash-lite`（`thinkingBudget: -1`），`flash -> gemini-3.8-flash-medium`，`pro -> gemini-4-argon-high`；`image-generator` 始终固定为 `gemini-3.8-flash-medium`。

### 2.3 `systemInstruction`、技能与规则发现

- **主会话指令装配**：`systemInstruction` 外层固定 `role: "user"`，正文严格按 `agy 1.5.30` 静态前缀（`<identity>`、`<artifacts>`、`<conversation_transcript>`、`<guidelines>`、`<communication_style>`、`<slash_commands>`、`<messaging>`、`<subagents>`）+ `<skills>` +（可选）`<user_rules>` + `<cli_overrides>` + `<user_information>` 拼接。
- **子 Agent 指令装配**：严格对齐 `self`（继承完整主会话指令并追加 `<subagent_reminder>`）、`research`（`<Identity>` + `<user_information>` + 非内置 `<skills>` + `<subagent_reminder>` + `<messaging>` + `<artifacts>` + `<user_rules>`）、`image-generator`（Nano Banana `<Instructions>` + `<user_information>` + `<messaging>` + `<artifacts>` + `<subagent_reminder>`）以及自定义子 Agent（`<Agent System Instructions>` + `<user_information>` + 非内置 `<skills>` + `<user_rules>` + `<messaging>` + `<artifacts>` + `<guidelines>` + `<communication_style>` + 可选 `<subagents>` + `<subagent_reminder>`）。
- **技能与规则发现**：默认挂载 6 个内置技能（`agy-customizations`、`antigravity-guide`、`conversations`、`run-workflow`、`swarm_monitor`、`swarm_pane`），并严格按官方高到低优先级扫描：`~/.gemini/skills` > 各排序后工作区沿 `.git` 或 `.jj` 仓库根到工作区目录祖先链下的 `.agent` > `.agents` > `_agent` > `_agents` `skills/*/SKILL.md` > `~/.gemini/config/skills` > `~/.agents/skills` > `builtin/skills`（兼容 CRLF 与无尾换行 frontmatter，`SKILL.md` 省略 `name` 字段时自动取父目录名，高优先级 `disable-model-invocation: true` 技能正确遮蔽同名低优先级与内置技能）；规则优先输出全局 `~/.gemini/{AGENTS,GEMINI}.md` 与 `~/.gemini/config/{AGENTS,GEMINI}.md`（`<RULE[user_global]>`），随后将工作区祖先链 `AGENTS.md`/`GEMINI.md`、`{.agent,.agents,_agent,_agents}/rules/*.md` 与 `~/.gemini/config/rules/*.md`（`trigger: always_on`，保留正文原始行尾）统一按路径深度与字典序排序输出。

### 2.4 多轮历史、Thought 签名与工具往返格式

- **用户消息锚定包装**：自动包裹 `<USER_REQUEST>` 与本地时区秒级时间戳 `<ADDITIONAL_METADATA>`；首轮或模型显示名发生变更时附加 `<USER_SETTINGS_CHANGE>`。
- **流式思考与签名还原**：精确还原流式 `thought` 与 `thoughtSignature` 拼接/升降级及 `skip_thought_signature_validator` 填充；`functionCall` 固定键序 `['args', 'id', 'name']` 并对 `args` 递归按键名排序。
- **`functionResponse` 与同步工具无时间戳头**：对齐 `agy 1.5.30` 移除所有同步工具输出开头的 `Created At` / `Completed At` 时间戳；Gemini 模型下工具返回外层 `role: "model"`，Claude 模型下外层 `role: "user"`；工具执行期间到达的后台任务 / 子 Agent `<SYSTEM_MESSAGE>` 自动以 `\n\n` 追加到紧邻的最后一个 `functionResponse` 文本末尾。

### 2.5 15 个工具声明与核心工具行为

- **工具声明表**：主会话全部 15 个工具（含新增第 4 项 `update_steps`、`run_command.NotificationTimeoutSeconds`、`edit_file.Edits`）的排列顺序、描述文本及 `parametersJsonSchema` 与官方 `agy 1.5.30` 完全一致。
- **文件读写与多处原子编辑**：`read_file`、`write_file`、`edit_file`（同时支持单处 `Target`/`Replacement` 与多处 `Edits` 列表原子替换、全量缺失与重叠行号批量报错且零半截落盘）、`update_steps`（步骤清单校验与记录）。
- **命令执行、超时提醒与定时任务**：`run_command`（转后台时若已有缓冲输出自动内联 `Log output:`，支持 `NotificationTimeoutSeconds` 超时仍在运行自动推送 `<SYSTEM_MESSAGE>`，后台完成 `<SYSTEM_MESSAGE>` 包含精确 `Duration: <ms|s>` 耗时并纳入 10 KiB 中间截断与步骤文件落盘）、`manage_task`（`list` 转义 `<`/`>`/`&`、`kill` 对已结束任务返回无操作提示而非报错、`status`、`send_input`）、`schedule`（持久化与跨重启恢复）。
- **检索与子 Agent 通信**：`search_web`（对齐 `[1] [Title](URI)` 编号引用与重定向说明）、`define_subagent`、`invoke_subagent`（双空格 `":  "` protojson 输出、`inherit`/`branch`/`share` 工作区隔离）、`send_message`、`manage_subagents`。

### 2.6 上下文压缩、会话恢复与 CLI 模式

- **自动与手动压缩**：支持 `AGY_CLI_AUTO_COMPACT_OVERRIDE` 整数、`K`/`M` 简写（如 `800K`、`0.5M`）或 `1%..100%` 百分比覆盖；`<CONTEXT_SUMMARY>` 完整对齐 `# Running Background Tasks` 活动任务块与 `# Subagents` 的 `"running":  true|false` 状态字段。
- **会话恢复与 CLI 参数**：支持 `-c` / `--continue` 以及 `-r` / `--resume` / `--conversation` 按 ID 恢复（目标会话不存在时非零退出并报错 `conversation "<id>" not found`），支持 `-p` 打印模式、交互式 REPL、`models` / `agents` 子命令及 `stream-json` 输入输出。
