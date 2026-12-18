# Responses Server

这部分文档只描述独立的 incomming / outcomming HTTP server。

它和现有 `pycodex/` runtime 保持隔离，目标是为 vLLM 的
`/v1/chat/completions` 提供面向 Codex 的本地 `/v1/responses` 适配。
也通过边界适配接入 Claude Messages 和 Gemini API。
OpenAI 模型直接通过原生 Responses 运行和验证；OpenAI 的
Chat 接口限制不属于本服务的适配目标，vLLM 参数映射按其后端契约维护。

请求中的 `model` 必须透传到下游；不能读取 `/models` 的第一个 ID
并覆盖调用方选择。Provider 差异只在真正发送下游请求及读取 SSE 的边界适配，
`StreamRouter` 内始终保留 canonical payload，避免污染 tool hydration
和 mock `web_search` follow-up。

Responses 的 developer 消息在 canonical 请求中保留角色与顺序，包括工具结果后的
动态 context 阈值提醒。默认、vLLM 和 Step 的 Chat Completions 边界在原位置将其
转换为 system。Claude Messages 和 Gemini 只将连续开头的 system/developer 指令
放入顶层 system / systemInstruction；对话开始后的指令在原位置转换为带
`<system-reminder>` 标记的 user 消息，保留文本及媒体内容。两种 API 没有对话内
developer 角色，这个边界转换保留顺序，但不等同于原生 developer 的指令优先级。
compat 启动统一关闭 Responses lite，向本服务发送普通 Responses 请求。

Compact 沿用普通采样的工具声明、tool choice 和前部指令，由摘要提示引导模型。
边界仍按各 API 的原生工具选择格式转换；显式传入 `none` 时，Chat 透传该值，
Messages 转换为 `{"type":"none"}`，Gemini 使用 function calling 的 `NONE` 模式。

当前 HTTP backend 直接使用 Starlette 与 Uvicorn，不依赖 FastAPI、
Pydantic 或 `pydantic-core`。独立测试里的 fake outcomming chat backend
也使用 Starlette。Python 3.6 使用 Starlette 0.19.x。
路由显式返回 JSON 或 SSE，保留原有请求校验和错误状态；
不再提供 FastAPI 自动生成的 `/docs`、`/redoc` 和 `/openapi.json`。

compat runtime 的下游 chat-completions / messages 流读取 timeout 默认是
`300` 秒，与 pycodex Responses client 的 `300_000 ms` SSE idle timeout
对齐。

下游 `reasoning` / `reasoning_content` 分片会立即转成
`response.reasoning_text.delta`，同一分片的两个别名内容相同时只转发一次。
`/v1/messages` 的 `thinking` 分片经边界适配后也走这条路径。因此，只要
reasoning 分片持续到达且相邻间隔没有超过读空闲阈值，正文前的思考总时长
可以超过该阈值；真正没有数据的连接仍按原有 timeout 失败。客户端只把
最终 `response.output_item.done` 中的 reasoning 写入历史，增量不会显示为
assistant 正文。

工具参数分片、usage、原生 ping 和 SSE 心跳也会通过 SSE 注释向客户端报告连接活动，
避免适配层暂存工具参数时触发客户端读空闲超时。只有下游实际收到数据才转发保活，
没有数据的连接仍会超时；参数校验完成前不会发布工具调用。

所有 Chat Completions 后端都通过请求体顶层的 `reasoning_effort` 接收 Responses
的 `reasoning.effort`。兼容层原样传递档位，省略档位时也省略该字段。
可用档位取决于下游模型和服务版本。例如，vLLM 0.19.0 的顶层字段接受
`none`、`low`、`medium` 和 `high`。[vLLM 0.19.0 请求定义](https://github.com/vllm-project/vllm/blob/v0.19.0/vllm/entrypoints/openai/chat_completion/protocol.py#L182)

Messages 的输入用量包含普通输入、缓存写入和缓存读取 token，缓存读取量同时
映射到 `input_tokens_details.cached_tokens`，并保留原生缓存字段。输入与输出
用量分片到达时，累计两者生成 `total_tokens`；下游显式提供的总量优先。
缓存 token 仍占用上下文空间，计入 Agent 的压缩阈值。

## 目录边界

- incomming server 实现在 `responses_server/`
- 这一组测试放在 `tests/responses_server/`
- 这一组文档放在 `docs/responses_server/`

## 当前范围

当前 server 只覆盖最小闭环：

- incomming `POST /v1/responses`
- incomming `GET /v1/models`
- outcomming `POST /v1/chat/completions`
- outcomming `POST /v1/messages`（通过边界适配复用同一套 canonical chat request / stream routing）
- outcomming `POST /v1beta/models/{model}:streamGenerateContent?alt=sse`
- 流式 assistant 文本
- chat-completions `reasoning` / `reasoning_content` -> Responses reasoning 增量和最终 `reasoning` item 适配
- vLLM 历史 `reasoning` item -> assistant message `reasoning` 字段回放
- vLLM streaming `usage` -> final `response.completed.response.usage`
- 当环境变量 `PYCODEX_DUMP` 存在时，为每条 outcomming 请求附加 `return_token_ids = true`，并把实际下发的 request body、下游 usage/cache、`prompt_token_ids` / `token_ids` 以 JSONL 追加到 `{PYCODEX_DUMP}/dump.jsonl`
- 下游请求在等待响应头或读流时失败，会返回 `response.failed`，错误直接包含耗时、timeout、失败阶段、响应头/首个 chunk 的时间和 chunk 数量
- 普通 function tools
- namespace 内的 function / custom tools，包含工具选择、调用返回及历史回放
- 普通 function-call 参数拼接完成后校验 JSON；解析失败返回 `response.failed(type=server_error)`，由客户端按现有策略重试
- custom tools 的 function-wrapper 兼容适配
- mock `web_search` 接口对齐（返回空结果）
- function / custom tool follow-up history 重建
- 原生 `agent_message` 明文输入转换成 user 消息，保留发送者与接收者标签
- 结构化 `input_image` content items：canonical 消息保留工具文本和图片的归属；Chat/Messages 边界将图片放到连续工具结果之后的独立 `user` 消息，Gemini 边界将图片放入所属 `functionResponse.parts`。user message 里的图片按各后端原生格式转换。
- Chat Completions 兼容层接受用户与工具的内联 `input_audio`。WAV 和 MP3 的音频字节直接传给下游，
  M4A、WebM、Ogg 通过 `imageio-ffmpeg` 转成 MP3。用户消息保留文字和音频顺序，
  工具音频放在连续工具结果之后的 `user` 消息里。只有原生 Responses 能解析上传得到的音频 `file_id`。

## 统一配置入口

CLI、Workspace 与 `build_model(provider_config)` 统一读取 profile/provider
中的 `compat_api`，profile 顶层优先：`none`（默认，原生 Responses）、
`chat_completions`（如 Step）、`messages`（Claude）、`gemini`。
profile 显式 `none` 可覆盖 provider 的转发设置。旧 `use_chat_completion`
仍兼容，`true/false` 分别对应 `chat_completions/none`，顶层优先于 provider，
同一层以 `compat_api` 为准。`use_messages`、`use_gemini` 配置和旧 CLI 开关已移除。

命令行只保留 `--vllm-endpoint` 的模型发现与 Chat Completions 快捷入口，
它不能与 `compat_api = "messages"/"gemini"` 同时使用。
直接提供 `managed_responses_base_url` 时不能再配置 compat 或 vLLM。
独立服务仍通过 `CompatServerConfig(outcomming_api=...)` 指定下游原生 API。

## Gemini API

在 profile 顶层设置 `compat_api = "gemini"`。
例如基础配置旁的 `gemini.config.toml`：

```toml
model = "gemini-3.1-pro-preview"
model_provider = "gemini"
compat_api = "gemini"

[model_providers.gemini]
base_url = "https://generativelanguage.googleapis.com/v1beta"
env_key = "GEMINI_API_KEY"
```

运行 `pycodex --profile gemini`，或在 Web 中选择该 profile，自动启用转发。
同样支持内嵌 `[profiles.gemini]`。独立服务可创建
`CompatServerConfig(outcomming_api="gemini", ...)`。
`base_url` 是 Gemini API 根地址（包含版本路径），请求直接追加
`/models/{model}:streamGenerateContent?alt=sse`；自定义部署的路径前缀原样保留。
仅提供 origin 时，Gemini 默认补 `/v1beta`。认证使用 `x-goog-api-key`。
生成请求默认以 `Content-Encoding: gzip` 压缩上行 JSON 请求体并声明 `Accept-Encoding: gzip`
流式解压响应（可通过 `PYCODEX_DISABLE_REQUEST_GZIP=1` 关闭上行压缩）；若下游网关拒绝压缩请求体
（返回 HTTP `415` 或因未解压导致的 JSON 解码 `400`），会自动降级为未压缩重发并按 `base_url` 缓存。
模型目录请求同一根地址下的 `/models`，逐页将 Gemini 的 `models[].name`
转换为 Responses 模型列表；生成请求仍使用调用方指定的 model。
不自动探测或回退到其他 API。

前缀 system/developer 指令转换成 `systemInstruction`，对话内指令按上面的
位置保留规则转换；工具 schema 使用
`parametersJsonSchema`，namespace/custom 和 tool_choice 复用现有映射。
user/tool output 图片使用 `inlineData`；base64 data URL 拆成 MIME 与数据。
HTTP 图片 URL 需先由调用方读取并转成 data URL，适配器明确拒绝直接传入 URL。
文本工具结果使用 `functionResponse.response.output`。
并行工具结果合在一个 user content 中，tool output 图片保留所属调用，
使用 `functionResponse.parts[].inlineData`；user 图片使用 `contents[].parts[].inlineData`。
用户和工具的 `input_audio` 同样按所属消息转换为 `inlineData`。Gemini 路径校验
`audio_url` 数据后直接发送 WAV、MP3、M4A、Ogg 和 WebM 的原始字节，MIME 类型依次为
`audio/wav`、`audio/mpeg`、`audio/mp4`、`audio/ogg` 和 `audio/webm`，无需 FFmpeg 转码。
录音必须内联，传入 `file_id` 或无效数据 URL 时返回 HTTP 400。
上游 `ToolResult.is_error` 不进入 Responses 输入，本服务继续将错误作为工具输出文本，
不从文本猜测错误状态。
Gemini 的 `thought` 文本流映射为 `response.reasoning_text.delta`，完成条目保存在 `reasoning_text` 中。
默认请求 `includeThoughts`，`none/minimal` effort 映射为 `minimal`，
`low/medium/high` 原样，`xhigh/max` 映射为 `high`。支持多工具返回；
Gemini 原生 API 没有与 `parallel_tool_calls=false` 对应的开关，执行并发仍由
本地工具调度决定。custom grammar 通过描述和 input wrapper 传递，不是原生约束采样。

有工具的请求默认开启 `toolConfig.functionCallingConfig.streamFunctionCallArguments`。
适配器按 `partialArgs.jsonPath` 合并字符串分片和标量，识别 `{}` / `[]`
容器标记，支持嵌套对象、数组及空容器；
`willContinue` 省略时按 false 处理，空 `functionCall` 可结束当前调用。
每个收到的参数分片沿用 SSE 注释保活，完整调用及参数结束后才发布工具；
未完成调用、未结束的字符串或非法路径会明确报错。仍支持一次性返回完整 `args`。

Gemini 原生输出 parts（包括空文本上的 `thoughtSignature`）在成功读完流后，
统一放入一个 reasoning item 的 `provider_data`；流式调用合并为完整的
`functionCall.args`，保留调用签名，下一轮不回放参数分片。复用 core 已有的 reasoning
item 原样保存契约，不扩展 AssistantMessage、ToolCall 或历史解析器。该状态
随 rollout、恢复、fork 和保留原条目的 compact checkpoint 保存；adapter
在下一轮还原 model parts，并过滤已从历史删除的工具调用，以及不带
`thoughtSignature` 的空文本 part。Gemini 流可能以这种空 part 结束，但回放它
可能触发 `required oneof field 'data'` 的 400；过滤在请求边界执行，旧会话
恢复同样适用，带签名的空文本仍保留。状态解释完全留在 responses_server，
不把签名混入工具参数或伪装成加密内容。
缺少 Gemini `provider_data` 调用记录的历史或合成 `functionCall`（例如
跨后端恢复历史或合成的工具委派）在请求边界附加官方免校验占位
`thoughtSignature`（`skip_thought_signature_validator` 的 base64）。

用量中输出 token 包含 `candidatesTokenCount + thoughtsTokenCount`，缓存和
思考用量分别写入 cached_tokens/reasoning_tokens。只更新真实出现的 token 字段，
不从其他元数据推算 token 数。原生错误、安全拦截、MAX_TOKENS 等非 STOP
终止和缺少 finishReason 的断流返回 `response.failed`，不伪造 completed。
当前仅支持文本/思考/函数输出；原生图片生成等其他 output parts 明确报错。
`web_search` 仍使用已有的空结果 mock。

离线回归：

```bash
env -u VIRTUAL_ENV uv run --dev pytest tests/responses_server tests/test_cli.py
```

## 当前明确不支持

这些能力当前会被显式拒绝，而不是静默降级：

- 真正的 Responses `web_search` 执行；当前只做空结果 mock
- 非流式 incomming 请求
- 含 `encrypted_content` 的 Agent 消息，返回 HTTP 501；密文适配不在目标范围内

## 流式输出事件

每个输出条目先发送 `response.output_item.added`，再发送增量，最后发送
`response.output_item.done`；同一条目的 ID 与 `output_index` 保持一致。
reasoning 和正文按下游分片的实际顺序形成条目，切换类型时先结束前一条目，
避免客户端把正文增量归到 reasoning，或报告 `without active item`。
正文还发送 `content_part.added/done` 与 `output_text.done`；
reasoning 发送 `reasoning_text.delta/done`。增量持续转发，不等待下游整轮结束。

工具参数仍先拼接、校验，再发送工具的 added、参数 delta/done 和 item done，
保留 namespace、call_id 和 custom 工具的明文 input。mock web search 的内部
follow-up 同样结束前一轮条目，再开始下一轮，避免重复发送已完成的文本。
`response.completed.output` 包含按事件顺序完成的条目及其完整内容。

reasoning-only 重试会废弃当前未完成条目，不为它发送 `done`，也不把它加入
最终 output；重试使用新的条目 ID。已显示的临时 reasoning 不代表已写入历史。
下游中断同样保留未完成状态，不伪造成功的 item done 或 response completed。

## Namespace 工具

支持上游 Codex 的 `multi_agent_v1`、`collaboration`、`functions` 等
`type: "namespace"` 工具组。发送到 chat-completions / messages 后端时，
组内工具展开为 `namespace__name`，例如
`multi_agent_v1__spawn_agent`；namespace 的描述附在每个工具的描述前。
参数 schema 保留原样，custom 工具继续使用已有的 `input` 字符串 wrapper。

下游工具调用返回时，服务恢复 Responses 的原始 `name` 和 `namespace`，
并保持 `call_id`。带 namespace 的 function/custom `tool_choice` 和历史
调用使用相同映射；历史工具已从当前 `tools` 移除时仍能回放。映射属于单次
请求，并随 mock web search 的内部 follow-up 保留，不在会话间共享。

不同 namespace 可以包含同名工具，也可以与同名的顶层工具共存。若展开后
发生歧义，例如顶层 `a__run` 与 namespace `a` 下的 `run`，服务在请求下游
之前返回 HTTP 501。namespace 只允许包含 function/custom，不支持嵌套
namespace 或组内 hosted tools；错误结构同样明确拒绝。

## MultiAgentV2 消息边界

原生 Responses 的 `agent_message` 经 compat 转成
`Agent message from <author> to <recipient>:` 开头的 user 文本；`messages`
后端再将其包装为 text blocks。该转换只处理明文，不解密消息。

compat 生成的 function-call output item 显式带
`encrypted_function_args: []`。Agent 将且仅将这个空列表视为明文参数，
因此 spawn、send-message 和 follow-up 经本地 adapter 后按明文投递。
缺字段或非空列表走加密消息分支；包含密文的输入会在发出下游请求前被拒绝。
这项支持不表示 chat/messages backend 原生实现了 AgentMessage 协议。

## Incomming / Outcomming 分层

- incomming：面向 Codex 的 Responses 子集
- outcomming：面向 backend 的 chat-completions / messages 兼容子集

当前职责拆分：

- `responses_server/app.py`：Starlette app 和 CLI 入口
- `responses_server/server.py`：HTTP app 的业务入口 `ResponseServer`；`prepare_response` 校验并翻译一次，`start_response_stream` 执行已准备的请求
- `responses_server/request_translation.py`：纯请求翻译函数和单次请求的 `ToolNameMap`；现有所有 provider 均保留 reasoning 和 stream usage
- `responses_server/transport.py`：`OutcommingTransport`，负责下游 HTTP、SSE、messages 边界适配和连接诊断
- `responses_server/stream_router.py`：`StreamRouter(transport)`，负责流编排、reasoning-only 重试和 mock tool follow-up
- `responses_server/stream_events.py`：单次响应的条目 ID、增量、完成事件及最终 output
- `responses_server/payload_processors.py`：按 `CompatServerConfig.model_provider` 选择 provider-specific payload `post_process`
- `responses_server/tools/`：provider 侧工具适配层；当前放 mock `web_search` 和 custom-tool function wrapper
- `responses_server/session_store.py`：响应元数据存储，继续保留已分配的响应和 `get_response` 检索

准备阶段不创建响应记录，也不启动下游请求；不支持的特性仍在 SSE 开始前
返回 HTTP 501。provider post-process、dump 设置和响应 ID 分配在执行阶段发生。

## 运行方式

最小启动方式：

```bash
uv run python -m responses_server \
  --outcomming-base-url http://127.0.0.1:8000/v1 \
  --model-provider vllm
```

如果下游不是 `/v1/chat/completions`，而是 Anthropic/Claude 风格的
`/v1/messages`，再额外加：

```bash
uv run python -m responses_server \
  --outcomming-base-url http://127.0.0.1:8000/v1 \
  --outcomming-api messages
```

默认会在本地启动一个 incomming Responses 服务；真正监听地址由 `--host` 和 `--port`
控制。

如果要导出下游 trajectory token id，可以在启动前设置：

```bash
export PYCODEX_DUMP=/tmp/pycodex-dump
```

server 会为每条实际转发到下游的请求附上 `return_token_ids = true`，并把
trajectory 追加到 `${PYCODEX_DUMP}/dump.jsonl`，当前记录格式是：

```json
{"request":{"model":"water18","messages":[],"stream":true,"return_token_ids":true},"usage":{"prompt_tokens":100,"completion_tokens":6,"total_tokens":106,"prompt_tokens_details":{"cached_tokens":64}},"finish_reason":"length","tokens":{"prefill":[1,2,3],"decode":[4,5,6]},"send_timestamp":2222.0}
```

`request` 是 provider post-process 之后真正发出的 JSON body；HTTP headers 和
API key 不会写入 dump。对多轮 tool-call，可以逐条比较
`request.messages` 是否是上一轮的严格前缀扩展，并读取
`usage.prompt_tokens_details.cached_tokens` 核对下游 prefix-cache 命中。
重试和 mock tool follow-up 都会各写一条独立记录。
`finish_reason` 保留实际下游终止原因（如 `stop`、`tool_calls`、`length`）；
usage-only chunk 不会覆盖它，未收到终止 chunk 时为 `null`。
长度截断不会补写 EOS，消费者必须同时校验 usage 和原始 token IDs 的完整性。
vLLM chat-completions 的 `return_token_ids=true` 流中，`prompt_token_ids`
只在首个 chunk 出现，后续 `choices[*].token_ids` 都是 decode delta。
重建 trajectory 时保留首个 prompt，再按顺序拼接所有 decode delta。

如果下游 provider 需要对 chat payload 做定制化改写，可以在
`responses_server/payload_processors.py` 里注册对应 `model_provider -> proc_fn`
映射；server 会在真正发出每一条 outcomming `/v1/chat/completions` 请求前，
对 canonical `outcomming_request` 调一次这个 hook，默认按 `vllm` 处理。
当前内置规则里，`vllm` 仍走 chat-completions compat 路径，但会额外保留
reasoning；`stepfun` 会把 `developer` role 转成 `system`。Step4 chat
template 不消费 `developer` role；使用该模板的 provider 应显式配置为
`stepfun`，否则 base instructions / AGENTS context 会被静默忽略。

如果下游 chat stream 一轮结束时只给了 `reasoning` / `reasoning_content`，
没有 assistant `content` 且没有 tool call，server 会丢弃这次累积的 partial reasoning，
不发对应的 `response.output_item.done`，并用原样 downstream request 静默重试一次。
已转发的 reasoning 增量不进入最终 history。若 retry 后仍是 reasoning-only，才发
`response.failed(type=model_output_invalid)`。这样可以避免 interrupted 或
length-stopped thinking 被持久化成 terminal reasoning-only history，并在下一轮转换成
下游 chat 后端不接受的裸 assistant message。

普通 function-call 的 `arguments` 在拼接完成后由 server 校验 JSON。解析失败时，
server 在发出本轮任何工具条目之前返回 `response.failed(type=server_error)`；
已经按流式顺序完成的 reasoning/正文条目不受工具参数校验控制。
错误只包含工具名和解析位置，不包含原始参数。`ResponsesModelClient` 通过通用
`response.failed` 处理按 `stream_max_retries` 重试当前请求，默认最多重试 5 次。
这条路径不增加 server 内部重试，也不把本次失败响应里的工具交给 Agent 执行。
合法 JSON 的内容保持原样；非 object 的参数仍由客户端按既有契约报错。
custom/freeform 工具继续使用原有适配流程，assistant 正文也继续作为文本处理。

`messages` compat 则故意不改这层 canonical request：仍然先构造 chat 风格
`outcomming_request`，只有在真正发请求和读 SSE 时，才在边界把它翻译成
messages request / event。这样 tool hydration、mock `web_search`
follow-up、provider payload post-process 仍然复用同一套主逻辑。

Messages 的 `stop_reason=refusal` 返回终止错误
`response.failed(type=invalid_prompt)`，保留上游提供的拒绝原因。
即使上游没有返回正文，客户端也会收到拒绝原因。默认重试策略会将拒绝直接返回给调用方。

当前 messages 边界还会补一个兼容性细节：下游如果像 vLLM `0.19.0` 一样要求
`max_tokens`，则优先透传上游请求里的 `max_output_tokens` / `max_tokens`；
如果上游没给，当前默认补 `32000`，避免直接被下游 `400` 拒绝。

下游失败无需开启调试模式。正常错误里的 `phase=waiting_response_headers`
表示尚未收到响应头，`waiting_first_chunk` 表示响应头已到但尚无完整 chunk，
`reading_stream` 表示流已开始；`elapsed` 是本次请求耗时，`idle` 是距离
最近一个完整 chunk 的时间。SSE 心跳不计入 chunk 数。

如果下游 SSE 流读到 EOF 时仍缺少协议的结束标记（Gemini 的 `finishReason`、
Messages 的 `message_stop` 或 Chat Completions 的 `[DONE]`），适配层会发送
`response.failed`，并将 `response.error.code` 设为 `"502"`（Bad Gateway）。
诊断中的 `status` 保留实际收到的下游 HTTP 状态，例如 `200`。普通重试使用
`stream_max_retries`，开启 `/retry 502` 后会持续重试同一个请求。

## 验证

当前独立测试：

```bash
env -u VIRTUAL_ENV uv run --dev pytest tests/responses_server -q
```

这些测试通过一个假的 outcomming chat server 做端到端验证，不依赖现有
`pycodex` runtime。
`test_namespaces.py` 另覆盖 chat/messages 的 namespace 工具往返、
同名工具区分、tool_choice、工具移除后的历史回放、custom apply_patch、
mock search follow-up、请求间隔离及歧义名称的拒绝。
`test_stream_events.py` 按顺序消费 added/delta/done，检查父条目存在、
ID/索引一致、增量与最终内容一致，覆盖类型切换、工具参数、重试丢弃、
mock search follow-up 和两个 HTTP 后端。

`tests/test_model.py` 另有真实 HTTP client → compat server → fake backend 的
读空闲超时回归：每 `0.1` 秒发送 reasoning 分片，正文延迟超过客户端的
`1` 秒空闲阈值，验证请求仍能成功且没有重试。覆盖两个 chat reasoning
字段和 messages thinking 流：

```bash
uv run pytest tests/test_model.py -k long_compat_reasoning -q
```

测试结构现在是：

- 主 incomming server：Starlette app + `starlette.testclient.TestClient`
- fake outcomming chat server：Starlette app + `uvicorn` 临时实例
