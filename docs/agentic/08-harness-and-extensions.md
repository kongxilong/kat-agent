# 08 · 扩展 Skills / Tools、LangGraph 进阶与稳定性

> 系列文档：[返回使用主文档](../agentic.md)

## 添加 Skill

在 `skills_dir` 下建 `<name>/SKILL.md`，front matter 声明关键词与依赖的 tools：

```markdown
---
name: knowledge-qa
description: 基于内部知识库回答政策制度类问题
keywords: [年假, 报销, 政策, 流程]
tools: [knowledge_search, crag_reflect]
---

# 技能指引
1. 先调用 knowledge_search 检索知识库...
```

`AgentRuntime` 采用 Claude Code 风格的**渐进式披露**：所有技能的 `name + description` 只作为目录写入 System Prompt（`top_k_skills` 不再用于预选正文），技能声明的 tools 一并绑定给 LLM；当模型判断需要某技能时调用 `load_skill` 工具，Harness 才把该技能 `SKILL.md` 全文以 `<system-reminder><skills>...</skills></system-reminder>` 注入当前轮 user 消息。示例见 `example/agentic/skills/`。

长期记忆同理：不再每轮预召回塞进上下文，模型需要时调用 `recall_memory`（由 `run(..., memory_recall=...)` 注入检索回调），召回结果以 `<system-reminder><user_memory>...</user_memory></system-reminder>` 注入，并沿用相关性过滤与引用计数。调用方显式传入 `run(memories=...)` 的旧方式仍兼容：会以 `<system-reminder>` 包裹后附加在最新 user 消息中。

## 添加本地 Tool

```python
from src.agentic import AgenticConfig, LocalStore, ToolRegistry, AgentRuntime, load_skills

cfg = AgenticConfig.load()
with LocalStore(cfg.db_path) as store:
    registry = ToolRegistry(cfg, store)

    @registry.tool(name="query_weather", description="查询城市天气", keywords=["天气", "气温"])
    def query_weather(city: str) -> dict:
        return {"city": city, "temp": 26}

    rt = AgentRuntime(cfg, registry, skills=load_skills(cfg.skills_dir))
    print(rt.run("北京今天多少度？").answer)
```

`@registry.tool` 自动从类型注解推断 JSON Schema 并做参数校验；调用失败时指数退避重试（默认 3 次，退避基数 0.5s），每次写 `tool_audit` 表。也可用 `registry.register(...)` 显式传 `parameters`；远端 MCP 工具由 `AGENTIC.mcp` 配置自动接入（对外以远端原名注册，与本地工具统一契约），详见 [09 · MCP Server、配置与 Runtime 接入](09-mcp.md)。

## Agent 自省工具（了解自己）

`register_self_tools()`（`src/agentic/harness/self_tools.py`）会注册 4 个只读工具；`AgentRuntime` 在 `tool_names is None`（未显式限定工具集）时会自动把它们附加给模型，无需手工注册，且权限层归入只读自动放行：

| 工具 | 用途 | 参数 |
|---|---|---|
| `agent_docs` | 回答「这个 agent 怎么用/如何配置/有哪些命令」：读取工程内 `README.md`、`README_EN.md` 与 `docs/**/*.md`（按路径白名单访问，防路径穿越） | `query`（关键词检索，中文 bigram + 英文词，返回 top3 片段）或 `path`（指定文档，如 `docs/agentic/06-permissions.md`）、`max_chars`（200-8000） |
| `list_tools` | 回答「现在有哪些工具可用」：运行时读取 `registry` 当前注册的全部工具，返回 `name / description / keywords / kind(local/mcp) / args / permission` | — |
| `list_skills` | 回答「支持哪些技能」：从 `skills_provider` 读取当前技能目录（`name / description / keywords / tools / content_chars`），并提示用 `load_skill` 加载正文 | — |
| `agent_status` | 回答「现在是什么模式 / 模式怎么配置」：返回 `permissions.summary()`（当前模式、是否启用、审批通道、自定义规则、会话放行表、可选模式）、`how_to_configure` 配置方式以及运行时参数（模型、流式、max_steps、技能数、工具数、记忆参数等） | — |

文档根目录解析顺序：`KAT_AGENTIC_DOCS_DIR` → 包路径向上回溯找到含 `docs/` 或 `README.md` 的目录 → 当前工作目录；`register_self_tools(registry, cfg, skills_provider=..., permissions=..., docs_root=...)` 也可显式传入。

## Claude 风格内置工具

`register_builtin_tools()`（`src/agentic/harness/builtin_tools.py`）注册 16 个对齐 Claude Code 的内置工具：`Read`、`Write`、`Edit`、`Glob`、`Grep`、`Bash`、`BashOutput`、`KillShell`、`WebFetch`、`WebSearch`、`TaskCreate`、`TaskGet`、`TaskList`、`TaskUpdate`、`TodoWrite`、`AskUserQuestion`。`AgenticPipeline` 在 `AGENTIC.builtin_tools_enabled=true`（默认）时自动注册，`AgentRuntime` 在未显式限定 `tool_names` 时自动附加给模型；`Read`/`Glob`/`Grep`/`BashOutput`/`KillShell`/任务族/`AskUserQuestion` 为只读自动放行，`Write`/`Edit`/`Bash`/`WebFetch`/`WebSearch` 默认需审批。`workspace` 指定文件与命令的工作根目录（默认进程当前目录）。编码角色（`AGENTIC.agent_profile=coding`）、跨轮工具轨迹、后台命令与 `accept_edits` 权限模式详见 [10 · Claude 风格内置工具](10-builtin-tools.md) 与 [11 · 编码 Agent](11-coding-agent.md)。

## Prompt 模板目录

所有提示词统一放在 `src/agentic/prompts/templates/*.md`，用 Jinja2 渲染（`src/agentic/prompts/loader.py`）：

- `prompt_loader.get_prompt("intent_classifier")`：按模板名读取并渲染 `.md`，修改文件后下次调用即生效（无需改代码）；缺文件抛 `FileNotFoundError`，避免静默使用过期内联文案；
- 支持变量（如 `system_customer_service` 的 `summary`、`skill_catalog` 的 `items`、`disclosure_skill_notice` 的 `name / block`）；
- 设置环境变量 `KAT_AGENTIC_PROMPTS_DIR` 可整体覆盖模板目录，便于定制/灰度；
- 模板清单与约定见 `src/agentic/prompts/templates/README.md`，包含 `system_assistant`、`system_customer_service`、`intent_classifier`、`query_rewriter`、`history_summarizer`、`crag_*`、`hyde_question`、`skill_catalog`、`memory_hint`、`disclosure_*` 等。

## 通用用途（非客服）

不使用 `AgenticPipeline`，直接用 `AgentRuntime` + 自己的 skills/tools 即可；`AgentRuntime` 不依赖意图路由、知识库或记忆表，是纯通用 LangGraph ReAct 引擎。

## LangGraph 进阶：Command 编排、interrupt 审批与时光旅行

`AgentRuntime` 底层是 LangGraph `StateGraph`，节点为 `call_model`（LLM 决策）、`call_tools`（默认 `ParallelToolNode` 并发保序执行工具，`tool_parallel=false` 时退化为 `SequentialToolNode`）、`wrap_up`（预算耗尽时汇总）。节点通过 `Command(goto=..., update=...)` 声明式路由（不再使用 `add_conditional_edges` / `should_continue` / `after_tools`）：

```
START -> call_model --Command(goto="call_tools")--> call_tools --Command(goto="call_model")--> call_model
                 \--(无 tool_calls / 中断)---> END        \--(step >= budget)---> wrap_up --Command--> END
```

### 权限审批：LangGraph interrupt + 统一批量授权

工具执行前的权限校验在 `call_tools` 节点内完成纯判定（`PermissionManager.evaluate`，返回 `allow / ask / deny`）：

- `allow`：直接执行；`deny`：不执行，直接构造 `permission_denied` 的 `ToolMessage` 反馈给模型；
- `ask`：同批多个待审批工具**合并为一次 `interrupt({"type": "tool_approval", "requests": [...]})`**，图状态落检查点后暂停；每个 `ToolMessage` 仍按 LLM 的 `tool_calls` 顺序组装。
- 恢复时通过 `Command(resume=...)` 传入 `{tool_call_id 或工具名: "allow" | "allow_always" | "deny"}`（也支持单一决定或 `{"decisions": {...}}` 应用到整批），节点从检查点现场继续：`allow_always` 记入会话允许表，拒绝的工具返回 `permission_denied`，获批的工具才真正执行。
- `run()` 默认 `auto_resume=True`：内部用 `PermissionManager.request_approvals()` 统一询问一次（CLI 终端会一次性列出整批工具，可 `y` 全部允许 / `a` 全部始终允许 / `n` 全部拒绝 / `s` 逐个确认），再自动 `Command(resume=...)` 恢复，因此调用方与 CLI 无需感知中断；`auto_resume=False` 时立即返回带 `pending_approval`、`thread_id`、`checkpoint_id` 的 `RunResult`，由外部审批后 `resume()`。

```python
from langgraph.checkpoint.memory import InMemorySaver
from src.agentic import AgenticConfig, ToolRegistry, AgentRuntime

cfg = AgenticConfig.load()
registry = ToolRegistry(cfg)
# ... 注册 tools ...

checkpointer = InMemorySaver()          # 不传时 Runtime 默认内置一个 InMemorySaver
rt = AgentRuntime(cfg, registry, checkpointer=checkpointer)

# 1) 外部审批模式：图在 interrupt 处暂停并保存检查点
paused = rt.run("帮我建工单", tool_names=["create_ticket"], thread_id="t-1", auto_resume=False)
if paused.awaiting_approval:
    req = paused.pending_approval[0]    # {"tool_call_id", "name", "arguments", ...}
    done = rt.resume("t-1", approvals={req["tool_call_id"]: "allow"})

# 2) 时光旅行：查看检查点历史 / 从历史检查点重放 / 分叉重跑
for cp in rt.history("t-1"):
    print(cp["checkpoint_id"], cp["step"], cp["next"], cp["awaiting_approval"])
rt.time_travel("t-1", checkpoint_id="<cp_id>")                       # 重放该检查点之后的节点
rt.time_travel("t-1", checkpoint_id="<cp_id>", resume={...})          # 停在审批中断的检查点现场恢复
fork = rt.time_travel(                                                # 带 update 分叉到新线程，原线程不变
    "t-1", checkpoint_id="<cp_id>",
    update={"messages": [{"role": "user", "content": "换一个问题"}]},
)
print(fork.thread_id)                                                  # "t-1:fork:<suffix>"

# 直接拿到编译后的 LangGraph 图，使用 stream / get_state 等原生能力
graph = rt.build_graph(registry.list_schemas(), list(registry._tools), cfg.max_steps)
print(sorted(graph.get_graph().nodes.keys()))   # ['__end__', '__start__', 'call_model', 'call_tools', 'wrap_up']
```

约束与说明：

- `resume()` / `time_travel()` 需要原运行所在进程仍持有已编译图（同一 `AgentRuntime` 实例，最多保留最近 64 个会话）；`history()` 除此之外还可用同一 checkpointer 跨实例只读查询；
- 图编译时未传 checkpointer 时 Runtime 默认使用 `InMemorySaver`；生产环境跨进程恢复可注入持久化 checkpointer（如 SQLite/Postgres Saver）；
- `RunResult` 新增 `pending_approval` / `awaiting_approval` / `thread_id` / `checkpoint_id`；`agent_output` IO 记录同步写入这些字段；
- `approval_resume` 事件标记审批后恢复，`permission_request` 只在首次中断时发出（恢复重跑节点不会重复）。

## 流式输出（token 级）与同步/异步取舍

CLI 交互终端与 `chat` 子命令默认开启 **token 级流式输出**：`OpenAIChatModel.stream()` 消费 `ChatOpenAI.stream()` 的 `AIMessageChunk`，逐段回调文本增量并自动聚合流式 `tool_call_chunks`、完整文本与 usage；`AgentRuntime.run(..., on_token=cb)` 在 `call_model` / `wrap_up` 节点把增量传给回调，首 token 到达时发出 `llm_first_token` 事件并记录 `first_token_ms`（`RunResult.first_token_ms`、`StepTrace.first_token_ms`、`agent_output` 日志）。CLI 收到首个增量即停止 Spinner 并逐段 `flush` 到终端，结束后再输出 `[intent | route | cache | request]` 元信息；可用 `--no-stream`、`AGENTIC.stream: false`（或 `KAT_AGENTIC_STREAM=0`）关闭。

```python
from src.agentic import AgenticConfig, AgenticPipeline

cfg = AgenticConfig.load()
pipe = AgenticPipeline(cfg)
resp = pipe.handle("年假怎么申请？", session_id="s1", on_token=lambda delta: print(delta, end="", flush=True))
```

**为什么保留同步主链路而不整体改 async**：当前 CLI 是单用户顺序请求，瓶颈在 LLM 网络 I/O 的首字延迟，而非 CPU 或并发；SQLite、fastembed、检索与工具注册均为同步接口，整体改成 `async def` 需要重写运行时、存储与管线且风险高。流式输出用同步迭代器即可把首字延迟从「整段生成完成」降到「首个 token」，配合已有的 `ParallelToolNode` 多工具并发，已覆盖主要体验瓶颈。参考的 Yunjue-Agent 之所以使用 async，是因为其 manager / tool_developer / executor 节点需要 `asyncio.gather` 并发执行多个独立 LLM 判定与子进程工具生成，并通过 LangGraph `astream` 推送节点级状态事件，而非为了单请求的 token 流式。若未来提供多请求并发 HTTP 服务或异步工具，再引入异步图与 `ainvoke` 更合适。

流式与容错约定：
- `FallbackChatModel.stream()` 仅在尚未输出任何 token 时按原策略退避切换 backup；已输出部分正文后失败直接抛错，避免重复/错乱内容；
- 不支持 `stream` 的自定义 `ChatModel` 自动退回同步 `invoke`（不触发 token 回调，功能不受影响）；
- 流式调用的日志与用量口径不变：仍只记一次 `llm_input` / `llm_output` / `llm_usage`，不会按 token 写日志；
- 流式过程中检测到 Ctrl+C / `InterruptController` 会关闭底层流并保留已生成文本，`RunResult.interrupted=True`。

## 稳定性增强：Fallback / Token 窗口 / 并发 / 中断

| 能力 | 实现 | 关键配置 |
|---|---|---|
| LLM 主备 fallback | `FallbackChatModel` 按 `fallback_retries` 轮循环尝试主模型与 `fallback_model` / `fallbacks`，任意调用失败时指数退避后切换 backup | `LLM.fallback_model`、`LLM.fallbacks`、`LLM.fallback_retries`、`LLM.retry_backoff` |
| token 窗口检测 | 调用前 `ContextManager.fit()`；每轮 LLM 调用后再检测 `is_over_window()`，超出则 `fit(force_summary=True)` 启用历史摘要 | `token_window`、`model_token_windows`、`context_check_after_llm` |
| 上下文压缩 | ① 较早轮次 tool 输出仅保留预览（默认 2000 字符）；② 超 `context_recent_turns` 的历史截断；③ 对早期 `context_summary_trigger_turns` 轮摘要；消息顺序为 `system（角色+技能目录+记忆提示）-> 历史消息 -> 最新 user`，技能正文/召回记忆在 ReAct 过程中以 `<system-reminder>` user 消息注入当前轮（不另起对话轮次）；工具列表不写进 user 消息 | `context_tool_preview_chars`、`context_preview_after_turns`、`context_recent_turns`、`context_summary_trigger_turns`、`context_summary_enabled` |
| 长期记忆精排与引用 | 召回时对候选记忆做语义向量 + 词面覆盖度混合打分，过滤低于 `memory_min_relevance` 的无关记忆；最终进入 Prompt 的记忆 `cited_count + 1` 并刷新 `last_cited_at` | `memory_min_relevance`、`top_k_memories`、`memory_retention_days` |
| tool 超时与重试 | `ToolRegistry._invoke_with_timeout` 单次调用超时，触发 `call()` 的指数退避重试并写 `tool_audit` | `tool_timeout`、`tool_retry_max`、`tool_retry_backoff` |
| 工具描述与入参 Schema | `ToolRegistry.register(fn=...)` 通过 `_infer_schema()` 从函数签名、类型注解（Annotated/Optional/Literal/list 等）与 docstring `Args:` 生成 JSON Schema；`ChatOpenAI.bind_tools(schemas)` 按 OpenAI 协议拼为请求顶层 `tools[].function.{name,description,parameters}` 传给模型（不写入 system/user 消息），同时 `agent_io.jsonl` 的 `llm_input.tool_schemas` 落盘 | — |
| 多工具并发保序 | `ParallelToolNode` 用线程池并发执行，按 LLM 初始 tool_calls 顺序收集 ToolMessage；`LocalStore`/`HybridStore` 共享 RLock 保证 SQLite 线程安全 | `tool_parallel` |
| Ctrl+C 终止 | `InterruptController` 捕获 SIGINT 置位，每轮 LLM 调用后检查并优雅收尾（`RunResult.interrupted=True`），结束时恢复原 handler | 构造参数 `interrupt` |
| 工具审批与恢复 | `call_tools` 节点内 `evaluate()` 纯判定，`ask` 合并为一次 `interrupt()`；`Command(resume=...)` 从检查点恢复，支持批量统一授权与 `allow_always` 会话记忆；`history/resume/time_travel` 支持时光旅行 | `permissions.*`、`checkpointer`、`auto_resume` |

```python
from src.agentic.harness import AgentRuntime, InterruptController, ContextManager

# 自定义 token 窗口摘要器 / 注入备用模型 / 关闭 SIGINT 监听
rt = AgentRuntime(
    cfg, registry,
    fallback_model="backup-model",
    backup_llms=[backup_llm],
    context_manager=ContextManager(cfg, summarizer=summary_llm),
    interrupt=InterruptController(install_signal=False),
)
res = rt.run("长对话问题")
print(res.interrupted, res.context_stats)  # {'summarized': ..., 'tokens': ..., 'budget': ...}
```

## Spinner 与评测

- **Spinner**（`harness/spinner.py`）：对齐原 CLI 的 `_Spinner`（`| / - \` 动画、TTY 检测、终端宽度截断、清行），改为线程驱动以适配同步 CLI，支持 `with Spinner(...) / async with` 与 `update(message)`；`spinner.on_event` 可直接订阅运行事件，在 `chat / repl / ingest / demo / search / maintain / benchmark / evaluate` 中按阶段动态更新文案。配置 `AGENTIC.spinner` 或 `KAT_AGENTIC_SPINNER=0` / `--no-spinner` 关闭。
- **RAGAS 与过程评测**（`evaluation/`，详见 [`docs/evaluation.md`](../evaluation.md)）：`evaluate` 子命令支持 `MRR@K / Recall@K / nDCG@K / Precision@K / Hit@K / MAP@K` 过程指标与 RAGAS 结果指标；未配置真实 LLM 时自动降级为离线启发式近似并明确标注。

## 网络与依赖

- 检索依赖 `fastembed` / `sqlite-vec` / `jieba`（已作为主依赖声明在 `pyproject.toml`）；`AgenticConfig` 默认 `HF_ENDPOINT=https://hf-mirror.com`（在 `embedder` 中设置），首次下载模型后本地缓存。
- 无 Redis/MySQL/FastAPI 服务依赖，全部本地 SQLite 单文件运行。
