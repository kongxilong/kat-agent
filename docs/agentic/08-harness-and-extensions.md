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

`@registry.tool` 自动从类型注解推断 JSON Schema 并做参数校验；调用失败时指数退避重试（默认 3 次，退避基数 0.5s），每次写 `tool_audit` 表。也可用 `registry.register(...)` 显式传 `parameters`；远端 MCP 工具由 `AGENTIC.mcp` 配置自动接入（以 `mcp_<tool_name>` 注册、调用前剥离前缀），详见 [09 · MCP Server、配置与 Runtime 接入](09-mcp.md)。

## 通用用途（非客服）

不使用 `AgenticPipeline`，直接用 `AgentRuntime` + 自己的 skills/tools 即可；`AgentRuntime` 不依赖意图路由、知识库或记忆表，是纯通用 LangGraph ReAct 引擎。

## LangGraph 进阶：checkpointer 与流式

`AgentRuntime` 底层是 LangGraph `StateGraph`，节点为 `call_model`（LLM 决策）、`call_tools`（默认 `ParallelToolNode` 并发保序执行工具，`tool_parallel=false` 时退化为 `SequentialToolNode`）、`wrap_up`（预算耗尽时汇总），由 `should_continue` / `after_tools` 条件边控制循环。

```python
from langgraph.checkpoint.memory import InMemorySaver
from src.agentic import AgenticConfig, ToolRegistry, AgentRuntime

cfg = AgenticConfig.load()
registry = ToolRegistry(cfg)
# ... 注册 tools ...

checkpointer = InMemorySaver()
rt = AgentRuntime(cfg, registry, checkpointer=checkpointer)
res = rt.run("北京今天多少度？", thread_id="user-1")  # 按 thread_id 持久化状态

# 直接拿到编译后的 LangGraph 图，使用 stream / get_state 等原生能力
graph = rt.build_graph(registry.list_schemas(), list(registry._tools), cfg.max_steps)
print(sorted(graph.get_graph().nodes.keys()))   # ['__end__', '__start__', 'call_model', 'call_tools', 'wrap_up']
```

`run()` 仍兼容原有全部参数（`history` / `memories` / `skills` / `tool_names` / `max_steps` / `base_prompt`），并新增 `checkpointer` 与 `thread_id` 两个可选参数；不传时行为与改造前完全一致。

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
