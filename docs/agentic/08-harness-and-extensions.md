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

`AgentRuntime` 会按关键词/描述匹配度动态加载 Top-K（`top_k_skills`）个 skills，并把声明的 tools 一并绑定给 LLM。示例见 `example/agentic/skills/`。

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

## 稳定性增强：Fallback / Token 窗口 / 并发 / 中断

| 能力 | 实现 | 关键配置 |
|---|---|---|
| LLM 主备 fallback | `FallbackChatModel` 按 `fallback_retries` 轮循环尝试主模型与 `fallback_model` / `fallbacks`，任意调用失败时指数退避后切换 backup | `LLM.fallback_model`、`LLM.fallbacks`、`LLM.fallback_retries`、`LLM.retry_backoff` |
| token 窗口检测 | 调用前 `ContextManager.fit()`；每轮 LLM 调用后再检测 `is_over_window()`，超出则 `fit(force_summary=True)` 启用历史摘要 | `token_window`、`model_token_windows`、`context_check_after_llm` |
| 上下文压缩 | ① 较早轮次 tool 输出仅保留预览（默认 2000 字符）；② 超 `context_recent_turns` 的历史截断；③ 对早期 `context_summary_trigger_turns` 轮摘要，组装为 `system_prompt + skills + tools + 历史摘要 + 最近 N 轮` | `context_tool_preview_chars`、`context_preview_after_turns`、`context_recent_turns`、`context_summary_trigger_turns`、`context_summary_enabled` |
| tool 超时与重试 | `ToolRegistry._invoke_with_timeout` 单次调用超时，触发 `call()` 的指数退避重试并写 `tool_audit` | `tool_timeout`、`tool_retry_max`、`tool_retry_backoff` |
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
