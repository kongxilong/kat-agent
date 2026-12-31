# 版本 0.1.0.11 更新记录

- **日期**：2026-12-31
- **需求**：分析 Yunjue-Agent 的 agent CLI 中 `react.py` / `nodes.py` 的 async 用法，评估 kat-agent 是否有必要引入 async；针对目前无流式输出导致等待时间长的问题优化性能与体验。

## 对比分析结论

### Yunjue-Agent 的 async 用途

- `src/agents/react.py`：`ReActAgent` 的图节点（`call_model` / `call_tools`）本身是同步函数（`invoke` / `ToolNode.invoke`），对外提供 `invoke`、`stream` 与 `astream` 包装；真正的 async 出现在 `enhance_tools`：用 `asyncio.gather` 并发调用多个 `tool_analyze_llm.ainvoke` 和多个 `tool_enhancement` 子任务，节点里通过 `asyncio.run(...)` 驱动；`executor_node` 用 `ReActAgent.astream(stream_mode="values")` 取状态快照并通过 `get_stream_writer()` 推送到外层图。
- `src/core/nodes.py`：`manager_node` / `tool_developer_node` / `integrator_node` / `executor_node` 都是 async 节点；async 主要用于 `asyncio.gather` 并发执行多个独立 LLM 判定、并发构建/增强工具，以及 LangGraph `astream(stream_mode=["custom","updates"])` 的节点级事件流；CLI 消费事件流逐段打印状态更新与 Spinner，并非 token 级逐字输出。
- 结论：它的 async 是为**多任务 I/O 并发 + 节点级进度事件流**服务，而不是单轮对话的 token 延迟优化。

### kat-agent 是否需要整体 async

- 当前 CLI 为单用户顺序 REPL，主要延迟来自 LLM 首 token 等待；SQLite、fastembed、检索与本地工具均为同步接口，整体改 async 改动面大、风险高且单请求场景收益有限。
- 已有 `ParallelToolNode` 线程池并发执行多工具；瓶颈在「整段回答生成完才显示」。
- 因此本次不重写为 async，改为在同步架构内引入 **token 级流式输出**：首 token 到达即打印，体验提升最直接，并保留全部同步 API 兼容。

## 本次实现

### 1. LLM 流式适配（`src/agentic/llm.py`）

- 新增 `LLMStreamChunk(text, response)` 与内容块提取 `_chunk_text`；
- `OpenAIChatModel.stream()`：消费 `ChatOpenAI.stream()` 的 `AIMessageChunk`，逐段产出文本增量，聚合 `tool_call_chunks` 为完整 `ToolCall`，合并 usage 元数据；日志/用量仍按一次调用记录 `llm_input` / `llm_output` / `llm_usage`（不按 token 落盘），额外记录 `first_token_ms` 与 `stream=True`；
- `MockChatModel.stream()`：复用 `invoke` 的确定性结果与日志口径，离线可验证；
- `FallbackChatModel.stream()`：仅在尚未输出任何 token 时按原退避/切换策略尝试 backup；已输出部分正文后失败直接抛出，避免重复错乱；非流式自定义模型退回 `invoke`。

### 2. Runtime / Pipeline 流式回调（`harness/runtime.py`、`pipeline.py`）

- 新增 `_invoke_llm_with_stream(model, messages, on_token, interrupt)`：支持流式模型逐段回调、无 `stream` 模型自动回退 `invoke`、流式中断时关闭流并保留已生成部分；
- `AgentRuntime.build_graph()` / `run()` 新增 `on_token` 与 `stream_stats`，在 `call_model` 与 `wrap_up` 节点接入流式；首 token 到达发出 `llm_first_token` 事件；
- `RunResult.first_token_ms`、`StepTrace.first_token_ms` 与 `agent_output` / `run_end` 日志记录 TTFT；
- `AgenticPipeline.handle(..., on_token=None)` 透传到 `runtime.run`。

### 3. CLI 流式展示与配置（`cli.py`、`config.py`、`conf.yaml`）

- 交互终端与 `chat` 子命令收到首个 token 时停止 Spinner，逐段写 stdout 并 flush，结束后换行输出 `[intent | route | cache | request]` 元信息（非流式/缓存/闲聊保持原输出格式）；
- 配置 `AGENTIC.stream`（默认 `true`），支持 `KAT_AGENTIC_STREAM=0`、`--no-stream` 关闭；`/config` 显示 `stream` 状态；
- 兼容工具审批后重启 Spinner 的场景：每个 token 到达时若 Spinner 正在运行则停止。

### 4. 测试、文档与归档

- `tests/test_streaming.py`（新增，12 用例）：OpenAI 流式文本/tool_call/usage 与 I/O 日志、流式错误记录、Mock 流式、Fallback 首 token 前切换 / 部分输出后不重试 / 非流式回退、Runtime 首 token 事件与 TTFT、流式工具调用闭环、无 stream 模型回退、流式中断保留部分输出、CLI 流式输出与 `--no-stream` 配置。
- 文档：`README.md`、`README_EN.md`、`docs/agentic.md`、`docs/agentic/03-cli-reference.md`、`docs/agentic/08-harness-and-extensions.md` 更新流式输出与同步/异步取舍说明。
- 版本记录：`update_record/0.1.0.11/UPDATE.md` 与本索引。

## 验证

- `pytest tests/test_streaming.py`：12 passed；离线端到端验证（临时库入库 + 管线 `on_token` 拼接结果与 `answer` 完全一致；CLI 交互终端逐段输出）。
- 真实模型验证（DeepSeek）：`OpenAIChatModel.stream` 返回 3 个文本增量、拼接与最终内容一致、usage `source=api`；带工具调用闭环验证首步流式 tool_calls 正常执行，第二步流式回答首 token 553ms。
- 全量单测：修复新增用例后 125 passed；剩余 5 项为既有环境相关失败（真实 `deepseek-flash` 配置影响 mock 断言、中断测试先 `clear()`、ragas 版本兼容、工具审计会话断言）。
