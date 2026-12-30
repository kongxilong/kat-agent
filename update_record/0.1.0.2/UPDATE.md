# 版本 0.1.0.2 更新记录

- **日期**：2026-12-30
- **背景**：真实模型（deepseek-flash）下用户提问「请问怎么请假」触发工具调用后报 `openai.BadRequestError: 400 - Messages with role 'tool' must be a response to a preceding message with 'tool_calls'`，连续重试 3 次后失败。

## 本次更新内容

### 1. 修复多轮工具调用消息组装（根因）

- **根因**：`src/agentic/llm.py` 的 `_to_langchain_messages` 把 dict 协议转回 LangChain 消息时，`role='assistant'` 只构造了 `AIMessage(content=content)`，**丢掉了 `tool_calls`**；下一轮 `ToolMessage` 因此找不到对应的 `tool_calls`，被 OpenAI 协议服务端拒绝。离线 `MockChatModel` 不走这条转换，所以此前单测未暴露；`ReActAgent` 直接把原生 LangChain 消息传给 LLM，不存在该问题。
- **修复**：完整还原 `AIMessage.tool_calls`（含 `id / type='tool_call' / name / args`），并严格校验 `ToolMessage.tool_call_id` 与最近一条 assistant `tool_calls` 配对，剔除失去对应关系的孤立 tool 消息并发 `llm_messages_sanitized` 事件，语义对齐 `ReActAgent`。
- **容错优化**：`is_retryable_error` 将 400 `invalid_request_error` 及 401/403/404 等确定性客户端错误判为不可重试，`FallbackChatModel` 立即终止并发出 `llm_error`（`retryable=False`），不再对同一非法请求白白重试 3 次；限流/超时/5xx 仍切换备用模型。

### 2. 新增完整 LLM / 工具 I/O 本地落盘

- 新增 `src/agentic/io_log.py`：`record_io` / `load_io_records` / `resolve_io_path` / `io_context`，将完整入参与响应写入 `<log_dir>/<session_id>/agent_io.jsonl`（关闭分会话目录时 `<log_dir>/agent_io.jsonl`），**不做默认 500 字预览截断**，带 `seq / ts / session_id / conversation_id / request_id / run_id / step / phase / kind`。
- 记录类型：`agent_input`、`llm_input`（完整召回 messages + 工具 schema + 模型参数）、`llm_output`（content / tool_calls / usage）、`llm_error`、`tool_batch_before/after`、`tool_before/after/error`、`agent_output`；事件流附 `io_seq / io_file` 便于关联。
- 内置 `OpenAIChatModel` / `MockChatModel` 在 `llm.py` 直接落盘，自定义 ChatModel 由 `AgentRuntime` 补齐；`ToolRegistry.call`、`runtime.call_tools`、`runtime.run`、`ContextManager._summarize` 均已接入。
- CLI 新增 `logs --io [--kind ...] [--limit N] [--all] [--json]`（交互终端 `/logs --io` 等价），顶层导出 `record_io` / `load_io_records` / `IO_FILE_NAME`。

### 3. 兼容大写 fallback 配置键名与文档

- `config.py` 在保留用户既有的 `FALLBACK_LLM` / `FALLBACK_LLMS` 大写键名基础上，同时兼容小写 `fallback_model` / `fallbacks` 与顶层 `FALLBACK_LLM`，避免不同配置风格互相失效。
- 修复用户重命名 `docs/agentic.md` 与 `docs/agentic/` 后残留的 18 处失效文档链接；同步更新主文档、系列文档 03/04/05 及中英文 README 中的 `agent_io.jsonl`、`/logs --io` 与不可重试错误说明。

## 变更文件

- 代码：`src/agentic/llm.py`、`src/agentic/io_log.py`（新增）、`src/agentic/config.py`、`src/agentic/harness/runtime.py`、`src/agentic/harness/tools.py`、`src/agentic/harness/context.py`、`src/agentic/cli.py`、`src/agentic/__init__.py`
- 文档：`docs/agentic.md`、`docs/agentic/01..08-*.md`、`README.md`、`README_zh.md`
- 测试：`tests/test_message_assembly_and_io_log.py`（新增 4 用例）、`tests/test_fallback_model.py`（隔离外部环境变量）

## 验证结果

- 新增 4 用例覆盖：tool_calls 配对还原、模拟 OpenAI 服务端严格校验、400 不可重试立即终止、完整 I/O 记录（含 >500 字工具入参不截断）。
- 用本地模拟 OpenAI HTTP 服务跑通真实 `ChatOpenAI` 序列化链路，严格校验通过。
- 隔离本机 `conf.yaml` 中真实模型配置后全量单测 **77 passed**（排除 1 个需联网下载 embedding 模型的既有用例）；`/logs --io --kind llm_output --json` 端到端验证通过；文档链接检查无失效。
