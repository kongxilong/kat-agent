# 版本 0.1.0.16 更新记录

- **日期**：2026-12-31
- **需求**：确认请求 LLM 使用 OpenAI 协议；tools 调用不再放入 user_input 文本块，统一放在 OpenAI 顶层 `tools` 块中。

## 核查结论

- 项目已通过 `OpenAIChatModel` → `langchain_openai.ChatOpenAI` 以 OpenAI Chat Completions 协议发起请求；`AgentRuntime.build_graph()` 调用 `self.llm.bind_tools(schemas)`，实际请求载荷顶层已有：
  `tools: [{"type": "function", "function": {"name", "description", "parameters"}}]`，`messages` 中仅 system/user/assistant/tool 角色消息。
- 上一版额外把 `<tools>` 文本块拼进 user 消息，属于重复注入，本次移除。

## 本次实现

- `src/agentic/harness/runtime.py`
  - `build_context_blocks()` 不再生成 `<tools>` 块，仅保留 `<user_memory>` 与 `<skills>`；`tool_names` 参数仅为兼容旧调用保留；
  - 删除 `_format_tool_line()`，避免工具描述在 prompt 与 OpenAI `tools` 字段重复；
  - 工具描述与参数 Schema 仅通过 `bind_tools(schemas)` 的 OpenAI `tools` 字段传递。
- 测试：`tests/test_memory_ranking_and_prompt.py`、`tests/test_tool_schemas.py` 断言 user 消息不含 `<tools>`，并验证 OpenAI 载荷中的 `function.description` 与 `function.parameters` 完整。
- 文档：`docs/agentic/01-architecture.md`、`docs/agentic/08-harness-and-extensions.md` 同步更新。

## 验证

- 实际载荷打印：`payload keys: ['model', 'stream', 'tools', 'messages']`，`tools` 含完整 function schema；
- 相关回归：59 passed，1 failed（既有 `test_interrupt_after_llm_round` 基线问题，与本次无关）。
