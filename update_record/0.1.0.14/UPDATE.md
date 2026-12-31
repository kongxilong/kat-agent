# 版本 0.1.0.14 更新记录

- **日期**：2026-12-31
- **需求**：`<user_memory>` / `<skills>` / `<tools>` 上下文改为紧跟 system prompt、位于用户历史消息之前；即使存在多条历史 user 消息，也应先注入上下文再放历史消息。

## 本次实现

- `src/agentic/harness/runtime.py` 的 `AgentRuntime._build_messages()` 调整为固定顺序：
  - 有历史 user 消息：`system -> 带标签的上下文 user 消息 -> 历史消息 -> 最新 user query`；
  - 无历史 user 消息：`system -> 单条合并了上下文与「用户最新query: ...」的 user 消息`；
  - 无动态上下文：`system -> 历史消息 -> 最新 user query`。
- 同步更新 `docs/agentic/01-architecture.md`、`docs/agentic/08-harness-and-extensions.md`。
- `tests/test_memory_ranking_and_prompt.py` 多轮用例改为断言上下文位于 `msgs[1]`、历史消息紧随其后、最新 query 在末尾。

## 验证

- `pytest tests/test_memory_ranking_and_prompt.py` 及会话/记忆/问答相关回归：33 passed，1 failed（既有 `test_interrupt_after_llm_round` 基线问题，与本次无关）。
