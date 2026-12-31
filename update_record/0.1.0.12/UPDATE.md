# 版本 0.1.0.12 更新记录

- **日期**：2026-12-31
- **需求**：修正短期记忆写入策略——仅在一轮问题得到最终答案后写完整轮次，中间环节不写记忆；统一非 QA 分支；中断回答加标记；转人工工单独立建表。

## 本次实现

### 1. 单事务写入完整轮次（`storage/store.py`）

- 新增 `LocalStore.add_exchange(conversation_id, query, answer, ...)`：同一事务内 upsert `conversations`，并按 `user -> assistant` 顺序写入两条 `turns`，返回 `(user_turn_id, assistant_turn_id)`；任一步失败全部回滚，避免半轮记录与顺序颠倒。
- 保留 `add_turn()` 兼容既有测试与工具；`stats()` 增加 `handoff_tickets` 统计。

### 2. Pipeline 写入时机与分支统一（`pipeline.py`）

- QA 分支不再单独写 assistant / user；所有分支（QA、语义缓存命中、闲聊、转人工）都在拿到最终答案后统一调用 `add_exchange()`，因此每轮都是完整 `user + assistant`。
- 长轮次写入时机保持在 `runtime.run()` 返回之后；改写、路由、上下文摘要、工具循环等中间环节仍不写 `turns`。
- 若 `run.interrupted` 为真，assistant 轮次 `meta_json` 写入 `{"interrupted": true}`，并在 `answer_final` 事件与 `PipelineResponse.meta` 中暴露 `interrupted`。
- 若 `runtime.run()` 抛异常，不写任何 `turns` 记录。

### 3. 转人工工单独立表（`storage/schema.py`、`pipeline.py`）

- 新增 `handoff_tickets` 表：`ticket_id(UNIQUE)`、`session_id`、`conversation_id`、`request_id`、`user_id`、`question`、`reason`、`status`、`meta_json`、`created_at` 及索引。
- `create_ticket` 改为写 `handoff_tickets`，不再写 `conversation_id="handoff_queue"` 的 `turns`；`reason` 区分 `intent_handoff`（意图路由转人工）与 `tool_call`（模型主动调用工具）。
- 新增 `LocalStore.add_handoff_ticket()` / `list_handoff_tickets()`。

### 4. 测试、文档与归档

- 新增 `tests/test_memory_write_policy.py`（5 用例）：单事务顺序与回滚、四分支完整轮次、工具循环仅写最终一轮、中断标记、运行失败不落库、转人工独立表。
- 更新 `tests/test_session_request_tracing.py` 中闲聊轮次数量断言。
- 更新 `docs/agentic/01-architecture.md`、`docs/agentic/02-storage-schema.md`、`docs/agentic/04-sessions-and-logs.md`。
- 版本记录：`update_record/0.1.0.12/UPDATE.md` 与本索引。

## 验证

- `pytest tests/test_memory_write_policy.py`：5 passed；
- 相关回归：`tests/test_memory_write_policy.py` + 会话追踪/问答端到端用例：8 passed。
