# 版本 0.1.0.18 更新记录

- **日期**：2026-12-31
- **需求**：对齐 Claude / Claude Code 的渐进式披露（Progressive Disclosure）与 `system-reminder` 注入方式，替换上一版“技能正文/记忆每轮预注入并排在历史消息之前”的自定义拼法。

## 问题背景

上一版 Prompt 布局为 `system -> 上下文 user（<skills>/<user_memory>）-> 历史消息 -> 最新 user`，在 Trace 中表现为每轮请求都出现一条伪造的 user 消息（内容只有 `<skills>...</skills>`），存在四个问题：

1. 语义错位：技能属于系统级指令，却伪装成用户发言；
2. 连续 user 消息：Anthropic/Gemini 的 OpenAI 兼容层会合并相邻同角色消息，破坏 user/assistant 交替；
3. 破坏前缀缓存：动态上下文插在 system 与历史之间，导致每轮历史前缀全部 cache miss；
4. 技能正文每轮全量注入（Top-K 预选），无法像 Claude 一样按需加载。

## Claude 风格渐进式披露实现

- 新增 `src/agentic/harness/disclosure.py`：
  - 常量与 schema：`load_skill`、`recall_memory`（OpenAI function schema）；
  - 渲染器：技能目录（name + description）、`<skills>` / `<user_memory>` 标签块、`<system-reminder>` 包裹与识别函数。
- `src/agentic/harness/runtime.py`：
  - **System Prompt**：`角色设定 + 可用技能目录（仅 name/description）+ 长期记忆工具提示`，保持稳定以命中前缀缓存；不再出现技能正文、标签块与记忆内容；
  - **消息顺序**：固定 `system -> 历史消息（真实 user/assistant 交替）-> 最新 user`，不再伪造上下文 user 轮次；显式传入 `run(memories=...)` 的旧 API 仍兼容，以 `<system-reminder><user_memory>...</user_memory></system-reminder>` 追加在最新 user 的 `用户最新query` 之前；
  - **`load_skill` 工具**：模型按需调用，技能全文通过 `call_tools` 以 `<system-reminder>\n...<skills>### name\n全文</skills>\n</system-reminder>` 形式的 user 消息注入当前轮；`role=tool` 只返回确认（避免正文重复 token）；同 Run 内重复加载返回 `already_loaded`；
  - **`recall_memory` 工具**：`run(..., memory_recall=cb)` 注入检索回调（`cb(query, top_k) -> memories`），召回结果以 `<system-reminder>` 包裹 `<user_memory>` 注入；同一 Run 内已注入记忆按 `memory_id` 去重；
  - 内部披露工具为只读、绕过权限审批；`RunResult.selected_skills` 改为记录实际加载的技能，`used_memories` 汇总预召回与按需召回，`agent_output` IO 落盘新增 `loaded_skills` / `recalled_memory_ids`；
  - `load_skill` / `recall_memory` 工具调用不另行创建 turn，新增 `context_injected` 事件与 IO 记录，Trace 中可直接看到注入了哪些技能/记忆。
- `src/agentic/harness/context.py`：`<system-reminder>` 开头的 user 消息视为当前 ReAct 轮次的延续，`_split_turns` 不另起一轮，避免被历史截断/摘要误拆。
- `src/agentic/pipeline.py`：
  - QA 分支调用 `memory.build_context(..., include_memories=False)`，不再预召回长期记忆；向 `runtime.run` 传入 `memory_recall` 回调（内部复用 `MemoryManager.recall` 相关性精排，同 Run 内同一记忆只累计一次 `cited_count` / `last_cited_at`）。
- `src/agentic/memory/manager.py`：`build_context` 新增 `include_memories` 开关（默认 True 兼容旧调用）。
- `src/agentic/permissions.py`：只读工具清单加入 `load_skill` / `recall_memory`。

## 测试与文档

- 更新 `tests/test_memory_ranking_and_prompt.py`：System 仅含技能目录与工具提示、最新 user 为干净 query、历史连续交替、`load_skill` 全文经 system-reminder 注入、`recall_memory` 按需注入且 tool result 不重复正文。
- 更新 `docs/agentic/01-architecture.md`、`04-sessions-and-logs.md`、`08-harness-and-extensions.md` 中 Prompt 分层与 IO 记录说明；新增本版本记录与索引。

## 验证

- `pytest tests/test_memory_ranking_and_prompt.py tests/test_tool_schemas.py tests/test_memory_write_policy.py tests/test_permissions.py`：23 passed。
- 全量离线测试：150 passed，2 个既有失败（`test_interrupt_after_llm_round`、`test_model_options_and_cli_model_stat`，与本次改动无关）。
- 端到端模拟（Fake LLM 依次调用 `recall_memory`、`load_skill`）：System 目录无正文；两次注入均以 `<system-reminder>` user 消息出现在当前轮；`cited_count=1`。
