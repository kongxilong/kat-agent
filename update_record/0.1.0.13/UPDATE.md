# 版本 0.1.0.13 更新记录

- **日期**：2026-12-31
- **需求**：修复长期记忆召回不相关的问题：增加相关性模型打分/精排与阈值过滤；被选入 Prompt 的记忆累计引用次数并刷新最近引用时间；重构 Prompt 分层，记忆/技能/工具不再写入 System Prompt，改为带标签的 user 消息上下文。

## 本次实现

### 1. 长期记忆相关性精排（`memory/manager.py`、`config.py`）

- `MemoryManager.recall()` 新增 `query` 参数；提供 query 时对候选记忆计算相关性：`0.75 * 本地 Embedding 语义余弦 + 0.25 * jieba 词面覆盖度`（Embedding 不可用时退化为词面覆盖度）。
- 低于 `memory_min_relevance`（默认 `0.5`，环境变量 `KAT_AGENTIC_MEMORY_MIN_RELEVANCE`）的无关记忆直接丢弃，不再返回给模型；结果按 `rank_score = 0.7 * relevance + 0.2 * importance + 0.1 * retrievability` 排序。
- `AgenticPipeline` 复用 `HybridRetriever` 的本地 Embedding 实例（不重复加载模型），并用改写后的 query 做记忆召回；`memory_context` 事件补充 `memory_ids` 与 `memory_scores`。

### 2. 记忆引用统计（`storage/schema.py`、`storage/store.py`、`memory/manager.py`）

- `memories` 表新增 `cited_count INTEGER NOT NULL DEFAULT 0`、`last_cited_at TEXT NOT NULL DEFAULT ''`，旧库启动时自动迁移补列。
- 新增 `LocalStore.mark_memories_cited()`：对最终进入 Prompt 的记忆 `cited_count + 1` 并更新 `last_cited_at`；`build_context()` 在预算裁剪后记录，避免预算丢弃的记忆被误计。

### 3. Prompt 分层重构（`harness/runtime.py`）

- System Prompt 仅保留角色设定与通用约束，不再包含相关记忆、技能指引、工具列表或用户问题。
- 新增 `build_system_prompt()` / `build_context_blocks()` / `_build_messages()`：
  - 只有一条 user 消息时，将 `<user_memory>...</user_memory>`、`<skills>...</skills>`、`<tools>...</tools>` 与 `用户最新query: ...` 合并进同一条 user 消息；
  - 已有多条 user 历史消息时，先追加一条带上述标签的 user 上下文消息，再接上用户最新的输入。
- `_prepare()` 保留上游记忆相关性排序，在带 `relevance`/`rank_score` 的召回结果上不再按重要度重排。

### 4. 测试、文档与归档

- 新增 `tests/test_memory_ranking_and_prompt.py`（5 用例）：相关记忆精排与无关过滤、空结果、引用计数与时间更新、build_context 仅计入选中的记忆、单/多 user 消息的 Prompt 标签结构。
- 更新 `docs/agentic/01-architecture.md`、`02-storage-schema.md`、`08-harness-and-extensions.md`、`conf.yaml.example`。
- 版本记录：`update_record/0.1.0.13/UPDATE.md` 与本索引。

## 验证

- `pytest tests/test_memory_ranking_and_prompt.py`：5 passed。
- 端到端真实 Embedding 验证：截图同款记忆集合中仅「目前有什么商品在卖？」被注入，其余无关记忆被过滤；System 只保留角色，user 消息为 `<user_memory>...</user_memory>` + `<tools>...</tools>` + `用户最新query: ...`；被命中记忆 `cited_count=1`，其余为 0。
