# 版本 0.1.0.17 更新记录

- **日期**：2026-12-31
- **需求**：优化 `/traces --serve` 首次加载过慢（默认加载少一些）；Web UI 完整展示 trace/run/parent/session/request ID，不截断；补充调用树阅读说明。

## 性能优化

- 根因：`root_trees(limit=20)` 先 `list_runs(limit=10000)` 全量排序取数，再对每个根逐个调用 `get_run_tree()`，而 `get_run_tree()` 每次 `SELECT * FROM runs` 全表扫描并解析全部 JSON；20 个请求即 21 次全表扫描。
- `src/agentic/tracing.py`：
  - 新增 `_rows_for_tree()`：单次 `WITH RECURSIVE` CTE 按 root 批量查子树（`UNION` 去重防环）；
  - 新增 `_trace_root_of()`：向上递归 CTE 定位 trace 根；
  - `root_trees()` 改为先用索引查询最新 `limit` 个根（无父节点或父节点不存在，支持 session/request 过滤），再单次 CTE 取全部子树；
  - `get_run_tree()` / `trace_by_run()` 不再全表扫描。
- 默认加载量：`root_trees(limit=5)`、`/api/runs` 默认 `limit=5`，页面下拉默认「最近 5 个请求」（可选 5/10/20/50）。
- 实测同一 3752 Run 的本地库：`root_trees(20)` 4910ms → 75.5ms；`root_trees(5)` 1274ms → 22.4ms。

## UI 展示

- 移除 `shortId` 截断，Web UI 与 `/traces` 终端输出完整展示 `trace_id`、`run_id`、`parent_run_id`、`session_id`、`request_id`；IDs 行允许自动换行。
- 文档补充「怎么读这棵树」：解释根 chain / 节点 chain / runtime+ChatOpenAI 双层 LLM span / 条件边 route chain / 并行 tool span。

## 测试与文档

- 新增 3 个用例：`root_trees` limit/过滤/孤儿根与子树完整性、UI 模板无短 ID 且默认 5、`format_tree` 完整 ID。
- 更新 `docs/agentic/07-local-tracing.md`；新增本版本记录与索引。

## 验证

- `pytest tests/test_tracing.py tests/test_session_request_tracing.py`：18 passed。
