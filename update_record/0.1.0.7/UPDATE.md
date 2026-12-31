# 版本 0.1.0.7 更新记录

- **日期**：2026-12-31
- **需求**：为本地 SQLite 数据库增加查询日志，记录查询前参数与查询后返回结果。

## 本次更新内容

### 1. 透明 SQLite 查询日志代理（`src/agentic/db_log.py`，新增）

- `LoggedConnection` / `LoggedCursor` 包装 `sqlite3.Connection`，拦截 `execute / executemany / executescript`，不改变原有 `sqlite3.Row`、`row_factory`、游标 fetch 与上下文管理器行为；提供 `raw_connection` 供 `sqlite_vec.load` 使用。
- 每次业务 SQL 先写 `db_query_before`（SQL、绑定 `params`、`op`、`db`、`db_path`、`query_id`），执行后写 `db_query_result`（`rows`、`row_count`、`duration_ms`、`lastrowid`、`truncated`、`error`），由 `query_id` 配对。
- 查询后立刻缓存真实结果行（仅日志序列化时按配置截断），保证即使调用方不 fetch 也有返回结果记录；`bytes` 向量 blob 仅记 `<bytes len=N>`；默认跳过 `PRAGMA / CREATE / ALTER / DROP / BEGIN / COMMIT` 等 DDL/连接管理语句；日志异常不影响主链路。
- 覆盖三处 SQLite 连接：`LocalStore`（`agentic`）、`HybridStore` 独立连接（`retrieval`）、`LocalTraceStore`（`traces`）。

### 2. 日志落盘与查看

- `src/agentic/io_log.py`：新增 `DB_FILE_NAME = agent_db.jsonl`；`resolve_io_path` / `record_io` / `load_io_records` 支持 `file_name`，并缓存文件句柄（减少高频查询写盘开销，退出时自动关闭）。
- 日志与 `agent_io.jsonl` 共用 session 目录及 `session_id / conversation_id / request_id / run_id / step / seq` 上下文，但独立成文件避免刷屏。
- `src/agentic/cli.py`：`logs` 子命令新增 `--db-log` 与 `--sql`（按 SQL/参数关键词过滤）；交互终端 `/logs --db-log` 默认只看当前会话；`/help` 同步更新。
- `src/agentic/config.py` + `cli._cfg()` + `AgenticPipeline.__init__`：新增 `db_query_log_enabled / max_rows / max_chars / include_ddl` 与对应 `KAT_AGENTIC_DB_QUERY_LOG_*` 环境变量，并同步全局代理配置。

### 3. 测试与文档

- `tests/test_db_query_log.py`（新增）：4 用例覆盖 before/result 配对、查询参数与返回行、executemany、异常 SQL、blob 截断、DDL 跳过、开关关闭、`LocalStore` 集成与 `/logs --db-log` CLI 输出。
- `io_log.py` 句柄复用消除了并发工具场景下日志写盘造成的时序抖动，`test_parallel_tools_preserve_llm_order` 连续 5 次通过。
- 文档：`docs/agentic/04-sessions-and-logs.md` 新增「SQLite 查询日志」章节，`docs/agentic.md` 命令表补充 `/logs --db-log`。

## 变更文件

- 代码：`src/agentic/db_log.py`（新增）、`src/agentic/io_log.py`、`src/agentic/config.py`、`src/agentic/cli.py`、`src/agentic/pipeline.py`、`src/agentic/storage/store.py`、`src/agentic/retrieval/store.py`、`src/agentic/tracing.py`
- 测试：`tests/test_db_query_log.py`（新增）
- 文档：`docs/agentic/04-sessions-and-logs.md`、`docs/agentic.md`
- 归档：`update_record/0.1.0.7/UPDATE.md`、`update_record/README.md`

## 验证结果

- `pytest tests/test_db_query_log.py`：**4 passed**；`pytest tests/test_tracing.py tests/test_message_assembly_and_io_log.py`：**12 passed**。
- 全量单测：**84 passed**，6 个既有失败均与 `conf.yaml` 配置真实 `deepseek-flash` 模型及 ragas 库版本相关（与本次改动无关）。
- 真实 CLI 端到端：`/stats` 触发主库查询后，`/logs --db-log` 正确输出 `db_query_before`（`params`）与 `db_query_result`（`rows` / `duration_ms` / `row_count`），同 `query_id` 配对并带 `session_id`。
