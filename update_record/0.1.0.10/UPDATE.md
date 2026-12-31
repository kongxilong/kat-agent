# 版本 0.1.0.10 更新记录

- **日期**：2026-12-31
- **需求**：分析工程是否有独立的 SQLite 建库脚本；若无，补充首次使用时建库/升级数据库的脚本实现。

## 现状分析

工程此前**没有**独立的建表脚本或 `.sql` 文件，数据库靠运行时隐式创建：

- `LocalStore.__init__`：创建 `AGENTIC.db_path`（默认 `data/agentic.sqlite`），执行 `schema.ddl(dim)`（业务表 + cache 表 + 复用检索底座表），并做旧库列迁移与索引补齐；
- `LocalTraceStore.__init__`：创建 `AGENTIC.langsmith.db_path`（默认 `data/logs/langsmith_traces.sqlite`），建 `runs` 表与索引；
- `HybridStore.__init__`：独立使用时创建检索库（`data/retrieval.sqlite` 或 `--db` 指定路径）。

因此首次使用即使不建库也能跑，但缺少显式建库/升级/重建入口，且 DDL 分散在三个 Store 构造函数里，首次使用者不容易确认“有哪些库、有哪些表、怎么重建”。

## 本次新增

### 1. 显式初始化模块 `src/agentic/storage/init_db.py`

- `init_agentic_db(db_path, dim)`：调用 `LocalStore` 建主库并做迁移/索引补齐；
- `init_trace_db(db_path)`：调用 `LocalTraceStore` 建追踪库；
- `init_retrieval_db(db_path, dim)`：可选，调用 `HybridStore` 建独立检索库；
- `init_databases(cfg, *, db_path, dim, trace_db_path, with_trace, retrieval_db_path, reset)`：按配置幂等初始化全部库，返回维度、各库路径、是否新建、表清单、表数量、文件大小、删除文件列表；同时确保 `log_dir` 存在；
- `remove_db_files(path)`：`--reset` 时删除库文件及 `-wal/-shm/-journal` 侧车文件，只允许普通文件，拒绝删除目录；
- `inspect_db(path)`：读取 `sqlite_master` 汇总业务表（过滤 sqlite-vec / FTS5 影子表）；
- `format_init_summary(result)`：终端可读汇总文本；
- `storage/__init__.py` 导出上述接口；DDL 仍以各 Store 为唯一事实来源，不复制第二份。

### 2. 独立脚本 `scripts/init_db.py`

- 首次使用入口，自动把仓库根目录加入 `sys.path`，支持：
  `--conf`、`--db-path`、`--dim`、`--trace-db`、`--no-trace`、`--retrieval-db`、`--reset`、`--json`；
- 默认初始化主库（`data/agentic.sqlite`）与追踪库（`data/logs/langsmith_traces.sqlite`），幂等可重复执行；
- `--reset` 会清空数据并在输出中列出实际删除的库文件。

### 3. CLI 子命令与交互命令

- 新增 `python -m src.agentic.cli init-db [--conf --db --dim --trace-db --no-trace --retrieval-db --reset --json]`；
- 交互终端新增 `/init-db`（自动 Tab 补全）；出于误删防护，交互终端内拒绝 `--reset`，提示改用命令行；
- `cmd_init_db` 复用 `_cfg(args)`，支持 `--db`、`--log-dir`、`--conf` 全局覆盖。

### 4. 测试、文档与归档

- `tests/test_init_db.py`（新增，6 用例）：新建主库/追踪库与 13 张业务表、向量维度写入 DDL、幂等重复执行、`--reset` 清空数据并删除库文件、`--no-trace`/`--retrieval-db` 可选库、拒绝删除目录、脚本子进程运行、CLI 子命令与交互 `--reset` 拦截、汇总格式。
- 文档：`docs/agentic/02-storage-schema.md` 新增「初始化 / 升级 / 重建数据库」；`docs/agentic.md`、`docs/agentic/03-cli-reference.md`、`README.md`、`README_EN.md` 增加首次建库说明。
- 版本记录：`update_record/0.1.0.10/UPDATE.md` 与本索引。

## 验证

- `pytest tests/test_init_db.py`：6 passed；全量单测 **114 passed, 6 failed**（6 个为既有真实模型 `deepseek-flash` 与 ragas 版本兼容失败，与本次无关）。
- 脚本端到端（临时目录）：首次执行创建主库 13 张表 + 追踪库 `runs` + 独立检索库 4 张表；重复执行显示「已存在·幂等校验」；`--reset --json` 正确删除旧库并重建。
- CLI：`init-db --conf <tmp> --no-trace`、`/init-db` 与 `/init-db --reset` 拦截均符合预期；`compileall` 通过。
