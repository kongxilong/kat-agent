# 04 · 会话目录、切换、运行日志与 token 账本

> 系列文档：[返回使用主文档](../agentic.md)

## 会话目录（三来源综合）

会话列表不再只看日志文件夹，而是由 `sessions.py` 的 `discover_sessions` **综合三处来源**按 `session_id` 归并（当前会话始终排第 1，其余按「有 SQLite 真实交互优先 + 时间倒序」）：

- **真实交互优先**：SQLite `turns` / `memories` / `tool_audit` 中有记录的会话排在纯日志会话之前，避免测试或脚本产生的仅日志目录挤掉用户上次对话。
- **活跃时间可信度**：SQLite 会话取 `updated_at`；纯日志会话取 `agentic_events.jsonl` / `agent_io.jsonl` **最后一条记录的时间戳**（而非目录 mtime），因此目录被触碰不会虚增活跃时间；展示统一为本地时间 `YYYY-MM-DD HH:MM:SS`。

| 来源 | 数据位置 | 说明 |
| --- | --- | --- |
| 当前会话 | CLI 进程中的 `session_id` / `conversation_id` | 即使尚未提问落库或写日志也可见 |
| SQLite 记忆 | `conversations` / `turns` / `memories` / `tool_audit`（`LocalStore.list_sessions()`）；转人工另见 `handoff_tickets` | 统计轮次数、长期记忆数、工具调用数，并还原 `conversation_id` 与标题 |
| 运行日志 | `<log_dir>/<session_id>/` | 兼容日志被清理但记忆仍在、或只有日志没有记忆的会话 |

`/sessions` 每条记录展示来源标签、轮次/记忆数、业务会话 `conversation_id` 与日志目录；`--source all|current|memory|log` 可过滤。脚本化查询用 `sessions` 子命令（支持 `--json`、`--source`、`--user-id`）：

```bash
.venv/bin/python -m src.agentic.cli sessions --json
.venv/bin/python -m src.agentic.cli sessions --source memory
```

`/session <id>` 与 `/switch <id>` 支持 `/sessions` 列表序号、`session_id`、`conversation_id` 或唯一前缀；切换时会同步恢复该会话的 `conversation_id`（当业务对话与进程会话分离时也能正确续接历史记忆），并把全局日志器切到对应目录。若目标 ID 不在目录中，则按全新会话处理。

## 按 session 分目录日志

默认 `AGENTIC.log_per_session: true`，每个 session 的日志单独存放在 `<log_dir>/<session_id>/agentic.log` 与 `agentic_events.jsonl`（目录名自动做安全净化，避免路径穿越）。启动终端或 `/new`、`/session <id>`、`/switch <id>` 切换会话时，全局日志器同步切到该会话目录，后续提问的事件只写入对应目录。

```bash
find ~/.kat/logs -maxdepth 2 -type f | sort
# ~/.kat/logs/sess_customer_01/agentic.log
# ~/.kat/logs/sess_customer_01/agentic_events.jsonl

.venv/bin/python -m src.agentic.cli logs --session-id sess_customer_01 --json
.venv/bin/python -m src.agentic.cli logs --all --limit 30
.venv/bin/python -m src.agentic.cli --no-log-per-session ...   # 关闭分会话目录
```

关闭分会话目录：`AGENTIC.log_per_session: false` 或环境变量 `KAT_AGENTIC_LOG_PER_SESSION=0`。

## 启动时的会话选择

进入交互终端时（未显式指定 `--session-id` / `--resume`、且不是非 TTY 管道输入），会先用综合会话目录按**真实交互优先 + 时间倒序**自动筛选并分组展示最多 10 个已有会话：

- **最近 3 次会话**（上次对话优先，第 1 条标注 `← 上次会话`）：自动突出上次及最近两次对话，无需自己翻找；
- **其他最近 7 次会话**：额外可选的更早历史会话。

```
[session] 发现 12 个已有会话（当前 / SQLite 记忆 / 日志），按最近活跃时间倒序：
  ── 最近 3 次会话（上次对话优先）──
   1. sess_customer_01  ← 上次会话  (来源:记忆+日志 | turns=6 | memories=2 | 最近活跃=2026-12-30 20:15:00 | ...)
   2. sess_demo_02                 (来源:记忆 | turns=2 | memories=1 | 最近活跃=2026-12-30 19:40:00 | ...)
   3. sess_old_log                 (来源:日志 | 最近活跃=2026-12-30 18:30:00 | ...)
  ── 其他最近 7 次会话 ──
   4. sess_earlier_01              (来源:记忆 | ...)
   ...
  10. sess_earlier_07              (来源:日志 | ...)
  直接回车 = 续接上次会话（第 1 条）；n / new = 新建会话；也可输入序号、session_id 或 conversation_id
选择会话 [1]:
```

直接回车默认续接上次对话（第 1 条）；输入 `n`/`new` 新建会话；输入序号（1–10）或 `session_id` / `conversation_id` 续接指定会话（同步恢复 `conversation_id` 与日志目录）。脚本化运行可用 `--resume <id>` 直接续接，或 `--no-session-select` 跳过询问直接新建。

## 会话 / 请求标识分层设计

| 标识 | 粒度 | 生成时机 | 作用 |
|---|---|---|---|
| `session_id` | 一次 CLI 进程 / API 连接会话 | `repl` 启动、`chat`/`demo`/`evaluate` 每次调用（可由 `--session-id` 指定） | 日志顶层字段，区分不同次 CLI 会话；默认同时作为 `conversation_id` |
| `conversation_id` | 业务层多轮对话 / 记忆范围 | 未显式指定时默认等于 `session_id` | `conversations` / `turns` 的业务主键；显式 `--conversation-id` 可在**新会话续接旧对话**，此时与 `session_id` 分离 |
| `request_id` | 会话内每次用户输入 / 单次请求 | `repl` 每轮输入、`chat` 每次调用、`demo` 每个问题、`evaluate` 每个样本 | 贯穿 query→路由→缓存→记忆→Agent→落库全链路；写入 `turns` / `tool_audit` 与每条日志事件 |
| `run_id` | Agent 运行时一次 LangGraph 闭环 | `EventReporter` 创建时默认取 `request_id` | Harness 执行与 checkpointer `thread_id`；默认与 `request_id` 1:1，同请求内多次运行可显式分离而共享 `request_id` |

- **概念关系**：`conversation_id` 与 `session_id` 语义不同（业务记忆 vs 进程会话），但 CLI 默认 1:1；`run_id` 与 `request_id` 语义不同（Agent 执行 vs 用户请求），默认 1:1。
- **CLI 交互**：`repl` 启动打印 `session_id` 与当前日志目录（`/sessions` 综合当前会话 + SQLite 记忆 + 日志目录列出会话，`/session <id>` 或 `/switch <id>` 切换续接，同时还原 `conversation_id`；`/new` 开启新会话；直接输入 `exit`/`quit` 或 `/exit`/`/quit` 退出）；每轮回答打印 `request=req_...`。
- **关联方式**：`logs --session-id <sid>` 看一次会话所有请求，`logs --request-id <rid>` 看单次请求完整执行轨迹；`store.get_turns_by_request(rid)` / `store.get_tool_audit_by_request(rid)` 可把日志与数据库轮次、工具审计对齐。旧库打开时自动补 `session_id` / `request_id` 列与索引。

## 运行日志与 `session_id` 覆盖

`observability.py` 通过 ContextVar 传递 `EventReporter`，在 query 接收、意图路由、语义缓存、记忆加载、LLM 执行/失败/fallback、工具批次与单次调用（含重试/超时）、token 窗口压缩（工具预览/轮次截断/历史摘要）、检索、CRAG 自反思、中断与最终结果等关键位置统一发射事件。

- 文本日志 `~/.kat/logs/<session_id>/agentic.log` 与结构化事件 `~/.kat/logs/<session_id>/agentic_events.jsonl`（每行带 `session_id/conversation_id/request_id/run_id/step/ts/data`）。
- **所有日志行均显式带 `session_id=`**（结构化事件同时写入顶层字段与 `data`，运行期的 stdlib / 第三方库 warning 也通过桥接处理器写入当前会话日志并带 `session_id`）；`EventReporter` / `make_reporter` 未传 `session_id` 时自动生成，不会出现空值。
- `log_*` 配置项与 `--log-level / --log-dir / --log-json / --log-console / --no-log / --no-log-per-session` 控制输出；`logs` 子命令（交互终端内 `/logs`，默认按当前 `session_id` 过滤，`--all` 汇总所有会话）支持按 `--session-id / --conversation-id / --request-id / --run-id / --name` 过滤。

```python
from src.agentic.harness import Spinner
from src.agentic.observability import EventReporter, configure_logging

configure_logging(cfg)
with Spinner(enabled=cfg.spinner) as sp:
    rep = EventReporter(progress=sp.on_event)
    resp = pipe.handle("年假怎么申请？", reporter=rep)
    print([e.name for e in rep.events])
```

## Token 用量账本（`/stat`）

参考 Claude Code 的按会话 usage 账本设计，`usage.py` 在**每次模型调用完成后**追加一条 JSON 到 `<log_dir>/<session_id>/usage.jsonl`（关闭分会话目录时为 `<log_dir>/usage.jsonl`），包含 `session_id / conversation_id / request_id / model / input_tokens / output_tokens / total_tokens / cache_read_tokens / cache_creation_tokens / latency_ms / source`；同时发射 `llm_usage` 运行事件，可在 `/logs` 中查看。

token 优先取 API 返回的精确 `usage_metadata` / `token_usage`，缺失时按中英混合口径估算并标注 `source=estimated`，因此离线 Mock 模型也可完整统计。

`/stat` 按会话读取并合计这些本地记录，展示当前模型、调用次数（区分 API 精确 / 估算）、输入/输出/总 token、缓存 token、分模型明细与账本路径；`--all` 跨 session 汇总，`--recent N` 显示最近 N 次调用明细，`--json` 输出结构化数据。详见 [05-model-and-fallback.md](05-model-and-fallback.md)。

## 完整 LLM / 工具 I/O 落盘（`agent_io.jsonl`）

`agentic.log` / `agentic_events.jsonl` 中的字段默认按 `log_preview_chars`（500 字）做预览截断；为便于排查消息组装、工具入参与响应，另在同一会话目录写入**不做截断**的 `agent_io.jsonl`（关闭分会话目录时为 `<log_dir>/agent_io.jsonl`），每条记录带 `seq / ts / session_id / conversation_id / request_id / run_id / step / phase / kind`：

| `kind` | 内容 |
| --- | --- |
| `agent_input` | 本次 Agent 运行的 query、初始 `messages`（system prompt 含技能目录 + history + 最新 query）、`tool_schemas`（含 `load_skill`/`recall_memory`）、预算与权限模式 |
| `llm_input` | 每次模型调用前的完整 `messages`（含前序 assistant `tool_calls`、`tool` 观测与 `<system-reminder>` 注入）与工具 schema |
| `context_injected` | 渐进式披露注入记录：本批 `load_skill` / `recall_memory` 产生的 system-reminder 内容与字符数 |
| `llm_output` | 模型完整响应：`content / tool_calls / usage / latency_ms` |
| `llm_error` | 模型调用异常（含 `error_type`） |
| `tool_batch_before` / `tool_batch_after` | 工具批次入参（`tool_call_id`、工具名与参数）及执行结果映射 |
| `tool_before` / `tool_after` / `tool_error` | 单次工具执行前后完整入参、结果、重试与耗时 |
| `agent_output` | 最终回答与完整 `messages` |

事件流中附有 `io_seq` / `io_file` 可直接关联到完整记录。查看方式：

```bash
.venv/bin/python -m src.agentic.cli logs --io --limit 10
.venv/bin/python -m src.agentic.cli logs --io --kind llm_input --json
.venv/bin/python -m src.agentic.cli logs --io --kind tool_before --all --limit 20
```

交互终端内同样可用 `/logs --io`、`/logs --io --kind llm_output --json`。Python API：`from src.agentic import load_io_records, record_io`。

## SQLite 查询日志（`agent_db.jsonl`）

所有本地 SQLite 连接（`LocalStore` 主业务库、`HybridStore` 独立检索库、`LocalTraceStore` 追踪库）都经轻量连接代理记录查询，不改动业务 SQL 与 `sqlite3.Row` 行为。每次 `execute / executemany / executescript` 产生两条记录，通过 `query_id` 配对，落在同一会话目录的 `agent_db.jsonl`（关闭分会话目录时为 `<log_dir>/agent_db.jsonl`）：

| `kind` | 内容 |
| --- | --- |
| `db_query_before` | 查询前：`sql`、绑定 `params`、`op`、`db` / `db_path`、`query_id` |
| `db_query_result` | 查询后：`rows`（返回行，sqlite3.Row 转 dict）、`row_count`、`duration_ms`、`lastrowid`、`truncated`、`error` |

默认跳过 `PRAGMA / CREATE / ALTER / DROP / BEGIN / COMMIT` 等连接管理与 DDL 语句，避免启动噪音；向量 blob 只记录 `<bytes len=N>`，超长文本与超大结果集按配置截断，日志写盘失败不影响主链路。查看方式：

```bash
.venv/bin/python -m src.agentic.cli logs --db-log --limit 20
.venv/bin/python -m src.agentic.cli logs --db-log --sql "SELECT COUNT(*) FROM turns" --json
```

交互终端下 `/logs --db-log` 默认只看当前会话；加 `--all` 跨会话汇总、`--limit` 控制条数、`--sql` 按 SQL 或参数关键词过滤。配置（`conf.yaml` 的 `AGENTIC` 节或环境变量）：

- `db_query_log_enabled` / `KAT_AGENTIC_DB_QUERY_LOG_ENABLED`：总开关，默认 `true`；
- `db_query_log_max_rows` / `KAT_AGENTIC_DB_QUERY_LOG_MAX_ROWS`：单次最多记录的返回行数（默认 50）；
- `db_query_log_max_chars` / `KAT_AGENTIC_DB_QUERY_LOG_MAX_CHARS`：单字段最大字符数（默认 2000）；
- `db_query_log_include_ddl` / `KAT_AGENTIC_DB_QUERY_LOG_INCLUDE_DDL`：是否记录 PRAGMA/DDL（默认 `false`）。
