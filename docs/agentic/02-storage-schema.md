# 02 · 存储底座与表结构

> 系列文档：[返回使用主文档](../agentic.md)

默认路径 `~/.kat/db/agentic.sqlite`（用户配置根目录，可用 `KAT_HOME` 覆盖），由 `storage/schema.py` 的 `ddl()` 一次建好。一个文件内按前缀/职责模拟两套系统，同时内嵌 FTS5 与 sqlite-vec 虚拟表。

## Redis mock（`cache_*`，带 TTL）

| 表名 | 字段 | 用途 |
|---|---|---|
| `cache_kv` | `cache_key(PK), value, expires_at, created_at` | **精准缓存**：归一化 query 的 hash → 已生成答案；命中直接返回，免调 Agent |
| `cache_vec` | `id(PK), embedding float[512]` | **向量语义缓存索引**：存 query 向量，vec0 余弦 KNN |
| `cache_vec_meta` | `id(PK), query, query_hash, answer, hits_json, expires_at, created_at` | 与 `cache_vec.id` 对齐；相似度 ≥ 阈值（默认 0.92）且未过期时复用答案 |

## MySQL mock（业务表）

| 表名 | 字段 | 用途 |
|---|---|---|
| `conversations` | `id(PK), user_id, title, status, created_at, updated_at` | 会话主表，一次多轮对话的唯一标识 |
| `turns` | `id(PK), conversation_id, session_id, request_id, role, content, intent, rewritten_query, cache_hit, latency_ms, meta_json, created_at` | 短期对话记忆。仅在一轮问题得到最终答案后，由 `store.add_exchange()` 在同一事务内按 `user -> assistant` 顺序写入完整轮次；改写、摘要、工具循环等中间步骤不写此表 |
| `handoff_tickets` | `id(PK), ticket_id(UNIQUE), session_id, conversation_id, request_id, user_id, question, reason, status, meta_json, created_at` | 独立记录转人工工单与触发场景（`intent_handoff` / `tool_call`），不写入 `turns` 短期记忆 |
| `documents` | `doc_id(PK), title, source, owner_dept, acl_json, lang, content_hash, status, version, created_at, updated_at` | 知识文档台账与权限；`content_hash` 用于分钟级增量判重 |
| `chunks` | `chunk_id(PK), doc_id, seq, text, level, parent_chunk_id, fts_tokens, meta_json` | 分层切片正文：`level=0` 父块 / `level=1` 子块，Small-to-Big 靠 `parent_chunk_id`。**由 `retrieval.HybridStore` 定义** |
| `chunks_fts` | `chunk_id UNINDEXED, doc_id UNINDEXED, fts_tokens` (FTS5) | BM25 关键词召回，与 `chunks.fts_tokens` 同一分词口径。**复用底座** |
| `chunks_vec` | `chunk_id TEXT PRIMARY KEY, embedding float[512]` (vec0) | 切片向量的余弦 KNN 召回。**复用底座** |
| `ingest_jobs` | `job_id(PK), mode, status, docs_added, docs_updated, docs_deleted, error, started_at, finished_at` | 离线入库任务记录（T+1 全量 / 分钟级增量） |
| `memories` | `memory_id(PK), user_id, conversation_id, content, kind, importance, stability, difficulty, elapsed_days, last_review_at, next_review_at, repetition, retrievability, source, cited_count, last_cited_at, meta_json, created_at` | 长期记忆与艾宾浩斯保鲜字段；`cited_count` 记录被选入 Prompt 的引用次数，`last_cited_at` 记录最近被引用时间 |
| `maintenance_log` | `id(PK), action, affected, details_json, created_at` | 离线整理（衰减、遗忘淘汰、缓存清理）日志 |
| `tool_audit` | `id(PK), session_id, conversation_id, request_id, tool_name, arguments_json, result_summary, success, retries, latency_ms, created_at` | 每次工具调用的会话/请求 ID、参数、重试次数与耗时审计 |

> **检索能力全部内聚在 `src/agentic/retrieval/`**（原独立 `src/retrieval/` 已移除）：`documents / chunks / chunks_fts / chunks_vec` 四张表的 DDL 由 `retrieval/store.py` 的 `ddl()` 统一定义（`storage/schema.py` 直接拼接复用），BM25 + 向量召回 + RRF 融合由 `HybridStore.search_candidates()` 唯一实现，模型精排由 `retrieval/reranker.py` 提供。`LocalStore` 持有共享同一 SQLite 连接的 `HybridStore`（`store.hybrid`），`HybridRetriever` 只叠加权限过滤、模型精排、去重、Small-to-Big 等业务增强。

运行 `python -m src.agentic.cli tables` 可在终端打印上述逐表说明；`TABLE_DOCS` 字典是单一事实来源。

## 初始化 / 升级 / 重建数据库

工程**没有**单独的 `.sql` 文件，建表 DDL 以各 Store 的 `CREATE TABLE IF NOT EXISTS` 与迁移逻辑为唯一事实来源；
运行时会按配置路径自动建库（`LocalStore` → `~/.kat/db/agentic.sqlite`、`LocalTraceStore` → `~/.kat/logs/langsmith_traces.sqlite`），
所以首次使用即使不执行任何建库命令也能直接运行。

若希望在开始使用前显式把库建好（创建目录、建表、建索引、校验表结构），可使用以下任意一种入口，均**幂等**可重复执行：

```bash
# 1) 独立脚本（推荐首次拉取代码后执行；支持 --json / --dim / --db-path / --trace-db / --no-trace / --retrieval-db / --reset）
.venv/bin/python scripts/init_db.py
.venv/bin/python scripts/init_db.py --conf conf.yaml --json

# 2) CLI 子命令（等价；--conf 指定配置文件）
.venv/bin/python -m src.agentic.cli init-db
.venv/bin/python -m src.agentic.cli init-db --db data/demo.sqlite --dim 512

# 3) 交互终端内（不支持 --reset，避免会话中误删）
/init-db
```

| 库 | 默认路径 | 说明 |
|---|---|---|
| 主库 `agentic` | `~/.kat/db/agentic.sqlite`（`AGENTIC.db_path`） | 业务表 + Redis mock 缓存表 + 检索底座表（`documents/chunks/chunks_fts/chunks_vec`） |
| 追踪库 `traces` | `~/.kat/logs/langsmith_traces.sqlite`（`AGENTIC.langsmith.db_path`） | 本地 LangSmith 兼容 `runs` 表与索引 |
| 独立检索库 `retrieval`（可选） | 由 `--retrieval-db PATH` 指定 | 仅 `HybridStore` 单库模式使用（`documents/chunks/chunks_fts/chunks_vec`） |

注意：

- 已有库不会被覆盖，重复执行只补建缺失的表/索引/列（幂等升级）；
- 向量维度由 `AGENTIC.embed_dim`（默认 512）决定，已建库不会自动改维度，修改维度后需 `--reset` 重建；
- `--reset` 会先删除库文件及其 `-wal / -shm / -journal` 侧车文件再重建，**会清空全部数据**；仅命令行脚本/子命令支持，交互终端内会被拒绝。

## 替换真实 Redis / MySQL

`LocalStore` 封装了全部读写；把 `cache_*` 相关方法换成真实 Redis 客户端、把业务表方法换成 SQLAlchemy/MySQL 即可，上层模块无需改动。
