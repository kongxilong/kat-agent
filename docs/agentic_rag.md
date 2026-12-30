# Kat Agentic RAG 智能客服平台使用文档

面向内部知识答疑与智能客服场景，从 0 到 1 搭建的通用 Agentic RAG 平台。全部代码在 `src/agentic/`，**新增独立包，不改动旧的 `cli/`、`src/core/`、`src/agents/`**。

平台具备两种用法：
1. **Agentic RAG 客服**：启用意图路由、语义缓存、多轮改写、分层记忆、知识检索与 CRAG，通过 `AgenticPipeline` 一条链跑通；
2. **通用 Agent**：只用 `AgentRuntime` + 任意 SKILL.md + 注册的本地/MCP Tools，跑与客服无关的任务（不自动生成 tool，不做周期性 tool 校验增强）。

---

## 1. 架构与模块

| 模块 | 文件 | 职责 | 对应项目责任 |
|---|---|---|---|
| 配置 | `config.py` | 读取 `conf.yaml` 的 `AGENTIC` 段与环境变量，LLM 可插拔 | — |
| LLM 适配 | `llm.py` | `ChatModel` 协议；配了真实模型走 ChatOpenAI，否则离线 `MockChatModel` | 2 |
| 存储底座 | `storage/` | 单 SQLite 分表模拟 Redis + MySQL，内嵌 FTS5/vec0 | 1/2/3/4 |
| 意图路由 | `router/` | 规则 + 精准/向量语义缓存 + 小模型分类；多轮改写 | 1 |
| Agent Harness | `harness/` | LangGraph StateGraph ReAct 闭环、Top-K 动态加载、Tool 注册与重试 | 2 |
| 记忆系统 | `memory/` | 短期会话 + 长期记忆、艾宾浩斯保鲜、离线整理、上下文预算 | 3 |
| 知识链路 | `knowledge/` | 离线 Dump、混合检索、RRF、Small-to-Big、CRAG | 3/4 |

请求链路（客服模式）：

```
用户问题
  -> 意图路由（规则 / 精准缓存 / 向量语义缓存 / 小模型分类）
       ├─ chitchat -> 轻量寒暄应答
       ├─ handoff  -> 创建人工工单
       └─ qa
            ├─ 命中语义缓存 -> 直接返回答案
            └─ 多轮改写 -> 分层记忆+上下文预算 -> 通用 ReAct Harness
                 -> 动态加载 Top-K Skills/Tools/Memory
                 -> knowledge_search / crag_reflect / query_order ...
                 -> 写回会话、长期记忆、语义缓存
```

---

## 2. 建了什么表（单 SQLite 文件）

默认路径 `data/agentic.sqlite`，由 `storage/schema.py` 的 `ddl()` 一次建好。一个文件内按前缀/职责模拟两套系统，同时内嵌 FTS5 与 sqlite-vec 虚拟表。

### 2.1 Redis mock（`cache_*`，带 TTL）

| 表名 | 字段 | 用途 |
|---|---|---|
| `cache_kv` | `cache_key(PK), value, expires_at, created_at` | **精准缓存**：归一化 query 的 hash → 已生成答案；命中直接返回，免调 Agent |
| `cache_vec` | `id(PK), embedding float[512]` | **向量语义缓存索引**：存 query 向量，vec0 余弦 KNN |
| `cache_vec_meta` | `id(PK), query, query_hash, answer, hits_json, expires_at, created_at` | 与 `cache_vec.id` 对齐；相似度 ≥ 阈值（默认 0.92）且未过期时复用答案 |

### 2.2 MySQL mock（业务表）

| 表名 | 字段 | 用途 |
|---|---|---|
| `conversations` | `id(PK), user_id, title, status, created_at, updated_at` | 会话主表，一次多轮对话的唯一标识 |
| `turns` | `id(PK), conversation_id, session_id, request_id, role, content, intent, rewritten_query, cache_hit, latency_ms, meta_json, created_at` | 每轮输入/回答、所属会话/请求 ID、意图分类、改写结果、缓存命中与耗时 |
| `documents` | `doc_id(PK), title, source, owner_dept, acl_json, lang, content_hash, status, version, created_at, updated_at` | 知识文档台账与权限；`content_hash` 用于分钟级增量判重 |
| `chunks` | `chunk_id(PK), doc_id, seq, text, level, parent_chunk_id, fts_tokens, meta_json` | 分层切片正文：`level=0` 父块 / `level=1` 子块，Small-to-Big 靠 `parent_chunk_id`。**由 `retrieval.HybridStore` 定义** |
| `chunks_fts` | `chunk_id UNINDEXED, doc_id UNINDEXED, fts_tokens` (FTS5) | BM25 关键词召回，与 `chunks.fts_tokens` 同一分词口径。**复用底座** |
| `chunks_vec` | `chunk_id TEXT PRIMARY KEY, embedding float[512]` (vec0) | 切片向量的余弦 KNN 召回。**复用底座** |

> **检索能力全部内聚在 `src/agentic/retrieval/`**（原独立 `src/retrieval/` 已移除）：`documents / chunks / chunks_fts / chunks_vec` 四张表的 DDL 由 `retrieval/store.py` 的 `ddl()` 统一定义（`storage/schema.py` 直接拼接复用），BM25 + 向量召回 + RRF 融合由 `HybridStore.search_candidates()` 唯一实现，模型精排由 `retrieval/reranker.py` 提供。`LocalStore` 持有共享同一 SQLite 连接的 `HybridStore`（`store.hybrid`），`HybridRetriever` 只叠加权限过滤、模型精排、去重、Small-to-Big 等业务增强。
| `ingest_jobs` | `job_id(PK), mode, status, docs_added, docs_updated, docs_deleted, error, started_at, finished_at` | 离线入库任务记录（T+1 全量 / 分钟级增量） |
| `memories` | `memory_id(PK), user_id, conversation_id, content, kind, importance, stability, difficulty, elapsed_days, last_review_at, next_review_at, repetition, retrievability, source, meta_json, created_at` | 长期记忆与艾宾浩斯保鲜字段 |
| `maintenance_log` | `id(PK), action, affected, details_json, created_at` | 离线整理（衰减、遗忘淘汰、缓存清理）日志 |
| `tool_audit` | `id(PK), session_id, conversation_id, request_id, tool_name, arguments_json, result_summary, success, retries, latency_ms, created_at` | 每次工具调用的会话/请求 ID、参数、重试次数与耗时审计 |

运行 `python -m src.agentic.cli tables` 可在终端打印上述逐表说明；`TABLE_DOCS` 字典是单一事实来源。

> **替换真实 Redis / MySQL**：`LocalStore` 封装了全部读写；把 `cache_*` 相关方法换成真实 Redis 客户端、把业务表方法换成 SQLAlchemy/MySQL 即可，上层模块无需改动。

---

## 3. 快速使用

### 3.1 配置 LLM（可选）

在 `conf.yaml` 增加（或用环境变量 `KAT_AGENTIC_BASE_URL` / `KAT_AGENTIC_API_KEY` / `KAT_AGENTIC_MODEL`）：

```yaml
AGENTIC:
  db_path: data/agentic.sqlite
  skills_dir: example/agentic/skills
  embed_model: BAAI/bge-small-zh-v1.5
  embed_dim: 512
  max_steps: 8
  top_k_skills: 3
  top_k_memories: 5
  # LLM 容错：主模型限流/失败时循环尝试 backup 模型
  tool_parallel: true
  tool_timeout: 30.0
  tool_retry_max: 3
  tool_retry_backoff: 0.5
  # token 窗口与上下文压缩（可按模型覆盖）
  token_window: 20000
  model_token_windows:
    your-model: 20000
    backup-model: 16000
  context_recent_turns: 6
  context_preview_after_turns: 4
  context_tool_preview_chars: 2000
  context_summary_trigger_turns: 5
  context_summary_enabled: true
  context_check_after_llm: true
  rerank_enabled: true
  rerank_model: Xenova/ms-marco-MiniLM-L-6-v2
  rerank_weight: 0.05
  semantic_cache_threshold: 0.92
  cache_ttl_seconds: 1800
  LLM:
    base_url: https://your-openai-compatible-endpoint/v1
    api_key: your-key
    model: your-model
    temperature: 0.2
    fallback_retries: 3          # 主备模型循环尝试总次数
    retry_backoff: 0.5           # 退避基数（指数退避 0.5, 1, 2, ... 秒）
    fallbacks:                   # 备用模型列表，可各自覆盖 base_url/api_key/model
      - model: backup-model
        base_url: https://backup-endpoint/v1
        api_key: backup-key
```

未配置 `LLM` 时自动使用离线 `MockChatModel`，可无密钥跑通全链路与 demo。完整参数及对应环境变量（`KAT_AGENTIC_*`）见 `src/agentic/config.py`。

### 3.2 交互终端与命令行

**默认入口：不带任何子命令直接进入多轮会话终端**（交互体验对齐 `cli/cli.py`）：

```bash
.venv/bin/python -m src.agentic.cli
.venv/bin/python -m src.agentic.cli --resume sess_customer_01 --user-id u1 --no-spinner
.venv/bin/python -m src.agentic.cli --session-id sess_customer_01 --no-session-select
```

启动后先展示已有会话供选择**续接旧会话或新建**，随后显示 `session_id / conversation_id / user_id` 与 `>>> ` 提示符；**直接输入自然语言问题即进入多轮会话**（每轮提问生成独立 `request_id`，携带指代消解、语义缓存与分层记忆）。Agent 管道在首次提问时懒加载，模型未就绪时仍可使用 `/skills` 等命令。

其他能力统一通过 `/cmd [参数]` 调用，参数与同名子命令完全一致：

| 分类 | 命令 | 说明 |
| --- | --- | --- |
| 会话 | `/help`、`exit`、`quit`、`/exit`、`/quit` | 帮助 / 退出（`exit`/`quit` 无需斜杠） |
| 会话 | `/sessions [--source ...]`、`/session [id]`、`/switch <id>`、`/new`、`/config` | 综合列出/切换会话、开启新会话、查看当前配置与标识 |
| 模型与统计 | `/model [名称]`、`/stat [--all --recent N --json]` | 查看/切换当前配置的可选模型；查看当前 session 模型与 token 消耗合计 |
| 查询 | `/chat <问题>` | 等价于直接输入问题 |
| 查询 | `/search`、`/logs` | 直接检索、查看运行日志（`/logs` 默认只看当前会话，`--all` 汇总全部） |
| 可观测 | `/traces` | 本地 LangSmith 兼容 Run 树（`/traces --serve` 打开本地 Web UI，默认只看当前会话） |
| 运维 | `/skills`、`/tables`、`/stats` | skills / 表结构 / 库统计 |
| 运维 | `/ingest`、`/maintain`、`/demo` | 知识入库、记忆整理、端到端演示 |
| 评测 | `/benchmark`、`/evaluate` | BEIR 基准、RAG 评测 |

示例：

```
>>> 年假怎么申请？
>>> 那要提前几天提交？
>>> /skills
>>> /search "报销流程" --top-k 3 --no-rerank
>>> /logs --name llm_start --limit 5
>>> /logs --all --limit 10  # 汇总所有会话日志
>>> /traces                 # 查看本会话的本地 Run 调用树
>>> /traces --serve         # 启动本地 Web UI（http://127.0.0.1:1985）
>>> /sessions               # 综合列出：当前会话 + SQLite 记忆会话 + 日志目录
>>> /sessions --source memory  # 只看 SQLite 记忆中已有轮次/长期记忆的会话
>>> /new                    # 开启新会话（自动切换日志目录）
>>> /session 2              # 按 /sessions 列表序号切回旧会话
>>> /switch sess_customer_01  # 或按 session_id / conversation_id 直接切换
>>> /model                  # 查看 conf.yaml 中的可选模型与当前生效模型
>>> /model BASIC_MODEL      # 在当前会话切换到指定模型（下次提问生效）
>>> /stat                   # 查看当前 session 的模型与 token 消耗合计
>>> /stat --recent 5        # 附带最近 5 次模型调用明细
>>> exit                    # 直接输入 exit / quit 退出，无需 / 前缀
```

#### 会话目录、切换与按 session 分目录日志

会话列表不再只看日志文件夹，而是由 `sessions.py` 的 `discover_sessions` **综合三处来源**按 `session_id` 归并（当前会话始终排第 1，其余按最近活跃时间排序）：

| 来源 | 数据位置 | 说明 |
| --- | --- | --- |
| 当前会话 | CLI 进程中的 `session_id` / `conversation_id` | 即使尚未提问落库或写日志也可见 |
| SQLite 记忆 | `conversations` / `turns` / `memories` / `tool_audit`（`LocalStore.list_sessions()`） | 统计轮次数、长期记忆数、工具调用数，并还原 `conversation_id` 与标题 |
| 运行日志 | `<log_dir>/<session_id>/` | 兼容日志被清理但记忆仍在、或只有日志没有记忆的会话 |

`/sessions` 每条记录展示来源标签、轮次/记忆数、业务会话 `conversation_id` 与日志目录；`--source all|current|memory|log` 可过滤。脚本化查询用 `sessions` 子命令（支持 `--json`、`--source`、`--user-id`）：

```bash
.venv/bin/python -m src.agentic.cli sessions --json
.venv/bin/python -m src.agentic.cli sessions --source memory
```

`/session <id>` 与 `/switch <id>` 支持 `/sessions` 列表序号、`session_id`、`conversation_id` 或唯一前缀；切换时会同步恢复该会话的 `conversation_id`（当业务对话与进程会话分离时也能正确续接历史记忆），并把全局日志器切到对应目录。若目标 ID 不在目录中，则按全新会话处理。

默认 `AGENTIC.log_per_session: true`，每个 session 的日志单独存放在 `<log_dir>/<session_id>/agentic.log` 与 `agentic_events.jsonl`（目录名自动做安全净化，避免路径穿越）。启动终端或 `/new`、`/session <id>`、`/switch <id>` 切换会话时，全局日志器同步切到该会话目录，后续提问的事件只写入对应目录。

```bash
# 查看日志目录结构
find data/logs -maxdepth 2 -type f | sort
# data/logs/sess_customer_01/agentic.log
# data/logs/sess_customer_01/agentic_events.jsonl

# 命令行查看指定会话 / 汇总所有会话
.venv/bin/python -m src.agentic.cli logs --session-id sess_customer_01 --json
.venv/bin/python -m src.agentic.cli logs --all --limit 30

# 关闭分会话目录，使用旧的扁平目录 data/logs/
.venv/bin/python -m src.agentic.cli --no-log-per-session ...
```

关闭分会话目录：`AGENTIC.log_per_session: false` 或环境变量 `KAT_AGENTIC_LOG_PER_SESSION=0`。

#### 启动时的会话选择

进入交互终端时（未显式指定 `--session-id` / `--resume`、且不是非 TTY 管道输入），会先用综合会话目录列出最近 10 个已有会话：

```
[session] 发现 3 个已有会话（当前 / SQLite 记忆 / 日志），选择继续或新建：
   1. sess_customer_01 *  (来源:记忆+日志 | turns=6 | memories=2 | conv=conv_order | ...)
   2. sess_demo_02        (来源:记忆 | turns=2 | memories=1 | ...)
   3. sess_old_log        (来源:日志 | ...)
  n / new / 直接回车 = 新建会话；也可输入 session_id 或 conversation_id
选择会话 [n]:
```

输入序号或 `session_id` / `conversation_id` 即续接该会话（同步恢复 `conversation_id` 与日志目录）；回车或 `n`/`new` 新建会话。脚本化运行可用 `--resume <id>` 直接续接，或 `--no-session-select` 跳过询问直接新建。

#### 模型查看与 token 用量统计

`/model` 列出当前配置的可选模型（`conf.yaml` 顶层 `*_MODEL` 槽位、`AGENTIC.LLM` 主模型与 `fallbacks`），并标明当前生效模型；`/model <槽位名或模型名>` 可在当前会话切换实际调用模型（`/model mock` 切回离线模型，下次提问生效）。API Key 只显示「已配置/未配置」，绝不回显。

参考 Claude Code 的按会话 usage 账本设计，`usage.py` 在**每次模型调用完成后**追加一条 JSON 到 `<log_dir>/<session_id>/usage.jsonl`（关闭分会话目录时为 `<log_dir>/usage.jsonl`），包含 `session_id / conversation_id / request_id / model / input_tokens / output_tokens / total_tokens / cache_read_tokens / cache_creation_tokens / latency_ms / source`；同时发射 `llm_usage` 运行事件，可在 `/logs` 中查看。token 优先取 API 返回的精确 `usage_metadata` / `token_usage`，缺失时按中英混合口径估算并标注 `source=estimated`，因此离线 Mock 模型也可完整统计。

`/stat` 按会话读取并合计这些本地记录，展示当前模型、调用次数（区分 API 精确 / 估算）、输入/输出/总 token、缓存 token、分模型明细与账本路径；`--all` 跨 session 汇总，`--recent N` 显示最近 N 次调用明细，`--json` 输出结构化数据。也可脱离交互终端调用：

```bash
.venv/bin/python -m src.agentic.cli model --json
.venv/bin/python -m src.agentic.cli stat --json
.venv/bin/python -m src.agentic.cli stat --all --recent 10
```

#### 工具权限与审批（对齐 Claude Code）

工具真正执行前由 `PermissionManager.check` 统一校验；判定为 `ask` 时，交互终端会暂停 Spinner 并提示：

```
[工具审批] 工具 create_ticket 需要确认（mode=default）
  参数: {"question": "...", "user_id": "default"}
  允许本次 [y] / 本会话始终允许 [a] / 拒绝 [n]:
```

用户选择后 harness 在**当前 LangGraph 闭环内继续执行**（批准则执行工具，拒绝则把 `permission_denied` 作为工具结果反馈给 LLM 继续推理），不会从头重跑。非交互场景没有审批通道时，`ask` 一律按拒绝处理。

| 模式 | allow | ask | deny |
| --- | --- | --- | --- |
| `default` | 只读工具（检索/自反思/订单查询） | 其余工具 | 无 |
| `auto` | `*` | 无 | 无 |
| `plan` | 只读工具 | 无 | `*` |
| `ask` | 无 | `*` | 无 |
| `deny` | 无 | 无 | `*` |

在模式之上还支持 `allow / ask / deny` 自定义工具组（支持 `*`、`create_*` 等通配符；具体度优先，同级 `deny > ask > allow`），可在 `conf.yaml` 的 `AGENTIC.permissions` 配置，或在终端用 `/permissions` 热切换：

```
>>> /permissions                     # 查看当前模式、所有模式的工具清单与自定义规则
>>> /permissions mode auto           # 切换模式
>>> /permissions deny create_ticket  # 追加拒绝规则
>>> /permissions ask create_*        # 追加询问规则
>>> /permissions allow query_order   # 追加放行规则
>>> /permissions remove deny create_ticket
>>> /permissions test create_ticket  # 查看某工具当前判定
>>> /permissions reset               # 清空自定义规则与会话内始终允许记录
```

启动参数 `--permission-mode auto` 或环境变量 `KAT_AGENTIC_PERMISSION_MODE` 也可指定模式；事件流中新增 `permission_allowed / permission_request / permission_approval / permission_denied` 便于审计。

原有子命令仍保留，供脚本化 / 自动化调用（`repl` 与默认入口等价）：

```bash
# 一键演示：入库 + 闲聊/问答/多轮改写/缓存命中/转人工/订单查询
.venv/bin/python -m src.agentic.cli demo

# 离线知识入库（目录 / 单文件 / .jsonl；incremental 按 hash 跳过未变文档，full 删除消失文档）
.venv/bin/python -m src.agentic.cli ingest example/agentic/knowledge --mode full
.venv/bin/python -m src.agentic.cli ingest my_docs.jsonl --mode incremental --hyde

# 单轮问答
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？" --conversation-id c1 --user-id u1

# 多轮交互（支持指代消解、语义缓存、记忆积累）
.venv/bin/python -m src.agentic.cli repl --conversation-id c1

# 离线记忆整理（艾宾浩斯衰减 + 遗忘淘汰 + 过期缓存清理）
.venv/bin/python -m src.agentic.cli maintain

# 直接检索知识库（叠加模型精排，--no-rerank 关闭）
.venv/bin/python -m src.agentic.cli search "年假怎么申请？" --top-k 5
.venv/bin/python -m src.agentic.cli search "年假怎么申请？" --no-rerank

# BEIR 自动化基准测试
.venv/bin/python -m src.agentic.cli benchmark --dataset scifact --db data/beir_scifact.sqlite
.venv/bin/python -m src.agentic.cli benchmark --dataset scifact --db data/beir_scifact.sqlite --skip-ingest

# 查看 skills / 表结构 / 库统计
.venv/bin/python -m src.agentic.cli skills
.venv/bin/python -m src.agentic.cli tables
.venv/bin/python -m src.agentic.cli stats

# 独立检索引擎入口（拆分/入库/检索/BEIR，详见 docs/retrieval.md）
.venv/bin/python -m src.agentic.retrieval.cli add example/retrieval/sample.md --db data/my_kb.sqlite

# RAG 评测：MRR/Recall@K 过程指标 + RAGAS 结果指标（详见 docs/evaluation.md）
.venv/bin/python -m src.agentic.cli evaluate example/evaluation/samples.jsonl --mode pipeline --quality auto
.venv/bin/python -m src.agentic.cli evaluate example/evaluation/samples.jsonl --mode retrieval --quality none

# 查看 Agent 结构化运行日志（query / LLM / tool calling / 窗口截断等关键位置）
.venv/bin/python -m src.agentic.cli logs --limit 30
.venv/bin/python -m src.agentic.cli logs --name context_compress --json
.venv/bin/python -m src.agentic.cli logs --session-id sess_xxx --json   # 只看某次会话
.venv/bin/python -m src.agentic.cli logs --request-id req_xxx --json   # 只看某次请求

# 显式指定会话 ID；repl 每轮输入自动生成独立 request_id
.venv/bin/python -m src.agentic.cli repl --session-id sess_customer_01
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？" --session-id sess_customer_01

# 全局运行控制：关闭 spinner / 调整日志级别与目录
.venv/bin/python -m src.agentic.cli --no-spinner --log-level DEBUG --log-dir data/logs chat "年假怎么申请？"
```

### 3.3 Python API

```python
from src.agentic import AgenticConfig, LocalStore, AgenticPipeline, KnowledgeIngestor

cfg = AgenticConfig.load()
with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
    # 离线入库（权限 + 分层切片 + HyDE）
    KnowledgeIngestor(cfg, store).ingest_dir("example/agentic/knowledge", mode="full")

    pipe = AgenticPipeline(cfg, store=store)
    r1 = pipe.handle("年假怎么申请？", conversation_id="c1", user_id="u1")
    r2 = pipe.handle("那要提前几天提交？", conversation_id="c1", user_id="u1")
    print(r1.intent, r1.route_reason, r1.answer)
    print(r2.rewritten_query, r2.answer)
```

### 3.4 本地 LangSmith 可观测（数据不出本机）

默认启用 **LangSmith 兼容的本地 Run 追踪**：通过 LangChain 回调 + 显式 LLM Span 采集
`chain / llm / tool / retriever` 的完整调用树，按 LangSmith Run 数据模型
（`run_id / parent_run_id / run_type / inputs / outputs / error / latency_ms / tokens /
session_id / conversation_id / request_id / user_id`）写入本机 SQLite，
默认路径 `data/logs/langsmith_traces.sqlite`。**默认不会向云端发送任何数据**。

#### 3.4.1 快速使用（零外部服务）

直接提问即自动采集，然后用 `traces` 查看：

```bash
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？"
.venv/bin/python -m src.agentic.cli traces                # 最近 20 个根 Run 列表
.venv/bin/python -m src.agentic.cli traces --run-id <id>  # 查看单次请求的完整调用树
.venv/bin/python -m src.agentic.cli traces --json         # 导出 JSON（便于接入自建看板）
.venv/bin/python -m src.agentic.cli traces --serve        # 启动本地 Web UI: http://127.0.0.1:1985
.venv/bin/python -m src.agentic.cli traces --prune-days 7 # 清理 7 天前的本地 Run
```

交互终端内同样可用：`/traces`（默认按当前 `session_id` 过滤）、`/traces --serve`、
`/traces --run-id <id>`、`/traces --json`。`--serve` 仅绑定 `127.0.0.1`，提供 Run 树瀑布视图、
`session_id` / `request_id` 过滤与 inputs/outputs 展开，且无需外部 CDN 或联网。

Run 树示例：

```text
- [chain/success] chain 78.18ms | session=sess_t2 request=req_t2
  - [chain/success] chain:call_model 19.53ms | session=sess_t2 request=req_t2
    - [llm/success] mock 2.06ms | session=sess_t2 request=req_t2
  - [chain/success] chain:call_tools 27.45ms | session=sess_t2 request=req_t2
    - [tool/success] echo 11.38ms | session=sess_t2 request=req_t2
  - [chain/success] chain:call_model 17.65ms | session=sess_t2 request=req_t2
    - [llm/success] mock 2.15ms | session=sess_t2 request=req_t2
```

#### 3.4.2 可选：对接本机自托管 LangSmith（仍不上传云端）

如需使用 LangSmith 官方 UI，可在本地启动自托管 LangSmith（需要 Docker）：

```bash
# 参考 LangSmith 官方文档的 self-hosted 快速启动，默认 API 端口 1984
# 启动后访问 http://localhost:1984
```

然后在 `conf.yaml` 中开启转发（本地 Run 仍同步落盘，远端不可用时自动降级为纯本地追踪）：

```yaml
AGENTIC:
  langsmith:
    enabled: true
    mode: self_hosted
    endpoint: http://localhost:1984
    project: kat-agentic
    db_path: data/logs/langsmith_traces.sqlite
```

也可通过启动参数或环境变量覆盖：`--langsmith-mode local|self_hosted|off`、
`KAT_AGENTIC_LANGSMITH_MODE`、`KAT_AGENTIC_LANGSMITH_ENDPOINT`、
`KAT_AGENTIC_LANGSMITH_PROJECT`、`KAT_AGENTIC_LANGSMITH_DB_PATH`、
`KAT_AGENTIC_LANGSMITH_ENABLED`、`KAT_AGENTIC_LANGSMITH_TAGS`。

**云端防护**：`self_hosted` 模式下 `assert_local_endpoint` 仅允许 `localhost / 127.0.0.1 / ::1`、
`.localhost / .local` 与私有网段（如 `192.168.x.x`）。指向 `api.smith.langchain.com` 等云端地址
会直接报错拒绝上传；确需上传云端时必须显式配置 `allow_cloud: true`（或
`KAT_AGENTIC_LANGSMITH_ALLOW_CLOUD=1`）。`mode=off` 可完全关闭追踪采集。

#### 3.4.3 Python API 读取追踪

```python
from src.agentic.tracing import LocalTraceStore, LangSmithConfig

store = LocalTraceStore(LangSmithConfig.from_dict().db_path)
print(store.stats())                       # 总数、按类型/状态统计、会话数
roots = store.root_trees(limit=10)         # 含 children 的 Run 树
tree = store.get_run_tree("<run_id>")      # 单次请求的完整 Run 树
```

---

## 4. 如何扩展：加 Skills 与 Tools 实现自己的 Agentic RAG

### 4.1 添加 Skill

在 `skills_dir` 下建 `<name>/SKILL.md`，front matter 声明关键词与依赖的 tools：

```markdown
---
name: knowledge-qa
description: 基于内部知识库回答政策制度类问题
keywords: [年假, 报销, 政策, 流程]
tools: [knowledge_search, crag_reflect]
---

# 技能指引
1. 先调用 knowledge_search 检索知识库...
```

`AgentRuntime` 会按关键词/描述匹配度动态加载 Top-K（`top_k_skills`）个 skills，并把声明的 tools 一并绑定给 LLM。示例见 `example/agentic/skills/`。

### 4.2 添加本地 Tool

```python
from src.agentic import AgenticConfig, LocalStore, ToolRegistry, AgentRuntime, load_skills

cfg = AgenticConfig.load()
with LocalStore(cfg.db_path) as store:
    registry = ToolRegistry(cfg, store)

    @registry.tool(name="query_weather", description="查询城市天气", keywords=["天气", "气温"])
    def query_weather(city: str) -> dict:
        return {"city": city, "temp": 26}

    rt = AgentRuntime(cfg, registry, skills=load_skills(cfg.skills_dir))
    print(rt.run("北京今天多少度？").answer)
```

`@registry.tool` 自动从类型注解推断 JSON Schema 并做参数校验；调用失败时指数退避重试（默认 3 次，退避基数 0.5s），每次写 `tool_audit` 表。也可用 `registry.register(...)` 显式传 `parameters`，或用 `registry.register_mcp(...)` 预留 MCP 工具位（在 `mcp_adapter()` 接入真实 MCP 客户端）。

### 4.3 通用用途（非客服）

不使用 `AgenticPipeline`，直接用 `AgentRuntime` + 自己的 skills/tools 即可；`AgentRuntime` 不依赖意图路由、知识库或记忆表，是纯通用 LangGraph ReAct 引擎。

### 4.4 LangGraph 进阶：checkpointer 与流式

`AgentRuntime` 底层是 LangGraph `StateGraph`，节点为 `call_model`（LLM 决策）、`call_tools`（默认 `ParallelToolNode` 并发保序执行工具，`tool_parallel=false` 时退化为 `SequentialToolNode`）、`wrap_up`（预算耗尽时汇总），由 `should_continue` / `after_tools` 条件边控制循环。

```python
from langgraph.checkpoint.memory import InMemorySaver
from src.agentic import AgenticConfig, ToolRegistry, AgentRuntime

cfg = AgenticConfig.load()
registry = ToolRegistry(cfg)
# ... 注册 tools ...

checkpointer = InMemorySaver()
rt = AgentRuntime(cfg, registry, checkpointer=checkpointer)
res = rt.run("北京今天多少度？", thread_id="user-1")  # 按 thread_id 持久化状态

# 直接拿到编译后的 LangGraph 图，使用 stream / get_state 等原生能力
graph = rt.build_graph(registry.list_schemas(), list(registry._tools), cfg.max_steps)
print(sorted(graph.get_graph().nodes.keys()))   # ['__end__', '__start__', 'call_model', 'call_tools', 'wrap_up']
```

`run()` 仍兼容原有全部参数（`history` / `memories` / `skills` / `tool_names` / `max_steps` / `base_prompt`），并新增 `checkpointer` 与 `thread_id` 两个可选参数；不传时行为与改造前完全一致。

### 4.5 稳定性增强：Fallback / Token 窗口 / 并发 / 中断

| 能力 | 实现 | 关键配置 |
|---|---|---|
| LLM 主备 fallback | `FallbackChatModel` 按 `fallback_retries` 轮循环尝试主模型与 `fallbacks`，识别 429/限流、超时、连接与 5xx，指数退避后切换 backup | `LLM.fallback_retries`、`LLM.retry_backoff`、`LLM.fallbacks` |
| token 窗口检测 | 调用前 `ContextManager.fit()`；每轮 LLM 调用后再检测 `is_over_window()`，超出则 `fit(force_summary=True)` 启用历史摘要 | `token_window`、`model_token_windows`、`context_check_after_llm` |
| 上下文压缩 | ① 较早轮次 tool 输出仅保留预览（默认 2000 字符）；② 超 `context_recent_turns` 的历史截断；③ 对早期 `context_summary_trigger_turns` 轮摘要，组装为 `system_prompt + skills + tools + 历史摘要 + 最近 N 轮` | `context_tool_preview_chars`、`context_preview_after_turns`、`context_recent_turns`、`context_summary_trigger_turns`、`context_summary_enabled` |
| tool 超时与重试 | `ToolRegistry._invoke_with_timeout` 单次调用超时，触发 `call()` 的指数退避重试并写 `tool_audit` | `tool_timeout`、`tool_retry_max`、`tool_retry_backoff` |
| 多工具并发保序 | `ParallelToolNode` 用线程池并发执行，按 LLM 初始 tool_calls 顺序收集 ToolMessage；`LocalStore`/`HybridStore` 共享 RLock 保证 SQLite 线程安全 | `tool_parallel` |
| Ctrl+C 终止 | `InterruptController` 捕获 SIGINT 置位，每轮 LLM 调用后检查并优雅收尾（`RunResult.interrupted=True`），结束时恢复原 handler | 构造参数 `interrupt` |

```python
from src.agentic.harness import AgentRuntime, InterruptController, ContextManager

# 自定义 token 窗口摘要器 / 注入备用模型 / 关闭 SIGINT 监听
rt = AgentRuntime(
    cfg, registry,
    backup_llms=[backup_llm],
    context_manager=ContextManager(cfg, summarizer=summary_llm),
    interrupt=InterruptController(install_signal=False),
)
res = rt.run("长对话问题")
print(res.interrupted, res.context_stats)  # {'summarized': ..., 'tokens': ..., 'budget': ...}
```

### 4.6 终端 Spinner、运行日志与评测

- **Spinner**（`harness/spinner.py`）：对齐原 CLI 的 `_Spinner`（`| / - \` 动画、TTY 检测、终端宽度截断、清行），改为线程驱动以适配同步 CLI，支持 `with Spinner(...) / async with` 与 `update(message)`；`spinner.on_event` 可直接订阅运行事件，在 `chat / repl / ingest / demo / search / maintain / benchmark / evaluate` 中按阶段动态更新文案。配置 `AGENTIC.spinner` 或 `KAT_AGENTIC_SPINNER=0` / `--no-spinner` 关闭。
- **运行日志**（`observability.py`）：一次运行内通过 ContextVar 传递 `EventReporter`，在 query 接收、意图路由、语义缓存、记忆加载、LLM 执行/失败/fallback、工具批次与单次调用（含重试/超时）、token 窗口压缩（工具预览/轮次截断/历史摘要）、检索、CRAG 自反思、中断与最终结果等关键位置统一发射事件。默认按 session 分目录写入 `data/logs/<session_id>/agentic.log`（可读滚动日志）与 `data/logs/<session_id>/agentic_events.jsonl`（结构化 JSONL，每行一带 `session_id/conversation_id/request_id/run_id/step/ts/data`）。**所有日志行均显式带 `session_id=`**（结构化事件同时写入顶层字段与 `data`，运行期的 stdlib / 第三方库 warning 也通过桥接处理器写入当前会话日志并带 `session_id`）；`EventReporter` / `make_reporter` 未传 `session_id` 时自动生成，不会出现空值；`log_*` 配置项与 `--log-level / --log-dir / --log-json / --log-console / --no-log / --no-log-per-session` 控制输出，`logs` 子命令（交互终端内为 `/logs`，默认按当前 `session_id` 过滤，`--all` 汇总所有会话）支持按 `--session-id / --conversation-id / --request-id / --run-id / --name` 过滤。

#### 会话 / 请求标识分层设计

| 标识 | 粒度 | 生成时机 | 作用 |
|---|---|---|---|
| `session_id` | 一次 CLI 进程 / API 连接会话 | `repl` 启动、`chat`/`demo`/`evaluate` 每次调用（可由 `--session-id` 指定） | 日志顶层字段，区分不同次 CLI 会话；默认同时作为 `conversation_id` |
| `conversation_id` | 业务层多轮对话 / 记忆范围 | 未显式指定时默认等于 `session_id` | `conversations` / `turns` 的业务主键；显式 `--conversation-id` 可在**新会话续接旧对话**，此时与 `session_id` 分离 |
| `request_id` | 会话内每次用户输入 / 单次请求 | `repl` 每轮输入、`chat` 每次调用、`demo` 每个问题、`evaluate` 每个样本 | 贯穿 query→路由→缓存→记忆→Agent→落库全链路；写入 `turns` / `tool_audit` 与每条日志事件 |
| `run_id` | Agent 运行时一次 LangGraph 闭环 | `EventReporter` 创建时默认取 `request_id` | Harness 执行与 checkpointer `thread_id`；默认与 `request_id` 1:1，同请求内多次运行可显式分离而共享 `request_id` |

- **概念关系**：`conversation_id` 与 `session_id` 语义不同（业务记忆 vs 进程会话），但 CLI 默认 1:1；`run_id` 与 `request_id` 语义不同（Agent 执行 vs 用户请求），默认 1:1。
- **CLI 交互**：`repl` 启动打印 `session_id` 与当前日志目录（`/sessions` 综合当前会话 + SQLite 记忆 + 日志目录列出会话，`/session <id>` 或 `/switch <id>` 切换续接，同时还原 `conversation_id`；`/new` 开启新会话；直接输入 `exit`/`quit` 或 `/exit`/`/quit` 退出）；每轮回答打印 `request=req_...`。
- **关联方式**：`logs --session-id <sid>` 看一次会话所有请求，`logs --request-id <rid>` 看单次请求完整执行轨迹；`store.get_turns_by_request(rid)` / `store.get_tool_audit_by_request(rid)` 可把日志与数据库轮次、工具审计对齐。旧库打开时自动补 `session_id` / `request_id` 列与索引。
- **RAGAS 与过程评测**（`evaluation/`，详见 `docs/evaluation.md`）：`evaluate` 子命令支持 `MRR@K / Recall@K / nDCG@K / Precision@K / Hit@K / MAP@K` 过程指标与 RAGAS 结果指标；未配置真实 LLM 时自动降级为离线启发式近似并明确标注。

```python
from src.agentic.harness import Spinner
from src.agentic.observability import EventReporter, configure_logging

configure_logging(cfg)
with Spinner(enabled=cfg.spinner) as sp:
    rep = EventReporter(progress=sp.on_event)
    resp = pipe.handle("年假怎么申请？", reporter=rep)
    print([e.name for e in rep.events])
```

---

## 5. 四大责任的实现要点

1. **意图路由与多轮改写**（`router/`）
   - 成本递增：规则匹配 → `cache_kv` 精准缓存 → `cache_vec` 向量语义缓存 → 小模型分类（`llm.enabled` 时启用）。
   - 三类分流：`chitchat`（寒暄）、`handoff`（投诉/转人工，自动建工单）、`qa`（复杂问答）。
   - 改写：指代补全、同义词替换、Step-forward；真实 LLM 下做语义改写，离线走规则。

2. **Agent Harness 与 Runtime**（`harness/`）
   - 基于 **LangGraph `StateGraph`** 实现 ReAct 闭环：`START → call_model → (should_continue) → call_tools → (after_tools) → call_model / wrap_up → END`，默认最多 `max_steps=8` 轮；`HarnessState` 用 `add_messages` reducer 累积消息。
   - LLM 主备 fallback + 重试次数；调用前/每轮调用后 token 窗口检测、tool 输出预览、历史截断与早期轮次摘要。
   - `ToolRegistry` 经 `StructuredTool` 适配为 `ParallelToolNode`（并发执行、按 LLM 输出顺序组装 ToolMessage），保留参数校验、超时与指数退避重试、`tool_audit`；本地 Tool 与 MCP Tool 统一契约。
   - 动态 Top-K 筛选 Memory / Skills / Tools；每轮 LLM 调用后检测 Ctrl+C 终止信号；支持 `checkpointer` + `thread_id` 状态持久化与 `build_graph()` 原生调用。

3. **记忆系统与上下文管理**（`memory/`）
   - 短期记忆 = `turns` 表最近 N 轮；长期记忆 = `memories` 表。
   - 艾宾浩斯：`R = (1 + t/S)^-1`，复习提升稳定性 `S`；`maintain` 定期衰减、淘汰低可提取度/超期记忆并清理过期缓存。
   - 上下文预算递进：遗忘低重要度记忆 → 截断历史 → 摘要被丢弃轮次；CRAG 由 `crag_reflect` 工具提供知识评估与改写再检索。

4. **检索链路与知识保鲜**（`retrieval/` + `knowledge/`）
   - 全部检索能力内聚在 `src/agentic/retrieval/`：离线拆分（`chunk_text`）、中文分词（`tokenize_for_fts`）、向量化（`LocalEmbedder`）、存储与 FTS5/vec0 索引（`HybridStore`）、在线 BM25+向量召回与 RRF 粗排（`search_candidates`）、模型精排（`reranker.py`）。
   - 离线 Dump（`knowledge/offline.py`）：`check_permission` 权限校验 → 父/子分层切片 → HyDE 增强（可选）→ `incremental`（按 `content_hash` 跳过未变）或 `full`（删除消失文档），任务记 `ingest_jobs`。
   - 在线融合（`knowledge/online.py`）：底座 `search_candidates()` 完成双路召回与 RRF → 权限过滤 → Cross-Encoder 模型精排（`KAT_AGENTIC_RERANK_ENABLED` 开关，`KAT_AGENTIC_RERANK_MODEL` 切模型，离线自动降级 `HeuristicReranker`）→ 去重 → Small-to-Big 用父块扩召回。

---

## 6. 网络与依赖

- 检索依赖上一轮已装的 `fastembed` / `sqlite-vec` / `jieba`；`AgenticConfig` 默认 `HF_ENDPOINT=https://hf-mirror.com`（在 `embedder` 中设置），首次下载模型后本地缓存。
- 无 Redis/MySQL/FastAPI 服务依赖，全部本地 SQLite 单文件运行。
