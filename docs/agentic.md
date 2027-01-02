# Kat Agentic RAG 使用文档

一套本地运行的 Agentic RAG 智能客服 / 通用 Agent 平台：单 SQLite 文件承载知识库、记忆与缓存；默认离线可跑，配置 OpenAI 兼容模型即可接入真实 LLM，并支持主备模型自动切换、工具执行前审批、分会话日志与本地追踪（数据不出本机）。

> 本文只讲**怎么用**。架构、表结构、权限、追踪、扩展等细节见文末「系列文档」。

## 1. 安装与启动

```bash
uv sync                                    # 或 pip install -e .（含 fastembed/sqlite-vec/jieba）
mkdir -p ~/.kat && cp conf.yaml.example ~/.kat/conf.yaml   # 可选，按需填 LLM 与权限配置
.venv/bin/python scripts/init_db.py        # 可选：显式初始化 SQLite 库（不执行也会在首次使用时自动建库）
.venv/bin/python -m src.agentic.cli        # 不带子命令直接进入交互终端
```

首次提问会下载本地 embedding 模型（`BAAI/bge-small-zh-v1.5`）并缓存，之后离线可用。
数据库无需手工建表：运行时各 Store 会按配置路径自动建库；也可用 `scripts/init_db.py`（或
`init-db` 子命令、交互 `/init-db`）提前初始化 `~/.kat/db/agentic.sqlite` 与 `~/.kat/logs/langsmith_traces.sqlite`，
详见 [02 · 存储底座与表结构](agentic/02-storage-schema.md)。

### 用户配置根目录 `~/.kat` 与 `KAT.md`

默认配置根目录为 `~/.kat`（可用环境变量 `KAT_HOME` 覆盖），工程启动时按以下顺序解析配置：

1. 显式 `--conf` 参数；
2. `KAT_AGENTIC_CONF` 环境变量；
3. `~/.kat/conf.yaml`（用户配置，优先）；
4. 工程根 `conf.yaml`（兼容旧用法）。

目录布局与路径解析规则：

| 路径 | 默认位置 | 说明 |
| --- | --- | --- |
| `db_path` | `~/.kat/db/agentic.sqlite` | 主库（知识库 / 记忆 / 缓存 / 审计） |
| `skills_dir` | `~/.kat/skills` | 用户技能目录 |
| `log_dir` | `~/.kat/logs` | 运行日志、`agent_io.jsonl`、`agent_db.jsonl`、`usage.jsonl` |
| `langsmith.db_path` | `~/.kat/logs/langsmith_traces.sqlite` | 本地 Run 追踪库 |
| `artifacts_dir` | `~/.kat/artifacts` | `Artifact` 工具发布的本地 HTML / Markdown / SVG 等产物 |

配置文件与 `KAT_AGENTIC_*` 环境变量中的相对路径统一相对 `~/.kat` 解析；历史 `data/agentic.sqlite`、`data/logs`、`data/skills`、`example/agentic/skills` 写法会自动映射到上表对应目录；显式绝对路径原样使用。

**工作目录 `KAT.md`（对齐 Claude Code 的 `CLAUDE.md`）**：启动时自动读取 `~/.kat/KAT.md`（用户级）与当前工作目录下的 `KAT.md`（项目级，从宽到窄加载，后者优先），以 `<system-reminder>` 包裹，作为 **system prompt 之后、所有对话历史之前的第一条 user 消息**注入，不修改 system prompt，并在上下文压缩时作为稳定前缀保留（与 Claude Code `prependUserContext` 一致）。可用 `AGENTIC.kat_md_enabled: false` 关闭，或用 `AGENTIC.kat_md_path` 指定单个文件。

**启动时选择会话**：若本地已有历史会话，按「真实交互优先 + 时间倒序」分组展示「最近 3 次会话（上次对话优先）」与「其他最近 7 次会话」；直接回车即续接上次会话（第 1 条），输入 `n` 新建，或输入序号 / `session_id` / `conversation_id` 选择任意一条。

```text
[session] 发现 2 个已有会话（当前 / SQLite 记忆 / 日志），选择继续或新建：
   1. sess_customer_01 *  (来源:记忆+日志 | turns=6 | memories=2 | ...)
   2. sess_demo_02        (来源:记忆 | turns=2 | ...)
  n / new / 直接回车 = 新建会话；也可输入 session_id 或 conversation_id
选择会话 [n]:
```

也可直接用 `--resume <id>` 续接、`--session-id <id>` 指定新会话、`--no-session-select` 跳过询问。

## 2. 交互终端：直接提问

启动后显示 `session_id / conversation_id / user_id / model / 日志目录`，随后 `>>> ` 提示符。**直接输入自然语言即进入多轮会话**（自动指代消解、语义缓存、分层记忆与知识检索）：

```text
>>> 年假怎么申请？
>>> 那要提前几天提交？          # 自动续接上文
>>> /skills                    # 其他能力统一用 /cmd
>>> exit                       # 输入 exit 或 quit 均可退出
```

回答默认按 **LLM token 级流式输出**：首 token 到达即停止 Spinner 并逐段打印正文，全部结束后再输出一行 `[intent | route | cache | request]` 元信息；可用 `--no-stream`、`KAT_AGENTIC_STREAM=0` 或 `AGENTIC.stream: false` 关闭。流式调用在尚未输出任何 token 时失败仍会自动切换备用模型，已输出部分正文后失败则直接报错避免内容重复。

常用 `/cmd`：

| 分类 | 命令 | 说明 |
| --- | --- | --- |
| 会话 | `/sessions [--source all\|current\|memory\|log]`、`/session [id]`、`/switch <id>`、`/new`、`/config` | 综合列出/切换会话、开启新会话、查看当前配置 |
| 模型与统计 | `/model [名称]`、`/stat [--all --recent N --json]` | 查看/切换模型；查看当前 session 模型与 token 消耗合计 |
| 查询 | `/chat <问题>`、`/search`、`/logs` | 等价于直接提问、直接检索、查看运行日志（`/logs --io` 完整 LLM/工具入参与响应；`/logs --db-log` SQLite 查询前参数与返回结果） |
| 可观测 | `/traces` | 本地 Run 树；`/traces --serve` 打开本地 Web UI（127.0.0.1:1985） |
| 权限 | `/permissions [mode\|allow\|ask\|deny\|test\|reset]` | 查看/切换权限模式与工具组 |
| 运维 | `/help`、`/skills`、`/tables`、`/stats`、`/init-db`、`/ingest`、`/maintain`、`/demo` | 帮助、技能与表结构、初始化库、入库、记忆整理、演示 |
| 评测 | `/benchmark`、`/evaluate` | BEIR 基准、RAG 评测 |

完整示例：

```text
>>> /sessions                       # 当前会话 + SQLite 记忆 + 日志目录
>>> /session 2                      # 按列表序号切回旧会话
>>> /switch sess_customer_01        # 按 session_id / conversation_id 切换
>>> /model                          # 查看当前配置的可选模型
>>> /model BASIC_MODEL              # 会话内切换模型（下次提问生效）
>>> /stat --recent 5                # 当前 session 的 token 合计与最近 5 次调用
>>> /permissions mode auto          # 切换权限模式
>>> /logs --name llm_start --limit 5
>>> /logs --io --kind llm_input --limit 2  # 查看 LLM 召回的完整 messages
>>> /traces --serve
>>> /ingest example/agentic/knowledge --mode full
```

## 3. 配置模型与备用模型

在 `~/.kat/conf.yaml`（或工程 `conf.yaml`）中设置（或用 `KAT_AGENTIC_*` 环境变量覆盖），不配置时使用离线 `MockChatModel`：

```yaml
AGENTIC:
  LLM:
    base_url: https://api.deepseek.com/v1
    api_key: sk-xxx
    model: deepseek-chat
    fallback_model: qwen-plus        # 单个备用模型（字符串或字典），主模型失败自动切换
    fallback_retries: 3
    retry_backoff: 0.5
    # fallbacks:                     # 更多备用模型列表
    #   - {model: gpt-4o-mini, base_url: https://api.openai.com/v1, api_key: sk-yyy}
```

每次模型调用都会把 token 用量追加到 `<log_dir>/<session_id>/usage.jsonl`，`/stat` 据此统计与合计。

## 4. Python API 快速上手

```python
from src.agentic import AgenticConfig, LocalStore, AgenticPipeline, KnowledgeIngestor

cfg = AgenticConfig.load()
with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
    KnowledgeIngestor(cfg, store).ingest_dir("example/agentic/knowledge", mode="full")

    pipe = AgenticPipeline(cfg, store=store)
    r1 = pipe.handle("年假怎么申请？", conversation_id="c1", user_id="u1")
    r2 = pipe.handle("那要提前几天提交？", conversation_id="c1", user_id="u1")
    print(r1.intent, r1.answer)
    print(r2.rewritten_query, r2.answer)
```

## 5. 脚本化子命令

```bash
.venv/bin/python -m src.agentic.cli init-db
.venv/bin/python -m src.agentic.cli demo
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？" --conversation-id c1 --user-id u1
.venv/bin/python -m src.agentic.cli ingest my_docs.jsonl --mode incremental
.venv/bin/python -m src.agentic.cli search "报销流程" --top-k 5
.venv/bin/python -m src.agentic.cli sessions --json
.venv/bin/python -m src.agentic.cli stat --all --recent 10
.venv/bin/python -m src.agentic.cli traces --serve
.venv/bin/python -m src.agentic.cli mcp --connect
```

全部子命令示例见 [03 · 命令行子命令参考](agentic/03-cli-reference.md)。

## 6. 系列文档

| 文档 | 内容 |
|---|---|
| [01 · 架构与模块](agentic/01-architecture.md) | 模块职责、客服请求链路、四大责任实现要点 |
| [02 · 存储底座与表结构](agentic/02-storage-schema.md) | 单 SQLite 内的 Redis/MySQL mock、FTS5/vec0 表、替换真实存储 |
| [03 · 命令行子命令参考](agentic/03-cli-reference.md) | 所有脚本化子命令与参数示例 |
| [04 · 会话目录、切换、运行日志与 token 账本](agentic/04-sessions-and-logs.md) | 三来源会话目录、启动选择、标识分层、`session_id` 日志、`usage.jsonl` 与 `agent_io.jsonl` 完整 I/O |
| [05 · 模型配置、fallback_model 与 token 统计](agentic/05-model-and-fallback.md) | LLM 参数、`fallback_model`/`fallbacks`、`/model`、`/stat` |
| [06 · 工具执行前权限校验与审批](agentic/06-permissions.md) | 权限模式、allow/ask/deny 规则、触发条件、LangGraph interrupt 批量审批与检查点恢复、程序化 API、事件审计 |
| [07 · 本地 LangSmith 兼容可观测](agentic/07-local-tracing.md) | 本地 Run 树、Web UI、自托管可选与云端防护 |
| [08 · 扩展 Skills / Tools、LangGraph 进阶与稳定性](agentic/08-harness-and-extensions.md) | Skill/Tool 扩展、自省工具（文档/工具/技能/模式）、Prompt 模板目录、checkpointer、fallback/上下文压缩/并发/中断 |
| [09 · MCP Server、配置与 Runtime 接入](agentic/09-mcp.md) | MCP 协议 Server/Client、`AGENTIC.mcp` 配置、远端工具接入（对外即远端原名）|
| [10 · Claude 风格内置工具](agentic/10-builtin-tools.md) | 全部 30 个内置工具的全景、注册、权限、配置与差异 |
| [11 · 编码 Agent：写代码与创建工程能力](agentic/11-coding-agent.md) | 编码角色提示词、跨轮工具轨迹、后台命令、工作目录切换、`accept_edits` 与缓存安全、与 Claude Code 的差距现状 |
| [12 · 扩展内置工具与编排能力](agentic/12-advanced-tools.md) | 子代理 Agent、规划模式、ToolSearch、NotebookEdit、LSP、多模态 Read、Worktree、Cron、Monitor、Workflow、Artifact、Bash 沙箱与默认 128000 token 窗口 |

相关独立文档：[检索引擎](retrieval.md) · [RAG 评测](evaluation.md) · [配置参考](configuration_reference.md) · [旧版 CLI](cli.md) · [版本更新记录](../update_record/)
