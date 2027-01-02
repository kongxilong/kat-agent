# Kat Agentic RAG

本地运行的 Agentic RAG 智能客服与通用 Agent 平台，全部代码位于 `src/agentic/`。单 SQLite 文件承载知识库、分层记忆、语义缓存与工具审计；**无需外部 Redis / MySQL / 云服务，不配置 API Key 也能离线跑通全链路**，配置 OpenAI 兼容模型后即可获得真实推理能力。

[English](README.md) ｜ [使用文档](docs/agentic.md) ｜ [版本更新记录](update_record/README.md)

## 主要能力

- **多轮交互终端**：启动直接进入终端，自然语言即多轮会话；回答 token 级流式输出（首 token 即打印，`--no-stream` / `KAT_AGENTIC_STREAM=0` 可关闭）；启动时可选择续接历史 session 或新建，其他能力统一 `/cmd`（`/skills`、`/sessions`、`/model`、`/stat`、`/traces` 等）。
- **用户配置根目录 `~/.kat`**：配置、技能、日志与 SQLite 库默认落在 `~/.kat/`（`conf.yaml` / `skills/` / `logs/` / `db/agentic.sqlite`），可用 `KAT_HOME` 覆盖；工作目录下的 `KAT.md` 对齐 Claude Code 的 `CLAUDE.md`，以 `<system-reminder>` 注入 system prompt 之后、所有对话历史之前的第一条 user 消息。
- **完整 RAG 链路**：意图路由（规则/缓存/小模型）、精准与向量语义缓存、多轮指代消解、BM25 + 向量混合召回 + RRF + 模型精排、Small-to-Big、CRAG 自反思。
- **LangGraph ReAct Harness**：Top-K 动态加载 Skills/Tools/Memory；内置遵循 MCP 协议的 Server/Client，`AGENTIC.mcp` 配置 stdio / HTTP MCP Server，远端工具以远端原名注册为普通 Tool 传给模型并调用；工具并发保序执行、超时与指数退避重试。
- **主备模型容错**：`fallback_model` / `fallbacks` 配置备用模型，主模型限流或失败自动切换（流式调用在尚未输出 token 时同样自动切换 backup）；`/model` 会话内切换模型，`/stat` 按次记录并合计 token 消耗（`usage.jsonl`）。
- **Claude 风格内置工具与编码 Agent**：30 个对齐 Claude Code 的内置工具——基础 `Read / Write / Edit / Glob / Grep / Bash / BashOutput / KillShell / WebFetch / WebSearch / TaskCreate / TaskGet / TaskList / TaskUpdate / TodoWrite / AskUserQuestion`，扩展 `Agent`（子代理）/ `EnterPlanMode` / `ExitPlanMode` / `ToolSearch` / `NotebookEdit` / `LSP` / `EnterWorktree` / `ExitWorktree` / `CronCreate` / `CronDelete` / `CronList` / `Monitor` / `Workflow` / `Artifact`；`Read` 支持图片多模态读取，`Bash` 支持 `sandbox_mode`（off / workspace / strict）操作系统级沙箱；编码角色（`AGENTIC.agent_profile=coding`）自带编码 System Prompt、运行环境信息、跨轮工具调用轨迹、后台命令与 `accept_edits` 权限模式，可由 CLI 直接创建工程、多文件改代码并运行测试验证（详见 `docs/agentic/11-coding-agent.md` 与 `docs/agentic/12-advanced-tools.md`）；
- **执行前权限审批**：对齐 Claude Code 的 `default / auto / plan / ask / deny` 模式与 `allow / ask / deny` 规则组；基于 LangGraph `interrupt()` 暂停检查点、多工具合并为一次统一审批，`Command(resume=...)` 从检查点现场恢复（不重跑已执行步骤），并支持 `history/resume/time_travel` 时光旅行。
- **会话与可观测**：会话目录综合当前会话 + SQLite 记忆 + 日志；按 session 分目录日志且每条带 `session_id`；`agent_io.jsonl` 完整记录每次 LLM 召回的 messages/响应与工具执行前后入参；本地 LangSmith 兼容 Run 树与 Web UI（默认 `127.0.0.1`，不上传云端）。

## 快速开始

### 1. 安装依赖（Python ≥ 3.12）

```bash
# 1. Clone and setup
git clone https://github.com/kongxilong/kat-agent.git 

cd kat-agent

chmod +x install.sh

./install.sh

# NOTE: `install.sh` installs the `codex` CLI, but you still need to configure Codex yourself
# (e.g., set `OPENAI_API_KEY` and optionally `CODEX_PROFILE` in your environment).
cp .env.example .env

mkdir -p ~/.kat && cp conf.yaml.example ~/.kat/conf.yaml   # 用户配置（项目根 conf.yaml 作为回退）

source .venv/bin/activate

```

依赖含 `fastembed`、`sqlite-vec`、`jieba`，首次提问会下载本地 embedding 模型并缓存。

### 2. （可选）配置真实模型

```bash
mkdir -p ~/.kat && cp conf.yaml.example ~/.kat/conf.yaml
```

在 `conf.yaml` 中填入 `AGENTIC.LLM`（也可用环境变量 `KAT_AGENTIC_BASE_URL` / `KAT_AGENTIC_API_KEY` / `KAT_AGENTIC_MODEL`）：

```yaml
AGENTIC:
  LLM:
    base_url: https://api.deepseek.com/v1
    api_key: sk-xxx
    model: deepseek-chat
    fallback_model: qwen-plus      # 主模型失败自动切换的备用模型
    fallback_retries: 3
```

不填则自动使用离线 `MockChatModel`，可直接体验全部命令。

### 3. （可选）初始化 SQLite 数据库

建表 DDL 内置于各 Store，运行时首次使用会自动建库；若想在启动前显式建好（幂等，可重复执行）：

```bash
.venv/bin/python scripts/init_db.py          # 主库 ~/.kat/db/agentic.sqlite + 追踪库 ~/.kat/logs/langsmith_traces.sqlite
.venv/bin/python scripts/init_db.py --json   # JSON 输出结果；--reset 清空重建，--retrieval-db 额外建独立检索库
```

也可用 `python -m src.agentic.cli init-db` 或交互终端 `/init-db`。详见 [存储表结构与初始化](docs/agentic/02-storage-schema.md)。

### 4. 启动交互终端

```bash
.venv/bin/python -m src.agentic.cli
```

若存在历史会话，先选择序号或 `session_id` 续接，回车或 `n` 新建。进入 `>>> ` 后直接提问：

```text
>>> /ingest example/agentic/knowledge --mode full   # 入库示例知识
>>> 年假怎么申请？
>>> 那要提前几天提交？            # 自动续接上文
>>> /model                       # 查看当前配置的可选模型
>>> /stat --recent 5             # 当前 session 的模型与 token 消耗
>>> /sessions                    # 查看/切换历史会话
>>> /traces --serve              # 本地 Run 树 Web UI：http://127.0.0.1:1985
>>> exit                         # 或 quit / /exit
```

### 5. 脚本化调用（可选）

```bash
.venv/bin/python -m src.agentic.cli demo
.venv/bin/python -m src.agentic.cli ingest example/agentic/knowledge --mode full
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？" --conversation-id c1 --user-id u1
.venv/bin/python -m src.agentic.cli search "报销流程" --top-k 5
.venv/bin/python -m src.agentic.cli stat --all --recent 10
```

Python API：

```python
from src.agentic import AgenticConfig, LocalStore, AgenticPipeline

cfg = AgenticConfig.load()
with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
    pipe = AgenticPipeline(cfg, store=store)
    print(pipe.handle("年假怎么申请？", conversation_id="c1", user_id="u1").answer)
```

## 文档

- [使用文档（主文档）](docs/agentic.md) — 安装、交互终端、命令、配置与示例
- [系列文档：架构 / 表结构 / CLI / 会话与日志 / 模型与 fallback / 权限 / 本地追踪 / 扩展 / MCP](docs/agentic/01-architecture.md)
- [检索引擎](docs/retrieval.md) · [RAG 评测](docs/evaluation.md) · [配置参考](docs/configuration_reference.md)
- [版本更新记录](update_record/README.md)

Apache-2.0 License，详见 [LICENSE](LICENSE)。
