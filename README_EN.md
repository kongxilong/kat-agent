# Kat Agentic RAG

A local-first Agentic RAG platform for internal knowledge Q&A and general-purpose agents. All code lives in `src/agentic/`. A single SQLite file holds the knowledge base, layered memory, semantic cache, and tool audit logs. **No external Redis / MySQL / cloud services required — the full pipeline runs offline without an API key**, and switches to real LLM inference once an OpenAI-compatible model is configured.

[中文](README_zh.md) ｜ [User Guide](docs/agentic.md) ｜ [Update Records](update_record/README.md)

## Key Capabilities

- **Interactive REPL**: starts directly in a multi-turn chat terminal (natural language = conversation; everything else is `/cmd`), with token-level streaming output (`--no-stream` / `KAT_AGENTIC_STREAM=0` to disable). On startup, choose to resume an existing `session_id` or start a new one.
- **User config root `~/.kat`**: config, skills, logs and SQLite databases default to `~/.kat/` (`conf.yaml` / `skills/` / `logs/` / `db/agentic.sqlite`), overridable via `KAT_HOME`. `KAT.md` in the working directory mirrors Claude Code's `CLAUDE.md`, injected as a `<system-reminder>` user message right after the system prompt and before all conversation history.
- **Full RAG pipeline**: intent routing (rules / cache / small model), exact + vector semantic cache, coreference rewrite, BM25 + vector hybrid recall with RRF and model reranking, Small-to-Big expansion, and CRAG self-reflection.
- **LangGraph ReAct harness**: dynamic Top-K Skills / Tools / Memory, unified local & MCP tool contract, parallel ordered tool execution, timeouts, and exponential-backoff retries.
- **Primary/backup model failover**: configure `fallback_model` / `fallbacks`; automatic failover on rate limits or errors (streaming switches models only before the first token is emitted). `/model` switches models per session, `/stat` tracks per-call token usage in a local ledger (`usage.jsonl`).
- **Claude-style built-in tools & coding agent**: 30 tools aligned with Claude Code — core `Read / Write / Edit / Glob / Grep / Bash / BashOutput / KillShell / WebFetch / WebSearch / TaskCreate / TaskGet / TaskList / TaskUpdate / TodoWrite / AskUserQuestion`, plus `Agent` (subagent) / `EnterPlanMode` / `ExitPlanMode` / `ToolSearch` / `NotebookEdit` / `LSP` / `EnterWorktree` / `ExitWorktree` / `CronCreate` / `CronDelete` / `CronList` / `Monitor` / `Workflow` / `Artifact`; `Read` supports multimodal image input, `Bash` supports an OS-level sandbox (`AGENTIC.sandbox_mode: off / workspace / strict`); the coding profile (`AGENTIC.agent_profile=coding`) ships a coding system prompt, environment block, cross-turn tool trajectory, background commands and the `accept_edits` permission mode (see `docs/agentic/11-coding-agent.md` and `docs/agentic/12-advanced-tools.md`).
- **Pre-execution permissions**: Claude Code-style `default / accept_edits / auto / plan / ask / deny` modes plus `allow / ask / deny` rule groups; approvals pause at a LangGraph `interrupt()` checkpoint (multiple tools batched into one prompt) and resume via `Command(resume=...)`; `history` / `resume` / `time_travel` enable checkpoint time travel.
- **Sessions & local observability**: session catalog merged from current session + SQLite memory + log folders; per-session log directories with `session_id` on every record; `agent_io.jsonl` captures full LLM messages/responses and tool before/after payloads; local LangSmith-compatible Run tree and Web UI (bound to `127.0.0.1`, no cloud upload).

## Quick Start

### 1. Install (Python ≥ 3.12)

```bash
# 1. Clone and setup
git clone https://github.com/kongxilong/kat-agent.git 

cd kat-agent

chmod +x install.sh

./install.sh

# NOTE: `install.sh` installs the `codex` CLI, but you still need to configure Codex yourself
# (e.g., set `OPENAI_API_KEY` and optionally `CODEX_PROFILE` in your environment).
cp .env.example .env

mkdir -p ~/.kat && cp conf.yaml.example ~/.kat/conf.yaml   # user config (project-root conf.yaml remains a fallback)

source .venv/bin/activate

```

Includes `fastembed`, `sqlite-vec`, and `jieba`. The local embedding model is downloaded once on first use and cached afterwards.

### 2. (Optional) Configure an LLM

```bash
mkdir -p ~/.kat && cp conf.yaml.example ~/.kat/conf.yaml   # user config (project-root conf.yaml remains a fallback)
```

Set `AGENTIC.LLM` in `conf.yaml` (or use `KAT_AGENTIC_BASE_URL` / `KAT_AGENTIC_API_KEY` / `KAT_AGENTIC_MODEL`):

```yaml
AGENTIC:
  LLM:
    base_url: https://api.deepseek.com/v1
    api_key: sk-xxx
    model: deepseek-chat
    fallback_model: qwen-plus      # backup model used on primary failure
    fallback_retries: 3
```

Leave it unset to use the offline `MockChatModel` and try every command without a key.

### 3. (Optional) Initialize SQLite databases

Schemas are created automatically on first use; to create them explicitly up front (idempotent):

```bash
.venv/bin/python scripts/init_db.py          # ~/.kat/db/agentic.sqlite + ~/.kat/logs/langsmith_traces.sqlite
.venv/bin/python scripts/init_db.py --json   # JSON output; --reset drops & rebuilds, --retrieval-db adds a standalone retrieval DB
```

Also available as `python -m src.agentic.cli init-db` or `/init-db` inside the interactive terminal.

### 4. Launch the interactive terminal

```bash
.venv/bin/python -m src.agentic.cli
```

If past sessions exist, pick an index or `session_id` to resume, or press Enter / type `n` to start fresh. Then just ask questions:

```text
>>> /ingest example/agentic/knowledge --mode full   # ingest sample docs
>>> 年假怎么申请？
>>> 那要提前几天提交？            # follows up on the previous turn
>>> /model                       # list configurable models
>>> /stat --recent 5             # model & token usage for this session
>>> /sessions                    # list / switch sessions
>>> /traces --serve              # local Run tree UI: http://127.0.0.1:1985
>>> exit                         # or quit / /exit
```

### 5. Scripted commands (optional)

```bash
.venv/bin/python -m src.agentic.cli demo
.venv/bin/python -m src.agentic.cli ingest example/agentic/knowledge --mode full
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？" --conversation-id c1 --user-id u1
.venv/bin/python -m src.agentic.cli search "报销流程" --top-k 5
.venv/bin/python -m src.agentic.cli stat --all --recent 10
```

Python API:

```python
from src.agentic import AgenticConfig, LocalStore, AgenticPipeline

cfg = AgenticConfig.load()
with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
    pipe = AgenticPipeline(cfg, store=store)
    print(pipe.handle("年假怎么申请？", conversation_id="c1", user_id="u1").answer)
```

## Documentation

- [User Guide (main)](docs/agentic.md) — setup, REPL, commands, configuration, examples
- [Series docs: architecture / schema / CLI / sessions & logs / models & fallback / permissions / tracing / extensions](docs/agentic/01-architecture.md)
- [Retrieval engine](docs/retrieval.md) · [Evaluation](docs/evaluation.md) · [Configuration reference](docs/configuration_reference.md)
- [Update records](update_record/README.md)

Apache-2.0 License, see [LICENSE](LICENSE).
