# 版本 0.1.0.22 更新记录

- **日期**：2027-01-01
- **需求**：(1) 将默认配置读取根目录迁移至用户目录下的 `~/.kat`（skills / logs / db / conf.yaml 等）；(2) 支持读取用户工作目录下的 `KAT.md` 注入 prompt，功能与注入位置对齐 Claude Code 的 `CLAUDE.md`。

## 1. 默认配置根目录迁移至 `~/.kat`

- 新增 `src/agentic/paths.py`：统一解析用户配置根目录 `kat_home()`（默认 `~/.kat`，可用 `KAT_HOME` 覆盖）、`resolve_kat_path()` 与 `resolve_conf_path()`。
  - 配置加载顺序：显式 `--conf` / `conf_path` > `KAT_AGENTIC_CONF` > `~/.kat/conf.yaml` > 工程根 `conf.yaml`（兼容旧用法）。
  - 默认布局：`~/.kat/conf.yaml`、`~/.kat/db/agentic.sqlite`、`~/.kat/skills`、`~/.kat/logs`、`~/.kat/logs/langsmith_traces.sqlite`、`~/.kat/db/retrieval.sqlite`。
  - 配置文件与 `KAT_AGENTIC_*` 环境变量中的相对路径统一相对 `~/.kat` 解析；历史 `data/agentic.sqlite`、`data/logs`、`data/skills`、`example/agentic/skills` 自动映射到 `~/.kat` 对应目录；显式绝对路径保持原样。
- 同步改造 `config.py`、`tracing.py`（`LangSmithConfig`）、`models.py`、`storage/init_db.py`、`retrieval/store.py`、`retrieval/cli.py`、`cli.py`、`scripts/init_db.py` 中的默认路径与帮助文案。
- 更新 `conf.yaml.example` 为 `~/.kat` 路径并补充目录说明。

## 2. 工作目录 `KAT.md` 注入（对齐 Claude Code）

- 新增 `src/agentic/project_context.py`：按 Claude Code 的作用域顺序加载 `~/.kat/KAT.md`（用户级）与 `<cwd>/KAT.md`（工作目录级，后者优先），也支持 `AGENTIC.kat_md_path` 显式指定单个文件；超过 4 MiB 的指令文件自动跳过。
- 注入位置与 Claude Code `prependUserContext` 一致：**不修改 system prompt**，而是用 `<system-reminder>` 包裹（含 `# katMd`、覆盖默认行为说明与 `IMPORTANT` 尾注），作为 **system prompt 之后、全部对话历史之前的第一条 user 消息**插入。
- `harness/runtime.py`：`AgentRuntime` 新增 `cwd` 参数（缺省动态取 `Path.cwd()`），`_build_messages()` 在 system 之后注入 KAT.md 提醒；新增 `AGENTIC.kat_md_enabled` / `kat_md_path` 配置与 `KAT_AGENTIC_KAT_MD_ENABLED` / `KAT_AGENTIC_KAT_MD_PATH` 环境变量。
- `harness/context.py`：`_split_turns()` 将开头的 `<system-reminder>` 消息纳入稳定前缀，避免上下文压缩时被截断或摘要。

## 文档与测试

- 更新 `README.md`、`README_EN.md`、`docs/agentic.md`、`docs/agentic/01-architecture.md`、`02-storage-schema.md`、`04-sessions-and-logs.md`、`06-permissions.md`、`07-local-tracing.md` 的默认路径与 KAT.md 说明。
- 更新 `tests/conftest.py`：全局隔离 `KAT_HOME` 与默认路径，避免单测污染用户真实 `~/.kat`。
- 新增 `tests/test_kat_home_and_kat_md.py`（8 个用例）：路径映射、配置优先级与环境变量覆盖、KAT.md 注入顺序与格式、禁用/显式路径、上下文压缩保护、端到端 `run()` 发送验证。
- 验证：离线全量 `pytest` 187 passed，3 个既有失败（`test_agentic.py::test_runtime_langgraph_graph_and_checkpointer` 在并行套件中存在既有污染、`test_harness_enhancements.py::test_interrupt_after_llm_round`、`test_model_stat_and_usage.py::test_model_options_and_cli_model_stat`），与基线 HEAD 一致；新增 8 个用例全部通过。
