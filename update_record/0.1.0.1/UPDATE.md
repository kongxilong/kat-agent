# 版本 0.1.0.1 更新记录

- **日期**：2026-12-30
- **基线说明**：此前会话内已完成的交互终端、权限审批、本地 LangSmith 追踪、分会话日志与 `session_id`、综合会话目录、`/model` 与 `/stat`、启动会话选择等能力未单独归档，本版本作为首次正式记录，并在下文一并标注新改动。

## 本次更新内容

### 1. 新增 `fallback_model` 配置与 `AgentRuntime` 备用模型能力

经检查，原代码只有 `LLMConfig.fallbacks` 列表与 `AgentRuntime(backup_llms=...)`，**没有** `fallback_model` 单项配置或 `AgentRuntime(fallback_model=...)` 参数。本次补齐：

- `LLMConfig.fallback_model`（模型名字符串或含 `base_url/api_key/model` 的字典）、`fallback_model_name`、`fallback_specs()`、`with_fallback_model()`；`candidates()` 按 `base_url + model` 去重，支持 `fallback_model` 与 `fallbacks` 列表并存（`fallback_model` 优先）。
- `AgenticConfig.fallback_model` 顶层别名（与 `AGENTIC.LLM.fallback_model` 双向同步）；支持环境变量 `KAT_AGENTIC_LLM_FALLBACK_MODEL`（裸字符串或 JSON 字典）、`KAT_AGENTIC_LLM_FALLBACK_BASE_URL`、`KAT_AGENTIC_LLM_FALLBACK_API_KEY`；`conf.yaml.example` 增加完整示例。
- `AgentRuntime.__init__` 新增 `fallback_model` 参数（ChatModel 实例 / `LLMConfig` / 模型名字符串 / 配置字典），保留 `backup_llms` 兼容；新增 `runtime.fallback_model` 与 `runtime.fallback_model_name` 属性。
- `llm.py` 新增 `build_single_chat_model()` 与 `fallback_chat_model()`；`/model` 切换模型时保留 `fallback_model` / `fallbacks` 配置，`/model` 列表与 `/config` 输出展示备用模型。

### 2. 拆分 `docs/agentic_rag.md` 为系列文档

主文档 `docs/agentic_rag.md` 只保留使用方式（安装启动、启动会话选择、交互命令、`/model` 与主备配置、Python API、脚本化命令、系列文档索引）；细节拆分到 `docs/agentic_rag/` 共 8 篇：

1. `01-architecture.md` — 架构与模块、请求链路、四大责任实现要点
2. `02-storage-schema.md` — 单 SQLite 表结构与真实存储替换
3. `03-cli-reference.md` — 全部脚本化子命令参考
4. `04-sessions-and-logs.md` — 三来源会话目录、启动选择、标识分层、`session_id` 日志、`usage.jsonl` 账本
5. `05-model-and-fallback.md` — LLM 参数、`fallback_model`/`fallbacks`、`/model`、`/stat`
6. `06-permissions.md` — 权限模式、allow/ask/deny 规则与审批闭环
7. `07-local-tracing.md` — 本地 LangSmith 兼容 Run 树、Web UI 与云端防护
8. `08-harness-and-extensions.md` — Skill/Tool 扩展、LangGraph 进阶、稳定性、Spinner 与评测

### 3. 建立 `update_record` 版本更新记录机制

- 新建 `update_record/` 目录，按 `update_record/<版本号>/UPDATE.md` 归档每次更新（如 `0.1.0.1`、示例 `0.1.0.123`），并维护 `update_record/README.md` 版本索引。
- 后续每次更新的总结都会写入对应版本文件，便于回溯。

### 4. 重写中英文 README

按当前 `src/agentic` 能力重写 `README.md` / `README_zh.md`：简短介绍、主要能力清单、快速开始四步（安装 → 可选配置模型含 fallback → 启动终端 → 脚本化/Python API）与可运行示例，并链接使用文档、系列文档和更新记录。

## 变更文件

- 代码：`src/agentic/config.py`、`src/agentic/llm.py`、`src/agentic/harness/runtime.py`、`src/agentic/models.py`、`src/agentic/cli.py`、`src/agentic/storage/schema.py`、`conf.yaml.example`
- 文档：`docs/agentic_rag.md`、`docs/agentic_rag/01..08-*.md`、`README.md`、`README_zh.md`、`update_record/README.md`、`update_record/0.1.0.1/UPDATE.md`
- 测试：`tests/test_fallback_model.py`（新增 6 个用例）

## 验证结果

- 全量单测 **73 passed**（仅排除 1 个需联网下载 embedding 模型、受外网 egress 限流超时的既有用例 `test_cli_repl_session_and_log_filters`）；`compileall` 通过。
- 端到端验证：`/config` 与 `/model` 正确展示通过 `KAT_AGENTIC_LLM_FALLBACK_MODEL` 配置的备用模型。
