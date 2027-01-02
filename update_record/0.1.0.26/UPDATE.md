# 0.1.0.26 — 扩展内置工具与平台编排能力（子代理 / 规划模式 / LSP / Worktree / Cron / Monitor / Workflow / Artifact / 沙箱）

## 背景

0.1.0.25 完成「写代码 / 建工程」的编码 Agent 能力后，与 Claude Code 相比仍缺：
`Agent` 子代理、`EnterPlanMode` / `ExitPlanMode`、`ToolSearch`、`NotebookEdit`、`LSP`、图片多模态读取，
以及 `Worktree`、`Cron`、`Monitor`、`Workflow`、`Artifact` 等平台编排能力；`Bash` 仅有权限审批兜底、
没有操作系统级沙箱；默认 `token_window=20000` 偏保守。本版逐项补齐。

## 新增

- **内置工具清单模块 `src/agentic/harness/builtin_names.py`**：`BASE_TOOL_NAMES`(16) + `ADVANCED_TOOL_NAMES`(14) = `BUILTIN_TOOL_NAMES`(30) 与 `BUILTIN_READ_ONLY_TOOLS`，供权限层 / 注册层 / 文档共用。
- **扩展与编排工具 `src/agentic/harness/advanced_tools.py`**（14 个，由 `register_builtin_tools` 一并注册）：
  - `Agent`：子代理（`general-purpose` / `explore` / `plan`），独立上下文，共享 registry / LLM / MCP / 权限；`explore` / `plan` 只暴露只读工具并强制 `plan` 权限；排除递归编排工具并有 ContextVar 深度保护（`max_subagent_depth=1`，可穿透工具超时线程池）；新增模板 `subagent_general.md` / `subagent_explore.md`；
  - `EnterPlanMode` / `ExitPlanMode`：`PlanModeController` 记住原权限模式 → 切 `plan`；提交计划经 `ask_user` 审批，批准恢复原模式，拒绝/无明确批准则保持规划模式（无审批通道时自动批准）；
  - `ToolSearch`：`select:Name1,Name2` 精确选取或关键词打分检索工具 schema（默认 5、最大 20）；
  - `NotebookEdit`：`.ipynb` 的 `replace` / `insert` / `delete`（`cell_id` / `cell_number`，需先 Read，markdown 去 outputs）；
  - `LSP`：`goToDefinition` / `findReferences` / `hover` / `documentSymbol` / `workspaceSymbol` / `goToImplementation` / `prepareCallHierarchy` / `incomingCalls` / `outgoingCalls`；
  - `EnterWorktree` / `ExitWorktree`：在 Git 仓库 `.kat/worktrees/<slug>` 创建并切换 worktree（分支 `worktree-<slug>`），`keep` / `remove` 退出并恢复原工作目录，同步 `state.workspace`、LSP 根、`cfg.workspace` 与 `runtime.cwd`；
  - `CronCreate` / `CronDelete` / `CronList`：5 段 cron 表达式与 `@hourly/@daily/@weekly/@monthly/@yearly` 等别名，进程内线程调度，到期执行 prompt；
  - `Monitor`：监视后台 Shell 输出（`bash_id`）或文件内容（`file_path` + `pattern`），返回 `Status: matched|completed|timeout`；
  - `Workflow`：内联 DAG（工具步骤 + 子代理步骤，`depends_on`、最多 20 步、去重与环检测、`{{steps.<id>.result}}` 占位符、并行调度、失败传播与 `fail_fast`）；工具步骤经 Pipeline 先过权限校验；
  - `Artifact`：`create` / `list` / `get` 本地 HTML / Markdown / SVG / 文本 / JSON 产物，写 `<artifacts_dir>/<slug>-<hash>/`。
- **Bash 操作系统级沙箱 `src/agentic/harness/sandbox.py`**：`AGENTIC.sandbox_mode`（`off` 默认 / `workspace` / `strict`）；macOS `sandbox-exec` seatbelt profile（`(allow default)` + `(deny file-write*)` 放行 workspace / tmp / tempdir / /dev，strict 追加 `(deny network*)`），Linux `bwrap`（ro-bind /、bind workspace 与 /tmp、strict `--unshare-net`）；后端不可用时返回 `sandbox_unavailable` 错误不静默降级；Bash 输出附 `Sandbox:` 备注；新增 `--sandbox` 启动参数。
- **LSP 客户端 `src/agentic/harness/lsp_client.py`**：标准 JSON-RPC over stdio（`Content-Length` 分帧、reader 线程、能力声明、服务器请求空响应），`LspManager` 按扩展名懒启动（python→`pyright-langserver`、ts/js→`typescript-language-server`、go→`gopls`、rust→`rust-analyzer`，支持 `AGENTIC.lsp_servers` 覆盖），`format_lsp_result` 格式化结果。
- **定时调度 `src/agentic/harness/scheduler.py`**：`parse_cron` / `CronSchedule.matches` / `next_fire` / `CronStore`（线程安全增删查、tick、一次性任务、`summary`、`stop`）。
- **多模态 Read**：`Read` 识别 `.png/.jpg/.jpeg/.gif/.webp/.bmp`（≤5MB）→ `pending_images`（最多 4 张）→ Runtime 工具轮后生成带 `image_url`（base64 data URL）的 `HumanMessage` 并发出 `context_injected`；写入会话历史 / `RunResult.messages` / 日志前脱敏为 `[image]`，token 估算按每张约 850 计。
- **配置**：`AGENTIC.sandbox_mode`（`KAT_AGENTIC_SANDBOX_MODE`）、`lsp_enabled`（`KAT_AGENTIC_LSP_ENABLED`）、`lsp_servers`（`KAT_AGENTIC_LSP_SERVERS`）、`artifacts_dir`（默认 `~/.kat/artifacts`）；默认 `token_window` 20000 → **128000**。

## 变更

- `register_builtin_tools` 新增参数：`sandbox_mode`、`artifacts_dir`、`lsp_servers`、`lsp_enabled`、`lsp_client_factory`、`cron_runner`、`cron_tick_interval`、`subagent_runner`、`tool_runner`、`tool_provider`、`plan_controller`、`on_workspace_change`、`register_advanced`；`_BuiltinState` 扩展相应字段与 `add_image/pop_images/enter_subagent/leave_subagent/close_all`（`close_all` 同时关闭后台 Shell、LSP 客户端与 Cron 线程）。
- `permissions.py`：只读清单加入 `EnterPlanMode` / `ExitPlanMode` / `ToolSearch` / `LSP` / `CronList` / `Monitor`；写清单加入 `NotebookEdit` / `Agent` / `Workflow` / `Artifact` / `EnterWorktree` / `ExitWorktree` / `CronCreate` / `CronDelete`；`accept_edits` 放行 `Write` / `Edit` / `NotebookEdit`。
- `runtime.py`：`_to_chat_dicts(..., sanitize=)`、多模态消息注入与 `_pop_builtin_images()`、`_finalize` 对历史脱敏。
- `pipeline.py`：装配 `PlanModeController` 与新回调；`_run_subagent` / `_run_workflow_tool` / `_run_cron_job` / `_on_builtin_workspace_change`。
- `llm.py` / `context.py` / `disclosure.py`：消息文本提取兼容多模态块（图片占位 `[image]`）、token 估算与摘要截断、`is_system_reminder_text` 支持 list content。
- `cli.py`：新增 `--sandbox`（根解析器与各子命令）、补全取值、banner 显示 `sandbox=`、`/config` 展示 `sandbox_mode/lsp_enabled/artifacts_dir/token_window`。
- `self_tools.py`：`agent_status` 增加 `sandbox_mode/lsp_enabled/artifacts_dir/token_window`。
- `system_coding.md` 增补扩展工具、多模态 Read、沙箱与编排工具的使用约定。

## 修复

- **子代理深度保护**：嵌套深度由 `threading.local` 改为 `ContextVar`，避免 `ToolRegistry` 将带超时的工具调用放入 `ThreadPoolExecutor` 线程后丢失外层深度导致可无限递归。
- **LSP `documentSymbol` 位置缺失**：LSP `DocumentSymbol` 响应本身不带 `uri`，`format_lsp_result(..., file_path=...)` 会补上当前文件相对路径。
- **Worktree slug**：名称统一转小写并清洗非法字符（`Feature-1` → `feature-1`）。

## 文档与测试

- 新增 `docs/agentic/12-advanced-tools.md`（14 个工具、配置、子代理、规划模式、ToolSearch、NotebookEdit、LSP、多模态、Worktree、Cron、Monitor、Workflow、Artifact、Bash 沙箱、剩余边界、测试）；
- 更新 `docs/agentic/10-builtin-tools.md`（30 工具全景、注入回调、扩展工具表）、`11-coding-agent.md`（配置、权限建议、差距现状改为已补齐说明）、`06-permissions.md`（只读 / 写清单与 `accept_edits`）、`05-model-and-fallback.md`（默认 128000）、`03-cli-reference.md`（`--sandbox`）、`docs/agentic.md`（12 文档索引、`artifacts_dir` 路径）、`README.md`、`README_EN.md`、`conf.yaml.example`、`src/agentic/prompts/templates/README.md`（子代理模板）。
- 新增 `tests/test_advanced_tools.py`（17 项，全离线）：注册与权限分类、`token_window` 默认 128000 与环境变量、Read 图片多模态注入与历史脱敏、ToolSearch、规划模式审批拒绝/批准、NotebookEdit 三模式、LSP（假客户端 + 真实 stdio 分帧假 server）、Agent 校验与嵌套深度（穿透超时线程池）、Pipeline 子代理集成与 `accept_edits`/Workflow 权限闸门、Worktree keep/remove、Cron 解析/调度/工具、Monitor（Shell 匹配、文件超时与定时写入）、Workflow DAG 占位符/失败传播/环检测、Artifact create/list/get、沙箱命令构建与 Bash 输出 `Sandbox:` 备注。
- 更新 `tests/test_harness_enhancements.py`：默认 `token_window` 断言 20000 → 128000。

## 验证

```bash
KAT_AGENTIC_LLM_FALLBACK_MODEL='{}' KAT_AGENTIC_BASE_URL="" KAT_AGENTIC_API_KEY="" KAT_AGENTIC_MODEL="" \
  .venv/bin/python -m pytest -o addopts="" --basetemp=/tmp/kat_adv tests/test_advanced_tools.py -q
# 17 passed

KAT_AGENTIC_LLM_FALLBACK_MODEL='{}' KAT_AGENTIC_BASE_URL="" KAT_AGENTIC_API_KEY="" KAT_AGENTIC_MODEL="" \
  .venv/bin/python -m pytest -o addopts="" --basetemp=/tmp/kat_full tests -q
# 221 passed, 8 failed（均为既有环境性失败：6 项 kat_home 目录 EEXIST、1 项 interrupt_after_llm_round、1 项 model_options 缺少 BASIC_MODEL 槽位）
```
