# 0.1.0.25 — 编码 Agent 能力补齐（写代码 / 创建工程）

## 背景

上一版迁移了 Claude 风格内置工具（文件 / 命令 / 联网 / 任务 / 提问），但离「像 Claude Code 一样写代码、创建工程」仍差 6 块：编码 System Prompt、步数预算、跨轮工具轨迹、后台命令、工作目录切换、审批与缓存策略。本版逐项补齐，并给出能力评估与剩余差距说明。

## 新增

- **编码 System Prompt 与角色**：新增模板 `src/agentic/prompts/templates/system_coding.md`（探索 → 计划 → 小步修改 → 验证 → 总结的工作流与工具约定）；新增 `agent_environment.md`（workspace / OS / Shell / 日期），当编码工具真实注册时注入 system prompt。
- **`AGENTIC.agent_profile`**：`auto`（默认：启用内置工具→`coding`，否则 `customer_service`）/ `coding` / `assistant` / `customer_service`，支持环境变量 `KAT_AGENTIC_AGENT_PROFILE` 与 `--agent-profile`；`AgenticConfig.resolved_agent_profile()` / `profile_prompt_name()`。
- **后台命令工具**（对齐 Claude Code 的 Bash 后台模式）：
  - `Bash` 新增 `run_in_background` 参数，以独立进程组启动并立即返回 `bash_N`；
  - 新增 `BashOutput`（增量输出、状态/退出码、`block`+`timeout` 等待、`filter` 正则过滤行）与 `KillShell`（SIGTERM→SIGKILL 终止进程组）；
  - 两个新工具加入 `BUILTIN_READ_ONLY_TOOLS` 与权限只读清单；`pipeline.close()` / `atexit` 自动清理后台进程。
- **工作目录运维**：`AgenticPipeline.workspace()` / `set_workspace()`（同步 `cfg.workspace`、内置工具状态、`runtime.cwd` 与 KAT.md 查找目录）；`set_builtin_workspace()` / `close_builtin_tools()` 导出。
- **`accept_edits` 权限模式**：只读工具与 `Write` / `Edit` 自动放行，`Bash` / 联网 / MCP / 自定义工具仍需审批。
- **CLI**：新增 `--workspace`、`--agent-profile` 启动参数；交互命令 `/workspace [路径]` 查看/切换工作目录；启动 banner 与 `/config` 展示 `profile`、`workspace`、`max_steps`；补全模式名包含 `accept_edits`。

## 变更

- **跨轮工具轨迹**：`AgentRuntime` 按 `conversation_id` 保存本轮完整消息（assistant `tool_calls`、`tool` 结果、上下文摘要标记），下一轮作为历史传给模型；`_build_messages` 支持富历史格式，`_from_chat_dicts` 保留 `kat_summary` 元数据；`resume()` / `time_travel()` 完成后同步记录。会话上限 32 个 / 单会话 80 条消息 / 16 万字符，按 user 轮次边界裁剪保证工具调用成对。
- **步数预算**：`max_steps` 默认由 8 提升到 24。
- **语义缓存安全**：`coding` 角色不查询语义缓存、也不写入缓存；其他角色下，执行过任何非只读工具（`permissions.is_read_only_tool()` 为假）的回答不写入语义缓存；中断/待审批的 run 不写入缓存。
- **Pipeline**：`handle()` 按角色选择 System Prompt 模板；向 `runtime.run` 传递 `conversation_id`；构造 `AgentRuntime` 时传入 `cwd=workspace`；`close()` 同时清理后台进程。
- **运行时**：`AgentRuntime.build_system_prompt` 在编码角色且检测到 `Read`/`Bash` 工具时追加运行环境块（测试中无编码工具不注入，避免普通问答 prompt 膨胀）。
- **自省工具**：`agent_status` 增加 `agent_profile`、`workspace`、`builtin_tools_enabled`，配置提示包含 `accept_edits`。
- 更新 `tests/test_agentic.py::test_pipeline_end_to_end` 与 `tests/test_memory_write_policy.py::test_pipeline_records_complete_turn_for_all_branches`：语义缓存命中分支显式使用 `customer_service` 角色（缓存属于客服/知识问答场景）。

## 文档与测试

- 新增 `docs/agentic/11-coding-agent.md`（能力评估、配置、工作流、后台命令、跨轮轨迹、工作目录、权限建议、与 Claude Code 的剩余差距、自测命令）。
- 更新 `docs/agentic/10-builtin-tools.md`、`06-permissions.md`、`08-harness-and-extensions.md`、`03-cli-reference.md`、`docs/agentic.md` 索引、`README.md`、`conf.yaml.example`、`src/agentic/prompts/templates/README.md`。
- 新增 `tests/test_coding_capability.py`（11 项，全离线）：角色解析与编码提示词、环境块注入条件、跨轮工具轨迹、新进程历史回落、后台 Bash 输出/等待/过滤/终止、只读权限、`accept_edits` 模式与补全、工作目录切换、编码角色与副作用工具不写缓存。
