# 11 · 编码 Agent：写代码与创建工程能力

> 系列文档：[返回使用主文档](../agentic.md) · 相关：[10 · 内置工具](10-builtin-tools.md)、[06 · 权限审批](06-permissions.md)、[03 · CLI 参考](03-cli-reference.md)

本文说明 kat-agent 目前能否像 Claude Code 一样「写代码、创建工程」，以及为补齐差距新增的能力、配置方式和仍存在的边界。

## 1. 结论：可以，但此前缺 6 块拼图

迁移 Claude 风格内置工具（Read/Write/Edit/Glob/Grep/Bash/WebFetch/WebSearch/任务族/AskUserQuestion）后，
工具层已经具备读写文件、搜索代码、执行命令与联网查资料的能力，但此前仍不足以稳定完成「创建工程 / 多文件修改 / 启动服务验证」这类编码任务，主要缺口与本次补齐情况：

| 缺口 | 表现 | 本次补齐 |
|---|---|---|
| 缺少编码型 System Prompt | 默认用客服提示词，没有工具使用规范、规划与验证工作流、拒绝/纠错约定 | 新增 `system_coding.md` 与 `agent_profile` 配置；system prompt 追加运行环境块（workspace / OS / Shell / 日期） |
| 步数预算太小 | `max_steps` 默认 8，多文件工程走不完「探索 → 写入 → 测试 → 修复」 | 默认提升到 24（`AGENTIC.max_steps` / `KAT_AGENTIC_MAX_STEPS` 可调） |
| 多轮丢失工具轨迹 | 下一轮只看得到上一轮最终回答，模型不知道读过/改过哪些文件 | Runtime 按 `conversation_id` 保存完整轮次历史（assistant `tool_calls` + `tool` 结果 + 摘要），下一轮原样续接 |
| 缺少后台命令能力 | 起开发服务器 / watch / 长构建会阻塞 ReAct 循环直到超时 | `Bash` 新增 `run_in_background`，新增 `BashOutput`（增量读取 / 阻塞等待 / 正则过滤）与 `KillShell`（按进程组终止） |
| 工作目录不可见、不可切换 | 只能靠启动目录 / 配置文件，交互中无法换项目 | 新增 `--workspace`、`/workspace [路径]`、启动 banner 与 `/config` 展示；`set_workspace()` 同步文件工具、Bash、KAT.md 查找目录 |
| 审批繁琐 & 缓存不安全 | 每次 Write/Edit/Bash 都要确认；动作型请求可能命中语义缓存而跳过执行 | 新增 `accept_edits` 权限模式（只读 + Write/Edit 放行，Bash/Web 仍需审批）；编码角色不使用语义缓存，执行过非只读工具的回答不写入缓存 |

## 2. 配置

```yaml
AGENTIC:
  builtin_tools_enabled: true     # 注册 Claude 风格内置工具（默认 true）
  agent_profile: auto             # auto(默认) / coding / assistant / customer_service
  workspace: /path/to/project     # 文件/命令工具工作根目录；留空用进程当前目录
  max_steps: 24                   # ReAct 最大 LLM 轮次（每个工具结果算一轮）
  token_window: 128000            # 默认 128000，可按模型窗口调小/调大（model_token_windows 可按模型覆盖）
  sandbox_mode: off               # Bash OS 沙箱：off / workspace / strict（见 12 文档）
  lsp_enabled: true               # LSP 语言服务器（定义/引用/悬浮/符号）
  artifacts_dir: artifacts        # Artifact 产物目录（默认 ~/.kat/artifacts）
  permissions:
    enabled: true
    mode: accept_edits            # 编码推荐：Read/Write/Edit/NotebookEdit 放行，Bash/Web 审批
```

- `agent_profile: auto`：启用内置工具时解析为 `coding`，关闭内置工具时解析为 `customer_service`。也可用环境变量 `KAT_AGENTIC_AGENT_PROFILE` 或启动参数 `--agent-profile` 指定。
- 编码角色（`coding`）的 System Prompt 使用 `src/agentic/prompts/templates/system_coding.md`，并在检测到 `Read` / `Bash` 等编码工具已注册时追加 `agent_environment.md` 渲染的运行环境块。
- `coding` 角色下 `route` 不再查询语义缓存，`handle()` 也不会把动作型回答写入缓存；其他角色下，只要本轮执行过任何非只读工具（`Write` / `Edit` / `Bash` / `Web*` / MCP / 自定义工具等），同样不会写入缓存，避免「缓存命中导致文件没写」。

## 3. 工作流（System Prompt 约定）

`system_coding.md` 约束模型按 Claude Code 的方式工作：

1. 先了解现状：`Glob` / `Grep` / `Read` 看目录、依赖与约定，不凭空假设；
2. 多步骤先列计划：`TaskCreate` / `TaskUpdate` 或 `TodoWrite` 拆分可验证任务；
3. 小步修改、及时验证：优先 `Edit` 精确替换（改已有文件前必须 `Read`），新建/重写才用 `Write`；改完运行构建 / 测试 / 命令验证；
4. 需求不清用 `AskUserQuestion` 给选项；
5. 相同思路失败两次就换方案或说明卡点；
6. 完成后总结改动文件、验证方式与遗留项。

## 4. 后台命令（Bash + BashOutput + KillShell）

```json
{"command": "npm run dev", "run_in_background": true}
```

- 返回 `Command running in background with ID: bash_1`；进程以独立进程组启动（`start_new_session=True`），stdout/stderr 合并收集。
- `BashOutput(bash_id, block=false, timeout=30000, filter="error|warn")`：读取**增量**输出与状态（`Status: running|completed`、`Exit code`）；`block=true` 最多等待 60s 直到有新输出或进程结束；`filter` 为正则，只返回匹配行。
- `KillShell(bash_id)`：向进程组发 `SIGTERM`，2s 未退出再 `SIGKILL`；已退出时返回 `already exited`。
- `BashOutput` / `KillShell` 为只读工具，默认自动放行；后台进程在 `pipeline.close()` 与进程退出（`atexit`）时自动清理，输出缓冲上限 400k 字符（超出丢弃最早内容并提示）。
- 注意：后台输出按字符增量返回，调用方（模型）应读取多次直到 `Status: completed`。

## 5. 跨轮工具轨迹

- `AgentRuntime.run(..., conversation_id=...)` 在一轮完成（无待审批、未中断）后，会把本轮最终消息去掉 system prompt / KAT.md 前缀后，
  按 `conversation_id` 存为会话历史（最多 32 个会话、单会话 80 条消息 / 16 万字符，按 user 轮次边界裁剪，保证 `tool_calls` 与 `tool` 结果成对）。
- 同一会话下一轮优先使用这份历史（含 assistant `tool_calls`、`tool` 结果与上下文摘要标记）；进程重启或新会话则回落到调用方传入的历史（如数据库短期记忆）。
- `resume()` / `time_travel()` 完成后同样同步历史。历史裁剪由 `ContextManager` 按 token 窗口继续压缩（工具输出预览、早期轮次摘要）。

## 6. 工作目录

- 启动参数：`--workspace /path/to/project`；配置：`AGENTIC.workspace`；环境变量：`KAT_AGENTIC_WORKSPACE`。
- 交互终端：`/workspace` 查看当前目录，`/workspace /path/to/project` 切换；启动 banner 与 `/config` 会显示 `workspace` 与 `profile`。
- `AgenticPipeline.set_workspace(path)` 同步更新 `cfg.workspace`、内置工具状态（Read/Write/Glob/Grep/Bash 立即生效）与 `runtime.cwd`（KAT.md 查找目录）。
- 编码角色下，`KAT.md` 与 `~/.kat/KAT.md` 仍按 Claude Code 的位置注入（system prompt 之后、历史之前）。

## 7. 权限建议

| 场景 | 推荐模式 | 说明 |
|---|---|---|
| 交互编码（默认） | `accept_edits` | Read/Write/Edit/NotebookEdit/任务族/AskUserQuestion/BashOutput/KillShell 与只读扩展工具（ToolSearch/LSP/EnterPlanMode/ExitPlanMode/CronList/Monitor）自动放行；`Bash`、`Agent`、`Workflow`、`Artifact`、`EnterWorktree`/`ExitWorktree`、`CronCreate`/`CronDelete`、`WebFetch`、`WebSearch`、MCP 与自定义工具需审批 |
| 保守审查 | `default` | 仅只读工具放行，每次 Write/Edit/Bash 都要确认 |
| 只看方案 | `plan` | 只读规划，写操作直接拒绝 |
| 全自动（无人值守 / 沙箱内） | `auto` | 全部放行，可用 `deny` 精确禁止危险工具 |

## 8. 与 Claude Code 的差距现状

0.1.0.26 已补齐上一版列出的全部剩余差距（详见 [12 · 扩展内置工具与编排能力](12-advanced-tools.md)）：

| 上一版差距 | 0.1.0.26 补齐情况 |
|---|---|
| `Agent` 子代理 / 规划模式 | `Agent`（`general-purpose` / `explore` / `plan`，不可递归、独立上下文）；`EnterPlanMode` / `ExitPlanMode` 配合 `plan` 权限模式与审批通道 |
| `ToolSearch` / `NotebookEdit` / `LSP` / 图片读取 | 全部内置：工具检索；`.ipynb` 编辑；stdio 语言服务器（定义/引用/悬浮/符号/实现/调用层级）；`Read` 图片多模态注入（历史脱敏为 `[image]`） |
| Worktree / Cron / Monitor / Workflow / Artifact | `EnterWorktree` / `ExitWorktree`、进程内 `Cron*`、`Monitor`、内联 DAG `Workflow`、本地 `Artifact` 发布 |
| Bash 无 OS 级沙箱 | `AGENTIC.sandbox_mode: off / workspace / strict`（macOS `sandbox-exec`、Linux `bwrap`，不可用时明确报错不静默降级） |
| `token_window` 默认偏保守 | 默认 20000 → **128000**，仍可按模型用 `model_token_windows` / `LLM.token_window` 覆盖 |

仍存在的边界：

- computer use / browser use 与云端托管工具（web search server tool、code execution、advisor 等）未迁移；
- `Workflow` / `Cron` 为进程内实现（不跨重启持久化调度），`Artifact` 为本地文件产物（无托管发布）；
- 多模态仅支持本地图片文件读取，需要所选模型支持视觉输入；
- Bash 沙箱限制的是命令子进程的写入与网络，文件工具仍受 workspace 解析与权限审批约束；无人值守生产环境仍建议容器化运行并配合 `deny` 规则。

## 9. 验证

```bash
# 离线单测（编码能力 + 扩展工具 + 内置工具/权限/运行时相关）
KAT_AGENTIC_LLM_FALLBACK_MODEL='{}' KAT_AGENTIC_BASE_URL="" KAT_AGENTIC_API_KEY="" KAT_AGENTIC_MODEL="" \
  .venv/bin/python -m pytest -o addopts="" tests/test_coding_capability.py tests/test_advanced_tools.py tests/test_builtin_tools.py tests/test_permissions.py -q

# 交互体验（在目标项目目录内启动）
.venv/bin/python -m src.agentic.cli repl --workspace . --agent-profile coding --permission-mode accept_edits
>>> /workspace
>>> 帮我用 FastAPI 创建一个待办事项服务，包含增删改查和 pytest 测试，并运行测试
```

`tests/test_coding_capability.py` 覆盖：角色解析与编码提示词、环境块注入条件、跨轮工具轨迹、新进程回落到调用方历史、
后台 Bash 输出/等待/过滤/终止、只读权限、`accept_edits` 模式、工作目录切换、编码角色与副作用工具不写缓存。
`tests/test_advanced_tools.py` 覆盖扩展与编排能力（子代理、规划模式、LSP、多模态、Worktree、Cron、Monitor、Workflow、Artifact、沙箱、`token_window` 默认值）。
