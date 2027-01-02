# 12 · 扩展内置工具与编排能力（子代理 / 规划模式 / LSP / Worktree / Cron / Monitor / Workflow / Artifact / 沙箱）

> 系列文档：[返回使用主文档](../agentic.md) · 相关：[10 · 内置工具](10-builtin-tools.md)、[11 · 编码 Agent](11-coding-agent.md)、[06 · 权限审批](06-permissions.md)

本版在 0.1.0.24/25 已迁移的 16 个基础内置工具之上，继续补齐 Claude Code 的进阶与平台编排能力：
子代理、规划模式、工具检索、Notebook 编辑、LSP、图片多模态读取、Git worktree、进程内定时任务、
输出监视、内联 DAG 工作流、产物发布，以及 Bash 的操作系统级沙箱与更合理的默认 token 窗口。

## 1. 工具全景（共 30 个）

基础 16 个：`Read` / `Write` / `Edit` / `Glob` / `Grep` / `Bash` / `BashOutput` / `KillShell` /
`WebFetch` / `WebSearch` / `TaskCreate` / `TaskGet` / `TaskList` / `TaskUpdate` / `TodoWrite` / `AskUserQuestion`
（详见 [10 · 内置工具](10-builtin-tools.md)）。

新增 14 个（名称在 `src/agentic/harness/builtin_names.py`，实现在 `advanced_tools.py`）：

| 工具 | 作用 | 默认权限（default 模式） |
|---|---|---|
| `Agent` | 启动子代理完成独立子任务（`general-purpose` / `explore` / `plan`） | 需审批 |
| `EnterPlanMode` | 进入规划模式（切换为 `plan` 权限模式，仅只读工具） | 自动放行 |
| `ExitPlanMode` | 提交计划请求用户批准并退出规划模式 | 自动放行（批准动作经 `ask_user` 通道） |
| `ToolSearch` | 按关键词或 `select:Name1,Name2` 检索工具 schema | 自动放行 |
| `NotebookEdit` | 编辑 `.ipynb` 的 cell（replace / insert / delete） | 需审批（`accept_edits` 放行） |
| `LSP` | 语言服务器查询：定义 / 引用 / 悬浮 / 符号 / 实现 / 调用层级 | 自动放行 |
| `EnterWorktree` | 在 Git 仓库创建并切换到新 worktree | 需审批 |
| `ExitWorktree` | 退出 worktree（keep / remove） | 需审批 |
| `CronCreate` | 创建进程内定时任务（cron 表达式或 `@hourly` 等别名） | 需审批 |
| `CronDelete` | 删除定时任务 | 需审批 |
| `CronList` | 列出定时任务与下次触发时间 | 自动放行 |
| `Monitor` | 监视后台 Shell 输出或文件内容直至匹配 / 结束 / 超时 | 自动放行 |
| `Workflow` | 执行内联 DAG 工作流（工具步骤 + 子代理步骤，支持并行与依赖） | 需审批 |
| `Artifact` | 发布 / 列出 / 读取本地 HTML / Markdown / SVG / 文本 / JSON 产物 | 需审批 |

`ToolSearch`、`LSP`、`CronList`、`Monitor`、`EnterPlanMode`、`ExitPlanMode` 属于只读工具；其余归为写 / 编排类，按权限模式审批。

## 2. 配置

```yaml
AGENTIC:
  # 默认 token 窗口由 20000 提升到 128000（长会话编码更合理），可按模型覆盖
  token_window: 128000
  model_token_windows:
    deepseek-chat: 128000
  # Bash 操作系统级沙箱：off（默认，不包装）/ workspace（限制写工作目录与临时目录）/ strict（额外禁网络）
  sandbox_mode: off
  # LSP 语言服务器（默认开启；未安装的命令自动跳过并提示）
  lsp_enabled: true
  # 可覆盖默认映射：python -> pyright-langserver --stdio，ts/js -> typescript-language-server --stdio，
  # go -> gopls，rust -> rust-analyzer
  lsp_servers: {}
  # Artifact 产物目录，默认 ~/.kat/artifacts（相对路径相对 ~/.kat 解析）
  artifacts_dir: artifacts
```

对应环境变量：`KAT_AGENTIC_TOKEN_WINDOW`、`KAT_AGENTIC_SANDBOX_MODE`、`KAT_AGENTIC_LSP_ENABLED`、
`KAT_AGENTIC_LSP_SERVERS`（JSON 对象）、`KAT_AGENTIC_ARTIFACTS_DIR`（经配置文件 `artifacts_dir`）。
`--sandbox off|workspace|strict` 可在启动参数覆盖，交互终端 `/config` 与自省工具 `agent_status` 展示当前值。

`register_builtin_tools` 新增注入点（Pipeline 已自动装配）：
`subagent_runner(prompt, subagent_type, max_steps) -> str`、`tool_runner(name, arguments) -> str`、
`tool_provider() -> [schema]`、`plan_controller`、`on_workspace_change(path)`、`cron_runner(job) -> str`、
`lsp_servers` / `lsp_enabled` / `lsp_client_factory`、`sandbox_mode`、`artifacts_dir`。

## 3. Agent 子代理

```json
{"prompt": "梳理 src/agentic/harness 的模块职责", "subagent_type": "explore", "max_steps": 12}
```

- 子代理是轻量 `AgentRuntime`：共享同一个 `ToolRegistry`、LLM、MCP 与中断控制器，工作目录为当前 workspace；**不继承主对话历史**，prompt 必须自包含。
- 三种类型：
  - `general-purpose`（默认）：全部工具，模板 `subagent_general.md`；
  - `explore`：只读工具子集 + 独立 `plan` 权限（只读放行、写拒绝），模板 `subagent_explore.md`；
  - `plan`：同 `explore`，偏向输出实施计划。
- 子代理排除递归编排工具（`Agent` / `AskUserQuestion` / `EnterPlanMode` / `ExitPlanMode` / `EnterWorktree` / `ExitWorktree` / `CronCreate` / `CronDelete` / `Workflow`），并额外有嵌套深度保护（`max_subagent_depth=1`，基于 ContextVar，能穿透工具超时线程池）。
- 子代理不写语义缓存、不产生新的会话历史；返回格式 `[subagent:<type>]\n<结果>`（结果超过 2 万字符截断）。失败时返回 `Error: subagent failed: ...`。

## 4. 规划模式（EnterPlanMode / ExitPlanMode）

- `EnterPlanMode` 记录当前权限模式并把权限切到 `plan`（写操作全部拒绝，只读放行），返回提示；重复进入无副作用。
- 规划完成后调用 `ExitPlanMode(plan="...")`：把计划作为问题交给 `ask_user` 通道请求批准。
  - 回答包含「继续规划 / 拒绝 / 不批准 / 取消」或 `n / no / deny / 2` → 保持 `plan` 模式，提示继续完善；
  - 其他回答（含「批准 / 同意 / yes / y / 1」或默认回车）→ 恢复进入前的权限模式；
  - 无审批通道时自动批准，适合无人值守脚本。
- 与 `plan` 权限模式配合使用；交互终端里审批走现有 `ask_user` 回调。

## 5. ToolSearch

- `query` 支持两种形式：`select:Name1,Name2` 精确选取；或关键词匹配（名称命中加权、描述 / 关键词命中）。`max_results` 默认 5、最大 20。
- 返回 JSON：`{"query": ..., "count": N, "tools": [{"name", "description", "parameters"}]}`；无匹配返回 `No tools matched query: ...`。
- 工具来源为 `tool_provider()`（Pipeline 中即当前 registry 全部 schema，含 MCP 工具）。

## 6. NotebookEdit

- 仅支持 `.ipynb`，且遵循 read-before-edit：需先 `Read` 该文件（或已通过 Write 创建）。
- 定位：`cell_id` 或 `cell_number`（0 起）；`edit_mode` 默认 `replace`，另有 `insert` / `delete`。
- `insert` 需 `new_source`（`cell_type` 默认 `code`），生成递增的 `cell-N` id；`markdown` cell 写回时去除 `outputs` / `execution_count`；文件以 `indent=1` 序列化写回。

## 7. LSP

- `operation`：`goToDefinition`、`findReferences`、`hover`、`documentSymbol`、`workspaceSymbol`、`goToImplementation`、`prepareCallHierarchy`、`incomingCalls`、`outgoingCalls`。
- 支持 `filePath` + `line` / `character`（均 1 起）以及 `workspaceSymbol` 的 `query`。
- 实现为标准 JSON-RPC over stdio（`Content-Length` 分帧 + reader 线程 + 能力声明）；按文件扩展名选择语言服务器，未安装对应命令时返回可读错误。
- 客户端按需懒启动，`LspManager.set_workspace()` 在 worktree 切换或 `set_workspace` 时关闭旧客户端；`pipeline.close()` / `atexit` 统一关闭。
- `documentSymbol` 结果会补上当前文件的相对路径（LSP `DocumentSymbol` 本身不带 uri）。

## 8. 图片读取（多模态 Read）

- `Read` 识别 `.png / .jpg / .jpeg / .gif / .webp / .bmp`，上限 5MB；返回 `Image file: <path> (<mime>, <bytes> bytes)` 并将图片放入待注入队列（最多保留最近 4 张）。
- Runtime 在工具轮结束后把队列转成一条 `HumanMessage`：文本为 `<system-reminder>` 说明 + 多个 `image_url`（base64 data URL），并发出 `context_injected` 事件；仅在线 LLM 调用时携带原图。
- 写入会话历史、`RunResult.messages` 与日志前会脱敏为 `[image]` 占位，避免 base64 撑爆存储；token 估算按每张约 850 token 计。
- 真实 OpenAI 兼容端点需模型支持视觉输入（如 `gpt-4o`、`qwen-vl-*`）；纯文本模型会忽略或报错，请按模型选择。

## 9. EnterWorktree / ExitWorktree

- `EnterWorktree(name)`：要求当前目录在 Git 仓库内；在仓库根下创建 `.kat/worktrees/<slug>`，分支名 `worktree-<slug>`（`slug` 由 name 转小写并清洗非法字符，缺省 `wt-<时间戳>`）；创建后同步切换 `state.workspace`、LSP 根目录、`cfg.workspace` 与 `runtime.cwd`。
- `ExitWorktree(action)`：`keep`（默认）恢复原工作目录并保留 worktree 与分支；`remove` 恢复后执行 `git worktree remove --force` 并 `git branch -D`。
- 同一时间只支持一个 worktree 会话；处于 worktree 中再次 `EnterWorktree` 会提示先退出。

## 10. CronCreate / CronDelete / CronList

- 表达式支持 5 段（分 时 日 月 周）：`*`、`*/n`、`a-b`、`a-b/n`、逗号列表，周字段 `0` 与 `7` 均表示周日；以及别名 `@hourly / @daily / @midnight / @weekly / @monthly / @yearly / @annually`。
- `CronCreate(cron, prompt, name?, recurring=true)` 返回任务 ID 与下次触发时间；`recurring=false` 为一次性任务（触发后自动停用）。
- 调度器为进程内线程（默认每 15 秒 tick 一次），未提供 `cron_runner` 时只登记不触发；Pipeline 中到期任务以独立 `conversation_id=cron_<id>`、不读写语义缓存的方式执行 prompt。
- 任务保存在当前进程内存中，`pipeline.close()` 停止调度线程。

## 11. Monitor

- 二选一监视目标：`bash_id`（后台 Shell，来自 `Bash run_in_background`）或 `file_path`（文件内容）。
- `pattern` 为正则：Shell 模式匹配新增/已有输出行，文件模式匹配文件文本（文件模式必填 pattern；Shell 模式缺省时等待进程结束）。
- `timeout` 默认 30000ms、最大 300000ms；`poll_interval` 默认 500ms。
- 返回 `Status: matched | completed | timeout` 及匹配行 / 末尾片段；适合「等开发服务器就绪」「等日志出现关键字」「等构建产物写出」。

## 12. Workflow

```json
{
  "name": "查依赖并总结",
  "steps": [
    {"id": "a", "tool": "Read", "arguments": {"file_path": "pyproject.toml"}},
    {"id": "b", "tool": "Grep", "arguments": {"pattern": "dependencies", "path": "."}, "depends_on": ["a"]},
    {"id": "c", "agent": "总结 {{steps.b.result}} 里的主要依赖", "subagent_type": "explore", "depends_on": ["b"]}
  ],
  "max_parallel": 4,
  "fail_fast": true
}
```

- 每步提供 `id` + `tool`/`arguments` 或 `id` + `agent`（可带 `subagent_type`）；`depends_on` 声明依赖；最多 20 步，重复 id 与环会在执行前报错。
- 参数 / agent 文本中的 `{{steps.<id>.result}}` 会替换为依赖步骤结果；基于 `ThreadPoolExecutor` 调度可并行步骤。
- 失败传播：前置失败时依赖步骤标记 `dependency failed`；`fail_fast=true`（默认）时剩余未调度步骤标记 `skipped`。
- 工具步骤经 `tool_runner` 执行并**先做权限校验**（Pipeline 中 `_run_workflow_tool` 调 `permissions.check`，被拒绝返回 `{"ok": false, "error": "permission_denied", ...}`）；返回各步骤结果 JSON。

## 13. Artifact

- `create`：`title` + `content` + `kind`（`html` / `markdown`（默认，落盘 `.md`）/ `svg` / `text` / `json`）；写入 `artifacts_dir/<slug>-<hash>/index.<ext>` 与 `meta.json`，返回 ID 与 `file://` 地址。
- `list`：列出全部产物（ID、标题、类型、路径）；`get`：按 ID 读取内容（`id` 拒绝绝对路径与 `..`）。
- 适合把报告、图表、演示页发布成本地文件在浏览器打开查看，不依赖外部服务。

## 14. Bash 操作系统级沙箱

| `sandbox_mode` | 行为 |
|---|---|
| `off`（默认） | 不包装命令，仅靠权限审批兜底 |
| `workspace` | 文件写入限制在 workspace、临时目录（`/tmp`、`/private/tmp`、`/private/var/tmp`、系统 tempdir）与 `/dev`；允许网络 |
| `strict` | 在 `workspace` 基础上禁止网络访问 |

- macOS 使用系统自带 `sandbox-exec -p <seatbelt profile>`（`(allow default)` + `(deny file-write*)` + 放行上述目录，strict 追加 `(deny network*)`）。
- Linux 使用 `bwrap --die-with-parent --ro-bind / / --bind <ws> <ws> --bind /tmp /tmp --dev /dev --proc /proc`，strict 追加 `--unshare-net` 并 `--chdir <ws>`。
- 后端不可用（非 macOS/Linux 或缺少 `sandbox-exec` / `bwrap`）时不静默降级：返回 `Error: sandbox_unavailable: ...`；`sandbox_mode=off` 不受影响。
- 前台与后台 Bash 都走同一包装；输出附带 `Sandbox: <note>` 行说明实际执行方式（如 `sandbox-exec (workspace)` / `not wrapped`）。
- 边界：沙箱限制的是 Bash 子进程的文件写入与网络，不限制 Read/Write/Edit/Glob/Grep 等内置文件工具（它们仍受 workspace 解析与权限审批约束）；生产无人值守仍建议容器化并配合 `deny` 规则。

## 15. 与 Claude Code 仍存在的边界

- 未迁移：computer use / browser use / 云端托管工具（web search server tool、code execution server tool、advisor 等）；
- `Skill` 对应已有的 `load_skill`、`memory` 对应 `recall_memory`，命名未改为 Claude 原名；
- `Workflow` / `Cron` 为进程内实现（非持久化跨重启调度），`Monitor` 与 `Artifact` 为本地文件能力；
- 多模态图片仅支持本地图片文件读取（无剪贴板 / 截图捕获）；需所选模型支持视觉输入。

## 16. 测试

```bash
KAT_AGENTIC_LLM_FALLBACK_MODEL='{}' KAT_AGENTIC_BASE_URL="" KAT_AGENTIC_API_KEY="" KAT_AGENTIC_MODEL="" \
  .venv/bin/python -m pytest -o addopts="" tests/test_advanced_tools.py tests/test_builtin_tools.py tests/test_coding_capability.py -q
```

`tests/test_advanced_tools.py` 覆盖：注册与权限分类、默认 `token_window=128000` 与环境变量、Read 图片多模态注入与历史脱敏、
ToolSearch（select / 关键词）、规划模式进出与审批拒绝 / 批准、NotebookEdit 三种模式与 read-before-edit、LSP（假客户端 + 真实 stdio 假 server 分帧）、
Agent 校验与嵌套深度保护、Pipeline 子代理集成、Workflow 权限闸门、Worktree keep / remove、Cron 解析 / 调度 / 工具、
Monitor（后台 Shell 匹配、文件超时与定时写入匹配）、Workflow DAG 占位符与失败传播 / 环检测、Artifact 创建 / 列表 / 读取、沙箱命令构建与 Bash 输出备注。
