# 10 · Claude 风格内置工具（基础 16 个 + 扩展编排 14 个）

> 系列文档：[返回使用主文档](../agentic.md)

对齐 Claude Code 的内置工具能力与命名：把常用的文件读写、代码搜索、命令执行、联网检索、任务清单与向用户提问等能力，作为普通工具注册进 `ToolRegistry`，由现有权限层统一管控（只读工具自动放行，写文件 / 命令 / 联网工具默认需审批）。

## 1. Claude 内置工具全景与本工程迁移范围

Claude 的工具分两套体系：

| 体系 | 代表工具 |
|---|---|
| **Claude Code 内置工具** | `Read` / `Write` / `Edit` / `Glob` / `Grep` / `Bash` / `NotebookEdit` / `LSP` / `WebFetch` / `WebSearch` / `Agent`(子代理) / `Skill` / `AskUserQuestion` / `TaskCreate` / `TaskGet` / `TaskList` / `TaskUpdate` / `TodoWrite` / `ToolSearch` / `EnterPlanMode` / `ExitPlanMode` / `EnterWorktree` / `ExitWorktree` / `CronCreate` / `CronDelete` / `CronList` / `Monitor` / `Workflow` / `Artifact` 等（约 30 个） |
| **Claude API 内置工具** | server tools：`web_search_*` / `web_fetch_*` / `code_execution_*` / `tool_search_tool_*` / `mcp_toolset` / `advisor_*`；client tools：`memory_20250818` / `bash_20250124` / `text_editor_*` / `computer_toolset_*` / `browser_toolset_*` / `wait_*` |

本次已迁移到 kat-agent 的基础工具（工具名对齐 Claude Code 原名，0.1.0.24/25）：

| 工具 | 对齐 Claude | 作用 | 权限（default 模式） |
|---|---|---|---|
| `Read` | Read | 读取文本文件（带行号，支持 `offset` / `limit` 分段） | 自动放行 |
| `Write` | Write | 创建 / 覆盖写文件（自动建父目录；覆盖已有文件前需先 Read） | 需审批 |
| `Edit` | Edit | 精确字符串替换（要求先 Read、`old_string` 唯一，可 `replace_all`） | 需审批 |
| `Glob` | Glob | 按 glob 模式找文件（支持 `**` 与 `{a,b}`，按 mtime 倒序） | 自动放行 |
| `Grep` | Grep | 正则搜索文件内容（`glob`/`type` 过滤、上下文、`files_with_matches`/`content`/`count`） | 自动放行 |
| `Bash` | Bash | 在 workspace 下执行 Shell 命令（返回退出码 / stdout / stderr）；`run_in_background=true` 可后台运行 | 需审批 |
| `BashOutput` | BashOutput | 读取后台 Shell 的增量输出与状态（`block` 阻塞等待、`filter` 正则过滤行） | 自动放行 |
| `KillShell` | KillShell | 终止后台 Shell（向进程组发送 SIGTERM / SIGKILL） | 自动放行 |
| `WebFetch` | WebFetch | 抓取 URL 内容，HTML 转文本，有模型时按 `prompt` 提取/总结 | 需审批 |
| `WebSearch` | WebSearch | 网页搜索（标题 / URL / 摘要，支持域名白名单 / 黑名单） | 需审批 |
| `TaskCreate` | TaskCreate | 创建任务 | 自动放行 |
| `TaskGet` | TaskGet | 获取任务详情 | 自动放行 |
| `TaskList` | TaskList | 列出全部任务及状态 | 自动放行 |
| `TaskUpdate` | TaskUpdate | 更新状态 / 字段 / 依赖（`addBlocks` / `addBlockedBy`），`status=deleted` 删除 | 自动放行 |
| `TodoWrite` | TodoWrite（兼容） | 整体替换待办清单（与 Task* 共用同一份存储） | 自动放行 |
| `AskUserQuestion` | AskUserQuestion | 向用户提出 1-4 个带选项的问题（单选 / 多选） | 自动放行 |

> 编码场景的完整工作流、`accept_edits` 权限模式、跨轮工具轨迹与工作目录切换见 [11 · 编码 Agent](11-coding-agent.md)。

0.1.0.26 继续补齐的 14 个扩展与编排工具（详见 [12 · 扩展内置工具与编排能力](12-advanced-tools.md)）：

| 工具 | 对齐 Claude | 作用 | 权限（default 模式） |
|---|---|---|---|
| `Agent` | Agent（子代理） | 启动子代理（`general-purpose` / `explore` / `plan`），独立上下文、不可递归 | 需审批 |
| `EnterPlanMode` / `ExitPlanMode` | 同名 | 进入只读规划模式 / 提交计划请求批准并恢复权限模式 | 自动放行 |
| `ToolSearch` | ToolSearch | 按关键词或 `select:Name1,Name2` 检索工具 schema（延迟发现） | 自动放行 |
| `NotebookEdit` | NotebookEdit | 编辑 `.ipynb` cell（replace / insert / delete，需先 Read） | 需审批（`accept_edits` 放行） |
| `LSP` | LSP | 语言服务器查询：定义 / 引用 / 悬浮 / 符号 / 实现 / 调用层级 | 自动放行 |
| `EnterWorktree` / `ExitWorktree` | 同名 | 创建并切换到 Git worktree / 退出（keep / remove） | 需审批 |
| `CronCreate` / `CronDelete` / `CronList` | 同名 | 进程内定时任务（5 段 cron 或 `@daily` 等别名）的创建 / 删除 / 列表 | 写需审批，List 自动放行 |
| `Monitor` | Monitor | 等待后台 Shell 输出或文件匹配正则 / 结束 / 超时 | 自动放行 |
| `Workflow` | Workflow | 内联 DAG 工作流：工具步骤 + 子代理步骤、`depends_on`、并行与失败传播 | 需审批（内部工具步骤仍逐个过权限） |
| `Artifact` | Artifact | 发布 / 列表 / 读取本地 HTML / Markdown / SVG / 文本 / JSON 产物 | 需审批 |

`Read` 同时支持图片多模态读取（`.png/.jpg/.jpeg/.gif/.webp/.bmp`，≤5MB，转 `image_url` 消息注入，最多 4 张）；`Bash` 支持操作系统级沙箱（`AGENTIC.sandbox_mode: off|workspace|strict`）。

`Skill` 对应已有的 `load_skill`（渐进式披露），`memory` / `recall_memory` 对应已有的 `recall_memory`；computer / browser use 与云端托管工具等尚未迁移。

## 2. 注册与配置

内置工具由 `register_builtin_tools(registry, cfg, ...)`（`src/agentic/harness/builtin_tools.py`）注册，`AgenticPipeline` 在 `cfg.builtin_tools_enabled` 为 true 时自动调用；`AgentRuntime` 在 `tool_names is None`（未显式限定工具集）时会把已注册的内置工具始终附加给模型，不会被 skill 声明的工具子集隐藏。

```yaml
AGENTIC:
  builtin_tools_enabled: true   # 关闭后不注册内置工具（KAT_AGENTIC_BUILTIN_TOOLS_ENABLED=0）
  workspace: ""                 # 文件/命令工具的工作根目录；留空用进程当前目录（KAT_AGENTIC_WORKSPACE 可覆盖）
  sandbox_mode: off             # Bash OS 沙箱：off / workspace / strict（--sandbox 可覆盖）
  lsp_enabled: true             # 是否启用 LSP 语言服务器（KAT_AGENTIC_LSP_ENABLED）
  lsp_servers: {}               # 自定义语言 -> 命令映射（KAT_AGENTIC_LSP_SERVERS JSON）
  artifacts_dir: artifacts      # Artifact 产物目录，相对 ~/.kat 解析
```

直接使用 `AgentRuntime`（非 pipeline）时手动注册：

```python
from src.agentic import AgenticConfig, ToolRegistry, AgentRuntime, load_skills
from src.agentic.harness import register_builtin_tools

cfg = AgenticConfig.load()
registry = ToolRegistry(cfg)
register_builtin_tools(registry, cfg, workspace="/path/to/project")

rt = AgentRuntime(cfg, registry, skills=load_skills(cfg.skills_dir))
print(rt.run("读一下 README.md 的前 40 行").answer)
```

`register_builtin_tools` 还支持注入外部依赖（便于离线测试 / 自定义网络层）：

- `llm` / `summarize(prompt, content) -> str`：`WebFetch` 的页面提取模型（默认提示词模板 `web_fetch_extract.md`；未提供时直接返回正文）；
- `fetcher(url, timeout) -> FetchedPage(content_type, body)`：替换默认 urllib 抓取；
- `searcher(query, limit) -> [{title, url, snippet}]`：替换默认 DuckDuckGo HTML 搜索；
- `ask_user(questions) -> {question: answer}`：`AskUserQuestion` 的交互回调；返回 `None` 时视为无通道；
- `subagent_runner(prompt, subagent_type, max_steps)` / `tool_runner(name, arguments)` / `tool_provider()`：`Agent`、`Workflow`、`ToolSearch` 的回调（Pipeline 默认装配）；
- `plan_controller`：`EnterPlanMode` / `ExitPlanMode` 的规划模式控制器；`on_workspace_change(path)`：worktree 切换后的同步回调；
- `cron_runner(job)`：Cron 到期执行回调；`lsp_client_factory(cmd, root)`：自定义 LSP 客户端（测试用）。

## 3. 关键行为

### 3.1 文件工具与 Read-before-Edit

- 相对路径相对 `workspace` 解析；支持 `~` 与绝对路径；`Read` 返回 `行号\t内容` 格式，默认最多 2000 行、单行最多 2000 字符，超出提示用 `offset` 继续。
- 通过 `Read` 读过的文件会被记录；`Edit` 以及覆盖已有文件的 `Write` 要求先 `Read`（对齐 Claude Code），新文件可直接 `Write`。
- `Edit` 要求 `old_string` 非空、与 `new_string` 不同、默认在文件中唯一；多处匹配时返回错误并提示补充上下文或 `replace_all=true`。
- 二进制文件（含 `\0` 字节）读取时报错；工具错误统一返回 `Error: ...` 文本（不抛异常、不触发重试）。

### 3.2 Glob / Grep

- `Glob` 支持 `**`、`*.{py,txt}` 花括号，按修改时间倒序，默认最多 100 条（`limit` 可调）。
- `Grep` 默认 `output_mode=files_with_matches`；`content` 输出 `path:line:content`，上下文行以 `path-line-content` 展示（`-A/-B/-C`）；`count` 输出 `path:count` 加总计。支持 `-i`、`-n`、`-o`、`multiline`、`glob`、`type`、`head_limit`、`offset`。
- `Grep` 默认跳过 `.git`、`node_modules`、`.venv`、`__pycache__` 等目录以及 >2MB 或二进制文件。

### 3.3 Bash / BashOutput / KillShell

- 通过 `/bin/bash -c` 在 `workspace` 下执行，返回 `Exit code` 与 stdout/stderr；输出超过 30000 字符自动截断（保留首尾）。
- `timeout` 单位为**毫秒**（对齐 Claude Code），默认 120000，最大 600000；该工具在注册时单独放宽了超时，不受全局 `tool_timeout`（默认 30s）限制。
- `run_in_background=true`：以独立进程组后台启动并立即返回 `Command running in background with ID: bash_N`，用于开发服务器、watch、长构建等；输出由 `BashOutput` 增量读取（`block`/`timeout` 等待新输出或结束，`filter` 正则过滤行），用 `KillShell` 终止进程组；缓冲上限 400k 字符，`pipeline.close()` 与进程退出时自动清理。
- 命令需经权限审批：`default` 模式 `ask`、`accept_edits` 模式 `ask`（`BashOutput`/`KillShell` 自动放行）、`plan/deny` 模式拒绝、`auto` 模式放行；可在交互终端输入 `a` 在本会话内始终允许。

### 3.4 WebFetch / WebSearch

- `WebFetch` 校验 URL 必须以 `http://` 或 `https://` 开头；HTML 会提取标题/段落/列表/链接为文本（去脚本样式）；超过 20 万字符截断下载；配置了模型时用 `web_fetch_extract.md` 模板按 `prompt` 总结（输入截取前 4 万字符），否则直接返回正文（最多 2 万字符）。
- `WebSearch` 默认请求 DuckDuckGo HTML 结果页并解析标题 / URL / 摘要，默认最多 8 条；`allowed_domains` 只保留匹配域名（含子域），`blocked_domains` 排除。
- 两者在 `default` 模式下默认需审批，避免未经确认的外网访问。

### 3.5 任务清单

- `TaskCreate` 返回递增数字 ID；`TaskGet` / `TaskList` 返回 JSON；`TaskUpdate` 支持 `status`（`pending` / `in_progress` / `completed` / `deleted`）、`subject`、`description`、`activeForm`、`owner`、`metadata`、`addBlocks`、`addBlockedBy`。
- `TodoWrite` 兼容旧版 Claude 用法：传入完整 `todos` 列表整体替换当前任务（`content` → `subject`），与 Task* 共享同一份存储。任务清单在工具集实例（进程）内共享。

### 3.6 AskUserQuestion

- 参数 `questions`：1-4 题，每题 1-4 个选项（`label` 必填、`description` 可选），支持 `header` 与 `multiSelect`。
- CLI 交互终端已自动接入：逐题展示选项，输入序号选择（多选用逗号分隔序号），也可直接输入自定义回答；非交互环境（如 `chat` 子命令、服务端调用）返回可读错误，模型会改为在回复中用文字提问。
- 程序化接入：`pipe.set_ask_user_handler(handler)`，`handler(questions) -> {question: answer}`。

### 3.7 扩展与编排工具、沙箱

`Agent` 子代理、`EnterPlanMode` / `ExitPlanMode`、`ToolSearch`、`NotebookEdit`、`LSP`、`EnterWorktree` / `ExitWorktree`、
`CronCreate` / `CronDelete` / `CronList`、`Monitor`、`Workflow`、`Artifact` 的用法、参数、权限与边界见
[12 · 扩展内置工具与编排能力](12-advanced-tools.md)；`Bash` 的 `sandbox_mode`（off / workspace / strict）与多模态 `Read` 也在该文档说明。

## 4. 测试

`tests/test_builtin_tools.py` 覆盖：注册与 schema、权限模式判定、Read/Write/Edit 流程与守卫、Glob 排序/限制/花括号、Grep 各输出模式与过滤/上下文/跨行、Bash 退出码与超时、WebFetch 注入抓取/HTML 提取/摘要、WebSearch 注入搜索与域名过滤、任务族与 TodoWrite、AskUserQuestion 校验/回调/无通道降级、Runtime 自动附加与 Pipeline 注册开关。
`tests/test_coding_capability.py` 覆盖：后台 Bash 输出/等待/过滤/终止、`accept_edits` 模式、工作目录切换、编码角色提示词/环境块与跨轮工具轨迹、缓存安全（详见 [11 · 编码 Agent](11-coding-agent.md)）。
`tests/test_advanced_tools.py` 覆盖：扩展 14 工具注册与权限分类、沙箱命令构建、多模态图片注入与脱敏、LSP 分帧与工具操作、子代理与深度保护、Worktree / Cron / Monitor / Workflow / Artifact 等（详见 [12 · 扩展内置工具与编排能力](12-advanced-tools.md)）。
