# 0.1.0.24 — Claude 风格内置工具

## 背景

对齐 Claude Code 的内置工具能力：将常用的文件读写、代码搜索、命令执行、联网检索、任务清单与交互提问能力作为普通工具接入 `ToolRegistry`，由现有权限层统一管控。

## 新增

- 新增 `src/agentic/harness/builtin_tools.py`，提供 `register_builtin_tools(registry, cfg, ...)`，注册 14 个工具：
  - 文件与代码：`Read`（带行号/offset/limit、二进制检测）、`Write`（自动建父目录、覆盖已有文件前需先 Read）、`Edit`（精确替换、唯一性保护、replace_all）、`Glob`（`**`/花括号、mtime 倒序、limit）、`Grep`（正则、glob/type 过滤、上下文、`files_with_matches`/`content`/`count`、multiline）；
  - 命令执行：`Bash`（workspace 下 `bash -c`，返回退出码/stdout/stderr，timeout 毫秒，输出截断）；
  - 联网：`WebFetch`（http(s) 抓取、HTML 转文本、有模型时按 prompt 提取，模板 `web_fetch_extract.md`）、`WebSearch`（默认 DuckDuckGo HTML 解析，支持 allowed_domains/blocked_domains）；
  - 任务清单：`TaskCreate`、`TaskGet`、`TaskList`、`TaskUpdate`（状态/字段/依赖/删除）与 `TodoWrite` 兼容，共用进程内 `TaskStore`；
  - 交互提问：`AskUserQuestion`（1-4 题、每题 1-4 个选项、单选/多选），CLI 交互终端自动接入，非交互环境返回可读错误并退回文字提问。
- 支持注入 `workspace`、`llm`/`summarize`、`fetcher`、`searcher`、`ask_user`，便于离线测试与自定义网络/交互层。

## 变更

- `ToolSpec` 新增 `timeout` 字段（`register(..., timeout=...)`），`_invoke_with_timeout` 优先使用单工具超时；`Bash`/`WebFetch`/`WebSearch` 注册为更长超时，避免被默认 `tool_timeout`（30s）提前截断。
- `AgenticConfig` 新增 `builtin_tools_enabled`（默认 `true`，`KAT_AGENTIC_BUILTIN_TOOLS_ENABLED`）与 `workspace`（默认空=进程当前目录，`KAT_AGENTIC_WORKSPACE`）。
- `AgenticPipeline` 在 `builtin_tools_enabled` 时自动注册内置工具，新增 `set_ask_user_handler()` 与 `_ask_user()` 桥接。
- `AgentRuntime._prepare` 在 `tool_names is None` 时自动附加已注册的内置工具（与自省工具一致，不被 skill 的 tools 子集隐藏）。
- 权限层：`Read`/`Glob`/`Grep`/`TaskCreate`/`TaskGet`/`TaskList`/`TaskUpdate`/`TodoWrite`/`AskUserQuestion` 加入 `_READ_ONLY_TOOLS` 自动放行；`Write`/`Edit`/`Bash`/`WebFetch`/`WebSearch` 默认 `ask` 审批（`plan`/`deny` 模式拒绝）。
- CLI `_ApprovalBridge` 新增 `ask_user()`，交互循环创建 pipeline 时自动注入 `set_ask_user_handler`。

## 文档与测试

- 新增 `docs/agentic/10-builtin-tools.md`（Claude 内置工具全景、迁移清单、注册配置、行为细节与未迁移项）；更新 `docs/agentic.md` 索引、`06-permissions.md` 工具清单、`08-harness-and-extensions.md`、`README.md`、`conf.yaml.example`。
- 新增 `src/agentic/prompts/templates/web_fetch_extract.md` 并在模板 README 登记。
- 新增 `tests/test_builtin_tools.py`（11 项，全离线覆盖全部内置工具与权限/运行时接入）。
