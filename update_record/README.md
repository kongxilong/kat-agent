# 更新记录（update_record）

每次更新在 `update_record/<版本号>/UPDATE.md` 独立归档，版本号形如 `0.1.0.1`、`0.1.0.2`（递增最后一位；示例格式 `0.1.0.123`）。记录内容包含本次版本的更新摘要、变更文件与验证结果。

| 版本 | 日期 | 更新摘要 |
| --- | --- | --- |
| [0.1.0.1](0.1.0.1/UPDATE.md) | 2026-12-30 | 新增 `fallback_model` 配置与 `AgentRuntime` 能力；拆分 `agentic_rag.md` 为系列文档；建立本更新记录机制；重写中英文 README |
| [0.1.0.2](0.1.0.2/UPDATE.md) | 2026-12-30 | 修复多轮工具调用 `tool_calls` 丢失导致的 OpenAI 400；400 客户端错误不再无效重试；新增 `agent_io.jsonl` 完整 LLM/工具 I/O 落盘与 `/logs --io`；兼容大写 fallback 键名并修复文档链接 |
| [0.1.0.3](0.1.0.3/UPDATE.md) | 2026-12-30 | 会话目录统一按时间维度倒序；启动终端分组展示「最近 3 次会话（上次对话优先）」与「其他最近 7 次会话」，默认回车续接上次会话 |
| [0.1.0.4](0.1.0.4/UPDATE.md) | 2026-12-30 | 修复测试污染真实 `data/logs` 与目录 mtime 虚高问题；会话排序改为真实交互优先 + 事件时间倒序；新增全局测试路径隔离 |
| [0.1.0.5](0.1.0.5/UPDATE.md) | 2026-12-30 | 修复 `/traces --serve` 后 Ctrl+C 无法退出；Trace UI 自管 SIGINT 优雅停机，收敛 `InterruptController` 接管范围至 Agent 执行期间 |
| [0.1.0.6](0.1.0.6/UPDATE.md) | 2026-12-30 | 本地 Traces 增加 `trace_id`/`run_id`、毫秒级本地开始时间、调用序号、模型名与 span 层级；支持按任意 run 反查整条 Trace |
| [0.1.0.7](0.1.0.7/UPDATE.md) | 2026-12-31 | 新增 SQLite 查询日志 `agent_db.jsonl`（`db_query_before` 参数 + `db_query_result` 返回结果），`/logs --db-log` 查看 |
| [0.1.0.8](0.1.0.8/UPDATE.md) | 2026-12-31 | 新增 MCP 支持：内置 MCP Server/Client、`AGENTIC.mcp` 配置、Runtime 自动注册 `mcp_<tool>` 工具并在调用前剥离 `mcp_` 前缀 |
| [0.1.0.9](0.1.0.9/UPDATE.md) | 2026-12-31 | 修复交互终端 Tab 后无法删除字符：兼容 macOS libedit，改用 `bind ^I rl_complete` 并修正 `/` 分词导致的 `/cmd` 补全失效 |
| [0.1.0.10](0.1.0.10/UPDATE.md) | 2026-12-31 | 新增 SQLite 显式初始化：`scripts/init_db.py`、`init-db` 子命令与 `/init-db`（主库 + 追踪库，幂等、`--reset` 重建） |
| [0.1.0.11](0.1.0.11/UPDATE.md) | 2026-12-31 | 新增 LLM token 级流式输出（`stream` 配置、`--no-stream`、首 token 停止 Spinner 并逐段打印、TTFT 与 `first_token_ms` 记录、流式工具调用与 fallback），并归档与 Yunjue-Agent async/stream 方案对比结论 |
| [0.1.0.12](0.1.0.12/UPDATE.md) | 2026-12-31 | 修正短期记忆写入：`add_exchange` 单事务按 `user -> assistant` 写完整轮次、覆盖 QA/缓存/闲聊/转人工；中断标记 `interrupted`；转人工工单独立落 `handoff_tickets` 表 |
| [0.1.0.13](0.1.0.13/UPDATE.md) | 2026-12-31 | 长期记忆增加相关性精排与阈值过滤、引用次数/最近引用时间统计；Prompt 改为 System 纯角色，记忆/技能/工具以 `<user_memory>/<skills>/<tools>` 标签放入 user 消息 |
| [0.1.0.14](0.1.0.14/UPDATE.md) | 2026-12-31 | Prompt 动态上下文位置修正：`<user_memory>/<skills>/<tools>` 紧跟 system prompt、位于所有历史用户消息之前 |
| [0.1.0.15](0.1.0.15/UPDATE.md) | 2026-12-31 | 工具描述与入参 Schema 补全：参数推断支持 docstring/Annotated/Literal/容器，OpenAI tools 协议携带完整 description+parameters，`<tools>` 文本块同步展示描述与参数说明 |
| [0.1.0.16](0.1.0.16/UPDATE.md) | 2026-12-31 | tools 统一走 OpenAI 顶层 `tools` 协议字段，移除 user 消息中的 `<tools>` 文本块，避免重复注入 |
| [0.1.0.17](0.1.0.17/UPDATE.md) | 2026-12-31 | `/traces --serve` 加载优化：递归 CTE 替代逐棵树全表扫描、默认加载 5 个请求；UI 完整展示全部 ID，不截断 |
| [0.1.0.18](0.1.0.18/UPDATE.md) | 2026-12-31 | 对齐 Claude 渐进式披露：System 仅放技能目录，技能正文/长期记忆改由 `load_skill`/`recall_memory` 工具按需加载并以 `<system-reminder>` 注入当前轮；消息顺序恢复 `system -> 历史 -> 最新 user` |
| [0.1.0.19](0.1.0.19/UPDATE.md) | 2027-01-01 | Harness 图编排改 Command 路由并支持时光旅行；权限审批改 LangGraph interrupt + 检查点现场恢复；多工具合并一次统一审批 |
| [0.1.0.20](0.1.0.20/UPDATE.md) | 2027-01-01 | 补齐权限审批使用文档：触发条件矩阵、interrupt 批量审批与恢复、程序化 API、事件排查 |
| [0.1.0.21](0.1.0.21/UPDATE.md) | 2027-01-01 | CLI 补全增强（子命令/选项/取值/模糊容错、兼容 libedit）；全部 Prompt 抽取为可编辑 md 模板；新增 `agent_docs`/`list_tools`/`list_skills`/`agent_status` 自省工具；意图分类不再把明确追问判为闲聊 |
| [0.1.0.22](0.1.0.22/UPDATE.md) | 2027-01-01 | 默认配置根目录迁移至 `~/.kat`（conf.yaml / skills / logs / db，支持 `KAT_HOME` 与旧 `data/` 路径映射）；新增工作目录 `KAT.md` 注入，按 Claude Code 位置作为 system prompt 之后、历史之前的第一条 `<system-reminder>` user 消息 |
| [0.1.0.23](0.1.0.23/UPDATE.md) | 2027-01-01 | MCP 前缀改为纯内部约定：删除 `tool_prefix`/`prefix` 配置与环境变量，模型/CLI/list_tools/权限规则统一使用远端工具原名 |
| [0.1.0.24](0.1.0.24/UPDATE.md) | 2027-01-02 | 新增 Claude 风格内置工具：Read/Write/Edit/Glob/Grep/Bash/WebFetch/WebSearch/TaskCreate/TaskGet/TaskList/TaskUpdate/TodoWrite/AskUserQuestion；权限层登记只读与写工具、ToolSpec 支持单工具超时、CLI 接入 AskUserQuestion、新增 web_fetch_extract 模板与内置工具文档 |
| [0.1.0.25](0.1.0.25/UPDATE.md) | 2027-01-02 | 编码 Agent 能力补齐：编码 System Prompt + agent_profile/环境块、默认 max_steps=24、跨轮工具轨迹、Bash 后台运行 + BashOutput/KillShell、/workspace 切换、accept_edits 权限模式、编码角色与副作用工具不写语义缓存；新增编码能力文档与测试 |
| [0.1.0.26](0.1.0.26/UPDATE.md) | 2027-01-02 | 扩展内置工具与编排能力：Agent 子代理、EnterPlanMode/ExitPlanMode、ToolSearch、NotebookEdit、LSP、Read 图片多模态、EnterWorktree/ExitWorktree、Cron*、Monitor、Workflow、Artifact；Bash 操作系统级沙箱（sandbox_mode + --sandbox）；默认 token_window 20000→128000；新增 12 文档与 17 项测试 |
