# 03 · 命令行子命令参考

> 系列文档：[返回使用主文档](../agentic.md)

交互终端内所有命令以 `/cmd` 形式提供，参数与下列同名子命令一致；以下为脚本化 / 自动化调用方式。
交互终端支持 `/cmd` 的 Tab 补全、`↑/↓` 历史与退格编辑，并兼容 macOS 自带的 libedit 与 GNU readline。

Tab 补全覆盖四类内容，均支持轻度拼写容错（Damerau-Levenshtein 距离 ≤ 1，如 `/pre` 可补全为 `/permissions`、`/logs --name perm` 可补全为 `permission_request`）：

- 根命令：`/help`、`/permissions`、`/search`、`/traces` 等；
- 子命令参数：`/permissions mode`、`/permissions allow`、`/permissions reset` 等；
- 子命令选项：`/search --mode`、`/search --permission-mode`、`/logs --name` 等（从 `argparse` 解析器自动提取）；
- 选项取值：`--permission-mode` / `/permissions mode` 的模式名（`default / accept_edits / ask / auto / plan / deny`）、`--mode` 的检索模式（`hybrid / dense / sparse`）、`--name` 的事件名等。

当补全候选有多个时会列出候选项并保留当前输入，唯一命中时自动补全并在必要时追加空格；普通自然语言提问不会触发命令补全。

```bash
# 初始化 SQLite 数据库（主库 + 追踪库，幂等；--reset 会清空重建）
.venv/bin/python scripts/init_db.py
.venv/bin/python -m src.agentic.cli init-db
.venv/bin/python -m src.agentic.cli init-db --db data/demo.sqlite --dim 512 --json

# 一键演示：入库 + 闲聊/问答/多轮改写/缓存命中/转人工/订单查询
.venv/bin/python -m src.agentic.cli demo

# 离线知识入库（目录 / 单文件 / .jsonl；incremental 按 hash 跳过未变文档，full 删除消失文档）
.venv/bin/python -m src.agentic.cli ingest example/agentic/knowledge --mode full
.venv/bin/python -m src.agentic.cli ingest my_docs.jsonl --mode incremental --hyde

# 单轮问答
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？" --conversation-id c1 --user-id u1

# 多轮交互（支持指代消解、语义缓存、记忆积累）
.venv/bin/python -m src.agentic.cli repl --conversation-id c1

# 离线记忆整理（艾宾浩斯衰减 + 遗忘淘汰 + 过期缓存清理）
.venv/bin/python -m src.agentic.cli maintain

# 直接检索知识库（叠加模型精排，--no-rerank 关闭）
.venv/bin/python -m src.agentic.cli search "年假怎么申请？" --top-k 5
.venv/bin/python -m src.agentic.cli search "年假怎么申请？" --no-rerank

# BEIR 自动化基准测试
.venv/bin/python -m src.agentic.cli benchmark --dataset scifact --db data/beir_scifact.sqlite
.venv/bin/python -m src.agentic.cli benchmark --dataset scifact --db data/beir_scifact.sqlite --skip-ingest

# 查看 skills / 表结构 / 库统计
.venv/bin/python -m src.agentic.cli skills
.venv/bin/python -m src.agentic.cli tables
.venv/bin/python -m src.agentic.cli stats

# 独立检索引擎入口（拆分/入库/检索/BEIR，详见 docs/retrieval.md）
.venv/bin/python -m src.agentic.retrieval.cli add example/retrieval/sample.md --db data/my_kb.sqlite

# RAG 评测：MRR/Recall@K 过程指标 + RAGAS 结果指标（详见 docs/evaluation.md）
.venv/bin/python -m src.agentic.cli evaluate example/evaluation/samples.jsonl --mode pipeline --quality auto
.venv/bin/python -m src.agentic.cli evaluate example/evaluation/samples.jsonl --mode retrieval --quality none

# 会话目录（综合当前会话 + SQLite 记忆 + 日志）
.venv/bin/python -m src.agentic.cli sessions --json
.venv/bin/python -m src.agentic.cli sessions --source memory

# 模型与 token 用量统计
.venv/bin/python -m src.agentic.cli model --json
.venv/bin/python -m src.agentic.cli stat --json
.venv/bin/python -m src.agentic.cli stat --all --recent 10

# 查看 Agent 结构化运行日志（query / LLM / tool calling / 窗口截断等关键位置）
.venv/bin/python -m src.agentic.cli logs --limit 30
.venv/bin/python -m src.agentic.cli logs --name context_compress --json
.venv/bin/python -m src.agentic.cli logs --session-id sess_xxx --json   # 只看某次会话
.venv/bin/python -m src.agentic.cli logs --request-id req_xxx --json   # 只看某次请求
.venv/bin/python -m src.agentic.cli logs --all --limit 30              # 汇总所有会话
.venv/bin/python -m src.agentic.cli logs --io --limit 10               # 完整 LLM/工具入参与响应（agent_io.jsonl）
.venv/bin/python -m src.agentic.cli logs --io --kind llm_input --json  # 只看 LLM 召回的完整 messages

# 本地 LangSmith 兼容 Run 树（详见 07-local-tracing.md）
.venv/bin/python -m src.agentic.cli traces
.venv/bin/python -m src.agentic.cli traces --serve

# MCP（Model Context Protocol）Server 配置与连接（详见 09-mcp.md）
.venv/bin/python -m src.agentic.cli mcp                 # 当前配置摘要（不连接）
.venv/bin/python -m src.agentic.cli mcp --connect       # 实际握手并列出已注册的远端工具
.venv/bin/python -m src.agentic.cli mcp --json
.venv/bin/python -m src.agentic.mcp.demo_server        # 启动内置演示 MCP Server（stdio）
.venv/bin/python -m src.agentic.mcp.demo_server --transport http --port 8899

# 显式指定会话 ID；repl 每轮输入自动生成独立 request_id
.venv/bin/python -m src.agentic.cli repl --session-id sess_customer_01
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？" --session-id sess_customer_01

# 全局运行控制：关闭 spinner / 关闭流式输出 / 调整日志级别与目录
.venv/bin/python -m src.agentic.cli --no-spinner --no-stream --log-level DEBUG --log-dir data/logs chat "年假怎么申请？"
# 流式输出默认开启（token 到达即打印）；也可用 AGENTIC.stream=false 或 KAT_AGENTIC_STREAM=0 关闭

# 工具权限审批：交互终端内用 /permissions 查看或热切换；启动参数指定模式
# （完整用法、触发条件、interrupt 恢复与程序化 API 见 docs/agentic/06-permissions.md）
.venv/bin/python -m src.agentic.cli repl --permission-mode default
# 编码场景：指定工作目录、编码角色与接受编辑模式
.venv/bin/python -m src.agentic.cli repl --workspace . --agent-profile coding --permission-mode accept_edits
# Bash 操作系统级沙箱（off 默认 / workspace 仅允许写工作目录与临时目录 / strict 额外禁网络）
.venv/bin/python -m src.agentic.cli repl --workspace . --sandbox workspace
>>> /permissions test create_ticket
>>> /permissions mode ask
>>> /workspace                 # 查看当前工作目录
>>> /workspace /path/to/proj   # 切换文件/命令工具的工作目录
```
