# 版本 0.1.0.8 更新记录

- **日期**：2026-12-31
- **需求**：工程对接 MCP（Model Context Protocol）：① 编写遵循 MCP 协议的 Server 并提供工具注册/执行能力；② 支持 MCP Server 配置；③ Agentic Runtime 支持 MCP 调用（MCP 工具作为普通工具传给模型，名称加 `mcp_<tool_name>` 前缀，执行前剥离前缀再调用 MCP Server）。

## 本次更新内容

### 1. MCP 协议实现与 Server（新增 `src/agentic/mcp/`）

- `protocol.py`：JSON-RPC 2.0 / MCP 消息编解码、错误码（-32700 / -32600 / -32601 / -32602 / -32603）、协议版本协商（2024-11-05 / 2025-03-26 / 2025-06-18）、工具结果与 schema 规范化辅助。
- `server.py`：`MCPServer` 支持 `@server.tool` 与 `register_tool(...)` 注册工具（自动从类型注解推断 JSON Schema，支持显式 `input_schema`、同步/异步函数），实现 `initialize`、`notifications/initialized`、`ping`、`tools/list`、`tools/call`；提供 stdio（一行一条 JSON-RPC）与 Streamable HTTP 简化版（`POST /mcp`、`GET /health`、通知返回 202、非法 JSON 返回 400）两种传输。
- `demo_server.py`：内置演示 Server（`add` / `echo` / `get_order` / `current_time`），`python -m src.agentic.mcp.demo_server [--transport http --port 8899]` 启动。

### 2. MCP Client 与配置

- `client.py`：`StdioMCPClient`（子进程 stdio、后台读取线程、stderr 尾部诊断、超时、进程退出失败挂起请求）、`HttpMCPClient`（httpx，兼容 JSON 与 `text/event-stream` 响应及 `Mcp-Session-Id`）、`InMemoryMCPClient`（进程内直连，测试/嵌入）；`create_mcp_client` 工厂；`MCPToolError` 标记为不可重试；子进程解析不 resolve symlink，保护 venv 识别，`python` 别名映射到当前解释器。
- `config.py`：`MCPConfig` / `MCPServerConfig` 解析 `conf.yaml` 的 `AGENTIC.mcp`（stdio / http、command/args/env/cwd/url/headers、timeout、prefix、tool_allowlist / tool_denylist、fail_fast、enabled），兼容 `mcpServers` / `type` 键与完整命令行写法；`config.py` 支持环境变量 `KAT_AGENTIC_MCP_ENABLED` / `KAT_AGENTIC_MCP_TOOL_PREFIX` / `KAT_AGENTIC_MCP_SERVERS`。
- `manager.py`：`MCPManager` 连接各 server、握手、拉取 `tools/list`、过滤并注册工具、记录连接状态（单个失败默认降级，`fail_fast=true` 抛错）、`close()` 关闭连接并从 registry 注销；`atexit` 兜底回收子进程。
- `conf.yaml`：新增 `AGENTIC.mcp` 配置示例（`enabled: false` 默认关闭，含 demo stdio server 与注释掉的 HTTP 示例）。

### 3. Runtime / Registry 接入与调用前缀适配

- `harness/tools.py`：`ToolSpec` 新增 `mcp_client / mcp_tool_name / mcp_server`、`is_mcp`、`remote_tool_name`；`ToolRegistry.register(...)` 支持 MCP 字段、新增 `unregister` / `mcp_tool_names` / `register_mcp(..., client, tool_name, server)`；`mcp_adapter()` 真正执行：**剥离 `mcp_` 前缀**（默认 `strip_mcp_prefix`，优先 `mcp_tool_name`）后调用 `client.call_tool_text(remote_tool, args)`，`isError` 抛 `MCPToolError` 不重试；`tool_before / tool_after / tool_error` 与事件带 `mcp=true / mcp_server / mcp_remote_tool / mcp_endpoint`。
- `harness/runtime.py`：`AgentRuntime` 启动时若 `cfg.mcp.enabled` 且配置了 servers，自动创建 `MCPManager` 并注册 `mcp_<tool_name>`；`_prepare()` 将 MCP 工具默认附加到传给模型的 `chosen_tools/schemas`（即使 skill 声明了其他工具）；`stats()` 返回 `mcp` 连接摘要；新增 `close()` / 上下文管理器回收连接。
- `pipeline.py`：新增 `pipeline.mcp` 属性与 `close()` / 上下文管理器。
- `cli.py`：新增 `mcp [--conf --connect --json]` 子命令与交互 `/mcp`，展示配置或实际连接后的 `mcp_<tool>` 工具；`cmd_chat` / `/model` 切换时关闭旧 pipeline；`_cfg()` 支持 `--conf` 指定配置文件；`/config` 增加 mcp 摘要。

### 4. 测试与文档

- `tests/test_mcp.py`（新增，17 用例）：Server 协议与错误码/通知/batch、工具注册校验与 async、stdio / HTTP / SSE 端到端、命令解析与 symlink 保留、配置解析及环境变量覆盖、Manager 注册/前缀剥离/allow-deny/前缀冲突/失败降级/自定义前缀、`isError` 不重试、权限按 `mcp_` 名匹配、Runtime 工具透传与闭环执行、skill 限定工具时附加 MCP、`enabled=false` 不连接、关闭回收子进程、CLI `mcp` 与交互 `/mcp`。
- 文档：新增 `docs/agentic/09-mcp.md`；更新 `docs/agentic.md`、`docs/agentic/03-cli-reference.md`、`docs/agentic/08-harness-and-extensions.md`、`README.md`。

## 变更文件

- 新增：`src/agentic/mcp/__init__.py`、`protocol.py`、`config.py`、`server.py`、`demo_server.py`、`client.py`、`manager.py`、`tests/test_mcp.py`、`docs/agentic/09-mcp.md`
- 修改：`src/agentic/__init__.py`、`src/agentic/config.py`、`src/agentic/harness/__init__.py`、`src/agentic/harness/tools.py`、`src/agentic/harness/runtime.py`、`src/agentic/pipeline.py`、`src/agentic/cli.py`、`conf.yaml`、`docs/agentic.md`、`docs/agentic/03-cli-reference.md`、`docs/agentic/08-harness-and-extensions.md`、`README.md`
- 归档：`update_record/0.1.0.8/UPDATE.md`、`update_record/README.md`

## 验证结果

- `pytest tests/test_mcp.py`：**17 passed**（含真实 stdio 子进程与 HTTP server 端到端）。
- 全量单测：**101 passed**，6 个既有失败均为 `conf.yaml` 真实 `deepseek-flash` 模型与 ragas 版本相关；已在 HEAD 基线 worktree 复制真实 `conf.yaml` 复现相同失败，确认与本次改动无关。
- 手工端到端：`cli mcp --connect` 列出 4 个 `mcp_*` 工具；`Interactive /mcp --connect` 正常；`AgentRuntime` 自动连接 demo server 后模型 bind_tools 收到 `['echo', 'mcp_add', 'mcp_echo', 'mcp_get_order', 'mcp_current_time']`，`mcp_add(2,3)` 返回 `5`，`runtime.close()` 后子进程退出且工具注销。
