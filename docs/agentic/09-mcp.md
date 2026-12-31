# 09 · MCP（Model Context Protocol）Server、配置与 Runtime 接入

> 系列文档：[返回使用主文档](../agentic.md)

工程内置一套**零额外依赖**（仅标准库 + 已有 `httpx`）的 MCP 实现，包含三部分：

1. **MCP Server**：`MCPServer` 提供工具注册、发现与执行，遵循 MCP JSON-RPC 2.0 协议；
2. **MCP Server 配置**：`conf.yaml` 的 `AGENTIC.mcp` 或环境变量声明 stdio / HTTP server；
3. **Agentic Runtime 接入**：启动时连接 server、拉取 `tools/list`，以 `mcp_<tool_name>` 前缀注册为普通 Tool 传给模型；执行前剥离 `mcp_` 前缀，再向对应 MCP Server 发起 `tools/call`。

---

## 1. 协议实现范围

| 方法 | 方向 | 说明 |
| --- | --- | --- |
| `initialize` | client → server | 版本协商（`2024-11-05` / `2025-03-26` / `2025-06-18`），返回 `capabilities.tools` 与 `serverInfo` |
| `notifications/initialized` | client → server | 握手完成通知，无响应（HTTP 返回 202） |
| `ping` | client → server | 存活检查，返回 `{}` |
| `tools/list` | client → server | 返回 `[{name, description, inputSchema}]` |
| `tools/call` | client → server | 入参 `{name, arguments}`，返回 `{content: [{type: "text", text}], isError}` |

- 传输：**stdio**（一行一条 JSON-RPC，stdout 仅承载协议）与 **Streamable HTTP 简化版**（`POST /mcp`，响应为 `application/json`，客户端同时兼容 `text/event-stream`）；
- 错误语义：JSON-RPC 标准错误码（`-32700` 解析错误、`-32600` 非法请求、`-32601` 未知方法、`-32602` 非法参数/未知工具、`-32603` 服务内部错误）；工具业务异常通过 `isError: true` 返回给客户端，不中断进程；
- 支持 batch（JSON 数组）请求与通知过滤；
- 由于协议完全自实现，未引入官方 `mcp` SDK。

目录结构：

```text
src/agentic/mcp/
├── protocol.py      # JSON-RPC 2.0 / MCP 消息与错误定义、版本协商
├── server.py        # MCPServer：工具注册/执行、stdio 与 HTTP 传输
├── demo_server.py   # 演示 Server：add / echo / get_order / current_time
├── client.py        # StdioMCPClient / HttpMCPClient / InMemoryMCPClient
├── config.py        # MCPConfig / MCPServerConfig 解析与校验
├── manager.py       # MCPManager：连接、tools/list、注册 mcp_<tool> 与关闭
└── __init__.py
```

---

## 2. 编写你自己的 MCP Server

```python
from src.agentic.mcp import MCPServer

server = MCPServer(name="my-server", version="1.0.0", instructions="内部工具集")

@server.tool(description="两数相加")
def add(a: float, b: float) -> float:
    return a + b

# 也可以显式 register_tool 并自定义 inputSchema（不传则从类型注解推断）
server.register_tool(
    "query_weather",
    "查询城市天气",
    lambda city: {"city": city, "temp": 26},
    input_schema={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)

# stdio：供 Agentic Runtime 作为子进程拉起
server.serve_stdio()

# 或 Streamable HTTP（默认仅绑定 127.0.0.1）
# server.serve_http(host="127.0.0.1", port=8899)
```

- 工具函数可为同步或 `async def`；
- 返回值自动序列化为 MCP `content` 中的 text（字符串原样，其他类型 JSON）；
- 工具抛异常时返回 `isError: true` 与错误文案；必需参数缺失/类型不匹配在协议层返回 `-32602`；
- 修改注册：`register_tool(...)` / `unregister_tool(name)` / `list_tools()` / `tool_names`。

### 运行内置演示 Server

```bash
# stdio 模式（通常由 Agentic Runtime 自动拉起，也可以直接手动测协议）
.venv/bin/python -m src.agentic.mcp.demo_server

# HTTP 模式
.venv/bin/python -m src.agentic.mcp.demo_server --transport http --port 8899
```

演示工具：`add(a, b)`、`echo(text)`、`get_order(order_id)`、`current_time(utc_offset_hours=8)`。

手动验证协议（stdio 一行一条消息）：

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"cli","version":"0"}}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"add","arguments":{"a":1,"b":2}}}' \
  | .venv/bin/python -m src.agentic.mcp.demo_server
```

---

## 3. 配置 MCP Server

在 `conf.yaml` 的 `AGENTIC.mcp` 段配置（仓库内已带 `demo` 示例，默认 `enabled: false`，改成 `true` 即可启用）：

```yaml
AGENTIC:
  mcp:
    enabled: true             # 总开关（环境变量 KAT_AGENTIC_MCP_ENABLED=1 可覆盖）
    tool_prefix: mcp_         # 工具统一前缀，默认 mcp_
    fail_fast: false          # true：任一 server 连接失败即抛错；默认单 server 失败降级
    servers:
      demo:
        transport: stdio      # stdio | http
        command: .venv/bin/python
        args: ["-m", "src.agentic.mcp.demo_server"]
        env: {}               # 追加给子进程的环境变量
        cwd: ""               # 子进程工作目录，空则继承当前目录
        enabled: true
        timeout: 30           # 握手/工具调用超时（秒）
        prefix: ""            # 可选：覆盖该 server 的前缀，空则用 tool_prefix
        tool_allowlist: []    # 非空时只暴露列出的远端工具（原始名，不带 mcp_）
        tool_denylist: []     # 屏蔽列出的远端工具
      remote:
        transport: http
        url: http://127.0.0.1:8899/mcp
        headers: {}           # 自定义请求头（如鉴权 Token）
```

兼容写法与细节：

- 也支持 Claude Desktop 风格 `mcpServers` 键、`type: http` 别名；`servers` 可为 `{name: {...}}` 字典或 `[{"name": ...}]` 列表；
- `command` 可写成完整命令行（如 `python -m src.agentic.mcp.demo_server`，自动拆分为 `command` + `args`）；
- `command: python` 会映射到当前虚拟环境解释器，避免启动错 Python；相对路径（如 `.venv/bin/python`）不解引用 symlink，保护 venv 识别；
- 环境变量覆盖：`KAT_AGENTIC_MCP_ENABLED`、`KAT_AGENTIC_MCP_TOOL_PREFIX`、`KAT_AGENTIC_MCP_SERVERS`（JSON 对象/列表，整体覆盖 `servers`）。

查看配置与连接状态：

```bash
# 只看配置（不连接子进程）
.venv/bin/python -m src.agentic.cli mcp
.venv/bin/python -m src.agentic.cli mcp --json

# 实际握手并列出注册后的 mcp_<tool> 工具
.venv/bin/python -m src.agentic.cli mcp --connect
```

交互终端内同样可用 `/mcp`、`/mcp --connect`、`/mcp --json`；pipeline 已建立时 `/mcp` 会展示当前 live 连接状态。

---

## 4. Runtime 接入与调用前缀适配

`AgentRuntime` 初始化时，若 `cfg.mcp.enabled` 为真且配置了 servers，会自动创建 `MCPManager`：

1. 按配置启动 stdio 子进程或创建 HTTP 客户端，发送 `initialize` + `notifications/initialized`；
2. 调 `tools/list`，按 `tool_allowlist` / `tool_denylist` 过滤；
3. 每个远端工具 `tool_name` 以 **`mcp_<tool_name>`** 注册进统一的 `ToolRegistry`（`ToolSpec.mcp_client` / `mcp_tool_name` / `mcp_server` 记录来源）；
4. 与本地 Tool 完全相同地参与：
   - `ToolRegistry.list_schemas()` → 传给 `llm.bind_tools()`；
   - `AgentRuntime._prepare()`：即使 skill 声明了其他工具，MCP 工具也会作为普通工具一并附加；
   - 权限校验（`default / auto / plan / ask / deny` 与 allow/ask/deny 规则按 `mcp_xxx` 名字匹配）；
   - 并发/顺序 `ToolNode`、超时、重试与 `tool_audit` 审计。
5. **执行前适配**：`ToolRegistry._invoke()` 识别 MCP 工具后调用 `mcp_adapter()`：
   - 取 `remote_tool_name`（优先 `spec.mcp_tool_name`，否则剥离开头 `mcp_`）；
   - 调 `client.call_tool_text(remote_tool, arguments)` 向 MCP Server 发 `tools/call`；
   - 提取 `content` 文本返回给 LLM；`isError: true` 抛 `MCPToolError`（不重试）；
   - `agent_io.jsonl` 的 `tool_before` / `tool_after` / `tool_error` 与事件流会带 `mcp=true`、`mcp_server`、`mcp_remote_tool`、`mcp_endpoint`，可核对"前缀剥离后真正调用了哪个远端工具"。

最小示例（不经过 Pipeline）：

```python
from src.agentic import AgenticConfig, AgentRuntime, ToolRegistry

cfg = AgenticConfig.load()
registry = ToolRegistry(cfg)
# MCP servers 已配置在 conf.yaml 且 cfg.mcp.enabled = True
runtime = AgentRuntime(cfg, registry)
try:
    print(registry.mcp_tool_names())  # ['mcp_add', 'mcp_echo', 'mcp_get_order', 'mcp_current_time']
    print(runtime.stats()["mcp"])     # 连接状态与工具清单
    result = runtime.run("用 mcp_add 计算 2 + 3")
    print(result.answer)
finally:
    runtime.close()                   # 关闭 MCP 子进程并注销 mcp_* 工具
```

其它入口：

- 手动注入管理器/客户端（测试、嵌入式）：

  ```python
  from src.agentic.mcp import MCPConfig, MCPManager, InMemoryMCPClient, build_demo_server

  registry = ToolRegistry(cfg)
  manager = MCPManager(cfg.mcp, registry, client_factory=lambda sc: InMemoryMCPClient(build_demo_server()))
  runtime = AgentRuntime(cfg, registry, mcp_manager=manager)
  ```

- 旧签名 `registry.register_mcp(name, desc, endpoint)` 保留：执行时剥离 `mcp_` 前缀；无 `client` 且 endpoint 为 `http(s)://` 时按需建立 HTTP 客户端并握手，否则给出明确的 `NotImplementedError`。
- 冲突处理：若 `mcp_<tool>` 与已有本地工具同名，会跳过该 MCP 工具并打 warning，不覆盖本地工具。
- 进程回收：`runtime.close()` / `pipeline.close()` 关闭 manager；manager 另注册 `atexit` 兜底，避免子进程泄漏。

---

## 5. 测试

```bash
.venv/bin/python -m pytest -o addopts="" --basetemp=.pytest_tmp tests/test_mcp.py -q
```

覆盖：MCP 协议（initialize / tools/list / tools/call / 错误码 / 通知 / batch）、stdio 与 HTTP 端到端、SSE 解析、配置解析与环境变量覆盖、`mcp_<tool>` 注册与 `mcp_` 前缀剥离、`isError` 不重试、前缀冲突与 allow/deny 过滤、权限规则、Runtime 把 MCP 工具传给模型并完成工具闭环、`enabled=false` 不连接、关闭回收、CLI `mcp` 与交互 `/mcp`。
