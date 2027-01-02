# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""MCP（Model Context Protocol）支持单测：Server 协议、传输、配置、Runtime 对接。"""

from __future__ import annotations

import json
import sys
import threading
from argparse import Namespace
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.agentic.cli import _interactive_loop, _build_parser, cmd_mcp
from src.agentic.config import AgenticConfig
from src.agentic.harness import AgentRuntime, Skill, ToolRegistry
from src.agentic.harness.tools import MCP_TOOL_PREFIX, strip_mcp_prefix
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.mcp import (
    HttpMCPClient,
    InMemoryMCPClient,
    MCPClientError,
    MCPConfig,
    MCPManager,
    MCPServer,
    MCPServerConfig,
    MCPToolError,
    StdioMCPClient,
    build_demo_server,
    create_mcp_client,
)
from src.agentic.mcp.client import _parse_sse_messages
from src.agentic.mcp.protocol import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    LATEST_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    JsonRpcError,
    make_notification,
    make_response,
)
from src.agentic.permissions import PermissionConfig, PermissionManager

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------
def _rpc(server: MCPServer, method: str, params: dict[str, Any] | None = None,
         rid: Any = 1) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        message["params"] = params
    response = server.handle_message(message)
    assert response is not None
    return response


def _server_cfg(**overrides: Any) -> MCPServerConfig:
    data: dict[str, Any] = {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "src.agentic.mcp.demo_server"],
        "timeout": 20,
    }
    data.update(overrides)
    return MCPServerConfig(name="demo", **data)


class ScriptedLLM:
    """按脚本返回响应，并记录 bind_tools 收到的 schema。"""

    def __init__(self, responses: list[LLMResponse]):
        self.model_name = "mock"
        self.responses = list(responses)
        self.schemas: list[dict[str, Any]] = []
        self.invocations: list[list[dict[str, Any]]] = []

    def bind_tools(self, tools: Any) -> "ScriptedLLM":
        self.schemas = list(tools or [])
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.invocations.append(list(messages))
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse(content="done")


class RecordingInMemoryClient(InMemoryMCPClient):
    """记录每次 tools/call 的远端工具名，用于验证前缀剥离。"""

    def __init__(self, server: MCPServer):
        super().__init__(server)
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []
        self.initialized = False

    def initialize(self) -> dict[str, Any]:
        self.initialized = True
        return super().initialize()

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.tool_calls.append((name, dict(arguments or {})))
        return super().call_tool(name, arguments)


def _runtime_cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "mcp.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.langsmith.enabled = False
    cfg.permissions.enabled = False
    cfg.tool_retry_max = 3
    cfg.tool_retry_backoff = 0.0
    return cfg


# ---------------------------------------------------------------------------
# 1. 协议与 Server
# ---------------------------------------------------------------------------
def test_mcp_server_protocol_initialize_list_and_call() -> None:
    server = MCPServer(name="test-server", version="1.2.3", instructions="demo")

    @server.tool(description="两数相加")
    def add(a: float, b: float) -> float:
        return a + b

    @server.tool(name="fail", description="总是失败")
    def fail_tool() -> str:
        raise ValueError("boom")

    server.register_tool(
        "explicit", "显式 schema", lambda text: f"echo:{text}",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}},
                      "required": ["text"]},
    )

    # initialize：协商支持的版本；不支持的版本回落最新
    res = _rpc(server, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                     "clientInfo": {"name": "pytest", "version": "0"}})
    result = res["result"]
    assert res["id"] == 1 and result["protocolVersion"] == "2025-03-26"
    assert result["capabilities"]["tools"] == {"listChanged": False}
    assert result["serverInfo"] == {"name": "test-server", "version": "1.2.3"}
    assert result["instructions"] == "demo"
    fallback = _rpc(server, "initialize", {"protocolVersion": "1999-01-01"}, rid=2)["result"]
    assert fallback["protocolVersion"] == LATEST_PROTOCOL_VERSION

    # notifications 不应返回响应
    assert server.handle_message(make_notification("notifications/initialized")) is None
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/unknown"}) is None
    assert _rpc(server, "ping")["result"] == {}

    # tools/list：返回 name / description / inputSchema（驼峰）
    tools = _rpc(server, "tools/list")["result"]["tools"]
    by_name = {t["name"]: t for t in tools}
    assert set(by_name) == {"add", "fail", "explicit"}
    assert by_name["add"]["inputSchema"]["required"] == ["a", "b"]
    assert by_name["add"]["inputSchema"]["properties"]["a"] == {"type": "number"}
    assert by_name["explicit"]["description"] == "显式 schema"

    # tools/call：成功、业务异常、协议错误
    ok = _rpc(server, "tools/call", {"name": "add", "arguments": {"a": 1, "b": 2.5}})["result"]
    assert ok == {"content": [{"type": "text", "text": "3.5"}], "isError": False}
    failed = _rpc(server, "tools/call", {"name": "fail"})["result"]
    assert failed["isError"] is True and "boom" in failed["content"][0]["text"]

    missing_arg = _rpc(server, "tools/call", {"name": "add", "arguments": {"a": 1}})
    assert missing_arg["error"]["code"] == INVALID_PARAMS
    wrong_type = _rpc(server, "tools/call", {"name": "add", "arguments": {"a": "x", "b": 1}})
    assert wrong_type["error"]["code"] == INVALID_PARAMS
    unknown_tool = _rpc(server, "tools/call", {"name": "nope", "arguments": {}})
    assert unknown_tool["error"]["code"] == INVALID_PARAMS
    unknown_method = _rpc(server, "resources/read")
    assert unknown_method["error"]["code"] == METHOD_NOT_FOUND

    # 非法请求 / 非法 JSON-RPC 版本
    bad = server.handle_message({"jsonrpc": "1.0", "id": 9, "method": "ping"})
    assert bad is not None and bad["error"]["code"] == INVALID_REQUEST
    assert server.handle_message("not-a-dict")["error"]["code"] == INVALID_REQUEST  # type: ignore[arg-type]

    # batch 请求：过滤通知，只返回请求响应
    batch = server.handle_payload([
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 7, "method": "ping"},
    ])
    assert isinstance(batch, list) and len(batch) == 1 and batch[0]["id"] == 7
    assert server.handle_payload([])["error"]["code"] == INVALID_REQUEST


def test_mcp_server_registration_validation_and_async_tool() -> None:
    server = MCPServer(name="reg")
    with pytest.raises(ValueError):
        server.register_tool("", "bad", lambda: None)
    with pytest.raises(ValueError):
        server.register_tool("no_fn", "bad")

    @server.tool()
    async def async_echo(text: str) -> str:
        return f"async:{text}"

    result = server.call_tool("async_echo", {"text": "hi"})
    assert result["content"][0]["text"] == "async:hi"
    assert server.unregister_tool("async_echo") is True
    assert server.unregister_tool("async_echo") is False

    # 默认从函数名与方法取元信息
    @server.tool()
    def greet(name: str = "world") -> str:
        """问候语"""
        return f"hello {name}"

    spec = server.list_tools()[0]
    assert spec["name"] == "greet" and spec["description"] == "问候语"
    assert spec["inputSchema"]["properties"]["name"]["default"] == "world"


def test_protocol_helpers() -> None:
    assert JsonRpcError(-32602, "bad", {"x": 1}).as_dict() == {
        "code": -32602, "message": "bad", "data": {"x": 1},
    }
    assert make_response(1, {"ok": True})["id"] == 1
    assert strip_mcp_prefix("mcp_add") == "add"
    assert strip_mcp_prefix("add") == "add"
    assert strip_mcp_prefix(MCP_TOOL_PREFIX) == MCP_TOOL_PREFIX


# ---------------------------------------------------------------------------
# 2. Client 传输：stdio / HTTP / 内存
# ---------------------------------------------------------------------------
def test_stdio_client_end_to_end() -> None:
    cfg = _server_cfg()
    client = create_mcp_client(cfg)
    assert isinstance(client, StdioMCPClient)
    try:
        init = client.initialize()
        assert init["serverInfo"]["name"] == "kat-demo-mcp-server"
        assert client.protocol_version == LATEST_PROTOCOL_VERSION
        names = [t["name"] for t in client.list_tools()]
        assert {"add", "echo", "get_order", "current_time"} <= set(names)
        assert client.call_tool_text("add", {"a": 1, "b": 2}) == "3"
        assert client.call_tool_text("echo", {"text": "你好 MCP"}) == "你好 MCP"
        order = json.loads(client.call_tool_text("get_order", {"order_id": "ord1001"}))
        assert order["status"] == "已发货"
        with pytest.raises(MCPToolError, match="未找到订单"):
            client.call_tool_text("get_order", {"order_id": "MISSING"})
        # 协议错误（未知工具）抛出 MCPClientError，可重试标记为 True
        with pytest.raises(MCPClientError) as err:
            client.call_tool_text("not_exists", {})
        assert err.value.retryable is True
    finally:
        proc = client._proc
        client.close()
    assert proc is not None and proc.poll() is not None


def test_stdio_client_command_resolution_and_notification(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    # python 别名映射到当前 venv 解释器；不启动子进程
    client = StdioMCPClient(command="python", args=["-m", "x"])
    assert client._resolve_command() == sys.executable

    # 相对路径按 cwd / 项目根目录解析；symlink 不做解引用（保护 venv 识别）
    monkeypatch.chdir(tmp_path)
    (tmp_path / "fakebin").mkdir()
    real = tmp_path / "fakebin" / "python-real"
    real.write_text("", encoding="utf-8")
    link = tmp_path / "fakebin" / "python"
    link.symlink_to(real)
    resolved = StdioMCPClient(command="fakebin/python")._resolve_command()
    assert resolved == str(link.absolute())  # 未解析为 python-real
    assert StdioMCPClient(command="sys-python-alias")._resolve_command() == "sys-python-alias"

    # 启动真实服务后发送无响应通知不应报错
    live = StdioMCPClient(
        command=sys.executable, args=["-m", "src.agentic.mcp.demo_server"],
        cwd=str(ROOT), timeout=20,
    )
    try:
        live.initialize()
        live.notify("notifications/initialized")
        assert live.call_tool_text("add", {"a": 2, "b": 2}) == "4"
    finally:
        live.close()


def test_http_client_end_to_end_and_sse() -> None:
    server = build_demo_server()
    httpd = server.make_http_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        client = HttpMCPClient(f"{base}/mcp", timeout=5)
        try:
            assert client.initialize()["serverInfo"]["name"] == "kat-demo-mcp-server"
            assert "add" in [t["name"] for t in client.list_tools()]
            assert client.call_tool_text("add", {"a": 3, "b": 4}) == "7"
        finally:
            client.close()
        health = httpx.get(f"{base}/health", timeout=5).json()
        assert health["status"] == "ok" and "add" in health["tools"]
        # 通知返回 202；非法 JSON 返回 400 + -32700
        assert httpx.post(f"{base}/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                          timeout=5).status_code == 202
        bad = httpx.post(f"{base}/mcp", content=b"{not-json",
                         headers={"Content-Type": "application/json"}, timeout=5)
        assert bad.status_code == 400 and bad.json()["error"]["code"] == -32700
        assert httpx.get(f"{base}/mcp", timeout=5).status_code == 405
    finally:
        httpd.shutdown()
        httpd.server_close()

    # SSE 响应解析（Streamable HTTP 兼容）
    client = HttpMCPClient("http://127.0.0.1:1/mcp")
    sse = httpx.Response(
        200, headers={"content-type": "text/event-stream"},
        content=b'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"x"}]}}\n\n',
    )
    client._post = lambda payload: sse  # type: ignore[method-assign]
    assert client.list_tools() == [{"name": "x"}]
    assert _parse_sse_messages('data: {"a": 1}\n\ndata: {"b": 2}\n\n') == [{"a": 1}, {"b": 2}]


# ---------------------------------------------------------------------------
# 3. 配置解析
# ---------------------------------------------------------------------------
def test_mcp_config_parsing_variants() -> None:
    cfg = MCPConfig.from_dict({
        "enabled": True,
        "tool_prefix": "ignored-legacy",
        "servers": {
            "demo": {
                "transport": "stdio", "command": "python",
                "args": ["-m", "srv"], "env": {"A": 1}, "timeout": 5,
                "tool_allowlist": ["add"], "tool_denylist": ["drop"],
            },
            "remote": {"type": "http", "url": "http://127.0.0.1:9/mcp", "headers": {"X-Token": "t"}},
            "_comment": "ignored",
        },
    })
    assert [s.name for s in cfg.servers] == ["demo", "remote"]
    demo, remote = cfg.servers
    assert demo.transport == "stdio" and demo.args == ["-m", "srv"]
    assert demo.env == {"A": "1"} and demo.timeout == 5
    assert demo.tool_allowlist == ["add"] and demo.tool_denylist == ["drop"]
    assert demo.endpoint == "stdio:python -m srv"
    assert remote.transport == "http" and remote.url.endswith("/mcp")
    assert remote.headers == {"X-Token": "t"}

    # Claude Desktop 风格 mcpServers + command 写成完整命令行 + 列表形式
    cfg2 = MCPConfig.from_dict({"mcpServers": {"a": {"command": "python -m foo --flag"}}})
    server_a = cfg2.server("a")
    assert server_a is not None
    assert server_a.command == "python" and server_a.args == ["-m", "foo", "--flag"]
    cfg3 = MCPConfig.from_dict({"servers": [{"name": "x", "transport": "http", "url": "http://x"}]})
    assert cfg3.server("x") is not None and cfg3.server("x").transport == "http"
    assert MCPConfig.from_dict(None).servers == []

    # 前缀为纯内部约定：不再有任何前缀配置字段，旧配置里的 tool_prefix / prefix 被忽略
    assert not hasattr(cfg, "tool_prefix") and "tool_prefix" not in cfg.as_dict()
    legacy = MCPServerConfig.from_dict("p", {"command": "python", "prefix": "srv_", "tool_prefix": "srv_"})
    assert not hasattr(legacy, "prefix") and "prefix" not in legacy.as_dict()
    assert legacy.command == "python"

    # 校验
    assert MCPServerConfig(name="bad", transport="ws").validate()
    assert MCPServerConfig(name="bad", transport="stdio").validate()
    assert MCPServerConfig(name="bad", transport="http").validate()
    assert _server_cfg().validate() == []


def test_agentic_config_mcp_from_yaml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        "AGENTIC:\n"
        "  db_path: " + json.dumps(str(tmp_path / "db.sqlite")) + "\n"
        "  log_dir: " + json.dumps(str(tmp_path / "logs")) + "\n"
        "  mcp:\n"
        "    enabled: false\n"
        "    tool_prefix: mcp_\n"
        "    servers:\n"
        "      local:\n"
        "        transport: stdio\n"
        "        command: python\n"
        "        args: [\"-m\", \"src.agentic.mcp.demo_server\"]\n",
        encoding="utf-8",
    )
    cfg = AgenticConfig.load(conf)
    assert cfg.mcp.enabled is False
    assert not hasattr(cfg.mcp, "tool_prefix")
    assert [s.name for s in cfg.mcp.servers] == ["local"]
    assert cfg.mcp.servers[0].command == "python"

    monkeypatch.setenv("KAT_AGENTIC_MCP_ENABLED", "1")
    monkeypatch.setenv("KAT_AGENTIC_MCP_TOOL_PREFIX", "ignored-legacy")
    monkeypatch.setenv("KAT_AGENTIC_MCP_SERVERS", json.dumps({
        "remote": {"transport": "http", "url": "http://127.0.0.1:8899/mcp"},
    }))
    cfg2 = AgenticConfig.load(conf)
    assert cfg2.mcp.enabled is True
    assert [s.name for s in cfg2.mcp.servers] == ["remote"]
    assert cfg2.mcp.servers[0].transport == "http"


# ---------------------------------------------------------------------------
# 4. Manager + ToolRegistry 前缀适配
# ---------------------------------------------------------------------------
def test_manager_registers_prefixed_tools_and_strips_prefix_on_call(tmp_path: Path) -> None:
    cfg = _runtime_cfg(tmp_path)
    registry = ToolRegistry(cfg)
    clients: list[RecordingInMemoryClient] = []

    def factory(_server_cfg: MCPServerConfig) -> RecordingInMemoryClient:
        client = RecordingInMemoryClient(build_demo_server())
        clients.append(client)
        return client

    manager = MCPManager(
        MCPConfig(enabled=True, servers=[MCPServerConfig(
            name="demo", transport="stdio", command="python",
            tool_allowlist=["add", "echo", "get_order"], tool_denylist=["echo"],
        )]),
        registry,
        client_factory=factory,
    )
    try:
        assert manager.connect_all() == 2
        assert manager.connect_all() == 2  # 幂等
        # 对外名称即远端原名；内部注册键仍保留 mcp_ 前缀约定，不对用户暴露
        assert registry.mcp_tool_names() == ["add", "get_order"]
        add_spec = registry.get("add")
        assert add_spec is not None and add_spec.is_mcp
        assert add_spec.name == "mcp_add" and add_spec.exposed_name == "add"
        assert add_spec.mcp_tool_name == "add" and add_spec.mcp_server == "demo"
        assert add_spec.remote_tool_name == "add"
        schema = registry.list_schemas(["add"])[0]
        assert schema["name"] == "add" and "parameters" in schema

        # 对外用远端原名调用，远端收到的同样是 add
        assert registry.call("add", {"a": 2, "b": 3}) == "5"
        assert clients[0].initialized is True
        assert clients[0].tool_calls == [("add", {"a": 2, "b": 3})]

        summary = manager.summary()
        assert summary["enabled"] is True
        assert "tool_prefix" not in summary
        assert summary["tools"] == ["add", "get_order"]
        assert manager.status()[0]["status"] == "connected"
        assert manager.status()[0]["tools"] == ["add", "get_order"]
    finally:
        manager.close()
    assert registry.mcp_tool_names() == [] and registry.get("add") is None


def test_mcp_tool_business_error_is_not_retried(tmp_path: Path) -> None:
    cfg = _runtime_cfg(tmp_path)
    cfg.tool_retry_max = 4
    registry = ToolRegistry(cfg)
    client = RecordingInMemoryClient(build_demo_server())
    manager = MCPManager(
        MCPConfig(enabled=True, servers=[MCPServerConfig(name="demo", command="python")]),
        registry,
        client_factory=lambda _cfg: client,
    )
    try:
        manager.connect_all()
        with pytest.raises(MCPToolError):
            registry.call("get_order", {"order_id": "MISSING"})
        # 业务错误（isError）只调用一次，不做指数退避重试
        assert len(client.tool_calls) == 1
    finally:
        manager.close()


def test_manager_conflict_and_failure_soft(tmp_path: Path) -> None:
    cfg = _runtime_cfg(tmp_path)
    registry = ToolRegistry(cfg)
    registry.register("add", "本地同名工具", lambda: "local")

    def client_factory(server_cfg: MCPServerConfig) -> RecordingInMemoryClient:
        if server_cfg.name == "bad":
            raise RuntimeError("connect boom")
        return RecordingInMemoryClient(build_demo_server())

    manager = MCPManager(
        MCPConfig(enabled=True, fail_fast=False, servers=[
            MCPServerConfig(name="demo", command="python"),
            MCPServerConfig(name="second", command="python"),
            MCPServerConfig(name="bad", command="python"),
        ]),
        registry,
        client_factory=client_factory,
    )
    try:
        total = manager.connect_all()
        # demo 的 add 与本地 add 重名被跳过，其余 3 个注册；
        # second 的远端工具名与 demo 已暴露的重名，全部跳过
        assert total == 3
        assert registry.get("add").description == "本地同名工具"  # type: ignore[union-attr]
        assert registry.mcp_tool_names() == ["echo", "get_order", "current_time"]
        status = {s["name"]: s for s in manager.status()}
        assert status["bad"]["status"] == "error" and "connect boom" in status["bad"]["error"]
        assert status["demo"]["status"] == "connected"
        assert status["second"]["tools"] == []
    finally:
        manager.close()


def test_mcp_permission_rules_use_exposed_remote_name() -> None:
    manager = PermissionManager(PermissionConfig(
        enabled=True, mode="default", allow=["add"], deny=["drop"],
    ))
    assert manager.check("add", {})[0] is True
    assert manager.check("drop", {})[0] is False
    # 未匹配规则且有 ask 默认 → 无审批通道时拒绝
    assert manager.check("echo", {})[0] is False


# ---------------------------------------------------------------------------
# 5. Runtime 集成
# ---------------------------------------------------------------------------
def test_runtime_exposes_mcp_tools_and_executes_without_prefix(tmp_path: Path) -> None:
    cfg = _runtime_cfg(tmp_path)
    cfg.mcp = MCPConfig(enabled=True, servers=[MCPServerConfig(name="demo", command="python")])
    registry = ToolRegistry(cfg)
    registry.register("local_echo", "本地回声", lambda text: "local:" + text)
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="call_mcp", name="echo", arguments={"text": "hi from llm"})
        ]),
        LLMResponse(content="MCP 工具返回 hi from llm"),
    ])
    client = RecordingInMemoryClient(build_demo_server())
    manager = MCPManager(cfg.mcp, registry, client_factory=lambda _cfg: client)
    runtime = AgentRuntime(cfg, registry, llm, [], mcp_manager=manager)
    try:
        assert client.initialized is True
        assert registry.mcp_tool_names() == ["add", "echo", "get_order", "current_time"]
        result = runtime.run("请调用 echo", session_id="sess_mcp_test", request_id="req_mcp_test")

        assert result.answer == "MCP 工具返回 hi from llm"
        assert result.selected_tools == ["local_echo", "add", "echo", "get_order", "current_time"]
        # 工具 schema 作为普通工具一起传给模型，对外名称即远端原名（不暴露内部 mcp_ 前缀）
        schema_names = [s["name"] for s in llm.schemas]
        assert schema_names == ["local_echo", "add", "echo", "get_order", "current_time"]
        assert all(not n.startswith("mcp_") for n in schema_names)
        # 执行时按远端原名调用 MCP Server 的 echo
        assert client.tool_calls == [("echo", {"text": "hi from llm"})]
        tool_messages = [m for m in result.messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1 and tool_messages[0]["content"] == "hi from llm"
        assert runtime.stats()["mcp"]["tools"] == registry.mcp_tool_names()
    finally:
        manager.close()
        runtime.close()


def test_runtime_keeps_mcp_tools_when_skill_declares_other_tools(tmp_path: Path) -> None:
    cfg = _runtime_cfg(tmp_path)
    cfg.mcp = MCPConfig(enabled=True, servers=[MCPServerConfig(name="demo", command="python")])
    registry = ToolRegistry(cfg)
    registry.register("local_tool", "本地工具", lambda x: x)
    skill = Skill(name="only-local", description="订单 物流", content="使用 local_tool",
                  keywords=["订单", "物流"], tools=["local_tool"])
    llm = ScriptedLLM([LLMResponse(content="ok")])
    manager = MCPManager(cfg.mcp, registry, client_factory=lambda _cfg: InMemoryMCPClient(build_demo_server()))
    runtime = AgentRuntime(cfg, registry, llm, [skill], mcp_manager=manager)
    try:
        result = runtime.run("查询订单物流")
        assert "local_tool" in result.selected_tools
        # 即使 skill 限定了工具列表，MCP 工具仍作为普通工具传给模型
        assert "get_order" in result.selected_tools
        assert "get_order" in [s["name"] for s in llm.schemas]
    finally:
        manager.close()


def test_runtime_auto_connects_mcp_from_config_and_closes(tmp_path: Path) -> None:
    cfg = _runtime_cfg(tmp_path)
    cfg.mcp = MCPConfig(enabled=False, servers=[_server_cfg()])
    registry = ToolRegistry(cfg)
    runtime = AgentRuntime(cfg, registry, ScriptedLLM([]), [])
    try:
        # enabled=False 时不连接、不注册 MCP 工具
        assert runtime.mcp is None and registry.mcp_tool_names() == []
    finally:
        runtime.close()

    cfg.mcp.enabled = True
    registry2 = ToolRegistry(cfg)
    runtime2 = AgentRuntime(cfg, registry2, ScriptedLLM([]), [])
    try:
        assert runtime2.mcp is not None
        assert "add" in registry2.mcp_tool_names()
        server_client = runtime2.mcp._clients["demo"]
        proc = server_client._proc
    finally:
        runtime2.close()
    assert registry2.mcp_tool_names() == []
    assert proc is not None and proc.poll() is not None


# ---------------------------------------------------------------------------
# 6. CLI 展示与交互命令
# ---------------------------------------------------------------------------
def test_cli_mcp_command_config_and_connect(tmp_path: Path, capsys) -> None:
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        "AGENTIC:\n"
        "  db_path: " + json.dumps(str(tmp_path / "db.sqlite")) + "\n"
        "  log_dir: " + json.dumps(str(tmp_path / "logs")) + "\n"
        "  mcp:\n"
        "    enabled: true\n"
        "    servers:\n"
        "      demo:\n"
        "        transport: stdio\n"
        "        command: " + json.dumps(sys.executable) + "\n"
        "        args: [\"-m\", \"src.agentic.mcp.demo_server\"]\n"
        "        timeout: 20\n",
        encoding="utf-8",
    )
    args = Namespace(
        conf=str(conf), db=None, log_level=None, log_dir=None, log_json=False,
        log_console=False, no_log=True, no_log_per_session=False, no_spinner=True,
        permission_mode=None, langsmith_mode=None, connect=False, json=True,
    )
    cmd_mcp(args)
    data = json.loads(capsys.readouterr().out)
    assert data["enabled"] is True and data["servers"][0]["status"] == "configured"

    args.connect = True
    cmd_mcp(args)
    data = json.loads(capsys.readouterr().out)
    server = data["servers"][0]
    assert server["status"] == "connected"
    assert server["tools"] == ["add", "echo", "get_order", "current_time"]
    assert data["tools"] == server["tools"]
    assert "tool_prefix" not in data


def test_interactive_slash_mcp(tmp_path: Path, capsys) -> None:
    cfg = _runtime_cfg(tmp_path)
    cfg.mcp = MCPConfig(enabled=True, servers=[MCPServerConfig(
        name="demo", transport="stdio", command=sys.executable,
        args=["-m", "src.agentic.mcp.demo_server"],
    )])
    parser = _build_parser()
    args = parser.parse_args(["--no-session-select", "--no-spinner"])
    args._cfg_obj = cfg  # 复用测试配置，避免读取真实 conf.yaml

    lines = iter(["/mcp", "/mcp --json", "exit"])
    out: list[str] = []

    def read(_prompt: str) -> str:
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    _interactive_loop(args, input_fn=read, out=lambda v: out.append(str(v)))
    captured = capsys.readouterr().out
    text = "\n".join(out) + "\n" + captured
    assert "demo [configured]" in captured
    assert "servers=1" in captured and "enabled=True" in captured
    assert "Bye." in text
    # --json 输出为合法 JSON 摘要（cmd_mcp 直接 print 到 stdout，多行缩进）
    start = captured.index("{\n")
    payload, _ = json.JSONDecoder().raw_decode(captured[start:])
    assert payload["servers"][0]["name"] == "demo"
