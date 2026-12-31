# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""MCP（Model Context Protocol）支持：Server、Client、配置与 Runtime 接入。

为避免包初始化时的循环导入，Server/Client/Manager 采用惰性导出：

```python
from src.agentic.mcp import MCPServer, MCPManager, MCPConfig, StdioMCPClient
```
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .config import MCPConfig, MCPServerConfig
from .protocol import (
    JSONRPC_VERSION,
    LATEST_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    JsonRpcError,
    make_notification,
    make_response,
    make_tool_result,
)

_EXPORTS = {
    "MCPServer": ".server",
    "MCPToolSpec": ".server",
    "MCPHTTPServer": ".server",
    "BaseMCPClient": ".client",
    "StdioMCPClient": ".client",
    "HttpMCPClient": ".client",
    "InMemoryMCPClient": ".client",
    "MCPClientError": ".client",
    "MCPToolError": ".client",
    "create_mcp_client": ".client",
    "extract_tool_text": ".client",
    "MCPManager": ".manager",
    "build_demo_server": ".demo_server",
}

__all__ = [
    "MCPConfig", "MCPServerConfig", "MCPServer", "MCPToolSpec", "MCPManager",
    "BaseMCPClient", "StdioMCPClient", "HttpMCPClient", "InMemoryMCPClient",
    "MCPClientError", "MCPToolError", "create_mcp_client", "extract_tool_text",
    "build_demo_server",
    "JSONRPC_VERSION", "LATEST_PROTOCOL_VERSION", "SUPPORTED_PROTOCOL_VERSIONS",
    "JsonRpcError", "make_notification", "make_response", "make_tool_result",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
