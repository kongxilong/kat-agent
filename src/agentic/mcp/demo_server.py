# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""内置演示 MCP Server：提供 add / echo / get_order / current_time 等工具。

启动方式：

```bash
# stdio（供 Agentic Runtime 作为子进程拉起）
.venv/bin/python -m src.agentic.mcp.demo_server

# Streamable HTTP
.venv/bin/python -m src.agentic.mcp.demo_server --transport http --port 8899
```
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

from .server import MCPServer

_DEMO_ORDERS: dict[str, dict[str, Any]] = {
    "ORD1001": {"order_id": "ORD1001", "status": "已发货", "amount": 299, "eta": "2 天内送达"},
    "ORD1002": {"order_id": "ORD1002", "status": "待付款", "amount": 128, "eta": ""},
}


def build_demo_server() -> MCPServer:
    server = MCPServer(
        name="kat-demo-mcp-server",
        version="0.1.0",
        instructions="Kat Agent 演示 MCP Server：提供计算、回显、订单查询与当前时间工具。",
    )

    @server.tool(description="两数相加，返回 a + b")
    def add(a: float, b: float) -> float:
        result = a + b
        return int(result) if float(result).is_integer() else result

    @server.tool(description="回显输入文本")
    def echo(text: str) -> str:
        return text

    @server.tool(description="根据订单号查询演示订单状态与金额")
    def get_order(order_id: str) -> dict[str, Any]:
        order = _DEMO_ORDERS.get(order_id.strip().upper())
        if order is None:
            raise ValueError(f"未找到订单 {order_id}")
        return order

    @server.tool(description="返回当前时间（可指定 UTC 时区偏移小时数）")
    def current_time(utc_offset_hours: int = 8) -> dict[str, Any]:
        tz = timezone(timedelta(hours=utc_offset_hours))
        now = datetime.now(tz)
        return {
            "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "utc_offset_hours": utc_offset_hours,
        }

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Kat Demo MCP Server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args(argv)
    server = build_demo_server()
    if args.transport == "http":
        server.serve_http(args.host, args.port)
    else:
        # stdio 模式下 stdout 是协议通道，提示信息只能写 stderr
        print(
            f"MCP server '{server.name}' ready on stdio (tools: {', '.join(server.tool_names)})",
            file=sys.stderr,
            flush=True,
        )
        server.serve_stdio()


if __name__ == "__main__":  # pragma: no cover
    main()
