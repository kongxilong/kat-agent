# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""遵循 MCP 协议的轻量 Server 实现：工具注册、发现与执行。

支持两种传输：
- ``stdio``：一行一条 JSON-RPC 消息（stdout 仅用于协议输出，日志走 stderr）；
- ``http``：Streamable HTTP 简化实现，``POST /mcp`` 收发 JSON-RPC（兼容 JSON 与 SSE 响应）。

协议方法：``initialize``、``notifications/initialized``、``ping``、
``tools/list``、``tools/call``；协议版本支持 2024-11-05 / 2025-03-26 / 2025-06-18。

用法示例：

```python
from src.agentic.mcp.server import MCPServer

server = MCPServer(name="my-server")

@server.tool(description="两数相加")
def add(a: float, b: float) -> float:
    return a + b

server.serve_stdio()   # 或 server.serve_http(port=8899)
```
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, IO

from .protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    JSONRPC_VERSION,
    LATEST_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    JsonRpcError,
    decode_message,
    encode_message,
    make_error,
    make_response,
    make_tool_result,
    negotiate_protocol_version,
    normalize_input_schema,
)

logger = logging.getLogger(__name__)


@dataclass
class MCPToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    fn: Callable[..., Any] | None = None
    keywords: list[str] = field(default_factory=list)

    def as_protocol_dict(self) -> dict[str, Any]:
        """MCP ``Tool`` 对象（inputSchema 为驼峰命名）。"""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


def _infer_input_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """从函数签名与类型注解推断 JSON Schema（兼容 PEP 563 字符串注解）。"""
    sig = inspect.signature(fn)
    py_to_json = {
        str: "string", int: "integer", float: "number",
        bool: "boolean", dict: "object", list: "array",
    }
    name_to_json = {v.__name__: k for v, k in py_to_json.items()}
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls") or param.kind in (
            inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD
        ):
            continue
        ann = param.annotation
        if ann is inspect.Parameter.empty:
            jtype = "string"
        elif isinstance(ann, str):
            jtype = name_to_json.get(ann.strip().lower(), "string")
        else:
            jtype = py_to_json.get(ann, "string")
        prop: dict[str, Any] = {"type": jtype}
        if param.default is not inspect.Parameter.empty and param.default is not None:
            prop["default"] = param.default
        props[pname] = prop
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


class MCPServer:
    """可注册工具并处理 MCP JSON-RPC 请求的服务端。"""

    def __init__(
        self,
        name: str = "kat-mcp-server",
        version: str = "0.1.0",
        instructions: str = "",
    ):
        self.name = name
        self.version = version
        self.instructions = instructions
        self._tools: dict[str, MCPToolSpec] = {}

    # ---------- 工具注册 ----------
    def register_tool(
        self,
        name: str,
        description: str = "",
        fn: Callable[..., Any] | None = None,
        *,
        input_schema: dict[str, Any] | None = None,
        keywords: list[str] | None = None,
    ) -> MCPToolSpec:
        if not name or not isinstance(name, str):
            raise ValueError("MCP tool name must be a non-empty string")
        if fn is None:
            raise ValueError(f"MCP tool '{name}' requires a callable fn")
        schema = normalize_input_schema(
            input_schema if input_schema is not None else _infer_input_schema(fn)
        )
        spec = MCPToolSpec(
            name=name,
            description=description or (inspect.getdoc(fn) or "").strip(),
            input_schema=schema,
            fn=fn,
            keywords=list(keywords or []),
        )
        self._tools[name] = spec
        return spec

    def tool(
        self,
        name: str | None = None,
        description: str = "",
        *,
        input_schema: dict[str, Any] | None = None,
        keywords: list[str] | None = None,
    ):
        """装饰器：``@server.tool(description="...")``。"""
        def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register_tool(
                name or fn.__name__, description, fn,
                input_schema=input_schema, keywords=keywords,
            )
            return fn
        return wrap

    def unregister_tool(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def list_tools(self) -> list[dict[str, Any]]:
        """返回 MCP ``tools/list`` 的 tools 数组。"""
        return [spec.as_protocol_dict() for spec in self._tools.values()]

    # ---------- 工具执行 ----------
    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """执行工具并返回 MCP ``tools/call`` result（content + isError）。"""
        spec = self._tools.get(name)
        if spec is None:
            raise JsonRpcError(INVALID_PARAMS, f"Unknown tool: {name}")
        args = arguments if arguments is not None else {}
        if not isinstance(args, dict):
            raise JsonRpcError(INVALID_PARAMS, "arguments must be a JSON object")
        self._validate_arguments(spec, args)
        assert spec.fn is not None
        try:
            result = spec.fn(**args)
            if inspect.isawaitable(result):
                import asyncio
                result = asyncio.run(result)
            return make_tool_result(result)
        except Exception as exc:  # noqa: BLE001 - 工具业务异常通过 isError 返回给客户端
            logger.warning("MCP tool %s failed: %s", name, exc)
            return make_tool_result(f"{type(exc).__name__}: {exc}", is_error=True)

    @staticmethod
    def _validate_arguments(spec: MCPToolSpec, args: dict[str, Any]) -> None:
        schema = spec.input_schema or {}
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        missing = [k for k in required if k not in args or args[k] is None]
        if missing:
            raise JsonRpcError(
                INVALID_PARAMS, f"Invalid params for tool '{spec.name}': missing {missing}"
            )
        types: dict[str, tuple[type, ...]] = {
            "string": (str,),
            "integer": (int,),
            "number": (int, float),
            "boolean": (bool,),
            "object": (dict,),
            "array": (list,),
        }
        for key, value in args.items():
            ptype = (props.get(key) or {}).get("type")
            expected = types.get(str(ptype)) if ptype else None
            if expected is None:
                continue
            if isinstance(value, bool) and ptype in ("integer", "number"):
                raise JsonRpcError(
                    INVALID_PARAMS,
                    f"Invalid params for tool '{spec.name}': arg '{key}' expects {ptype}",
                )
            if not isinstance(value, expected):
                raise JsonRpcError(
                    INVALID_PARAMS,
                    f"Invalid params for tool '{spec.name}': arg '{key}' expects {ptype}",
                )

    # ---------- JSON-RPC 分发 ----------
    def dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            self._on_initialize(params)
            result: dict[str, Any] = {
                "protocolVersion": negotiate_protocol_version(params.get("protocolVersion")),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.name, "version": self.version},
            }
            if self.instructions:
                result["instructions"] = self.instructions
            return result
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.list_tools()}
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not name:
                raise JsonRpcError(INVALID_PARAMS, "tools/call requires a tool 'name'")
            arguments = params.get("arguments") or {}
            return self.call_tool(name, arguments)
        if method in ("notifications/initialized", "notifications/cancelled"):
            return {}
        raise JsonRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

    def _on_initialize(self, params: dict[str, Any]) -> None:
        """记录客户端信息（当前无状态实现，仅用于日志/扩展）。"""
        client = params.get("clientInfo") or {}
        if isinstance(client, dict) and client.get("name"):
            logger.debug("MCP client initialized: %s %s", client.get("name"), client.get("version", ""))

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """处理单条 JSON-RPC 消息；通知返回 None。"""
        if not isinstance(message, dict):
            return make_error(None, INVALID_REQUEST, "Invalid Request")
        request_id = message.get("id")
        is_notification = "id" not in message
        if message.get("jsonrpc") != JSONRPC_VERSION or not isinstance(message.get("method"), str):
            return None if is_notification else make_error(request_id, INVALID_REQUEST, "Invalid Request")
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None if is_notification else make_error(
                request_id, INVALID_PARAMS, "Params must be a JSON object"
            )
        method = str(message["method"])
        try:
            result = self.dispatch(method, params)
        except JsonRpcError as exc:
            return None if is_notification else make_error(request_id, exc)
        except Exception as exc:  # noqa: BLE001 - 协议层兜底
            logger.exception("MCP server internal error on %s", method)
            return None if is_notification else make_error(
                request_id, INTERNAL_ERROR, f"Internal error: {exc}"
            )
        if is_notification or method.startswith("notifications/"):
            return None
        return make_response(request_id, result)

    def handle_payload(self, payload: Any) -> Any:
        """处理单条或 batch（数组）JSON-RPC 请求。"""
        if isinstance(payload, list):
            if not payload:
                return make_error(None, INVALID_REQUEST, "Invalid Request: empty batch")
            responses = [r for r in (self.handle_message(m) for m in payload) if r is not None]
            return responses or None
        return self.handle_message(payload)

    # ---------- stdio 传输 ----------
    def serve_stdio(
        self,
        stdin: IO[str] | None = None,
        stdout: IO[str] | None = None,
    ) -> None:
        """从 stdin 逐行读取 JSON-RPC 消息，响应写入 stdout。"""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        try:
            for raw in in_stream:
                line = raw.strip()
                if not line:
                    continue
                try:
                    payload = decode_message(line)
                except JsonRpcError as exc:
                    response: Any = make_error(None, exc)
                else:
                    response = self.handle_payload(payload)
                if response is None:
                    continue
                out_stream.write(encode_message(response) + "\n")
                out_stream.flush()
        except (KeyboardInterrupt, BrokenPipeError, EOFError):
            pass

    # ---------- HTTP 传输（Streamable HTTP 简化版） ----------
    def make_http_server(self, host: str = "127.0.0.1", port: int = 8899) -> "MCPHTTPServer":
        httpd = MCPHTTPServer((host, port), _MCPRequestHandler)
        httpd.mcp_server = self
        return httpd

    def serve_http(self, host: str = "127.0.0.1", port: int = 8899) -> None:
        httpd = self.make_http_server(host, port)
        print(f"MCP server '{self.name}' listening on http://{host}:{port}/mcp", flush=True)
        print(f"Tools: {', '.join(self.tool_names) or '(none)'}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()


class MCPHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    mcp_server: MCPServer


class _MCPRequestHandler(BaseHTTPRequestHandler):
    server_version = "KatMCP/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def _mcp(self) -> MCPServer:
        return self.server.mcp_server  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        logger.debug("MCP HTTP %s - %s", self.address_string(), fmt % args)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/healthz"):
            self._send_json(200, {
                "status": "ok",
                "name": self._mcp.name,
                "version": self._mcp.version,
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "tools": self._mcp.tool_names,
            })
            return
        if path in ("/mcp", "/"):
            # 不提供独立 SSE 流（无服务器主动推送）
            body = json.dumps({
                "jsonrpc": JSONRPC_VERSION,
                "id": None,
                "error": {"code": INVALID_REQUEST, "message": "Use POST /mcp for JSON-RPC requests"},
            }).encode("utf-8")
            self.send_response(405)
            self.send_header("Allow", "POST, DELETE")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(404, {"error": "not_found", "path": path})

    def do_DELETE(self) -> None:  # noqa: N802
        # 无状态 server：会话终止直接返回 204
        self._send_empty(204)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/mcp", "/", "/messages"):
            self._send_json(404, {"error": "not_found", "path": path})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            payload = decode_message(raw)
        except JsonRpcError as exc:
            self._send_json(400, make_error(None, PARSE_ERROR, exc.message))
            return
        response = self._mcp.handle_payload(payload)
        if response is None:
            # 仅包含通知/响应：按 Streamable HTTP 规范返回 202 Accepted
            self._send_empty(202)
            return
        self._send_json(200, response)


def main(argv: list[str] | None = None) -> None:
    """通用启动入口（默认加载 demo 工具；可作为自定义 server 的参考）。"""
    from .demo_server import build_demo_server

    parser = argparse.ArgumentParser(description="Kat MCP Server (demo tools)")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args(argv)
    server = build_demo_server()
    if args.transport == "http":
        server.serve_http(args.host, args.port)
    else:
        print(f"MCP server '{server.name}' ready on stdio (tools: {', '.join(server.tool_names)})",
              file=sys.stderr, flush=True)
        server.serve_stdio()


if __name__ == "__main__":  # pragma: no cover
    main()
