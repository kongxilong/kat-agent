# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""MCP（Model Context Protocol）JSON-RPC 2.0 协议基础定义。

仅实现与工具能力（tools）相关的协议子集，不引入额外第三方依赖：
- 消息编解码：``jsonrpc: "2.0"`` 单条消息，支持 batch；
- 方法：``initialize`` / ``notifications/initialized`` / ``ping`` /
  ``tools/list`` / ``tools/call``；
- 协议版本协商：兼容 2024-11-05、2025-03-26、2025-06-18；
- 错误码对齐 JSON-RPC 2.0 规范（-32700 / -32600 / -32601 / -32602 / -32603）。
"""

from __future__ import annotations

import json
from typing import Any

JSONRPC_VERSION = "2.0"

# 新版在前；服务端优先回显客户端请求的受支持版本，否则回落最新版本
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

# JSON-RPC 2.0 标准错误码
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class JsonRpcError(Exception):
    """可映射为 JSON-RPC error 对象的协议异常。"""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = data

    def as_dict(self) -> dict[str, Any]:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            err["data"] = self.data
        return err


def make_response(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def make_error(request_id: Any, error: JsonRpcError | int, message: str = "",
               data: Any = None) -> dict[str, Any]:
    if isinstance(error, JsonRpcError):
        return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error.as_dict()}
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "error": {"code": int(error), "message": message, **({"data": data} if data is not None else {})},
    }


def make_notification(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def negotiate_protocol_version(requested: str | None) -> str:
    """协商协议版本：客户端请求的版本受支持则回显，否则回落最新支持版本。"""
    if requested and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return LATEST_PROTOCOL_VERSION


def encode_message(message: Any) -> str:
    """编码为单行 JSON（stdio 传输为一行一条消息）。"""
    return json.dumps(message, ensure_ascii=False, separators=(",", ":"), default=str)


def decode_message(raw: str | bytes) -> Any:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        return json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise JsonRpcError(PARSE_ERROR, f"Parse error: {exc}") from exc


def payload_to_text(payload: Any) -> str:
    """把任意工具返回值序列化为 MCP text content 所需的字符串。"""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, bytes):
        return payload.decode("utf-8", errors="replace")
    try:
        return json.dumps(payload, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(payload)


def make_tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    """构造 MCP ``tools/call`` 的 result（content + isError）。"""
    return {
        "content": [{"type": "text", "text": payload_to_text(payload)}],
        "isError": bool(is_error),
    }


def normalize_input_schema(schema: Any) -> dict[str, Any]:
    """规范化工具入参 JSON Schema，缺字段时补成合法 object schema。"""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    out = dict(schema)
    out.setdefault("type", "object")
    if out.get("type") == "object" and not isinstance(out.get("properties"), dict):
        out["properties"] = {}
    return out
