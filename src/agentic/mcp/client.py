# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""MCP 客户端：stdio 子进程、Streamable HTTP 与进程内直连三种传输。

客户端只依赖标准库 + httpx（项目已有依赖），实现 MCP 协议的
``initialize`` 握手、``tools/list``、``tools/call``。
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import shlex
import subprocess
import sys
import threading
import weakref
from collections import deque
from pathlib import Path
from typing import Any

import httpx

from .config import MCPServerConfig
from .protocol import (
    JSONRPC_VERSION,
    LATEST_PROTOCOL_VERSION,
    JsonRpcError,
    encode_message,
    make_error,
    make_notification,
    payload_to_text,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
CLIENT_INFO = {"name": "kat-agent", "version": "0.1.0"}


class MCPClientError(RuntimeError):
    """MCP 连接/协议/调用错误（默认可重试）。"""

    retryable = True

    def __init__(self, message: str, *, code: int | None = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


class MCPToolError(MCPClientError):
    """MCP 工具返回 isError: true 的业务错误（不重试）。"""

    retryable = False


def extract_tool_text(result: Any) -> str:
    """把 MCP ``tools/call`` result 转为文本供 LLM 消费。"""
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return payload_to_text(result)
    content = result.get("content")
    if isinstance(content, list) and content:
        texts: list[str] = []
        all_text = True
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                texts.append(item["text"])
            else:
                all_text = False
                break
        if all_text:
            return "\n".join(texts)
    if result.get("structuredContent") is not None:
        return payload_to_text(result["structuredContent"])
    if content is not None:
        return payload_to_text(content)
    return payload_to_text(result)


class BaseMCPClient:
    """MCP 客户端公共接口。"""

    server_info: dict[str, Any]

    def __init__(self, timeout: float = 30.0):
        self.timeout = float(timeout)
        self.protocol_version = ""
        self.server_info = {}
        self.capabilities: dict[str, Any] = {}

    # 子类实现 ----------
    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    # 公共协议方法 ----------
    def initialize(self) -> dict[str, Any]:
        result = self.request("initialize", {
            "protocolVersion": LATEST_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        }) or {}
        self.protocol_version = str(result.get("protocolVersion") or "")
        self.server_info = dict(result.get("serverInfo") or {})
        self.capabilities = dict(result.get("capabilities") or {})
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        result = self.request("tools/list", {}) or {}
        tools = result.get("tools")
        return [t for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if not isinstance(result, dict):
            return {"content": [{"type": "text", "text": payload_to_text(result)}], "isError": False}
        return result

    def call_tool_text(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        result = self.call_tool(name, arguments)
        text = extract_tool_text(result)
        if result.get("isError"):
            raise MCPToolError(text or f"MCP tool '{name}' returned isError")
        return text

    def __enter__(self) -> "BaseMCPClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# stdio 传输
# ---------------------------------------------------------------------------
class StdioMCPClient(BaseMCPClient):
    """通过子进程 stdio 与 MCP Server 通信（一行一条 JSON-RPC 消息）。"""

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        cwd: str = "",
        timeout: float = 30.0,
    ):
        super().__init__(timeout=timeout)
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.cwd = cwd
        self._proc: subprocess.Popen[str] | None = None
        self._pending: dict[str, "queue.Queue[dict[str, Any]]"] = {}
        self._state_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._id = 0
        self._closed = False
        self._exited = False
        self._reader: threading.Thread | None = None
        self._stderr_tail: deque[str] = deque(maxlen=30)

    # ---- 进程生命周期 ----
    def _resolve_command(self) -> str:
        cmd = os.path.expandvars(os.path.expanduser(self.command.strip()))
        if cmd in ("python", "python3", "python.exe"):
            return sys.executable
        if os.sep not in cmd and (os.altsep is None or os.altsep not in cmd):
            return cmd
        path = Path(cmd)
        if path.is_absolute():
            return str(path)
        # 注意：不能 resolve symlink（.venv/bin/python 指向基础解释器，
        # 解引用后会丢失 venv 的 pyvenv.cfg 识别，导致找不到已安装依赖）
        if path.exists():
            return os.path.abspath(str(path))
        candidate = ROOT / path
        if candidate.exists():
            return os.path.abspath(str(candidate))
        return str(path)

    def _resolve_cwd(self) -> str | None:
        if not self.cwd:
            return None
        path = Path(os.path.expanduser(os.path.expandvars(self.cwd)))
        if path.is_absolute():
            return str(path)
        if path.exists():
            return str(path.resolve())
        candidate = ROOT / path
        return str(candidate.resolve()) if candidate.exists() else str(path)

    def start(self) -> None:
        with self._state_lock:
            if self._proc is not None and not self._exited:
                return
            argv = [self._resolve_command(), *self.args]
            merged_env = {**os.environ, **{str(k): str(v) for k, v in self.env.items()}}
            merged_env.setdefault("PYTHONUNBUFFERED", "1")
            try:
                self._proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    cwd=self._resolve_cwd(),
                    env=merged_env,
                )
            except OSError as exc:
                raise MCPClientError(f"Failed to start MCP server '{self.command}': {exc}") from exc
            self._exited = False
            self._reader = threading.Thread(
                target=self._read_loop, args=(self._proc,),
                name=f"mcp-stdio-{self.command}", daemon=True,
            )
            self._reader.start()
            threading.Thread(
                target=self._read_stderr, args=(self._proc,),
                name="mcp-stdio-stderr", daemon=True,
            ).start()

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            for line in stream:
                text = line.strip()
                if text:
                    self._stderr_tail.append(text)
        except Exception:  # noqa: BLE001 - 进程退出时关闭管道
            pass

    def _stderr_hint(self) -> str:
        tail = "\n".join(list(self._stderr_tail)[-5:])
        return f" | stderr: {tail}" if tail else ""

    def _read_loop(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stdout
        try:
            if stream is not None:
                for line in stream:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        message = json.loads(raw)
                    except ValueError:
                        # 非协议输出（例如误打到 stdout 的日志）忽略
                        logger.debug("MCP stdio non-JSON line: %s", raw[:200])
                        continue
                    self._dispatch(message)
        except Exception as exc:  # noqa: BLE001
            logger.debug("MCP stdio read loop ended: %s", exc)
        finally:
            with self._state_lock:
                self._exited = True
            code = proc.poll()
            err = MCPClientError(
                f"MCP server process exited (code={code}){self._stderr_hint()}"
            )
            self._fail_pending(err)

    def _dispatch(self, message: Any) -> None:
        if isinstance(message, list):
            for item in message:
                self._dispatch(item)
            return
        if not isinstance(message, dict):
            return
        if "id" in message and ("result" in message or "error" in message):
            with self._state_lock:
                waiter = self._pending.pop(str(message.get("id")), None)
            if waiter is not None:
                waiter.put(message)
            return
        if "method" in message and "id" in message:
            # 服务端反向请求（本客户端只实现 tools 能力，统一回 method not found）
            try:
                self._write(make_error(
                    message["id"], -32601, f"Client does not support method: {message.get('method')}"
                ))
            except Exception:  # noqa: BLE001
                pass
            return
        # 其余为通知，忽略

    def _fail_pending(self, err: Exception) -> None:
        with self._state_lock:
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.put({"_transport_error": err})

    # ---- 收发 ----
    def _write(self, payload: Any) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise MCPClientError("MCP stdio process is not started")
        if self._closed:
            raise MCPClientError("MCP stdio client is closed")
        data = encode_message(payload) + "\n"
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise MCPClientError(
                    f"MCP stdio pipe closed: {exc}{self._stderr_hint()}"
                ) from exc

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.start()
        with self._state_lock:
            self._id += 1
            request_id = self._id
            waiter: "queue.Queue[dict[str, Any]]" = queue.Queue()
            self._pending[str(request_id)] = waiter
        payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "method": method,
            "params": params or {},
        }
        try:
            self._write(payload)
            try:
                message = waiter.get(timeout=self.timeout)
            except queue.Empty as exc:
                raise MCPClientError(
                    f"MCP request '{method}' timed out after {self.timeout}s"
                ) from exc
        finally:
            with self._state_lock:
                self._pending.pop(str(request_id), None)
        transport_error = message.get("_transport_error")
        if isinstance(transport_error, Exception):
            raise transport_error
        if "error" in message and isinstance(message["error"], dict):
            err = message["error"]
            raise MCPClientError(
                f"MCP error {err.get('code')}: {err.get('message')}",
                code=err.get("code"), data=err.get("data"),
            )
        result = message.get("result")
        return result if isinstance(result, dict) else {"result": result}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.start()
        self._write(make_notification(method, params))

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        self._fail_pending(MCPClientError("MCP client closed"))


# ---------------------------------------------------------------------------
# Streamable HTTP 传输
# ---------------------------------------------------------------------------
def _parse_sse_messages(text: str) -> list[Any]:
    """解析 text/event-stream 响应体中的 data 行（兼容多事件/多行 data）。"""
    messages: list[Any] = []
    data_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        if not line.strip():
            if data_lines:
                try:
                    messages.append(json.loads("\n".join(data_lines)))
                except ValueError:
                    pass
                data_lines = []
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        try:
            messages.append(json.loads("\n".join(data_lines)))
        except ValueError:
            pass
    return messages


class HttpMCPClient(BaseMCPClient):
    """通过 Streamable HTTP 与 MCP Server 通信（POST JSON-RPC）。"""

    def __init__(self, url: str, *, headers: dict[str, str] | None = None,
                 timeout: float = 30.0):
        super().__init__(timeout=timeout)
        self.url = url
        self.headers = dict(headers or {})
        self._client: httpx.Client | None = None
        self._client_lock = threading.RLock()
        self._session_id = ""
        self._id = 0
        self._id_lock = threading.Lock()

    def _http(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self.timeout, follow_redirects=True)
            return self._client

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _post(self, payload: Any) -> httpx.Response:
        try:
            resp = self._http().post(self.url, json=payload, headers=self._headers())
        except httpx.HTTPError as exc:
            raise MCPClientError(f"MCP HTTP request failed ({self.url}): {exc}") from exc
        session_id = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id")
        if session_id:
            self._session_id = session_id
        if resp.status_code >= 400:
            raise MCPClientError(
                f"MCP HTTP error {resp.status_code} ({self.url}): {resp.text[:300]}"
            )
        return resp

    @staticmethod
    def _select_message(messages: list[Any], request_id: Any) -> dict[str, Any]:
        for message in messages:
            if isinstance(message, dict) and str(message.get("id")) == str(request_id) and (
                "result" in message or "error" in message
            ):
                return message
        if len(messages) == 1 and isinstance(messages[0], dict) and "error" in messages[0]:
            return messages[0]
        raise MCPClientError(f"MCP HTTP response missing id={request_id}")

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._id_lock:
            self._id += 1
            request_id = self._id
        payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "method": method,
            "params": params or {},
        }
        resp = self._post(payload)
        content_type = (resp.headers.get("content-type") or "").lower()
        try:
            if "text/event-stream" in content_type:
                messages = _parse_sse_messages(resp.text)
            else:
                data = resp.json()
                messages = data if isinstance(data, list) else [data]
        except ValueError as exc:
            raise MCPClientError(f"MCP HTTP response is not valid JSON: {exc}") from exc
        if not messages:
            raise MCPClientError(f"MCP HTTP response is empty for method '{method}'")
        message = self._select_message(messages, request_id)
        if "error" in message and isinstance(message["error"], dict):
            err = message["error"]
            raise MCPClientError(
                f"MCP error {err.get('code')}: {err.get('message')}",
                code=err.get("code"), data=err.get("data"),
            )
        result = message.get("result")
        return result if isinstance(result, dict) else {"result": result}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._post(make_notification(method, params))

    def close(self) -> None:
        with self._client_lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:  # noqa: BLE001
                    pass
                self._client = None


# ---------------------------------------------------------------------------
# 进程内直连（测试 / 同进程嵌入）
# ---------------------------------------------------------------------------
class InMemoryMCPClient(BaseMCPClient):
    """不经过子进程/网络，直接调用本进程内 ``MCPServer`` 实例。"""

    def __init__(self, server: Any, timeout: float = 30.0):
        super().__init__(timeout=timeout)
        self.server = server
        self._id = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        response = self.server.handle_message({
            "jsonrpc": JSONRPC_VERSION,
            "id": self._id,
            "method": method,
            "params": params or {},
        })
        if response is None:
            return {}
        if "error" in response and isinstance(response["error"], dict):
            err = response["error"]
            raise MCPClientError(
                f"MCP error {err.get('code')}: {err.get('message')}",
                code=err.get("code"), data=err.get("data"),
            )
        result = response.get("result")
        return result if isinstance(result, dict) else {"result": result}

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.server.handle_message({
            "jsonrpc": JSONRPC_VERSION,
            "method": method,
            "params": params or {},
        })

    def close(self) -> None:
        return


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------
def create_mcp_client(server_cfg: MCPServerConfig, *, timeout: float | None = None) -> BaseMCPClient:
    """按配置创建 MCP 客户端（stdio / http）。"""
    effective_timeout = float(timeout if timeout is not None else server_cfg.timeout)
    transport = (server_cfg.transport or "stdio").lower()
    if transport == "stdio":
        if not server_cfg.command:
            raise MCPClientError(f"MCP server '{server_cfg.name}' missing command for stdio transport")
        return StdioMCPClient(
            command=server_cfg.command,
            args=list(server_cfg.args),
            env=dict(server_cfg.env),
            cwd=server_cfg.cwd,
            timeout=effective_timeout,
        )
    if transport == "http":
        if not server_cfg.url:
            raise MCPClientError(f"MCP server '{server_cfg.name}' missing url for http transport")
        return HttpMCPClient(
            server_cfg.url, headers=dict(server_cfg.headers), timeout=effective_timeout
        )
    raise MCPClientError(f"Unsupported MCP transport: {transport}")


def _cleanup_clients() -> None:
    for client in list(_ACTIVE_CLIENTS):
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass


_ACTIVE_CLIENTS: "weakref.WeakSet[BaseMCPClient]" = weakref.WeakSet()
atexit.register(_cleanup_clients)


def track_client(client: BaseMCPClient) -> BaseMCPClient:
    """登记客户端，进程退出时兜底关闭（manager 正常 close 后会自动移除）。"""
    try:
        _ACTIVE_CLIENTS.add(client)
    except TypeError:  # pragma: no cover - 不可弱引用时忽略
        pass
    return client
