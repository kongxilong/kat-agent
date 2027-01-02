# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""MCP Server 连接管理：握手、拉取工具清单并注册远端工具。

职责边界：
- 读取 :class:`MCPConfig`，逐个连接启用的 MCP Server；
- ``tools/list`` 结果转换为 ToolRegistry 的 ToolSpec：对外名称即远端工具原名，
  内部注册键沿用 ``mcp_<tool_name>`` 约定（仅内部使用，不配置、不对外暴露）；
- 把远端工具的真实名称、所属 server、客户端句柄写入 ToolSpec，
  执行时向对应 MCP Server 发起 ``tools/call``；
- 退出时关闭所有连接（同时注册 atexit 兜底）。
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
from typing import Any, Callable

from ..observability import emit
from .client import BaseMCPClient, create_mcp_client, track_client
from .config import MCP_TOOL_PREFIX, MCPConfig, MCPServerConfig

logger = logging.getLogger(__name__)


class MCPManager:
    """管理多个 MCP Server 客户端，并把远端工具注册进本地 ToolRegistry。"""

    def __init__(
        self,
        config: MCPConfig,
        registry: Any = None,
        *,
        client_factory: Callable[[MCPServerConfig], BaseMCPClient] | None = None,
    ):
        self.config = config
        self.registry = registry
        self._client_factory = client_factory or create_mcp_client
        self._clients: dict[str, BaseMCPClient] = {}
        self._tool_info: dict[str, dict[str, Any]] = {}
        self._server_status: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._connected = False
        atexit.register(self.close)

    # ---------- 生命周期 ----------
    def bind_registry(self, registry: Any) -> None:
        self.registry = registry

    def connect_all(self) -> int:
        """连接所有启用的 MCP Server 并注册工具，返回注册工具总数（幂等）。"""
        with self._lock:
            if self._connected:
                return len(self._tool_info)
            if self.registry is None:
                raise RuntimeError("MCPManager requires a ToolRegistry before connect_all()")
            self._connected = True
        total = 0
        for server_cfg in self.config.servers:
            if not server_cfg.enabled:
                self._server_status[server_cfg.name] = {
                    "name": server_cfg.name, "enabled": False, "status": "disabled",
                    "transport": server_cfg.transport, "endpoint": server_cfg.endpoint,
                    "tools": [], "error": "",
                }
                continue
            try:
                total += self._connect_one(server_cfg)
            except Exception as exc:  # noqa: BLE001 - 单个 server 失败默认不影响其他 server
                logger.warning("MCP server '%s' connect failed: %s", server_cfg.name, exc)
                if self.config.fail_fast:
                    raise
        return total

    def _connect_one(self, server_cfg: MCPServerConfig) -> int:
        problems = server_cfg.validate()
        if problems:
            raise ValueError(f"MCP server '{server_cfg.name}' invalid config: {'; '.join(problems)}")
        t0 = time.perf_counter()
        emit(
            "mcp_connect_start",
            message=f"连接 MCP Server {server_cfg.name}…",
            server=server_cfg.name,
            transport=server_cfg.transport,
            endpoint=server_cfg.endpoint,
        )
        client: BaseMCPClient | None = None
        try:
            client = self._client_factory(server_cfg)
            track_client(client)
            init_result = client.initialize()
            raw_tools = client.list_tools()
        except Exception as exc:
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
            self._server_status[server_cfg.name] = {
                "name": server_cfg.name, "enabled": True, "status": "error",
                "transport": server_cfg.transport, "endpoint": server_cfg.endpoint,
                "tools": [], "error": str(exc),
            }
            emit(
                "mcp_connect_error",
                message=f"MCP Server {server_cfg.name} 连接失败",
                server=server_cfg.name,
                transport=server_cfg.transport,
                endpoint=server_cfg.endpoint,
                error=str(exc),
            )
            raise

        self._clients[server_cfg.name] = client
        registered = self._register_tools(server_cfg, client, raw_tools)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        self._server_status[server_cfg.name] = {
            "name": server_cfg.name,
            "enabled": True,
            "status": "connected",
            "transport": server_cfg.transport,
            "endpoint": server_cfg.endpoint,
            "protocol_version": getattr(client, "protocol_version", ""),
            "server_info": dict(getattr(client, "server_info", {}) or {}),
            "tools": registered,
            "latency_ms": latency_ms,
            "error": "",
        }
        emit(
            "mcp_connect_end",
            message=f"MCP Server {server_cfg.name} 已连接（{len(registered)} 个工具）",
            server=server_cfg.name,
            transport=server_cfg.transport,
            endpoint=server_cfg.endpoint,
            tools=registered,
            latency_ms=latency_ms,
        )
        return len(registered)

    # ---------- 工具注册 ----------
    def _register_tools(
        self,
        server_cfg: MCPServerConfig,
        client: BaseMCPClient,
        raw_tools: list[dict[str, Any]],
    ) -> list[str]:
        allow = set(server_cfg.tool_allowlist or [])
        deny = set(server_cfg.tool_denylist or [])
        registered: list[str] = []
        for tool in raw_tools:
            remote_name = str(tool.get("name") or "").strip()
            if not remote_name:
                continue
            if allow and remote_name not in allow:
                continue
            if remote_name in deny:
                continue
            full_name = f"{MCP_TOOL_PREFIX}{remote_name}"
            # 对外名称即远端原名：与已有本地工具/其他 MCP 工具重名时跳过，不覆盖
            if self.registry.has(remote_name) or self.registry.get(full_name) is not None:
                logger.warning("MCP tool '%s' conflicts with an existing tool; skipped", remote_name)
                continue
            description = str(tool.get("description") or f"MCP tool {remote_name} from {server_cfg.name}")
            schema = tool.get("inputSchema") or tool.get("input_schema") or {
                "type": "object", "properties": {},
            }
            self.registry.register(
                full_name,
                description,
                None,
                parameters=schema,
                keywords=["mcp", server_cfg.name],
                mcp_client=client,
                mcp_tool_name=remote_name,
                mcp_server=server_cfg.name,
                mcp_endpoint=server_cfg.endpoint,
            )
            info = {
                "name": remote_name,
                "remote_name": remote_name,
                "internal_name": full_name,
                "server": server_cfg.name,
                "description": description,
            }
            self._tool_info[full_name] = info
            registered.append(remote_name)
        return registered

    # ---------- 状态与关闭 ----------
    def status(self) -> list[dict[str, Any]]:
        """所有已配置 server 的连接状态（未连接的也会列出）。"""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        with self._lock:
            for server_cfg in self.config.servers:
                seen.add(server_cfg.name)
                if server_cfg.name in self._server_status:
                    out.append(dict(self._server_status[server_cfg.name]))
                else:
                    out.append({
                        "name": server_cfg.name,
                        "enabled": bool(server_cfg.enabled),
                        "status": "configured",
                        "transport": server_cfg.transport,
                        "endpoint": server_cfg.endpoint,
                        "tools": [i["name"] for i in self._tool_info.values() if i["server"] == server_cfg.name],
                        "error": "",
                    })
            for name, st in self._server_status.items():
                if name not in seen:
                    out.append(dict(st))
        return out

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": bool(self.config.enabled),
                "servers": self.status(),
                "tools": [i["name"] for i in self._tool_info.values()],
            }

    def tool_info(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._tool_info.values()]

    def close(self) -> None:
        """关闭全部 MCP 客户端并从 ToolRegistry 注销已注册工具（幂等）。"""
        with self._lock:
            clients = list(self._clients.items())
            self._clients.clear()
            tool_names = list(self._tool_info)
            self._tool_info.clear()
            self._connected = False
        for name, client in clients:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                logger.debug("close MCP client '%s' failed", name, exc_info=True)
        if self.registry is not None:
            for full_name in tool_names:
                try:
                    self.registry.unregister(full_name)
                except Exception:  # noqa: BLE001
                    pass
