# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""MCP Server 配置模型。

支持在 ``conf.yaml`` 的 ``AGENTIC.mcp`` 段配置：

```yaml
AGENTIC:
  mcp:
    enabled: true
    tool_prefix: mcp_         # MCP 工具统一前缀，默认 mcp_
    fail_fast: false          # true 时任一 server 连接失败即抛错
    servers:
      demo:
        transport: stdio      # stdio | http
        command: .venv/bin/python
        args: ["-m", "src.agentic.mcp.demo_server"]
        env: {}
        cwd: ""
        enabled: true
        timeout: 30
        tool_allowlist: []    # 非空时只暴露列出的远端工具（原始名，不带前缀）
        tool_denylist: []     # 屏蔽列出的远端工具
      remote:
        transport: http
        url: http://127.0.0.1:8899/mcp
        headers: {}
```

也兼容 Claude Desktop 风格 ``mcpServers`` / ``type`` 键；环境变量
``KAT_AGENTIC_MCP_ENABLED``、``KAT_AGENTIC_MCP_SERVERS`` 可覆盖。
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_TRANSPORTS = ("stdio", "http")


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    return []


def _as_str_map(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(k): str(v) for k, v in value.items() if v is not None}


@dataclass
class MCPServerConfig:
    name: str
    transport: str = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str = ""
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    prefix: str = ""
    enabled: bool = True
    timeout: float = 30.0
    tool_allowlist: list[str] = field(default_factory=list)
    tool_denylist: list[str] = field(default_factory=list)

    @property
    def endpoint(self) -> str:
        if self.transport == "http":
            return self.url
        cmd = " ".join([self.command, *self.args]).strip()
        return f"stdio:{cmd}" if cmd else ""

    def effective_prefix(self, default: str = "mcp_") -> str:
        return self.prefix if self.prefix != "" else default

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transport": self.transport,
            "command": self.command,
            "args": list(self.args),
            "env": dict(self.env),
            "cwd": self.cwd,
            "url": self.url,
            "headers": dict(self.headers),
            "prefix": self.prefix,
            "enabled": self.enabled,
            "timeout": self.timeout,
            "tool_allowlist": list(self.tool_allowlist),
            "tool_denylist": list(self.tool_denylist),
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any], *,
                  default_prefix: str = "", default_timeout: float = 30.0) -> "MCPServerConfig":
        data = dict(data or {})
        transport = str(data.get("transport") or data.get("type") or "").strip().lower()
        if not transport:
            transport = "http" if data.get("url") else "stdio"
        if transport == "streamable_http":
            transport = "http"
        command = data.get("command")
        args: list[str] = []
        if isinstance(command, (list, tuple)):
            parts = [str(x) for x in command]
            command = parts[0] if parts else ""
            args.extend(parts[1:])
        command = str(command or "").strip()
        raw_args = data.get("args")
        if isinstance(raw_args, str):
            # 兼容 "args" 写成完整命令行片段的情况
            args.extend(shlex.split(raw_args))
        else:
            args.extend(_as_str_list(raw_args))
        if command and not args and " " in command and data.get("args") is None:
            # 兼容 command 直接写成完整命令行（如 "python -m server"）
            parts = shlex.split(command)
            command, args = parts[0], parts[1:]
        timeout = data.get("timeout", default_timeout)
        try:
            timeout = float(timeout)
        except (TypeError, ValueError):
            timeout = default_timeout
        return cls(
            name=name,
            transport=transport,
            command=command,
            args=args,
            env=_as_str_map(data.get("env")),
            cwd=str(data.get("cwd") or ""),
            url=str(data.get("url") or "").strip(),
            headers=_as_str_map(data.get("headers")),
            prefix=str(data.get("prefix") if data.get("prefix") is not None else data.get("tool_prefix") or default_prefix),
            enabled=bool(data.get("enabled", True)),
            timeout=timeout,
            tool_allowlist=_as_str_list(data.get("tool_allowlist")),
            tool_denylist=_as_str_list(data.get("tool_denylist")),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.transport not in SUPPORTED_TRANSPORTS:
            errors.append(f"unsupported transport: {self.transport} (expected one of {SUPPORTED_TRANSPORTS})")
        if self.transport == "stdio" and not self.command:
            errors.append("stdio transport requires 'command'")
        if self.transport == "http" and not self.url:
            errors.append("http transport requires 'url'")
        if self.timeout <= 0:
            errors.append("timeout must be > 0")
        return errors


@dataclass
class MCPConfig:
    enabled: bool = True
    tool_prefix: str = "mcp_"
    fail_fast: bool = False
    servers: list[MCPServerConfig] = field(default_factory=list)

    def server(self, name: str) -> MCPServerConfig | None:
        for s in self.servers:
            if s.name == name:
                return s
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "tool_prefix": self.tool_prefix,
            "fail_fast": self.fail_fast,
            "servers": [s.as_dict() for s in self.servers],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "MCPConfig":
        if not isinstance(data, dict):
            return cls()
        enabled = bool(data.get("enabled", True))
        tool_prefix = str(data.get("tool_prefix") or data.get("prefix") or "mcp_")
        fail_fast = bool(data.get("fail_fast", False))
        raw_servers = (
            data.get("servers")
            if data.get("servers") is not None
            else data.get("mcpServers")
            if data.get("mcpServers") is not None
            else data.get("clients")
        )
        items: list[tuple[str, dict[str, Any]]] = []
        if isinstance(raw_servers, dict):
            for name, spec in raw_servers.items():
                # 跳过 YAML 里用下划线开头的注释性键
                if str(name).startswith("_") or not isinstance(spec, dict):
                    continue
                items.append((str(name), spec))
        elif isinstance(raw_servers, list):
            for spec in raw_servers:
                if not isinstance(spec, dict):
                    continue
                name = str(spec.get("name") or "").strip()
                if not name:
                    continue
                items.append((name, spec))
        servers = [
            MCPServerConfig.from_dict(name, spec, default_prefix="", default_timeout=30.0)
            for name, spec in items
        ]
        return cls(
            enabled=enabled,
            tool_prefix=tool_prefix,
            fail_fast=fail_fast,
            servers=servers,
        )
