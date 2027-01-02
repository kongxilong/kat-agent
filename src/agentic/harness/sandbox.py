# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Bash 工具的操作系统级沙箱包装（可选，纵深防御）。

模式（``AGENTIC.sandbox_mode`` / ``KAT_AGENTIC_SANDBOX_MODE``）：
- ``off``（默认）：不加沙箱，仅依赖权限审批；
- ``workspace``：禁止写入工作目录与临时目录（/tmp、$TMPDIR、/dev）之外的位置；
- ``strict``：在 ``workspace`` 基础上再禁用网络访问。

实现方式：
- macOS：``sandbox-exec -p <seatbelt profile>``（SBPL 规则：默认允许、拒绝 file-write*、
  放行 workspace 与临时目录写入；strict 追加 ``(deny network*)``）；
- Linux：``bwrap``（只读根文件系统 + 可写 workspace 与 /tmp；strict 追加 ``--unshare-net``）。

若当前平台/系统未安装对应工具，``build_sandbox_command`` 返回 ``(None, note)``，
调用方按普通方式执行并把 note 提示给模型，避免静默失去沙箱还以为已隔离。
"""

from __future__ import annotations

import platform
import shutil
import tempfile
from pathlib import Path

from ..config import VALID_SANDBOX_MODES, _normalize_sandbox_mode

__all__ = [
    "VALID_SANDBOX_MODES",
    "normalize_sandbox_mode",
    "build_seatbelt_profile",
    "build_sandbox_command",
    "sandbox_available",
]


def normalize_sandbox_mode(value: object) -> str:
    return _normalize_sandbox_mode(value)


def _sbpl_quote(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def build_seatbelt_profile(workspace: str | Path, mode: str = "workspace") -> str:
    """生成 macOS seatbelt（SBPL）策略：仅允许写 workspace 与临时目录，strict 禁网。"""
    ws = str(Path(workspace).expanduser().resolve())
    writable = [ws, "/tmp", "/private/tmp", "/dev"]
    for extra in ("/private/var/tmp", tempfile.gettempdir()):
        if extra and extra not in writable:
            writable.append(extra)
    allows = "\n".join(
        f'  (allow file-write* (subpath "{_sbpl_quote(p)}"))' for p in writable
    )
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        allows,
    ]
    if normalize_sandbox_mode(mode) == "strict":
        lines.append("(deny network*)")
    return "\n".join(lines)


def _find_sandbox_exec(which) -> str | None:
    found = which("sandbox-exec")
    if found:
        return str(found)
    default = Path("/usr/bin/sandbox-exec")
    return str(default) if default.exists() else None


def build_sandbox_command(
    argv: list[str],
    workspace: str | Path,
    mode: str = "workspace",
    *,
    platform_name: str | None = None,
    which=None,
) -> tuple[list[str] | None, str]:
    """把命令 argv 包装为沙箱执行命令。

    返回 ``(wrapped_argv, note)``：
    - 沙箱可用：``wrapped_argv`` 为包装后的命令，``note`` 形如 ``workspace(sandbox-exec)``；
    - 沙箱不可用：``wrapped_argv`` 为 ``None``，``note`` 说明原因（调用方按普通方式执行）。
    """
    mode = normalize_sandbox_mode(mode)
    if mode == "off":
        return list(argv), ""
    sysname = platform_name or platform.system()
    finder = which or shutil.which
    ws = Path(workspace).expanduser().resolve()
    if sysname == "Darwin":
        exe = _find_sandbox_exec(finder)
        if exe:
            profile = build_seatbelt_profile(ws, mode)
            return [exe, "-p", profile, *argv], f"{mode}(sandbox-exec)"
    bwrap = finder("bwrap")
    if bwrap:
        ws_str = str(ws)
        wrapped = [
            str(bwrap), "--die-with-parent",
            "--ro-bind", "/", "/",
            "--bind", ws_str, ws_str,
            "--bind", "/tmp", "/tmp",
            "--dev", "/dev",
            "--proc", "/proc",
        ]
        if mode == "strict":
            wrapped.append("--unshare-net")
        wrapped.extend(["--chdir", ws_str, *argv])
        return wrapped, f"{mode}(bwrap)"
    return None, (
        f"sandbox_unavailable: 当前系统未找到可用的沙箱后端"
        f"（macOS 需要 /usr/bin/sandbox-exec，Linux 需要 bwrap），"
        f"命令以普通方式执行（mode={mode}）"
    )


def sandbox_available(mode: str = "workspace", platform_name: str | None = None) -> bool:
    """当前环境是否具备所选模式的沙箱后端（off 永远可用）。"""
    if normalize_sandbox_mode(mode) == "off":
        return True
    wrapped, _ = build_sandbox_command(
        ["/bin/true"], Path.cwd(), mode=mode, platform_name=platform_name
    )
    return wrapped is not None
