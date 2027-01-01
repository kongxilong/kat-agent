# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""工作目录 KAT.md 项目指令加载（对齐 Claude Code 的 CLAUDE.md）。

Claude Code 的注入方式（``prependUserContext``）：

- **不修改 system prompt**；
- 将各作用域 CLAUDE.md 内容包在 ``<system-reminder>`` 中，作为会话的
  第一条 user message（``isMeta=true``）插入到 system prompt 之后、全部对话历史之前；
- 按作用域从宽到窄加载（用户级 -> 项目级），并说明这些指令覆盖默认行为。

本模块对应实现：

- 用户级：``~/.kat/KAT.md``（可用 ``KAT_HOME`` 覆盖，类似 ``~/.claude/CLAUDE.md``）；
- 项目级：``<cwd>/KAT.md``（工作目录，类似 ``./CLAUDE.md``）；
- 也可通过 ``AGENTIC.kat_md_path`` 显式指定单个文件覆盖默认发现。
"""

from __future__ import annotations

import logging
from pathlib import Path

from .paths import kat_home

logger = logging.getLogger(__name__)

KAT_MD_FILENAME = "KAT.md"
# 与 Claude Code 一致：超过 4 MiB 的指令文件跳过
MAX_KAT_MD_BYTES = 4 * 1024 * 1024

INTRO = (
    "As you answer the user's questions, you can use the following context:\n"
    "# katMd"
)
OUTRO = (
    "IMPORTANT: this context may or may not be relevant to your tasks. "
    "You should not respond to this context unless it is highly relevant to your task."
)


def discover_kat_md_files(
    cwd: str | Path | None = None,
    explicit_path: str | Path | None = None,
) -> list[Path]:
    """按作用域从宽到窄返回存在的 KAT.md 文件（用户级 -> 工作目录级）。"""
    if explicit_path is not None and str(explicit_path).strip():
        p = Path(explicit_path).expanduser().resolve()
        return [p] if p.is_file() else []
    base = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
    candidates = [kat_home() / KAT_MD_FILENAME, base / KAT_MD_FILENAME]
    out: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if rp.is_file():
            out.append(rp)
    return out


def build_kat_md_reminder(
    cwd: str | Path | None = None,
    explicit_path: str | Path | None = None,
) -> str:
    """读取 KAT.md 并渲染为 Claude Code 风格的 ``<system-reminder>``；无内容时返回空串。"""
    sections: list[str] = []
    for path in discover_kat_md_files(cwd, explicit_path):
        try:
            if path.stat().st_size > MAX_KAT_MD_BYTES:
                logger.warning("KAT.md 超过 %d 字节，已跳过: %s", MAX_KAT_MD_BYTES, path)
                continue
            content = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("读取 KAT.md 失败 %s: %s", path, exc)
            continue
        if not content:
            continue
        sections.append(
            f"Contents of {path} (instructions override default behavior):\n{content}"
        )
    if not sections:
        return ""
    return (
        "<system-reminder>\n"
        f"{INTRO}\n"
        + "\n\n".join(sections)
        + f"\n\n{OUTRO}\n"
        "</system-reminder>"
    )
