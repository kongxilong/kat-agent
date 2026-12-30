# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""会话目录：综合当前 CLI 会话、本地 SQLite 记忆与运行日志目录。

会话列表不应只依赖日志文件夹（可能日志被清理、或只有记忆没有日志，反之亦然）。
本模块把三处来源按 session_id 归并，供交互终端 ``/sessions``、``/session``、
``/switch`` 使用，并在切换时还原对应的 conversation_id 以续接历史记忆。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import AgenticConfig
from .observability import EventLogger, get_event_logger, safe_session_dir
from .storage import LocalStore

_SOURCE_LABELS = {"current": "当前", "memory": "记忆", "log": "日志"}


@dataclass
class SessionInfo:
    """一条可切换的会话记录。"""

    session_id: str
    conversation_id: str = ""
    sources: list[str] = field(default_factory=list)
    turn_count: int = 0
    memory_count: int = 0
    tool_count: int = 0
    title: str = ""
    user_id: str = ""
    created_at: str = ""
    updated_at: str = ""
    log_dir: Path | None = None
    log_mtime: float = 0.0
    is_current: bool = False

    def __post_init__(self) -> None:
        self.conversation_id = self.conversation_id or self.session_id

    def add_source(self, source: str) -> None:
        if source not in self.sources:
            self.sources.append(source)

    @property
    def source_text(self) -> str:
        return "+".join(_SOURCE_LABELS.get(s, s) for s in self.sources) or "-"

    def activity_timestamp(self) -> float:
        """统一时间维度：优先 SQLite 更新时间，缺失时回落到日志目录 mtime。"""
        ts = _parse_timestamp(self.updated_at)
        return ts if ts > 0 else self.log_mtime

    def activity_at(self) -> str:
        """用于展示的最近活跃时间，统一格式化为本地时间。"""
        ts = self.activity_timestamp()
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts > 0 else ""

    @property
    def has_real_interaction(self) -> bool:
        """是否有 SQLite 记忆中的真实用户交互（轮次 / 长期记忆 / 工具调用）。"""
        return "memory" in self.sources and (
            self.turn_count > 0 or self.memory_count > 0 or self.tool_count > 0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "conversation_id": self.conversation_id,
            "sources": list(self.sources),
            "turn_count": self.turn_count,
            "memory_count": self.memory_count,
            "tool_count": self.tool_count,
            "title": self.title,
            "user_id": self.user_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "log_dir": str(self.log_dir) if self.log_dir else None,
            "is_current": self.is_current,
        }


def _log_dir_for(base_log_dir: Path, session_id: str) -> Path | None:
    """仅当该 session 的日志目录实际存在并返回路径，否则返回 None。"""
    path = base_log_dir / safe_session_dir(session_id)
    return path if path.is_dir() else None


def _parse_timestamp(value: str) -> float:
    """解析 SQLite 的 ISO / 空格格式时间为 epoch 秒；失败返回 0.0。"""
    text = (value or "").strip()
    if not text:
        return 0.0
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    try:
        return dt.timestamp()
    except (OverflowError, OSError, ValueError):
        return 0.0


def _last_record_time(path: Path) -> float:
    """从 JSONL 尾部读取最后一条记录的时间戳，避免把目录 mtime 当成活跃时间。"""
    if not path.is_file():
        return 0.0
    try:
        size = path.stat().st_size
        if size <= 0:
            return 0.0
        with path.open("rb") as fh:
            fh.seek(max(0, size - 8192))
            tail = fh.read().decode("utf-8", errors="replace")
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = obj.get("ts")
            if isinstance(ts, (int, float)) and ts > 0:
                return float(ts)
            time_str = obj.get("time")
            if isinstance(time_str, str) and time_str:
                parsed = _parse_timestamp(time_str)
                if parsed > 0:
                    return parsed
    except OSError:
        return 0.0
    return 0.0


def _log_activity_time(path: Path) -> float:
    """日志目录的真实活跃时间：事件/IO 记录时间 > 日志文件 mtime > 目录 mtime。"""
    for name in ("agentic_events.jsonl", "agent_io.jsonl"):
        ts = _last_record_time(path / name)
        if ts > 0:
            return ts
    for name in ("agentic_events.jsonl", "agent_io.jsonl", "agentic.log", "usage.jsonl"):
        f = path / name
        if f.is_file():
            return f.stat().st_mtime
    return path.stat().st_mtime if path.exists() else 0.0


def discover_sessions(
    cfg: AgenticConfig,
    *,
    current_session_id: str = "",
    current_conversation_id: str = "",
    user_id: str | None = None,
    event_logger: EventLogger | None = None,
) -> list[SessionInfo]:
    """综合「当前会话 + SQLite 记忆 + 日志目录」发现全部会话，按最近活跃排序。

    当前会话始终排在第一位（便于 ``/session <序号>`` 稳定引用）；其余按
    SQLite 的 updated_at 倒序，无时间戳的按日志目录修改时间兜底。
    """
    if event_logger is not None:
        el = event_logger
    else:
        default_el = get_event_logger()
        el = (
            default_el
            if Path(default_el.base_log_dir) == Path(cfg.log_dir)
            else EventLogger(cfg, enabled=False)  # 只读目录，避免污染当前全局日志器
        )
    base_log_dir = el.base_log_dir
    by_key: dict[str, SessionInfo] = {}
    by_dir: dict[str, SessionInfo] = {}

    def register(info: SessionInfo) -> SessionInfo:
        existing = by_key.get(info.session_id)
        if existing is None:
            by_key[info.session_id] = info
            by_dir[safe_session_dir(info.session_id)] = info
            return info
        for src in info.sources:
            existing.add_source(src)
        if not existing.conversation_id and info.conversation_id:
            existing.conversation_id = info.conversation_id
        existing.turn_count = max(existing.turn_count, info.turn_count)
        existing.memory_count = max(existing.memory_count, info.memory_count)
        existing.tool_count = max(existing.tool_count, info.tool_count)
        existing.title = existing.title or info.title
        existing.user_id = existing.user_id or info.user_id
        existing.created_at = existing.created_at or info.created_at
        if info.updated_at > existing.updated_at:
            existing.updated_at = info.updated_at
        if info.log_dir is not None and existing.log_dir is None:
            existing.log_dir = info.log_dir
        existing.log_mtime = max(existing.log_mtime, info.log_mtime)
        return existing

    # 1) 当前 CLI 会话（即使尚未落库或写日志，也应可见、可切换回来）
    if current_session_id:
        register(SessionInfo(
            session_id=current_session_id,
            conversation_id=current_conversation_id or current_session_id,
            user_id=user_id or "",
            sources=["current"],
            log_dir=_log_dir_for(base_log_dir, current_session_id),
            is_current=True,
        ))

    # 2) 本地 SQLite 记忆库（conversations / turns / memories / tool_audit）
    db_path = Path(cfg.db_path)
    if db_path.exists():
        with LocalStore(db_path, dim=cfg.embed_dim) as store:
            for row in store.list_sessions(user_id=user_id):
                sid = row["session_id"]
                register(SessionInfo(
                    session_id=sid,
                    conversation_id=row["conversation_id"] or sid,
                    sources=["memory"],
                    turn_count=row["turn_count"],
                    memory_count=row["memory_count"],
                    tool_count=row["tool_count"],
                    title=row["title"],
                    user_id=row["user_id"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    log_dir=_log_dir_for(base_log_dir, sid),
                ))

    # 3) 按 session 分文件夹的运行日志（兼容只有日志、没有记忆的会话）
    for dir_name in el.list_sessions():
        path = base_log_dir / dir_name
        mtime = _log_activity_time(path)
        info = by_dir.get(dir_name)
        if info is not None:
            info.add_source("log")
            info.log_dir = info.log_dir or path
            info.log_mtime = max(info.log_mtime, mtime)
        else:
            register(SessionInfo(
                session_id=dir_name,
                conversation_id=dir_name,
                sources=["log"],
                log_dir=path,
                log_mtime=mtime,
            ))

    entries = list(by_key.values())
    current = [e for e in entries if e.is_current]
    others = [e for e in entries if not e.is_current]
    others.sort(key=_session_sort_key, reverse=True)
    return current + others


def _session_sort_key(e: SessionInfo) -> tuple[int, float, str]:
    """真实交互优先，其次按时间倒序；无用户交互的纯日志会话不会挤掉上次对话。"""
    return (1 if e.has_real_interaction else 0, e.activity_timestamp(), e.session_id)


def recent_session_groups(
    entries: list[SessionInfo],
    *,
    recent: int = 3,
    extra: int = 7,
) -> tuple[list[SessionInfo], list[SessionInfo]]:
    """按真实交互优先 + 时间倒序拆分「最近 N 次会话」与「其他最近 M 次会话」。

    用于启动交互终端时优先突出上次对话的会话，同时保留更多历史会话可选。
    """
    others = sorted(
        (e for e in entries if not e.is_current),
        key=_session_sort_key,
        reverse=True,
    )
    return others[:recent], others[recent:recent + extra]


def find_session(entries: list[SessionInfo], key: str) -> SessionInfo | None:
    """按 session_id / conversation_id / 日志目录名 / 唯一前缀定位会话。"""
    key = (key or "").strip()
    if not key:
        return None
    for e in entries:
        if key in (e.session_id, e.conversation_id, safe_session_dir(e.session_id)):
            return e
    matches = [
        e for e in entries
        if e.session_id.startswith(key) or e.conversation_id.startswith(key)
    ]
    return matches[0] if len(matches) == 1 else None
