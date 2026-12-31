# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""LLM 与工具调用的完整入参/响应本地落盘。

与 ``agentic.log`` / ``agentic_events.jsonl``（默认 500 字预览）不同，
``agent_io.jsonl`` 不做截断，完整记录每次 LLM 召回的 messages、工具 schema、
LLM 响应（含 tool_calls / usage）以及工具执行前后的入参与结果，便于离线排查。
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .config import AgenticConfig
from .observability import get_event_logger, get_reporter, get_session_context, safe_session_dir

logger = logging.getLogger(__name__)
IO_FILE_NAME = "agent_io.jsonl"
DB_FILE_NAME = "agent_db.jsonl"
_LOCK = threading.RLock()
_FILE_HANDLES: dict[str, Any] = {}
_SEQ = 0
_CURRENT_STEP: contextvars.ContextVar[int] = contextvars.ContextVar("kat_agentic_step", default=0)
_CURRENT_PHASE: contextvars.ContextVar[str] = contextvars.ContextVar("kat_agentic_llm_phase", default="main")


def set_step(step: int) -> contextvars.Token:
    return _CURRENT_STEP.set(int(step or 0))


def reset_step(token: contextvars.Token) -> None:
    _CURRENT_STEP.reset(token)


def current_step() -> int:
    return int(_CURRENT_STEP.get() or 0)


def set_llm_phase(phase: str) -> contextvars.Token:
    return _CURRENT_PHASE.set(str(phase or "main"))


def reset_llm_phase(token: contextvars.Token) -> None:
    _CURRENT_PHASE.reset(token)


def current_llm_phase() -> str:
    return str(_CURRENT_PHASE.get() or "main")


def resolve_io_path(
    session_id: str = "", cfg: AgenticConfig | None = None,
    *, file_name: str = IO_FILE_NAME,
) -> Path:
    """解析当前 session 的 agent_io.jsonl 路径（遵循 log_per_session 配置）。

    优先使用当前运行 reporter 绑定的 EventLogger，保证 I/O 记录与事件日志同目录；
    无活动 reporter 时回落到全局 session 日志器（如 CLI /logs）。
    """
    rep = get_reporter()
    el = (rep.event_logger if rep is not None and rep.event_logger is not None else None) or get_event_logger()
    base_cfg = cfg or el.cfg
    sid = str(session_id or (rep.session_id if rep else "") or get_session_context()[0] or el.session_id or "")
    if cfg is not None:
        base = Path(cfg.log_dir)
        per_session = bool(cfg.log_per_session)
    else:
        base = el.base_log_dir
        per_session = bool(el.per_session)
    folder = base / safe_session_dir(sid) if (per_session and sid) else base
    return folder / file_name


def record_io(
    kind: str,
    *,
    session_id: str = "",
    cfg: AgenticConfig | None = None,
    file_name: str = IO_FILE_NAME,
    **payload: Any,
) -> dict[str, Any]:
    """追加一条完整的 I/O JSON 记录，返回落盘记录（含 seq / io_file）。"""
    global _SEQ
    path = resolve_io_path(session_id, cfg, file_name=file_name)
    rep = get_reporter()
    ctx_sid, ctx_req = get_session_context()
    sid = str(session_id or (rep.session_id if rep else "") or ctx_sid or get_event_logger().session_id or "")
    rec: dict[str, Any] = {
        "ts": time.time(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "kind": kind,
        "session_id": sid,
        "conversation_id": rep.conversation_id if rep else "",
        "request_id": rep.request_id if rep else ctx_req,
        "run_id": rep.run_id if rep else "",
        "step": current_step(),
        "phase": current_llm_phase(),
        "io_file": str(path),
    }
    rec.update(payload)
    with _LOCK:
        _SEQ += 1
        rec["seq"] = _SEQ
        try:
            key = str(path)
            fh = _FILE_HANDLES.get(key)
            if fh is None or fh.closed:
                path.parent.mkdir(parents=True, exist_ok=True)
                fh = path.open("a", encoding="utf-8")
                _FILE_HANDLES[key] = fh
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
        except Exception as exc:  # noqa: BLE001 - 日志失败不应中断主链路
            logger.warning("write %s failed: %s", path.name, exc)
    return rec


def close_io_handles() -> None:
    """关闭缓存的 I/O 日志文件句柄（退出时自动调用）。"""
    with _LOCK:
        for fh in _FILE_HANDLES.values():
            with contextlib.suppress(Exception):
                fh.close()
        _FILE_HANDLES.clear()


atexit.register(close_io_handles)


def _read_file(
    path: Path,
    limit: int,
    *,
    kind: str | None = None,
    request_id: str | None = None,
    run_id: str | None = None,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if kind and item.get("kind") != kind:
            continue
        if request_id and item.get("request_id") != request_id:
            continue
        if run_id and item.get("run_id") != run_id:
            continue
        if session_id and item.get("session_id") != session_id:
            continue
        out.append(item)
        if len(out) >= limit:
            break
    return list(reversed(out))


def load_io_records(
    limit: int = 50,
    *,
    kind: str | None = None,
    session_id: str | None = None,
    request_id: str | None = None,
    run_id: str | None = None,
    all_sessions: bool = False,
    cfg: AgenticConfig | None = None,
    file_name: str = IO_FILE_NAME,
) -> list[dict[str, Any]]:
    """读取本地完整 I/O 记录（默认当前会话，all_sessions 跨会话按时间顺序汇总）。"""
    if not all_sessions:
        return _read_file(
            resolve_io_path(session_id or "", cfg, file_name=file_name), limit,
            kind=kind, request_id=request_id, run_id=run_id, session_id=session_id,
        )
    el = get_event_logger()
    base = Path(cfg.log_dir if cfg else el.base_log_dir)
    files: list[Path] = [base / file_name]
    if base.exists():
        files.extend(sorted(base.glob(f"*/{file_name}")))
    records: list[dict[str, Any]] = []
    for f in files:
        records.extend(_read_file(f, limit * 2, kind=kind, request_id=request_id,
                                  run_id=run_id, session_id=session_id))
    records.sort(key=lambda r: (r.get("ts", 0), r.get("seq", 0)))
    return records[-max(0, limit):]


@contextlib.contextmanager
def io_context(step: int = 0, phase: str = "main"):
    """在一次 LLM / 工具节点执行期间绑定 step 与 phase，退出后恢复上下文。"""
    st = set_step(step)
    ph = set_llm_phase(phase)
    try:
        yield
    finally:
        reset_llm_phase(ph)
        reset_step(st)


def new_io_id() -> str:
    return uuid.uuid4().hex[:8]
