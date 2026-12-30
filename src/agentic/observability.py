# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Agent 运行可观测性：统一事件上报、结构化运行日志与进度订阅。

一次运行（Pipeline.handle / AgentRuntime.run）内，各组件通过 ContextVar 获取当前
EventReporter，统一发出带 session_id / conversation_id / request_id / run_id /
step / 时间戳的事件：

    session_id      一次 CLI/API 会话（进程级）标识，可跨多次请求
    conversation_id 业务层多轮对话标识（默认等于 session_id，可显式指定以续聊）
    request_id      该会话内每次用户输入/单次请求的唯一标识
    run_id          单轮 Agent 运行时（LangGraph）标识，默认与 request_id 一致

    query_received / route_decision / cache_hit / memory_context
    llm_start / llm_end / llm_error / llm_fallback
    context_compress / interrupt_detected
    tool_call_start / tool_call_retry / tool_call_end / tool_call_error
    retrieval / crag_reflect / ingest / run_end

事件同时写入两处：
1. ``<log_dir>/[<session_id>/]agentic.log``：人类可读的滚动日志（INFO 级别）；
2. ``<log_dir>/[<session_id>/]agentic_events.jsonl``：每行一个结构化 JSON 事件。

默认 ``log_per_session=True``：每个 session 独立一个日志子目录，切换会话时日志器
随之切换；设为 False 时保持旧的扁平目录结构。Spinner 等 UI 组件只需订阅
``progress`` 回调即可显示实时阶段，无需侵入业务逻辑。
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable

from .config import AgenticConfig

logger = logging.getLogger("kat.agentic")
_CURRENT_REPORTER: contextvars.ContextVar["EventReporter | None"] = contextvars.ContextVar(
    "kat_agentic_reporter", default=None
)
_CURRENT_SESSION_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "kat_agentic_session_id", default=""
)
_CURRENT_REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "kat_agentic_request_id", default=""
)
_DEFAULT_EVENT_LOGGER: "EventLogger | None" = None
_DEFAULT_LOCK = threading.RLock()
_SESSION_LOGGERS: dict[tuple[Any, ...], "EventLogger"] = {}
_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_session_dir(session_id: str) -> str:
    """把 session_id 转成安全的单层目录名，避免路径穿越。"""
    name = _SAFE_SESSION_RE.sub("_", str(session_id or "").strip()).strip("._")
    return name[:80] or "default"


def new_run_id() -> str:
    return f"run_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"


def new_session_id() -> str:
    """一次 CLI/API 会话的进程级标识。"""
    return f"sess_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"


def new_request_id() -> str:
    """同一会话内每次用户请求的唯一标识。"""
    return f"req_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"


def preview(value: Any, limit: int = 500) -> str:
    """把任意对象转成有长度上限的日志预览，避免记录敏感信息或超大 payload。"""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (dict, list, tuple)):
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    else:
        text = str(value)
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "…"


@dataclass
class AgentEvent:
    name: str
    run_id: str = ""
    step: int = 0
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    session_id: str = ""
    conversation_id: str = ""
    request_id: str = ""
    user_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.ts))
        return out


class EventReporter:
    """运行期事件发射器：同时投递给结构化日志与可选的进度回调。"""

    def __init__(
        self,
        *,
        run_id: str = "",
        session_id: str = "",
        conversation_id: str = "",
        request_id: str = "",
        user_id: str = "",
        event_logger: "EventLogger | None" = None,
        progress: Callable[[AgentEvent], None] | None = None,
    ):
        self.session_id = str(session_id or new_session_id())
        self.conversation_id = conversation_id or self.session_id
        self.request_id = request_id or new_request_id()
        self.user_id = user_id
        # 单次请求默认只跑一次 Agent，run_id 与 request_id 对齐；显式传入可分离
        self.run_id = run_id or self.request_id
        self.event_logger = event_logger
        self.progress = progress
        self.events: list[AgentEvent] = []
        # 让同一运行上下文中的 stdlib / 第三方库日志也能携带 session_id
        _CURRENT_SESSION_ID.set(self.session_id)
        _CURRENT_REQUEST_ID.set(self.request_id)

    def emit(self, name: str, *, message: str = "", step: int = 0, **data: Any) -> AgentEvent:
        _CURRENT_SESSION_ID.set(self.session_id)
        _CURRENT_REQUEST_ID.set(self.request_id)
        payload = dict(data)
        payload.setdefault("session_id", self.session_id)
        ev = AgentEvent(
            name=name, run_id=self.run_id, step=step, message=message, data=payload,
            session_id=self.session_id, conversation_id=self.conversation_id,
            request_id=self.request_id, user_id=self.user_id,
        )
        self.events.append(ev)
        if self.event_logger is not None:
            self.event_logger.log(ev)
        if self.progress is not None:
            try:
                self.progress(ev)
            except Exception as exc:  # pragma: no cover - UI 失败不能中断主链路
                logger.debug("progress callback failed: %s", exc)
        return ev


def get_reporter() -> EventReporter | None:
    return _CURRENT_REPORTER.get()


def set_session_context(session_id: str, request_id: str = "") -> None:
    """在运行前设置当前 session 上下文，让初始化阶段的 stdlib 日志也带 session_id。"""
    _CURRENT_SESSION_ID.set(str(session_id or ""))
    _CURRENT_REQUEST_ID.set(str(request_id or ""))


def get_session_context() -> tuple[str, str]:
    return _CURRENT_SESSION_ID.get(), _CURRENT_REQUEST_ID.get()


def set_reporter(reporter: EventReporter | None) -> contextvars.Token:
    if reporter is not None:
        _CURRENT_SESSION_ID.set(reporter.session_id)
        _CURRENT_REQUEST_ID.set(reporter.request_id)
    return _CURRENT_REPORTER.set(reporter)


def reset_reporter(token: contextvars.Token) -> None:
    _CURRENT_REPORTER.reset(token)
    _CURRENT_SESSION_ID.set("")
    _CURRENT_REQUEST_ID.set("")


def emit(event_name: str, *, message: str = "", step: int = 0, **data: Any) -> None:
    """在当前运行上下文发射事件（无上下文时静默）。"""
    reporter = _CURRENT_REPORTER.get()
    if reporter is not None:
        reporter.emit(event_name, message=message, step=step, **data)


class _SessionRecordFilter(logging.Filter):
    """给每条 LogRecord 补齐 session_id / request_id，供格式化器与桥接日志使用。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "session_id", ""):
            record.session_id = _CURRENT_SESSION_ID.get() or "-"
        if not getattr(record, "request_id", ""):
            record.request_id = _CURRENT_REQUEST_ID.get() or "-"
        return True


class _StdlibBridgeHandler(logging.Handler):
    """把运行期 stdlib / 第三方库日志转发到当前 session 的 agentic.log。

    仅在存在活动 session 上下文时生效；结构化事件已由 EventLogger 写入，不重复转发。
    """

    def emit(self, record: logging.LogRecord) -> None:
        sid = _CURRENT_SESSION_ID.get()
        if not sid or record.name.startswith("kat.agentic."):
            return
        try:
            rep = _CURRENT_REPORTER.get()
            el = rep.event_logger if (rep is not None and rep.event_logger is not None) else None
            if el is None or el.session_id != sid:
                el = get_session_logger(sid)
            if not el.enabled:
                return
            record.session_id = sid
            record.request_id = _CURRENT_REQUEST_ID.get() or "-"
            el._logger.handle(record)
        except Exception:  # pragma: no cover - 观测失败不能影响主链路
            pass


def install_stdlib_bridge() -> None:
    """幂等安装全局 stdlib 日志桥接（把非结构化日志也归入会话日志）。"""
    root = logging.getLogger()
    if any(isinstance(h, _StdlibBridgeHandler) for h in root.handlers):
        return
    root.addHandler(_StdlibBridgeHandler())


class _JsonLineHandler(logging.Handler):
    """把 AgentEvent 逐条写成 JSONL 的日志处理器。"""

    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        ev = getattr(record, "agent_event", None)
        if not isinstance(ev, AgentEvent):
            return
        line = json.dumps(ev.to_dict(), ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class EventLogger:
    """结构化运行日志：文本滚动日志 + JSONL 事件流，支持按 session 分文件夹。"""

    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        *,
        log_dir: str | Path | None = None,
        session_id: str | None = None,
        per_session: bool | None = None,
        log_level: str | None = None,
        json_format: bool | None = None,
        console: bool | None = None,
        enabled: bool | None = None,
        preview_chars: int | None = None,
    ):
        cfg = cfg or AgenticConfig.load()
        self.cfg = cfg
        self.enabled = cfg.log_enabled if enabled is None else enabled
        self.base_log_dir = Path(log_dir or cfg.log_dir)
        self.session_id = str(session_id or "")
        # 显式传 log_dir 时视为精确目录；分会话模式由配置或 per_session 显式控制
        if per_session is None:
            use_per_session = cfg.log_per_session if log_dir is None else False
        else:
            use_per_session = per_session
        self.per_session = bool(use_per_session)
        self.session_dir = safe_session_dir(self.session_id) if self.session_id else ""
        self.log_dir = (
            self.base_log_dir / self.session_dir
            if self.per_session and self.session_dir
            else self.base_log_dir
        )
        self.log_level = str(log_level or cfg.log_level).upper()
        self.json_format = cfg.log_json if json_format is None else json_format
        self.console = cfg.log_console if console is None else console
        self.preview_chars = cfg.log_preview_chars if preview_chars is None else preview_chars
        self.text_path = self.log_dir / "agentic.log"
        self.jsonl_path = self.log_dir / "agentic_events.jsonl"
        # 每个 EventLogger 独立持有 Logger，避免多实例（如不同 log_dir）互相覆盖 handler
        self._logger = logging.getLogger(f"kat.agentic.{id(self):x}")
        self._lock = threading.RLock()
        self._configured = False
        # 分会话日志器立即建目录；根目录日志器惰性创建，避免分会话模式下产生空文件
        if self.enabled and self.session_dir:
            self._configure()

    def close(self) -> None:
        """释放本实例持有的文件 handler（切换会话时避免句柄泄漏）。"""
        with self._lock:
            for h in list(self._logger.handlers):
                self._logger.removeHandler(h)
                h.close()
            self._configured = False

    def list_sessions(self) -> list[str]:
        """列出日志根目录下已有日志文件的 session 目录（按修改时间倒序）。"""
        if not self.base_log_dir.exists():
            return []
        found: list[tuple[float, str]] = []
        for item in self.base_log_dir.iterdir():
            if not item.is_dir():
                continue
            if not (item / "agentic_events.jsonl").exists() and not (item / "agentic.log").exists():
                continue
            found.append((item.stat().st_mtime, item.name))
        return [name for _, name in sorted(found, reverse=True)]

    def _configure(self) -> None:
        with self._lock:
            if self._configured:
                return
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._logger.setLevel(getattr(logging, self.log_level, logging.INFO))
            self._logger.propagate = False
            # 清理旧 handler，确保重复 configure 不产生重复输出
            for h in list(self._logger.handlers):
                self._logger.removeHandler(h)
                h.close()
            self._logger.addFilter(_SessionRecordFilter())
            fmt = (
                "%(asctime)s | %(levelname)-7s | session_id=%(session_id)s | %(message)s"
                if self.json_format
                else "%(asctime)s | KatAgentic | %(levelname)-7s | session_id=%(session_id)s | %(message)s"
            )
            formatter = logging.Formatter(fmt, datefmt="%H:%M:%S")
            text_handler = RotatingFileHandler(
                self.text_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
            )
            text_handler.setFormatter(formatter)
            self._logger.addHandler(text_handler)
            self._logger.addHandler(_JsonLineHandler(self.jsonl_path))
            if self.console:
                stream = logging.StreamHandler()
                stream.setFormatter(formatter)
                self._logger.addHandler(stream)
            self._configured = True

    def log(self, ev: AgentEvent) -> None:
        if not self.enabled:
            return
        if not self._configured:
            self._configure()
        data = {k: preview(v, self.preview_chars) for k, v in ev.data.items()}
        summary = " | ".join(f"{k}={v}" for k, v in data.items() if v != "")
        ids = " ".join(
            f"{k}={v}" for k, v in (
                ("session", ev.session_id), ("conv", ev.conversation_id),
                ("req", ev.request_id), ("run", ev.run_id),
            ) if v
        )
        head = f"[{ids}] step={ev.step} {ev.name}"
        if ev.message:
            head += f" ({ev.message})"
        record = self._logger.makeRecord(
            name=self._logger.name,
            level=logging.INFO,
            fn=__file__,
            lno=0,
            msg=f"{head} | {summary}" if summary else head,
            args=(),
            exc_info=None,
        )
        record.agent_event = AgentEvent(
            name=ev.name, run_id=ev.run_id, step=ev.step,
            message=ev.message, data=data, ts=ev.ts,
            session_id=ev.session_id, conversation_id=ev.conversation_id,
            request_id=ev.request_id, user_id=ev.user_id,
        )
        self._logger.handle(record)

    def _read_from_file(
        self, path: Path, limit: int, filters: dict[str, Any]
    ) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in reversed(lines):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if any(val and item.get(key) != val for key, val in filters.items()):
                continue
            out.append(item)
            if len(out) >= limit:
                break
        return list(reversed(out))

    def read_events(
        self,
        limit: int = 50,
        *,
        name: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        conversation_id: str | None = None,
        request_id: str | None = None,
        user_id: str | None = None,
        all_sessions: bool = False,
    ) -> list[dict[str, Any]]:
        """读取最近的 JSONL 事件（供 CLI logs 子命令或离线分析使用）。

        - 分会话模式下，传 ``session_id`` 会读取该 session 专属文件夹；
        - ``all_sessions=True`` 时汇总所有 session 文件夹（含扁平旧日志）。
        """
        filters = {
            "name": name, "run_id": run_id, "session_id": session_id,
            "conversation_id": conversation_id, "request_id": request_id,
            "user_id": user_id,
        }
        if all_sessions:
            return self.read_all_events(
                limit, name=name, run_id=run_id, session_id=session_id,
                conversation_id=conversation_id, request_id=request_id, user_id=user_id,
            )
        if self.per_session and not self.session_dir:
            # 根目录日志器作为聚合视图：按 session 优先读专属目录，否则汇总全部
            if session_id:
                candidate = self.base_log_dir / safe_session_dir(session_id) / "agentic_events.jsonl"
                return self._read_from_file(
                    candidate if candidate.exists() else self.jsonl_path, limit, filters
                )
            return self.read_all_events(
                limit, name=name, run_id=run_id, session_id=session_id,
                conversation_id=conversation_id, request_id=request_id, user_id=user_id,
            )
        path = self.jsonl_path
        if self.per_session and self.session_dir and session_id:
            path = self.base_log_dir / safe_session_dir(session_id) / "agentic_events.jsonl"
        return self._read_from_file(path, limit, filters)

    def read_all_events(
        self,
        limit: int = 50,
        *,
        name: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        conversation_id: str | None = None,
        request_id: str | None = None,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """跨所有 session 文件夹汇总读取事件（按时间倒序取最近 limit 条）。"""
        filters = {
            "name": name, "run_id": run_id, "session_id": session_id,
            "conversation_id": conversation_id, "request_id": request_id,
            "user_id": user_id,
        }
        paths: list[Path] = []
        if self.per_session:
            for sid in self.list_sessions():
                p = self.base_log_dir / sid / "agentic_events.jsonl"
                if p.exists():
                    paths.append(p)
        base_file = self.base_log_dir / "agentic_events.jsonl"
        if base_file.exists() and base_file not in paths:
            paths.append(base_file)
        if not paths:
            return []
        merged: list[dict[str, Any]] = []
        for p in paths:
            merged.extend(self._read_from_file(p, limit * 2, filters))
        merged.sort(key=lambda e: e.get("ts", 0))
        return merged[-limit:]


def configure_logging(cfg: AgenticConfig | None = None, **kwargs: Any) -> EventLogger:
    """初始化全局默认 EventLogger（幂等）；支持 ``session_id`` 分会话目录。"""
    global _DEFAULT_EVENT_LOGGER
    install_stdlib_bridge()
    with _DEFAULT_LOCK:
        for old in _SESSION_LOGGERS.values():
            old.close()
        _SESSION_LOGGERS.clear()
        if _DEFAULT_EVENT_LOGGER is not None:
            _DEFAULT_EVENT_LOGGER.close()
        _DEFAULT_EVENT_LOGGER = EventLogger(cfg, **kwargs)
    return _DEFAULT_EVENT_LOGGER


def get_event_logger() -> EventLogger:
    global _DEFAULT_EVENT_LOGGER
    if _DEFAULT_EVENT_LOGGER is None:
        install_stdlib_bridge()
        _DEFAULT_EVENT_LOGGER = EventLogger()
    return _DEFAULT_EVENT_LOGGER


def get_session_logger(
    session_id: str, *, cfg: AgenticConfig | None = None, **kwargs: Any
) -> EventLogger:
    """获取/缓存指定 session 的日志器（写入 ``<log_dir>/<session_id>/``）。"""
    base = cfg or get_event_logger().cfg
    key = (
        str(kwargs.get("log_dir") or base.log_dir),
        safe_session_dir(session_id),
        bool(kwargs.get("enabled", base.log_enabled)),
        str(kwargs.get("log_level", base.log_level)),
        bool(kwargs.get("json_format", base.log_json)),
        bool(kwargs.get("console", base.log_console)),
    )
    with _DEFAULT_LOCK:
        logger_obj = _SESSION_LOGGERS.get(key)
        if logger_obj is None:
            logger_obj = EventLogger(
                base, session_id=session_id, per_session=kwargs.pop("per_session", True),
                **kwargs,
            )
            _SESSION_LOGGERS[key] = logger_obj
        return logger_obj


def set_session_logger(
    session_id: str | None, *, cfg: AgenticConfig | None = None, **kwargs: Any
) -> EventLogger:
    """切换全局默认日志器到指定 session 文件夹；``session_id=None`` 回到根目录。"""
    global _DEFAULT_EVENT_LOGGER
    with _DEFAULT_LOCK:
        if session_id:
            _DEFAULT_EVENT_LOGGER = get_session_logger(session_id, cfg=cfg, **kwargs)
        else:
            _DEFAULT_EVENT_LOGGER = EventLogger(cfg, **kwargs)
    return _DEFAULT_EVENT_LOGGER


def make_reporter(
    *,
    run_id: str = "",
    session_id: str = "",
    conversation_id: str = "",
    request_id: str = "",
    user_id: str = "",
    progress: Callable[[AgentEvent], None] | None = None,
    log_dir: str | Path | None = None,
    enabled: bool | None = None,
    cfg: AgenticConfig | None = None,
) -> EventReporter:
    """构造运行级 EventReporter；默认按 session 分文件夹落盘，enabled=False 禁用落盘。"""
    session_id = str(session_id or new_session_id())
    event_logger = None
    if enabled is not False:
        base_cfg = cfg or get_event_logger().cfg
        if log_dir is not None:
            event_logger = EventLogger(log_dir=log_dir, session_id=session_id, cfg=base_cfg)
        elif base_cfg.log_per_session:
            event_logger = get_session_logger(session_id, cfg=base_cfg)
        else:
            event_logger = get_event_logger()
        if enabled is True and not event_logger.enabled:
            event_logger = EventLogger(
                log_dir=log_dir, session_id=session_id, cfg=base_cfg, enabled=True
            )
    return EventReporter(
        run_id=run_id, session_id=session_id, conversation_id=conversation_id,
        request_id=request_id, user_id=user_id,
        event_logger=event_logger, progress=progress,
    )


def progress_from_callback(fn: Callable[[str], None]) -> Callable[[AgentEvent], None]:
    """把「只接收消息字符串」的回调适配为事件处理器。"""
    def _handler(ev: AgentEvent) -> None:
        text = ev.message or ev.name
        if text:
            fn(text)

    return _handler


def env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")
