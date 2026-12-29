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
1. ``<log_dir>/agentic.log``：人类可读的滚动日志（INFO 级别）；
2. ``<log_dir>/agentic_events.jsonl``：每行一个结构化 JSON 事件，便于检索与统计。

Spinner 等 UI 组件只需订阅 ``progress`` 回调即可显示实时阶段，无需侵入业务逻辑。
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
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
_DEFAULT_EVENT_LOGGER: "EventLogger | None" = None
_DEFAULT_LOCK = threading.RLock()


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
        self.session_id = session_id
        self.conversation_id = conversation_id
        self.request_id = request_id or new_request_id()
        self.user_id = user_id
        # 单次请求默认只跑一次 Agent，run_id 与 request_id 对齐；显式传入可分离
        self.run_id = run_id or self.request_id
        self.event_logger = event_logger
        self.progress = progress
        self.events: list[AgentEvent] = []

    def emit(self, name: str, *, message: str = "", step: int = 0, **data: Any) -> AgentEvent:
        ev = AgentEvent(
            name=name, run_id=self.run_id, step=step, message=message, data=data,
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


def set_reporter(reporter: EventReporter | None) -> contextvars.Token:
    return _CURRENT_REPORTER.set(reporter)


def reset_reporter(token: contextvars.Token) -> None:
    _CURRENT_REPORTER.reset(token)


def emit(event_name: str, *, message: str = "", step: int = 0, **data: Any) -> None:
    """在当前运行上下文发射事件（无上下文时静默）。"""
    reporter = _CURRENT_REPORTER.get()
    if reporter is not None:
        reporter.emit(event_name, message=message, step=step, **data)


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
    """结构化运行日志：文本滚动日志 + JSONL 事件流。"""

    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        *,
        log_dir: str | Path | None = None,
        log_level: str | None = None,
        json_format: bool | None = None,
        console: bool | None = None,
        enabled: bool | None = None,
        preview_chars: int | None = None,
    ):
        cfg = cfg or AgenticConfig.load()
        self.enabled = cfg.log_enabled if enabled is None else enabled
        self.log_dir = Path(log_dir or cfg.log_dir)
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
        if self.enabled:
            self._configure()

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
            fmt = (
                "%(asctime)s | %(levelname)-7s | %(message)s"
                if self.json_format
                else "%(asctime)s | KatAgentic | %(levelname)-7s | %(message)s"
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
    ) -> list[dict[str, Any]]:
        """读取最近的 JSONL 事件（供 CLI logs 子命令或离线分析使用）。"""
        if not self.jsonl_path.exists():
            return []
        filters = {
            "name": name, "run_id": run_id, "session_id": session_id,
            "conversation_id": conversation_id, "request_id": request_id,
            "user_id": user_id,
        }
        lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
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


def configure_logging(cfg: AgenticConfig | None = None, **kwargs: Any) -> EventLogger:
    """初始化全局默认 EventLogger（幂等）。"""
    global _DEFAULT_EVENT_LOGGER
    with _DEFAULT_LOCK:
        _DEFAULT_EVENT_LOGGER = EventLogger(cfg, **kwargs)
    return _DEFAULT_EVENT_LOGGER


def get_event_logger() -> EventLogger:
    global _DEFAULT_EVENT_LOGGER
    if _DEFAULT_EVENT_LOGGER is None:
        _DEFAULT_EVENT_LOGGER = EventLogger()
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
) -> EventReporter:
    """构造运行级 EventReporter；显式 enabled=False 时禁用日志落盘。"""
    event_logger = None
    if enabled is not False:
        event_logger = (
            EventLogger(log_dir=log_dir) if log_dir is not None else get_event_logger()
        )
        if enabled is True and not event_logger.enabled:
            event_logger = EventLogger(log_dir=log_dir, enabled=True)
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
