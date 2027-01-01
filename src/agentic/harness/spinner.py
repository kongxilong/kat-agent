# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""命令行实时转圈动画（对齐原 cli/cli.py 的 _Spinner 能力）。

差异与增强：
- 使用后台线程而非 asyncio.Task，可在同步 CLI / Python API 中直接使用；
- 同时兼容 ``with Spinner(...)`` 与 ``async with Spinner(...)``；
- 支持 ``update(message)`` 在运行过程中切换阶段文案，并可直接作为
  EventReporter 的 progress 回调（``spinner.on_event``）；
- 非 TTY（重定向 / CI）自动静默，可用 ``KAT_AGENTIC_SPINNER=0`` 显式关闭。
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import threading
from typing import Any, TextIO

from ..observability import AgentEvent, env_flag

FRAMES = ("|", "/", "-", "\\")

DEFAULT_EVENT_MESSAGES: dict[str, str] = {
    "query_received": "正在理解问题…",
    "route_decision": "正在路由意图…",
    "memory_context": "正在加载记忆与上下文…",
    "llm_start": "LLM 推理中…",
    "llm_fallback": "模型切换重试中…",
    "tool_call_start": "执行工具中…",
    "permission_request": "等待工具权限审批…",
    "permission_approval": "审批完成，继续执行…",
    "approval_resume": "审批完成，从检查点恢复执行…",
    "context_compress": "上下文窗口压缩中…",
    "retrieval": "检索知识库中…",
    "crag_reflect": "检索结果自反思中…",
    "wrap_up": "汇总结果中…",
    "ingest": "知识切片入库中…",
    "maintain": "记忆整理中…",
    "benchmark": "基准评测中…",
    "evaluate": "RAG 评测中…",
}


class Spinner:
    """线程安全的终端 loading 动画。"""

    def __init__(
        self,
        interval: float = 0.1,
        *,
        enabled: bool | None = None,
        stream: TextIO | None = None,
    ) -> None:
        self._interval = max(0.02, float(interval))
        self._stream = stream or sys.stdout
        if enabled is None:
            enabled = bool(getattr(self._stream, "isatty", lambda: False)()) and env_flag(
                "KAT_AGENTIC_SPINNER", True
            )
        self._enabled = bool(enabled)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._message = ""
        self._last_rendered = ""
        self._last_len = 0

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, message: str = "正在处理…") -> "Spinner":
        if not self._enabled:
            return self
        with self._lock:
            if self.is_running():
                self._message = self._truncate(message)
                return self
            self._message = self._truncate(message)
            self._stop_event = threading.Event()
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        return self

    def update(self, message: str) -> None:
        with self._lock:
            self._message = self._truncate(message)

    def stop(self) -> None:
        with self._lock:
            if self._thread is None:
                return
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        thread.join(timeout=max(0.2, self._interval * 3))
        # 最后一次 update 可能来不及被后台线程渲染，补绘一次确保阶段文案不丢失
        if self._message and self._message != self._last_rendered:
            line = f"{self._message} {FRAMES[0]}"
            self._stream.write("\r" + line)
            self._stream.flush()
            self._last_len = max(self._last_len, len(line))
        self._clear_line()

    def _spin(self) -> None:
        idx = 0
        while True:
            with self._lock:
                msg = self._message
            self._last_rendered = msg
            line = f"{msg} {FRAMES[idx % len(FRAMES)]}"
            self._stream.write("\r" + line)
            self._stream.flush()
            self._last_len = max(self._last_len, len(line))
            idx += 1
            if self._stop_event.wait(self._interval):
                break

    def _clear_line(self) -> None:
        clear_len = max(self._terminal_width(), self._last_len, len(self._message) + 2)
        self._stream.write("\r" + (" " * clear_len) + "\r")
        self._stream.flush()
        self._last_len = 0

    @staticmethod
    def _terminal_width() -> int:
        try:
            return max(10, shutil.get_terminal_size((80, 20)).columns)
        except Exception:
            return 80

    def _truncate(self, message: str) -> str:
        max_len = max(10, self._terminal_width() - 2)
        if len(message) <= max_len:
            return message
        return message[: max_len - 1] + "…"

    def on_event(self, ev: AgentEvent) -> None:
        """作为 EventReporter.progress 回调：按事件动态更新文案。"""
        if not self._enabled:
            return
        text = ev.message
        if not text:
            template = DEFAULT_EVENT_MESSAGES.get(ev.name)
            if template:
                tool = ev.data.get("tool") or ev.data.get("name") or ""
                text = template.format(tool=tool, **ev.data) if tool else template
        if text:
            self.update(text)

    # 同步上下文管理器
    def __enter__(self) -> "Spinner":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # 兼容原 _Spinner 的 async 调用风格
    async def astart(self, message: str = "正在处理…") -> "Spinner":
        return self.start(message)

    async def astop(self) -> None:
        self.stop()

    async def __aenter__(self) -> "Spinner":
        return self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
