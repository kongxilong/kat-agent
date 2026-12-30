# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""LLM 轮次间的 Ctrl+C / 外部终止信号检测。

安装 SIGINT 处理器后，用户按 Ctrl+C 不会立刻抛出 KeyboardInterrupt 打断
LangGraph 状态机，而是置位事件；Harness 在每轮 LLM 调用后检查该事件并优雅收尾。
同一控制器也支持通过 trigger() / 外部 threading.Event 触发，便于测试与集成。
"""

from __future__ import annotations

import signal
import threading
from typing import Any


class InterruptController:
    def __init__(self, install_signal: bool = True):
        self._event = threading.Event()
        self._installed = False
        self._prev_handler: Any = None
        if install_signal:
            self.install()

    def install(self) -> None:
        """接管 SIGINT（幂等）；仅在非 Agent 执行期间恢复，避免污染宿主进程。"""
        if self._installed or threading.current_thread() is not threading.main_thread():
            return
        try:
            self._prev_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._signal_handler)
            self._installed = True
        except (ValueError, OSError):
            self._installed = False

    def _signal_handler(self, signum: int, frame: Any) -> None:
        self._event.set()

    def trigger(self) -> None:
        """外部触发终止（等价于 Ctrl+C）。"""
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.is_set():
            raise InterruptedError("Agent loop interrupted by user (Ctrl+C)")

    def clear(self) -> None:
        self._event.clear()

    def restore(self) -> None:
        """恢复先前 SIGINT handler，避免污染宿主进程。"""
        if self._installed:
            try:
                signal.signal(signal.SIGINT, self._prev_handler)
            except (ValueError, OSError):
                pass
            self._installed = False

    def __enter__(self) -> "InterruptController":
        return self

    def __exit__(self, *args: Any) -> None:
        self.restore()
