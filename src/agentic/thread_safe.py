# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""共享 SQLite 连接的跨线程访问保护。

LangGraph 并发 ToolNode 会在线程池中并行执行多个工具，若工具访问同一个
LocalStore / HybridStore 的 SQLite 连接，需允许跨线程并在方法级串行化写读，
以避免 ``SQLite objects created in a thread can only be used in that same thread``。
"""

from __future__ import annotations

import functools
import inspect
import threading
from typing import Any, Callable


class LockedMethodsMixin:
    """用共享 RLock 包装所有公开方法（可重入，避免递归与死锁）。"""

    _store_lock: threading.RLock | None = None

    def __getattribute__(self, name: str) -> Any:
        attr = super().__getattribute__(name)
        if name.startswith("_"):
            return attr
        lock = object.__getattribute__(self, "_store_lock")
        if lock is None or not inspect.ismethod(attr):
            return attr

        @functools.wraps(attr)
        def _locked(*args: Any, **kwargs: Any) -> Any:
            with lock:
                return attr(*args, **kwargs)

        return _locked


def shared_lock() -> threading.RLock:
    return threading.RLock()


def run_parallel(
    fn: Callable[[Any], Any],
    items: list[Any],
    *,
    max_workers: int | None = None,
) -> list[Any]:
    """按顺序返回结果地并发执行 fn；单元素或空列表无需线程池。"""
    if not items:
        return []
    if len(items) == 1:
        return [fn(items[0])]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max_workers or len(items)) as pool:
        return list(pool.map(fn, items))
