# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""全局测试隔离：防止单测往项目真实 data/logs / data/agentic.sqlite 写入假会话。"""

from __future__ import annotations

import pytest

from src.agentic.config import AgenticConfig


@pytest.fixture(autouse=True)
def _isolate_default_agentic_paths(tmp_path, monkeypatch):
    """未显式指定 log_dir / db_path 时，回落到 pytest 临时目录。"""
    real_load = AgenticConfig.load

    def safe_load(cls, *args, **kwargs):
        cfg = real_load(*args, **kwargs)
        if cfg.log_dir == "data/logs":
            cfg.log_dir = str(tmp_path / "isolated_logs")
        if cfg.db_path == "data/agentic.sqlite":
            cfg.db_path = str(tmp_path / "isolated_agentic.sqlite")
        if cfg.langsmith.db_path == "data/logs/langsmith_traces.sqlite":
            cfg.langsmith.db_path = str(tmp_path / "isolated_traces.sqlite")
        return cfg

    monkeypatch.setattr(AgenticConfig, "load", classmethod(safe_load))
