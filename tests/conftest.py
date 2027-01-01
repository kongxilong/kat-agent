# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""全局测试隔离：防止单测往用户真实 ~/.kat 目录写入配置、日志或假会话。"""

from __future__ import annotations

import pytest

from src.agentic.config import AgenticConfig, kat_home
from src.agentic.paths import KAT_HOME_ENV


@pytest.fixture(autouse=True)
def _isolate_default_agentic_paths(tmp_path, monkeypatch):
    """未显式指定路径时，回落到 pytest 临时目录（包含 ~/.kat 用户根目录）。"""
    home = tmp_path / "kat_home"
    home.mkdir(exist_ok=True)
    # KAT_HOME 指向临时目录后，配置会回退到工程 conf.yaml，不受本机 ~/.kat 影响
    monkeypatch.setenv(KAT_HOME_ENV, str(home))

    real_load = AgenticConfig.load

    def safe_load(cls, *args, **kwargs):
        cfg = real_load(*args, **kwargs)
        if cfg.log_dir == str(kat_home() / "logs"):
            cfg.log_dir = str(tmp_path / "isolated_logs")
        if cfg.db_path == str(kat_home() / "db" / "agentic.sqlite"):
            cfg.db_path = str(tmp_path / "isolated_agentic.sqlite")
        if cfg.langsmith.db_path == str(kat_home() / "logs" / "langsmith_traces.sqlite"):
            cfg.langsmith.db_path = str(tmp_path / "isolated_traces.sqlite")
        return cfg

    monkeypatch.setattr(AgenticConfig, "load", classmethod(safe_load))
