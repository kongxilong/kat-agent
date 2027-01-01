# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat 用户配置根目录（``~/.kat``）路径解析。

默认用户根目录为 ``~/.kat``，可用环境变量 ``KAT_HOME`` 覆盖。配置文件、
技能、运行日志与 SQLite 数据库默认均落在该目录下：

    ~/.kat/
    ├── conf.yaml                     # 用户配置（AGENTIC 段等）
    ├── KAT.md                        # 用户级指令（可选，类似 ~/.claude/CLAUDE.md）
    ├── skills/                       # 用户技能目录
    ├── logs/                         # 运行日志 / IO 日志 / 本地追踪库
    │   └── langsmith_traces.sqlite
    └── db/
        ├── agentic.sqlite            # 主库
        └── retrieval.sqlite          # 独立检索库（可选）

配置文件中的相对路径以及历史 ``data/...`` 路径会自动映射到用户根目录，
保证从工程内 ``data/`` 平滑迁移；显式绝对路径始终原样保留。
"""

from __future__ import annotations

import os
from pathlib import Path

KAT_HOME_ENV = "KAT_HOME"
CONF_ENV = "KAT_AGENTIC_CONF"
DEFAULT_HOME_NAME = ".kat"

# 工程根目录（src/agentic/paths.py -> parents[2]）
ROOT = Path(__file__).resolve().parents[2]


def kat_home() -> Path:
    """返回用户配置根目录；``KAT_HOME`` 可覆盖，默认 ``~/.kat``。"""
    raw = os.environ.get(KAT_HOME_ENV, "").strip()
    base = Path(raw).expanduser() if raw else Path.home() / DEFAULT_HOME_NAME
    return base.resolve()


def _map_legacy_relative(key: str) -> str | None:
    """把历史工程内相对路径映射为 ``~/.kat`` 下的子路径。"""
    if key == "data":
        return ""
    if key.startswith("data/"):
        rest = key[len("data/"):]
        if rest == "logs" or rest.startswith("logs/") or rest == "skills" or rest.startswith("skills/"):
            return rest
        return "db/" + rest
    if key == "example/agentic/skills" or key.startswith("example/agentic/skills/"):
        return "skills" + key[len("example/agentic/skills"):]
    return None


def resolve_kat_path(raw: str | Path | None, default_subpath: str = "") -> str:
    """把配置中的路径解析为 ``~/.kat`` 下的绝对路径（字符串形式）。

    - 空值 -> ``kat_home() / default_subpath``；
    - 绝对路径或 ``~`` 开头 -> 仅展开 ``~``，不做重映射；
    - 历史 ``data/...`` / ``example/agentic/skills`` -> 映射到 ``~/.kat`` 对应子目录；
    - 其它相对路径 -> 相对 ``kat_home()`` 解析。
    """
    if raw is None or not str(raw).strip():
        return str(kat_home() / default_subpath)
    text = str(raw).strip()
    path = Path(text).expanduser()
    if path.is_absolute():
        return str(path)
    key = text.replace("\\", "/").rstrip("/")
    mapped = _map_legacy_relative(key)
    if mapped is not None:
        return str(kat_home() / mapped)
    return str(kat_home() / path)


def default_conf_path() -> Path:
    """默认配置文件：优先 ``~/.kat/conf.yaml``，不存在时回退工程根 ``conf.yaml``。"""
    user_conf = kat_home() / "conf.yaml"
    if user_conf.is_file():
        return user_conf
    legacy = ROOT / "conf.yaml"
    if legacy.is_file():
        return legacy
    return user_conf


def resolve_conf_path(conf_path: str | Path | None = None) -> Path:
    """解析配置路径：显式参数 > ``KAT_AGENTIC_CONF`` > ``~/.kat/conf.yaml`` > 工程 ``conf.yaml``。"""
    if conf_path is not None and str(conf_path).strip():
        return Path(conf_path).expanduser().resolve()
    env_conf = os.environ.get(CONF_ENV, "").strip()
    if env_conf:
        return Path(env_conf).expanduser().resolve()
    return default_conf_path()
