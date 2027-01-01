# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""SQLite 数据库显式初始化（首次使用 / 升级 / 重置）。

运行时 ``LocalStore`` / ``HybridStore`` / ``LocalTraceStore`` 构造时也会自动建表，
但首次拉取代码后通常希望先显式把库建好（含目录、WAL、索引、建表），
本模块提供幂等初始化入口，供以下两者复用：

- ``scripts/init_db.py``：独立脚本；
- ``python -m src.agentic.cli init-db``（交互终端内 ``/init-db``）。

DDL 仍以各 Store 自身的 ``CREATE TABLE IF NOT EXISTS`` 与迁移函数为唯一事实来源，
这里只负责触发建库、重置与结果汇总。
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from ..paths import resolve_kat_path

# SQLite 主库文件及 WAL / SHM / 回滚日志侧车文件
_DB_SIDECARS = ("", "-wal", "-shm", "-journal")

# sqlite-vec / FTS5 的虚表影子表（非业务表），汇总时过滤掉
_SHADOW_SUFFIX = re.compile(
    r"_(?:data|idx|content|docsize|config|info|chunks|rowids|vector_chunks\d+)$"
)


def _db_files(path: Path) -> list[Path]:
    return [Path(str(path) + suffix) for suffix in _DB_SIDECARS]


def remove_db_files(path: Path) -> list[str]:
    """删除库文件及其侧车文件，返回实际删除的路径；只接受普通文件。"""
    removed: list[str] = []
    for f in _db_files(Path(path)):
        if not f.exists():
            continue
        if f.is_dir():
            raise IsADirectoryError(
                f"拒绝删除目录: {f}（--reset 只删除 SQLite 库文件）"
            )
        f.unlink()
        removed.append(str(f))
    return removed


def inspect_db(path: Path) -> dict[str, Any]:
    """读取 SQLite 库中的业务表清单与文件大小。"""
    p = Path(path)
    if not p.exists():
        return {"tables": [], "table_count": 0, "size_bytes": 0}
    con = sqlite3.connect(str(p))
    try:
        names = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
    finally:
        con.close()
    tables = [n for n in names if not _SHADOW_SUFFIX.search(n)]
    return {"tables": tables, "table_count": len(tables), "size_bytes": p.stat().st_size}


def init_agentic_db(db_path: str | Path, dim: int = 512) -> dict[str, Any]:
    """建主业务库（业务表 + Redis mock 缓存表 + 检索底座表）。"""
    from .store import LocalStore

    p = Path(db_path)
    store = LocalStore(p, dim=dim)
    store.close()
    return {"name": "agentic", "path": str(p), **inspect_db(p)}


def init_retrieval_db(db_path: str | Path, dim: int = 512) -> dict[str, Any]:
    """建独立检索库（仅 documents / chunks / FTS5 / sqlite-vec，供 HybridStore 独立使用）。"""
    from ..retrieval.store import HybridStore

    p = Path(db_path)
    store = HybridStore(db_path=p, dim=dim)
    store.close()
    return {"name": "retrieval", "path": str(p), **inspect_db(p)}


def init_trace_db(db_path: str | Path) -> dict[str, Any]:
    """建本地 LangSmith 兼容追踪库（runs 表与索引）。"""
    from ..tracing import LocalTraceStore

    p = Path(db_path)
    LocalTraceStore(p)
    return {"name": "traces", "path": str(p), **inspect_db(p)}


def init_databases(
    cfg: Any = None,
    *,
    db_path: str | Path | None = None,
    dim: int | None = None,
    trace_db_path: str | Path | None = None,
    with_trace: bool = True,
    retrieval_db_path: str | Path | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """按配置初始化全部 SQLite 库（幂等）。

    Args:
        cfg: ``AgenticConfig``；缺省时按默认 ``conf.yaml``（含环境变量覆盖）加载。
        db_path: 覆盖主库路径（默认 ``cfg.db_path``，即 ``~/.kat/db/agentic.sqlite``）。
        dim: 向量维度（默认 ``cfg.embed_dim``）；已有库不会自动改维度，换维度需 ``reset=True``。
        trace_db_path: 覆盖追踪库路径（默认 ``cfg.langsmith.db_path``）。
        with_trace: 是否同时创建/升级追踪库，默认 True。
        retrieval_db_path: 可选，额外创建独立检索库（HybridStore 单库模式）。
        reset: 先删除已有库文件（含 -wal/-shm）再重建，**会清空数据**。
    """
    if cfg is None:
        from ..config import AgenticConfig

        cfg = AgenticConfig.load()

    dim_value = int(dim or getattr(cfg, "embed_dim", 512) or 512)
    log_dir = Path(resolve_kat_path(getattr(cfg, "log_dir", None), "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    langsmith = getattr(cfg, "langsmith", None)
    default_trace_path = getattr(langsmith, "db_path", "") or str(
        log_dir / "langsmith_traces.sqlite"
    )

    targets: list[tuple[str, Path]] = [("agentic", Path(db_path or cfg.db_path))]
    if with_trace:
        targets.append(("traces", Path(trace_db_path or default_trace_path)))
    if retrieval_db_path:
        targets.append(("retrieval", Path(retrieval_db_path)))

    existed = {str(p): p.exists() for _, p in targets}
    removed: list[str] = []
    if reset:
        for _, p in targets:
            removed.extend(remove_db_files(p))

    databases: list[dict[str, Any]] = []
    for name, path in targets:
        if name == "agentic":
            entry = init_agentic_db(path, dim=dim_value)
        elif name == "traces":
            entry = init_trace_db(path)
        else:
            entry = init_retrieval_db(path, dim=dim_value)
        entry["created"] = bool(reset or not existed.get(str(path), False))
        entry["existed_before"] = existed.get(str(path), False)
        databases.append(entry)

    return {
        "dim": dim_value,
        "reset": reset,
        "log_dir": str(log_dir),
        "removed_files": removed,
        "databases": databases,
    }


def format_init_summary(result: dict[str, Any]) -> list[str]:
    """把 ``init_databases`` 的返回值格式化为终端可读文本行。"""
    lines = [f"[init-db] 向量维度 dim={result.get('dim')} log_dir={result.get('log_dir')}"]
    if result.get("removed_files"):
        lines.append(f"  已删除旧库文件 {len(result['removed_files'])} 个（--reset）")
    for db in result.get("databases", []):
        state = "新建" if db.get("created") else "已存在·幂等校验"
        lines.append(
            f"  ✓ {db['name']:8s} {db['path']}  ({state}, "
            f"{db.get('table_count', 0)} 张表, {db.get('size_bytes', 0)} bytes)"
        )
        tables = db.get("tables") or []
        if tables:
            lines.append(f"    表: {', '.join(tables)}")
    return lines
