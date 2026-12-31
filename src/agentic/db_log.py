# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""SQLite 查询日志：记录查询前参数与查询后返回结果。

通过包装 ``sqlite3.Connection`` 拦截 ``execute / executemany / executescript``：
- 执行前写 ``db_query_before``（SQL、绑定参数、库标识）；
- 执行后写 ``db_query_result``（返回行、行数、耗时、异常、lastrowid 等）。

日志与 ``agent_io.jsonl`` 共用 session 目录与 session_id / request_id / run_id / step
上下文，但单独落在 ``agent_db.jsonl``，避免刷屏 I/O 日志。日志失败不影响主链路。
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

_SKIP_OPS = frozenset({
    "PRAGMA", "CREATE", "ALTER", "DROP", "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT",
    "RELEASE", "VACUUM", "ANALYZE", "ATTACH", "DETACH", "REINDEX",
})
_CONFIG: dict[str, Any] = {
    "enabled": True,
    "max_rows": 50,
    "max_chars": 2000,
    "include_ddl": False,
}
_LOCK = threading.RLock()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return default if raw is None else str(raw).strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


with _LOCK:
    _CONFIG["enabled"] = _env_bool("KAT_AGENTIC_DB_QUERY_LOG_ENABLED", True)
    _CONFIG["max_rows"] = max(1, _env_int("KAT_AGENTIC_DB_QUERY_LOG_MAX_ROWS", 50))
    _CONFIG["max_chars"] = max(100, _env_int("KAT_AGENTIC_DB_QUERY_LOG_MAX_CHARS", 2000))
    _CONFIG["include_ddl"] = _env_bool("KAT_AGENTIC_DB_QUERY_LOG_INCLUDE_DDL", False)


def configure_db_query_log(
    *,
    enabled: bool | None = None,
    max_rows: int | None = None,
    max_chars: int | None = None,
    include_ddl: bool | None = None,
) -> None:
    """同步全局查询日志配置（通常由 AgenticConfig 调用）。"""
    with _LOCK:
        if enabled is not None:
            _CONFIG["enabled"] = bool(enabled)
        if max_rows is not None:
            _CONFIG["max_rows"] = max(1, int(max_rows))
        if max_chars is not None:
            _CONFIG["max_chars"] = max(100, int(max_chars))
        if include_ddl is not None:
            _CONFIG["include_ddl"] = bool(include_ddl)


def db_query_log_enabled() -> bool:
    with _LOCK:
        return bool(_CONFIG["enabled"])


def sql_op(sql: str) -> str:
    """提取 SQL 首个操作关键字（跳过前导空白与 -- 注释）。"""
    text = re.sub(r"^\s*(?:--[^\n]*\n|\s)+", "", str(sql or ""), count=0)
    m = re.match(r"([A-Za-z]+)", text)
    return m.group(1).upper() if m else ""


def should_log_sql(sql: str) -> bool:
    with _LOCK:
        if not _CONFIG["enabled"]:
            return False
        if _CONFIG["include_ddl"]:
            return True
    return sql_op(sql) not in _SKIP_OPS


def _safe_value(value: Any, max_chars: int, depth: int = 0) -> Any:
    """避免向量 blob / 大文本撑爆日志；bytes 仅记录长度。"""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(value)}>"
    if isinstance(value, str):
        return value if len(value) <= max_chars else value[:max_chars] + "…(truncated)"
    if depth >= 3:
        return str(value)[:max_chars]
    if isinstance(value, dict):
        return {str(k): _safe_value(v, max_chars, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(v, max_chars, depth + 1) for v in value]
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)[:max_chars]


def _format_row(row: Any, max_chars: int) -> Any:
    if isinstance(row, sqlite3.Row):
        return {k: _safe_value(row[k], max_chars) for k in row.keys()}
    if isinstance(row, (tuple, list)):
        return [_safe_value(v, max_chars) for v in row]
    return _safe_value(row, max_chars)


def _format_result(rows: list[Any] | None, *, max_rows: int, max_chars: int) -> tuple[Any, bool]:
    if rows is None:
        return None, False
    total = 0
    truncated = len(rows) > max_rows
    shown: list[Any] = []
    for row in rows[:max_rows]:
        item = _format_row(row, max_chars)
        total += len(json.dumps(item, ensure_ascii=False, default=str))
        if total > max_chars * max_rows:
            truncated = True
            break
        shown.append(item)
    return shown, truncated


def _emit(kind: str, *, db: str, db_path: str, query_id: str, op: str,
          sql: str, params: Any, **extra: Any) -> None:
    try:
        # 延迟导入避免 config -> tracing -> db_log -> io_log -> config 循环
        from .io_log import DB_FILE_NAME, record_io

        record_io(
            kind, file_name=DB_FILE_NAME,
            db=db, db_path=db_path, query_id=query_id, op=op, sql=sql,
            params=params, **extra,
        )
    except Exception as exc:  # noqa: BLE001 - 日志失败不应中断数据库操作
        logger.debug("write agent_db.jsonl failed: %s", exc)


class LoggedCursor:
    """回放缓存查询结果，保证 execute 后立即可记录返回行，且调用方 fetch 行为不变。"""

    def __init__(self, cursor: sqlite3.Cursor, rows: list[Any] | None):
        self._cursor = cursor
        self._rows = rows
        self._pos = 0

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    @property
    def lastrowid(self) -> Any:
        return self._cursor.lastrowid

    @property
    def description(self) -> Any:
        return self._cursor.description

    @property
    def arraysize(self) -> int:
        return self._cursor.arraysize

    @arraysize.setter
    def arraysize(self, value: int) -> None:
        self._cursor.arraysize = value

    def fetchone(self) -> Any:
        if self._rows is None:
            return self._cursor.fetchone()
        if self._pos >= len(self._rows):
            return None
        row = self._rows[self._pos]
        self._pos += 1
        return row

    def fetchmany(self, size: int | None = None) -> list[Any]:
        if self._rows is None:
            return self._cursor.fetchmany(size) if size is not None else self._cursor.fetchmany()
        n = size if size is not None else self.arraysize
        chunk = self._rows[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def fetchall(self) -> list[Any]:
        if self._rows is None:
            return self._cursor.fetchall()
        chunk = self._rows[self._pos:]
        self._pos = len(self._rows)
        return chunk

    def __iter__(self) -> "LoggedCursor":
        return self

    def __next__(self) -> Any:
        row = self.fetchone()
        if row is None:
            raise StopIteration
        return row

    def close(self) -> None:
        self._cursor.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class LoggedConnection:
    """sqlite3.Connection 轻量代理，透明记录查询前参数与查询后返回结果。"""

    def __init__(self, conn: sqlite3.Connection, *, db: str = "agentic", db_path: str = ""):
        self._conn = conn
        self.db = db
        self.db_path = str(db_path or getattr(conn, "db_path", ""))

    @property
    def raw_connection(self) -> sqlite3.Connection:
        """供 sqlite_vec.load 等需要原生 Connection 的场景使用。"""
        return self._conn

    @property
    def row_factory(self) -> Any:
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value: Any) -> None:
        self._conn.row_factory = value

    def _params(self, params: Any) -> Any:
        with _LOCK:
            max_chars = _CONFIG["max_chars"]
        return _safe_value(params, max_chars)

    def execute(self, sql: str, params: Any = ()) -> Any:
        if not should_log_sql(sql):
            return self._conn.execute(sql, params)
        qid = uuid.uuid4().hex[:10]
        op = sql_op(sql)
        safe_params = self._params(params)
        _emit("db_query_before", db=self.db, db_path=self.db_path, query_id=qid,
              op=op, sql=sql, params=safe_params)
        t0 = time.perf_counter()
        error = ""
        try:
            cur = self._conn.execute(sql, params)
            rows = cur.fetchall() if cur.description is not None else None
        except Exception as exc:  # noqa: BLE001 - 记录失败后原样抛出
            error = str(exc)
            _emit("db_query_result", db=self.db, db_path=self.db_path, query_id=qid,
                  op=op, sql=sql, params=safe_params, duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                  row_count=0, rows=[], error=error)
            raise
        with _LOCK:
            max_rows, max_chars = _CONFIG["max_rows"], _CONFIG["max_chars"]
        result, truncated = _format_result(rows, max_rows=max_rows, max_chars=max_chars)
        _emit("db_query_result", db=self.db, db_path=self.db_path, query_id=qid,
              op=op, sql=sql, params=safe_params,
              duration_ms=round((time.perf_counter() - t0) * 1000, 2),
              row_count=len(rows) if rows is not None else cur.rowcount,
              rows=result, truncated=truncated,
              lastrowid=cur.lastrowid, error="")
        return LoggedCursor(cur, rows)

    def executemany(self, sql: str, seq_of_params: Iterable[Any]) -> Any:
        if not should_log_sql(sql):
            return self._conn.executemany(sql, seq_of_params)
        qid = uuid.uuid4().hex[:10]
        op = sql_op(sql)
        params_list = list(seq_of_params)
        safe_params = self._params(params_list)
        _emit("db_query_before", db=self.db, db_path=self.db_path, query_id=qid,
              op=op, sql=sql, params=safe_params)
        t0 = time.perf_counter()
        try:
            cur = self._conn.executemany(sql, params_list)
        except Exception as exc:  # noqa: BLE001
            _emit("db_query_result", db=self.db, db_path=self.db_path, query_id=qid,
                  op=op, sql=sql, params=safe_params,
                  duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                  row_count=0, rows=[], error=str(exc))
            raise
        _emit("db_query_result", db=self.db, db_path=self.db_path, query_id=qid,
              op=op, sql=sql, params=safe_params,
              duration_ms=round((time.perf_counter() - t0) * 1000, 2),
              row_count=cur.rowcount, rows=None, lastrowid=cur.lastrowid, error="")
        return cur

    def executescript(self, sql_script: str) -> Any:
        if not should_log_sql(sql_script):
            return self._conn.executescript(sql_script)
        qid = uuid.uuid4().hex[:10]
        safe_sql = self._params(sql_script)
        _emit("db_query_before", db=self.db, db_path=self.db_path, query_id=qid,
              op="SCRIPT", sql=safe_sql, params=[])
        t0 = time.perf_counter()
        try:
            cur = self._conn.executescript(sql_script)
        except Exception as exc:  # noqa: BLE001
            _emit("db_query_result", db=self.db, db_path=self.db_path, query_id=qid,
                  op="SCRIPT", sql=safe_sql, params=[],
                  duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                  row_count=0, rows=[], error=str(exc))
            raise
        _emit("db_query_result", db=self.db, db_path=self.db_path, query_id=qid,
              op="SCRIPT", sql=safe_sql, params=[],
              duration_ms=round((time.perf_counter() - t0) * 1000, 2),
              row_count=cur.rowcount, rows=None, error="")
        return cur

    def __enter__(self) -> "LoggedConnection":
        self._conn.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        return bool(self._conn.__exit__(exc_type, exc_value, traceback))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def wrap_sqlite_connection(
    conn: sqlite3.Connection, *, db: str = "agentic", db_path: str = ""
) -> LoggedConnection:
    """把原生 SQLite 连接包装为带查询日志的连接。"""
    return LoggedConnection(conn, db=db, db_path=db_path)
