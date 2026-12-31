# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""SQLite 查询日志单测：查询前参数 + 查询后返回结果。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.agentic.config import AgenticConfig
from src.agentic.db_log import (
    configure_db_query_log, db_query_log_enabled, sql_op, wrap_sqlite_connection,
)
from src.agentic.io_log import DB_FILE_NAME, load_io_records
from src.agentic.observability import set_session_context, set_session_logger
from src.agentic.storage import LocalStore


@pytest.fixture(autouse=True)
def _restore_db_log_config():
    configure_db_query_log(enabled=True, max_rows=50, max_chars=2000, include_ddl=False)
    yield
    configure_db_query_log(enabled=True, max_rows=50, max_chars=2000, include_ddl=False)


def _setup(tmp_path: Path, sid: str = "sess_db_log"):
    cfg = AgenticConfig.load(tmp_path / "none.yaml")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_per_session = True
    cfg.db_query_log_enabled = True
    set_session_logger(sid, cfg=cfg)
    set_session_context(sid, "req_db_log")
    return cfg


def _records(tmp_path: Path, sid: str = "sess_db_log") -> list[dict]:
    return load_io_records(limit=100, session_id=sid, all_sessions=False,
                           file_name=DB_FILE_NAME)


def test_sql_op_and_disabled_switch(tmp_path):
    assert sql_op("  -- comment\n SELECT * FROM turns") == "SELECT"
    assert sql_op("WITH x AS (SELECT 1) SELECT * FROM x") == "WITH"
    assert sql_op("") == ""

    _setup(tmp_path)
    configure_db_query_log(enabled=False)
    assert not db_query_log_enabled()
    con = wrap_sqlite_connection(sqlite3.connect(":memory:"), db="test")
    con.execute("CREATE TABLE t (a TEXT)")
    con.execute("INSERT INTO t VALUES (?)", ("x",))
    con.close()
    assert _records(tmp_path) == []


def test_logged_connection_records_before_and_result(tmp_path):
    _setup(tmp_path)
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    con = wrap_sqlite_connection(raw, db="test", db_path=":memory:")

    con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, blob BLOB)")
    con.executemany("INSERT INTO items (name, blob) VALUES (?, ?)", [
        ("alpha", b"0" * 300), ("beta", b"1" * 10),
    ])
    cur = con.execute("SELECT id, name FROM items WHERE name = ?", ("alpha",))
    assert cur.fetchone()["name"] == "alpha"
    assert cur.fetchall() == []
    assert [r["name"] for r in con.execute("SELECT name FROM items ORDER BY id")] == [
        "alpha", "beta"
    ]

    with pytest.raises(sqlite3.OperationalError):
        con.execute("SELECT * FROM no_such_table")
    con.close()

    recs = _records(tmp_path)
    befores = [r for r in recs if r["kind"] == "db_query_before"]
    results = [r for r in recs if r["kind"] == "db_query_result"]
    assert len(befores) == len(results) == 4
    assert {r["query_id"] for r in befores} == {r["query_id"] for r in results}

    by_sql = {r["sql"]: r for r in results}
    sel = by_sql["SELECT id, name FROM items WHERE name = ?"]
    assert sel["params"] == ["alpha"]
    assert sel["rows"] == [{"id": 1, "name": "alpha"}]
    assert sel["row_count"] == 1 and sel["duration_ms"] >= 0
    assert sel["session_id"] == "sess_db_log" and sel["request_id"] == "req_db_log"
    assert sel["db"] == "test"
    assert sel["error"] == ""

    many = by_sql["INSERT INTO items (name, blob) VALUES (?, ?)"]
    assert many["params"] == [["alpha", "<bytes len=300>"], ["beta", "<bytes len=10>"]]
    assert many["row_count"] == 2

    err = by_sql["SELECT * FROM no_such_table"]
    assert "no_such_table" in err["error"]

    # 默认不记录 DDL / PRAGMA
    assert all(not r["sql"].startswith(("CREATE", "PRAGMA")) for r in recs)


def test_local_store_queries_are_logged(tmp_path):
    cfg = _setup(tmp_path)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        assert store.cache_get("missing") is None
        store.cache_set("k1", "v1", ttl=60)
        assert store.cache_get("k1") == "v1"

    recs = _records(tmp_path)
    assert any("cache_kv" in r["sql"] for r in recs)
    results = [r for r in recs if r["kind"] == "db_query_result"]
    assert any(r["params"] == ["k1"] and r["rows"]
               and r["rows"][0].get("value") == "v1"
               for r in results)
    assert any(r["params"] == ["missing"] and r["rows"] == [] for r in results)
    # 落盘文件位于当前 session 目录，且是合法 JSONL
    log_file = tmp_path / "logs" / "sess_db_log" / DB_FILE_NAME
    assert log_file.exists()
    assert all(json.loads(line)["kind"].startswith("db_query_")
               for line in log_file.read_text(encoding="utf-8").splitlines())


def test_cli_logs_db_log(tmp_path, capsys):
    from src.agentic.cli import _build_parser, cmd_logs

    cfg = _setup(tmp_path)
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    con = wrap_sqlite_connection(raw, db="test")
    con.execute("CREATE TABLE t (id INTEGER)")
    con.execute("INSERT INTO t VALUES (?)", (7,))
    con.execute("SELECT id FROM t WHERE id = ?", (7,))
    con.close()

    args = _build_parser().parse_args([
        "logs", "--db-log", "--session-id", "sess_db_log", "--sql", "SELECT id FROM t",
    ])
    args._cfg_obj = cfg
    cmd_logs(args)
    out = capsys.readouterr().out
    assert "db_query_before" in out and "db_query_result" in out
    assert "SELECT id FROM t" in out and '"params": [7]' in out and '"rows": [{"id": 7}]' in out
