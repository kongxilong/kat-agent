"""SQLite 数据库显式初始化脚本与 init-db 子命令测试。"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from src.agentic import cli as agentic_cli
from src.agentic.config import AgenticConfig
from src.agentic.storage.init_db import (
    format_init_summary,
    init_databases,
    remove_db_files,
)

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_AGENTIC_TABLES = {
    "cache_kv", "cache_vec", "cache_vec_meta",
    "conversations", "turns", "ingest_jobs", "memories", "maintenance_log", "tool_audit",
    "documents", "chunks", "chunks_fts", "chunks_vec",
}


def _write_conf(tmp_path: Path, *, dim: int = 256) -> Path:
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        "AGENTIC:\n"
        f"  db_path: {tmp_path / 'data' / 'agentic.sqlite'}\n"
        f"  log_dir: {tmp_path / 'data' / 'logs'}\n"
        f"  embed_dim: {dim}\n"
        "  langsmith:\n"
        "    enabled: true\n"
        f"    db_path: {tmp_path / 'data' / 'logs' / 'langsmith_traces.sqlite'}\n",
        encoding="utf-8",
    )
    return conf


def _tables(db: Path) -> set[str]:
    con = sqlite3.connect(str(db))
    try:
        return {
            r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    finally:
        con.close()


def test_init_databases_creates_agentic_and_trace_dbs(tmp_path: Path) -> None:
    cfg = AgenticConfig.load(_write_conf(tmp_path, dim=256))
    result = init_databases(cfg)

    assert result["dim"] == 256
    names = [d["name"] for d in result["databases"]]
    assert names == ["agentic", "traces"]
    by_name = {d["name"]: d for d in result["databases"]}

    main = by_name["agentic"]
    assert main["created"] is True
    assert Path(main["path"]).exists() and Path(main["path"]).parent.is_dir()
    assert EXPECTED_AGENTIC_TABLES <= set(main["tables"])
    assert main["table_count"] == len(main["tables"])

    trace = by_name["traces"]
    assert trace["created"] is True
    assert "runs" in trace["tables"]

    # 向量维度按配置写入 DDL
    con = sqlite3.connect(main["path"])
    sql = con.execute("SELECT sql FROM sqlite_master WHERE name='chunks_vec'").fetchone()[0]
    con.close()
    assert "float[256]" in sql
    assert Path(cfg.log_dir).is_dir()

    # 幂等：重复执行不重建、不丢表
    again = init_databases(cfg)
    by_name2 = {d["name"]: d for d in again["databases"]}
    assert by_name2["agentic"]["created"] is False
    assert by_name2["traces"]["created"] is False
    assert again["removed_files"] == []
    assert EXPECTED_AGENTIC_TABLES <= set(by_name2["agentic"]["tables"])


def test_init_databases_reset_clears_existing_data(tmp_path: Path) -> None:
    cfg = AgenticConfig.load(_write_conf(tmp_path))
    init_databases(cfg)

    con = sqlite3.connect(cfg.db_path)
    con.execute(
        "INSERT INTO conversations (id, user_id, title, status, created_at, updated_at) "
        "VALUES ('c1', 'u1', 't', 'active', '2026-01-01', '2026-01-01')"
    )
    con.commit()
    con.close()

    result = init_databases(cfg, reset=True)
    assert result["reset"] is True
    removed = {Path(p).name for p in result["removed_files"]}
    assert "agentic.sqlite" in removed
    assert all(d["created"] for d in result["databases"])
    con = sqlite3.connect(cfg.db_path)
    assert con.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
    con.close()


def test_init_databases_optional_trace_and_retrieval_db(tmp_path: Path) -> None:
    cfg = AgenticConfig.load(_write_conf(tmp_path))
    retrieval = tmp_path / "data" / "retrieval.sqlite"
    result = init_databases(cfg, with_trace=False, retrieval_db_path=retrieval)
    assert [d["name"] for d in result["databases"]] == ["agentic", "retrieval"]
    assert not (tmp_path / "data" / "logs" / "langsmith_traces.sqlite").exists()
    assert {"documents", "chunks", "chunks_fts", "chunks_vec"} <= _tables(retrieval)


def test_remove_db_files_refuses_directory(tmp_path: Path) -> None:
    d = tmp_path / "agentic.sqlite"
    d.mkdir()
    with pytest.raises(IsADirectoryError):
        remove_db_files(d)


def test_init_db_script_runs_from_repo_root(tmp_path: Path) -> None:
    conf = _write_conf(tmp_path)
    proc = subprocess.run(
        [sys.executable, "scripts/init_db.py", "--conf", str(conf), "--json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dim"] == 256
    names = {d["name"]: d for d in payload["databases"]}
    assert set(names) == {"agentic", "traces"}
    assert Path(names["agentic"]["path"]).exists()
    assert EXPECTED_AGENTIC_TABLES <= set(names["agentic"]["tables"])


def test_cli_init_db_subcommand_and_interactive_reset_guard(
    tmp_path: Path, capsys
) -> None:
    conf = _write_conf(tmp_path)
    parser = agentic_cli._build_parser()

    args = parser.parse_args(["init-db", "--conf", str(conf), "--json"])
    agentic_cli.cmd_init_db(args)
    payload = json.loads(capsys.readouterr().out)
    assert {d["name"] for d in payload["databases"]} == {"agentic", "traces"}

    # 交互终端内（_cfg_obj 已绑定）截断 --reset，避免误删数据
    cfg = AgenticConfig.load(conf)
    args2 = parser.parse_args(["init-db", "--conf", str(conf), "--reset"])
    args2._cfg_obj = cfg
    agentic_cli.cmd_init_db(args2)
    out = capsys.readouterr().out
    assert "交互终端内不支持 --reset" in out
    assert Path(cfg.db_path).exists()

    # 文本汇总包含库名、表数、表清单
    text = "\n".join(format_init_summary(init_databases(cfg)))
    assert "agentic" in text and "traces" in text and "chunks_vec" in text
