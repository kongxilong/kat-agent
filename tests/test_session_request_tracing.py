# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""session_id / conversation_id / request_id / run_id 分层追踪单测（全离线）。"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.agentic.config import AgenticConfig
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.observability import (
    EventLogger,
    EventReporter,
    new_request_id,
    new_session_id,
)
from src.agentic.pipeline import AgenticPipeline
from src.agentic.storage import LocalStore

ROOT = Path(__file__).resolve().parents[1]


class ScriptedLLM:
    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.calls = 0

    def bind_tools(self, tools: Any) -> "ScriptedLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        item = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return item


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "trace.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = True
    cfg.tool_retry_backoff = 0.0
    cfg.rerank_enabled = False
    cfg.embed_dim = 8
    return cfg


def _pipeline(cfg: AgenticConfig, store: LocalStore, llm: ScriptedLLM) -> AgenticPipeline:
    return AgenticPipeline(cfg, store=store, llm=llm, extra_tools=True)


def test_id_generators_and_reporter_defaults():
    s1, s2 = new_session_id(), new_session_id()
    r1, r2 = new_request_id(), new_request_id()
    assert s1.startswith("sess_") and r1.startswith("req_")
    assert len({s1, s2, r1, r2}) == 4

    rep = EventReporter(session_id=s1, conversation_id="conv_x", request_id=r1)
    assert rep.run_id == r1  # 默认一次请求 = 一次运行
    rep.emit("query_received", query="你好")
    ev = rep.events[0]
    assert ev.session_id == s1
    assert ev.conversation_id == "conv_x"
    assert ev.request_id == r1
    assert ev.run_id == r1

    # 一次请求内可多次运行：run_id 与 request_id 分离，共享 request_id
    rep2 = EventReporter(session_id=s1, request_id=r1, run_id="run_custom")
    assert rep2.run_id != rep2.request_id
    assert rep2.emit("run_end").request_id == r1


def test_event_logger_filters_by_session_and_request(tmp_path):
    cfg = _cfg(tmp_path)
    logger = EventLogger(cfg, enabled=True)
    rep = EventReporter(
        session_id="sess_A", conversation_id="conv_A", request_id="req_1",
        user_id="u1", event_logger=logger,
    )
    rep.emit("query_received", query="第一问")
    rep.request_id = "req_2"
    rep.emit("answer_final", answer="答")
    rep2 = EventReporter(
        session_id="sess_B", conversation_id="conv_B", request_id="req_3",
        user_id="u2", event_logger=logger,
    )
    rep2.emit("query_received", query="别的会话")

    assert len(logger.read_events(session_id="sess_A")) == 2
    assert len(logger.read_events(request_id="req_1")) == 1
    assert len(logger.read_events(conversation_id="conv_A")) == 2
    assert len(logger.read_events(user_id="u2")) == 1
    assert len(logger.read_events(session_id="sess_A", name="answer_final")) == 1
    text = logger.text_path.read_text(encoding="utf-8")
    assert "session=sess_A" in text and "req=req_1" in text
    first = json.loads(logger.jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    assert first["session_id"] == "sess_A" and first["request_id"] == "req_1"


def test_pipeline_same_session_distinct_requests_and_db_trace(tmp_path):
    cfg = _cfg(tmp_path)
    sid = "sess_trace_01"
    llm = ScriptedLLM([
        LLMResponse(content="在 OA 系统提交，提前至少 3 个工作日。"),
        LLMResponse(content="至少提前 3 个工作日。"),
    ])
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        pipe = _pipeline(cfg, store, llm)
        r1 = pipe.handle("年假怎么申请？", session_id=sid, user_id="u1", use_cache=False)
        r2 = pipe.handle("那要提前几天提交？", session_id=sid, user_id="u1", use_cache=False)

        assert r1.session_id == r2.session_id == sid
        assert r1.conversation_id == r2.conversation_id == sid
        assert r1.request_id != r2.request_id
        assert r1.run_id == r1.request_id

        # 日志按 session / request 精准过滤
        logger = EventLogger(cfg, enabled=True)
        evs = logger.read_events(session_id=sid)
        assert len({e["request_id"] for e in evs}) == 2
        assert all(e["session_id"] == sid for e in evs)
        assert len(logger.read_events(request_id=r1.request_id)) >= 3  # query/route/answer...

        # DB turns 与日志、request 对齐
        t1 = store.get_turns_by_request(r1.request_id)
        t2 = store.get_turns_by_request(r2.request_id)
        assert len(t1) == 2 and len(t2) == 2
        assert all(t["session_id"] == sid for t in t1 + t2)
        assert all(t["request_id"] == r1.request_id for t in t1)
        assert all(t["request_id"] == r2.request_id for t in t2)
        assert store.get_conversation(sid) is not None


def test_new_session_can_resume_old_conversation(tmp_path):
    cfg = _cfg(tmp_path)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        pipe = _pipeline(cfg, store, ScriptedLLM([]))
        r1 = pipe.handle("你好", session_id="sess_old", user_id="u1", use_cache=False)
        # 新会话显式续接旧业务会话：session_id 不同，conversation_id 相同
        r2 = pipe.handle(
            "谢谢", session_id="sess_new", conversation_id="sess_old",
            user_id="u1", use_cache=False,
        )
        assert r1.session_id != r2.session_id
        assert r1.conversation_id == r2.conversation_id == "sess_old"
        # 闲聊分支同样在回答完成后写入完整一轮（user + assistant）
        turns = store.get_turns("sess_old")
        assert len(turns) == 4
        assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]
        assert {t["session_id"] for t in turns} == {"sess_old", "sess_new"}


def test_tool_audit_inherits_session_and_request(tmp_path):
    cfg = _cfg(tmp_path)
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="query_order", arguments={"order_id": "ORD1001"})
        ]),
        LLMResponse(content="订单已发货"),
    ])
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        pipe = _pipeline(cfg, store, llm)
        resp = pipe.handle(
            "订单 ORD1001 发货了吗？", session_id="sess_tool", request_id="req_tool_1",
            use_cache=False,
        )
        assert resp.request_id == "req_tool_1"
        audits = store.get_tool_audit_by_request("req_tool_1")
        assert len(audits) >= 1
        assert audits[0]["tool_name"] == "query_order"
        assert audits[0]["session_id"] == "sess_tool"
        assert audits[0]["conversation_id"] == "sess_tool"


def test_old_database_migration_adds_trace_columns(tmp_path):
    db = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
        CREATE TABLE turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
            intent TEXT NOT NULL DEFAULT '', rewritten_query TEXT NOT NULL DEFAULT '',
            cache_hit TEXT NOT NULL DEFAULT '', latency_ms REAL NOT NULL DEFAULT 0,
            meta_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
        );
        CREATE TABLE tool_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT, tool_name TEXT NOT NULL,
            arguments_json TEXT NOT NULL DEFAULT '{}', result_summary TEXT NOT NULL DEFAULT '',
            success INTEGER NOT NULL DEFAULT 1, retries INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL NOT NULL DEFAULT 0, created_at TEXT NOT NULL
        );
        INSERT INTO turns (conversation_id, role, content, created_at)
        VALUES ('legacy_conv', 'user', '历史问题', '2026-01-01');
    """)
    conn.commit()
    conn.close()

    with LocalStore(db, dim=8) as store:
        cols_turns = {r[1] for r in store.conn.execute("PRAGMA table_info(turns)")}
        cols_audit = {r[1] for r in store.conn.execute("PRAGMA table_info(tool_audit)")}
        assert {"session_id", "request_id"} <= cols_turns
        assert {"session_id", "conversation_id", "request_id"} <= cols_audit
        assert len(store.get_turns("legacy_conv")) == 1
        store.add_turn("legacy_conv", "user", "新问题", session_id="sess_m", request_id="req_m")
        assert store.get_turns_by_request("req_m")[0]["session_id"] == "sess_m"


def test_cli_repl_session_and_log_filters(tmp_path):
    cfg = _cfg(tmp_path)
    script = "\n".join([
        "你好",
        "谢谢",
        "/session",
        "/new",
        "/exit",
    ]) + "\n"
    cmd = [
        sys.executable, "-m", "src.agentic.cli",
        "--db", cfg.db_path, "--log-dir", cfg.log_dir, "--no-spinner",
        "repl", "--session-id", "sess_cli_repl",
    ]
    proc = subprocess.run(
        cmd, input=script, text=True, capture_output=True, cwd=str(ROOT), timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "session_id=sess_cli_repl" in out
    assert "request=req_" in out
    assert "[new session] session_id=sess_" in out
    req_ids = [line for line in out.splitlines() if "request=req_" in line]
    assert len(req_ids) == 2
    rid1 = req_ids[0].split("request=")[1].split("]")[0].strip()
    rid2 = req_ids[1].split("request=")[1].split("]")[0].strip()
    assert rid1 != rid2

    logs_cmd = [
        sys.executable, "-m", "src.agentic.cli",
        "--log-dir", cfg.log_dir, "--no-spinner",
        "logs", "--session-id", "sess_cli_repl", "--json",
    ]
    lp = subprocess.run(logs_cmd, text=True, capture_output=True, cwd=str(ROOT), timeout=60)
    assert lp.returncode == 0, lp.stderr
    events = json.loads(lp.stdout)
    assert events and all(e["session_id"] == "sess_cli_repl" for e in events)
    assert {rid1, rid2} <= {e["request_id"] for e in events}

    one_cmd = logs_cmd + ["--request-id", rid1]
    lp2 = subprocess.run(one_cmd, text=True, capture_output=True, cwd=str(ROOT), timeout=60)
    assert lp2.returncode == 0
    assert all(e["request_id"] == rid1 for e in json.loads(lp2.stdout))
