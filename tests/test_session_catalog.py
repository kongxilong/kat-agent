# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""会话目录综合当前会话、本地 SQLite 记忆与日志目录。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.agentic import AgenticConfig
from src.agentic.observability import AgentEvent, EventLogger
from src.agentic.sessions import discover_sessions, find_session
from src.agentic.storage import LocalStore


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "agentic.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = True
    cfg.log_per_session = True
    cfg.rerank_enabled = False
    cfg.embed_dim = 8
    cfg.tool_retry_backoff = 0.0
    return cfg


def _seed_sqlite(cfg: AgenticConfig) -> None:
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        # 会话 A：session_id 与 conversation_id 分离（跨会话续接业务对话）
        store.upsert_conversation("conv_order", user_id="u1", title="订单咨询")
        store.add_turn("conv_order", "user", "ORD1001 发货了吗？",
                       session_id="sess_mem_a", request_id="req_1")
        store.add_turn("conv_order", "assistant", "已发货",
                       session_id="sess_mem_a", request_id="req_1")
        store.conn.execute(
            """INSERT INTO memories (memory_id, user_id, conversation_id, content,
                   last_review_at, next_review_at, created_at)
               VALUES ('mem_1', 'u1', 'conv_order', '用户关注 ORD1001',
                       '2026-12-30T00:00:00+00:00', '2026-12-31T00:00:00+00:00',
                       '2026-12-30T00:00:00+00:00')"""
        )
        store.conn.commit()
        # 会话 B：只有长期记忆，没有 turns / 日志
        store.conn.execute(
            """INSERT INTO memories (memory_id, user_id, conversation_id, content,
                   last_review_at, next_review_at, created_at)
               VALUES ('mem_2', 'u2', 'conv_only_mem', '仅记忆会话',
                       '2026-12-29T00:00:00+00:00', '2026-12-30T00:00:00+00:00',
                       '2026-12-29T00:00:00+00:00')"""
        )
        store.conn.commit()
        # 会话 C：只有工具审计，无 turns
        store.log_tool_call("query_order", {"id": "ORD1002"}, "ok",
                            session_id="sess_tool_only", conversation_id="conv_tool")


def test_sqlite_list_sessions_aggregates_all_sources(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _seed_sqlite(cfg)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        rows = {r["session_id"]: r for r in store.list_sessions()}
        assert set(rows) == {"sess_mem_a", "conv_only_mem", "sess_tool_only"}
        a = rows["sess_mem_a"]
        assert a["conversation_id"] == "conv_order"
        assert a["turn_count"] == 2
        assert a["memory_count"] == 1
        assert a["title"] == "订单咨询"
        assert a["user_id"] == "u1"
        assert rows["conv_only_mem"]["memory_count"] == 1
        assert rows["sess_tool_only"]["tool_count"] == 1

        filtered = store.list_sessions(user_id="u1")
        assert [r["session_id"] for r in filtered] == ["sess_mem_a"]


def test_discover_sessions_merges_current_memory_and_logs(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _seed_sqlite(cfg)

    # sess_mem_a 同时有日志；sess_log_only 只有日志没有记忆
    el_a = EventLogger(cfg, session_id="sess_mem_a", enabled=True)
    el_a.log(AgentEvent(name="query_received", session_id="sess_mem_a"))
    el_log = EventLogger(cfg, session_id="sess_log_only", enabled=True)
    el_log.log(AgentEvent(name="query_received", session_id="sess_log_only"))

    entries = discover_sessions(
        cfg, current_session_id="sess_current", current_conversation_id="sess_current",
    )
    by_id = {e.session_id: e for e in entries}
    assert entries[0].session_id == "sess_current"
    assert entries[0].is_current and "current" in entries[0].sources
    assert "memory" in by_id["sess_mem_a"].sources and "log" in by_id["sess_mem_a"].sources
    assert by_id["sess_mem_a"].conversation_id == "conv_order"
    assert by_id["sess_mem_a"].turn_count == 2 and by_id["sess_mem_a"].memory_count == 1
    assert by_id["sess_mem_a"].log_dir == Path(cfg.log_dir) / "sess_mem_a"
    assert by_id["sess_log_only"].sources == ["log"]
    assert by_id["conv_only_mem"].sources == ["memory"]
    assert by_id["conv_only_mem"].log_dir is None
    assert find_session(entries, "conv_order").session_id == "sess_mem_a"
    assert find_session(entries, "sess_mem").session_id == "sess_mem_a"


def test_cli_sessions_and_switch_resume_sqlite_conversation(tmp_path: Path, capsys) -> None:
    from src.agentic.cli import _interactive_loop

    cfg = _cfg(tmp_path)
    _seed_sqlite(cfg)
    # sess_mem_a 没有日志目录：只能靠 SQLite 记忆发现并切换
    out: list[str] = []
    seen: list[tuple[str, str]] = []

    class FakePipe:
        def __init__(self, c: AgenticConfig):
            self.cfg = c

        def handle(self, query, **kwargs):
            seen.append((kwargs["session_id"], kwargs["conversation_id"]))
            return SimpleNamespace(intent="qa", route_reason="fake", cache_hit="",
                                   answer=f"reply:{query}")

    script = iter([
        "/sessions --source memory",
        "/switch conv_order",    # 按 SQLite 业务会话 ID 切换
        "继续问",
        "/session 2",            # 按综合列表序号切换
        "再问",
        "exit",
    ])
    args = SimpleNamespace(
        session_id="sess_cli_new", conversation_id=None, user_id="u1", _cfg_obj=cfg,
    )
    _interactive_loop(args, input_fn=lambda _p: next(script),
                      pipe_factory=FakePipe, out=out.append)
    text = "\n".join(out)
    assert "sess_mem_a" in text and "conv_order" in text
    assert "记忆" in text and "memories=1" in text
    assert "[resume session] session_id=sess_mem_a | conversation_id=conv_order" in text
    assert seen[0] == ("sess_mem_a", "conv_order")  # 续接 SQLite 中的业务对话
    assert str(Path(cfg.log_dir) / "sess_mem_a") in text
    assert out[-1] == "Bye."


def test_cli_sessions_subcommand_json(tmp_path: Path, capsys) -> None:
    from src.agentic.cli import _build_parser, cmd_sessions

    cfg = _cfg(tmp_path)
    _seed_sqlite(cfg)
    args = _build_parser().parse_args(
        ["sessions", "--db", cfg.db_path, "--log-dir", cfg.log_dir,
         "--session-id", "sess_live", "--json"]
    )
    args._cfg_obj = cfg
    cmd_sessions(args)
    data = json.loads(capsys.readouterr().out)
    ids = {r["session_id"] for r in data}
    assert "sess_live" in ids and "sess_mem_a" in ids and "conv_only_mem" in ids
    by_id = {r["session_id"]: r for r in data}
    assert by_id["sess_live"]["sources"] == ["current"]
    assert by_id["sess_mem_a"]["conversation_id"] == "conv_order"
