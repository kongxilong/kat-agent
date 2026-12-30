# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""启动交互终端时按时间倒序突出最近 3 次会话，并额外提供最近 7 次。"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from src.agentic import AgenticConfig
from src.agentic.cli import _interactive_loop
from src.agentic.sessions import discover_sessions, recent_session_groups
from src.agentic.storage import LocalStore


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "agentic.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = False
    cfg.log_per_session = True
    cfg.rerank_enabled = False
    cfg.embed_dim = 8
    return cfg


def _seed_sessions(cfg: AgenticConfig) -> list[str]:
    """构造 12 条会话：8 条 SQLite 记忆 + 4 条仅日志，时间交错分布。"""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    expected: list[str] = []

    # minutes_ago 越大越旧；log-only 会话穿插在最近时间内
    specs = [
        ("sess_mem_01", 60, "conv_mem_01"),
        ("sess_log_02", 50, None),
        ("sess_mem_03", 40, "conv_mem_03"),
        ("sess_mem_04", 30, "conv_mem_04"),
        ("sess_log_05", 20, None),
        ("sess_mem_06", 15, "conv_mem_06"),
        ("sess_mem_07", 10, "conv_mem_07"),
        ("sess_log_08", 8, None),
        ("sess_mem_09", 6, "conv_mem_09"),
        ("sess_mem_10", 4, "conv_mem_10"),
        ("sess_log_11", 2, None),
        ("sess_mem_12", 1, "conv_mem_12"),
    ]
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        for sid, minutes_ago, conv in specs:
            ts = (now - timedelta(minutes=minutes_ago)).isoformat()
            if conv:
                store.upsert_conversation(conv, user_id="u1", title=f"title-{sid}")
                store.conn.execute(
                    """INSERT INTO turns (conversation_id, session_id, request_id,
                           role, content, created_at)
                       VALUES (?, ?, ?, 'user', 'question', ?)""",
                    (conv, sid, f"req_{sid}", ts),
                )
                store.conn.execute(
                    "UPDATE conversations SET created_at = ?, updated_at = ? WHERE id = ?",
                    (ts, ts, conv),
                )
            else:
                folder = Path(cfg.log_dir) / sid
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "agentic.log").write_text("log line\n", encoding="utf-8")
                epoch = (now - timedelta(minutes=minutes_ago)).timestamp()
                os.utime(folder, (epoch, epoch))
            expected.append(sid)
        store.conn.commit()
    return expected


def test_recent_session_groups_sorted_by_time_across_sources(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _seed_sessions(cfg)
    entries = discover_sessions(cfg, user_id="u1")
    recent, extra = recent_session_groups(entries)

    assert len(recent) == 3
    assert len(extra) == 7
    combined = recent + extra
    # 有 SQLite 真实交互的会话整体优先，组内按时间倒序；其后是纯日志会话
    assert [e.session_id for e in combined] == [
        "sess_mem_12", "sess_mem_10", "sess_mem_09",
        "sess_mem_07", "sess_mem_06", "sess_mem_04", "sess_mem_03",
        "sess_mem_01", "sess_log_11", "sess_log_08",
    ]
    assert all(e.has_real_interaction for e in combined[:8])
    assert all(not e.has_real_interaction for e in combined[8:])
    assert [e.activity_timestamp() for e in combined[:8]] == sorted(
        [e.activity_timestamp() for e in combined[:8]], reverse=True
    )
    assert [e.activity_timestamp() for e in combined[8:]] == sorted(
        [e.activity_timestamp() for e in combined[8:]], reverse=True
    )
    assert all(e.activity_at() for e in combined)


def test_startup_menu_highlights_last_three_and_defaults_to_last_session(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _seed_sessions(cfg)
    out: list[str] = []
    script = iter(["", "exit"])
    args = SimpleNamespace(
        session_id=None, conversation_id=None, user_id="u1", _cfg_obj=cfg,
    )
    _interactive_loop(args, input_fn=lambda _p: next(script),
                      pipe_factory=lambda _c: None, out=out.append)
    text = "\n".join(out)

    assert "发现 12 个已有会话" in text
    assert "── 最近 3 次会话（上次对话优先）──" in text
    assert "── 其他最近 7 次会话 ──" in text
    assert "← 上次会话" in text
    assert "直接回车 = 续接上次会话（第 1 条）" in text
    assert "1. sess_mem_12" in text and "2. sess_mem_10" in text and "3. sess_mem_09" in text
    assert "4. sess_mem_07" in text and "10. sess_log_08" in text
    assert "sess_log_05" not in text  # 启动菜单仅展示 3 + 7 条
    assert "session_id=sess_mem_12 | conversation_id=conv_mem_12 | user_id=u1 | session=续接" in text


def test_startup_menu_selects_extra_group_and_new(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _seed_sessions(cfg)
    args = SimpleNamespace(
        session_id=None, conversation_id=None, user_id="u1", _cfg_obj=cfg,
    )

    # 序号 4 属于「其他最近 7 次会话」的第一条
    out1: list[str] = []
    script1 = iter(["4", "/session", "exit"])
    _interactive_loop(args, input_fn=lambda _p: next(script1),
                      pipe_factory=lambda _c: None, out=out1.append)
    assert "session_id=sess_mem_07 | conversation_id=conv_mem_07 | user_id=u1 | session=续接" in "\n".join(out1)

    # 输入 n 仍然新建
    out2: list[str] = []
    script2 = iter(["n", "exit"])
    _interactive_loop(args, input_fn=lambda _p: next(script2),
                      pipe_factory=lambda _c: None, out=out2.append)
    assert "session=新建" in "\n".join(out2)


def test_real_interaction_outweighs_newer_log_only_directory(tmp_path: Path) -> None:
    """仅产生日志、无真实交互的会话不能挤掉用户上次对话的 SQLite 会话。"""
    cfg = _cfg(tmp_path)
    now = datetime.now(timezone.utc)
    old_ts = (now - timedelta(hours=1)).isoformat()
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        store.upsert_conversation("conv_real", user_id="u1", title="真实对话")
        store.conn.execute(
            """INSERT INTO turns (conversation_id, session_id, request_id,
                   role, content, created_at)
               VALUES ('conv_real', 'sess_real', 'req_real', 'user', '请问怎么请假', ?)""",
            (old_ts,),
        )
        store.conn.execute(
            "UPDATE conversations SET created_at=?, updated_at=? WHERE id='conv_real'",
            (old_ts, old_ts),
        )
        store.conn.commit()

    folder = Path(cfg.log_dir) / "sess_log_no_interaction"
    folder.mkdir(parents=True, exist_ok=True)
    ev = {
        "name": "run_start", "ts": now.timestamp(), "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "session_id": "sess_log_no_interaction", "data": {"model": "scripted"},
    }
    (folder / "agentic_events.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")

    recent, _ = recent_session_groups(discover_sessions(cfg, user_id="u1"))
    assert recent[0].session_id == "sess_real"
    assert any(e.session_id == "sess_log_no_interaction" for e in recent + discover_sessions(cfg, user_id="u1"))


def test_log_activity_time_uses_event_timestamp_not_dir_mtime(tmp_path: Path) -> None:
    """目录被触碰不应抬高会话活跃时间，应以事件内容时间为准。"""
    import json as _json
    from src.agentic.sessions import discover_sessions

    cfg = _cfg(tmp_path)
    now = datetime.now(timezone.utc)
    event_ts = (now - timedelta(hours=2)).timestamp()
    folder = Path(cfg.log_dir) / "sess_event_ts"
    folder.mkdir(parents=True, exist_ok=True)
    ev = {
        "name": "run_end", "ts": event_ts,
        "time": datetime.fromtimestamp(event_ts).strftime("%Y-%m-%d %H:%M:%S"),
        "session_id": "sess_event_ts", "data": {},
    }
    (folder / "agentic_events.jsonl").write_text(_json.dumps(ev) + "\n", encoding="utf-8")
    os.utime(folder, (now.timestamp(), now.timestamp()))

    entry = next(e for e in discover_sessions(cfg) if e.session_id == "sess_event_ts")
    assert abs(entry.activity_timestamp() - event_ts) < 1.0


def test_real_interaction_outweighs_newer_log_only_directory(tmp_path: Path) -> None:
    """仅产生日志、无真实交互的会话不能挤掉用户上次对话的 SQLite 会话。"""
    cfg = _cfg(tmp_path)
    now = datetime.now(timezone.utc)
    old_ts = (now - timedelta(hours=1)).isoformat()
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        store.upsert_conversation("conv_real", user_id="u1", title="真实对话")
        store.conn.execute(
            """INSERT INTO turns (conversation_id, session_id, request_id,
                   role, content, created_at)
               VALUES ('conv_real', 'sess_real', 'req_real', 'user', '请问怎么请假', ?)""",
            (old_ts,),
        )
        store.conn.execute(
            "UPDATE conversations SET created_at=?, updated_at=? WHERE id='conv_real'",
            (old_ts, old_ts),
        )
        store.conn.commit()

    folder = Path(cfg.log_dir) / "sess_log_no_interaction"
    folder.mkdir(parents=True, exist_ok=True)
    ev = {
        "name": "run_start", "ts": now.timestamp(), "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "session_id": "sess_log_no_interaction", "data": {"model": "scripted"},
    }
    (folder / "agentic_events.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")

    recent, _ = recent_session_groups(discover_sessions(cfg, user_id="u1"))
    assert recent[0].session_id == "sess_real"
    assert any(e.session_id == "sess_log_no_interaction" for e in recent + discover_sessions(cfg, user_id="u1"))


def test_log_activity_time_uses_event_timestamp_not_dir_mtime(tmp_path: Path) -> None:
    """目录被触碰不应抬高会话活跃时间，应以事件内容时间为准。"""
    import json as _json
    from src.agentic.sessions import discover_sessions

    cfg = _cfg(tmp_path)
    now = datetime.now(timezone.utc)
    event_ts = (now - timedelta(hours=2)).timestamp()
    folder = Path(cfg.log_dir) / "sess_event_ts"
    folder.mkdir(parents=True, exist_ok=True)
    ev = {
        "name": "run_end", "ts": event_ts,
        "time": datetime.fromtimestamp(event_ts).strftime("%Y-%m-%d %H:%M:%S"),
        "session_id": "sess_event_ts", "data": {},
    }
    (folder / "agentic_events.jsonl").write_text(_json.dumps(ev) + "\n", encoding="utf-8")
    os.utime(folder, (now.timestamp(), now.timestamp()))

    entry = next(e for e in discover_sessions(cfg) if e.session_id == "sess_event_ts")
    assert abs(entry.activity_timestamp() - event_ts) < 1.0
