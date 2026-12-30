# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""按 session 分文件夹存储日志、会话切换与 exit/quit 退出。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.agentic import AgenticConfig
from src.agentic.observability import (
    AgentEvent,
    EventLogger,
    EventReporter,
    get_event_logger,
    safe_session_dir,
)


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "trace.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = True
    cfg.log_per_session = True
    cfg.rerank_enabled = False
    cfg.embed_dim = 8
    cfg.tool_retry_backoff = 0.0
    return cfg


def test_per_session_log_folders(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    a = EventLogger(cfg, session_id="sess_A", enabled=True)
    b = EventLogger(cfg, session_id="sess_B", enabled=True)
    EventReporter(session_id="sess_A", request_id="req_1", event_logger=a).emit("query_received", query="A")
    EventReporter(session_id="sess_B", request_id="req_2", event_logger=b).emit("query_received", query="B")

    assert a.log_dir == Path(cfg.log_dir) / "sess_A"
    assert b.log_dir == Path(cfg.log_dir) / "sess_B"
    assert (a.log_dir / "agentic.log").exists()
    assert (a.log_dir / "agentic_events.jsonl").exists()
    assert len(a.read_events(session_id="sess_A")) == 1
    assert len(b.read_events(session_id="sess_A")) == 1  # 可按 session_id 跨目录读取
    assert a.read_events(session_id="sess_A")[0]["request_id"] == "req_1"
    assert len(a.read_all_events()) == 2
    assert set(a.list_sessions()) == {"sess_A", "sess_B"}
    assert safe_session_dir("../evil/sid") == "evil_sid"  # 无路径分隔符，安全单层目录


def test_per_session_disabled_uses_flat_dir(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.log_per_session = False
    el = EventLogger(cfg, session_id="sess_A", enabled=True)
    EventReporter(session_id="sess_A", event_logger=el).emit("query_received")
    assert el.log_dir == Path(cfg.log_dir)
    assert (Path(cfg.log_dir) / "agentic_events.jsonl").exists()
    assert el.list_sessions() == []


def test_cli_plain_exit_and_quit(tmp_path: Path) -> None:
    from src.agentic.cli import _interactive_loop

    for word in ("exit", "quit", "EXIT", " /exit ", "/quit"):
        out: list[str] = []
        args = SimpleNamespace(
            session_id="sess_exit", conversation_id=None, user_id="u1",
            _cfg_obj=_cfg(tmp_path),
        )
        _interactive_loop(
            args, input_fn=lambda _p, w=word: w, out=out.append,
            pipe_factory=lambda _c: None,
        )
        assert out[-1] == "Bye.", word


def test_cli_session_switch_and_log_reads(tmp_path: Path, capsys) -> None:
    from src.agentic.cli import _interactive_loop

    cfg = _cfg(tmp_path)
    base = Path(cfg.log_dir)
    seen: list[str] = []

    class FakePipe:
        def __init__(self, c: AgenticConfig):
            self.cfg = c

        def handle(self, query, **kwargs):
            el = get_event_logger()
            sid = kwargs["session_id"]
            el.log(AgentEvent(name="query_received", session_id=sid,
                              request_id=kwargs["request_id"], data={"query": query}))
            seen.append(str(el.log_dir))
            return SimpleNamespace(intent="qa", route_reason="fake", cache_hit="",
                                   answer=f"reply:{query}")

    script = iter([
        "你好",           # sess_old 提问 -> 写入 sess_old 日志目录
        "/new",           # 开启新会话
        "/sessions",      # 列出会话
        "/logs --limit 2",  # 新会话无日志
        "/session 2",     # 切回 sess_old（列表序号）
        "/logs --limit 2",  # 读取 sess_old 日志
        "exit",
    ])
    out: list[str] = []
    args = SimpleNamespace(
        session_id="sess_old", conversation_id=None, user_id="u1",
        _cfg_obj=cfg,
    )
    _interactive_loop(args, input_fn=lambda _p: next(script),
                      pipe_factory=FakePipe, out=out.append)
    text = "\n".join(out)
    assert seen == [str(base / "sess_old")]
    assert f"log_dir={base / 'sess_old'}" in text
    assert "sess_old  (" in text  # /sessions 列出了旧会话
    assert "[resume session] session_id=sess_old" in text
    stdout = capsys.readouterr().out
    assert "query_received" in stdout  # /logs 读到切回会话的日志
    assert (base / "sess_old" / "agentic_events.jsonl").exists()
    assert json.loads((base / "sess_old" / "agentic_events.jsonl").read_text(encoding="utf-8"))["session_id"] == "sess_old"
    assert out[-1] == "Bye."


def test_all_log_records_have_session_id(tmp_path: Path) -> None:
    import logging

    from src.agentic.observability import (
        install_stdlib_bridge,
        make_reporter,
        reset_reporter,
        set_reporter,
    )

    cfg = _cfg(tmp_path)
    install_stdlib_bridge()  # pytest 会临时替换 root handlers，确保桥接在线
    # 1) 独立构造 reporter 不传 session_id 也会自动生成，保证日志不缺 session_id
    rep = make_reporter(cfg=cfg)
    assert rep.session_id.startswith("sess_")
    tok = set_reporter(rep)
    try:
        rep.emit("query_received", query="你好")
        logging.getLogger("src.agentic.llm").warning("LLM fallback triggered")
        logging.getLogger("fastembed").error("model unavailable")
    finally:
        reset_reporter(tok)

    el = rep.event_logger
    text = el.text_path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert len(lines) == 3  # 1 条结构化事件 + 2 条 stdlib/第三方日志
    assert all(f"session_id={rep.session_id}" in ln for ln in lines)
    assert "LLM fallback triggered" in text and "model unavailable" in text

    for item in el.read_events():
        assert item["session_id"] == rep.session_id
        assert item["data"]["session_id"] == rep.session_id
