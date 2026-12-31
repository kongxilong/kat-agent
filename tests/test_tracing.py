# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""本地 LangSmith 兼容追踪单测（离线、数据不出本机）。"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import threading
import time
from argparse import Namespace
from typing import Any

import pytest

from src.agentic import AgenticConfig
from src.agentic.cli import cmd_traces
from src.agentic.harness import AgentRuntime, InterruptController, ToolRegistry
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.observability import make_reporter, reset_reporter, set_reporter
from src.agentic.tracing import (
    LangSmithConfig, LangSmithTraceCallback, LocalTraceStore,
    assert_local_endpoint, build_callbacks, format_tree, serve_local_ui,
)


class ScriptedLLM:
    def __init__(self):
        self.model_name = "mock"
        self.calls = 0

    def bind_tools(self, tools: Any) -> "ScriptedLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(content="", tool_calls=[
                ToolCall(id="c1", name="echo", arguments={"text": "hi"})
            ])
        return LLMResponse(content="done")


def test_local_trace_store_tree_and_stats(tmp_path):
    store = LocalTraceStore(tmp_path / "traces.sqlite")
    store.create_run("root", name="run", run_type="chain", session_id="s1", request_id="r1")
    store.create_run("child", parent_run_id="root", name="echo", run_type="tool",
                     session_id="s1", request_id="r1")
    store.finish_run("child", status="success", outputs={"output": "ok"}, latency_ms=12.5)
    store.finish_run("root", status="success", outputs={"answer": "done"}, latency_ms=30.0)

    tree = store.get_run_tree("root")
    assert tree is not None and len(tree["children"]) == 1
    assert tree["children"][0]["name"] == "echo"
    assert len(store.root_trees()) == 1
    assert store.stats()["total_runs"] == 2
    assert store.stats()["sessions"] == 1
    assert "echo" in "\n".join(format_tree(tree))


def test_endpoint_guard_blocks_cloud():
    assert assert_local_endpoint("http://localhost:1984") == "http://localhost:1984"
    assert assert_local_endpoint("http://127.0.0.1:1984")
    assert assert_local_endpoint("http://192.168.1.10:1984")  # 内网自托管
    with pytest.raises(ValueError, match="拒绝向云端端点"):
        assert_local_endpoint("https://api.smith.langchain.com")
    assert assert_local_endpoint("https://api.smith.langchain.com", allow_cloud=True)


def test_build_callbacks_modes(tmp_path):
    cfg = LangSmithConfig.from_dict({"mode": "off", "db_path": str(tmp_path / "off.sqlite")})
    assert build_callbacks(cfg) == []
    cfg = LangSmithConfig.from_dict({"mode": "local", "db_path": str(tmp_path / "local.sqlite")})
    cbs = build_callbacks(cfg)
    assert len(cbs) == 1 and isinstance(cbs[0], LangSmithTraceCallback)
    # 自托管不可达时仍保留本地追踪，不抛错、不上传云端
    cfg.mode = "self_hosted"
    cfg.endpoint = "https://api.smith.langchain.com"
    assert len(build_callbacks(cfg)) == 1


def test_runtime_records_local_run_tree(tmp_path):
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "agent.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = False
    cfg.langsmith.db_path = str(tmp_path / "traces.sqlite")
    reg = ToolRegistry(cfg)
    reg.register("echo", "回声", lambda text: "echo:" + text)
    rt = AgentRuntime(
        cfg, reg, ScriptedLLM(), [],
        interrupt=InterruptController(install_signal=False),
    )
    tok = set_reporter(make_reporter(session_id="sess_x", request_id="req_x", user_id="u1"))
    try:
        res = rt.run("hi", skills=[], tool_names=["echo"])
    finally:
        reset_reporter(tok)
    assert res.answer == "done"
    store = LocalTraceStore(cfg.langsmith.db_path)
    roots = store.root_trees()
    assert len(roots) == 1
    root = roots[0]
    assert root["session_id"] == "sess_x" and root["request_id"] == "req_x"
    types = {r["run_type"] for r in store.list_runs(limit=100)}
    assert {"chain", "llm", "tool"} <= types


def test_cli_traces_command(tmp_path, capsys):
    cfg = AgenticConfig.load()
    cfg.langsmith.db_path = str(tmp_path / "traces.sqlite")
    store = LocalTraceStore(cfg.langsmith.db_path)
    store.create_run("r1", name="root", run_type="chain", session_id="s1")
    store.finish_run("r1", status="success", outputs={"answer": "ok"}, latency_ms=5.0)
    args = Namespace(_cfg_obj=cfg, limit=10, session_id=None, request_id=None,
                     run_id=None, prune_days=None, serve=False, json=False)
    cmd_traces(args)
    out = capsys.readouterr().out
    assert "[traces]" in out and "root" in out
    args.json = True
    cmd_traces(args)
    assert json.loads(capsys.readouterr().out)[0]["run_id"] == "r1"


def test_trace_tree_annotations_and_run_lookup(tmp_path):
    """每个 Run 具备唯一 trace_id/run_id、调用序号、毫秒级本地时间与模型/层标识。"""
    store = LocalTraceStore(tmp_path / "traces.sqlite")
    store.create_run("root", name="chain", run_type="chain",
                     start_time="2026-12-30T11:50:12.649+00:00", session_id="s1", request_id="r1")
    store.create_run("llm1", parent_run_id="root", name="ChatOpenAI", run_type="llm",
                     start_time="2026-12-30T11:50:12.660+00:00",
                     serialized={"id": ["langchain", "chat_models", "openai", "ChatOpenAI"],
                                 "kwargs": {"model_name": "deepseek-flash"}},
                     metadata={"langgraph_step": 1, "langgraph_node": "call_model"},
                     session_id="s1", request_id="r1")
    store.create_run("llm2", parent_run_id="root", name="deepseek-flash", run_type="llm",
                     start_time="2026-12-30T11:50:13.943+00:00",
                     metadata={"span_layer": "runtime"},
                     session_id="s1", request_id="r1")
    store.create_run("tool1", parent_run_id="root", name="create_ticket", run_type="tool",
                     start_time="2026-12-30T11:50:15.063+00:00",
                     session_id="s1", request_id="r1")

    tree = store.get_run_tree("root")
    assert tree["trace_id"] == "root" and tree["seq"] == 1 and tree["call_index"] == 1
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2}\.\d{3}", tree["start_local"])

    kids = tree["children"]
    assert [k["name"] for k in kids] == ["ChatOpenAI", "deepseek-flash", "create_ticket"]
    assert [k["call_index"] for k in kids] == [1, 2, 1]
    assert [k["seq"] for k in kids] == [2, 3, 4]
    assert all(k["trace_id"] == "root" for k in kids)
    assert kids[0]["model_name"] == "deepseek-flash"
    assert kids[0]["span_layer"] == "langchain" and kids[0]["step"] == 1
    assert kids[1]["model_name"] == "deepseek-flash" and kids[1]["span_layer"] == "runtime"

    assert store.trace_by_run("tool1")[0]["run_id"] == "root"
    assert store.trace_by_run("llm2")[0]["run_id"] == "root"
    assert store.trace_by_run("missing") == []
    text = "\n".join(format_tree(tree))
    assert "trace=" in text and "run=" in text and "@" in text


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_serve_local_ui_stops_on_single_ctrl_c_when_sigint_swallowed(tmp_path):
    """宿主接管 SIGINT 且只置位事件时，单次 Ctrl+C 仍应停止本地 Trace UI。"""
    ctrl = InterruptController(install_signal=True)
    try:
        assert signal.getsignal(signal.SIGINT) == ctrl._signal_handler
        cfg = LangSmithConfig.from_dict({"mode": "local", "db_path": str(tmp_path / "t.sqlite")})
        port = _free_port()
        sends = 0
        exited = threading.Event()

        def _send_ctrl_c() -> None:
            nonlocal sends
            for _ in range(100):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.02)
            sends += 1
            os.kill(os.getpid(), signal.SIGINT)
            # 防御：单次 Ctrl+C 若失效，补发一次避免测试挂死；断言会捕获该失败
            if not exited.wait(2.0):
                sends += 1
                os.kill(os.getpid(), signal.SIGINT)

        threading.Thread(target=_send_ctrl_c, daemon=True).start()
        t0 = time.monotonic()
        serve_local_ui(cfg, host="127.0.0.1", port=port)
        exited.set()
        assert sends == 1, "单次 Ctrl+C 应能停止本地 Trace UI"
        assert time.monotonic() - t0 < 2.0
        assert signal.getsignal(signal.SIGINT) == ctrl._signal_handler
    finally:
        ctrl.restore()


def test_runtime_restores_sigint_after_run_and_on_error(tmp_path, monkeypatch):
    """AgentRuntime 只在执行期间接管 SIGINT，结束后（含异常路径）恢复，避免污染后续命令。"""
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "agent.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = False
    cfg.langsmith.db_path = str(tmp_path / "traces.sqlite")
    reg = ToolRegistry(cfg)
    reg.register("echo", "回声", lambda text: "echo:" + text)
    before = signal.getsignal(signal.SIGINT)
    rt = AgentRuntime(cfg, reg, ScriptedLLM(), [])
    tok = set_reporter(make_reporter(session_id="s1", request_id="r1", user_id="u1"))
    try:
        res = rt.run("hi", skills=[], tool_names=["echo"])
        assert res.answer == "done"
        assert signal.getsignal(signal.SIGINT) == before
        assert not rt.interrupt.is_set()

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("prepare failed")

        with monkeypatch.context() as m:
            m.setattr(rt, "_prepare", _boom)
            with pytest.raises(RuntimeError, match="prepare failed"):
                rt.run("hi")
        assert signal.getsignal(signal.SIGINT) == before
    finally:
        rt.interrupt.restore()
        reset_reporter(tok)

def test_root_trees_limits_filters_and_keeps_children(tmp_path):
    """默认只取少量根 Trace；limit 按最新根截断；session/filter 与孤儿根处理正确。"""
    store = LocalTraceStore(tmp_path / "traces.sqlite")
    for i in range(7):
        rid = f"root{i}"
        store.create_run(
            rid, name="chain", run_type="chain",
            start_time=f"2026-12-30T11:50:{10 + i:02d}.000+00:00",
            session_id="s_a" if i % 2 == 0 else "s_b", request_id=f"req{i}",
        )
        store.create_run(
            f"child{i}", parent_run_id=rid, name=f"child{i}", run_type="llm",
            start_time=f"2026-12-30T11:50:{10 + i:02d}.100+00:00",
            session_id="s_a" if i % 2 == 0 else "s_b", request_id=f"req{i}",
        )
        store.finish_run(f"child{i}", status="success", latency_ms=1.0)
        store.finish_run(rid, status="success", latency_ms=2.0)
    # 孤儿节点（parent 不存在）也应视为根
    store.create_run("orphan", parent_run_id="gone", name="orphan", run_type="chain",
                     start_time="2026-12-30T11:51:00.000+00:00", session_id="s_c")
    store.finish_run("orphan", status="success", latency_ms=1.0)

    roots = store.root_trees()  # 默认 5 个
    assert len(roots) == 5
    assert [r["run_id"] for r in roots] == ["orphan", "root6", "root5", "root4", "root3"]
    newest = roots[1]
    assert [c["run_id"] for c in newest["children"]] == ["child6"]
    assert newest["trace_id"] == "root6" and newest["children"][0]["trace_id"] == "root6"

    two = store.root_trees(limit=2)
    assert [r["run_id"] for r in two] == ["orphan", "root6"]
    assert len(two[1]["children"]) == 1

    by_session = store.root_trees(limit=10, session_id="s_a")
    assert [r["run_id"] for r in by_session] == ["root6", "root4", "root2", "root0"]
    by_request = store.root_trees(limit=10, request_id="req3")
    assert [r["run_id"] for r in by_request] == ["root3"]
    assert len(by_request[0]["children"]) == 1

    # 按任意节点（完整 run_id）可定位到完整 Trace
    located = store.trace_by_run("child2")
    assert len(located) == 1 and located[0]["run_id"] == "root2"
    assert located[0]["children"][0]["run_id"] == "child2"
    assert store.trace_by_run("not-exists") == []


def test_trace_ui_shows_full_ids_and_small_default_limit():
    """页面默认只加载最近 5 个请求，且 trace/run/parent/session/request ID 全量展示不截断。"""
    from src.agentic.tracing import _HTML

    assert "shortId" not in _HTML
    assert '<option value="5" selected>最近 5 个请求</option>' in _HTML
    assert "trace=<a onclick=\"focusTrace('${esc(trace)}')\">${esc(trace||'-')}</a>" in _HTML
    assert "run=<a onclick=\"focusTrace('${esc(n.run_id||'')}')\">${esc(n.run_id||'-')}</a>" in _HTML
    assert "session=${esc(n.session_id||'-')} req=${esc(n.request_id||'-')}" in _HTML
    assert "parent=${esc(n.parent_run_id)}" in _HTML
    assert "slice(0," not in _HTML


def test_format_tree_uses_full_ids(tmp_path):
    store = LocalTraceStore(tmp_path / "traces.sqlite")
    store.create_run("root-full-id-1234567890", name="chain", run_type="chain")
    store.create_run("child-full-id-0987654321", parent_run_id="root-full-id-1234567890",
                     name="echo", run_type="tool")
    store.finish_run("child-full-id-0987654321", status="success", latency_ms=1.0)
    store.finish_run("root-full-id-1234567890", status="success", latency_ms=2.0)
    text = "\n".join(format_tree(store.get_run_tree("root-full-id-1234567890")))
    assert "trace=root-full-id-1234567890" in text
    assert "run=root-full-id-1234567890" in text
    assert "run=child-full-id-0987654321" in text
