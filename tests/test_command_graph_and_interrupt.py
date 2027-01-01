# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Command 路由、interrupt 审批（含批量授权）与时光旅行单测（离线）。"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.agentic.config import AgenticConfig
from src.agentic.harness import AgentRuntime, InterruptController, ToolRegistry
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.permissions import ApprovalResult


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.calls = 0
        self.model_name = "scripted"
        self.last_messages: list[dict[str, Any]] = []

    def bind_tools(self, tools: Any) -> "ScriptedLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.last_messages = messages
        item = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return item


def _cfg(tmp_path, *, mode: str = "default", enabled: bool = True) -> AgenticConfig:
    c = AgenticConfig.load()
    c.db_path = str(tmp_path / "cmd.sqlite")
    c.log_dir = str(tmp_path / "logs")
    c.log_enabled = False
    c.tool_retry_backoff = 0.0
    c.permissions.enabled = enabled
    c.permissions.mode = mode
    return c


def _runtime(cfg: AgenticConfig, reg: ToolRegistry, llm: Any) -> AgentRuntime:
    return AgentRuntime(
        cfg, registry=reg, llm=llm, skills=[],
        interrupt=InterruptController(install_signal=False),
    )


def test_graph_uses_command_routing_without_conditional_edges(tmp_path):
    cfg = _cfg(tmp_path)
    reg = ToolRegistry(cfg)
    reg.register("query_order", "查询订单", lambda order_id: {"order_id": order_id, "status": "已发货"})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="query_order", arguments={"order_id": "A1"})]),
        LLMResponse(content="订单已发货"),
    ])
    rt = _runtime(cfg, reg, llm)
    graph = rt.build_graph(reg.list_schemas(["query_order"]), ["query_order"], cfg.max_steps)
    builder = getattr(graph, "builder", None)
    assert builder is not None
    # 不再使用写死的 conditional edges
    assert not getattr(builder, "branches", {})
    res = rt.run("查订单 A1", tool_names=["query_order"], thread_id="cmd-1")
    assert res.answer == "订单已发货"
    assert res.thread_id == "cmd-1"
    assert res.checkpoint_id
    assert llm.calls == 2


def test_approval_interrupts_graph_and_resumes_from_checkpoint(tmp_path):
    cfg = _cfg(tmp_path, mode="default")
    executed: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register(
        "create_ticket", "创建工单",
        lambda question: executed.append(question) or {"ticket_id": "T-1"},
    )
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"}),
        ]),
        LLMResponse(content="工单已创建"),
    ])
    rt = _runtime(cfg, reg, llm)

    paused = rt.run(
        "帮我建工单", tool_names=["create_ticket"], thread_id="approve-1", auto_resume=False
    )
    assert paused.awaiting_approval is True
    assert len(paused.pending_approval) == 1
    req = paused.pending_approval[0]
    assert req["name"] == "create_ticket" and req["arguments"] == {"question": "投诉"}
    assert paused.thread_id == "approve-1" and paused.checkpoint_id
    assert executed == [] and llm.calls == 1  # 图停在 call_tools 之前，未执行工具

    done = rt.resume("approve-1", approvals={req["tool_call_id"]: "allow"})
    assert done.awaiting_approval is False
    assert done.answer == "工单已创建"
    assert executed == ["投诉"]
    assert llm.calls == 2
    assert done.thread_id == "approve-1"
    assert not done.traces[0].tool_results or done.traces[0].tool_results[0]["ok"] is True


def test_resume_deny_marks_permission_denied_and_continues(tmp_path):
    cfg = _cfg(tmp_path, mode="ask")
    executed: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: executed.append(question) or {"ok": True})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"}),
        ]),
        LLMResponse(content="抱歉，当前没有权限"),
    ])
    rt = _runtime(cfg, reg, llm)
    paused = rt.run("帮我建工单", tool_names=["create_ticket"], thread_id="deny-1", auto_resume=False)
    assert paused.awaiting_approval
    req = paused.pending_approval[0]
    done = rt.resume("deny-1", approvals={req["tool_call_id"]: "deny"})
    assert executed == []
    assert done.answer == "抱歉，当前没有权限"
    assert llm.calls == 2
    tool_msgs = [m["content"] for m in done.messages if m["role"] == "tool"]
    assert tool_msgs and "permission_denied" in json.dumps(tool_msgs, ensure_ascii=False)
    assert done.traces[0].tool_results[0]["ok"] is False


def test_allow_always_persists_for_session_without_new_interrupt(tmp_path):
    cfg = _cfg(tmp_path, mode="ask")
    executed: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: executed.append(question) or {"ok": True})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="create_ticket", arguments={"question": "第一次"}),
        ]),
        LLMResponse(content="第一次完成"),
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c2", name="create_ticket", arguments={"question": "第二次"}),
        ]),
        LLMResponse(content="第二次完成"),
    ])
    rt = _runtime(cfg, reg, llm)
    paused = rt.run("建工单1", tool_names=["create_ticket"], thread_id="always-1", auto_resume=False)
    req = paused.pending_approval[0]
    rt.resume("always-1", approvals={req["tool_call_id"]: "allow_always"})
    assert executed == ["第一次"]

    # 会话内始终允许生效：第二个线程不再 interrupt，直接执行
    res2 = rt.run("建工单2", tool_names=["create_ticket"], thread_id="always-2", auto_resume=False)
    assert res2.awaiting_approval is False
    assert res2.answer == "第二次完成"
    assert executed == ["第一次", "第二次"]


def test_batch_tools_share_single_interrupt_and_per_tool_decisions(tmp_path):
    cfg = _cfg(tmp_path, mode="ask")
    executed: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: executed.append("ticket") or {"ticket_id": "T"})
    reg.register("notify", "发送通知", lambda text: executed.append("notify") or {"ok": True})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"}),
            ToolCall(id="c2", name="notify", arguments={"text": "已受理"}),
        ]),
        LLMResponse(content="已建单并通知"),
    ])
    rt = _runtime(cfg, reg, llm)
    paused = rt.run(
        "建单并通知我", tool_names=["create_ticket", "notify"],
        thread_id="batch-1", auto_resume=False,
    )
    # 两个工具合并为一次 interrupt
    assert paused.awaiting_approval
    assert [r["name"] for r in paused.pending_approval] == ["create_ticket", "notify"]
    assert len(paused.pending_approval) == 2
    history = rt.history("batch-1")
    assert sum(1 for h in history if h["awaiting_approval"]) == 1
    assert executed == []

    approvals = {
        paused.pending_approval[0]["tool_call_id"]: "allow",
        paused.pending_approval[1]["tool_call_id"]: "deny",
    }
    done = rt.resume("batch-1", approvals=approvals)
    assert executed == ["ticket"]
    assert done.answer == "已建单并通知"
    results = done.traces[0].tool_results
    assert [r["name"] for r in results] == ["create_ticket", "notify"]
    assert [r["ok"] for r in results] == [True, False]


def test_batch_approval_uses_unified_handler_prompt_once(tmp_path):
    cfg = _cfg(tmp_path, mode="ask")
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: {"ok": True})
    reg.register("notify", "发送通知", lambda text: {"ok": True})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"}),
            ToolCall(id="c2", name="notify", arguments={"text": "已受理"}),
        ]),
        LLMResponse(content="全部完成"),
    ])
    rt = _runtime(cfg, reg, llm)

    class BatchHandler:
        def __init__(self) -> None:
            self.batch_calls = 0
            self.single_calls = 0
            self.last_requests: list[dict[str, Any]] = []

        def __call__(self, tool_name, arguments, mode):
            self.single_calls += 1
            return "deny"

        def approve_batch(self, requests, mode):
            self.batch_calls += 1
            self.last_requests = list(requests)
            return {
                str(r["tool_call_id"]): ApprovalResult("allow")
                for r in requests
            }

    handler = BatchHandler()
    rt.set_approval_handler(handler)
    events: list[Any] = []
    res = rt.run(
        "建单并通知", tool_names=["create_ticket", "notify"],
        thread_id="batch-2", progress=events.append,
    )
    assert res.answer == "全部完成"
    assert handler.batch_calls == 1
    assert handler.single_calls == 0
    assert [r["name"] for r in handler.last_requests] == ["create_ticket", "notify"]
    names = [ev.name for ev in events]
    assert "permission_request" in names and "approval_resume" in names
    assert names.count("permission_request") == 1


def test_approval_request_event_not_duplicated_after_resume(tmp_path):
    cfg = _cfg(tmp_path, mode="ask")
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: {"ok": True})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"}),
        ]),
        LLMResponse(content="完成"),
    ])
    rt = _runtime(cfg, reg, llm)
    events: list[Any] = []
    paused = rt.run(
        "建工单", tool_names=["create_ticket"], thread_id="evt-1",
        progress=events.append, auto_resume=False,
    )
    assert [e.name for e in events].count("permission_request") == 1
    rt.resume("evt-1", approvals={paused.pending_approval[0]["tool_call_id"]: "allow"})
    names = [e.name for e in events]
    # 恢复后节点重跑不会重复发 permission_request
    assert names.count("permission_request") == 1
    assert names.count("permission_approval") == 1


def test_time_travel_history_replay_and_fork(tmp_path):
    cfg = _cfg(tmp_path, mode="auto")
    executed: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register("query_order", "查询订单", lambda order_id: executed.append(order_id) or {"status": "已发货"})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="query_order", arguments={"order_id": "A1"}),
        ]),
        LLMResponse(content="原始回答"),
        LLMResponse(content="重放回答"),
        LLMResponse(content="分叉回答"),
    ])
    rt = _runtime(cfg, reg, llm)
    first = rt.run("查订单 A1", tool_names=["query_order"], thread_id="tt-1")
    assert first.answer == "原始回答"
    assert executed == ["A1"]
    assert llm.calls == 2

    history = rt.history("tt-1")
    assert len(history) >= 3
    assert all(h["checkpoint_id"] for h in history)
    # 找到「工具批执行完、下一步应重新调用模型」的检查点
    cp_after_tools = next(h for h in history if h["next"] == ["call_model"])
    assert cp_after_tools["checkpoint_id"]

    # 1) 从历史检查点重放：只重跑后续节点（call_model），不重复执行已完成的工具
    replay = rt.time_travel("tt-1", cp_after_tools["checkpoint_id"])
    assert replay.answer == "重放回答"
    assert executed == ["A1"]
    assert llm.calls == 3

    # 2) 带状态更新分叉：基于该检查点追加一条新 user 消息，在新线程重跑，原线程保留
    fork = rt.time_travel(
        "tt-1",
        cp_after_tools["checkpoint_id"],
        update={"messages": [{"role": "user", "content": "顺便看下 A2"}]},
    )
    assert fork.thread_id != "tt-1" and fork.thread_id.startswith("tt-1:fork:")
    assert fork.answer == "分叉回答"
    assert llm.last_messages[-1]["content"] == "顺便看下 A2"
    assert any("A1" in str(m.get("content", "")) for m in fork.messages)
    # 原线程最新仍是重放结果（分叉不污染原线程最新结果）
    assert rt.history("tt-1")[0]["answer"] != "分叉回答"


def test_cli_bridge_batch_approval_prompts_once_for_multiple_tools():
    from src.agentic.cli import _ApprovalBridge

    prompts: list[str] = []
    out: list[Any] = []
    bridge = _ApprovalBridge(lambda p: prompts.append(p) or "y", out.append, {"current": None})
    reqs = [
        {"tool_call_id": "c1", "name": "t1", "arguments": {"a": 1}},
        {"tool_call_id": "c2", "name": "t2", "arguments": {"b": 2}},
    ]
    res = bridge.approve_batch(reqs, "default")
    assert res["c1"].decision == "allow" and res["c2"].decision == "allow"
    assert len(prompts) == 1  # 多个工具合并为一次统一授权
    assert any("共 2 个工具" in str(s) for s in out)

    # 逐个确认：每个工具单独询问
    answers = iter(["s", "y", "n"])
    prompts2: list[str] = []
    bridge2 = _ApprovalBridge(
        lambda p: prompts2.append(p) or next(answers), lambda s: None, {"current": None}
    )
    res2 = bridge2.approve_batch(reqs, "default")
    assert res2["c1"].decision == "allow"
    assert res2["c2"].decision == "deny"
    assert len(prompts2) == 3


def test_time_travel_resume_from_interrupt_checkpoint(tmp_path):
    cfg = _cfg(tmp_path, mode="ask")
    executed: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: executed.append(question) or {"ok": True})
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"}),
        ]),
        LLMResponse(content="审批后完成"),
    ])
    rt = _runtime(cfg, reg, llm)
    paused = rt.run("建工单", tool_names=["create_ticket"], thread_id="tt-approve", auto_resume=False)
    assert paused.awaiting_approval
    req = paused.pending_approval[0]
    cp_id = paused.checkpoint_id

    # 指定 interrupt 检查点 + resume 值：现场恢复（审批通过）
    done = rt.time_travel(
        "tt-approve", cp_id, resume={req["tool_call_id"]: ApprovalResult("allow")}
    )
    assert done.awaiting_approval is False
    assert done.answer == "审批后完成"
    assert executed == ["投诉"]


def test_resume_and_travel_errors_are_clear(tmp_path):
    cfg = _cfg(tmp_path, mode="auto")
    reg = ToolRegistry(cfg)
    reg.register("query_order", "查询订单", lambda order_id: {"ok": True})
    llm = ScriptedLLM([LLMResponse(content="完成")])
    rt = _runtime(cfg, reg, llm)
    res = rt.run("你好", tool_names=["query_order"], thread_id="done-1")
    assert res.answer == "完成"
    with pytest.raises(ValueError, match="没有等待中的 interrupt"):
        rt.resume("done-1", approvals={"c1": "allow"})
    with pytest.raises(KeyError):
        rt.resume("missing-thread", approvals={"c1": "allow"})
    with pytest.raises(KeyError):
        rt.time_travel("missing-thread")
