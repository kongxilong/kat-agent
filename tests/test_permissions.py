# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""工具权限模式、allow/ask/deny 规则组与审批闭环单测（离线）。"""

from __future__ import annotations

import json
from typing import Any

from src.agentic.config import AgenticConfig
from src.agentic.harness import AgentRuntime, InterruptController, PermissionManager, ToolRegistry
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.permissions import ApprovalResult, PermissionConfig
from src.agentic.cli import _ApprovalBridge, _interactive_loop


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]):
        self.responses = responses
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


def _cfg(tmp_path) -> AgenticConfig:
    c = AgenticConfig.load()
    c.db_path = str(tmp_path / "perm.sqlite")
    c.log_dir = str(tmp_path / "logs")
    c.log_enabled = False
    c.tool_retry_backoff = 0.0
    return c


def test_modes_and_custom_rules_precedence():
    assert PermissionConfig.from_dict({"mode": "default"}).decide("knowledge_search") == "allow"
    assert PermissionConfig.from_dict({"mode": "default"}).decide("create_ticket") == "ask"
    assert PermissionConfig.from_dict({"mode": "auto"}).decide("create_ticket") == "allow"
    assert PermissionConfig.from_dict({"mode": "plan"}).decide("knowledge_search") == "allow"
    assert PermissionConfig.from_dict({"mode": "plan"}).decide("create_ticket") == "deny"
    assert PermissionConfig.from_dict({"mode": "ask"}).decide("knowledge_search") == "ask"
    assert PermissionConfig.from_dict({"mode": "deny"}).decide("knowledge_search") == "deny"

    # auto 模式下精确 deny 覆盖通配 allow；default 模式下精确 allow 覆盖通配 ask
    c = PermissionConfig.from_dict({"mode": "auto", "deny": ["create_ticket"]})
    assert c.decide("create_ticket") == "deny"
    assert c.decide("query_order") == "allow"
    c = PermissionConfig.from_dict({"mode": "default", "allow": ["create_ticket"]})
    assert c.decide("create_ticket") == "allow"

    # 具体度优先：create_* > *；同级 deny > ask > allow
    c = PermissionConfig.from_dict({
        "mode": "auto", "ask": ["create_*"], "deny": ["create_ticket"],
    })
    assert c.decide("create_ticket") == "deny"
    assert c.decide("create_other") == "ask"
    assert c.decide("query_order") == "allow"
    c2 = PermissionConfig.from_dict({"mode": "default", "allow": ["x"], "ask": ["x"], "deny": ["x"]})
    assert c2.decide("x") == "deny"


def test_permission_manager_approval_and_always():
    pm = PermissionManager(PermissionConfig.from_dict({"mode": "ask"}))
    assert pm.check("query_order")[0] is False  # 无审批通道时安全拒绝

    answers = iter(["y", "a", "n"])
    pm.set_approval_handler(lambda tool, args, mode: next(answers))
    assert pm.check("query_order") == (True, "user_approved")
    assert pm.check("query_order") == (True, "user_approved")
    assert "query_order" in pm._session_allow
    assert pm.check("create_ticket")[0] is False  # "n" 拒绝，且不写入 session_allow
    assert len(list(answers)) == 0


def test_harness_continues_after_approval(tmp_path):
    cfg = _cfg(tmp_path)
    calls: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: calls.append(question) or {"ok": True})

    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"})]),
        LLMResponse(content="工单已创建，还有什么可以帮您？"),
    ])
    events: list[Any] = []
    rt = AgentRuntime(
        cfg, registry=reg, llm=llm, skills=[],
        interrupt=InterruptController(install_signal=False),
    )
    rt.set_approval_handler(lambda tool, args, mode: ApprovalResult("allow"))
    res = rt.run("帮我建工单", skills=[], tool_names=["create_ticket"], progress=events.append)
    assert res.answer == "工单已创建，还有什么可以帮您？"
    assert calls == ["投诉"]
    assert llm.calls == 2  # 审批后继续原闭环，没有从头重跑
    assert {"permission_request", "permission_approval"} <= {ev.name for ev in events}


def test_harness_denied_tool_continues(tmp_path):
    cfg = _cfg(tmp_path)
    calls: list[str] = []
    reg = ToolRegistry(cfg)
    reg.register("create_ticket", "创建工单", lambda question: calls.append(question) or {"ok": True})

    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"})]),
        LLMResponse(content="抱歉，当前没有创建工单的权限。"),
    ])
    rt = AgentRuntime(
        cfg, registry=reg, llm=llm, skills=[],
        interrupt=InterruptController(install_signal=False),
    )
    rt.set_approval_handler(lambda tool, args, mode: "n")
    res = rt.run("帮我建工单", skills=[], tool_names=["create_ticket"])
    assert calls == []
    assert res.answer == "抱歉，当前没有创建工单的权限。"
    assert llm.calls == 2
    tool_msgs = [m["content"] for m in res.messages if m["role"] == "tool"]
    assert "permission_denied" in json.dumps(tool_msgs, ensure_ascii=False)


def test_cli_approval_bridge():
    inputs = iter(["y", "a", "n"])
    out: list[str] = []
    bridge = _ApprovalBridge(lambda prompt: next(inputs), out.append, {"current": None})
    assert bridge("t1", {"k": "v"}, "default").decision == "allow"
    assert bridge("t2", {}, "default").decision == "allow_always"
    assert bridge("t3", {}, "default").decision == "deny"
    assert any("工具审批" in s for s in out)


def test_cli_interactive_approval_end_to_end(tmp_path):
    """CLI 终端 -> 审批回调 -> harness 继续执行，不重跑。"""
    from types import SimpleNamespace

    cfg = _cfg(tmp_path)
    executed: list[str] = []

    class FakePipe:
        def __init__(self, c: AgenticConfig):
            self.permissions = PermissionManager(c.permissions)
            registry = ToolRegistry(c)
            registry.register(
                "create_ticket", "创建工单",
                lambda question: executed.append(question) or {"ok": True},
            )
            self.llm = ScriptedLLM([
                LLMResponse(content="", tool_calls=[
                    ToolCall(id="c1", name="create_ticket", arguments={"question": "投诉"})
                ]),
                LLMResponse(content="工单已受理"),
            ])
            self.runtime = AgentRuntime(
                c, registry=registry, llm=self.llm, skills=[],
                interrupt=InterruptController(install_signal=False),
                permissions=self.permissions,
            )

        def set_approval_handler(self, handler):
            self.permissions.set_approval_handler(handler)

        def handle(self, query, **kwargs):
            res = self.runtime.run(query, skills=[], tool_names=["create_ticket"])
            return SimpleNamespace(
                intent="qa", route_reason="cli", cache_hit="", answer=res.answer
            )

    inputs = iter(["帮我建工单", "y", "/exit"])
    out: list[str] = []
    args = SimpleNamespace(
        session_id="s1", conversation_id="s1", user_id="u1",
        permission_mode=None, _cfg_obj=cfg,
    )
    _interactive_loop(
        args, input_fn=lambda prompt: next(inputs),
        pipe_factory=FakePipe, out=out.append,
    )
    text = "\n".join(out)
    assert "[工具审批]" in text and "[已允许] create_ticket" in text
    assert "工单已受理" in text
    assert executed == ["投诉"]
