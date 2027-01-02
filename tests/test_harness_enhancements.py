# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Agent Harness 增强能力单测（全部离线可运行）。

覆盖：LLM fallback 重试、token 窗口与摘要、tool 超时指数退避、
Ctrl+C 中断检测、多工具并发保序、调用后窗口再检测。
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import (
    AgentRuntime,
    ContextManager,
    InterruptController,
    ToolRegistry,
    count_messages_tokens,
    estimate_tokens,
)
from src.agentic.llm import FallbackChatModel, LLMResponse, ToolCall, create_chat_model


class ScriptedLLM:
    """按脚本返回响应或抛异常的确定性 ChatModel。"""

    def __init__(self, responses: list[Any], name: str = "scripted"):
        self.responses = list(responses)
        self.model_name = name
        self.calls = 0
        self.last_messages: list[dict[str, Any]] = []

    def bind_tools(self, tools: Any) -> "ScriptedLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.last_messages = messages
        item = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item


def _cfg(tmp_path) -> AgenticConfig:
    c = AgenticConfig.load()
    c.db_path = str(tmp_path / "harness.sqlite")
    c.log_dir = str(tmp_path / "logs")
    c.llm.fallback_retries = 1
    c.llm.retry_backoff = 0.0
    c.tool_retry_backoff = 0.0
    return c


def test_llm_fallback_on_rate_limit(tmp_path):
    cfg = _cfg(tmp_path)
    primary = ScriptedLLM([RuntimeError("429 rate limit exceeded")], name="primary")
    backup = ScriptedLLM([LLMResponse(content="backup ok")], name="backup")
    rt = AgentRuntime(
        cfg, llm=primary, backup_llms=[backup],
        interrupt=InterruptController(install_signal=False),
    )
    assert isinstance(rt.llm, FallbackChatModel)
    res = rt.run("你好")
    assert res.answer == "backup ok"
    assert primary.calls == 1 and backup.calls == 1


def test_llm_fallback_all_fail_and_config_candidates(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.llm = LLMConfig(
        base_url="https://api.example.com", api_key="k", model="primary",
        fallback_retries=2, retry_backoff=0.0,
        fallbacks=[{"model": "backup-1"}],
    )
    candidates = cfg.llm.candidates()
    assert [c.model for c in candidates] == ["primary", "backup-1"]
    assert cfg.token_window_for("primary") == 128000

    cfg.model_token_windows["backup-1"] = 8000
    assert cfg.token_window_for("backup-1") == 8000

    model = FallbackChatModel(
        [ScriptedLLM([RuntimeError("429")], "primary"),
         ScriptedLLM([RuntimeError("503")], "backup-1")],
        max_retries=2, backoff=0.0,
    )
    with pytest.raises(RuntimeError, match="All LLM candidates failed"):
        model.invoke([{"role": "user", "content": "hi"}])
    assert len(model.last_errors) == 4  # 2 轮 × 2 模型
    assert create_chat_model(cfg.llm).__class__.__name__ == "FallbackChatModel"


def test_context_preview_truncation_and_summary(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.token_window = 60
    cfg.context_tool_preview_chars = 20
    cfg.context_preview_after_turns = 0
    cfg.context_recent_turns = 2
    cfg.context_summary_trigger_turns = 3
    summarizer = ScriptedLLM([LLMResponse(content="早期对话摘要：用户询问年假与报销。")])
    cm = ContextManager(cfg, summarizer=summarizer)

    messages = [
        SystemMessage(content="system_prompt + skills + tools"),
        HumanMessage(content="q1"),
        ToolMessage(content="T" * 200, tool_call_id="c1", name="knowledge_search"),
        AIMessage(content="a1"),
        HumanMessage(content="q2"),
        AIMessage(content="a2"),
        HumanMessage(content="q3"),
        AIMessage(content="a3"),
        HumanMessage(content="q4"),
        AIMessage(content="a4"),
    ]
    assert cm.is_over_window(messages)
    assert estimate_tokens("中文测试") > 0

    # 纯预览截断（不摘要、不截断轮次）时，tool 输出被保留前 N 字符
    cfg.context_summary_enabled = False
    cfg.context_recent_turns = 10
    preview = cm.fit(messages)
    assert preview.truncated_tools >= 1
    assert "[工具输出已截断" in "\n".join(str(m.content) for m in preview.messages)

    cfg.context_recent_turns = 2
    cfg.context_summary_enabled = True
    result = cm.fit(messages)
    assert result.truncated_tools >= 1
    assert result.summarized and result.dropped_turns >= 1
    assert result.tokens <= result.budget
    contents = [str(m.content) for m in result.messages]
    assert contents[0] == "system_prompt + skills + tools"
    assert any("[历史摘要]" in c and "早期对话摘要" in c for c in contents)
    assert contents[-2:] == ["q4", "a4"]  # 最近 2 轮保留
    assert summarizer.calls == 1


def test_tool_timeout_exponential_backoff(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.tool_timeout = 0.05
    cfg.tool_retry_max = 3
    registry = ToolRegistry(cfg)
    calls = {"n": 0}

    def slow_once():
        calls["n"] += 1
        if calls["n"] < 3:
            time.sleep(0.2)
        return "ok"

    registry.register("slow_once", "前两次超时", slow_once)
    assert registry.call("slow_once", {}) == "ok"
    assert calls["n"] == 3
    row = registry.store.conn.execute(
        "SELECT retries, success FROM tool_audit WHERE tool_name='slow_once' AND success=1"
    ).fetchone() if registry.store else None
    assert row is None or row["retries"] == 2


def test_interrupt_after_llm_round(tmp_path):
    cfg = _cfg(tmp_path)
    controller = InterruptController(install_signal=False)
    llm = ScriptedLLM([LLMResponse(content="部分回答")])
    rt = AgentRuntime(cfg, llm=llm, interrupt=controller)
    controller.trigger()
    res = rt.run("请处理")
    assert res.interrupted is True
    assert res.answer == "部分回答"


def test_parallel_tools_preserve_llm_order(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.tool_parallel = True
    registry = ToolRegistry(cfg)
    spans: dict[str, tuple[float, float]] = {}

    def make_tool(name: str, delay: float):
        def _run(value: str) -> str:
            t0 = time.perf_counter()
            time.sleep(delay)
            spans[name] = (t0, time.perf_counter())
            return f"{name}:{value}"
        return _run

    registry.register("t_slow", "慢工具", make_tool("t_slow", 0.15))
    registry.register("t_fast", "快工具", make_tool("t_fast", 0.01))
    calls = [
        ToolCall(id="c1", name="t_slow", arguments={"value": "1"}),
        ToolCall(id="c2", name="t_fast", arguments={"value": "2"}),
        ToolCall(id="c3", name="t_slow", arguments={"value": "3"}),
    ]
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=calls),
        LLMResponse(content="全部完成"),
    ])
    rt = AgentRuntime(cfg, registry, llm=llm, interrupt=InterruptController(install_signal=False))
    res = rt.run("并发调用")
    tool_contents = [m["content"] for m in res.messages if m["role"] == "tool"]
    assert tool_contents == ["t_slow:1", "t_fast:2", "t_slow:3"]
    # 验证并发：快工具与慢工具执行区间重叠
    s0, s1 = spans["t_slow"]
    f0, f1 = spans["t_fast"]
    assert f0 < s1 and s0 < f1


def test_post_llm_window_triggers_summary(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.token_window = 200
    cfg.context_check_after_llm = True
    cfg.context_summary_enabled = True
    cfg.context_summary_trigger_turns = 2
    cfg.context_recent_turns = 1
    llm = ScriptedLLM([LLMResponse(content="答" * 80)])
    rt = AgentRuntime(cfg, llm=llm, interrupt=InterruptController(install_signal=False))
    history = [
        {"role": "user", "content": "历史问题一 " + "细" * 60},
        {"role": "assistant", "content": "历史回答一 " + "节" * 60},
        {"role": "user", "content": "历史问题二 " + "细" * 60},
        {"role": "assistant", "content": "历史回答二 " + "节" * 60},
    ]
    res = rt.run("当前问题", history=history)
    assert res.context_stats.get("summarized") is True
    assert res.context_stats.get("tokens", 0) <= cfg.token_window
    assert count_messages_tokens([
        SystemMessage(content="x"), HumanMessage(content="y")
    ]) > 0
