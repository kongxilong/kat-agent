# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""消息组装修复（tool_calls 配对）与完整 LLM/工具 I/O 落盘单测。"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import AgentRuntime, InterruptController, ToolRegistry
from src.agentic.harness.runtime import _to_chat_dicts
from src.agentic.io_log import IO_FILE_NAME, load_io_records
from src.agentic.llm import (
    FallbackChatModel,
    LLMResponse,
    OpenAIChatModel,
    ToolCall,
    _to_langchain_messages,
    is_retryable_error,
)


def _state_messages() -> list:
    return [
        SystemMessage(content="你是助手"),
        HumanMessage(content="请假怎么申请？"),
        AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "knowledge_search", "args": {"query": "请假"}}],
        ),
        ToolMessage(content="请提前 3 天提交申请", tool_call_id="call_1", name="knowledge_search"),
    ]


def test_to_langchain_messages_preserves_tool_calls_and_pairs():
    lc_msgs = _state_messages()
    dicts = _to_chat_dicts(lc_msgs)
    assert dicts[2]["tool_calls"][0]["id"] == "call_1"

    rebuilt = _to_langchain_messages(dicts)
    assert isinstance(rebuilt[2], AIMessage)
    assert rebuilt[2].tool_calls[0]["id"] == "call_1"
    assert rebuilt[2].tool_calls[0]["name"] == "knowledge_search"
    assert rebuilt[2].tool_calls[0]["args"] == {"query": "请假"}
    assert isinstance(rebuilt[3], ToolMessage)
    assert rebuilt[3].tool_call_id == "call_1"

    # 孤立 ToolMessage（没有对应 assistant tool_calls）应被剔除，避免 OpenAI 400
    orphan = _to_langchain_messages(dicts[:2] + [dicts[3]])
    assert not any(isinstance(m, ToolMessage) for m in orphan)


def test_openai_chat_model_sends_valid_tool_pairing(monkeypatch):
    captured: dict = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            pass

        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            captured["msgs"] = msgs
            # 模拟 OpenAI 服务端校验：每条 tool 消息必须配对前一条 assistant tool_calls
            pending: set[str] = set()
            for m in msgs:
                if isinstance(m, AIMessage) and m.tool_calls:
                    pending = {c["id"] for c in m.tool_calls}
                elif isinstance(m, ToolMessage):
                    assert m.tool_call_id in pending, "openai.BadRequestError: tool without tool_calls"
            return AIMessage(content="已根据工具结果回答")

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    cfg = LLMConfig(base_url="https://api.example.com/v1", api_key="k", model="m")
    model = OpenAIChatModel(cfg, tools=[{"name": "knowledge_search", "type": "function"}])
    resp = model.invoke(_to_chat_dicts(_state_messages()))
    assert resp.content == "已根据工具结果回答"
    assert len(captured["msgs"]) == 4


def test_non_retryable_400_aborts_immediately():
    class BadRequestError(Exception):
        pass

    class BrokenLLM:
        model_name = "broken"
        calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            raise BadRequestError(
                "Error code: 400 - {'error': {'message': \"Messages with role 'tool' must be a response "
                "to a preceding message with 'tool_calls'\", 'type': 'invalid_request_error'}}"
            )

    assert not is_retryable_error(BadRequestError("400 invalid_request_error"))
    assert is_retryable_error(RuntimeError("429 rate limit exceeded"))
    broken = BrokenLLM()
    model = FallbackChatModel([broken], max_retries=3, backoff=0.0)
    try:
        model.invoke([{"role": "user", "content": "hi"}])
        raise AssertionError("should fail")
    except RuntimeError:
        pass
    assert broken.calls == 1


def test_io_log_captures_full_llm_and_tool_payload(tmp_path, monkeypatch):
    cfg = AgenticConfig.load(tmp_path / "none.yaml")
    cfg.db_path = str(tmp_path / "io.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_per_session = True
    cfg.log_enabled = True
    cfg.log_level = "DEBUG"
    cfg.tool_retry_backoff = 0.0
    long_arg = "请假流程详情" * 120  # > 500 字，验证不截断

    class ScriptedLLM:
        model_name = "scripted"

        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    tool_calls=[ToolCall(
                        id="call_long", name="echo", arguments={"text": long_arg}
                    )]
                )
            return LLMResponse(content="最终答案")

    from src.agentic.observability import set_session_logger

    set_session_logger("sess_io_test", cfg=cfg)
    registry = ToolRegistry(cfg)

    @registry.tool(name="echo", description="回显文本")
    def echo(text: str) -> dict:
        return {"text": text, "length": len(text)}

    rt = AgentRuntime(
        cfg, registry, llm=ScriptedLLM(),
        interrupt=InterruptController(install_signal=False),
    )
    res = rt.run("请假怎么申请？", session_id="sess_io_test")
    assert res.answer == "最终答案"

    path = Path(cfg.log_dir) / "sess_io_test" / IO_FILE_NAME
    assert path.exists()
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    kinds = [r["kind"] for r in records]
    for expected in (
        "agent_input", "llm_input", "llm_output", "tool_batch_before",
        "tool_before", "tool_after", "tool_batch_after", "agent_output",
    ):
        assert expected in kinds, f"missing {expected} in {kinds}"

    llm_inputs = [r for r in records if r["kind"] == "llm_input"]
    assert any(any(m.get("role") == "system" for m in r["messages"]) for r in llm_inputs)
    assert any(r["step"] == 2 for r in llm_inputs)  # 工具结果已召回至下一轮 messages
    tool_before = next(r for r in records if r["kind"] == "tool_before")
    assert tool_before["arguments"]["text"] == long_arg
    assert len(tool_before["arguments"]["text"]) > 500
    tool_after = next(r for r in records if r["kind"] == "tool_after")
    assert tool_after["result"]["length"] == len(long_arg)
    batch = next(r for r in records if r["kind"] == "tool_batch_after")
    assert batch["results"][0]["tool_call_id"] == "call_long"
    assert all(r["session_id"] == "sess_io_test" for r in records)

    filtered = load_io_records(kind="llm_output", session_id="sess_io_test", cfg=cfg)
    assert len(filtered) == 2
    assert filtered[0]["response"]["content"] == ""
    assert filtered[1]["response"]["content"] == "最终答案"
