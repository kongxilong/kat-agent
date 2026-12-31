# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""LLM token 级流式输出单测（全部离线可运行）。"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from langchain_core.messages import AIMessageChunk

from src.agentic import cli as agentic_cli
from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import AgentRuntime, InterruptController, ToolRegistry
from src.agentic.io_log import load_io_records
from src.agentic.llm import (
    FallbackChatModel,
    LLMResponse,
    LLMStreamChunk,
    MockChatModel,
    OpenAIChatModel,
    ToolCall,
)
from src.agentic.observability import (
    EventLogger,
    EventReporter,
    reset_reporter,
    set_reporter,
)


def _cfg(tmp_path) -> AgenticConfig:
    cfg = AgenticConfig.load(tmp_path / "none.yaml")
    cfg.db_path = str(tmp_path / "stream.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.llm = LLMConfig()
    cfg.stream = True
    cfg.spinner = False
    cfg.tool_retry_backoff = 0.0
    return cfg


class _FakeOpenAI:
    """模拟 ChatOpenAI.stream：内容增量 + tool_call_chunks + 末片 usage。"""

    chunks: list[Any] = []
    error: Exception | None = None

    def __init__(self, **kwargs: Any):
        pass

    def bind_tools(self, tools: Any) -> "_FakeOpenAI":
        return self

    def stream(self, messages: list[Any]) -> Iterator[Any]:
        if self.error is not None:
            raise self.error
        yield from self.chunks


class _StreamLLM:
    """可脚本化的流式模型桩。"""

    def __init__(self, chunks_per_call: list[list[LLMStreamChunk]], name: str = "stream"):
        self.chunks_per_call = list(chunks_per_call)
        self.model_name = name
        self.calls = 0

    def bind_tools(self, tools: Any) -> "_StreamLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:  # pragma: no cover - 不应走 invoke
        raise AssertionError("streaming model should not fall back to invoke")

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[LLMStreamChunk]:
        idx = min(self.calls, len(self.chunks_per_call) - 1)
        self.calls += 1
        yield from self.chunks_per_call[idx]


class _InvokeOnlyLLM:
    def __init__(self, response: LLMResponse, name: str = "invoke-only"):
        self.response = response
        self.model_name = name
        self.calls = 0

    def bind_tools(self, tools: Any) -> "_InvokeOnlyLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.calls += 1
        return self.response


def test_openai_model_stream_emits_deltas_tool_calls_and_usage(tmp_path, monkeypatch) -> None:
    chunks = [
        AIMessageChunk(content="年假"),
        AIMessageChunk(
            content="需提前",
            tool_call_chunks=[
                {"name": "knowledge_search", "args": '{"query":', "id": "call_1", "index": 0}
            ],
        ),
        AIMessageChunk(
            content="申请",
            tool_call_chunks=[{"name": None, "args": '"年假"}', "id": None, "index": 0}],
            usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
        ),
    ]
    _FakeOpenAI.chunks = chunks
    _FakeOpenAI.error = None
    monkeypatch.setattr("langchain_openai.ChatOpenAI", _FakeOpenAI)

    cfg = _cfg(tmp_path)
    cfg.log_enabled = True
    reporter = EventReporter(
        session_id="sess_stream_io",
        event_logger=EventLogger(cfg, session_id="sess_stream_io", enabled=True),
    )
    token = set_reporter(reporter)
    try:
        model = OpenAIChatModel(cfg.llm)
        out = list(model.stream([{"role": "user", "content": "年假怎么申请？"}]))
        assert [c.text for c in out if c.text] == ["年假", "需提前", "申请"]
        final = out[-1].response
        assert final is not None
        assert final.content == "年假需提前申请"
        assert len(final.tool_calls) == 1
        tc = final.tool_calls[0]
        assert (tc.id, tc.name, tc.arguments) == ("call_1", "knowledge_search", {"query": "年假"})
        assert final.usage["source"] == "api"
        assert final.usage["input_tokens"] == 12 and final.usage["output_tokens"] == 8

        records = load_io_records(session_id="sess_stream_io", cfg=cfg, limit=20)
        kinds = [r["kind"] for r in records]
        assert kinds.count("llm_input") == 1 and kinds.count("llm_output") == 1
        llm_out = next(r for r in records if r["kind"] == "llm_output")
        assert llm_out["stream"] is True
        assert llm_out["response"]["content"] == "年假需提前申请"
        assert llm_out["first_token_ms"] is not None
    finally:
        reset_reporter(token)


def test_openai_model_stream_error_records_error(tmp_path, monkeypatch) -> None:
    _FakeOpenAI.chunks = []
    _FakeOpenAI.error = RuntimeError("stream boom")
    monkeypatch.setattr("langchain_openai.ChatOpenAI", _FakeOpenAI)
    cfg = _cfg(tmp_path)
    cfg.log_enabled = True
    reporter = EventReporter(
        session_id="sess_stream_err",
        event_logger=EventLogger(cfg, session_id="sess_stream_err", enabled=True),
    )
    token = set_reporter(reporter)
    try:
        model = OpenAIChatModel(cfg.llm)
        with pytest.raises(RuntimeError, match="stream boom"):
            list(model.stream([{"role": "user", "content": "hi"}]))
        kinds = [r["kind"] for r in load_io_records(session_id="sess_stream_err", cfg=cfg, limit=20)]
        assert "llm_input" in kinds and "llm_error" in kinds
    finally:
        reset_reporter(token)


def test_mock_model_stream_yields_content_and_final() -> None:
    model = MockChatModel(LLMConfig())
    out = list(model.stream([{"role": "user", "content": "你好"}]))
    assert out[:-1] and "".join(c.text for c in out) == out[-1].response.content


def test_fallback_stream_switches_model_before_first_token() -> None:
    primary = _StreamLLM([[]], name="primary")

    def _boom(messages: list[dict[str, Any]]) -> Iterator[LLMStreamChunk]:
        raise RuntimeError("429 rate limit")
        yield LLMStreamChunk()  # pragma: no cover

    primary.stream = _boom  # type: ignore[method-assign]
    backup = _StreamLLM(
        [[LLMStreamChunk(text="备用"), LLMStreamChunk(text="回答"), LLMStreamChunk(response=LLMResponse(content="备用回答"))]],
        name="backup",
    )
    model = FallbackChatModel([primary, backup], max_retries=2, backoff=0.0)
    out = list(model.stream([{"role": "user", "content": "hi"}]))
    assert "".join(c.text for c in out) == "备用回答"
    assert out[-1].response.content == "备用回答"
    assert len(model.last_errors) == 1
    assert backup.calls == 1


def test_fallback_stream_does_not_retry_after_partial_output() -> None:
    def _partial_stream(messages: list[dict[str, Any]]) -> Iterator[LLMStreamChunk]:
        yield LLMStreamChunk(text="部分")
        raise RuntimeError("connection reset")
        yield LLMStreamChunk()  # pragma: no cover

    primary = _StreamLLM([[]], name="primary")
    primary.stream = _partial_stream  # type: ignore[method-assign]
    backup = _StreamLLM(
        [[LLMStreamChunk(text="不应出现"), LLMStreamChunk(response=LLMResponse(content="不应出现"))]],
        name="backup",
    )
    model = FallbackChatModel([primary, backup], max_retries=2, backoff=0.0)
    got: list[str] = []
    with pytest.raises(RuntimeError, match="connection reset"):
        for chunk in model.stream([{"role": "user", "content": "hi"}]):
            if chunk.text:
                got.append(chunk.text)
    assert got == ["部分"]
    assert backup.calls == 0


def test_fallback_stream_falls_back_to_invoke_for_non_stream_model() -> None:
    model = FallbackChatModel([_InvokeOnlyLLM(LLMResponse(content="同步回答"))], max_retries=1)
    out = list(model.stream([{"role": "user", "content": "hi"}]))
    assert "".join(c.text for c in out) == "同步回答"
    assert out[-1].response.content == "同步回答"


def test_runtime_streams_tokens_and_records_ttft(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    llm = _StreamLLM(
        [[
            LLMStreamChunk(text="年假"),
            LLMStreamChunk(text="需提前 3 天"),
            LLMStreamChunk(response=LLMResponse(content="年假需提前 3 天")),
        ]]
    )
    rt = AgentRuntime(cfg, llm=llm, interrupt=InterruptController(install_signal=False))
    tokens: list[str] = []
    reporter = EventReporter(event_logger=None)
    res = rt.run("年假怎么申请？", reporter=reporter, on_token=tokens.append)
    assert tokens == ["年假", "需提前 3 天"]
    assert res.answer == "年假需提前 3 天"
    assert res.first_token_ms > 0
    assert res.traces[0].first_token_ms is not None
    assert any(e.name == "llm_first_token" for e in reporter.events)


def test_runtime_stream_tool_call_round_then_answer(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    registry = ToolRegistry(cfg)
    registry.register("echo", "回显输入", lambda text: f"echo:{text}")
    llm = _StreamLLM([
        [LLMStreamChunk(response=LLMResponse(
            content="",
            tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "hi"})],
        ))],
        [LLMStreamChunk(text="工具结果："), LLMStreamChunk(text="echo:hi"),
         LLMStreamChunk(response=LLMResponse(content="工具结果：echo:hi"))],
    ])
    rt = AgentRuntime(cfg, registry=registry, llm=llm,
                      interrupt=InterruptController(install_signal=False))
    tokens: list[str] = []
    res = rt.run("请回显", on_token=tokens.append)
    assert res.answer == "工具结果：echo:hi"
    assert tokens == ["工具结果：", "echo:hi"]
    assert llm.calls == 2


def test_runtime_without_stream_method_still_works_with_on_token(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    llm = _InvokeOnlyLLM(LLMResponse(content="普通回答"))
    rt = AgentRuntime(cfg, llm=llm, interrupt=InterruptController(install_signal=False))
    tokens: list[str] = []
    res = rt.run("你好", on_token=tokens.append)
    assert res.answer == "普通回答"
    assert tokens == []
    assert llm.calls == 1


def test_runtime_interrupt_mid_stream_keeps_partial_output(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    controller = InterruptController(install_signal=False)

    class _InterruptingLLM(_StreamLLM):
        def stream(self, messages: list[dict[str, Any]]) -> Iterator[LLMStreamChunk]:
            yield LLMStreamChunk(text="前半")
            controller.trigger()
            yield LLMStreamChunk(text="后半")
            yield LLMStreamChunk(response=LLMResponse(content="前半后半"))  # pragma: no cover

    rt = AgentRuntime(cfg, llm=_InterruptingLLM([[]]), interrupt=controller)
    tokens: list[str] = []
    res = rt.run("请处理", on_token=tokens.append)
    assert tokens == ["前半"]
    assert res.interrupted is True
    assert res.answer == "前半"


class _StreamPipe:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def handle(self, query: str, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        on_token = kwargs.get("on_token")
        if on_token is not None:
            on_token("答")
            on_token("案")
        return SimpleNamespace(intent="faq", route_reason="rule", cache_hit="", answer="答案")


def test_handle_query_streams_and_prints_metadata_footer(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    pipe = _StreamPipe()
    streamed: list[str] = []
    said: list[str] = []
    agentic_cli._handle_query(
        cfg, pipe, "年假怎么申请？", session_id="s1", conversation_id="s1", user_id="u1",
        say=said.append, stream_out=streamed.append,
    )
    assert streamed == ["答", "案", "\n"]
    assert len(said) == 1 and "request=req_" in said[0] and "答案" not in said[0]
    assert "on_token" in pipe.calls[0]

    # 关闭流式后不传 on_token，按原格式一次性输出完整答案
    cfg.stream = False
    pipe2 = _StreamPipe()
    streamed2: list[str] = []
    said2: list[str] = []
    agentic_cli._handle_query(
        cfg, pipe2, "年假怎么申请？", session_id="s1", conversation_id="s1", user_id="u1",
        say=said2.append, stream_out=streamed2.append,
    )
    assert streamed2 == []
    assert "on_token" not in pipe2.calls[0]
    assert "答案" in said2[0]


def test_stream_config_env_and_cli_flag(tmp_path, monkeypatch) -> None:
    conf = tmp_path / "conf.yaml"
    conf.write_text("AGENTIC:\n  stream: false\n", encoding="utf-8")
    cfg = AgenticConfig.load(conf)
    assert cfg.stream is False

    monkeypatch.setenv("KAT_AGENTIC_STREAM", "1")
    assert AgenticConfig.load(conf).stream is True

    parser = agentic_cli._build_parser()
    args = parser.parse_args(["--no-stream"])
    assert args.no_stream is True
    monkeypatch.setenv("KAT_AGENTIC_STREAM", "1")
    base = AgenticConfig.load(conf)
    assert base.stream is True
    cfg2 = agentic_cli._cfg(argparse.Namespace(conf=str(conf), no_stream=True))
    assert cfg2.stream is False
