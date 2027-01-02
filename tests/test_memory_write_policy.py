# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""短期记忆写入策略测试：最终答案后单事务写完整轮次，中间环节不写 turns。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import RunResult
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.pipeline import AgenticPipeline
from src.agentic.storage import LocalStore, query_hash

SAMPLE_KB = Path(__file__).resolve().parents[1] / "example" / "agentic" / "knowledge"
SAMPLE_SKILLS = Path(__file__).resolve().parents[1] / "example" / "agentic" / "skills"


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
    cfg.db_path = str(tmp_path / "memory_policy.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.skills_dir = str(SAMPLE_SKILLS)
    cfg.llm = LLMConfig()
    cfg.rerank_enabled = False
    cfg.tool_retry_backoff = 0.0
    cfg.log_enabled = False
    return cfg


@pytest.fixture
def cfg(tmp_path):
    return _cfg(tmp_path)


@pytest.fixture
def store(cfg):
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as s:
        yield s


def test_add_exchange_writes_ordered_pair_in_one_transaction(cfg, store):
    u_id, a_id = store.add_exchange(
        "conv_ex", "年假怎么申请？", "OA 提交，提前 3 个工作日。",
        session_id="sess_ex", request_id="req_ex", intent="qa",
        rewritten_query="年假如何申请", cache_hit="", latency_ms=12.5,
        assistant_meta={"skills": ["knowledge-qa"], "tools": []},
    )
    turns = store.get_turns("conv_ex")
    assert [t["role"] for t in turns] == ["user", "assistant"]
    assert [t["id"] for t in turns] == [u_id, a_id]
    assert turns[0]["content"] == "年假怎么申请？"
    assert turns[1]["content"] == "OA 提交，提前 3 个工作日。"
    assert turns[0]["request_id"] == turns[1]["request_id"] == "req_ex"
    assert turns[0]["latency_ms"] == 12.5
    assert json.loads(turns[1]["meta_json"]) == {"skills": ["knowledge-qa"], "tools": []}

    # assistant 写入失败时，user 轮次与 conversation 一并回滚
    with pytest.raises(sqlite3.IntegrityError):
        store.add_exchange("conv_fail", "问题", None, session_id="sess_fail")  # type: ignore[arg-type]
    assert store.get_turns("conv_fail") == []
    assert store.get_conversation("conv_fail") is None


def test_pipeline_records_complete_turn_for_all_branches(cfg, store):
    cfg.agent_profile = "customer_service"  # 语义缓存分支属于客服角色
    cfg.context_recent_turns = 4
    llm = ScriptedLLM([LLMResponse(content="差旅住宿一线城市每晚不超过 500 元。")])
    pipe = AgenticPipeline(cfg, store=store, llm=llm, extra_tools=True)

    # 1) QA：harness 完成后写完整一轮
    r_qa = pipe.handle(
        "差旅报销标准是什么？", conversation_id="conv_policy", session_id="sess_policy",
        request_id="req_qa", user_id="u1", use_cache=False,
    )
    assert r_qa.intent == "qa" and "500" in r_qa.answer
    turns = store.get_turns("conv_policy")
    assert [t["role"] for t in turns] == ["user", "assistant"]
    assert [t["request_id"] for t in turns] == ["req_qa", "req_qa"]
    assert turns[0]["content"] == "差旅报销标准是什么？"

    # 2) 闲聊：也写完整一轮，而不是只留 user
    r_chat = pipe.handle(
        "你好", conversation_id="conv_policy", session_id="sess_policy",
        request_id="req_chat", user_id="u1", use_cache=False,
    )
    assert r_chat.intent == "chitchat"
    turns = store.get_turns("conv_policy")
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[-2]["request_id"] == "req_chat" == turns[-1]["request_id"]

    # 3) 缓存命中：也写完整一轮，且记录 cache_hit
    store.cache_set(query_hash("年假怎么申请？"), "年假需提前三个工作日申请。", ttl=300)
    r_cache = pipe.handle(
        "年假怎么申请？", conversation_id="conv_policy", session_id="sess_policy",
        request_id="req_cache", user_id="u1", use_cache=True,
    )
    assert r_cache.cache_hit == "exact"
    turns = store.get_turns("conv_policy")
    assert [t["role"] for t in turns][-2:] == ["user", "assistant"]
    assert turns[-2]["cache_hit"] == turns[-1]["cache_hit"] == "exact"
    assert turns[-1]["content"] == "年假需提前三个工作日申请。"

    # 4) 转人工：写完整一轮，同时写独立 handoff_tickets，不再写 handoff_queue
    r_handoff = pipe.handle(
        "我要转人工", conversation_id="conv_policy", session_id="sess_policy",
        request_id="req_handoff", user_id="u1", use_cache=False,
    )
    assert r_handoff.intent == "handoff" and "工单号" in r_handoff.answer
    turns = store.get_turns("conv_policy")
    assert [t["role"] for t in turns][-2:] == ["user", "assistant"]
    assert store.get_turns("handoff_queue") == []

    tickets = store.list_handoff_tickets(request_id="req_handoff")
    assert len(tickets) == 1
    ticket = tickets[0]
    assert ticket["ticket_id"] in r_handoff.answer
    assert ticket["question"] == "我要转人工"
    assert ticket["user_id"] == "u1"
    assert ticket["session_id"] == "sess_policy"
    assert ticket["conversation_id"] == "conv_policy"
    assert ticket["reason"] == "intent_handoff"

    # 模型主动调用 create_ticket 时以 tool_call 记录，且不影响 turns 结构
    before = len(store.get_turns("conv_policy"))
    pipe.registry.call("create_ticket", {"question": "模型判断需建单", "user_id": "u2"})
    assert len(store.get_turns("conv_policy")) == before
    tool_tickets = [t for t in store.list_handoff_tickets() if t["reason"] == "tool_call"]
    assert len(tool_tickets) == 1 and tool_tickets[0]["question"] == "模型判断需建单"


def test_harness_tool_loop_writes_only_final_exchange(cfg, store):
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="query_order", arguments={"order_id": "ORD1001"})
        ]),
        LLMResponse(content="订单 ORD1001 已发货。"),
    ])
    pipe = AgenticPipeline(cfg, store=store, llm=llm, extra_tools=True)
    resp = pipe.handle(
        "订单 ORD1001 发货了吗？", session_id="sess_tool", request_id="req_tool",
        use_cache=False,
    )
    assert "已发货" in resp.answer
    # 工具调用等中间步骤不写 turns，仅最终写入 user + assistant
    turns = store.get_turns("sess_tool")
    assert [t["role"] for t in turns] == ["user", "assistant"]
    assert turns[0]["id"] < turns[1]["id"]
    assert "query_order" in json.loads(turns[1]["meta_json"])["tools"]


def test_interrupted_answer_marks_assistant_meta(cfg, store, monkeypatch):
    pipe = AgenticPipeline(cfg, store=store, llm=ScriptedLLM([]), extra_tools=True)
    monkeypatch.setattr(
        pipe.runtime, "run",
        lambda *a, **k: RunResult(answer="部分回答", interrupted=True),
    )
    resp = pipe.handle(
        "年假怎么申请？", session_id="sess_int", request_id="req_int", use_cache=False,
    )
    assert resp.answer == "部分回答"
    assert resp.meta["interrupted"] is True
    turns = store.get_turns("sess_int")
    assert [t["role"] for t in turns] == ["user", "assistant"]
    meta = json.loads(turns[1]["meta_json"])
    assert meta["interrupted"] is True


def test_runtime_failure_writes_no_turn(cfg, store, monkeypatch):
    pipe = AgenticPipeline(cfg, store=store, llm=ScriptedLLM([]), extra_tools=True)

    def boom(*args: Any, **kwargs: Any):
        raise RuntimeError("runtime boom")

    monkeypatch.setattr(pipe.runtime, "run", boom)
    with pytest.raises(RuntimeError, match="runtime boom"):
        pipe.handle(
            "年假怎么申请？", conversation_id="conv_err", session_id="sess_err",
            request_id="req_err", use_cache=False,
        )
    assert store.get_turns("conv_err") == []
    assert store.get_conversation("conv_err") is None
