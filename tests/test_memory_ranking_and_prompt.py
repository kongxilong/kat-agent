# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""长期记忆相关性精排、引用计数与 Prompt 消息分层测试（全离线）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import AgentRuntime, InterruptController, Skill, ToolRegistry
from src.agentic.harness.disclosure import (
    LOAD_SKILL_TOOL,
    RECALL_MEMORY_TOOL,
    SYSTEM_REMINDER_OPEN,
)
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.memory import MemoryManager
from src.agentic.storage import LocalStore


class _FakeEmbedder:
    """按主题给出正交向量：商品 -> e0，年假 -> e1，其他 -> e2。"""

    def embed(self, texts, batch_size: int = 64):
        rows = []
        for text in texts:
            if "商品" in text:
                rows.append([1.0, 0.0, 0.0])
            elif "年假" in text:
                rows.append([0.0, 1.0, 0.0])
            else:
                rows.append([0.0, 0.0, 1.0])
        return np.asarray(rows, dtype=np.float32)


class _ScriptedLLM:
    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.calls = 0
        self.last_messages: list[dict[str, Any]] = []
        self.calls_messages: list[list[dict[str, Any]]] = []
        self.bound_tools: list[dict[str, Any]] = []

    def bind_tools(self, tools: Any) -> "_ScriptedLLM":
        self.bound_tools = list(tools or [])
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.last_messages = messages
        self.calls_messages.append(list(messages))
        item = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return item


@pytest.fixture
def cfg(tmp_path):
    c = AgenticConfig.load()
    c.db_path = str(tmp_path / "ranking.sqlite")
    c.log_dir = str(tmp_path / "logs")
    c.skills_dir = str(Path(__file__).resolve().parents[1] / "example" / "agentic" / "skills")
    c.llm = LLMConfig()
    c.rerank_enabled = False
    c.log_enabled = False
    c.tool_retry_backoff = 0.0
    return c


@pytest.fixture
def store(cfg):
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as s:
        yield s


def test_recall_reranks_filters_irrelevant_and_updates_citation(cfg, store):
    mm = MemoryManager(cfg, store, embedder=_FakeEmbedder())
    m_product = mm.remember("用户在售商品清单：循环扇、加湿器", user_id="u1")
    m_sales = mm.remember("用户咨询：近两年销售总额对比", user_id="u1")
    m_leave = mm.remember("用户咨询：公司年假能请几天", user_id="u1")

    picked = mm.recall("u1", query="目前有什么商品在卖？")
    ids = [m["memory_id"] for m in picked]
    assert ids == [m_product]
    assert picked[0]["relevance"] >= 0.7

    rows = {r["memory_id"]: r for r in store.list_memories("u1")}
    assert rows[m_product]["cited_count"] == 1
    assert rows[m_product]["last_cited_at"]
    assert rows[m_sales]["cited_count"] == 0 and rows[m_sales]["last_cited_at"] == ""
    assert rows[m_leave]["cited_count"] == 0 and rows[m_leave]["last_cited_at"] == ""

    # 再次命中同一记忆：引用次数递增，且最近引用时间刷新
    first_ts = picked[0]["last_cited_at"]
    picked2 = mm.recall("u1", query="目前有什么商品在卖？")
    assert picked2[0]["memory_id"] == m_product
    rows = {r["memory_id"]: r for r in store.list_memories("u1")}
    assert rows[m_product]["cited_count"] == 2
    assert rows[m_product]["last_cited_at"] >= first_ts


def test_recall_returns_empty_when_no_memory_relevant(cfg, store):
    mm = MemoryManager(cfg, store, embedder=_FakeEmbedder())
    mm.remember("用户咨询：公司年假能请几天", user_id="u1")
    assert mm.recall("u1", query="目前有什么商品在卖？") == []


def test_build_context_counts_only_selected_memories(cfg, store):
    mm = MemoryManager(cfg, store, embedder=_FakeEmbedder())
    m_product = mm.remember("在售商品：循环扇、加湿器", user_id="u1")
    m_other = mm.remember("用户咨询：公司年假能请几天", user_id="u1")
    ctx = mm.build_context("conv_rank", user_id="u1", current_query="目前有什么商品在卖？")
    assert [m["memory_id"] for m in ctx["memories"]] == [m_product]
    rows = {r["memory_id"]: r for r in store.list_memories("u1")}
    assert rows[m_product]["cited_count"] == 1
    assert rows[m_other]["cited_count"] == 0


def test_system_prompt_lists_skill_catalog_only_and_user_message_is_clean(cfg):
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显工具", lambda text: f"echo:{text}")
    llm = _ScriptedLLM([LLMResponse(content="最终回答")])
    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    skill = Skill(
        name="leave_skill", description="请假流程指引", content="技能正文：按流程申请", keywords=["年假"]
    )

    rt.run("年假怎么申请？", skills=[skill], tool_names=["echo"], memory_recall=lambda q, k: [])
    msgs = llm.last_messages
    system = next(m for m in msgs if m["role"] == "system")
    # Claude 渐进式披露 Level 1：System 只放技能目录（name + description）与记忆工具提示
    assert "# 可用技能" in system["content"]
    assert "- leave_skill: 请假流程指引" in system["content"]
    assert "# 长期记忆" in system["content"]
    # 技能正文、标签块、唤醒的记忆都不进 System Prompt
    assert "技能正文：按流程申请" not in system["content"]
    assert "<skills>" not in system["content"]
    assert "<user_memory>" not in system["content"]
    assert "相关记忆" not in system["content"]
    assert "年假怎么申请？" not in system["content"]

    # 不再伪造上下文 user 消息：最新 user 就是干净的 query
    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert len(user_msgs) == 1
    assert user_msgs[0]["content"] == "年假怎么申请？"
    assert SYSTEM_REMINDER_OPEN not in user_msgs[0]["content"]

    # 工具协议里暴露 load_skill / recall_memory
    bound_names = [t["name"] for t in llm.bound_tools]
    assert LOAD_SKILL_TOOL in bound_names and RECALL_MEMORY_TOOL in bound_names


def test_explicit_memories_injected_as_system_reminder_in_latest_user(cfg):
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显工具", lambda text: f"echo:{text}")
    llm = _ScriptedLLM([LLMResponse(content="最终回答")])
    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    skill = Skill(name="leave_skill", description="请假", content="技能正文：按流程申请", keywords=["年假"])
    memories = [{"memory_id": "mem_1", "kind": "preference", "content": "用户偏好中文", "relevance": 0.9}]

    rt.run("年假怎么申请？", memories=memories, skills=[skill], tool_names=["echo"])
    msgs = llm.last_messages
    system = msgs[0]
    assert system["role"] == "system"
    assert "<user_memory>" not in system["content"]
    assert "用户偏好中文" not in system["content"]

    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert len(user_msgs) == 1
    content = user_msgs[0]["content"]
    assert content.startswith(SYSTEM_REMINDER_OPEN)
    assert "<user_memory>\n- [preference] 用户偏好中文\n</user_memory>" in content
    assert content.rstrip().endswith("</system-reminder>\n\n用户最新query: 年假怎么申请？")
    # 技能正文不再预先内联，等模型调用 load_skill 才加载
    assert "技能正文：按流程申请" not in content
    assert "<tools>" not in content


def test_history_stays_contiguous_and_context_comes_from_tools_only(cfg):
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显工具", lambda text: f"echo:{text}")
    llm = _ScriptedLLM([LLMResponse(content="最终回答")])
    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    history = [
        {"role": "user", "content": "上一轮问题"},
        {"role": "assistant", "content": "上一轮回答"},
    ]

    rt.run("年假怎么申请？", history=history, tool_names=["echo"], skills=[], memory_recall=None)
    msgs = llm.last_messages
    # system -> 历史 user -> 历史 assistant -> 最新 user，保持真实交替
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1] == {"role": "user", "content": "上一轮问题"}
    assert msgs[2] == {"role": "assistant", "content": "上一轮回答"}
    assert msgs[3] == {"role": "user", "content": "年假怎么申请？"}


def test_load_skill_injects_full_body_as_system_reminder(cfg):
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显工具", lambda text: f"echo:{text}")
    llm = _ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name=LOAD_SKILL_TOOL, arguments={"name": "leave_skill"})
        ]),
        LLMResponse(content="按流程申请即可。"),
    ])
    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    skill = Skill(
        name="leave_skill", description="请假流程指引", content="技能正文：按流程申请", keywords=["年假"]
    )

    res = rt.run("年假怎么申请？", skills=[skill], tool_names=["echo"])
    assert res.answer == "按流程申请即可。"
    assert res.selected_skills == ["leave_skill"]

    # 首次调用：没有预注入技能正文
    first = llm.calls_messages[0]
    assert [m["role"] for m in first] == ["system", "user"]
    assert "技能正文：按流程申请" not in "".join(str(m["content"]) for m in first)

    # 第二次调用：assistant(tool_calls) -> tool(仅确认) -> user(system-reminder 技能全文)
    second = llm.calls_messages[1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "user"]
    tool_msg = second[3]
    assert tool_msg["name"] == LOAD_SKILL_TOOL
    assert "技能正文：按流程申请" not in tool_msg["content"]  # 正文不重复放 tool result
    reminder = second[4]["content"]
    assert reminder.startswith(SYSTEM_REMINDER_OPEN)
    assert "<skills>" in reminder and "</skills>" in reminder
    assert "### leave_skill" in reminder
    assert "技能正文：按流程申请" in reminder
    assert reminder.rstrip().endswith("</system-reminder>")


def test_recall_memory_injects_only_on_demand_memory_as_system_reminder(cfg):
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显工具", lambda text: f"echo:{text}")
    llm = _ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name=RECALL_MEMORY_TOOL, arguments={"query": "用户偏好"})
        ]),
        LLMResponse(content="好的，我用中文回答。"),
    ])
    recall_calls: list[tuple[str, int]] = []

    def _recall(query: str, top_k: int) -> list[dict[str, Any]]:
        recall_calls.append((query, top_k))
        return [{
            "memory_id": "mem_1", "kind": "preference",
            "content": "用户偏好中文回答", "relevance": 0.9,
        }]

    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    res = rt.run(
        "按我的偏好回答", skills=[], tool_names=["echo"], memory_recall=_recall,
    )
    assert recall_calls == [("用户偏好", cfg.top_k_memories)]
    assert res.answer == "好的，我用中文回答。"
    assert res.used_memories == ["mem_1"]

    second = llm.calls_messages[1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "user"]
    tool_msg = second[3]
    assert tool_msg["name"] == RECALL_MEMORY_TOOL
    assert "用户偏好中文回答" not in tool_msg["content"]
    reminder = second[4]["content"]
    assert reminder.startswith(SYSTEM_REMINDER_OPEN)
    assert "<user_memory>\n- [preference] 用户偏好中文回答\n</user_memory>" in reminder


def test_context_split_keeps_system_reminder_inside_same_turn():
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from src.agentic.harness.context import _split_turns

    msgs = [
        SystemMessage(content="sys"),
        HumanMessage(content="问题"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": LOAD_SKILL_TOOL, "args": {"name": "x"}}]),
        ToolMessage(content="ok", tool_call_id="c1", name=LOAD_SKILL_TOOL),
        HumanMessage(content="<system-reminder>\n<skills>body</skills>\n</system-reminder>"),
        AIMessage(content="答案"),
    ]
    prefix, turns = _split_turns(msgs)
    assert len(prefix) == 1
    assert len(turns) == 1  # system-reminder 属于当前 ReAct 轮次，不另起一轮
    assert [type(m).__name__ for m in turns[0]] == [
        "HumanMessage", "AIMessage", "ToolMessage", "HumanMessage", "AIMessage",
    ]
