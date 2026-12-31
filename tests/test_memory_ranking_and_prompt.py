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
from src.agentic.llm import LLMResponse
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

    def bind_tools(self, tools: Any) -> "_ScriptedLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.last_messages = messages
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


def test_system_prompt_pure_and_single_user_message_contains_tagged_context(cfg):
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显工具", lambda text: f"echo:{text}")
    llm = _ScriptedLLM([LLMResponse(content="最终回答")])
    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    skill = Skill(name="leave_skill", description="请假", content="技能正文：按流程申请", keywords=["年假"])
    memories = [{"memory_id": "mem_1", "kind": "preference", "content": "用户偏好中文", "relevance": 0.9}]

    rt.run("年假怎么申请？", memories=memories, skills=[skill], tool_names=["echo"])
    msgs = llm.last_messages
    system = next(m for m in msgs if m["role"] == "system")
    assert "<user_memory>" not in system["content"]
    assert "<skills>" not in system["content"]
    assert "<tools>" not in system["content"]
    assert "相关记忆" not in system["content"]
    assert "年假怎么申请？" not in system["content"]

    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert len(user_msgs) == 1
    content = user_msgs[0]["content"]
    assert "<user_memory>\n- [preference] 用户偏好中文\n</user_memory>" in content
    assert "<skills>" in content and "技能正文：按流程申请" in content and "</skills>" in content
    assert "<tools>" in content and "echo" in content and "</tools>" in content
    assert content.rstrip().endswith("用户最新query: 年假怎么申请？")


def test_multi_user_history_places_tagged_context_right_after_system(cfg):
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显工具", lambda text: f"echo:{text}")
    llm = _ScriptedLLM([LLMResponse(content="最终回答")])
    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    history = [
        {"role": "user", "content": "上一轮问题"},
        {"role": "assistant", "content": "上一轮回答"},
    ]
    memories = [{"memory_id": "mem_1", "kind": "fact", "content": "用户偏好中文", "relevance": 0.9}]

    rt.run("年假怎么申请？", history=history, memories=memories, tool_names=["echo"])
    msgs = llm.last_messages
    system = msgs[0]
    assert system["role"] == "system"
    assert "<user_memory>" not in system["content"] and "用户偏好中文" not in system["content"]

    # 上下文 user 消息紧跟 system prompt、位于所有历史消息之前
    assert msgs[1]["role"] == "user"
    context = msgs[1]["content"]
    assert "<user_memory>" in context and "</user_memory>" in context
    assert "用户偏好中文" in context
    assert "<tools>" in context and "echo" in context
    # 历史消息保持在上下文之后
    assert msgs[2] == {"role": "user", "content": "上一轮问题"}
    assert msgs[3] == {"role": "assistant", "content": "上一轮回答"}
    assert msgs[-1] == {"role": "user", "content": "年假怎么申请？"}

    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert len(user_msgs) == 3  # 上下文 user + 历史 user + 最新 user
    assert user_msgs[-1]["content"] == "年假怎么申请？"
