# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat Agentic RAG 平台核心单元测试（全部离线可运行）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.agentic.config import AgenticConfig
from src.agentic.harness import AgentRuntime, Skill, ToolRegistry, load_skills, select_top_k
from src.agentic.knowledge import (
    CRAGReflector,
    HybridRetriever,
    KnowledgeIngestor,
    register_knowledge_tools,
)
from src.agentic.memory import MemoryManager, decay_memory, retrievability, review_memory
from src.agentic.pipeline import AgenticPipeline
from src.agentic.router import IntentRouter, QueryRewriter, SemanticCache
from src.agentic.storage import LocalStore, TABLE_DOCS

SAMPLE_KB = Path(__file__).resolve().parents[1] / "example" / "agentic" / "knowledge"
SAMPLE_SKILLS = Path(__file__).resolve().parents[1] / "example" / "agentic" / "skills"


@pytest.fixture
def cfg(tmp_path):
    c = AgenticConfig.load()
    c.db_path = str(tmp_path / "test_agentic.sqlite")
    c.log_dir = str(tmp_path / "logs")
    c.skills_dir = str(SAMPLE_SKILLS)
    return c


@pytest.fixture
def store(cfg):
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as s:
        yield s


def test_storage_tables_and_cache(cfg, store):
    assert set(TABLE_DOCS.keys()) >= {"cache_kv", "conversations", "documents", "memories"}
    store.cache_set("abc", "123", ttl=60)
    assert store.cache_get("abc") == "123"
    store.upsert_conversation("c1", "u1", "标题")
    store.add_turn("c1", "user", "你好")
    assert len(store.get_turns("c1")) == 1


def test_tool_registry_validation_and_retry(cfg, store):
    reg = ToolRegistry(cfg, store)
    calls = {"n": 0}

    @reg.tool(name="add", description="两数相加", keywords=["加"])
    def add(x: int, y: int) -> int:
        return x + y

    assert reg.call("add", {"x": 2, "y": 3}) == 5
    with pytest.raises(ValueError):
        reg.call("add", {"x": "bad", "y": 3})
    with pytest.raises(ValueError):
        reg.call("add", {"x": 1})

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("transient")
        return "ok"

    reg.register("flaky", "前两次失败", flaky)
    cfg.tool_retry_backoff = 0.0
    assert reg.call("flaky", {}) == "ok"
    assert calls["n"] == 3
    assert store.stats()["tool_audit"] == 2
    row = store.conn.execute(
        "SELECT retries, success FROM tool_audit WHERE tool_name='flaky'"
    ).fetchone()
    assert row["retries"] == 2 and row["success"] == 1


def test_runtime_react_loop(cfg, store):
    reg = ToolRegistry(cfg, store)
    reg.register("knowledge_search", "检索知识库", lambda query: {"answer": f"资料：{query}"},
                 keywords=["知识", "检索"])
    rt = AgentRuntime(cfg, reg)
    res = rt.run("知识库里有年假规定吗？")
    assert "年假" in res.answer or "资料" in res.answer
    assert "knowledge_search" in res.selected_tools
    assert len(res.traces) >= 1
    assert any(t.tool_results and t.tool_results[0]["ok"] for t in res.traces)


def test_runtime_langgraph_graph_and_checkpointer(cfg, store):
    from langgraph.checkpoint.memory import InMemorySaver

    reg = ToolRegistry(cfg, store)
    reg.register("knowledge_search", "检索知识库", lambda query: {"answer": f"资料：{query}"},
                 keywords=["知识", "检索"])
    cp = InMemorySaver()
    rt = AgentRuntime(cfg, reg, checkpointer=cp)
    graph = rt.build_graph(reg.list_schemas(), list(reg._tools), cfg.max_steps)
    nodes = set(graph.get_graph().nodes)
    assert {"call_model", "call_tools", "wrap_up", "__start__", "__end__"} <= nodes

    res = rt.run("知识库里有年假规定吗？", thread_id="t-1")
    assert "资料" in res.answer
    assert len(list(cp.list({"configurable": {"thread_id": "t-1"}}))) >= 1
    assert rt.stats()["graph"] == "LangGraph StateGraph"

    # 预算上限=1 时仍执行工具并 wrap_up 收尾
    res1 = rt.run("知识库里有年假规定吗？", max_steps=1)
    assert "资料" in res1.answer
    assert len(res1.traces) == 1


def test_skills_top_k():
    skills = load_skills(SAMPLE_SKILLS)
    assert len(skills) >= 2
    sel = select_top_k(skills, "年假和报销规定", top_k=1)
    assert sel and sel[0].name == "knowledge-qa"


def test_ingest_hybrid_and_crag(cfg, store):
    ing = KnowledgeIngestor(cfg, store)
    rep = ing.ingest_dir(SAMPLE_KB, mode="full")
    assert rep.added == 2 and rep.chunks > 0
    rep2 = ing.ingest_dir(SAMPLE_KB, mode="incremental")
    assert rep2.skipped == 2 and rep2.added == 0

    ret = HybridRetriever(cfg, store)
    hits = ret.search("年假怎么申请？", top_k=3)
    assert hits and hits[0].doc_id == "leave_policy"

    crag = CRAGReflector(cfg, ret)
    res = crag.reflect("年假怎么申请？", top_k=3)
    assert res.confidence in ("correct", "ambiguous", "incorrect")
    assert res.hits

    # 权限过滤：dept=hr 时只能看到 acl 包含 hr 的文档
    ing.ingest([{"doc_id": "secret", "text": "机密内容", "owner_dept": "fin"}], mode="incremental")
    admin_docs = store.list_documents(dept="hr")
    assert "secret" not in [d["doc_id"] for d in admin_docs]


def test_router_semantic_cache_and_rewrite(cfg, store):
    cache = SemanticCache(cfg, store)
    cache.put("年假怎么申请？", "OA 提交，提前 3 个工作日。")
    router = IntentRouter(cfg, cache)
    assert router.route("你好").intent == "chitchat"
    assert router.route("我要转人工").intent == "handoff"
    hit = router.route("年假怎么申请？")
    assert hit.cache_hit is not None and hit.cache_hit.level == "exact"

    rw = QueryRewriter(cfg)
    out = rw.rewrite("那要提前几天？", history=[{"role": "user", "content": "年假怎么申请？"}])
    assert "年假" in out.rewritten


def test_memory_ebbinghaus_and_maintain(cfg, store):
    mm = MemoryManager(cfg, store)
    mid = mm.remember("用户偏好中文", kind="preference", importance=0.8)
    assert len(mm.recall()) == 1
    assert retrievability(1.0, 60) < 0.05
    m = review_memory({"stability": 1.0, "difficulty": 0.3, "elapsed_days": 60})
    assert m["stability"] > 1.0 and m["repetition"] == 1

    old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
    store.upsert_memory({
        "memory_id": "old_mem", "content": "过时信息", "importance": 0.1,
        "last_review_at": old, "created_at": old, "stability": 0.5,
    })
    result = mm.maintain(min_retrievability=0.1)
    assert result["forgotten"] >= 1
    assert store.stats()["memories"] == 1


def test_retrieval_backend_shared(cfg, store, tmp_path):
    """验证检索底座（HybridStore）与 Agentic 上层共用同一份索引。

    - HybridStore 直接入库的数据，能被 HybridRetriever 检索到；
    - 分层切片（level / parent_chunk_id）落库后，Small-to-Big 可扩召回父块。
    """
    from src.agentic.retrieval.store import HybridStore, ddl
    from src.agentic.storage.schema import ddl as agentic_ddl

    assert set(["documents", "chunks", "chunks_fts", "chunks_vec"]).issubset(
        set(TABLE_DOCS.keys())
    )
    assert "doc_chunks" not in TABLE_DOCS
    assert "CREATE TABLE IF NOT EXISTS chunks" in agentic_ddl(cfg.embed_dim)
    assert "CREATE TABLE IF NOT EXISTS chunks" in ddl(cfg.embed_dim)

    # 用底座直接入库一篇文档
    backend = HybridStore(conn=store.conn)
    backend.add_document(
        "base_doc", "年假需提前三个工作日提交，由主管审批后生效。", title="年假规定"
    )
    ret = HybridRetriever(cfg, store)
    hits = ret.search("年假提前几天提交", top_k=3)
    assert hits and hits[0].doc_id == "base_doc"

    # 底座的 search_candidates 与 agentic 检索结果一致（同一张表）
    cands = backend.search_candidates("年假提前几天提交", candidate_k=10)
    assert cands and cands[0].doc_id == "base_doc"
    assert cands[0].fts_rank is not None or cands[0].vector_rank is not None

    # 双向：同一个 db 文件分别被两个入口打开也能互通
    db_file = tmp_path / "shared.sqlite"
    with HybridStore(db_file) as s1:
        s1.add_document("shared_doc", "差旅住宿一线城市每晚不超过 500 元。")
    with LocalStore(db_file, dim=cfg.embed_dim) as s2:
        r2 = HybridRetriever(cfg, s2)
        h2 = r2.search("一线城市住宿标准", top_k=3)
        assert h2 and h2[0].doc_id == "shared_doc"


def test_pipeline_end_to_end(cfg, store):
    # 客服/知识问答角色才启用语义缓存；编码角色（默认 auto→coding）不走缓存
    cfg.agent_profile = "customer_service"
    pipe = AgenticPipeline(cfg, store=store)
    pipe.ingestor.ingest_dir(SAMPLE_KB, mode="full")
    r1 = pipe.handle("年假怎么申请？", conversation_id="c1", user_id="u1")
    assert r1.intent == "qa" and "年假" in r1.answer
    r2 = pipe.handle("年假怎么申请？", conversation_id="c1", user_id="u1")
    assert r2.cache_hit == "exact"
    r3 = pipe.handle("我要转人工", conversation_id="c1", user_id="u1")
    assert r3.intent == "handoff" and "工单号" in r3.answer
    assert store.stats()["turns"] >= 5
