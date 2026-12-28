# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""本地混合检索引擎核心单元测试（不依赖网络或模型下载）。"""

from __future__ import annotations

import numpy as np

from src.agentic.retrieval.benchmark import mrr_at_k, ndcg_at_k, recall_at_k
from src.agentic.retrieval.chunker import chunk_text
from src.agentic.retrieval.tokenizer import build_fts_query, tokenize_for_fts


def test_tokenize_chinese_and_english():
    tokens = tokenize_for_fts("缓存穿透与 BM25 检索").split()
    assert "缓存" in tokens
    assert "穿透" in tokens
    assert "bm25" in tokens
    assert "检索" in tokens


def test_build_fts_query_handles_two_char_words():
    expr = build_fts_query("缓存穿透")
    assert '"缓存"' in expr
    assert '"穿透"' in expr


def test_chunk_text_respects_size_and_overlap():
    text = "第一段内容。" * 30 + "\n\n" + "Second paragraph. " * 30
    chunks = chunk_text(text, "doc1", chunk_size=120, overlap=20)
    assert len(chunks) > 1
    assert all(c.chunk_id.startswith("doc1:") for c in chunks)
    assert all(c.seq == i for i, c in enumerate(chunks))
    assert all(len(c.text) <= 160 for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("   ", "doc1") == []


def test_heuristic_reranker_orders_by_relevance():
    from src.agentic.retrieval import HeuristicReranker

    r = HeuristicReranker()
    scores = r.score("年假申请流程", ["年假需在 OA 系统提交申请", "差旅住宿标准 500 元"])
    assert scores[0] > scores[1]
    assert r.name == "heuristic"


def test_create_reranker_disabled_is_heuristic():
    from src.agentic.retrieval import HeuristicReranker, create_reranker

    assert isinstance(create_reranker(enabled=False), HeuristicReranker)


def test_ndcg_recall_mrr():
    ranked = ["a", "b", "c", "d"]
    rel = {"a": 1, "c": 1}
    assert recall_at_k(ranked, rel, 4) == 1.0
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert mrr_at_k(ranked, rel, 4) == 1.0
    assert mrr_at_k(["b", "a"], rel, 4) == 0.5
    assert 0 < ndcg_at_k(ranked, rel, 10) < 1
