# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""两级语义缓存：Redis 精准缓存 + 向量语义缓存。

命中顺序：
1) 精准缓存：query 归一化 hash -> cache_kv；
2) 语义缓存：query 向量在 cache_vec 做余弦 KNN，相似度 >= 阈值则复用答案。
写入在 Agent 生成答案之后，写入时同时落两级。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import AgenticConfig
from ..storage import LocalStore, query_hash
from src.retrieval.embedder import LocalEmbedder


@dataclass
class CacheHit:
    level: str  # exact | semantic
    answer: str
    similarity: float = 1.0
    source_query: str = ""


class SemanticCache:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        store: LocalStore | None = None,
        embedder: LocalEmbedder | None = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.store = store or LocalStore(self.cfg.db_path, dim=self.cfg.embed_dim)
        self.embedder = embedder or LocalEmbedder(self.cfg.embed_model, self.cfg.embed_dim)

    def get(self, query: str) -> CacheHit | None:
        exact = self.store.cache_get(query_hash(query))
        if exact is not None:
            return CacheHit(level="exact", answer=exact, similarity=1.0, source_query=query)
        vec = self.embedder.embed_one(query)
        hit = self.store.semantic_cache_lookup(
            query, vec, threshold=self.cfg.semantic_cache_threshold
        )
        if hit is not None:
            return CacheHit(
                level="semantic", answer=hit["answer"],
                similarity=hit["similarity"], source_query=hit["query"],
            )
        return None

    def put(self, query: str, answer: str, hits: list[dict[str, Any]] | None = None) -> None:
        ttl = self.cfg.cache_ttl_seconds
        self.store.cache_set(query_hash(query), answer, ttl=ttl)
        vec = self.embedder.embed_one(query)
        self.store.semantic_cache_put(query, vec, answer, ttl=ttl, hits=hits)

    def cleanup(self) -> int:
        return self.store.semantic_cache_cleanup()
