# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""在线融合检索链路（业务增强层）。

底层 BM25 + 向量多路召回与 RRF 融合统一委托 ..retrieval.HybridStore；
精排由 ..retrieval.reranker 的模型精排服务（CrossEncoder，离线降级启发式）完成；
本模块只保留 Agentic RAG 特有的业务增强：
  权限过滤 -> 模型精排 -> 去重 -> Small-to-Big 父块扩召回。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from ..config import AgenticConfig
from ..observability import emit
from ..retrieval import LocalEmbedder, Reranker, create_reranker
from ..retrieval.store import HybridStore, SearchResult
from ..storage import LocalStore


@dataclass
class RetrievedHit:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    fts_rank: int | None = None
    vec_rank: int | None = None
    level: int = 1
    parent_chunk_id: str = ""
    expanded: bool = False
    meta: dict[str, Any] | None = None


class HybridRetriever:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        store: LocalStore | None = None,
        embedder: LocalEmbedder | None = None,
        reranker: Reranker | None = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.store = store or LocalStore(self.cfg.db_path, dim=self.cfg.embed_dim)
        # 统一检索底座：与 LocalStore 共享同一连接与同一个 Embedder 实例
        self.backend: HybridStore = self.store.hybrid
        if embedder is not None:
            self.backend._embedder = embedder
        elif self.backend._embedder is None:
            self.backend._embedder = LocalEmbedder(
                self.cfg.embed_model, self.cfg.embed_dim
            )
        self.embedder = self.backend.embedder
        # 模型精排服务（可注入自定义实现，默认按配置懒加载）
        self.reranker: Reranker = reranker or create_reranker(
            enabled=self.cfg.rerank_enabled,
            model_name=self.cfg.rerank_model,
            weight=self.cfg.rerank_weight,
        )

    def _allowed_doc_ids(self, dept: str | None) -> set[str] | None:
        if not dept:
            return None
        return {
            d["doc_id"]
            for d in self.store.list_documents(dept=dept)
        }

    def search_fts(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """透传到底座 BM25 召回。"""
        return self.backend.search_fts(query, top_k)

    def search_vector(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """透传到底座向量召回。"""
        return self.backend.search_vector(query, top_k)

    @staticmethod
    def _from_candidates(candidates: list[SearchResult]) -> list[RetrievedHit]:
        return [
            RetrievedHit(
                chunk_id=c.chunk_id, doc_id=c.doc_id, text=c.text, score=c.score,
                fts_rank=c.fts_rank, vec_rank=c.vector_rank,
                level=c.level, parent_chunk_id=c.parent_chunk_id, meta=c.meta,
            )
            for c in candidates
        ]

    def _rerank(
        self, query: str, hits: list[RetrievedHit], allowed: set[str] | None
    ) -> list[RetrievedHit]:
        """精排：权限过滤 + 模型精排分 + 双路共识奖励，按总分重排。"""
        if allowed is not None:
            hits = [h for h in hits if h.doc_id in allowed]
        if not hits:
            return []
        model_scores = self.reranker.score(query, [h.text for h in hits])
        for h, ms in zip(hits, model_scores):
            consensus = 0.02 if (h.fts_rank and h.vec_rank) else 0.0
            h.score = h.score + self.reranker.weight * ms + consensus
        return sorted(hits, key=lambda h: -h.score)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        dept: str | None = None,
        small_to_big: bool = True,
        mode: str = "hybrid",
    ) -> list[RetrievedHit]:
        """统一检索入口；mode = hybrid | fts | vector。"""
        t0 = time.perf_counter()
        candidate_k = max(self.cfg.recall_top_k, top_k * 3)
        allowed = self._allowed_doc_ids(dept)

        # 双路召回 + RRF 融合完全复用底座
        candidates = self.backend.search_candidates(
            query, mode=mode, candidate_k=candidate_k, rrf_k=self.cfg.rrf_k
        )
        hits = self._from_candidates(candidates)
        hits = self._rerank(query, hits, allowed)

        # 去重：同 doc 下过密的相邻子块只保留最高分
        hits = self._deduplicate(hits, top_k * 2)

        if small_to_big and self.cfg.small_to_big_expand > 0:
            hits = self._expand_small_to_big(hits, top_k, allowed)

        final_hits = hits[:top_k]
        emit(
            "retrieval",
            message="知识检索完成",
            query=query,
            mode=mode,
            dept=dept or "",
            candidates=len(candidates),
            hits=len(final_hits),
            doc_ids=list(dict.fromkeys(h.doc_id for h in final_hits)),
            contexts=[h.text[:1000] for h in final_hits[:10]],
            top_scores=[round(h.score, 4) for h in final_hits[:5]],
            reranker=type(self.reranker).__name__,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
        return final_hits

    @staticmethod
    def _deduplicate(hits: list[RetrievedHit], limit: int) -> list[RetrievedHit]:
        seen_docs: dict[str, int] = {}
        out: list[RetrievedHit] = []
        for h in hits:
            cnt = seen_docs.get(h.doc_id, 0)
            if cnt >= 3:  # 单文档最多保留 3 个片段，避免echo
                continue
            seen_docs[h.doc_id] = cnt + 1
            out.append(h)
            if len(out) >= limit:
                break
        return out

    def _expand_small_to_big(
        self, hits: list[RetrievedHit], top_k: int, allowed: set[str] | None
    ) -> list[RetrievedHit]:
        """Small-to-Big：高分子块用其父块（更大上下文）替换/补充，去重后返回。"""
        out: list[RetrievedHit] = []
        seen: set[str] = set()
        n = self.cfg.small_to_big_expand
        for h in hits[: max(top_k, 3)]:
            parent = self.store.get_parent_chunk(h.chunk_id)
            if parent and (allowed is None or parent["doc_id"] in allowed):
                pid = parent["chunk_id"]
                if pid not in seen:
                    seen.add(pid)
                    out.append(
                        RetrievedHit(
                            chunk_id=pid, doc_id=parent["doc_id"], text=parent["text"],
                            score=h.score, fts_rank=h.fts_rank, vec_rank=h.vec_rank,
                            level=0, parent_chunk_id="", expanded=True,
                            meta=json.loads(parent["meta_json"] or "{}"),
                        )
                    )
                    continue
            if h.chunk_id not in seen:
                seen.add(h.chunk_id)
                out.append(h)
            if len(out) >= top_k + n:
                break
        return out

    def hits_to_context(self, hits: list[RetrievedHit], max_chars: int = 3000) -> str:
        blocks = []
        total = 0
        for i, h in enumerate(hits, 1):
            snippet = f"[{i}] (doc={h.doc_id}, chunk={h.chunk_id}, score={h.score:.4f})\n{h.text}"
            if total + len(snippet) > max_chars:
                break
            blocks.append(snippet)
            total += len(snippet)
        return "\n\n".join(blocks)
