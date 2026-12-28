# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""在线融合检索链路：BM25 + 向量多路召回 -> RRF 粗排 -> 精排 -> Small-to-Big 扩召回。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import sqlite_vec

from ..config import AgenticConfig
from ..storage import LocalStore
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.tokenizer import build_fts_query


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
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.store = store or LocalStore(self.cfg.db_path, dim=self.cfg.embed_dim)
        self.embedder = embedder or LocalEmbedder(self.cfg.embed_model, self.cfg.embed_dim)

    def _allowed_doc_ids(self, dept: str | None) -> set[str] | None:
        if not dept:
            return None
        return {
            d["doc_id"]
            for d in self.store.list_documents(dept=dept)
        }

    def search_fts(self, query: str, top_k: int) -> list[tuple[str, float]]:
        expr = build_fts_query(query)
        if not expr:
            return []
        rows = self.store.conn.execute(
            """SELECT chunk_id, bm25(chunk_fts) AS score FROM chunk_fts
               WHERE chunk_fts MATCH ? ORDER BY score LIMIT ?""",
            (expr, top_k * 2),
        ).fetchall()
        return [(r["chunk_id"], -float(r["score"])) for r in rows]

    def search_vector(self, query: str, top_k: int) -> list[tuple[str, float]]:
        qvec = self.embedder.embed_one(query)
        rows = self.store.conn.execute(
            """SELECT chunk_id, distance FROM chunk_vec
               WHERE embedding MATCH ? AND k = ? ORDER BY distance""",
            (sqlite_vec.serialize_float32(np.asarray(qvec, dtype=np.float32)), top_k * 2),
        ).fetchall()
        return [(r["chunk_id"], 1.0 - float(r["distance"]) ** 2 / 2.0) for r in rows]

    def _rerank(
        self, query: str, hits: list[RetrievedHit], allowed: set[str] | None
    ) -> list[RetrievedHit]:
        """轻量精排：RRF 分 + 查询词覆盖度 + 双路共识奖励，并做权限过滤。"""
        from src.retrieval.tokenizer import tokenize_for_fts

        q_terms = set(tokenize_for_fts(query).split())
        for h in hits:
            if allowed is not None and h.doc_id not in allowed:
                h.score = -1.0
                continue
            terms = set(tokenize_for_fts(h.text).split())
            overlap = len(q_terms & terms) / max(len(q_terms), 1)
            consensus = 0.02 if (h.fts_rank and h.vec_rank) else 0.0
            h.score = h.score + 0.05 * overlap + consensus
        return sorted([h for h in hits if h.score >= 0], key=lambda h: -h.score)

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
        candidate_k = max(self.cfg.recall_top_k, top_k * 3)
        allowed = self._allowed_doc_ids(dept)
        fts = self.search_fts(query, candidate_k) if mode in ("hybrid", "fts") else []
        vec = self.search_vector(query, candidate_k) if mode in ("hybrid", "vector") else []

        fused: dict[str, float] = {}
        fts_rank: dict[str, int] = {}
        vec_rank: dict[str, int] = {}
        for rank, (cid, _) in enumerate(fts, 1):
            fts_rank[cid] = rank
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.cfg.rrf_k + rank)
        for rank, (cid, _) in enumerate(vec, 1):
            vec_rank[cid] = rank
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.cfg.rrf_k + rank)

        chunks = self.store.get_chunks(fused.keys())
        hits = []
        for cid, score in fused.items():
            ch = chunks.get(cid)
            if ch is None:
                continue
            hits.append(
                RetrievedHit(
                    chunk_id=cid, doc_id=ch["doc_id"], text=ch["text"], score=score,
                    fts_rank=fts_rank.get(cid), vec_rank=vec_rank.get(cid),
                    level=int(ch["level"]), parent_chunk_id=ch["parent_chunk_id"],
                    meta=json.loads(ch["meta_json"] or "{}"),
                )
            )
        hits = self._rerank(query, hits, allowed)

        # 去重：同 doc 下过密的相邻子块只保留最高分
        hits = self._deduplicate(hits, top_k * 2)

        if small_to_big and self.cfg.small_to_big_expand > 0:
            hits = self._expand_small_to_big(hits, top_k, allowed)

        return hits[:top_k]

    @staticmethod
    def _deduplicate(hits: list[RetrievedHit], limit: int) -> list[RetrievedHit]:
        seen_docs: dict[str, int] = {}
        out: list[RetrievedHit] = []
        for h in hits:
            cnt = seen_docs.get(h.doc_id, 0)
            if cnt >= 3:  # 单文档最多保留 3 个片段，避免echos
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
