# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Self-Reflection（CRAG 思想）：知识评估 + 改写再检索。

流程：检索 -> 评估证据相关性（Correct / Ambiguous / Incorrect）-> 若不足则改写查询再检索
-> 合并证据并给出带依据的回答。评估器在有真实 LLM 时用结构化提示，离线时用规则启发式。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..config import AgenticConfig
from ..llm import ChatModel, create_chat_model
from ..observability import emit
from .online import HybridRetriever, RetrievedHit

logger = logging.getLogger(__name__)


@dataclass
class CRAGResult:
    query: str
    confidence: str  # correct | ambiguous | incorrect
    hits: list[RetrievedHit] = field(default_factory=list)
    rewritten_query: str = ""
    answer: str = ""
    retrieval_rounds: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "confidence": self.confidence,
            "rewritten_query": self.rewritten_query,
            "retrieval_rounds": self.retrieval_rounds,
            "answer": self.answer,
            "hits": [
                {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": round(h.score, 4),
                 "text": h.text[:120]}
                for h in self.hits
            ],
        }


class CRAGReflector:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        retriever: HybridRetriever | None = None,
        llm: ChatModel | None = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.retriever = retriever or HybridRetriever(self.cfg)
        self.llm = llm or create_chat_model(self.cfg.llm)

    def evaluate(self, query: str, hits: list[RetrievedHit]) -> tuple[str, float]:
        """返回 (correct|ambiguous|incorrect, 置信度 0~1)。"""
        if not hits:
            return "incorrect", 0.0
        context = self.retriever.hits_to_context(hits, max_chars=1500)
        try:
            resp = self.llm.invoke(
                [
                    {"role": "system", "content": (
                        "评估检索证据是否足以回答用户问题。只输出 JSON："
                        "{\"label\": \"correct|ambiguous|incorrect\", \"score\": 0~1}。"
                    )},
                    {"role": "user", "content": f"问题：{query}\n\n证据：\n{context}"},
                ]
            )
            data = json.loads((resp.content or "").strip().strip("`"))
            label = str(data.get("label", "ambiguous")).lower()
            if label in ("correct", "ambiguous", "incorrect"):
                return label, float(data.get("score", 0.5))
        except Exception:  # noqa: BLE001 - 离线/解析失败走启发式
            pass
        top = hits[0].score
        if top >= 0.04 and len(hits) >= 2:
            return "correct", min(0.95, top * 10)
        if top >= 0.02:
            return "ambiguous", min(0.8, top * 10)
        return "incorrect", 0.1

    def rewrite_query(self, query: str, label: str) -> str:
        """Step-forward / 同义词扩展式改写，降低过窄措辞造成的漏召回。"""
        if label == "correct":
            return query
        try:
            resp = self.llm.invoke(
                [
                    {"role": "system", "content": (
                        "把用户问题改写为更通用、更利于知识库检索的查询，补全省略与同义词，只输出改写后的问题。"
                    )},
                    {"role": "user", "content": query},
                ]
            )
            rewritten = (resp.content or "").strip()
            if rewritten and rewritten != query:
                return rewritten
        except Exception:  # pragma: no cover
            pass
        # 离线兜底：拆掉疑问词，保留核心词
        for w in ("请问", "如何", "怎么", "是什么", "吗", "？", "?"):
            query = query.replace(w, " ")
        return " ".join(query.split()) or query

    def reflect(
        self,
        query: str,
        *,
        top_k: int = 5,
        dept: str | None = None,
        max_rounds: int = 2,
    ) -> CRAGResult:
        hits = self.retriever.search(query, top_k=top_k, dept=dept)
        label, _ = self.evaluate(query, hits)
        rewritten = ""
        rounds = 1
        if label in ("ambiguous", "incorrect") and max_rounds > 1:
            rewritten = self.rewrite_query(query, label)
            if rewritten != query:
                more = self.retriever.search(rewritten, top_k=top_k, dept=dept)
                seen = {h.chunk_id for h in hits}
                hits.extend(h for h in more if h.chunk_id not in seen)
                hits = sorted(hits, key=lambda h: -h.score)[:top_k]
                rounds = 2
                new_label, _ = self.evaluate(query, hits)
                if new_label == "correct":
                    label = "correct"
        context = self.retriever.hits_to_context(hits)
        answer = ""
        if hits:
            try:
                resp = self.llm.invoke(
                    [
                        {"role": "system", "content": (
                            "严格基于检索证据回答用户问题，标注依据来源 doc_id；"
                            "若证据不足请明确说明无法确认，不要编造。"
                        )},
                        {"role": "user", "content": f"问题：{query}\n\n证据：\n{context}"},
                    ]
                )
                answer = resp.content or ""
            except Exception:  # pragma: no cover
                answer = context
        else:
            answer = "知识库中未检索到与问题相关的资料。"
        emit(
            "crag_reflect",
            message="CRAG 证据自反思完成",
            query=query,
            confidence=label,
            rewritten_query=rewritten,
            retrieval_rounds=rounds,
            hits=len(hits),
        )
        return CRAGResult(
            query=query, confidence=label, hits=hits, rewritten_query=rewritten,
            answer=answer, retrieval_rounds=rounds,
        )
