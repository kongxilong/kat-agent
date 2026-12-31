# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""把知识链路封装为可注册到本地 ToolRegistry 的 Tool。

这样「加 skills + 注册 tools」即可把通用 Harness 装配成 Agentic RAG；
不需要时也可单独调用 HybridRetriever / CRAGReflector。
"""

from __future__ import annotations

from typing import Any

from ..harness.tools import ToolRegistry
from .crag import CRAGReflector
from .offline import KnowledgeIngestor
from .online import HybridRetriever


def register_knowledge_tools(
    registry: ToolRegistry,
    *,
    ingestor: KnowledgeIngestor | None = None,
    retriever: HybridRetriever | None = None,
    crag: CRAGReflector | None = None,
    prefix: str = "",
) -> None:
    retriever = retriever or (crag.retriever if crag else HybridRetriever(registry.cfg, registry.store))
    crag = crag or CRAGReflector(registry.cfg, retriever)
    ingestor = ingestor or KnowledgeIngestor(registry.cfg, registry.store)

    def knowledge_search(query: str, top_k: int = 5, dept: str = "") -> dict[str, Any]:
        """在内部知识库中做混合检索，返回最相关文档片段。

        Args:
            query: 要在知识库中检索的完整问题或关键词。
            top_k: 返回的文档片段数量，默认 5。
            dept: 部门过滤条件；留空表示不按部门过滤。
        """
        hits = retriever.search(query, top_k=top_k, dept=dept or None)
        return {
            "answer": retriever.hits_to_context(hits) or "未检索到相关资料。",
            "hits": [
                {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": round(h.score, 4),
                 "level": h.level, "expanded": h.expanded, "text": h.text[:200]}
                for h in hits
            ],
        }

    def crag_reflect(query: str, top_k: int = 5, dept: str = "") -> dict[str, Any]:
        """带自反思的知识检索：评估证据相关性，必要时改写查询再检索。

        Args:
            query: 需要评估与检索的问题。
            top_k: 每位候选查询检索的文档片段数量，默认 5。
            dept: 部门过滤条件；留空表示不按部门过滤。
        """
        return crag.reflect(query, top_k=top_k, dept=dept or None).to_dict()

    def knowledge_ingest(path: str, mode: str = "incremental", dept: str = "") -> dict[str, Any]:
        """离线知识入库：对指定目录/文件做切片与索引。

        Args:
            path: 要入库的本地目录或文件路径。
            mode: 入库模式：incremental（增量，默认）或 full（全量重建）。
            dept: 文档所属部门；留空表示通用文档。
        """
        report = ingestor.ingest_dir(path, mode=mode, dept=dept or None)
        return {
            "job_id": report.job_id, "added": report.added, "updated": report.updated,
            "deleted": report.deleted, "chunks": report.chunks, "skipped": report.skipped,
        }

    registry.register(
        prefix + "knowledge_search",
        "在内部知识库中做 BM25+向量混合检索，返回最相关文档片段；参数 query 为用户问题。",
        knowledge_search,
        keywords=["知识", "检索", "查询", "资料", "怎么", "如何", "政策", "规定"],
    )
    registry.register(
        prefix + "crag_reflect",
        "带自反思的知识检索：评估证据相关性，必要时改写查询再检索并生成有依据的回答。",
        crag_reflect,
        keywords=["评估", "反思", "准确", "确认", "核实"],
    )
    registry.register(
        prefix + "knowledge_ingest",
        "离线知识入库：对指定目录/文件做权限校验、分层切片、HyDE 增强并写入知识库。",
        knowledge_ingest,
        keywords=["入库", "导入", "更新知识", "文档"],
    )
