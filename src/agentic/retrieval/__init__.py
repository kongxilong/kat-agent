# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat Agentic RAG 统一检索引擎：拆分 / 分词 / 向量化 / 存储 / 混合召回 / 模型精排。

全部能力内聚在 src/agentic/retrieval/，底层为 SQLite + FTS5 + sqlite-vec + FastEmbed：
- 离线：chunk_text 拆分、tokenize_for_fts 分词、LocalEmbedder 向量化、HybridStore 入库
- 在线：BM25 文本检索 + 向量语义检索 + RRF 粗排（HybridStore.search_candidates）
- 精排：CrossEncoderReranker 模型精排（离线降级 HeuristicReranker）
"""

import warnings

warnings.filterwarnings(
    "ignore", message=r"invalid escape sequence", category=SyntaxWarning
)

from .chunker import Chunk, chunk_text
from .embedder import DEFAULT_DIM, DEFAULT_MODEL, LocalEmbedder
from .reranker import (
    DEFAULT_RERANK_MODEL,
    CrossEncoderReranker,
    HeuristicReranker,
    Reranker,
    create_reranker,
)
from .store import HybridStore, SearchResult, ddl
from .tokenizer import build_fts_query, tokenize_for_fts

__all__ = [
    "Chunk",
    "DEFAULT_DIM",
    "DEFAULT_MODEL",
    "DEFAULT_RERANK_MODEL",
    "CrossEncoderReranker",
    "HeuristicReranker",
    "HybridStore",
    "LocalEmbedder",
    "Reranker",
    "SearchResult",
    "build_fts_query",
    "chunk_text",
    "create_reranker",
    "ddl",
    "tokenize_for_fts",
]
