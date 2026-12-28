# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat 本地混合检索引擎：SQLite + FTS5 + sqlite-vec + FastEmbed。"""

import warnings

warnings.filterwarnings(
    "ignore", message=r"invalid escape sequence", category=SyntaxWarning
)

from .chunker import Chunk, chunk_text
from .embedder import DEFAULT_DIM, DEFAULT_MODEL, LocalEmbedder
from .store import HybridStore, SearchResult
from .tokenizer import build_fts_query, tokenize_for_fts

__all__ = [
    "Chunk",
    "DEFAULT_DIM",
    "DEFAULT_MODEL",
    "HybridStore",
    "LocalEmbedder",
    "SearchResult",
    "build_fts_query",
    "chunk_text",
    "tokenize_for_fts",
]
