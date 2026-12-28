# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""本地混合检索引擎：SQLite + FTS5(关键词/BM25) + sqlite-vec(向量 KNN) + RRF 融合。

单个 .db 文件保存文档、切片、FTS5 倒排索引与 512 维向量，零外部服务进程。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import sqlite_vec

from .chunker import Chunk, chunk_text
from .embedder import DEFAULT_DIM, LocalEmbedder
from .tokenizer import build_fts_query, tokenize_for_fts


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    fts_rank: int | None = None
    vector_rank: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class HybridStore:
    def __init__(
        self,
        db_path: str | Path,
        embedder: LocalEmbedder | None = None,
        chunk_size: int = 400,
        overlap: int = 60,
        dim: int = DEFAULT_DIM,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or LocalEmbedder()
        self.dim = dim
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        c = self.conn
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source TEXT,
                title TEXT,
                lang TEXT,
                content_hash TEXT,
                created_at TEXT,
                meta_json TEXT
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                text TEXT NOT NULL,
                fts_tokens TEXT NOT NULL,
                meta_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED, doc_id UNINDEXED, fts_tokens, tokenize='unicode61'
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
                chunk_id TEXT PRIMARY KEY, embedding float[{dim}]
            );
            """.format(dim=self.dim)
        )
        c.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "HybridStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def add_document(
        self,
        doc_id: str,
        text: str,
        *,
        source: str | None = None,
        title: str | None = None,
        lang: str | None = None,
        meta: dict[str, Any] | None = None,
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> int:
        """新增或替换单篇文档，返回生成的切片数。"""
        return self.add_documents(
            [
                {
                    "doc_id": doc_id,
                    "text": text,
                    "source": source,
                    "title": title,
                    "lang": lang,
                    "meta": meta,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                }
            ]
        )[0]

    def add_documents(self, docs: Iterable[dict[str, Any]]) -> list[int]:
        """批量入库；相同 doc_id 会覆盖旧版本（含切片、FTS5、向量）。"""
        docs = list(docs)
        if not docs:
            return []

        prepared: list[tuple[dict[str, Any], str, list[Chunk]]] = []
        for d in docs:
            doc_id = str(d["doc_id"])
            text = d["text"]
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunks = chunk_text(
                text,
                doc_id,
                chunk_size=d.get("chunk_size") or self.chunk_size,
                overlap=self.overlap if d.get("overlap") is None else d["overlap"],
                meta=d.get("meta") or {},
            )
            prepared.append((d, content_hash, chunks))

        all_chunks = [ch for _, _, chs in prepared for ch in chs]
        vectors = self.embedder.embed([c.text for c in all_chunks])
        vec_map = {c.chunk_id: vectors[i] for i, c in enumerate(all_chunks)}

        c = self.conn
        for d, content_hash, chunks in prepared:
            doc_id = str(d["doc_id"])
            self.delete_document(doc_id, commit=False)
            c.execute(
                """INSERT INTO documents
                   (doc_id, source, title, lang, content_hash, created_at, meta_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc_id,
                    d.get("source"),
                    d.get("title"),
                    d.get("lang"),
                    content_hash,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(d.get("meta") or {}, ensure_ascii=False),
                ),
            )
            for ch in chunks:
                fts_tokens = tokenize_for_fts(ch.text)
                c.execute(
                    """INSERT INTO chunks (chunk_id, doc_id, seq, text, fts_tokens, meta_json)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.seq,
                        ch.text,
                        fts_tokens,
                        json.dumps(ch.meta, ensure_ascii=False),
                    ),
                )
                c.execute(
                    "INSERT INTO chunks_fts (chunk_id, doc_id, fts_tokens) VALUES (?, ?, ?)",
                    (ch.chunk_id, ch.doc_id, fts_tokens),
                )
                c.execute(
                    "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                    (ch.chunk_id, sqlite_vec.serialize_float32(vec_map[ch.chunk_id])),
                )
        c.commit()
        return [len(chs) for _, _, chs in prepared]

    def delete_document(self, doc_id: str, commit: bool = True) -> None:
        c = self.conn
        ids = [
            r[0]
            for r in c.execute("SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,))
        ]
        for cid in ids:
            c.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            c.execute("DELETE FROM chunks_vec WHERE chunk_id = ?", (cid,))
        c.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        c.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        if commit:
            c.commit()

    def clear(self) -> None:
        c = self.conn
        c.executescript(
            """
            DELETE FROM chunks_fts;
            DELETE FROM chunks_vec;
            DELETE FROM chunks;
            DELETE FROM documents;
            """
        )
        c.commit()

    def search_fts(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        expr = build_fts_query(query)
        if not expr:
            return []
        rows = self.conn.execute(
            """SELECT chunk_id, bm25(chunks_fts) AS score
               FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?""",
            (expr, top_k),
        ).fetchall()
        # bm25 返回负值，越小越相关；转为正数方便排序展示
        return [(r["chunk_id"], -float(r["score"])) for r in rows]

    def search_vector(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        qvec = self.embedder.embed_one(query)
        rows = self.conn.execute(
            """SELECT chunk_id, distance FROM chunks_vec
               WHERE embedding MATCH ? AND k = ? ORDER BY distance""",
            (sqlite_vec.serialize_float32(qvec), top_k),
        ).fetchall()
        # 归一化向量：L2^2 = 2 - 2*cos => cos = 1 - distance^2 / 2
        return [(r["chunk_id"], 1.0 - float(r["distance"]) ** 2 / 2.0) for r in rows]

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 10,
        candidate_k: int = 40,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """统一检索入口：mode = hybrid | fts | vector。"""
        if mode not in ("hybrid", "fts", "vector"):
            raise ValueError(f"unknown mode: {mode}")
        # 候选数需覆盖 top_k，避免 Recall@100 等指标被固定上限截断
        candidate_k = max(candidate_k, top_k * 2)
        fts_hits = self.search_fts(query, candidate_k) if mode in ("hybrid", "fts") else []
        vec_hits = (
            self.search_vector(query, candidate_k) if mode in ("hybrid", "vector") else []
        )
        fused: dict[str, float] = {}
        fts_rank: dict[str, int] = {}
        vec_rank: dict[str, int] = {}

        if mode in ("hybrid", "fts"):
            for rank, (cid, _) in enumerate(fts_hits, 1):
                fts_rank[cid] = rank
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        if mode in ("hybrid", "vector"):
            for rank, (cid, _) in enumerate(vec_hits, 1):
                vec_rank[cid] = rank
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        if not ordered:
            return []

        chunk_rows = {
            r["chunk_id"]: r
            for r in self.conn.execute(
                "SELECT * FROM chunks WHERE chunk_id IN (%s)"
                % ",".join("?" * len(ordered)),
                [cid for cid, _ in ordered],
            )
        }
        results: list[SearchResult] = []
        for cid, score in ordered:
            row = chunk_rows.get(cid)
            if row is None:
                continue
            results.append(
                SearchResult(
                    chunk_id=cid,
                    doc_id=row["doc_id"],
                    text=row["text"],
                    score=score,
                    fts_rank=fts_rank.get(cid),
                    vector_rank=vec_rank.get(cid),
                    meta=json.loads(row["meta_json"] or "{}"),
                )
            )
        return results

    def stats(self) -> dict[str, Any]:
        c = self.conn
        return {
            "db_path": str(self.db_path),
            "documents": c.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "chunks": c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "fts_rows": c.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0],
            "vec_rows": c.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0],
            "embed_model": self.embedder.model_name,
            "dim": self.dim,
        }
