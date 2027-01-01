# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""本地混合检索引擎：SQLite + FTS5(关键词/BM25) + sqlite-vec(向量 KNN) + RRF 融合。

单个 .db 文件保存文档、切片、FTS5 倒排索引与 512 维向量，零外部服务进程。
本模块是 Agentic RAG 的唯一检索底座：
- ddl(dim) 是检索表结构的单一事实来源，供 agentic.storage.schema 复用；
- 支持注入外部 sqlite3.Connection（LocalStore 与检索共享同一连接/库）；
- 支持分层切片（level / parent_chunk_id）、权限元数据与上层精排所需的候选召回。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import sqlite_vec

from ..db_log import wrap_sqlite_connection
from ..paths import resolve_kat_path
from ..thread_safe import LockedMethodsMixin
from .chunker import Chunk, chunk_text
from .embedder import DEFAULT_DIM, LocalEmbedder
from .tokenizer import build_fts_query, tokenize_for_fts


def _tables_ddl(dim: int = DEFAULT_DIM) -> str:
    """检索相关表的建表 DDL（documents / chunks / chunks_fts / chunks_vec）。

    字段覆盖文档元数据、权限与分层切片，供整个 Agentic RAG 平台共用。
    """
    return f"""
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        source TEXT,
        owner_dept TEXT NOT NULL DEFAULT '',
        acl_json TEXT NOT NULL DEFAULT '[]',
        lang TEXT,
        content_hash TEXT,
        status TEXT NOT NULL DEFAULT 'active',
        version INTEGER NOT NULL DEFAULT 1,
        created_at TEXT,
        updated_at TEXT,
        meta_json TEXT
    );
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        text TEXT NOT NULL,
        level INTEGER NOT NULL DEFAULT 1,
        parent_chunk_id TEXT NOT NULL DEFAULT '',
        fts_tokens TEXT NOT NULL,
        meta_json TEXT
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        chunk_id UNINDEXED, doc_id UNINDEXED, fts_tokens, tokenize='unicode61'
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
        chunk_id TEXT PRIMARY KEY, embedding float[{dim}]
    );
    """


_INDEXES_DDL = """
    CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
    CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_chunk_id);
"""


def ddl(dim: int = DEFAULT_DIM) -> str:
    """完整检索表 DDL（建表 + 索引），供 agentic.storage.schema 复用。"""
    return _tables_ddl(dim) + _INDEXES_DDL


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    fts_rank: int | None = None
    vector_rank: int | None = None
    level: int = 1
    parent_chunk_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class HybridStore(LockedMethodsMixin):
    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        conn: sqlite3.Connection | None = None,
        embedder: LocalEmbedder | None = None,
        chunk_size: int = 400,
        overlap: int = 60,
        dim: int = DEFAULT_DIM,
        lock: threading.RLock | None = None,
    ):
        """db_path 与 conn 二选一；传入 conn 时由调用方负责关闭。"""
        self.dim = dim
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._embedder = embedder
        self._store_lock = lock

        if conn is not None:
            self.conn = conn
            self.db_path = Path(str(db_path)) if db_path else Path(":memory:")
            self._owns_conn = False
        else:
            self.db_path = Path(resolve_kat_path(db_path, "db/retrieval.sqlite"))
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA journal_mode=WAL")
            self._owns_conn = True
            if self._store_lock is None:
                self._store_lock = threading.RLock()

        if self.conn.row_factory is None:
            self.conn.row_factory = sqlite3.Row
        self.conn.enable_load_extension(True)
        try:
            self.conn.execute("SELECT vec_version()")
        except sqlite3.OperationalError:
            sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)
        self._init_schema()
        if self._owns_conn:
            self.conn = wrap_sqlite_connection(self.conn, db="retrieval", db_path=str(self.db_path))

    @property
    def embedder(self) -> LocalEmbedder:
        """懒加载模型：仅做缓存/会话存储的调用方无需加载 ONNX 模型。"""
        if self._embedder is None:
            self._embedder = LocalEmbedder(dim=self.dim)
        return self._embedder

    def _init_schema(self) -> None:
        c = self.conn
        c.executescript(_tables_ddl(self.dim))
        self._migrate()
        c.executescript(_INDEXES_DDL)
        c.commit()

    def _migrate(self) -> None:
        """为旧版数据库补齐新增列，保证向后兼容。"""
        wanted = {
            "documents": {
                "owner_dept": "TEXT NOT NULL DEFAULT ''",
                "acl_json": "TEXT NOT NULL DEFAULT '[]'",
                "status": "TEXT NOT NULL DEFAULT 'active'",
                "version": "INTEGER NOT NULL DEFAULT 1",
                "updated_at": "TEXT",
                "meta_json": "TEXT",
            },
            "chunks": {
                "level": "INTEGER NOT NULL DEFAULT 1",
                "parent_chunk_id": "TEXT NOT NULL DEFAULT ''",
            },
        }
        for table, cols in wanted.items():
            existing = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for name, decl in cols.items():
                if name not in existing:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    def close(self) -> None:
        if self._owns_conn:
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
        """批量入库；相同 doc_id 会覆盖旧版本（含切片、FTS5、向量）。

        若某个 doc 传入预构建的 ``chunks`` 列表（含 chunk_id/text/embed_text/
        level/parent_chunk_id/meta），则跳过 chunk_text 自动切分，直接向量化写入。
        """
        docs = list(docs)
        if not docs:
            return []

        prepared: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []
        for d in docs:
            doc_id = str(d["doc_id"])
            text = d.get("text", "")
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if d.get("chunks") is not None:
                chunks = [
                    {
                        "chunk_id": ch["chunk_id"],
                        "doc_id": doc_id,
                        "seq": ch.get("seq", idx),
                        "text": ch["text"],
                        "embed_text": ch.get("embed_text") or ch["text"],
                        "level": int(ch.get("level", 1)),
                        "parent_chunk_id": ch.get("parent_chunk_id", ""),
                        "fts_tokens": ch.get("fts_tokens") or tokenize_for_fts(ch["text"]),
                        "meta": ch.get("meta") or {},
                    }
                    for idx, ch in enumerate(d["chunks"])
                ]
            else:
                cks = chunk_text(
                    text,
                    doc_id,
                    chunk_size=d.get("chunk_size") or self.chunk_size,
                    overlap=self.overlap if d.get("overlap") is None else d["overlap"],
                    meta=d.get("meta") or {},
                )
                chunks = [
                    {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "seq": ch.seq,
                        "text": ch.text,
                        "embed_text": ch.text,
                        "level": 1,
                        "parent_chunk_id": "",
                        "fts_tokens": tokenize_for_fts(ch.text),
                        "meta": ch.meta,
                    }
                    for ch in cks
                ]
            prepared.append((d, content_hash, chunks))

        all_chunks = [ch for _, _, chs in prepared for ch in chs]
        vectors = self.embedder.embed([c["embed_text"] for c in all_chunks])
        vec_map = {c["chunk_id"]: vectors[i] for i, c in enumerate(all_chunks)}

        c = self.conn
        for d, content_hash, chunks in prepared:
            doc_id = str(d["doc_id"])
            self.delete_document(doc_id, commit=False)
            c.execute(
                """INSERT INTO documents
                   (doc_id, title, source, owner_dept, acl_json, lang, content_hash,
                    status, version, created_at, updated_at, meta_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?)""",
                (
                    doc_id,
                    d.get("title") or "",
                    d.get("source"),
                    d.get("owner_dept") or "",
                    json.dumps(d.get("acl") or [], ensure_ascii=False),
                    d.get("lang"),
                    content_hash,
                    datetime.now(timezone.utc).isoformat(),
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(d.get("meta") or {}, ensure_ascii=False),
                ),
            )
            self._write_chunks(chunks, vec_map)
        c.commit()
        return [len(chs) for _, _, chs in prepared]

    def _write_chunks(self, chunks: list[dict[str, Any]], vec_map: dict[str, Any]) -> None:
        c = self.conn
        for ch in chunks:
            c.execute(
                """INSERT OR REPLACE INTO chunks
                   (chunk_id, doc_id, seq, text, level, parent_chunk_id, fts_tokens, meta_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ch["chunk_id"], ch["doc_id"], ch["seq"], ch["text"],
                    ch.get("level", 1), ch.get("parent_chunk_id", ""),
                    ch["fts_tokens"], json.dumps(ch.get("meta") or {}, ensure_ascii=False),
                ),
            )
            c.execute(
                "INSERT OR REPLACE INTO chunks_fts (chunk_id, doc_id, fts_tokens) VALUES (?, ?, ?)",
                (ch["chunk_id"], ch["doc_id"], ch["fts_tokens"]),
            )
            c.execute(
                "INSERT OR REPLACE INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                (ch["chunk_id"], sqlite_vec.serialize_float32(np.asarray(vec_map[ch["chunk_id"]], dtype=np.float32))),
            )

    def add_prepared_chunks(
        self,
        doc_id: str,
        chunks: Iterable[dict[str, Any]],
        vectors: np.ndarray,
    ) -> None:
        """写入外部已构建好的分层切片与向量（供 agentic.storage.LocalStore 委托）。"""
        items = list(chunks)
        vec_map = {ch["chunk_id"]: vectors[i] for i, ch in enumerate(items)}
        self._write_chunks(items, vec_map)
        self.conn.commit()

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(chunk_ids)
        if not ids:
            return {}
        rows = self.conn.execute(
            "SELECT * FROM chunks WHERE chunk_id IN (%s)" % ",".join("?" * len(ids)), ids
        ).fetchall()
        return {r["chunk_id"]: dict(r) for r in rows}

    def get_parent_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if not row or not row["parent_chunk_id"]:
            return None
        parent = self.conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (row["parent_chunk_id"],)
        ).fetchone()
        return dict(parent) if parent else None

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
            (sqlite_vec.serialize_float32(np.asarray(qvec, dtype=np.float32)), top_k),
        ).fetchall()
        # 归一化向量：L2^2 = 2 - 2*cos => cos = 1 - distance^2 / 2
        return [(r["chunk_id"], 1.0 - float(r["distance"]) ** 2 / 2.0) for r in rows]

    def search_candidates(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        candidate_k: int = 40,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """双路召回 + RRF 融合，返回带双路 rank 的候选（供上层精排/扩召回）。

        这是 RRF 融合的唯一实现；search() 与 agentic.HybridRetriever 均复用它。
        """
        if mode not in ("hybrid", "fts", "vector"):
            raise ValueError(f"unknown mode: {mode}")
        fts_hits = self.search_fts(query, candidate_k) if mode in ("hybrid", "fts") else []
        vec_hits = self.search_vector(query, candidate_k) if mode in ("hybrid", "vector") else []

        fused: dict[str, float] = {}
        fts_rank: dict[str, int] = {}
        vec_rank: dict[str, int] = {}
        for rank, (cid, _) in enumerate(fts_hits, 1):
            fts_rank[cid] = rank
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (cid, _) in enumerate(vec_hits, 1):
            vec_rank[cid] = rank
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:candidate_k]
        if not ordered:
            return []
        chunks = self.get_chunks([cid for cid, _ in ordered])
        results: list[SearchResult] = []
        for cid, score in ordered:
            row = chunks.get(cid)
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
                    level=int(row["level"]),
                    parent_chunk_id=row["parent_chunk_id"],
                    meta=json.loads(row["meta_json"] or "{}"),
                )
            )
        return results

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
        candidate_k = max(candidate_k, top_k * 2)
        return self.search_candidates(
            query, mode=mode, candidate_k=candidate_k, rrf_k=rrf_k
        )[:top_k]

    def stats(self) -> dict[str, Any]:
        c = self.conn
        return {
            "db_path": str(self.db_path),
            "documents": c.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "chunks": c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "fts_rows": c.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0],
            "vec_rows": c.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0],
            "embed_model": self._embedder.model_name if self._embedder else None,
            "dim": self.dim,
        }
