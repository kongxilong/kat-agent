# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""单 SQLite 存储：Redis mock（KV/TTL/语义缓存）+ MySQL mock（业务表）+ 混合检索索引。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import sqlite_vec

from ..db_log import wrap_sqlite_connection
from ..retrieval.store import HybridStore
from ..thread_safe import LockedMethodsMixin, shared_lock
from .schema import ddl


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_query(text: str) -> str:
    return "".join(text.lower().split())


def query_hash(text: str) -> str:
    return hashlib.sha256(normalize_query(text).encode("utf-8")).hexdigest()


class LocalStore(LockedMethodsMixin):
    """本地存储；支持 with 语句自动关闭，且允许并发工具跨线程安全访问。"""

    def __init__(self, db_path: str | Path, dim: int = 512):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._store_lock = shared_lock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)
        self.conn = wrap_sqlite_connection(self.conn, db="agentic", db_path=str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(ddl(dim))
        self.conn.commit()
        self._migrate_trace_columns()
        # 统一检索底座：共享同一连接与线程锁，检索表由 ..retrieval.store.ddl 建好
        self.hybrid = HybridStore(conn=self.conn, dim=dim, lock=self._store_lock)

    def _migrate_trace_columns(self) -> None:
        """为旧库补齐 session_id / request_id 追踪列与索引（幂等）。"""
        additions = {
            "turns": {
                "session_id": "TEXT NOT NULL DEFAULT ''",
                "request_id": "TEXT NOT NULL DEFAULT ''",
            },
            "tool_audit": {
                "session_id": "TEXT NOT NULL DEFAULT ''",
                "conversation_id": "TEXT NOT NULL DEFAULT ''",
                "request_id": "TEXT NOT NULL DEFAULT ''",
            },
            "memories": {
                "cited_count": "INTEGER NOT NULL DEFAULT 0",
                "last_cited_at": "TEXT NOT NULL DEFAULT ''",
            },
        }
        for table, cols in additions.items():
            existing = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for col, decl in cols.items():
                if col not in existing:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        self.conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, id);
            CREATE INDEX IF NOT EXISTS idx_turns_request ON turns(request_id);
            CREATE INDEX IF NOT EXISTS idx_tool_audit_request ON tool_audit(request_id);
        """)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "LocalStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ---------- Redis mock：精准 KV 缓存 ----------
    def cache_get(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT value, expires_at FROM cache_kv WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] < time.time():
            self.conn.execute("DELETE FROM cache_kv WHERE cache_key = ?", (key,))
            self.conn.commit()
            return None
        return row["value"]

    def cache_set(self, key: str, value: str, ttl: int = 1800) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cache_kv (cache_key, value, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (key, value, time.time() + ttl, now_iso()),
        )
        self.conn.commit()

    def cache_delete(self, key: str) -> None:
        self.conn.execute("DELETE FROM cache_kv WHERE cache_key = ?", (key,))
        self.conn.commit()

    def cache_clear(self) -> None:
        self.conn.executescript(
            "DELETE FROM cache_kv; DELETE FROM cache_vec; DELETE FROM cache_vec_meta;"
        )
        self.conn.commit()

    # ---------- Redis mock：向量语义缓存 ----------
    def semantic_cache_lookup(
        self, query: str, query_vec: np.ndarray, threshold: float = 0.92
    ) -> dict[str, Any] | None:
        blob = sqlite_vec.serialize_float32(np.asarray(query_vec, dtype=np.float32))
        rows = self.conn.execute(
            """SELECT m.id, m.query, m.answer, m.hits_json, m.expires_at, v.distance
               FROM cache_vec v JOIN cache_vec_meta m ON m.id = v.id
               WHERE v.embedding MATCH ? AND k = 10 ORDER BY v.distance""",
            (blob,),
        ).fetchall()
        now = time.time()
        for r in rows:
            if r["expires_at"] < now:
                continue
            # 归一化向量：L2^2 = 2 - 2*cos
            sim = 1.0 - float(r["distance"]) ** 2 / 2.0
            if sim >= threshold:
                return {
                    "id": r["id"],
                    "query": r["query"],
                    "answer": r["answer"],
                    "hits": json.loads(r["hits_json"] or "[]"),
                    "similarity": round(sim, 4),
                }
        return None

    def semantic_cache_put(
        self, query: str, query_vec: np.ndarray, answer: str, ttl: int = 1800,
        hits: list[dict[str, Any]] | None = None,
    ) -> int:
        blob = sqlite_vec.serialize_float32(np.asarray(query_vec, dtype=np.float32))
        cur = self.conn.execute(
            """INSERT INTO cache_vec_meta (query, query_hash, answer, hits_json, expires_at, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                query,
                query_hash(query),
                answer,
                json.dumps(hits or [], ensure_ascii=False),
                time.time() + ttl,
                now_iso(),
            ),
        )
        cid = cur.lastrowid
        self.conn.execute(
            "INSERT INTO cache_vec (id, embedding) VALUES (?, ?)", (cid, blob)
        )
        self.conn.commit()
        return cid

    def semantic_cache_cleanup(self) -> int:
        expired = [
            r[0]
            for r in self.conn.execute(
                "SELECT id FROM cache_vec_meta WHERE expires_at < ?", (time.time(),)
            )
        ]
        for cid in expired:
            self.conn.execute("DELETE FROM cache_vec WHERE id = ?", (cid,))
            self.conn.execute("DELETE FROM cache_vec_meta WHERE id = ?", (cid,))
        self.conn.commit()
        return len(expired)

    # ---------- MySQL mock：会话与轮次 ----------
    def upsert_conversation(self, conv_id: str, user_id: str = "default", title: str = "") -> None:
        ts = now_iso()
        self.conn.execute(
            """INSERT INTO conversations (id, user_id, title, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at""",
            (conv_id, user_id, title, ts, ts),
        )
        self.conn.commit()

    def get_conversation(self, conv_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        return dict(row) if row else None

    def add_turn(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        session_id: str = "",
        request_id: str = "",
        intent: str = "",
        rewritten_query: str = "",
        cache_hit: str = "",
        latency_ms: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> int:
        self.upsert_conversation(conversation_id)
        cur = self.conn.execute(
            """INSERT INTO turns (conversation_id, session_id, request_id, role, content,
               intent, rewritten_query, cache_hit, latency_ms, meta_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                conversation_id, session_id, request_id, role, content,
                intent, rewritten_query, cache_hit,
                latency_ms, json.dumps(meta or {}, ensure_ascii=False), now_iso(),
            ),
        )
        self.conn.commit()
        return cur.lastrowid

    def add_exchange(
        self,
        conversation_id: str,
        query: str,
        answer: str,
        *,
        session_id: str = "",
        request_id: str = "",
        intent: str = "",
        rewritten_query: str = "",
        cache_hit: str = "",
        latency_ms: float = 0.0,
        user_meta: dict[str, Any] | None = None,
        assistant_meta: dict[str, Any] | None = None,
    ) -> tuple[int, int]:
        """在一次事务中写入完整一轮对话：先 user 问题，再 assistant 回答。

        仅在整轮问题得到最终答案后调用，保证：
        - ``turns`` 中 user 轮次 id 小于 assistant 轮次，历史顺序为「问 -> 答」；
        - 会话 upsert 与两条轮次同一事务提交，任一步失败全部回滚，不产生半轮记录。
        返回 ``(user_turn_id, assistant_turn_id)``。
        """
        ts = now_iso()
        with self.conn:
            self.conn.execute(
                """INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at""",
                (conversation_id, "default", "", ts, ts),
            )
            user_cur = self.conn.execute(
                """INSERT INTO turns (conversation_id, session_id, request_id, role, content,
                   intent, rewritten_query, cache_hit, latency_ms, meta_json, created_at)
                   VALUES (?, ?, ?, 'user', ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conversation_id, session_id, request_id, query,
                    intent, rewritten_query, cache_hit, latency_ms,
                    json.dumps(user_meta or {}, ensure_ascii=False), ts,
                ),
            )
            assistant_cur = self.conn.execute(
                """INSERT INTO turns (conversation_id, session_id, request_id, role, content,
                   intent, rewritten_query, cache_hit, latency_ms, meta_json, created_at)
                   VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conversation_id, session_id, request_id, answer,
                    intent, rewritten_query, cache_hit, 0.0,
                    json.dumps(assistant_meta or {}, ensure_ascii=False), ts,
                ),
            )
        return int(user_cur.lastrowid), int(assistant_cur.lastrowid)

    def get_turns(
        self, conversation_id: str, limit: int | None = None, role: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM turns WHERE conversation_id = ?"
        params: list[Any] = [conversation_id]
        if role:
            sql += " AND role = ?"
            params.append(role)
        sql += " ORDER BY id"
        if limit:
            sql += " DESC LIMIT ?"
            params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        result = [dict(r) for r in rows]
        return list(reversed(result)) if limit else result

    def get_turns_by_request(self, request_id: str) -> list[dict[str, Any]]:
        """按请求 ID 取出该次请求产生的全部轮次（通常为用户输入 + 回答）。"""
        rows = self.conn.execute(
            "SELECT * FROM turns WHERE request_id = ? ORDER BY id", (request_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def list_sessions(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """汇总 SQLite 记忆库中的会话（conversations / turns / memories / tool_audit）。

        以 ``session_id`` 为主键，通过 ``conversation_id`` 关联业务会话与长期记忆；
        缺 session_id 的历史轮次用 conversation_id 兜底，按最近活跃时间倒序返回。
        每条记录含 session_id、conversation_id、title、user_id、turn_count、
        memory_count、tool_count、created_at、updated_at。
        """
        sessions: dict[str, dict[str, Any]] = {}
        by_conv: dict[str, dict[str, Any]] = {}

        def entry(sid: str, conv: str = "") -> dict[str, Any]:
            key = sid or conv
            if key not in sessions:
                sessions[key] = {
                    "session_id": key,
                    "conversation_id": conv or key,
                    "title": "",
                    "user_id": "",
                    "turn_count": 0,
                    "memory_count": 0,
                    "tool_count": 0,
                    "created_at": "",
                    "updated_at": "",
                }
            item = sessions[key]
            if conv and item["conversation_id"] in ("", item["session_id"]):
                item["conversation_id"] = conv
            by_conv.setdefault(item["conversation_id"], item)
            return item

        allowed_convs: set[str] | None = None
        if user_id:
            allowed_convs = {
                r[0] for r in self.conn.execute(
                    "SELECT id FROM conversations WHERE user_id = ?", (user_id,)
                )
            } | {
                r[0] for r in self.conn.execute(
                    "SELECT DISTINCT conversation_id FROM memories WHERE user_id = ?", (user_id,)
                )
            }
            if not allowed_convs:
                return []

        # 1) 轮次流水：最直接的 session_id <-> conversation_id 映射与轮次统计
        for r in self.conn.execute(
            """SELECT session_id, conversation_id, COUNT(*) AS cnt,
                      MIN(created_at) AS created_at, MAX(created_at) AS updated_at
               FROM turns GROUP BY session_id, conversation_id"""
        ):
            conv = r["conversation_id"] or ""
            if allowed_convs is not None and conv not in allowed_convs:
                continue
            sid = r["session_id"] or conv
            if not sid:
                continue
            item = entry(sid, conv)
            item["turn_count"] += int(r["cnt"])
            created = r["created_at"] or ""
            if created and (not item["created_at"] or created < item["created_at"]):
                item["created_at"] = created
            item["updated_at"] = max(item["updated_at"], r["updated_at"] or "")

        # 2) 会话主表：补标题、用户与更新时间（含尚无轮次的空会话）
        for r in self.conn.execute("SELECT * FROM conversations"):
            if allowed_convs is not None and r["id"] not in allowed_convs:
                continue
            item = by_conv.get(r["id"]) or entry(r["id"], r["id"])
            item["title"] = r["title"] or ""
            item["user_id"] = r["user_id"] or ""
            item["created_at"] = r["created_at"] or item["created_at"]
            item["updated_at"] = max(item["updated_at"], r["updated_at"] or "")

        # 3) 长期记忆：统计每个 conversation_id 的记忆条数，独立记忆也纳入
        for r in self.conn.execute(
            """SELECT conversation_id, user_id, COUNT(*) AS cnt, MAX(created_at) AS updated_at
               FROM memories GROUP BY conversation_id, user_id"""
        ):
            conv = r["conversation_id"] or ""
            if not conv or (allowed_convs is not None and conv not in allowed_convs):
                continue
            item = by_conv.get(conv) or entry(conv, conv)
            item["memory_count"] += int(r["cnt"])
            item["user_id"] = item["user_id"] or (r["user_id"] or "")
            item["updated_at"] = max(item["updated_at"], r["updated_at"] or "")

        # 4) 工具审计：补齐有工具调用但未落轮次的 session
        for r in self.conn.execute(
            """SELECT session_id, conversation_id, COUNT(*) AS cnt, MAX(created_at) AS updated_at
               FROM tool_audit WHERE session_id != '' GROUP BY session_id, conversation_id"""
        ):
            sid = r["session_id"]
            conv = r["conversation_id"] or ""
            if allowed_convs is not None and conv and conv not in allowed_convs:
                continue
            item = entry(sid, conv)
            item["tool_count"] += int(r["cnt"])
            if conv:
                item["conversation_id"] = conv
            item["updated_at"] = max(item["updated_at"], r["updated_at"] or "")

        return sorted(
            sessions.values(),
            key=lambda x: (x["updated_at"], x["created_at"], x["session_id"]),
            reverse=True,
        )

    # ---------- MySQL mock：知识文档与切片 ----------
    def upsert_document(
        self,
        doc_id: str,
        *,
        title: str = "",
        source: str = "",
        owner_dept: str = "",
        acl: list[str] | None = None,
        lang: str = "",
        content_hash: str = "",
    ) -> None:
        ts = now_iso()
        self.conn.execute(
            """INSERT INTO documents (doc_id, title, source, owner_dept, acl_json, lang,
               content_hash, status, version, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'active', 1, ?, ?)
               ON CONFLICT(doc_id) DO UPDATE SET
                 title=excluded.title, source=excluded.source, owner_dept=excluded.owner_dept,
                 acl_json=excluded.acl_json, lang=excluded.lang,
                 content_hash=excluded.content_hash, version=documents.version+1,
                 updated_at=excluded.updated_at""",
            (
                doc_id, title, source, owner_dept,
                json.dumps(acl or [], ensure_ascii=False), lang, content_hash, ts, ts,
            ),
        )
        self.conn.commit()

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def list_documents(self, dept: str | None = None) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM documents ORDER BY updated_at DESC").fetchall()
        docs = [dict(r) for r in rows]
        if dept:
            docs = [d for d in docs if dept in json.loads(d["acl_json"] or "[]") or d["owner_dept"] == dept]
        return docs

    def delete_document(self, doc_id: str) -> None:
        self.hybrid.delete_document(doc_id)

    def add_chunks(
        self, chunks: Iterable[dict[str, Any]], vectors: np.ndarray
    ) -> None:
        """委托统一检索底座写入分层切片与向量。"""
        items = list(chunks)
        if not items:
            return
        for ch in items:
            ch.setdefault("fts_tokens", "")
        self.hybrid.add_prepared_chunks(items[0]["doc_id"], items, vectors)

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        return self.hybrid.get_chunks(chunk_ids)

    def get_parent_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        return self.hybrid.get_parent_chunk(chunk_id)

    # ---------- MySQL mock：任务 / 记忆 / 日志 ----------
    def start_job(self, job_id: str, mode: str) -> None:
        self.conn.execute(
            """INSERT INTO ingest_jobs (job_id, mode, status, started_at)
               VALUES (?, ?, 'running', ?)""",
            (job_id, mode, now_iso()),
        )
        self.conn.commit()

    def finish_job(
        self, job_id: str, *, added: int = 0, updated: int = 0, deleted: int = 0,
        error: str = "", status: str = "done",
    ) -> None:
        self.conn.execute(
            """UPDATE ingest_jobs SET status=?, docs_added=?, docs_updated=?,
               docs_deleted=?, error=?, finished_at=? WHERE job_id=?""",
            (status, added, updated, deleted, error, now_iso(), job_id),
        )
        self.conn.commit()

    def upsert_memory(self, mem: dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT INTO memories (memory_id, user_id, conversation_id, content, kind,
               importance, stability, difficulty, elapsed_days, last_review_at,
               next_review_at, repetition, retrievability, source, cited_count,
               last_cited_at, meta_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(memory_id) DO UPDATE SET
                 content=excluded.content, importance=excluded.importance,
                 stability=excluded.stability, difficulty=excluded.difficulty,
                 elapsed_days=excluded.elapsed_days, last_review_at=excluded.last_review_at,
                 next_review_at=excluded.next_review_at, repetition=excluded.repetition,
                 retrievability=excluded.retrievability""",
            (
                mem["memory_id"], mem.get("user_id", "default"),
                mem.get("conversation_id", ""), mem["content"],
                mem.get("kind", "fact"), mem.get("importance", 0.5),
                mem.get("stability", 1.0), mem.get("difficulty", 0.3),
                mem.get("elapsed_days", 0.0), mem.get("last_review_at", now_iso()),
                mem.get("next_review_at", now_iso()), mem.get("repetition", 0),
                mem.get("retrievability", 1.0), mem.get("source", ""),
                int(mem.get("cited_count", 0) or 0), str(mem.get("last_cited_at", "") or ""),
                json.dumps(mem.get("meta") or {}, ensure_ascii=False),
                mem.get("created_at", now_iso()),
            ),
        )
        self.conn.commit()

    def mark_memories_cited(
        self, memory_ids: Iterable[str], *, cited_at: str = ""
    ) -> int:
        """记录记忆被引用：cited_count + 1，并更新最近被引用时间。"""
        ids = list(dict.fromkeys(str(mid) for mid in memory_ids if mid))
        if not ids:
            return 0
        ts = cited_at or now_iso()
        with self.conn:
            self.conn.executemany(
                """UPDATE memories
                   SET cited_count = cited_count + 1, last_cited_at = ?
                   WHERE memory_id = ?""",
                [(ts, mid) for mid in ids],
            )
        return len(ids)

    def list_memories(
        self, user_id: str = "default", min_retrievability: float = 0.0,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM memories WHERE user_id = ? AND retrievability >= ?"
        params: list[Any] = [user_id, min_retrievability]
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY retrievability DESC, importance DESC"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def delete_memory(self, memory_id: str) -> None:
        self.conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
        self.conn.commit()

    def log_maintenance(self, action: str, affected: int = 0, details: dict[str, Any] | None = None) -> None:
        self.conn.execute(
            "INSERT INTO maintenance_log (action, affected, details_json, created_at) VALUES (?, ?, ?, ?)",
            (action, affected, json.dumps(details or {}, ensure_ascii=False), now_iso()),
        )
        self.conn.commit()

    def log_tool_call(
        self, tool_name: str, arguments: dict[str, Any], result: Any,
        *, success: bool = True, retries: int = 0, latency_ms: float = 0.0,
        session_id: str = "", conversation_id: str = "", request_id: str = "",
    ) -> None:
        summary = str(result)
        if len(summary) > 500:
            summary = summary[:500] + "..."
        self.conn.execute(
            """INSERT INTO tool_audit (session_id, conversation_id, request_id,
               tool_name, arguments_json, result_summary, success, retries, latency_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, conversation_id, request_id,
                tool_name, json.dumps(arguments, ensure_ascii=False), summary,
                1 if success else 0, retries, latency_ms, now_iso(),
            ),
        )
        self.conn.commit()

    def get_tool_audit_by_request(self, request_id: str) -> list[dict[str, Any]]:
        """按请求 ID 取出该次请求的工具审计记录。"""
        rows = self.conn.execute(
            "SELECT * FROM tool_audit WHERE request_id = ? ORDER BY id", (request_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------- MySQL mock：转人工工单 ----------
    def add_handoff_ticket(
        self,
        ticket_id: str,
        question: str,
        *,
        user_id: str = "default",
        session_id: str = "",
        conversation_id: str = "",
        request_id: str = "",
        reason: str = "",
        status: str = "open",
        meta: dict[str, Any] | None = None,
    ) -> int:
        """记录一次转人工工单（独立表，不写入 turns 短期记忆）。"""
        cur = self.conn.execute(
            """INSERT INTO handoff_tickets (ticket_id, session_id, conversation_id,
               request_id, user_id, question, reason, status, meta_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                ticket_id, session_id, conversation_id, request_id, user_id,
                question, reason, status,
                json.dumps(meta or {}, ensure_ascii=False), now_iso(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_handoff_tickets(
        self,
        *,
        session_id: str = "",
        request_id: str = "",
        conversation_id: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM handoff_tickets"
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("session_id", session_id),
            ("request_id", request_id),
            ("conversation_id", conversation_id),
        ):
            if value:
                clauses.append(f"{column} = ?")
                params.append(value)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def stats(self) -> dict[str, Any]:
        tables = [
            "cache_kv", "cache_vec_meta", "conversations", "turns", "handoff_tickets",
            "documents", "chunks", "ingest_jobs", "memories", "maintenance_log", "tool_audit",
        ]
        out = {"db_path": str(self.db_path), "dim": self.dim}
        for t in tables:
            out[t] = self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return out
