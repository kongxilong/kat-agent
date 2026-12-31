# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""单 SQLite 文件的完整表结构。

同一个 .db 文件按前缀/职责划分，模拟两套系统：
  - Redis mock（cache_* 表）：精准 KV 缓存、向量语义缓存，均带 TTL。
  - MySQL mock（业务表）：会话、轮次、知识文档、分层切片、入库任务、长期记忆、
    离线整理日志、工具审计。

检索相关表（documents / chunks / chunks_fts / chunks_vec）直接复用
..retrieval.store.ddl()，作为全项目唯一的检索底座；本文件只维护业务表。
每张表的字段与用途见 TABLE_DOCS，docs/agentic_rag/02-storage-schema.md 会直接引用。
"""

from __future__ import annotations

from ..retrieval.store import ddl as retrieval_ddl

TABLE_DOCS: dict[str, dict[str, str]] = {
    "cache_kv": {
        "role": "Redis mock · 精准语义缓存",
        "columns": "cache_key(PK), value, expires_at, created_at",
        "usage": "query 归一化哈希 -> 已生成的答案；命中直接返回，免于调用 Agent。",
    },
    "cache_vec": {
        "role": "Redis mock · 向量语义缓存索引",
        "columns": "id(PK), embedding float[dim]",
        "usage": "存 query 向量，用 vec0 余弦 KNN 找相似历史问题。",
    },
    "cache_vec_meta": {
        "role": "Redis mock · 向量语义缓存元数据",
        "columns": "id(PK), query, query_hash, answer, hits_json, expires_at, created_at",
        "usage": "与 cache_vec.id 对齐，相似度超过阈值且未过期时复用答案。",
    },
    "conversations": {
        "role": "MySQL mock · 会话主表",
        "columns": "id(PK), user_id, title, status, created_at, updated_at",
        "usage": "一次多轮对话的唯一标识，关联 turns 与 memories。",
    },
    "turns": {
        "role": "MySQL mock · 对话轮次流水",
        "columns": "id(PK), conversation_id, session_id, request_id, role, content, intent, rewritten_query, cache_hit, latency_ms, meta_json, created_at",
        "usage": "记录每轮原始输入/回答、所属会话/请求 ID、意图分类、改写结果、缓存命中与耗时，供多轮改写和审计。",
    },
    "handoff_tickets": {
        "role": "MySQL mock · 转人工工单记录",
        "columns": "id(PK), ticket_id(UNIQUE), session_id, conversation_id, request_id, user_id, question, reason, status, meta_json, created_at",
        "usage": "独立记录用户转人工的场景与工单信息（意图转人工 / 模型调用 create_ticket），不写入 turns 短期记忆。",
    },
    "documents": {
        "role": "MySQL mock · 知识文档台账",
        "columns": "doc_id(PK), title, source, owner_dept, acl_json, lang, content_hash, status, version, created_at, updated_at",
        "usage": "保存知识文档元数据与权限(ACL)；内容哈希用于分钟级增量判重。",
    },
    "chunks": {
        "role": "检索底座 · 分层切片正文（复用 ..retrieval）",
        "columns": "chunk_id(PK), doc_id, seq, text, level, parent_chunk_id, fts_tokens, meta_json",
        "usage": "保存分层切片(level 0=父块/1=子块)与 jieba 预分词；Small-to-Big 通过 parent_chunk_id 扩召回。",
    },
    "chunks_fts": {
        "role": "检索底座 · FTS5 倒排索引（复用 ..retrieval）",
        "columns": "chunk_id UNINDEXED, doc_id UNINDEXED, fts_tokens, tokenize='unicode61'",
        "usage": "BM25 关键词召回，与 chunks.fts_tokens 保持同一分词口径。",
    },
    "chunks_vec": {
        "role": "检索底座 · sqlite-vec 向量索引（复用 ..retrieval）",
        "columns": "chunk_id TEXT PRIMARY KEY, embedding float[dim]",
        "usage": "chunk 向量的余弦 KNN 召回。",
    },
    "ingest_jobs": {
        "role": "MySQL mock · 离线入库任务记录",
        "columns": "job_id(PK), mode, status, docs_added, docs_updated, docs_deleted, error, started_at, finished_at",
        "usage": "记录 T+1 全量 / 分钟级增量任务的执行结果。",
    },
    "memories": {
        "role": "MySQL mock · 长期记忆与艾宾浩斯保鲜",
        "columns": "memory_id(PK), user_id, conversation_id, content, kind, importance, stability, difficulty, elapsed_days, last_review_at, next_review_at, repetition, retrievability, source, cited_count, last_cited_at, meta_json, created_at",
        "usage": "艾宾浩斯模型：retrain/repetition/stability/difficulty 决定记忆可提取度与下次复习时间。",
    },
    "maintenance_log": {
        "role": "MySQL mock · 离线整理日志",
        "columns": "id(PK), action, affected, details_json, created_at",
        "usage": "记录记忆合并、遗忘淘汰、缓存清理等离线作业。",
    },
    "tool_audit": {
        "role": "MySQL mock · 工具调用审计",
        "columns": "id(PK), session_id, conversation_id, request_id, tool_name, arguments_json, result_summary, success, retries, latency_ms, created_at",
        "usage": "记录每次 Tool Calling 的会话/请求 ID、参数、重试次数与耗时，可与运行日志按 request_id 关联。",
    },
}


def ddl(dim: int = 512) -> str:
    # 检索相关表（documents / chunks / chunks_fts / chunks_vec）统一由底座提供
    return retrieval_ddl(dim) + f"""
    -- ===== Redis mock：精准 + 向量语义缓存 =====
    CREATE TABLE IF NOT EXISTS cache_kv (
        cache_key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        expires_at REAL NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS cache_vec USING vec0(
        id INTEGER PRIMARY KEY, embedding float[{dim}]
    );
    CREATE TABLE IF NOT EXISTS cache_vec_meta (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query TEXT NOT NULL,
        query_hash TEXT NOT NULL,
        answer TEXT NOT NULL,
        hits_json TEXT NOT NULL DEFAULT '[]',
        expires_at REAL NOT NULL,
        created_at TEXT NOT NULL
    );

    -- ===== MySQL mock：会话与轮次 =====
    CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL DEFAULT 'default',
        title TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS turns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL,
        session_id TEXT NOT NULL DEFAULT '',
        request_id TEXT NOT NULL DEFAULT '',
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        intent TEXT NOT NULL DEFAULT '',
        rewritten_query TEXT NOT NULL DEFAULT '',
        cache_hit TEXT NOT NULL DEFAULT '',
        latency_ms REAL NOT NULL DEFAULT 0,
        meta_json TEXT NOT NULL DEFAULT '{{}}',
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_turns_conv ON turns(conversation_id, id);
    CREATE TABLE IF NOT EXISTS handoff_tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticket_id TEXT NOT NULL UNIQUE,
        session_id TEXT NOT NULL DEFAULT '',
        conversation_id TEXT NOT NULL DEFAULT '',
        request_id TEXT NOT NULL DEFAULT '',
        user_id TEXT NOT NULL DEFAULT 'default',
        question TEXT NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'open',
        meta_json TEXT NOT NULL DEFAULT '{{}}',
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_handoff_tickets_session ON handoff_tickets(session_id);
    CREATE INDEX IF NOT EXISTS idx_handoff_tickets_request ON handoff_tickets(request_id);
    CREATE INDEX IF NOT EXISTS idx_handoff_tickets_conv ON handoff_tickets(conversation_id);

    -- ===== MySQL mock：任务 / 记忆 / 日志 =====
    CREATE TABLE IF NOT EXISTS ingest_jobs (
        job_id TEXT PRIMARY KEY,
        mode TEXT NOT NULL,
        status TEXT NOT NULL,
        docs_added INTEGER NOT NULL DEFAULT 0,
        docs_updated INTEGER NOT NULL DEFAULT 0,
        docs_deleted INTEGER NOT NULL DEFAULT 0,
        error TEXT NOT NULL DEFAULT '',
        started_at TEXT NOT NULL,
        finished_at TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE IF NOT EXISTS memories (
        memory_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL DEFAULT 'default',
        conversation_id TEXT NOT NULL DEFAULT '',
        content TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'fact',
        importance REAL NOT NULL DEFAULT 0.5,
        stability REAL NOT NULL DEFAULT 1.0,
        difficulty REAL NOT NULL DEFAULT 0.3,
        elapsed_days REAL NOT NULL DEFAULT 0,
        last_review_at TEXT NOT NULL,
        next_review_at TEXT NOT NULL,
        repetition INTEGER NOT NULL DEFAULT 0,
        retrievability REAL NOT NULL DEFAULT 1.0,
        source TEXT NOT NULL DEFAULT '',
        cited_count INTEGER NOT NULL DEFAULT 0,
        last_cited_at TEXT NOT NULL DEFAULT '',
        meta_json TEXT NOT NULL DEFAULT '{{}}',
        created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id, retrievability);
    CREATE TABLE IF NOT EXISTS maintenance_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT NOT NULL,
        affected INTEGER NOT NULL DEFAULT 0,
        details_json TEXT NOT NULL DEFAULT '{{}}',
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS tool_audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL DEFAULT '',
        conversation_id TEXT NOT NULL DEFAULT '',
        request_id TEXT NOT NULL DEFAULT '',
        tool_name TEXT NOT NULL,
        arguments_json TEXT NOT NULL DEFAULT '{{}}',
        result_summary TEXT NOT NULL DEFAULT '',
        success INTEGER NOT NULL DEFAULT 1,
        retries INTEGER NOT NULL DEFAULT 0,
        latency_ms REAL NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    );
    """
