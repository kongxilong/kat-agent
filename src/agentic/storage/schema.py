# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""单 SQLite 文件的完整表结构。

同一个 .db 文件按前缀/职责划分，模拟两套系统：
  - Redis mock（cache_* 表）：精准 KV 缓存、向量语义缓存，均带 TTL。
  - MySQL mock（业务表）：会话、轮次、知识文档、分层切片、入库任务、长期记忆、
    离线整理日志、工具审计。

同时内嵌 FTS5 与 sqlite-vec 虚拟表，让 knowledge 模块在同一库内完成混合检索。
每张表的字段与用途见 TABLE_DOCS，docs/agentic_rag.md 会直接引用。
"""

from __future__ import annotations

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
        "columns": "id(PK), conversation_id, role, content, intent, rewritten_query, cache_hit, latency_ms, meta_json, created_at",
        "usage": "记录每轮原始输入/回答、意图分类、改写结果、缓存命中与耗时，供多轮改写和审计。",
    },
    "documents": {
        "role": "MySQL mock · 知识文档台账",
        "columns": "doc_id(PK), title, source, owner_dept, acl_json, lang, content_hash, status, version, created_at, updated_at",
        "usage": "保存知识文档元数据与权限(ACL)；内容哈希用于分钟级增量判重。",
    },
    "doc_chunks": {
        "role": "MySQL mock · 分层切片正文",
        "columns": "chunk_id(PK), doc_id, seq, text, level, parent_chunk_id, fts_tokens, meta_json",
        "usage": "保存分层切片(level 0=父块/1=子块)与 jieba 预分词；Small-to-Big 通过 parent_chunk_id 扩召回。",
    },
    "chunk_fts": {
        "role": "检索 · FTS5 倒排索引",
        "columns": "chunk_id UNINDEXED, doc_id UNINDEXED, fts_tokens, tokenize='unicode61'",
        "usage": "BM25 关键词召回，与 doc_chunks.fts_tokens 保持同一分词口径。",
    },
    "chunk_vec": {
        "role": "检索 · sqlite-vec 向量索引",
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
        "columns": "memory_id(PK), user_id, conversation_id, content, kind, importance, stability, difficulty, elapsed_days, last_review_at, next_review_at, repetition, retrievability, source, meta_json, created_at",
        "usage": "艾宾浩斯模型：retrain/repetition/stability/difficulty 决定记忆可提取度与下次复习时间。",
    },
    "maintenance_log": {
        "role": "MySQL mock · 离线整理日志",
        "columns": "id(PK), action, affected, details_json, created_at",
        "usage": "记录记忆合并、遗忘淘汰、缓存清理等离线作业。",
    },
    "tool_audit": {
        "role": "MySQL mock · 工具调用审计",
        "columns": "id(PK), tool_name, arguments_json, result_summary, success, retries, latency_ms, created_at",
        "usage": "记录每次 Tool Calling 的参数、重试次数与耗时，用于稳定性观测。",
    },
}


def ddl(dim: int = 512) -> str:
    return f"""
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

    -- ===== MySQL mock：知识文档与分层切片 =====
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT '',
        owner_dept TEXT NOT NULL DEFAULT '',
        acl_json TEXT NOT NULL DEFAULT '[]',
        lang TEXT NOT NULL DEFAULT '',
        content_hash TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'active',
        version INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS doc_chunks (
        chunk_id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        text TEXT NOT NULL,
        level INTEGER NOT NULL DEFAULT 1,
        parent_chunk_id TEXT NOT NULL DEFAULT '',
        fts_tokens TEXT NOT NULL DEFAULT '',
        meta_json TEXT NOT NULL DEFAULT '{{}}'
    );
    CREATE INDEX IF NOT EXISTS idx_chunks_doc ON doc_chunks(doc_id);
    CREATE INDEX IF NOT EXISTS idx_chunks_parent ON doc_chunks(parent_chunk_id);
    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
        chunk_id UNINDEXED, doc_id UNINDEXED, fts_tokens, tokenize='unicode61'
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vec USING vec0(
        chunk_id TEXT PRIMARY KEY, embedding float[{dim}]
    );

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
        tool_name TEXT NOT NULL,
        arguments_json TEXT NOT NULL DEFAULT '{{}}',
        result_summary TEXT NOT NULL DEFAULT '',
        success INTEGER NOT NULL DEFAULT 1,
        retries INTEGER NOT NULL DEFAULT 0,
        latency_ms REAL NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    );
    """
