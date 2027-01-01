# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""离线知识 Dump 链路：权限校验 -> 分层切片 -> HyDE 增强 -> T+1 全量 / 分钟级增量。

复用 ..retrieval 统一检索底座的 chunk_text / tokenize_for_fts / LocalEmbedder
与 HybridStore（共享 LocalStore 连接），产物落入 documents / chunks /
chunks_fts / chunks_vec / ingest_jobs。
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..config import AgenticConfig
from ..llm import ChatModel, LLMResponse, create_chat_model
from ..observability import emit
from ..prompts import prompt_loader
from ..storage import LocalStore, now_iso
from ..retrieval.chunker import chunk_text
from ..retrieval.embedder import LocalEmbedder
from ..retrieval.tokenizer import tokenize_for_fts

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    job_id: str
    mode: str
    added: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0
    chunks: int = 0
    error: str = ""


class KnowledgeIngestor:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        store: LocalStore | None = None,
        embedder: LocalEmbedder | None = None,
        llm: ChatModel | None = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.store = store or LocalStore(self.cfg.db_path, dim=self.cfg.embed_dim)
        self.embedder = embedder or LocalEmbedder(self.cfg.embed_model, self.cfg.embed_dim)
        self.llm = llm or create_chat_model(self.cfg.llm)

    def check_permission(self, doc: dict[str, Any], dept: str | None) -> bool:
        """权限校验：指定部门时，文档 owner_dept 或 acl 必须包含该部门，或 acl 为 ['*']。"""
        if not dept:
            return True
        acl = doc.get("acl") or []
        if isinstance(acl, str):
            acl = [a.strip() for a in acl.split(",") if a.strip()]
        return dept == doc.get("owner_dept") or dept in acl or "*" in acl

    def hyde_augment(self, text: str) -> str:
        """HyDE：让 LLM 生成假设性答案，与原文拼接后一起向量化，提升语义召回。"""
        try:
            resp: LLMResponse = self.llm.invoke(
                [
                    {"role": "system", "content": prompt_loader.get_prompt("hyde_question")},
                    {"role": "user", "content": text[:800]},
                ]
            )
            hypo = (resp.content or "").strip()
            return f"{hypo}\n{text}" if hypo else text
        except Exception as exc:  # pragma: no cover
            logger.warning("HyDE failed, fallback to raw text: %s", exc)
            return text

    def _build_chunks(self, doc_id: str, text: str, hyde: bool = False) -> list[dict[str, Any]]:
        """分层切片：父块（大粒度，供 Small-to-Big 扩召回）+ 子块（检索粒度）。"""
        parent_size = min(self.cfg.chunk_size * 3, 1600)
        parents = chunk_text(text, doc_id, chunk_size=parent_size, overlap=self.cfg.chunk_overlap)
        child_chunks: list[dict[str, Any]] = []
        for p in parents:
            parent_id = f"{doc_id}#P{p.seq}"
            children = chunk_text(p.text, doc_id, chunk_size=self.cfg.chunk_size, overlap=self.cfg.chunk_overlap)
            for idx, ch in enumerate(children):
                body = self.hyde_augment(ch.text) if hyde else ch.text
                child_chunks.append(
                    {
                        "chunk_id": f"{parent_id}#C{idx}",
                        "doc_id": doc_id,
                        "seq": len(child_chunks),
                        "text": ch.text,
                        "embed_text": body,
                        "level": 1,
                        "parent_chunk_id": parent_id,
                        "fts_tokens": tokenize_for_fts(ch.text),
                        "meta": {"parent_seq": p.seq, "child_seq": idx},
                    }
                )
        # 父块也入库，便于 Small-to-Big 返回完整上下文
        for p in parents:
            child_chunks.append(
                {
                    "chunk_id": f"{doc_id}#P{p.seq}",
                    "doc_id": doc_id,
                    "seq": len(child_chunks),
                    "text": p.text,
                    "embed_text": p.text,
                    "level": 0,
                    "parent_chunk_id": "",
                    "fts_tokens": tokenize_for_fts(p.text),
                    "meta": {"parent_seq": p.seq},
                }
            )
        return child_chunks

    def ingest(
        self,
        docs: Iterable[dict[str, Any]],
        *,
        mode: str = "incremental",
        dept: str | None = None,
        hyde: bool = False,
    ) -> IngestReport:
        """mode=incremental 按 content_hash 跳过未变文档；mode=full 删除本次未出现的旧文档。"""
        job_id = f"ingest_{uuid.uuid4().hex[:10]}"
        self.store.start_job(job_id, mode)
        report = IngestReport(job_id=job_id, mode=mode)
        try:
            incoming = [d for d in docs if self.check_permission(d, dept)]
            seen_ids = {str(d["doc_id"]) for d in incoming}
            for d in incoming:
                doc_id = str(d["doc_id"])
                text = d["text"]
                content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                old = self.store.get_document(doc_id)
                if old and old["content_hash"] == content_hash:
                    report.skipped += 1
                    continue
                acl = d.get("acl") or []
                if isinstance(acl, str):
                    acl = [a.strip() for a in acl.split(",") if a.strip()]
                chunks = self._build_chunks(doc_id, text, hyde=hyde)
                vectors = self.embedder.embed([c["embed_text"] for c in chunks])
                self.store.delete_document(doc_id)
                for c in chunks:
                    c.pop("embed_text", None)
                self.store.add_chunks(chunks, vectors)
                self.store.upsert_document(
                    doc_id,
                    title=d.get("title", ""),
                    source=d.get("source", ""),
                    owner_dept=d.get("owner_dept", ""),
                    acl=acl,
                    lang=d.get("lang", ""),
                    content_hash=content_hash,
                )
                report.chunks += len(chunks)
                if old:
                    report.updated += 1
                else:
                    report.added += 1

            if mode == "full":
                for old in self.store.list_documents():
                    if old["doc_id"] not in seen_ids:
                        self.store.delete_document(old["doc_id"])
                        report.deleted += 1
            self.store.finish_job(
                job_id, added=report.added, updated=report.updated,
                deleted=report.deleted, status="done",
            )
            emit(
                "ingest",
                message="知识切片入库完成",
                job_id=job_id,
                mode=mode,
                added=report.added,
                updated=report.updated,
                deleted=report.deleted,
                skipped=report.skipped,
                chunks=report.chunks,
            )
        except Exception as exc:  # noqa: BLE001
            report.error = str(exc)
            self.store.finish_job(job_id, error=report.error, status="failed")
            emit("ingest_error", message="知识入库失败", job_id=job_id, error=report.error)
            raise
        return report

    def ingest_dir(self, path: str | Path, *, mode: str = "incremental",
                   dept: str | None = None, hyde: bool = False) -> IngestReport:
        """读取目录下 .md/.txt/.markdown 文件入库；doc_id 取文件名（不含扩展名）。"""
        root = Path(path)
        files = sorted(root.rglob("*")) if root.is_dir() else [root]
        docs = []
        for f in files:
            if f.is_file() and f.suffix.lower() in (".md", ".txt", ".markdown"):
                docs.append(
                    {
                        "doc_id": f.stem,
                        "title": f.stem,
                        "source": str(f),
                        "text": f.read_text(encoding="utf-8"),
                    }
                )
        return self.ingest(docs, mode=mode, dept=dept, hyde=hyde)

    def ingest_jsonl(self, path: str | Path, *, mode: str = "incremental",
                     dept: str | None = None, hyde: bool = False) -> IngestReport:
        docs = [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return self.ingest(docs, mode=mode, dept=dept, hyde=hyde)
