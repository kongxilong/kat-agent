# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""分层记忆系统与上下文管理。

- 短期会话记忆：直接读 LocalStore.turns，按会话取最近 N 轮；
- 长期记忆：写入 memories 表，带艾宾浩斯保鲜字段；命中时复习（review_memory）；
- 离线定期整理：decay_all() 衰减 -> maintain() 淘汰低可提取度/过期记忆并记日志；
- 上下文预算：截断(最近消息) -> 遗忘(舍弃低重要度记忆) -> 摘要(压缩历史轮次)，递进控制 token。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from ..config import AgenticConfig
from ..observability import emit
from ..retrieval.tokenizer import tokenize_for_fts
from ..storage import LocalStore, now_iso
from .ebbinghaus import decay_memory, next_interval, retrievability, review_memory


class MemoryManager:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        store: LocalStore | None = None,
        *,
        embedder: Any = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.store = store or LocalStore(self.cfg.db_path, dim=self.cfg.embed_dim)
        self._embedder = embedder
        self._embedder_loaded = embedder is not None

    # ---------- 短期记忆 ----------
    def short_term(self, conversation_id: str, limit: int = 8) -> list[dict[str, Any]]:
        return [
            {"role": t["role"], "content": t["content"]}
            for t in self.store.get_turns(conversation_id, limit=limit)
        ]

    # ---------- 长期记忆 ----------
    def remember(
        self,
        content: str,
        *,
        user_id: str = "default",
        conversation_id: str = "",
        kind: str = "fact",
        importance: float = 0.5,
        source: str = "",
        meta: dict[str, Any] | None = None,
    ) -> str:
        """新增或强化一条长期记忆（相同用户+内容去重，重复即复习）。"""
        mid = "mem_" + hashlib.sha256(f"{user_id}:{content}".encode("utf-8")).hexdigest()[:16]
        rows = self.store.conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (mid,)
        ).fetchone()
        now = datetime.now(timezone.utc)
        interval = next_interval(1.0, 0.3)
        if rows:
            mem = review_memory(dict(rows), now)
        else:
            mem = {
                "memory_id": mid,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "content": content,
                "kind": kind,
                "importance": importance,
                "stability": 1.0,
                "difficulty": 0.3,
                "elapsed_days": 0.0,
                "last_review_at": now.isoformat(),
                "next_review_at": (now + timedelta(days=interval)).isoformat(),
                "repetition": 0,
                "retrievability": 1.0,
                "source": source,
                "meta_json": json.dumps(meta or {}, ensure_ascii=False),
                "created_at": now.isoformat(),
            }
        self.store.upsert_memory(mem)
        return mid

    def _get_embedder(self) -> Any:
        """懒加载本地 Embedding 模型；优先使用外部注入实例（如检索底座共享实例）。"""
        if self._embedder_loaded:
            return self._embedder
        self._embedder_loaded = True
        try:
            from ..retrieval.embedder import LocalEmbedder

            self._embedder = LocalEmbedder(self.cfg.embed_model, self.cfg.embed_dim)
        except Exception:  # noqa: BLE001 - 模型不可用时降级词面打分
            self._embedder = None
        return self._embedder

    @staticmethod
    def _lexical_scores(query: str, texts: list[str]) -> list[float]:
        q_tokens = set(tokenize_for_fts(query).split())
        if not q_tokens:
            return [0.0] * len(texts)
        out: list[float] = []
        for text in texts:
            c_tokens = set(tokenize_for_fts(text).split())
            out.append(len(q_tokens & c_tokens) / len(q_tokens))
        return out

    def _relevance_scores(self, query: str, memories: list[dict[str, Any]]) -> tuple[list[float], str]:
        """计算查询-记忆相关性：语义向量余弦 + 词面覆盖度混合，模型不可用时退词面。"""
        texts = [str(m.get("content", "")) for m in memories]
        if not texts:
            return [], "none"
        lexical = self._lexical_scores(query, texts)
        embedder = self._get_embedder()
        semantic: list[float] | None = None
        if embedder is not None:
            try:
                vecs = embedder.embed([query] + texts)
                qv = vecs[0]
                semantic = [max(0.0, min(1.0, float(v @ qv))) for v in vecs[1:]]
            except Exception:  # noqa: BLE001 - 向量失败降级词面
                semantic = None
        if semantic is None:
            return [min(1.0, x) for x in lexical], "lexical"
        # 语义为主、词面为辅；词面完全命中时保留高分，避免中文精确匹配被模型误差误杀
        scores = [max(0.75 * s + 0.25 * l, l) for s, l in zip(semantic, lexical)]
        return scores, "embedding+lexical"

    def mark_cited(self, memories: Iterable[dict[str, Any]]) -> int:
        """将被选入 Prompt 的记忆引用次数 +1，并更新最近被引用时间。"""
        items = [m for m in (memories or []) if m.get("memory_id")]
        if not items:
            return 0
        ts = now_iso()
        ids = [str(m["memory_id"]) for m in items]
        n = self.store.mark_memories_cited(ids, cited_at=ts)
        for m in items:
            m["cited_count"] = int(m.get("cited_count", 0) or 0) + 1
            m["last_cited_at"] = ts
        return n

    def recall(
        self,
        user_id: str = "default",
        *,
        min_retrievability: float = 0.2,
        top_k: int | None = None,
        kind: str | None = None,
        query: str = "",
        mark_cited: bool = True,
    ) -> list[dict[str, Any]]:
        """召回长期记忆；提供 query 时先做相关性打分/过滤，再按分数排序。

        - 相关性 = 0.75 * 语义相似度 + 0.25 * 词面覆盖度（模型不可用时退词面覆盖度）；
        - 低于 ``memory_min_relevance`` 的记忆直接丢弃，避免不相关记忆进入 Prompt；
        - 返回前默认对最终选中的记忆执行引用计数 +1 与最近引用时间更新。
        """
        now = datetime.now(timezone.utc)
        mems = self.store.list_memories(user_id, min_retrievability=0.0, kind=kind)
        decayed = [decay_memory(m, now) for m in mems]
        decayed = [m for m in decayed if m["retrievability"] >= min_retrievability]
        top_k = top_k or self.cfg.top_k_memories
        ranker = "none"

        if query and decayed:
            scores, ranker = self._relevance_scores(query, decayed)
            threshold = float(self.cfg.memory_min_relevance)
            if ranker == "lexical":
                threshold = min(threshold, 0.2)
            scored: list[tuple[float, float, dict[str, Any]]] = []
            for m, rel in zip(decayed, scores):
                if rel < threshold:
                    continue
                importance = float(m.get("importance", 0.5))
                ret = float(m.get("retrievability", 1.0))
                rank_score = 0.7 * rel + 0.2 * importance + 0.1 * ret
                item = dict(m)
                item["relevance"] = round(rel, 4)
                item["rank_score"] = round(rank_score, 4)
                scored.append((rank_score, rel, item))
            scored.sort(key=lambda x: (-x[0], -x[1]))
            selected = [x[2] for x in scored[:top_k]]
            emit(
                "memory_retrieval",
                message="长期记忆相关性筛选完成",
                query=query,
                candidates=len(decayed),
                selected=len(selected),
                ranker=ranker,
                threshold=round(threshold, 4),
                selected_ids=[str(m.get("memory_id", "")) for m in selected],
                scores=[float(m.get("relevance", 0.0)) for m in selected],
            )
        else:
            decayed.sort(key=lambda m: (m["importance"] * m["retrievability"]), reverse=True)
            selected = [dict(m) for m in decayed[:top_k]]

        if mark_cited and selected:
            self.mark_cited(selected)
        return selected

    # ---------- 离线整理 ----------
    def decay_all(self) -> int:
        """批量刷新所有记忆的实时可提取度。"""
        now = datetime.now(timezone.utc)
        rows = [dict(r) for r in self.store.conn.execute("SELECT * FROM memories").fetchall()]
        for m in rows:
            self.store.upsert_memory(decay_memory(m, now))
        self.store.log_maintenance("decay_all", len(rows))
        return len(rows)

    def maintain(self, min_retrievability: float = 0.1) -> dict[str, Any]:
        """离线定期整理：淘汰遗忘记忆 + 清理过期缓存，并记录日志。"""
        self.decay_all()
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=self.cfg.memory_retention_days)
        rows = [dict(r) for r in self.store.conn.execute("SELECT * FROM memories").fetchall()]
        forgotten = []
        for m in rows:
            created = datetime.fromisoformat(m["created_at"])
            if (
                float(m["retrievability"]) < min_retrievability and float(m["importance"]) < 0.8
            ) or created < cutoff:
                self.store.delete_memory(m["memory_id"])
                forgotten.append(m["memory_id"])
        cache_removed = self.store.semantic_cache_cleanup()
        details = {"forgotten": forgotten, "expired_cache": cache_removed}
        self.store.log_maintenance("forget_and_cleanup", len(forgotten), details)
        return {"forgotten": len(forgotten), "expired_cache": cache_removed}

    # ---------- 上下文预算（递进式截断/遗忘/摘要） ----------
    def build_context(
        self,
        conversation_id: str,
        *,
        user_id: str = "default",
        current_query: str = "",
        budget_chars: int | None = None,
        include_memories: bool = True,
    ) -> dict[str, Any]:
        """返回经过预算控制的 {history, memories, summary, strategy}。

        ``include_memories=False`` 时不预先召回长期记忆（渐进式披露模式下由模型通过
        ``recall_memory`` 工具按需检索），仅做短期历史与摘要预算控制。
        """
        budget = budget_chars or self.cfg.context_token_budget * 2  # 中文字符≈0.5 token 粗估
        turns = self.store.get_turns(conversation_id)
        mems = (
            self.recall(
                user_id,
                top_k=self.cfg.top_k_memories,
                query=current_query,
                mark_cited=False,
            )
            if include_memories else []
        )
        history = [{"role": t["role"], "content": t["content"]} for t in turns]

        total = sum(len(h["content"]) for h in history) + sum(len(m["content"]) for m in mems)
        strategy = "none"
        summary = ""

        if total > budget:
            # 第一级：遗忘低重要度/低可提取度记忆
            strategy = "forget_memories"
            mems = [m for m in mems if m["importance"] >= 0.5 and m["retrievability"] >= 0.4]
            total = sum(len(h["content"]) for h in history) + sum(len(m["content"]) for m in mems)

        if total > budget:
            # 第二级：截断历史，只保留最近若干轮
            strategy = "truncate_history"
            kept: list[dict[str, Any]] = []
            used = sum(len(m["content"]) for m in mems)
            for h in reversed(history):
                if used + len(h["content"]) > budget:
                    break
                kept.append(h)
                used += len(h["content"])
            history = list(reversed(kept))
            summary = self._summarize_dropped(turns[: len(turns) - len(history)], current_query)

        # 预算裁剪后仍保留的记忆才是真正进入 Prompt 的记忆，此时才计引用
        self.mark_cited(mems)
        return {
            "history": history,
            "memories": mems,
            "summary": summary,
            "strategy": strategy,
        }

    @staticmethod
    def _summarize_dropped(dropped: list[dict[str, Any]], current_query: str) -> str:
        """离线摘要：抽取被丢弃轮次中的用户问题要点（真实 LLM 可在 pipeline 中替换）。"""
        if not dropped:
            return ""
        qs = [t["content"][:60] for t in dropped if t.get("role") == "user"]
        return f"[历史摘要] 之前讨论过：{'；'.join(qs[-5:])}。当前问题：{current_query[:60]}"
