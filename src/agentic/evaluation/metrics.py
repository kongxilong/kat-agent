# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""RAG 过程评测指标（检索/召回阶段）。

除 BEIR 离线评测外，本模块直接面向「Agent 运行过程」评测：
MRR@K、Recall@K、nDCG@K、Precision@K、Hit@K、MAP@K，支持多 K 与按 query 的明细。

口径：
- ``ranked`` 为去重后的 doc_id 有序列表（越靠前越相关）；
- ``qrel`` 为 ``{doc_id: relevance_score}``，relevance > 0 视为相关；
- 多切片命中同一篇文档时只按首次出现位置计分（文档级评测）。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from ..retrieval.benchmark import mrr_at_k, ndcg_at_k, recall_at_k


def precision_at_k(ranked: Iterable[str], qrel: Mapping[str, int], k: int = 10) -> float:
    top = list(ranked)[:k]
    if not top:
        return 0.0
    hits = sum(1 for d in top if qrel.get(d, 0) > 0)
    return hits / len(top)


def hit_at_k(ranked: Iterable[str], qrel: Mapping[str, int], k: int = 10) -> float:
    return 1.0 if any(qrel.get(d, 0) > 0 for d in list(ranked)[:k]) else 0.0


def average_precision_at_k(
    ranked: Iterable[str], qrel: Mapping[str, int], k: int = 10
) -> float:
    relevant = {d for d, s in qrel.items() if s > 0}
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for rank, doc_id in enumerate(list(ranked)[:k], 1):
        if doc_id in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)


def dedupe_doc_ids(ranked: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for doc_id in ranked:
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def compute_process_metrics(
    retrieved: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    *,
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, Any]:
    """按多 K 汇总检索过程指标，并返回逐 query 明细。"""
    ks = sorted({max(1, int(k)) for k in ks})
    qids = [q for q in qrels if qrels[q]]
    if not qids:
        return {"queries": 0, "ks": list(ks), "per_query": {}, "details": {}}

    per_query: dict[str, dict[str, Any]] = {}
    agg: dict[str, float] = {}
    for k in ks:
        for metric in ("mrr", "recall", "ndcg", "precision", "hit", "map"):
            agg[f"{metric}@{k}"] = 0.0

    for qid in qids:
        ranked = dedupe_doc_ids(retrieved.get(qid, []))
        rel = dict(qrels[qid])
        row: dict[str, Any] = {"ranked": ranked[: max(ks)], "relevant": sorted(
            d for d, s in rel.items() if s > 0
        )}
        for k in ks:
            vals = {
                f"mrr@{k}": mrr_at_k(ranked, rel, k),
                f"recall@{k}": recall_at_k(ranked, rel, k),
                f"ndcg@{k}": ndcg_at_k(ranked, rel, k),
                f"precision@{k}": precision_at_k(ranked, rel, k),
                f"hit@{k}": hit_at_k(ranked, rel, k),
                f"map@{k}": average_precision_at_k(ranked, rel, k),
            }
            row.update({key: round(v, 4) for key, v in vals.items()})
            for key, v in vals.items():
                agg[key] += v
        per_query[qid] = row

    n = len(qids)
    summary = {
        "queries": n,
        "ks": list(ks),
        "metrics": {key: round(val / n, 4) for key, val in agg.items()},
        "per_query": per_query,
    }
    # 兼容扁平读取：result["mrr@10"] / result["recall@10"]
    summary.update(summary["metrics"])
    return summary


def token_f1(a: str, b: str) -> float:
    """中英混合 token F1（中文按 2-gram，英文按词）用于离线近似计算。"""
    def _tokens(text: str) -> set[str]:
        text = (text or "").lower()
        words = set(
            w for w in "".join(ch if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" else " " for ch in text).split()
            if len(w) > 1 or "\u4e00" <= w[0] <= "\u9fff"
        )
        grams: set[str] = set()
        for w in words:
            if "\u4e00" <= w[0] <= "\u9fff" and len(w) > 2:
                grams.update(w[i : i + 2] for i in range(len(w) - 1))
            else:
                grams.add(w)
        return grams

    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    overlap = len(ta & tb)
    precision = overlap / len(ta)
    recall = overlap / len(tb)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def token_recall(short: str, long_text: str) -> float:
    """short 中的信息有多少被 long_text 覆盖（离线近似忠实度/上下文召回）。"""
    def _grams(text: str) -> set[str]:
        text = (text or "").lower()
        out: set[str] = set()
        for seg in "".join(
            ch if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" else " " for ch in text
        ).split():
            if "\u4e00" <= seg[0] <= "\u9fff":
                out.update(seg[i : i + 2] for i in range(max(1, len(seg) - 1)))
            elif len(seg) > 1:
                out.add(seg)
        return out

    a, b = _grams(short), _grams(long_text)
    return len(a & b) / len(a) if a else 0.0
