# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""BEIR 基准评测：加载 corpus / queries / qrels，比较 FTS / 向量 / 混合检索指标。

指标：nDCG@10、Recall@10、Recall@100、MRR@10。
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


@dataclass
class BeirDataset:
    name: str
    corpus: dict[str, dict[str, str]]  # doc_id -> {"title": ..., "text": ...}
    queries: dict[str, str]  # query_id -> text
    qrels: dict[str, dict[str, int]]  # query_id -> {doc_id: relevance}


def load_beir(
    name: str = "scifact",
    *,
    max_corpus: int | None = None,
    max_queries: int | None = None,
    qrels_split: str = "test",
) -> BeirDataset:
    """从 Hugging Face 加载 BEIR 数据集（自动过滤无标注 query 与孤立文档）。"""
    from datasets import load_dataset

    ds_corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    ds_queries = load_dataset(f"BeIR/{name}", "queries", split="queries")

    from huggingface_hub import hf_hub_download

    qrels_path = hf_hub_download(
        repo_id=f"BeIR/{name}-qrels",
        filename=f"{qrels_split}.tsv",
        repo_type="dataset",
    )
    qrels_text = Path(qrels_path).read_text(encoding="utf-8")

    qrels: dict[str, dict[str, int]] = {}
    for line in qrels_text.splitlines()[1:]:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        qid, did, score = parts[0], parts[1], int(parts[2])
        qrels.setdefault(qid, {})[did] = score

    # 标准 BEIR 口径：在完整 corpus 上检索，仅在 qrels 上计算指标
    # （若只保留正样本文档会导致指标虚高）
    corpus = {
        str(r["_id"]): {"title": r.get("title") or "", "text": r.get("text") or ""}
        for r in ds_corpus
    }
    queries = {
        str(r["_id"]): r.get("text") or ""
        for r in ds_queries
        if str(r["_id"]) in qrels
    }
    if max_corpus is not None:
        corpus = dict(list(corpus.items())[:max_corpus])
    if max_queries is not None:
        queries = dict(list(queries.items())[:max_queries])
    return BeirDataset(name=name, corpus=corpus, queries=queries, qrels=qrels)


def ndcg_at_k(ranked: Iterable[str], qrel: dict[str, int], k: int = 10) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(list(ranked)[:k], 1):
        rel = qrel.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(i + 1) for i, rel in enumerate(ideal, 1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Iterable[str], qrel: dict[str, int], k: int = 10) -> float:
    relevant = {d for d, s in qrel.items() if s > 0}
    if not relevant:
        return 0.0
    hits = len(relevant & set(list(ranked)[:k]))
    return hits / len(relevant)


def mrr_at_k(ranked: Iterable[str], qrel: dict[str, int], k: int = 10) -> float:
    for rank, doc_id in enumerate(list(ranked)[:k], 1):
        if qrel.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def evaluate_mode(
    store: Any,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    *,
    mode: str,
    top_k: int = 100,
) -> dict[str, float]:
    """逐查询检索并计算平均指标（按 doc_id 去重，一篇文档可含多个切片）。"""
    ndcg10 = recall10 = recall100 = mrr10 = 0.0
    latency_ms = 0.0
    n = len(queries)
    for qid, qtext in queries.items():
        t0 = time.perf_counter()
        hits = store.search(qtext, mode=mode, top_k=top_k)
        latency_ms += (time.perf_counter() - t0) * 1000
        seen: list[str] = []
        for h in hits:
            if h.doc_id not in seen:
                seen.append(h.doc_id)
        rel = qrels.get(qid, {})
        ndcg10 += ndcg_at_k(seen, rel, 10)
        recall10 += recall_at_k(seen, rel, 10)
        recall100 += recall_at_k(seen, rel, 100)
        mrr10 += mrr_at_k(seen, rel, 10)
    return {
        "mode": mode,
        "queries": n,
        "ndcg@10": round(ndcg10 / n, 4),
        "recall@10": round(recall10 / n, 4),
        "recall@100": round(recall100 / n, 4),
        "mrr@10": round(mrr10 / n, 4),
        "avg_latency_ms": round(latency_ms / n, 2),
    }


def run_beir_benchmark(
    store: Any,
    dataset: BeirDataset,
    *,
    modes: tuple[str, ...] = ("fts", "vector", "hybrid"),
    max_queries: int | None = None,
    chunk_size: int = 400,
    verbose: bool = True,
) -> dict[str, dict[str, float]]:
    """完整流程：入库 -> 分模式评测 -> 返回指标字典。"""
    from .store import HybridStore

    if not isinstance(store, HybridStore):
        raise TypeError("store must be a HybridStore instance")
    docs = [
        {
            "doc_id": did,
            "text": (val["title"] + "\n" + val["text"]).strip(),
            "source": dataset.name,
            "title": val["title"],
            "lang": "en",
        }
        for did, val in dataset.corpus.items()
    ]
    if verbose:
        print(f"[benchmark] 入库 {len(docs)} 篇文档 (chunk_size={chunk_size}) ...")
    t0 = time.perf_counter()
    counts = store.add_documents(docs)
    if verbose:
        print(
            f"[benchmark] 入库完成：{sum(counts)} 个切片，耗时 {time.perf_counter() - t0:.1f}s"
        )
    queries = (
        dict(list(dataset.queries.items())[:max_queries])
        if max_queries
        else dataset.queries
    )
    results = {}
    for mode in modes:
        if verbose:
            print(f"[benchmark] 评测 mode={mode} ...")
        results[mode] = evaluate_mode(store, queries, dataset.qrels, mode=mode)
    return results
