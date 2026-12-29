# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""RAG 评测：过程指标（MRR/Recall@K 等）+ RAGAS 结果指标。"""

from .dataset import EvalSample, load_eval_jsonl, save_eval_jsonl
from .metrics import (
    average_precision_at_k,
    compute_process_metrics,
    dedupe_doc_ids,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    token_f1,
    token_recall,
)
from .ragas_adapter import (
    is_ragas_available,
    ragas_version,
    run_offline_quality,
    run_ragas,
)
from .runner import EvalReport, evaluate_pipeline, evaluate_retriever, evaluate_samples

__all__ = [
    "EvalSample", "EvalReport", "load_eval_jsonl", "save_eval_jsonl",
    "mrr_at_k", "recall_at_k", "ndcg_at_k", "precision_at_k", "hit_at_k",
    "average_precision_at_k", "compute_process_metrics", "dedupe_doc_ids",
    "token_f1", "token_recall",
    "is_ragas_available", "ragas_version", "run_ragas", "run_offline_quality",
    "evaluate_pipeline", "evaluate_retriever", "evaluate_samples",
]
