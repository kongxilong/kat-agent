# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""RAGAS 结果评测适配器（ragas>=0.4，含无密钥离线近似降级）。

真实 RAGAS 模式：
- 使用 OpenAI 兼容配置（AGENTIC.LLM）构造 ragas 0.4 的 InstructorLLM；
- 使用本地 FastEmbed / bge-small-zh 包装为 ragas BaseRagasEmbedding；
- 计算 faithfulness / answer_relevancy / context_precision / context_recall /
  answer_correctness 等 LLM 评判指标。

离线近似模式（backend="offline_heuristic"）：
- 不调用外部 LLM，基于中英混合 token 覆盖度 / F1 计算同名指标的近似值；
- 明确标注为启发式近似，仅用于无密钥 CI 与回归，不替代 RAGAS 的语义评判。
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from ..config import AgenticConfig
from .dataset import EvalSample
from .metrics import token_f1, token_recall

logger = logging.getLogger(__name__)


def is_ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
        return True
    except ImportError:
        return False


def ragas_version() -> str:
    try:
        import ragas
        return str(getattr(ragas, "__version__", "unknown"))
    except ImportError:
        return ""


class KatRagasEmbedding:
    """把本地 FastEmbed 封装为 ragas 0.4 现代 BaseRagasEmbedding。"""

    def __init__(self, embedder: Any):
        self._embedder = embedder
        self.cache = None

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self._embedder.embed([text])[0].tolist()

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embed_text(text, **kwargs)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if not texts:
            return []
        return [v.tolist() for v in self._embedder.embed(texts)]

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return self.embed_texts(texts, **kwargs)


def _make_modern_embedding_cls():
    """动态继承 ragas 的 BaseRagasEmbedding，避免未安装 ragas 时导入失败。"""
    from ragas.embeddings.base import BaseRagasEmbedding

    class _ModernKatEmbedding(BaseRagasEmbedding, KatRagasEmbedding):
        def __init__(self, embedder: Any):
            BaseRagasEmbedding.__init__(self)
            KatRagasEmbedding.__init__(self, embedder)

        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return KatRagasEmbedding.embed_text(self, text, **kwargs)

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return KatRagasEmbedding.aembed_text(self, text, **kwargs)

    return _ModernKatEmbedding


def build_ragas_llm(cfg: AgenticConfig) -> Any:
    """用 OpenAI 兼容配置构造 ragas InstructorLLM；未配置真实模型时抛明确异常。"""
    if not cfg.llm.enabled:
        raise RuntimeError(
            "RAGAS 的 LLM 评判指标需要配置真实 OpenAI 兼容模型"
            "（AGENTIC.LLM 或 KAT_AGENTIC_BASE_URL / KAT_AGENTIC_MODEL）；"
            "离线无密钥场景请指定 backend='offline' 使用启发式近似指标。"
        )
    from openai import OpenAI
    from ragas.llms import llm_factory

    client = OpenAI(
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key or "EMPTY",
        timeout=cfg.llm.timeout,
    )
    return llm_factory(model=cfg.llm.model, provider="openai", client=client)


def build_ragas_embedding(cfg: AgenticConfig, embedder: Any = None) -> Any:
    from ..retrieval.embedder import LocalEmbedder

    emb = embedder or LocalEmbedder(cfg.embed_model, cfg.embed_dim)
    return _make_modern_embedding_cls()(emb)


def run_ragas(
    samples: Iterable[EvalSample],
    *,
    cfg: AgenticConfig | None = None,
    llm: Any = None,
    embeddings: Any = None,
    metric_names: Iterable[str] | None = None,
    raise_exceptions: bool = False,
) -> dict[str, Any]:
    """调用真实 ragas 评测；返回各指标均值与逐样本分数。"""
    if not is_ragas_available():
        raise ImportError(
            "未安装 ragas。请执行：uv pip install 'ragas>=0.4.0' "
            "或在 pyproject.toml 安装 eval 可选依赖。"
        )
    cfg = cfg or AgenticConfig.load()
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )
    from ragas.run_config import RunConfig

    rows: list[SingleTurnSample] = []
    for s in samples:
        if not s.answer or not s.retrieved_contexts:
            continue
        rows.append(
            SingleTurnSample(
                user_input=s.query,
                retrieved_contexts=list(s.retrieved_contexts),
                reference_contexts=list(s.reference_contexts) or None,
                response=s.answer,
                reference=s.reference_answer or None,
            )
        )
    if not rows:
        return {"backend": "ragas", "metrics": {}, "samples": [], "notice": "无有效样本"}

    ragas_llm = llm or build_ragas_llm(cfg)
    ragas_emb = embeddings or build_ragas_embedding(cfg)
    want = set(metric_names or [
        "faithfulness", "answer_relevancy", "context_precision",
        "context_recall", "answer_correctness",
    ])
    registry = {
        "faithfulness": Faithfulness(llm=ragas_llm),
        "answer_relevancy": AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb),
        "context_precision": ContextPrecision(llm=ragas_llm),
        "context_recall": ContextRecall(llm=ragas_llm),
        "answer_correctness": AnswerCorrectness(llm=ragas_llm, embeddings=ragas_emb),
    }
    metrics = [registry[k] for k in registry if k in want]
    if "context_recall" in want and not any(r.reference_contexts or r.reference for r in rows):
        metrics = [m for m in metrics if m.name != "context_recall"]
    if "answer_correctness" in want and not any(r.reference for r in rows):
        metrics = [m for m in metrics if m.name != "answer_correctness"]
    if not metrics:
        return {"backend": "ragas", "metrics": {}, "samples": [], "notice": "无可用指标"}

    result = evaluate(
        EvaluationDataset.from_list(rows),
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=RunConfig(timeout=60, max_retries=1),
        show_progress=False,
        raise_exceptions=raise_exceptions,
    )
    scores = getattr(result, "scores", None) or result.to_dict().get("scores", [])
    means: dict[str, float] = {}
    for row in scores:
        for key, val in row.items():
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if num == num:  # 排除 NaN
                means.setdefault(key, []).append(num)
    return {
        "backend": "ragas",
        "ragas_version": ragas_version(),
        "metrics": {k: round(sum(v) / len(v), 4) for k, v in means.items()},
        "samples": scores,
    }


def run_offline_quality(
    samples: Iterable[EvalSample],
    *,
    metric_names: Iterable[str] | None = None,
) -> dict[str, Any]:
    """无密钥启发式近似：与 RAGAS 同名指标对齐但非 LLM 语义评判。"""
    want = set(metric_names or [
        "faithfulness", "answer_relevancy", "context_precision",
        "context_recall", "answer_correctness",
    ])
    scores: dict[str, list[float]] = {k: [] for k in want}
    per_sample: list[dict[str, Any]] = []
    for s in samples:
        joined = "\n".join(s.retrieved_contexts) or "\n".join(s.reference_contexts)
        row: dict[str, Any] = {}
        if "faithfulness" in want and s.answer and joined:
            row["faithfulness"] = round(token_recall(s.answer, joined), 4)
        if "answer_relevancy" in want and s.answer and s.query:
            row["answer_relevancy"] = round(token_f1(s.query, s.answer), 4)
        if "context_precision" in want and s.retrieved_contexts:
            ranked = [
                token_f1(s.query, ctx) if s.reference_contexts else token_recall(s.query, ctx)
                for ctx in s.retrieved_contexts
            ]
            # 按名次折扣强调前列上下文的相关性
            dcg = sum(v / (i + 1) for i, v in enumerate(ranked))
            idcg = sum(1.0 / (i + 1) for i in range(len(ranked)))
            row["context_precision"] = round(dcg / idcg if idcg else 0.0, 4)
        if "context_recall" in want and joined:
            refs = s.reference_contexts or ([s.reference_answer] if s.reference_answer else [])
            if refs:
                row["context_recall"] = round(
                    sum(token_recall(r, joined) for r in refs) / len(refs), 4
                )
        if "answer_correctness" in want and s.reference_answer and s.answer:
            row["answer_correctness"] = round(token_f1(s.answer, s.reference_answer), 4)
        for k, v in row.items():
            scores[k].append(v)
        per_sample.append(row)
    return {
        "backend": "offline_heuristic",
        "metrics": {
            k: round(sum(v) / len(v), 4) if v else 0.0
            for k, v in scores.items()
        },
        "samples": per_sample,
        "note": "离线启发式近似指标（token 覆盖/F1），非 RAGAS LLM 语义评判；配置真实 LLM 可使用 backend='ragas'。",
    }
