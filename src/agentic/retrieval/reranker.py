# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""模型精排服务（Cross-Encoder Reranker）。

多路召回 + RRF 粗排之后，用交叉编码器对 (query, chunk) 逐对打分做精排：
- 默认轻量多语言模型 Xenova/ms-marco-MiniLM-L-6-v2（ONNX，91MB，无 PyTorch）；
  中文场景可切 BAAI/bge-reranker-v2-m3-int8（需额外下载约 588MB）。
- 无模型 / 离线 / 加载失败时自动降级为启发式精排（查询词覆盖度），保证链路可跑通。
- 输出统一为 (-1, 1) 的相关性分，由上层按 weight 叠加到 RRF 分上，保持原有分数量纲。
"""

from __future__ import annotations

import logging
import math
import os
from typing import Protocol

from .tokenizer import tokenize_for_fts

logger = logging.getLogger(__name__)

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    """精排服务统一契约。"""

    name: str
    weight: float

    def score(self, query: str, texts: list[str]) -> list[float]:
        """返回与 texts 等长的相关性分（越大越相关）。"""
        ...


class HeuristicReranker:
    """离线降级精排：查询分词覆盖度（0~1），零模型依赖。"""

    def __init__(self, weight: float = 0.05):
        self.name = "heuristic"
        self.weight = weight

    def score(self, query: str, texts: list[str]) -> list[float]:
        q_terms = set(tokenize_for_fts(query).split())
        if not q_terms:
            return [0.0] * len(texts)
        out: list[float] = []
        for text in texts:
            terms = set(tokenize_for_fts(text).split())
            out.append(len(q_terms & terms) / len(q_terms))
        return out


class CrossEncoderReranker:
    """基于 FastEmbed TextCrossEncoder 的神经精排服务。"""

    def __init__(
        self,
        model_name: str | None = None,
        weight: float = 0.05,
        batch_size: int = 32,
    ):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name or os.environ.get(
            "KAT_AGENTIC_RERANK_MODEL", DEFAULT_RERANK_MODEL
        )
        self.weight = weight
        self.batch_size = batch_size
        self.name = f"cross-encoder:{self.model_name}"
        self._model = TextCrossEncoder(model_name=self.model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        raw = self._model.rerank(query, texts, batch_size=self.batch_size)
        # sigmoid 压缩并居中到 (-1, 1)，与 RRF 分数量纲解耦
        return [2.0 / (1.0 + math.exp(-float(s))) - 1.0 for s in raw]


def create_reranker(
    enabled: bool = True,
    model_name: str | None = None,
    weight: float = 0.05,
) -> Reranker:
    """工厂：优先真实模型精排，异常时降级启发式。"""
    if not enabled:
        return HeuristicReranker(weight=weight)
    try:
        return CrossEncoderReranker(model_name=model_name, weight=weight)
    except Exception as exc:  # noqa: BLE001 - 离线/模型不可达时降级
        logger.warning("Cross-encoder unavailable, fallback to heuristic: %s", exc)
        return HeuristicReranker(weight=weight)
