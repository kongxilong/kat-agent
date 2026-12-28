# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""本地 Embedding 封装：FastEmbed + ONNX Runtime，默认 BAAI/bge-small-zh-v1.5。

不引入 PyTorch；首次运行需下载约 95MB ONNX 模型。
若 huggingface.co 不可达，可通过 HF_ENDPOINT=https://hf-mirror.com 指定镜像。
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_DIM = 512


class LocalEmbedder:
    def __init__(self, model_name: str | None = None, dim: int | None = None):
        # 默认使用国内可达镜像；用户可通过环境变量覆盖为 huggingface.co
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from fastembed import TextEmbedding

        self.model_name = model_name or os.environ.get("KAT_EMBED_MODEL", DEFAULT_MODEL)
        self.dim = dim or int(
            os.environ.get("KAT_EMBED_DIM", str(DEFAULT_DIM))
        )
        self._model = TextEmbedding(model_name=self.model_name)

    def embed(self, texts: Iterable[str], batch_size: int = 64) -> np.ndarray:
        """返回归一化后的 float32 向量矩阵 (N, dim)。"""
        items = list(texts)
        if not items:
            return np.empty((0, self.dim), dtype=np.float32)
        vectors = np.asarray(
            list(self._model.embed(items, batch_size=batch_size)), dtype=np.float32
        )
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(
                f"unexpected embedding shape {vectors.shape}, expected (N, {self.dim})"
            )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
