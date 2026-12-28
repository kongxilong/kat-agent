# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""文档拆分：按段落/句子递归切分，支持中英文标点与重叠窗口。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# 中英文句末标点
_SENTENCE_END = re.compile(r"(?<=[。！？!?；;])\s*|(?<=\.)\s+(?=[A-Za-z0-9\u4e00-\u9fff])")
_PARAGRAPH = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    seq: int
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def split_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in _PARAGRAPH.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _merge_units(units: list[str], chunk_size: int, overlap: int) -> list[str]:
    """将文本单元顺序打包到不超过 chunk_size 的块中，块间保留 overlap 字符上下文。"""
    chunks: list[str] = []
    current = ""
    tail = ""  # 上一块末尾用于重叠

    for unit in units:
        if len(unit) > chunk_size:
            # 单元本身超长：按字符硬切
            if current:
                chunks.append(current.strip())
                current, tail = "", ""
            for i in range(0, len(unit), chunk_size - overlap):
                piece = unit[i : i + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                    tail = piece[-overlap:] if overlap else ""
            continue

        candidate = (tail + " " if tail else "") + current + unit
        if current and len(candidate) > chunk_size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            current = unit
        else:
            current = candidate.lstrip() if not current else current + unit

    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 400,
    overlap: int = 60,
    meta: dict[str, Any] | None = None,
) -> list[Chunk]:
    """递归拆分：段落 -> 句子 -> 字符窗口，尽量不破坏语义边界。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    base_meta = dict(meta or {})
    paragraphs = split_paragraphs(text)
    texts: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            texts.append(para)
        else:
            texts.extend(_merge_units(split_sentences(para), chunk_size, overlap))

    # 二次合并过短的相邻段落，减少碎片
    merged: list[str] = []
    buf = ""
    for t in texts:
        if not merged and not buf:
            buf = t
        elif buf and len(buf) + len(t) + 1 <= chunk_size:
            buf = buf + "\n" + t
        else:
            if buf:
                merged.append(buf)
            buf = t
    if buf:
        merged.append(buf)

    # 最后统一处理重叠，保证块间上下文连续
    if overlap > 0 and len(merged) > 1:
        final: list[str] = []
        for i, t in enumerate(merged):
            if i > 0 and len(t) < chunk_size:
                prev_tail = merged[i - 1][-overlap:]
                combined = (prev_tail + " " + t).strip()
                if len(combined) <= chunk_size + overlap:
                    final.append(combined)
                    continue
            final.append(t)
        merged = final

    return [
        Chunk(
            chunk_id=f"{doc_id}:{idx}",
            doc_id=doc_id,
            seq=idx,
            text=t,
            meta={**base_meta, "seq": idx},
        )
        for idx, t in enumerate(merged)
        if t.strip()
    ]
