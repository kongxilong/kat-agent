# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""评测样本定义与 JSONL 读写。

每行一条 JSON，字段：
  query               必填，用户问题
  relevant_doc_ids    过程指标所需的正样本文档 ID 列表（等价 relevance=1）
  qrels               可选，{doc_id: relevance} 细粒度相关性标注
  reference_contexts  可选，标准证据片段列表（RAGAS context_recall）
  reference_answer    可选，标准答案（RAGAS answer_correctness / 离线近似）
  expected_intent     可选，期望路由意图（route_accuracy）
  answer              可选，预生成的回答（配合 retrieved_contexts 直接做 RAGAS 评测）
  retrieved_contexts  可选，预生成的检索上下文（配合 answer 直接做 RAGAS 评测）
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class EvalSample:
    query: str
    relevant_doc_ids: list[str] = field(default_factory=list)
    qrels: dict[str, int] = field(default_factory=dict)
    reference_contexts: list[str] = field(default_factory=list)
    reference_answer: str = ""
    expected_intent: str = ""
    answer: str = ""
    retrieved_contexts: list[str] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.qrels and self.relevant_doc_ids:
            self.qrels = {d: 1 for d in self.relevant_doc_ids}

    @property
    def qid(self) -> str:
        return str(self.meta.get("id") or self.query)


def load_eval_jsonl(path: str | Path, *, limit: int | None = None) -> list[EvalSample]:
    lines = [
        line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if limit is not None:
        lines = lines[:limit]
    out: list[EvalSample] = []
    for i, line in enumerate(lines, 1):
        obj = json.loads(line)
        if not isinstance(obj, dict) or not obj.get("query"):
            raise ValueError(f"Invalid eval sample at line {i}: missing 'query'")
        obj.setdefault("meta", {})
        obj["meta"].setdefault("id", f"q{i:03d}")
        out.append(EvalSample(**{k: v for k, v in obj.items() if k in EvalSample.__dataclass_fields__}))
    return out


def save_eval_jsonl(path: str | Path, samples: Iterable[EvalSample]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")


def samples_to_qrels(samples: Iterable[EvalSample]) -> dict[str, dict[str, int]]:
    return {s.qid: dict(s.qrels) for s in samples if s.qrels}


def samples_to_retrieved(samples: Iterable[EvalSample]) -> dict[str, list[str]]:
    return {s.qid: list(s.retrieved_doc_ids) for s in samples}
