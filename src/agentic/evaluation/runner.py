# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""端到端 RAG 评测编排：过程指标（MRR/Recall@K）+ RAGAS 结果指标。

支持三种评测入口：
1. ``evaluate_pipeline``：跑完整客服链路（路由/记忆/Harness/工具/检索），
   从运行事件中抽取真实检索 doc_id 与上下文，计算过程 + 结果指标；
2. ``evaluate_retriever``：只跑检索链路，快速做 MRR@K / Recall@K 回归；
3. ``evaluate_samples``：对已保存的 answer / retrieved_contexts 直接打分。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Sequence

from ..config import AgenticConfig
from ..observability import AgentEvent, EventReporter, get_reporter, new_request_id
from .dataset import EvalSample, samples_to_qrels, samples_to_retrieved
from .metrics import compute_process_metrics, dedupe_doc_ids
from .ragas_adapter import is_ragas_available, run_offline_quality, run_ragas


@dataclass
class EvalReport:
    mode: str
    quality_backend: str
    process: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, Any] = field(default_factory=dict)
    runtime_stats: dict[str, Any] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    notice: str = ""
    latency_ms: float = 0.0
    run_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_quality_backend(backend: str, cfg: AgenticConfig) -> tuple[str, str]:
    if backend in ("none", "off"):
        return "none", ""
    if backend in ("offline", "offline_heuristic"):
        return "offline_heuristic", ""
    if backend == "ragas":
        if not is_ragas_available():
            return "offline_heuristic", "未安装 ragas，已自动降级为离线启发式近似指标"
        if not cfg.llm.enabled:
            return "offline_heuristic", "未配置真实 LLM，RAGAS 指标已降级为离线启发式近似"
        return "ragas", ""
    # auto
    if is_ragas_available() and cfg.llm.enabled:
        return "ragas", ""
    return "offline_heuristic", (
        "自动使用离线启发式近似指标（安装 ragas 且配置真实 LLM 后自动启用 RAGAS）"
    )


def _quality_eval(
    samples: list[EvalSample],
    backend: str,
    cfg: AgenticConfig,
    metric_names: Iterable[str] | None = None,
) -> dict[str, Any]:
    if backend == "ragas":
        try:
            return run_ragas(samples, cfg=cfg, metric_names=metric_names)
        except Exception as exc:  # noqa: BLE001 - RAGAS 失败不阻断过程指标
            out = run_offline_quality(samples, metric_names=metric_names)
            out["notice"] = f"RAGAS 评测失败，已降级为启发式近似：{exc}"
            return out
    if backend == "offline_heuristic":
        return run_offline_quality(samples, metric_names=metric_names)
    return {"backend": "none", "metrics": {}, "samples": []}


def _collect_runtime_stats(events: list[Any], samples: list[EvalSample]) -> dict[str, Any]:
    def count(name: str) -> int:
        return sum(1 for e in events if e.name == name)

    compressions = [e for e in events if e.name == "context_compress"]
    routes = [e for e in events if e.name == "route_decision"]
    expected = [s.expected_intent for s in samples if s.expected_intent]
    route_hits = sum(
        1 for e, s in zip(routes, [s for s in samples if s.expected_intent])
        if e.data.get("intent") == s.expected_intent
    )
    return {
        "llm_calls": count("llm_start"),
        "llm_errors": count("llm_error"),
        "llm_fallbacks": count("llm_fallback"),
        "tool_calls": count("tool_call_start"),
        "tool_errors": count("tool_call_error"),
        "retrievals": count("retrieval"),
        "context_compressions": len(compressions),
        "tool_preview_truncated": sum(
            int(e.data.get("truncated_tools") or 0) for e in compressions
        ),
        "history_turns_dropped": sum(int(e.data.get("dropped_turns") or 0) for e in compressions),
        "summarizations": sum(1 for e in compressions if e.data.get("summarized")),
        "cache_hits": count("cache_hit"),
        "interrupts": count("interrupt_detected"),
        "route_accuracy": round(route_hits / len(expected), 4) if expected else None,
    }


def _from_events(sample_events: list[Any]) -> tuple[list[str], list[str]]:
    doc_ids: list[str] = []
    contexts: list[str] = []
    for ev in sample_events:
        if ev.name != "retrieval":
            continue
        for d in ev.data.get("doc_ids") or []:
            if d not in doc_ids:
                doc_ids.append(d)
        for c in ev.data.get("contexts") or []:
            if c not in contexts:
                contexts.append(c)
    return dedupe_doc_ids(doc_ids), contexts


def evaluate_samples(
    samples: list[EvalSample],
    *,
    ks: Sequence[int] = (1, 5, 10),
    quality_backend: str = "auto",
    cfg: AgenticConfig | None = None,
    metric_names: Iterable[str] | None = None,
) -> EvalReport:
    """对已生成 answer / retrieved_doc_ids / retrieved_contexts 的样本评测。"""
    cfg = cfg or AgenticConfig.load()
    backend, notice = _resolve_quality_backend(quality_backend, cfg)
    process = compute_process_metrics(
        samples_to_retrieved(samples), samples_to_qrels(samples), ks=ks
    )
    quality = _quality_eval(samples, backend, cfg, metric_names)
    return EvalReport(
        mode="samples",
        quality_backend=backend,
        process=process,
        quality=quality,
        notice=notice or quality.get("notice", ""),
        samples=[s.__dict__ for s in samples],
    )


def evaluate_pipeline(
    pipe: Any,
    samples: list[EvalSample],
    *,
    ks: Sequence[int] = (1, 5, 10),
    quality_backend: str = "auto",
    metric_names: Iterable[str] | None = None,
    use_cache: bool = False,
    progress: Callable[[Any], None] | None = None,
    parent: Any = None,
) -> EvalReport:
    """跑完整 AgenticPipeline，按运行事件抽取过程指标 + RAGAS 结果指标。"""
    t0 = time.perf_counter()
    cfg = pipe.cfg
    backend, notice = _resolve_quality_backend(quality_backend, cfg)
    parent = parent or get_reporter()
    all_events: list[Any] = []
    enriched: list[EvalSample] = []

    for i, sample in enumerate(samples, 1):
        if parent:
            parent.emit("evaluate", message=f"评测 {i}/{len(samples)}：{sample.query[:40]}",
                        index=i, total=len(samples), query=sample.query)
        rep = EventReporter(
            session_id=parent.session_id if parent else "",
            conversation_id=parent.conversation_id if parent else "",
            request_id=new_request_id(),
            progress=progress,
        )
        resp = pipe.handle(sample.query, use_cache=use_cache, reporter=rep)
        doc_ids, contexts = _from_events(rep.events)
        all_events.extend(rep.events)
        item = EvalSample(
            query=sample.query,
            relevant_doc_ids=list(sample.relevant_doc_ids),
            qrels=dict(sample.qrels),
            reference_contexts=list(sample.reference_contexts),
            reference_answer=sample.reference_answer,
            expected_intent=sample.expected_intent,
            answer=resp.answer,
            retrieved_contexts=contexts or list(sample.retrieved_contexts),
            retrieved_doc_ids=doc_ids,
            latency_ms=resp.latency_ms,
            meta=dict(sample.meta),
        )
        enriched.append(item)

    process = compute_process_metrics(
        samples_to_retrieved(enriched), samples_to_qrels(enriched), ks=ks
    )
    quality = _quality_eval(enriched, backend, cfg, metric_names)
    return EvalReport(
        mode="pipeline",
        quality_backend=backend,
        process=process,
        quality=quality,
        runtime_stats=_collect_runtime_stats(all_events, enriched),
        notice=notice or quality.get("notice", ""),
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        run_id=parent.run_id if parent else "",
        samples=[s.__dict__ for s in enriched],
    )


def evaluate_retriever(
    retriever: Any,
    samples: list[EvalSample],
    *,
    ks: Sequence[int] = (1, 5, 10),
    mode: str = "hybrid",
    top_k: int = 10,
    quality_backend: str = "none",
    cfg: AgenticConfig | None = None,
    metric_names: Iterable[str] | None = None,
    progress: Callable[[Any], None] | None = None,
    parent: Any = None,
) -> EvalReport:
    """只跑检索链路，快速计算 MRR@K / Recall@K / nDCG@K 等过程指标。"""
    t0 = time.perf_counter()
    cfg = cfg or getattr(retriever, "cfg", None) or AgenticConfig.load()
    backend, notice = _resolve_quality_backend(quality_backend, cfg)
    parent = parent or get_reporter()
    enriched: list[EvalSample] = []

    for i, sample in enumerate(samples, 1):
        if parent:
            parent.emit("evaluate", message=f"检索评测 {i}/{len(samples)}：{sample.query[:40]}",
                        index=i, total=len(samples), query=sample.query)
        if progress:
            progress(AgentEvent(name="evaluate", message=f"检索评测 {i}/{len(samples)}"))
        t1 = time.perf_counter()
        hits = retriever.search(sample.query, mode=mode, top_k=top_k)
        doc_ids = dedupe_doc_ids(h.doc_id for h in hits)
        contexts = [h.text[:1000] for h in hits[:top_k]]
        enriched.append(
            EvalSample(
                query=sample.query,
                relevant_doc_ids=list(sample.relevant_doc_ids),
                qrels=dict(sample.qrels),
                reference_contexts=list(sample.reference_contexts),
                reference_answer=sample.reference_answer,
                answer=sample.answer,
                retrieved_doc_ids=doc_ids,
                retrieved_contexts=contexts,
                latency_ms=round((time.perf_counter() - t1) * 1000, 2),
                meta=dict(sample.meta),
            )
        )

    process = compute_process_metrics(
        samples_to_retrieved(enriched), samples_to_qrels(enriched), ks=ks
    )
    quality = _quality_eval(enriched, backend, cfg, metric_names)
    return EvalReport(
        mode=f"retriever:{mode}",
        quality_backend=backend,
        process=process,
        quality=quality,
        runtime_stats={"avg_retrieval_latency_ms": round(
            sum(s.latency_ms for s in enriched) / len(enriched), 2
        ) if enriched else 0.0},
        notice=notice or quality.get("notice", ""),
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        run_id=parent.run_id if parent else "",
        samples=[s.__dict__ for s in enriched],
    )
