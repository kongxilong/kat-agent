# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Spinner、运行日志与 RAGAS/过程评测单测（全部离线可运行）。"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pytest

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.evaluation import (
    EvalSample,
    compute_process_metrics,
    evaluate_pipeline,
    evaluate_retriever,
    is_ragas_available,
    load_eval_jsonl,
    run_offline_quality,
    run_ragas,
)
from src.agentic.evaluation.ragas_adapter import _make_modern_embedding_cls
from src.agentic.harness import AgentRuntime, InterruptController, Spinner, ToolRegistry
from src.agentic.knowledge import HybridRetriever, KnowledgeIngestor, register_knowledge_tools
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.observability import (
    AgentEvent,
    EventLogger,
    EventReporter,
    progress_from_callback,
)
from src.agentic.pipeline import AgenticPipeline
from src.agentic.storage import LocalStore


class ScriptedLLM:
    def __init__(self, responses: list[Any], name: str = "scripted"):
        self.responses = list(responses)
        self.model_name = name
        self.calls = 0

    def bind_tools(self, tools: Any) -> "ScriptedLLM":
        return self

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        item = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item


class FakeEmbedder:
    """确定性 8 维向量：按关键词哈希映射，保证离线可复现。"""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def embed(self, texts: Any, batch_size: int = 64) -> np.ndarray:
        rows = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for ch in str(text):
                vec[ord(ch) % self.dim] += 1.0
            norm = np.linalg.norm(vec) or 1.0
            rows.append(vec / norm)
        return np.asarray(rows, dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _cfg(tmp_path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "eval.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = True
    cfg.tool_retry_backoff = 0.0
    cfg.tool_parallel = True
    cfg.rerank_enabled = False
    cfg.embed_dim = 8
    return cfg


def test_spinner_lifecycle_and_event_progress():
    stream = io.StringIO()
    sp = Spinner(interval=0.02, enabled=True, stream=stream)
    sp.start("加载中")
    assert sp.is_running()
    sp.update("调用工具 " + "x" * 200)
    sp.on_event(AgentEvent(name="llm_start", message="LLM 推理中…"))
    sp.stop()
    assert not sp.is_running()
    out = stream.getvalue()
    assert "\r" in out and ("|" in out or "/" in out or "-" in out or "\\" in out)
    assert "…" in out  # 长消息被截断

    seen: list[str] = []
    reporter = EventReporter(progress=progress_from_callback(seen.append))
    reporter.emit("llm_start", message="推理中")
    assert seen == ["推理中"]


def test_event_logger_structured_jsonl(tmp_path):
    cfg = _cfg(tmp_path)
    logger = EventLogger(cfg, enabled=True)
    rep = EventReporter(event_logger=logger)
    rep.emit("run_start", query="年假怎么申请？")
    rep.emit("tool_call_start", tool="knowledge_search", arguments={"query": "年假"})

    events = logger.read_events()
    assert len(events) == 2
    assert events[0]["name"] == "run_start"
    assert events[0]["data"]["query"] == "年假怎么申请？"
    assert events[1]["data"]["tool"] == "knowledge_search"
    assert len(logger.read_events(name="tool_call_start")) == 1
    assert len(logger.read_events(run_id="not-exists")) == 0
    assert "tool_call_start" in logger.text_path.read_text(encoding="utf-8")
    assert json.loads(logger.jsonl_path.read_text(encoding="utf-8").splitlines()[0])["name"] == "run_start"


def test_runtime_emits_llm_tool_context_events(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.token_window = 120
    cfg.context_summary_trigger_turns = 1
    cfg.context_recent_turns = 2
    cfg.context_check_after_llm = True
    registry = ToolRegistry(cfg)
    registry.register("echo", "回显输入", lambda text: f"echo:{text}")
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": "hi"})]),
        LLMResponse(content="完成"),
    ])
    rt = AgentRuntime(cfg, registry, llm=llm, interrupt=InterruptController(install_signal=False))
    reporter = EventReporter(event_logger=None)
    res = rt.run("请回显", reporter=reporter)
    assert res.answer == "完成"
    names = [e.name for e in reporter.events]
    for required in ("run_start", "llm_start", "llm_end", "tool_batch_start", "tool_call_start",
                     "tool_call_end", "tool_batch_end", "run_end"):
        assert required in names, f"missing event: {required}"
    assert any(e.data.get("tool") == "echo" for e in reporter.events if e.name == "tool_call_start")


def test_parallel_tools_keep_reporter_context(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.tool_parallel = True
    registry = ToolRegistry(cfg)
    registry.register("slow", "慢工具", lambda v: f"s:{v}")
    registry.register("fast", "快工具", lambda v: f"f:{v}")
    llm = ScriptedLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="c1", name="slow", arguments={"v": "1"}),
            ToolCall(id="c2", name="fast", arguments={"v": "2"}),
        ]),
        LLMResponse(content="done"),
    ])
    rt = AgentRuntime(cfg, registry, llm=llm, interrupt=InterruptController(install_signal=False))
    rep = EventReporter(event_logger=None)
    rt.run("并发", reporter=rep)
    tools_logged = [e.data.get("tool") for e in rep.events if e.name == "tool_call_start"]
    assert sorted(tools_logged) == ["fast", "slow"]
    assert all(e.run_id == rep.run_id for e in rep.events)


def test_process_metrics_mrr_recall_precision():
    qrels = {"q1": {"d2": 1, "d3": 1}, "q2": {"d1": 1}}
    retrieved = {"q1": ["d1", "d2", "d4", "d3"], "q2": ["d4", "d3", "d1"]}
    m = compute_process_metrics(retrieved, qrels, ks=(1, 3, 5))
    assert m["queries"] == 2
    assert m["recall@1"] == 0.0
    assert m["recall@3"] == pytest.approx(0.75)  # q1=0.5, q2=1.0
    assert m["recall@5"] == 1.0
    assert m["mrr@3"] == pytest.approx(0.4167, abs=1e-4)  # q1=1/2, q2=1/3
    assert m["hit@3"] == 1.0
    assert m["precision@3"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["map@5"] > 0


def test_ragas_availability_and_offline_quality(tmp_path):
    cfg = _cfg(tmp_path)
    assert is_ragas_available() is True
    samples = [
        EvalSample(
            query="年假怎么申请？",
            relevant_doc_ids=["leave_policy"],
            reference_answer="在 OA 系统提交年假申请，提前至少 3 个工作日，由直属主管审批。",
            reference_contexts=["在 OA 系统「休假管理」模块提交年假申请，提前至少 3 个工作日，由直属主管审批。"],
            answer="在 OA 系统提交年假申请，提前至少 3 个工作日由主管审批。",
            retrieved_contexts=["在 OA 系统「休假管理」模块提交年假申请，提前至少 3 个工作日，由直属主管审批。"],
            retrieved_doc_ids=["leave_policy"],
        )
    ]
    out = run_offline_quality(samples)
    assert out["backend"] == "offline_heuristic"
    assert out["metrics"]["faithfulness"] > 0.5
    assert out["metrics"]["context_recall"] > 0.5
    assert out["metrics"]["answer_correctness"] > 0.3

    # 0.4.x 现代 Embedding 适配器符合 BaseRagasEmbedding 类型
    from ragas.embeddings.base import BaseRagasEmbedding

    emb = _make_modern_embedding_cls()(FakeEmbedder())
    assert isinstance(emb, BaseRagasEmbedding)
    assert len(emb.embed_text("年假")) == 8

    # 未配置真实 LLM 时给出明确提示
    with pytest.raises(RuntimeError, match="需要配置真实"):
        run_ragas(samples, cfg=cfg)

    # 配置真实 LLM 端点后，ragas 0.4 指标可正常构造（不发起网络请求）
    from src.agentic.evaluation.ragas_adapter import build_ragas_embedding, build_ragas_llm

    cfg.llm = LLMConfig(base_url="https://api.example.com/v1", api_key="test", model="demo")
    ragas_llm = build_ragas_llm(cfg)
    ragas_emb = build_ragas_embedding(cfg, FakeEmbedder())
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    assert Faithfulness(llm=ragas_llm).name == "faithfulness"
    assert AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb).name == "answer_relevancy"


def test_evaluate_retriever_and_pipeline(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.llm = LLMConfig()  # 离线 Mock
    emb = FakeEmbedder(cfg.embed_dim)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        store.hybrid._embedder = emb
        ing = KnowledgeIngestor(cfg, store, llm=ScriptedLLM([LLMResponse(content="摘要")]))
        ing.embedder = emb
        ing.ingest([
            {"doc_id": "leave_policy", "title": "年假", "text": "年假需在 OA 系统提交申请，提前至少 3 个工作日，由直属主管审批。"},
            {"doc_id": "expense_policy", "title": "报销", "text": "一线城市住宿标准为每晚 500 元以内，需提供正规发票。"},
        ], mode="full")

        from src.agentic.retrieval import HeuristicReranker

        noop_reranker = HeuristicReranker(weight=0.0)
        retriever = HybridRetriever(cfg, store, embedder=emb, reranker=noop_reranker)
        samples = [
            EvalSample(
                query="年假怎么申请？",
                relevant_doc_ids=["leave_policy"],
                reference_answer="在 OA 系统提交申请，提前至少 3 个工作日，由直属主管审批。",
                reference_contexts=["年假需在 OA 系统提交申请，提前至少 3 个工作日，由直属主管审批。"],
            ),
            EvalSample(
                query="一线城市住宿标准是多少？",
                relevant_doc_ids=["expense_policy"],
                reference_answer="每晚 500 元以内，需提供正规发票。",
                reference_contexts=["一线城市住宿标准为每晚 500 元以内，需提供正规发票。"],
            ),
        ]
        ret_report = evaluate_retriever(retriever, samples, ks=(1, 3, 5), quality_backend="offline")
        assert ret_report.process["recall@5"] == 1.0
        assert ret_report.process["mrr@3"] > 0
        assert "faithfulness" in ret_report.quality["metrics"]

        pipe = AgenticPipeline(cfg, store=store, llm=ScriptedLLM([LLMResponse(content="摘要")]))
        pipe.retriever.reranker = noop_reranker
        pipe.retriever.backend._embedder = emb
        pipe.retriever.embedder = emb
        pipe.crag.retriever = pipe.retriever
        pipe.ingestor.embedder = emb
        class AutoKnowledgeLLM:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                if any(m.get("role") == "tool" for m in messages):
                    return LLMResponse(content="在 OA 系统提交申请，提前至少 3 个工作日由主管审批。")
                q = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
                return LLMResponse(content="", tool_calls=[
                    ToolCall(id="c1", name="knowledge_search", arguments={"query": q})
                ])

        pipe.runtime.llm = AutoKnowledgeLLM()
        pipe_report = evaluate_pipeline(
            pipe, samples, ks=(1, 3, 5), quality_backend="offline", use_cache=False
        )
        assert pipe_report.process["recall@5"] == 1.0
        assert pipe_report.runtime_stats["llm_calls"] >= 2
        assert pipe_report.runtime_stats["tool_calls"] >= 1
        assert "answer_correctness" in pipe_report.quality["metrics"]


def test_load_eval_jsonl(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text(
        json.dumps({"query": "问题一", "relevant_doc_ids": ["d1"]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows = load_eval_jsonl(path)
    assert len(rows) == 1
    assert rows[0].qrels == {"d1": 1}
    assert rows[0].meta["id"] == "q001"
