# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""多轮追问/历史回顾不应被误判为闲聊（规则 + 模型分类防御 + Prompt）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.agentic.config import AgenticConfig
from src.agentic.llm import LLMResponse
from src.agentic.prompts import prompt_loader
from src.agentic.router import IntentRouter


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "intent.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = False
    cfg.skills_dir = str(tmp_path)
    cfg.llm.base_url = "http://localhost:1"
    cfg.llm.api_key = "EMPTY"
    cfg.llm.model = "fake-model"
    return cfg


class _StubCache:
    def get(self, query: str):
        return None


class _StubRewriter:
    def rewrite(self, query: str, history=None, **kwargs):
        return SimpleNamespace(rewritten=query, strategy="none", evidence=[])


class _FakeLLM:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[list[dict]] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return LLMResponse(content=self.content)


def _router(cfg: AgenticConfig, llm=None) -> IntentRouter:
    return IntentRouter(
        cfg, cache=_StubCache(), rewriter=_StubRewriter(),
        llm=llm or _FakeLLM('{"intent": "qa", "reason": "x"}'),
    )


def test_history_questions_route_to_qa_by_rule(tmp_path):
    cfg = _cfg(tmp_path)
    router = _router(cfg)
    for q in [
        "我上次问了什么？",
        "我们聊到哪里了？",
        "刚才说到哪了",
        "上一轮我问的问题是什么",
        "你好，我上次问了什么？",
        "谢谢，那这个多久到账？",
    ]:
        decision = router.route(q, history=[{"role": "user", "content": "年假怎么申请"}], use_cache=False)
        assert decision.intent == "qa", q


def test_pure_chitchat_still_routes_to_chitchat(tmp_path):
    cfg = _cfg(tmp_path)
    router = _router(cfg)
    for q in ["你好", "您好！", "在吗", "谢谢", "再见", "hello", "你好吗？"]:
        assert router.route(q, history=[], use_cache=False).intent == "chitchat", q


def test_model_classifier_chitchat_is_guarded_for_explicit_questions(tmp_path):
    cfg = _cfg(tmp_path)
    llm = _FakeLLM('{"intent": "chitchat", "reason": "greeting"}')
    router = _router(cfg, llm=llm)

    intent, reason = router.model_classify(
        "我上次问了什么？", history=[{"role": "user", "content": "年假怎么申请"}]
    )
    assert intent == "qa"
    assert "guard" in reason
    # 模型确实加载了外置 intent prompt，而不是硬编码
    system = llm.calls[0][0]["content"]
    assert system == prompt_loader.get_prompt("intent_classifier")
    assert "对话历史" in system and "qa" in system

    # 纯寒暄仍尊重模型分类
    intent2, _ = router.model_classify("你好", history=[])
    assert intent2 == "chitchat"


def test_route_uses_history_prompt_and_returns_qa_for_followup(tmp_path):
    cfg = _cfg(tmp_path)
    llm = _FakeLLM('{"intent": "chitchat", "reason": "smalltalk"}')
    router = _router(cfg, llm=llm)
    decision = router.route(
        "聊到哪里了？",
        history=[
            {"role": "user", "content": "年假怎么申请？"},
            {"role": "assistant", "content": "在 OA 提交流程。"},
        ],
        use_cache=False,
    )
    assert decision.intent == "qa"


def test_intent_prompt_document_contains_history_guard_rules():
    text = prompt_loader.get_prompt("intent_classifier")
    assert "我上次问了什么" in text
    assert "聊到哪里" in text
    assert "不能判为 chitchat" in text or "不得判为 chitchat" in text
