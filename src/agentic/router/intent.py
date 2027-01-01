# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""前置意图识别与路由：规则匹配 + 语义缓存 + 小模型分类。

分流结果：
- chitchat：闲聊，直接轻量回复，不进复杂 Agent；
- handoff：转人工，附上下文摘要，不进复杂 Agent；
- qa：复杂问答，命中缓存直接返回，否则把原始 query 连同历史交给 Agent Harness。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..config import AgenticConfig
from ..llm import ChatModel, create_chat_model
from .cache import CacheHit, SemanticCache
from .rewrite import QueryRewriter, RewriteResult

INTENT_LABELS = ("chitchat", "handoff", "qa")


@dataclass
class RouteDecision:
    intent: str  # chitchat | handoff | qa
    rewritten_query: str
    cache_hit: CacheHit | None = None
    rewrite_info: RewriteResult | None = None
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class IntentRouter:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        cache: SemanticCache | None = None,
        rewriter: QueryRewriter | None = None,
        llm: ChatModel | None = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.cache = cache or SemanticCache(self.cfg)
        self.rewriter = rewriter or QueryRewriter(self.cfg)
        self.llm = llm or create_chat_model(self.cfg.llm)

    def rule_classify(self, query: str) -> str | None:
        low = query.lower().strip()
        if any(k in low for k in self.cfg.handoff_keywords):
            return "handoff"
        if any(k in low for k in self.cfg.chitchat_keywords) and len(low) <= 20:
            return "chitchat"
        # 寒暄/礼貌语正则兜底
        if re.fullmatch(r"[\s!！。.,，?？~～]*(你好|您好|hi|hello|在吗|谢谢|多谢|再见|bye)[\s!！。.,，?？~～]*", low):
            return "chitchat"
        return None

    def model_classify(self, query: str, history: list[dict[str, Any]] | None = None) -> tuple[str, str]:
        """小模型/LLM 分类；离线时返回 qa。"""
        if not self.cfg.llm.enabled:
            return "qa", "offline-default"
        try:
            history_text = "\n".join(
                f"{t.get('role')}: {t.get('content', '')}" for t in (history or [])[-4:]
            )
            resp = self.llm.invoke(
                [
                    {"role": "system", "content": (
                        "你是客服意图分类器。输出 JSON：{\"intent\": \"chitchat|handoff|qa\", \"reason\": \"简短理由\"}。"
                        "闲聊=寒暄/致谢；转人工=投诉/要求人工/情绪激烈；复杂问答=业务知识咨询。"
                    )},
                    {"role": "user", "content": f"历史：\n{history_text}\n\n当前问题：{query}"},
                ]
            )
            data = json.loads((resp.content or "").strip().strip("`"))
            intent = str(data.get("intent", "qa")).lower()
            if intent in INTENT_LABELS:
                return intent, str(data.get("reason", ""))
        except Exception:  # noqa: BLE001
            pass
        return "qa", "fallback"

    def route(
        self,
        query: str,
        history: list[dict[str, Any]] | None = None,
        *,
        use_cache: bool = True,
    ) -> RouteDecision:
        # 1) 规则匹配（最便宜）
        rule = self.rule_classify(query)
        if rule:
            return RouteDecision(rule, query, reason="rule", meta={"rule": rule})

        # 2) 语义缓存（精准 + 向量）
        # 多轮带指代时先改写再查缓存
        rewrite_info = self.rewriter.rewrite(query, history)
        lookup_q = rewrite_info.rewritten if rewrite_info.strategy != "none" else query
        if use_cache:
            hit = self.cache.get(lookup_q)
            if hit:
                return RouteDecision(
                    "qa", lookup_q, cache_hit=hit, rewrite_info=rewrite_info,
                    reason=f"cache:{hit.level}", meta={"similarity": hit.similarity},
                )

        # 3) 模型分类
        intent, reason = self.model_classify(query, history)
        return RouteDecision(
            intent, lookup_q, rewrite_info=rewrite_info,
            reason=f"model:{reason}", meta={"classifier": "llm" if self.cfg.llm.enabled else "offline"},
        )
