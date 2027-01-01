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
from ..prompts import prompt_loader
from .cache import CacheHit, SemanticCache
from .rewrite import QueryRewriter, RewriteResult

INTENT_LABELS = ("chitchat", "handoff", "qa")

# 明确提问的信号：问号或常见疑问词
_QUESTION_RE = re.compile(
    r"[?？]|什么|啥|哪|吗|呢|多少|多久|怎么|如何|为什么|为何|是否|可否|能否|几|谁|何时"
)
# 指代对话历史 / 上下文的信号（“我上次问了什么”“聊到哪里了”等）
_HISTORY_REF_RE = re.compile(
    r"上次|上回|刚才|刚刚|之前|前面|上一轮|上一条|上一个问题|上文|前文|"
    r"聊到哪|说到哪|问到哪|对话历史|聊天记录|"
    r"我(?:问|说)了(?:什么|啥|哪些)|我们(?:聊|说|谈)了?|回顾|总结一下"
)
# 纯寒暄词与语气词：从句子中剥离后若几乎无剩余内容，才视为纯闲聊
_CHITCHAT_WORDS = (
    "thank you", "thanks", "hello", "早上好", "上午好", "下午好", "晚上好", "晚安",
    "你好", "您好", "在吗", "谢谢", "多谢", "感谢", "再见", "拜拜", "哈喽", "hi", "hey",
    "bye", "好的", "嗯", "哦", "啊", "啦", "呀", "呢", "吗", "吧", "了", "的", "哈",
)
_PUNCT_RE = re.compile(r"[\s!！。.,，?？~～、…:：;；]+")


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

    def looks_like_question(self, query: str) -> bool:
        """用户是否在明确提问（含问号或疑问词）。"""
        return bool(_QUESTION_RE.search(str(query or "")))

    def is_pure_chitchat(self, query: str) -> bool:
        """剥离寒暄词与语气词后几乎无剩余内容，才算纯闲聊（避免误杀带寒暄的提问）。"""
        text = str(query or "").strip().lower()
        if not text:
            return False
        for word in sorted(
            set(_CHITCHAT_WORDS) | {str(k).lower() for k in self.cfg.chitchat_keywords},
            key=len,
            reverse=True,
        ):
            if word:
                text = text.replace(word, "")
        text = _PUNCT_RE.sub("", text)
        return len(text) <= 1

    def is_history_question(self, query: str) -> bool:
        """是否在询问/引用此前的对话历史（如“我上次问了什么？”“聊到哪里了？”）。"""
        text = str(query or "")
        if not _HISTORY_REF_RE.search(text):
            return False
        if self.is_pure_chitchat(text):
            return False
        return True

    def rule_classify(self, query: str) -> str | None:
        low = query.lower().strip()
        if any(k in low for k in self.cfg.handoff_keywords):
            return "handoff"
        # 询问历史 / 明确提问：不能被寒暄关键词误判为闲聊，直接归入 qa
        if self.is_history_question(low):
            return "qa"
        has_chitchat_kw = any(k in low for k in self.cfg.chitchat_keywords)
        if has_chitchat_kw and len(low) <= 20:
            if self.looks_like_question(low) and not self.is_pure_chitchat(low):
                return "qa"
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
                    {"role": "system", "content": prompt_loader.get_prompt("intent_classifier")},
                    {"role": "user", "content": f"历史：\n{history_text}\n\n当前问题：{query}"},
                ]
            )
            data = json.loads((resp.content or "").strip().strip("`"))
            intent = str(data.get("intent", "qa")).lower()
            reason = str(data.get("reason", ""))
            if intent in INTENT_LABELS:
                # 防御性兜底：历史回顾类或明确提问即使被模型判成 chitchat，也纠正为 qa
                if intent == "chitchat" and (
                    self.is_history_question(query)
                    or (self.looks_like_question(query) and not self.is_pure_chitchat(query))
                ):
                    return "qa", f"{reason}（guard:explicit_question）"
                return intent, reason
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
