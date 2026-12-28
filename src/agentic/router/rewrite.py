# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""多轮会话改写：语义补全（指代消解）、同义词替换、Step-forward。

规则层先做确定性改写（离线可用），配置了真实 LLM 时再做语义补全与 Step-forward。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from ..config import AgenticConfig
from ..llm import ChatModel, create_chat_model

SYNONYMS: dict[str, str] = {
    "咋": "如何", "怎么弄": "如何操作", "多久": "多长时间", "几号": "具体日期",
    "钱": "费用", "报销钱": "报销金额", "休假": "年假", "请假": "休假",
}

ANAPHORA = ("它", "这个", "那个", "这个政策", "上面的", "刚才", "前者", "后者", "还", "那")


@dataclass
class RewriteResult:
    original: str
    rewritten: str
    strategy: str = "none"  # none | rule | llm
    evidence: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.evidence is None:
            self.evidence = []


class QueryRewriter:
    def __init__(self, cfg: AgenticConfig | None = None, llm: ChatModel | None = None):
        self.cfg = cfg or AgenticConfig.load()
        self.llm = llm or create_chat_model(self.cfg.llm)

    def rewrite(
        self,
        query: str,
        history: Iterable[dict[str, Any]] | None = None,
        *,
        step_forward: bool = False,
    ) -> RewriteResult:
        turns = list(history or [])
        last_user = ""
        for t in reversed(turns):
            if t.get("role") == "user":
                last_user = str(t.get("content", ""))
                break

        # 语义补全：含指代词且存在上一轮时，拼入上一轮上下文
        # 避免把与上一轮几乎相同的独立问题误判为省略句
        has_anaphora = any(a in query for a in ANAPHORA)
        no_anaphora_short = len(query) <= 6 and last_user and query not in last_user
        need_context = (has_anaphora and bool(last_user)) or no_anaphora_short
        rewritten = query
        evidence: list[str] = []
        if need_context and last_user and query.strip() != last_user.strip():
            rewritten = f"{last_user}；{query}"
            evidence.append("semantic_completion")

        # 同义词替换
        for src, dst in SYNONYMS.items():
            if src in rewritten:
                rewritten = rewritten.replace(src, dst)
                evidence.append("synonym")
                break

        # 配置了真实 LLM 时，用 Step-forward 抽出更通用的检索问题
        if self.cfg.llm.enabled and (step_forward or need_context):
            try:
                resp = self.llm.invoke(
                    [
                        {"role": "system", "content": (
                            "你是多轮对话查询改写器。结合对话历史，把当前问题改写为独立、完整、"
                            "适合知识库检索的问题；做指代消解与必要同义词替换，可适度 Step-forward 抽象，"
                            "只输出改写后的问题。"
                        )},
                        {"role": "user", "content": (
                            f"历史：\n{self._format_history(turns)}\n\n当前问题：{query}"
                        )},
                    ]
                )
                cand = (resp.content or "").strip()
                if cand:
                    rewritten = cand
                    evidence.append("step_forward")
                    return RewriteResult(query, rewritten, "llm", evidence)
            except Exception:  # noqa: BLE001
                pass

        return RewriteResult(
            query, rewritten, "rule" if evidence else "none", evidence
        )

    @staticmethod
    def _format_history(turns: list[dict[str, Any]]) -> str:
        lines = []
        for t in turns[-6:]:
            lines.append(f"{t.get('role', 'user')}: {t.get('content', '')}")
        return "\n".join(lines)


def clean_query(query: str) -> str:
    return re.sub(r"\s+", " ", query).strip()
