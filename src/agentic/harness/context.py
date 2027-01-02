# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""调用前/调用后 token 窗口检测与上下文压缩。

压缩优先级（均可通过 AGENTIC 配置）：
1. 中间/较早对话历史中的 tool 输出采用「预览」截断，仅保留前 N 字符；
2. 超出最近 N 轮的历史对话直接截断；
   3. 若组装后仍超出模型 token 窗口，对较早 M 轮历史做摘要，
   最终消息结构为：system_prompt + KAT.md 项目指令（稳定前缀） + 历史摘要 + 最近 N 轮对话。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from ..config import AgenticConfig
from ..io_log import io_context
from ..llm import ChatModel, create_chat_model
from ..observability import emit
from ..prompts import prompt_loader
from .disclosure import is_system_reminder_text

logger = logging.getLogger(__name__)

SUMMARY_MARKER = "[历史摘要]"
TOOL_PREVIEW_SUFFIX = "\n…[工具输出已截断，仅保留预览]"


def estimate_tokens(text: str) -> int:
    """中英混合 token 估算：汉字约 1.5 token/字，其余约 0.35 token/字符。"""
    if not text:
        return 0
    zh = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - zh
    return max(1, math.ceil(zh * 1.5 + other * 0.35))


# 单张图片的粗略 token 估算（多模态模型按图块计费，用固定值近似）
IMAGE_TOKEN_ESTIMATE = 850


def content_text(content: Any) -> str:
    """把消息 content（str 或多模态内容块）转为纯文本：图片块记为 ``[image]``。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in ("image_url", "image"):
                    parts.append("[image]")
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
                else:
                    parts.append(str(item.get("type") or ""))
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _content_tokens(content: Any) -> int:
    if isinstance(content, str):
        return estimate_tokens(content)
    if isinstance(content, list):
        total = 0
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("image_url", "image"):
                total += IMAGE_TOKEN_ESTIMATE
            else:
                total += estimate_tokens(content_text([item]) if not isinstance(item, str) else item)
        return total
    return estimate_tokens(str(content or ""))


def message_tokens(msg: BaseMessage) -> int:
    n = _content_tokens(msg.content)
    if isinstance(msg, AIMessage) and msg.tool_calls:
        n += sum(estimate_tokens(str(c.get("args", {}))) + 8 for c in msg.tool_calls)
    return n


def count_messages_tokens(messages: Iterable[BaseMessage]) -> int:
    return sum(message_tokens(m) for m in messages)


@dataclass
class ContextBudget:
    max_tokens: int
    tool_preview_chars: int = 2000
    recent_turns: int = 6
    preview_after_turns: int = 4
    summary_trigger_turns: int = 5
    summary_enabled: bool = True


@dataclass
class ContextResult:
    messages: list[BaseMessage]
    tokens: int
    budget: int
    truncated_tools: int = 0
    dropped_turns: int = 0
    summarized: bool = False
    summary: str = ""
    changed: bool = False


def _split_turns(messages: list[BaseMessage]) -> tuple[list[BaseMessage], list[list[BaseMessage]]]:
    """拆分固定前缀（system、KAT.md 项目指令等）与按 HumanMessage 划分的对话轮次。

    以 ``<system-reminder>`` 开头的 HumanMessage 是 harness 注入的上下文
    （KAT.md 项目指令 / 技能全文 / 召回记忆）：位于开头的作为稳定前缀保护，
    不会被历史截断或摘要；位于轮次中的属于当前轮次的延续，不另起一轮。
    """
    prefix: list[BaseMessage] = []
    turns: list[list[BaseMessage]] = []
    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        if isinstance(msg, HumanMessage) and not is_system_reminder_text(getattr(msg, "content", "")):
            break
        prefix.append(msg)
        idx += 1
    for msg in messages[idx:]:
        is_new_turn = bool(
            isinstance(msg, HumanMessage)
            and not is_system_reminder_text(getattr(msg, "content", ""))
        )
        if is_new_turn or not turns:
            turns.append([msg])
        else:
            turns[-1].append(msg)
    return prefix, turns


def _extract_summary(messages: list[BaseMessage]) -> tuple[str, list[BaseMessage]]:
    existing = ""
    others: list[BaseMessage] = []
    for m in messages:
        meta = getattr(m, "metadata", None)
        if isinstance(m, SystemMessage) and isinstance(meta, dict) and meta.get("kat_summary"):
            existing = str(m.content)
        else:
            others.append(m)
    return existing, others


def _preview_tool_message(msg: ToolMessage, limit: int) -> ToolMessage:
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    if len(content) <= limit:
        return msg
    return ToolMessage(
        content=content[:limit] + TOOL_PREVIEW_SUFFIX,
        tool_call_id=msg.tool_call_id,
        name=msg.name,
    )


class ContextManager:
    def __init__(self, cfg: AgenticConfig, summarizer: ChatModel | None = None):
        self.cfg = cfg
        self._summarizer = summarizer

    @property
    def summarizer(self) -> ChatModel:
        if self._summarizer is None:
            self._summarizer = create_chat_model(self.cfg.llm)
        return self._summarizer

    def budget(self, model_name: str = "") -> ContextBudget:
        return ContextBudget(
            max_tokens=self.cfg.token_window_for(model_name),
            tool_preview_chars=self.cfg.context_tool_preview_chars,
            recent_turns=max(1, self.cfg.context_recent_turns),
            preview_after_turns=max(0, self.cfg.context_preview_after_turns),
            summary_trigger_turns=max(1, self.cfg.context_summary_trigger_turns),
            summary_enabled=self.cfg.context_summary_enabled,
        )

    def is_over_window(self, messages: list[BaseMessage], model_name: str = "") -> bool:
        return count_messages_tokens(messages) > self.budget(model_name).max_tokens

    def _summarize(
        self,
        turns: list[list[BaseMessage]],
        existing_summary: str = "",
        model_name: str = "",
    ) -> str:
        """对 early turns 生成摘要；模型失败或离线降级时走本地规则摘要。"""
        lines = [existing_summary] if existing_summary else []
        for turn in turns:
            for m in turn:
                if isinstance(m, ToolMessage):
                    text = str(m.content)[: self.cfg.context_tool_preview_chars]
                    lines.append(f"[tool:{m.name or ''}] {text}")
                elif isinstance(m, AIMessage) and m.content:
                    lines.append(f"[assistant] {str(m.content)[:400]}")
                elif isinstance(m, HumanMessage):
                    lines.append(f"[user] {content_text(m.content)[:400]}")
        raw = "\n".join(x for x in lines if x).strip()
        if not raw:
            return ""
        prompt = [
            {
                "role": "system",
                "content": prompt_loader.get_prompt("history_summarizer"),
            },
            {"role": "user", "content": raw},
        ]
        try:
            with io_context(0, "summarize"):
                resp = self.summarizer.invoke(prompt)
            content = (resp.content or "").strip()
            if content and not content.startswith("[离线模型]"):
                return content[:2000]
        except Exception as exc:  # noqa: BLE001 - 摘要失败不应阻断主链路
            logger.warning("history summarization failed: %s", exc)
            emit("llm_error", message="历史摘要失败", phase="summarize", error=str(exc))
        return raw[:1500]

    def fit(
        self,
        messages: list[BaseMessage],
        model_name: str = "",
        *,
        force_summary: bool = False,
        phase: str = "",
    ) -> ContextResult:
        """压缩消息至 token 窗口内；返回压缩结果与是否发生变化。

        步骤：
        1. 较早轮次的 tool 输出做预览截断；
        2. 超过 recent_turns 的轮次截断；
        3. 仍超限时（或 force_summary=True）对早期 summary_trigger_turns 轮做摘要，
           组装 system_prompt + KAT.md 指令 + 历史摘要 + 最近 n 轮对话。
        """
        b = self.budget(model_name)
        original_tokens = count_messages_tokens(messages)
        existing_summary, clean = _extract_summary(messages)
        prefix, turns = _split_turns(clean)
        truncated_tools = 0
        dropped_turns = 0
        summarized = False
        summary = existing_summary

        # 1) 中间 / 较早历史中的 tool 输出仅保留预览
        total_turns = len(turns)
        for i, turn in enumerate(turns):
            # i 越小越早；保留最近 preview_after_turns 轮的完整 tool 输出
            if total_turns - i <= b.preview_after_turns:
                continue
            new_turn = []
            for m in turn:
                if isinstance(m, ToolMessage) and len(content_text(m.content)) > b.tool_preview_chars:
                    new_turn.append(_preview_tool_message(m, b.tool_preview_chars))
                    truncated_tools += 1
                else:
                    new_turn.append(m)
            turns[i] = new_turn

        # 2) 超过最近 N 轮的部分截断
        if len(turns) > b.recent_turns:
            dropped = turns[: len(turns) - b.recent_turns]
            dropped_turns = len(dropped)
            if b.summary_enabled:
                # 摘要窗口：被截断轮次 + 早期 summary_trigger_turns 轮
                early = turns[: min(b.summary_trigger_turns, len(turns) - b.recent_turns + dropped_turns)]
                summary = self._summarize(early, summary, model_name)
                summarized = True
            turns = turns[-b.recent_turns:]

        # 3) 仍超限 / 强制摘要：对较早 summary_trigger_turns 轮做摘要并收紧轮次
        def assemble() -> list[BaseMessage]:
            out = list(prefix)
            if summary:
                meta = SystemMessage(
                    content=f"{SUMMARY_MARKER}\n{summary}",
                    metadata={"kat_summary": True},
                )
                out.append(meta)
            for t in turns:
                out.extend(t)
            return out

        assembled = assemble()
        if (force_summary or count_messages_tokens(assembled) > b.max_tokens) and b.summary_enabled and len(turns) > 1:
            n_early = min(b.summary_trigger_turns, len(turns) - 1)
            if n_early > 0:
                summary = self._summarize(turns[:n_early], summary, model_name)
                summarized = True
                turns = turns[n_early:]

        assembled = assemble()
        # 4) 摘要自身可能过长：按剩余预算逐步裁剪摘要
        if summary and count_messages_tokens(assembled) > b.max_tokens:
            while summary and count_messages_tokens(assembled) > b.max_tokens:
                summary = summary[: max(0, len(summary) - max(10, len(summary) // 5))]
                assembled = assemble()
        # 5) 兜底：若仍超限，逐轮丢弃最早的历史，至少保留最后一轮
        while count_messages_tokens(assembled) > b.max_tokens and len(turns) > 1:
            turns.pop(0)
            dropped_turns += 1
            assembled = assemble()

        final_tokens = count_messages_tokens(assembled)
        changed = assembled != messages or final_tokens != original_tokens
        if changed or force_summary or summarized:
            emit(
                "context_compress",
                message="上下文窗口压缩（工具预览/历史截断/摘要）",
                phase=phase,
                model=model_name,
                original_tokens=original_tokens,
                final_tokens=final_tokens,
                budget=b.max_tokens,
                truncated_tools=truncated_tools,
                dropped_turns=dropped_turns,
                summarized=summarized,
                summary=summary[:300] if summary else "",
                force_summary=force_summary,
            )
        return ContextResult(
            messages=assembled,
            tokens=final_tokens,
            budget=b.max_tokens,
            truncated_tools=truncated_tools,
            dropped_turns=dropped_turns,
            summarized=summarized,
            summary=summary,
            changed=changed,
        )
