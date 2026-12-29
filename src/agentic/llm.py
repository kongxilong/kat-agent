# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""可插拔 LLM 适配层。

对外统一暴露 ChatModel 协议：invoke(messages) -> LLMResponse，bind_tools(tools)。
- 配置了 AGENTIC.LLM（或环境变量）时用 ChatOpenAI，兼容 OpenAI 协议服务；
- 未配置时降级为离线 MockChatModel：按确定性规则触发已注册工具并汇总结果，
  便于无密钥跑通全链路与自动化测试。
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

from .config import LLMConfig
from .observability import emit

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class ChatModel(Protocol):
    def bind_tools(self, tools: Iterable[dict[str, Any]]) -> "ChatModel": ...

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse: ...


def _to_langchain_messages(messages: list[dict[str, Any]]):
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    out = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            out.append(SystemMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
        elif role == "tool":
            out.append(
                ToolMessage(
                    content=content,
                    tool_call_id=m.get("tool_call_id", ""),
                    name=m.get("name", ""),
                )
            )
        else:
            out.append(HumanMessage(content=content))
    return out


class OpenAIChatModel:
    """基于 ChatOpenAI 的真实模型适配。"""

    def __init__(self, cfg: LLMConfig, tools: list[dict[str, Any]] | None = None):
        self.cfg = cfg
        self.tools = tools or []
        self._base = self._make_client()

    @property
    def model_name(self) -> str:
        return self.cfg.model

    def _make_client(self):
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "base_url": self.cfg.base_url,
            "api_key": self.cfg.api_key or "EMPTY",
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "timeout": self.cfg.timeout,
            "max_retries": self.cfg.max_retries,
        }
        return ChatOpenAI(**kwargs)

    def bind_tools(self, tools: Iterable[dict[str, Any]]) -> "OpenAIChatModel":
        return OpenAIChatModel(self.cfg, list(tools))

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        llm = self._base.bind_tools(self.tools) if self.tools else self._base
        ai = llm.invoke(_to_langchain_messages(messages))
        calls = [
            ToolCall(
                id=c.get("id") or uuid.uuid4().hex[:8],
                name=c["name"],
                arguments=c.get("args") or {},
            )
            for c in getattr(ai, "tool_calls", []) or []
        ]
        return LLMResponse(content=ai.content or "", tool_calls=calls)


class MockChatModel:
    """离线确定性模型：用于无密钥验证 ReAct 闭环与工具调用。

    规则：
    1. 若消息里已有 tool 角色的观测结果，则基于观测拼出最终回答；
    2. 否则根据当前用户问题与已注册工具的描述/关键词，选择至多一个工具发起调用；
    3. 没有匹配工具时直接返回可解释的兜底回答。
    """

    def __init__(self, cfg: LLMConfig | None = None, tools: list[dict[str, Any]] | None = None):
        self.cfg = cfg or LLMConfig()
        self.tools = tools or []

    @property
    def model_name(self) -> str:
        return self.cfg.model or "mock"

    def bind_tools(self, tools: Iterable[dict[str, Any]]) -> "MockChatModel":
        return MockChatModel(self.cfg, list(tools))

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        observations = [m for m in messages if m.get("role") == "tool"]
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = str(m.get("content", ""))
                break

        if observations:
            parts = []
            for obs in observations:
                content = str(obs.get("content", ""))
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict) and parsed.get("answer"):
                        parts.append(str(parsed["answer"]))
                        continue
                except (json.JSONDecodeError, TypeError):
                    pass
                parts.append(content[:600])
            return LLMResponse(content="\n\n".join(parts) or "（工具未返回有效内容）")

        # 离线摘要：当用户消息里带「证据：」时，直接摘出证据内容作为回答，避免回显提示词
        if "证据：" in user_text:
            evidence = user_text.split("证据：", 1)[1].strip()
            return LLMResponse(content=evidence[:1200] or "（无可用证据）")

        tool = self._pick_tool(user_text)
        if tool is not None:
            args = self._build_args(tool, user_text)
            call = ToolCall(
                id=f"mock_{uuid.uuid4().hex[:8]}",
                name=tool["name"],
                arguments=args,
            )
            return LLMResponse(content="", tool_calls=[call])

        return LLMResponse(content=f"[离线模型] 已收到：{user_text[:200]}")

    @staticmethod
    def _build_args(tool: dict[str, Any], user_text: str) -> dict[str, Any]:
        props = (tool.get("parameters") or {}).get("properties") or {}
        args: dict[str, Any] = {}
        for key, spec in props.items():
            jtype = spec.get("type")
            if "order_id" in key:
                m = re.search(r"\b(ORD\d{3,})\b", user_text, re.IGNORECASE)
                args[key] = m.group(1).upper() if m else user_text
            elif key in ("query", "question", "text"):
                args[key] = user_text
            elif jtype == "integer":
                args[key] = spec.get("default", 5)
            elif jtype == "number":
                args[key] = spec.get("default", 1.0)
            elif jtype == "boolean":
                args[key] = bool(spec.get("default", False))
            elif jtype in ("array", "object"):
                args[key] = spec.get("default", [] if jtype == "array" else {})
            elif "default" in spec:
                args[key] = spec["default"]
            elif key in ("conversation_id", "user_id"):
                args[key] = "default"
            elif key in ("dept", "mode", "path"):
                continue  # 可选过滤参数留空，由工具使用默认值
            else:
                args[key] = user_text
        return args

    def _pick_tool(self, user_text: str) -> dict[str, Any] | None:
        if not self.tools:
            return None
        text = user_text.lower()
        best: tuple[int, dict[str, Any]] | None = None
        for tool in self.tools:
            name = tool.get("name", "")
            desc = str(tool.get("description", "")).lower()
            keywords = list(tool.get("keywords") or [])
            score = 0
            for kw in keywords:
                if kw.lower() in text:
                    score += 3
            if name in ("knowledge_search", "rag_search") and score == 0:
                # 默认知识问答场景优先走检索工具
                score = 1
            elif desc and any(tok in text for tok in desc.split()[:8] if len(tok) > 2):
                score += 1
            if score > 0 and (best is None or score > best[0]):
                best = (score, tool)
        return best[1] if best else None


def classify_llm_error(exc: BaseException) -> str:
    """分类 LLM 调用错误，便于日志与限流/超时退避策略。"""
    text = f"{type(exc).__name__}: {exc}".lower()
    name = type(exc).__name__.lower()
    if "ratelimit" in name or "429" in text or "rate limit" in text or "quota" in text:
        return "rate_limit"
    if "timeout" in name or "timed out" in text or "timeout" in text:
        return "timeout"
    if "connection" in name or "connect" in text or "503" in text or "502" in text:
        return "connection"
    if "500" in text or "internal" in text or "overloaded" in text:
        return "server_error"
    return "other"


def is_retryable_error(exc: BaseException) -> bool:
    """是否值得切换模型重试。调用失败（含限流/超时/连接/服务端错误）均尝试 backup。"""
    return True


class FallbackChatModel:
    """主模型 + backup 模型循环重试包装器。

    按 ``max_retries`` 轮遍历候选模型列表（第 1 个为主模型，其余为 backup），
    检测到限流或任意调用失败时按指数退避后切换下一个模型，直到成功或耗尽尝试次数。
    对外仍满足 ChatModel 协议（invoke / bind_tools / model_name）。
    """

    def __init__(
        self,
        candidates: list[ChatModel],
        max_retries: int = 3,
        backoff: float = 0.5,
    ):
        if not candidates:
            raise ValueError("FallbackChatModel requires at least one candidate")
        self.candidates = list(candidates)
        self.max_retries = max(1, int(max_retries))
        self.backoff = max(0.0, float(backoff))
        self.last_errors: list[str] = []

    @property
    def model_name(self) -> str:
        return str(getattr(self.candidates[0], "model_name", "unknown"))

    def bind_tools(self, tools: Iterable[dict[str, Any]]) -> "FallbackChatModel":
        return FallbackChatModel(
            [c.bind_tools(tools) for c in self.candidates],
            max_retries=self.max_retries,
            backoff=self.backoff,
        )

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        total = self.max_retries * len(self.candidates)
        self.last_errors = []
        last_exc: Exception | None = None
        for attempt in range(1, total + 1):
            idx = (attempt - 1) % len(self.candidates)
            model = self.candidates[idx]
            name = str(getattr(model, "model_name", type(model).__name__))
            try:
                resp = model.invoke(messages)
                if attempt > 1:
                    logger.info("LLM fallback succeeded on attempt %d with %s", attempt, name)
                    emit(
                        "llm_fallback",
                        message=f"备用模型 {name} 调用成功",
                        model=name,
                        attempt=attempt,
                        ok=True,
                    )
                return resp
            except Exception as exc:  # noqa: BLE001 - 统一切换 backup 模型
                last_exc = exc
                kind = classify_llm_error(exc)
                msg = f"attempt={attempt} model={name} kind={kind} error={exc}"
                self.last_errors.append(msg)
                logger.warning("LLM call failed (%s); will try next backup", msg)
                emit(
                    "llm_fallback",
                    message=f"模型 {name} 失败，切换备用模型…",
                    model=name,
                    attempt=attempt,
                    ok=False,
                    kind=kind,
                    error=str(exc),
                )
                if attempt < total and is_retryable_error(exc):
                    time.sleep(self.backoff * (2 ** min(attempt - 1, 4)))
        raise RuntimeError(
            f"All LLM candidates failed after {total} attempts: {self.last_errors[-1]}"
        ) from last_exc


def create_chat_model(
    cfg: LLMConfig,
    *,
    max_retries: int | None = None,
    backoff: float | None = None,
) -> ChatModel:
    candidates = cfg.candidates()
    if not candidates:
        logger.info("AGENTIC.LLM 未配置，使用离线 MockChatModel")
        return MockChatModel(cfg)
    models: list[ChatModel] = [OpenAIChatModel(c) for c in candidates]
    retries = max_retries if max_retries is not None else cfg.fallback_retries
    delay = backoff if backoff is not None else cfg.retry_backoff
    if len(models) > 1 or retries > 1:
        return FallbackChatModel(models, max_retries=retries, backoff=delay)
    return models[0]
