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
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator, Protocol

from .config import LLMConfig
from .io_log import current_llm_phase, current_step, record_io
from .observability import emit
from .usage import estimate_tokens, record_llm_usage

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
    # 本次调用的 token 用量（API 精确值或离线估算值），由适配层填充
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@dataclass
class LLMStreamChunk:
    """流式 LLM 输出片段。

    - 中间片段：``text`` 为本次新增的文本增量；
    - 最后一片：``response`` 携带完整 ``LLMResponse``（含完整文本、tool_calls 与 usage），
      方便调用方在流式展示后直接复用原有非流式逻辑。
    """

    text: str = ""
    response: LLMResponse | None = None


def _chunk_text(content: Any) -> str:
    """从 LangChain chunk.content 中提取可展示文本（兼容 str 与内容块列表）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def _message_text(content: Any) -> str:
    """把消息 content（str 或多模态块列表）转为文本摘要：图片块记为 ``[image]``。"""
    if content is None:
        return ""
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
                    parts.append(json.dumps(item, ensure_ascii=False, default=str)[:200])
        return "\n".join(p for p in parts if p)
    return str(content)


def _usage_kwargs(usage: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0) or None,
        "cache_read_tokens": int(usage.get("cache_read_tokens") or 0),
        "cache_creation_tokens": int(usage.get("cache_creation_tokens") or 0),
        "source": usage.get("source", "estimated"),
    }


def _extract_usage(ai: Any, messages: list[dict[str, Any]], resp: LLMResponse) -> dict[str, Any]:
    """优先取 API 返回的精确 usage；缺失时按中英混合口径估算，保证每次调用都有记录。"""
    meta = getattr(ai, "usage_metadata", None)
    if isinstance(meta, dict) and meta.get("input_tokens") is not None and meta.get("output_tokens") is not None:
        details = meta.get("input_token_details") or {}
        inp = int(meta["input_tokens"] or 0)
        out = int(meta["output_tokens"] or 0)
        return {
            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": inp + out,
            "cache_read_tokens": int(details.get("cache_read") or 0),
            "cache_creation_tokens": int(details.get("cache_creation") or 0),
            "source": "api",
        }
    resp_meta = getattr(ai, "response_metadata", None) or {}
    llm_output = getattr(ai, "llm_output", None) or {}
    raw = (
        (resp_meta.get("token_usage") if isinstance(resp_meta, dict) else None)
        or (resp_meta.get("usage") if isinstance(resp_meta, dict) else None)
        or (llm_output.get("token_usage") if isinstance(llm_output, dict) else None)
    )
    if isinstance(raw, dict):
        inp = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
        out = int(raw.get("completion_tokens") or raw.get("output_tokens") or 0)
        if inp or out:
            details = raw.get("prompt_tokens_details") or {}
            return {
                "input_tokens": inp,
                "output_tokens": out,
                "total_tokens": int(raw.get("total_tokens") or (inp + out)),
                "cache_read_tokens": int(details.get("cached_tokens") or 0),
                "cache_creation_tokens": int(details.get("cache_creation_input_tokens") or 0),
                "source": "api",
            }
    return _estimated_usage(messages, resp)


def _estimated_usage(messages: list[dict[str, Any]], resp: LLMResponse) -> dict[str, Any]:
    parts: list[str] = []
    for m in messages:
        content = m.get("content", "")
        parts.append(_message_text(content))
        if m.get("name"):
            parts.append(str(m["name"]))
    out_parts = [resp.content or ""]
    for c in resp.tool_calls:
        out_parts.append(c.name)
        out_parts.append(json.dumps(c.arguments, ensure_ascii=False, default=str))
    inp = estimate_tokens("\n".join(parts))
    out = estimate_tokens("\n".join(out_parts))
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": inp + out,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "source": "estimated",
    }


class ChatModel(Protocol):
    def bind_tools(self, tools: Iterable[dict[str, Any]]) -> "ChatModel": ...

    def invoke(self, messages: list[dict[str, Any]]) -> LLMResponse: ...


def _to_langchain_messages(messages: list[dict[str, Any]]):
    """dict 协议 -> LangChain 原生消息，严格保留 AIMessage.tool_calls 与 ToolMessage 配对。

    OpenAI 协议要求每条 role='tool' 消息都能对应到前一条 assistant 消息中的 tool_calls；
    因此必须完整还原 tool_calls（id / name / args），并剔除失去对应关系的孤立 tool 消息，
    与 ``ReActAgent`` 直接传递 LangChain 原生消息的语义保持一致。
    """
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    out = []
    pending_ids: set[str] = set()
    dropped_orphans = 0
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            out.append(SystemMessage(content=content))
        elif role == "assistant":
            calls = [
                {
                    "id": str(c.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    "type": "tool_call",
                    "name": c["name"],
                    "args": c.get("arguments") or {},
                }
                for c in (m.get("tool_calls") or [])
                if isinstance(c, dict) and c.get("name")
            ]
            pending_ids = {str(c["id"]) for c in calls}
            out.append(AIMessage(content=content, tool_calls=calls))
        elif role == "tool":
            tid = str(m.get("tool_call_id") or "")
            if not tid or tid not in pending_ids:
                if tid:
                    dropped_orphans += 1
                continue
            out.append(
                ToolMessage(
                    content=content,
                    tool_call_id=tid,
                    name=m.get("name", ""),
                )
            )
        else:
            out.append(HumanMessage(content=content))
    if dropped_orphans:
        logger.warning("Dropped %d orphan tool messages without preceding assistant tool_calls", dropped_orphans)
        emit("llm_messages_sanitized", dropped_orphan_tools=dropped_orphans)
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
        t0 = time.perf_counter()
        step, phase = current_step(), current_llm_phase()
        io_in = record_io(
            "llm_input",
            model=self.model_name,
            step=step,
            phase=phase,
            messages=messages,
            tool_schemas=self.tools,
            config={
                "base_url": self.cfg.base_url,
                "model": self.cfg.model,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "timeout": self.cfg.timeout,
            },
        )
        emit(
            "llm_input",
            message="LLM 入参已记录（完整 messages 见 agent_io.jsonl）",
            step=step,
            model=self.model_name,
            phase=phase,
            messages=len(messages),
            tools=[s.get("name") for s in self.tools],
            io_seq=io_in["seq"],
            io_file=io_in["io_file"],
        )
        try:
            llm = self._base.bind_tools(self.tools) if self.tools else self._base
            ai = llm.invoke(_to_langchain_messages(messages))
        except Exception as exc:  # noqa: BLE001 - 完整记录失败现场后向上抛出
            record_io(
                "llm_error",
                model=self.model_name,
                step=step,
                phase=phase,
                error=str(exc),
                error_type=type(exc).__name__,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                messages=messages,
                io_seq=io_in["seq"],
            )
            raise
        calls = [
            ToolCall(
                id=c.get("id") or uuid.uuid4().hex[:8],
                name=c["name"],
                arguments=c.get("args") or {},
            )
            for c in getattr(ai, "tool_calls", []) or []
        ]
        resp = LLMResponse(
            content=ai.content if isinstance(ai.content, str) else _chunk_text(ai.content),
            tool_calls=calls,
        )
        resp.usage = _extract_usage(ai, messages, resp)
        latency_ms = (time.perf_counter() - t0) * 1000
        io_out = record_io(
            "llm_output",
            model=self.model_name,
            step=step,
            phase=phase,
            response={
                "content": resp.content,
                "tool_calls": [asdict(c) for c in resp.tool_calls],
                "usage": resp.usage,
            },
            latency_ms=round(latency_ms, 2),
            io_seq=io_in["seq"],
        )
        emit(
            "llm_output",
            message="LLM 响应已记录（完整 response 见 agent_io.jsonl）",
            step=step,
            model=self.model_name,
            phase=phase,
            content=resp.content,
            tool_calls=[c.name for c in resp.tool_calls],
            usage=resp.usage,
            io_seq=io_out["seq"],
            io_file=io_out["io_file"],
        )
        record_llm_usage(
            model=self.model_name,
            latency_ms=latency_ms,
            phase="main",
            **_usage_kwargs(resp.usage),
        )
        return resp

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[LLMStreamChunk]:
        """流式调用 ChatOpenAI，逐段产出文本增量，最后产出完整 LLMResponse。

        日志/用量口径与 ``invoke`` 完全一致：仍只记录一次 llm_input / llm_output /
        llm_usage，避免按 token 落盘导致日志爆炸。
        """
        t0 = time.perf_counter()
        step, phase = current_step(), current_llm_phase()
        io_in = record_io(
            "llm_input",
            model=self.model_name,
            step=step,
            phase=phase,
            messages=messages,
            tool_schemas=self.tools,
            config={
                "base_url": self.cfg.base_url,
                "model": self.cfg.model,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "timeout": self.cfg.timeout,
                "stream": True,
            },
        )
        emit(
            "llm_input",
            message="LLM 入参已记录（完整 messages 见 agent_io.jsonl）",
            step=step,
            model=self.model_name,
            phase=phase,
            messages=len(messages),
            tools=[s.get("name") for s in self.tools],
            stream=True,
            io_seq=io_in["seq"],
            io_file=io_in["io_file"],
        )
        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict[str, Any]] = {}
        merged: Any = None
        first_token_ms: float | None = None
        try:
            llm = self._base.bind_tools(self.tools) if self.tools else self._base
            chunks = llm.stream(_to_langchain_messages(messages))
            try:
                for chunk in chunks:
                    if merged is None:
                        merged = chunk
                    else:
                        try:
                            merged = merged + chunk
                        except Exception:  # noqa: BLE001 - 合并不支持时保留旧值，仅影响 usage 聚合
                            pass
                    text = _chunk_text(getattr(chunk, "content", ""))
                    if text:
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - t0) * 1000, 2)
                        content_parts.append(text)
                        yield LLMStreamChunk(text=text)
                    for tc in (getattr(chunk, "tool_call_chunks", None) or []):
                        if not isinstance(tc, dict):
                            continue
                        raw_index = tc.get("index")
                        index = int(raw_index) if isinstance(raw_index, int) else len(tool_calls_acc)
                        slot = tool_calls_acc.setdefault(
                            index, {"id": "", "name": "", "args": []}
                        )
                        if tc.get("id") and not slot["id"]:
                            slot["id"] = str(tc["id"])
                        if tc.get("name") and not slot["name"]:
                            slot["name"] = str(tc["name"])
                        piece = tc.get("args")
                        if isinstance(piece, str) and piece:
                            slot["args"].append(piece)
                        elif isinstance(piece, dict):
                            slot["args"].append(json.dumps(piece, ensure_ascii=False))
            finally:
                close = getattr(chunks, "close", None)
                if callable(close):
                    close()
        except Exception as exc:  # noqa: BLE001 - 记录失败现场后向上抛出
            record_io(
                "llm_error",
                model=self.model_name,
                step=step,
                phase=phase,
                error=str(exc),
                error_type=type(exc).__name__,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                messages=messages,
                io_seq=io_in["seq"],
            )
            raise
        calls: list[ToolCall] = []
        for index in sorted(tool_calls_acc):
            slot = tool_calls_acc[index]
            name = str(slot["name"] or "")
            if not name:
                continue
            raw_args = "".join(slot["args"]).strip()
            try:
                parsed_args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                parsed_args = {"_raw": raw_args}
            if not isinstance(parsed_args, dict):
                parsed_args = {"value": parsed_args}
            calls.append(
                ToolCall(
                    id=str(slot["id"] or uuid.uuid4().hex[:8]),
                    name=name,
                    arguments=parsed_args,
                )
            )
        resp = LLMResponse(content="".join(content_parts), tool_calls=calls)
        resp.usage = _extract_usage(merged, messages, resp) if merged is not None else _estimated_usage(messages, resp)
        latency_ms = (time.perf_counter() - t0) * 1000
        io_out = record_io(
            "llm_output",
            model=self.model_name,
            step=step,
            phase=phase,
            response={
                "content": resp.content,
                "tool_calls": [asdict(c) for c in resp.tool_calls],
                "usage": resp.usage,
            },
            latency_ms=round(latency_ms, 2),
            first_token_ms=first_token_ms,
            stream=True,
            io_seq=io_in["seq"],
        )
        emit(
            "llm_output",
            message="LLM 响应已记录（完整 response 见 agent_io.jsonl）",
            step=step,
            model=self.model_name,
            phase=phase,
            content=resp.content,
            tool_calls=[c.name for c in resp.tool_calls],
            usage=resp.usage,
            latency_ms=round(latency_ms, 2),
            first_token_ms=first_token_ms,
            stream=True,
            io_seq=io_out["seq"],
            io_file=io_out["io_file"],
        )
        record_llm_usage(
            model=self.model_name,
            latency_ms=latency_ms,
            phase="main",
            **_usage_kwargs(resp.usage),
        )
        yield LLMStreamChunk(response=resp)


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
        t0 = time.perf_counter()
        step, phase = current_step(), current_llm_phase()
        io_in = record_io(
            "llm_input",
            model=self.model_name,
            step=step,
            phase=phase,
            messages=messages,
            tool_schemas=self.tools,
            config={"model": self.cfg.model or "mock"},
        )
        emit(
            "llm_input",
            message="LLM 入参已记录（完整 messages 见 agent_io.jsonl）",
            step=step,
            model=self.model_name,
            phase=phase,
            messages=len(messages),
            tools=[s.get("name") for s in self.tools],
            io_seq=io_in["seq"],
            io_file=io_in["io_file"],
        )
        resp = self._invoke(messages)
        resp.usage = _estimated_usage(messages, resp)
        latency_ms = (time.perf_counter() - t0) * 1000
        io_out = record_io(
            "llm_output",
            model=self.model_name,
            step=step,
            phase=phase,
            response={
                "content": resp.content,
                "tool_calls": [asdict(c) for c in resp.tool_calls],
                "usage": resp.usage,
            },
            latency_ms=round(latency_ms, 2),
            io_seq=io_in["seq"],
        )
        emit(
            "llm_output",
            message="LLM 响应已记录（完整 response 见 agent_io.jsonl）",
            step=step,
            model=self.model_name,
            phase=phase,
            content=resp.content,
            tool_calls=[c.name for c in resp.tool_calls],
            usage=resp.usage,
            io_seq=io_out["seq"],
            io_file=io_out["io_file"],
        )
        record_llm_usage(
            model=self.model_name,
            latency_ms=latency_ms,
            phase="mock",
            **_usage_kwargs(resp.usage),
        )
        return resp

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[LLMStreamChunk]:
        """离线模型流式适配：复用 invoke 的确定性结果与日志口径。"""
        resp = self.invoke(messages)
        if resp.content:
            yield LLMStreamChunk(text=resp.content)
        yield LLMStreamChunk(response=resp)

    def _invoke(self, messages: list[dict[str, Any]]) -> LLMResponse:
        observations = [m for m in messages if m.get("role") == "tool"]
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = _message_text(m.get("content", ""))
                break

        if observations:
            parts = []
            for obs in observations:
                content = _message_text(obs.get("content", ""))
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
    """是否值得切换模型重试。

    400 invalid_request_error（如消息组装非法）、401/403 鉴权等确定性客户端错误
    换备用模型也不会成功，直接失败以便快速定位；限流/超时/连接/5xx 才切换 backup。
    """
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if any(k in name for k in ("badrequest", "authentication", "permission", "notfound")):
        return False
    if any(k in text for k in ('"code": "invalid_request_error"', "invalid_request_error", " 400 ", " 401 ", " 403 ", " 404 ")):
        return False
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
                retryable = is_retryable_error(exc)
                msg = f"attempt={attempt} model={name} kind={kind} retryable={retryable} error={exc}"
                self.last_errors.append(msg)
                logger.warning(
                    "LLM call failed (%s); %s", msg,
                    "will try next backup" if retryable else "non-retryable client error, aborting",
                )
                emit(
                    "llm_fallback" if retryable else "llm_error",
                    message=f"模型 {name} 失败，切换备用模型…" if retryable else f"模型 {name} 请求非法，停止重试",
                    model=name,
                    attempt=attempt,
                    ok=False,
                    kind=kind,
                    retryable=retryable,
                    error=str(exc),
                )
                if attempt < total and retryable:
                    time.sleep(self.backoff * (2 ** min(attempt - 1, 4)))
                if not retryable:
                    break
        raise RuntimeError(
            f"All LLM candidates failed after {total} attempts: {self.last_errors[-1]}"
        ) from last_exc

    def stream(self, messages: list[dict[str, Any]]) -> Iterator[LLMStreamChunk]:
        """流式主备切换。

        - 首选候选模型尚未输出任何 token 即失败时，按与 ``invoke`` 相同的策略退避并切换 backup；
        - 一旦已经向调用方输出过文本片段，就无法回滚/重放，此时直接抛出异常避免正文重复错乱。
        - 候选模型未实现 ``stream``（如测试桩）时自动退回一次 ``invoke``。
        """
        total = self.max_retries * len(self.candidates)
        self.last_errors = []
        last_exc: Exception | None = None
        for attempt in range(1, total + 1):
            idx = (attempt - 1) % len(self.candidates)
            model = self.candidates[idx]
            name = str(getattr(model, "model_name", type(model).__name__))
            emitted = False
            final: LLMResponse | None = None
            try:
                stream_method = getattr(model, "stream", None)
                if callable(stream_method):
                    stream_iter = stream_method(messages)
                    try:
                        for chunk in stream_iter:
                            if chunk.text:
                                emitted = True
                                yield LLMStreamChunk(text=chunk.text)
                            if chunk.response is not None:
                                final = chunk.response
                    finally:
                        close = getattr(stream_iter, "close", None)
                        if callable(close):
                            close()
                    if final is None:
                        raise RuntimeError("LLM stream ended without final response")
                    if attempt > 1:
                        logger.info("LLM streaming fallback succeeded on attempt %d with %s", attempt, name)
                        emit(
                            "llm_fallback",
                            message=f"备用模型 {name} 调用成功",
                            model=name,
                            attempt=attempt,
                            ok=True,
                        )
                    yield LLMStreamChunk(response=final)
                    return
                resp = model.invoke(messages)
                if resp.content:
                    emitted = True
                    yield LLMStreamChunk(text=resp.content)
                yield LLMStreamChunk(response=resp)
                return
            except Exception as exc:  # noqa: BLE001 - 统一切换 backup 模型
                last_exc = exc
                kind = classify_llm_error(exc)
                retryable = is_retryable_error(exc)
                msg = f"attempt={attempt} model={name} kind={kind} retryable={retryable} error={exc}"
                self.last_errors.append(msg)
                logger.warning(
                    "LLM stream failed (%s); %s", msg,
                    "already emitted partial output, aborting" if emitted else (
                        "will try next backup" if retryable else "non-retryable client error, aborting"
                    ),
                )
                emit(
                    "llm_fallback" if (retryable and not emitted) else "llm_error",
                    message=(
                        f"模型 {name} 流式输出中断，停止重试" if emitted
                        else (f"模型 {name} 失败，切换备用模型…" if retryable
                              else f"模型 {name} 请求非法，停止重试")
                    ),
                    model=name,
                    attempt=attempt,
                    ok=False,
                    kind=kind,
                    retryable=retryable and not emitted,
                    error=str(exc),
                )
                if emitted:
                    raise
                if attempt < total and retryable:
                    time.sleep(self.backoff * (2 ** min(attempt - 1, 4)))
                if not retryable:
                    break
        raise RuntimeError(
            f"All LLM candidates failed after {total} attempts: {self.last_errors[-1]}"
        ) from last_exc


def build_single_chat_model(cfg: LLMConfig) -> ChatModel:
    """按单个 LLMConfig 构造 ChatModel（不做主备包装）。"""
    if cfg.enabled:
        return OpenAIChatModel(cfg)
    return MockChatModel(cfg)


def fallback_chat_model(
    primary_cfg: LLMConfig, spec: str | dict[str, Any]
) -> ChatModel:
    """从 ``fallback_model`` 规格（模型名字符串或配置字典）构造备用 ChatModel。

    - 字符串模型名：继承主模型的 base_url / api_key；
    - 字典：可覆盖 base_url / api_key / temperature / max_tokens / timeout 等；
    - ``mock``：返回离线 MockChatModel。
    """
    if isinstance(spec, str):
        spec_dict: dict[str, Any] = {"model": spec.strip()}
    elif isinstance(spec, dict):
        spec_dict = dict(spec)
    else:
        raise TypeError("fallback_model 需为模型名字符串或配置字典")

    model = str(spec_dict.get("model") or "").strip()
    if model == "mock":
        return MockChatModel(primary_cfg)
    if not model:
        raise ValueError("fallback_model 缺少 model")
    base = str(spec_dict.get("base_url") or primary_cfg.base_url)
    if not base:
        raise ValueError(f"fallback_model {model} 缺少 base_url")
    cfg = LLMConfig(
        base_url=base,
        api_key=str(spec_dict.get("api_key") or primary_cfg.api_key),
        model=model,
        temperature=float(spec_dict.get("temperature", primary_cfg.temperature)),
        max_tokens=int(spec_dict.get("max_tokens", primary_cfg.max_tokens)),
        timeout=float(spec_dict.get("timeout", primary_cfg.timeout)),
        max_retries=int(spec_dict.get("max_retries", primary_cfg.max_retries)),
        retry_backoff=primary_cfg.retry_backoff,
        token_window=int(spec_dict.get("token_window", 0)),
    )
    return build_single_chat_model(cfg)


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
    models: list[ChatModel] = [build_single_chat_model(c) for c in candidates]
    retries = max_retries if max_retries is not None else cfg.fallback_retries
    delay = backoff if backoff is not None else cfg.retry_backoff
    if len(models) > 1 or retries > 1:
        return FallbackChatModel(models, max_retries=retries, backoff=delay)
    return models[0]
