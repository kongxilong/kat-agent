# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""通用 Agent Harness / Runtime：基于 LangGraph 的 ReAct 调度闭环。

用 LangGraph StateGraph 表达标准 ReAct 循环：

    START -> call_model -> should_continue
                             |-- 有 tool_calls 且未中断 --> call_tools -> after_tools
                             |                                  |-- 未达预算 --> call_model
                             |                                  +-- 达预算 --> wrap_up -> END
                             +-- 无 tool_calls / 中断 --> END

本轮增强：
- LLM 主备模型 fallback + 重试次数（限流/失败自动循环尝试 backup）；
- 调用前/每轮调用后 token 窗口检测：tool 输出预览截断、历史轮次截断、早期 N 轮摘要；
- 工具调用超时 + 指数退避重试；多工具并发执行并按 LLM 输出顺序组装 ToolMessage；
- 每轮 LLM 调用后检测 Ctrl+C / 外部终止信号，优雅收尾；
- 对外 API（AgentRuntime.run / RunResult / StepTrace / render_transcript）保持兼容。
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Iterable, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, RemoveMessage, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import get_config_list

from ..config import AgenticConfig, LLMConfig
from ..llm import (
    ChatModel,
    FallbackChatModel,
    LLMResponse,
    MockChatModel,
    OpenAIChatModel,
    build_single_chat_model,
    create_chat_model,
    fallback_chat_model,
)
from ..observability import (
    EventReporter,
    configure_logging,
    emit,
    get_reporter,
    make_reporter,
    preview,
    reset_reporter,
    set_reporter,
)
from ..io_log import io_context, record_io
from ..permissions import ApprovalHandler, PermissionConfig, PermissionManager
from ..tracing import LangSmithTraceCallback, build_callbacks
from .context import ContextManager, ContextResult, count_messages_tokens
from .disclosure import (
    HARNESS_TOOL_NAMES,
    LOAD_SKILL_TOOL,
    RECALL_MEMORY_TOOL,
    build_memory_hint,
    build_skill_catalog,
    format_memory_block,
    format_skill_block,
    harness_tool_schemas,
    load_skill_schema,
    recall_memory_schema,
    wrap_system_reminder,
)
from .interrupt import InterruptController
from .skills import Skill
from .tools import ToolRegistry, make_tool_result

logger = logging.getLogger(__name__)


class HarnessState(TypedDict):
    """LangGraph 节点之间流转的状态（messages 由 add_messages reducer 累积）。"""

    messages: Annotated[list[BaseMessage], add_messages]
    step: int
    traces: list[dict[str, Any]]
    answer: str
    interrupted: bool
    context_stats: dict[str, Any]


@dataclass
class StepTrace:
    step: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    first_token_ms: float | None = None


@dataclass
class RunResult:
    answer: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    traces: list[StepTrace] = field(default_factory=list)
    selected_skills: list[str] = field(default_factory=list)
    selected_tools: list[str] = field(default_factory=list)
    used_memories: list[str] = field(default_factory=list)
    hits_cache: bool = False
    latency_ms: float = 0.0
    interrupted: bool = False
    context_stats: dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    first_token_ms: float = 0.0


class ParallelToolNode(ToolNode):
    """并发执行 tool_calls，并严格按 LLM 初始输出顺序组装 ToolMessage。"""

    def _func(
        self,
        input: Any,
        config: RunnableConfig,
        *,
        store: Any = None,
    ) -> Any:
        tool_calls, input_type = self._parse_input(input, store)
        config_list = get_config_list(config, len(tool_calls))
        pairs = list(zip(tool_calls, config_list))
        # 线程池不会自动继承 ContextVar，为每个并发任务单独复制上下文以保留 run_id / EventReporter
        with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, self._run_one, call, input_type, cfg)
                for call, cfg in pairs
            ]
            outputs = [f.result() for f in futures]  # 按提交顺序收集，保证保序
        return self._combine_tool_outputs(outputs, input_type)


class SequentialToolNode(ToolNode):
    """顺序执行 tool_calls 的 ToolNode（配置 tool_parallel=False 时使用）。"""

    def _func(
        self,
        input: Any,
        config: RunnableConfig,
        *,
        store: Any = None,
    ) -> Any:
        tool_calls, input_type = self._parse_input(input, store)
        config_list = get_config_list(config, len(tool_calls))
        outputs = [
            self._run_one(call, input_type, cfg)
            for call, cfg in zip(tool_calls, config_list)
        ]
        return self._combine_tool_outputs(outputs, input_type)


def _to_chat_dicts(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """LangChain 消息 -> 本项目的 ChatModel 字典协议。"""
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": m.content})
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, ToolMessage):
            out.append(
                {
                    "role": "tool",
                    "content": m.content,
                    "name": m.name or "",
                    "tool_call_id": m.tool_call_id or "",
                }
            )
        elif isinstance(m, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "content": m.content}
            if m.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": c.get("id", ""),
                        "name": c["name"],
                        "arguments": c.get("args") or {},
                    }
                    for c in m.tool_calls
                ]
            out.append(item)
        else:
            out.append({"role": "user", "content": str(m.content)})
    return out


def _from_chat_dicts(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    """本项目的字典协议 -> LangChain 消息。"""
    out: list[BaseMessage] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            out.append(SystemMessage(content=content))
        elif role == "assistant":
            tool_calls = [
                {
                    "id": c.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "name": c["name"],
                    "args": c.get("arguments") or {},
                }
                for c in (m.get("tool_calls") or [])
            ]
            out.append(AIMessage(content=content, tool_calls=tool_calls))
        elif role == "tool":
            out.append(
                ToolMessage(
                    content=content,
                    tool_call_id=m.get("tool_call_id") or "",
                    name=m.get("name") or "",
                )
            )
        else:
            out.append(HumanMessage(content=content))
    return out


def _invoke_llm_with_stream(
    model: Any,
    messages: list[dict[str, Any]],
    on_token: Callable[[str], None] | None,
    interrupt: InterruptController,
) -> tuple[LLMResponse, bool]:
    """优先流式调用模型；不支持 stream 的自定义模型退回同步 invoke。

    返回 ``(response, interrupted)``：流式过程中检测到中断时立即关闭底层流，
    以已生成的文本构造部分响应并标记 interrupted=True。
    """
    if on_token is None or not hasattr(model, "stream"):
        return model.invoke(messages), interrupt.is_set()
    stream_iter = model.stream(messages)
    parts: list[str] = []
    final: LLMResponse | None = None
    interrupted = False
    try:
        for chunk in stream_iter:
            text = str(getattr(chunk, "text", "") or "")
            if text:
                if interrupt.is_set():
                    interrupted = True
                    break
                parts.append(text)
                try:
                    on_token(text)
                except Exception:  # noqa: BLE001 - UI 回调失败不能中断推理
                    logger.debug("on_token callback failed", exc_info=True)
            resp = getattr(chunk, "response", None)
            if resp is not None:
                final = resp
            if interrupt.is_set():
                interrupted = True
                break
    finally:
        close = getattr(stream_iter, "close", None)
        if callable(close):
            close()
    if final is not None:
        return final, interrupted or interrupt.is_set()
    return LLMResponse(content="".join(parts)), True


class AgentRuntime:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        registry: ToolRegistry | None = None,
        llm: ChatModel | None = None,
        skills: list[Skill] | None = None,
        checkpointer: Any = None,
        *,
        backup_llms: list[ChatModel] | None = None,
        fallback_model: ChatModel | LLMConfig | str | dict[str, Any] | None = None,
        context_manager: ContextManager | None = None,
        interrupt: InterruptController | None = None,
        permissions: PermissionManager | PermissionConfig | None = None,
        mcp_manager: Any = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        if self.cfg.log_enabled:
            configure_logging(self.cfg)
        self.registry = registry or ToolRegistry(self.cfg)
        primary = llm or create_chat_model(self.cfg.llm)

        explicit_fallback: ChatModel | None = None
        if fallback_model is not None:
            if isinstance(fallback_model, LLMConfig):
                explicit_fallback = build_single_chat_model(fallback_model)
            elif hasattr(fallback_model, "invoke") and hasattr(fallback_model, "bind_tools"):
                explicit_fallback = fallback_model  # type: ignore[assignment]
            else:
                explicit_fallback = fallback_chat_model(self.cfg.llm, fallback_model)

        backups: list[ChatModel] = []
        if explicit_fallback is not None:
            backups.append(explicit_fallback)
        backups.extend(backup_llms or [])
        if backups:
            self.llm = FallbackChatModel(
                [primary] + backups,
                max_retries=self.cfg.llm.fallback_retries,
                backoff=self.cfg.llm.retry_backoff,
            )
        else:
            self.llm = primary

        if explicit_fallback is not None:
            self.fallback_model: ChatModel | None = explicit_fallback
        elif isinstance(primary, FallbackChatModel) and len(primary.candidates) > 1:
            self.fallback_model = primary.candidates[1]
        else:
            self.fallback_model = None
        self.skills = skills if skills is not None else []
        self.checkpointer = checkpointer
        self.context = context_manager or ContextManager(self.cfg, summarizer=self.llm)
        self._owns_interrupt = interrupt is None
        self.interrupt = interrupt or InterruptController(install_signal=True)
        self.permissions = (
            permissions if isinstance(permissions, PermissionManager)
            else PermissionManager(permissions or self.cfg.permissions)
        )
        self.trace_callback = (
            LangSmithTraceCallback(self.cfg.langsmith)
            if self.cfg.langsmith.enabled and self.cfg.langsmith.mode != "off"
            else None
        )
        # MCP 接入：配置启用且存在 servers 时自动连接并把远端工具注册为 mcp_<tool_name>
        self._owns_mcp = False
        self.mcp: Any = mcp_manager
        if self.mcp is not None:
            if getattr(self.mcp, "registry", None) is None:
                self.mcp.bind_registry(self.registry)
            self.mcp.connect_all()
        else:
            mcp_cfg = getattr(self.cfg, "mcp", None)
            if (
                mcp_cfg is not None
                and getattr(mcp_cfg, "enabled", False)
                and getattr(mcp_cfg, "servers", None)
            ):
                from ..mcp.manager import MCPManager

                manager = MCPManager(mcp_cfg, self.registry)
                try:
                    manager.connect_all()
                except Exception:
                    manager.close()
                    raise
                self.mcp = manager
                self._owns_mcp = True

    def close(self) -> None:
        """释放 Runtime 自建的 MCP 连接/子进程（幂等）。"""
        if self.mcp is not None and self._owns_mcp:
            try:
                self.mcp.close()
            finally:
                self.mcp = None
                self._owns_mcp = False

    def __enter__(self) -> "AgentRuntime":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def set_approval_handler(self, handler: ApprovalHandler | None) -> None:
        """注入交互式审批回调；审批阻塞期间 ReAct 图保持挂起，结果返回后继续执行。"""
        self.permissions.set_approval_handler(handler)

    @property
    def model_name(self) -> str:
        return str(getattr(self.llm, "model_name", "") or "")

    @property
    def fallback_model_name(self) -> str:
        """当前生效的备用模型名；未配置时为空字符串。"""
        return str(getattr(self.fallback_model, "model_name", "") or "")

    def build_system_prompt(
        self,
        base_prompt: str = "",
        *,
        skills: Iterable[Skill] | None = None,
        memory_available: bool = False,
    ) -> str:
        """System Prompt = 角色设定 + 稳定能力目录（Claude 渐进式披露的 Level 1）。

        - 角色设定与通用约束来自 ``base_prompt``；
        - 技能只注入 ``name + description`` 目录，正文由 ``load_skill`` 工具按需加载；
        - 长期记忆不预注入，只提示 ``recall_memory`` 工具可用。

        由于目录内容在一次会话中保持稳定，``system + tools + 历史`` 可命中
        服务端前缀缓存。
        """
        base = base_prompt or "你是一个可靠、简洁的 AI 助手，基于给定信息与工具回答用户问题。"
        catalog = list(skills) if skills is not None else list(self.skills)
        parts = [base]
        skill_block = build_skill_catalog(catalog)
        if skill_block:
            parts.append(skill_block)
        if memory_available:
            parts.append(build_memory_hint())
        return "\n\n".join(parts)

    def build_context_blocks(
        self,
        skills: list[Skill] | None,
        memories: list[dict[str, Any]] | None,
        tool_names: list[str] | None = None,
    ) -> list[str]:
        """渲染需要预先注入的上下文标签块。

        技能正文已改为通过 ``load_skill`` 按需加载，此处仅保留调用方显式传入的
        ``memories``（兼容旧 API 的预召回场景），渲染为 ``<user_memory>``；
        ``skills`` / ``tool_names`` 参数仅为兼容旧调用保留。
        """
        _ = (skills, tool_names)
        blocks: list[str] = []
        mem_block = format_memory_block(memories or [])
        if mem_block:
            blocks.append(mem_block)
        return blocks

    def _build_messages(
        self,
        query: str,
        *,
        history: Iterable[dict[str, Any]] | None,
        skills: list[Skill],
        memories: list[dict[str, Any]],
        tool_names: list[str],
        base_prompt: str = "",
        memory_available: bool = False,
    ) -> list[dict[str, Any]]:
        """组装模型入参：消息顺序固定为 ``system -> 历史消息 -> 最新 user``。

        - System Prompt 携带角色约束与技能目录（name + description），保持稳定；
        - 历史消息保持真实 user/assistant 交替，不再插入伪造的上下文 user 轮次；
        - 仅当调用方显式传入预召回 ``memories`` 时，用 ``<system-reminder>`` 包裹
          ``<user_memory>`` 追加到最新 user 消息的 ``用户最新query`` 之前；
        - 技能正文与按需记忆由 ``load_skill`` / ``recall_memory`` 工具在执行期以
          ``<system-reminder>`` user 消息动态注入当前轮。
        """
        _ = tool_names
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self.build_system_prompt(
                    base_prompt, skills=skills, memory_available=memory_available
                ),
            }
        ]
        hist = [
            {"role": h.get("role", "user"), "content": h.get("content", "")}
            for h in list(history or [])[-10:]
        ]
        messages.extend(hist)
        blocks = self.build_context_blocks(skills, memories, tool_names)
        if blocks:
            reminder = wrap_system_reminder(blocks)
            content = reminder + f"\n\n用户最新query: {query}"
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": query})
        return messages

    def build_prompt(
        self,
        query: str,
        skills: list[Skill],
        memories: list[dict[str, Any]],
        tool_names: list[str],
        base_prompt: str = "",
    ) -> str:
        """兼容旧调用：现在只返回 system prompt，动态上下文见 build_context_blocks。"""
        _ = (query, skills, memories, tool_names)
        return self.build_system_prompt(base_prompt)

    @staticmethod
    def _drain_disclosure_stash(
        pending: list[dict[str, Any]], stash: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """按 LLM 输出顺序取出本批工具调用产生的上下文注入项并清空 stash。

        并行工具线程写入顺序不确定，这里按 ``pending`` 中的工具名 + 参数匹配排序，
        尽量保证注入顺序与模型调用顺序一致。
        """
        if not stash:
            return []
        remaining = list(stash)
        ordered: list[dict[str, Any]] = []
        for call in pending:
            if call.get("name") not in HARNESS_TOOL_NAMES:
                continue
            key = json.dumps(call.get("arguments") or {}, sort_keys=True, ensure_ascii=False, default=str)
            for item in remaining:
                if item.get("tool") != call.get("name"):
                    continue
                item_key = json.dumps(
                    item.get("args") or {}, sort_keys=True, ensure_ascii=False, default=str
                )
                if item_key == key:
                    ordered.append(item)
                    remaining.remove(item)
                    break
        ordered.extend(remaining)
        stash.clear()
        return ordered

    @staticmethod
    def _render_disclosure_reminder(items: list[dict[str, Any]]) -> str:
        """把技能全文 / 召回记忆渲染为单条 ``<system-reminder>`` 注入内容。"""
        blocks: list[str] = []
        for item in items:
            kind = item.get("kind")
            block = str(item.get("block", "")).strip()
            if not block:
                continue
            if kind == "skill":
                name = str(item.get("name", "")).strip()
                blocks.append(
                    f"以下为已通过 load_skill 加载的技能 `{name}` 全文，请严格遵循其中说明：\n{block}"
                )
            elif kind == "memory":
                blocks.append(
                    "以下为通过 recall_memory 按需召回的长期记忆（仅在与当前请求相关时使用，"
                    f"无关内容请忽略）：\n{block}"
                )
        return wrap_system_reminder(blocks)

    def _new_disclosure_state(
        self,
        skills_catalog: Iterable[Skill] | None = None,
        memory_recall: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """一次 Run 内的渐进式披露状态（加载过的技能、已注入的记忆）。"""
        catalog = list(skills_catalog) if skills_catalog is not None else list(self.skills)
        return {
            "skill_pool": catalog,
            "memory_recall": memory_recall,
            "loaded_skills": [],
            "loaded_skill_set": set(),
            "recalled_memory_ids": [],
            "recalled_memory_set": set(),
            "lock": threading.Lock(),
        }

    def _make_harness_tool(
        self, name: str, disclosure: dict[str, Any], stash: list[dict[str, Any]]
    ) -> StructuredTool:
        """构造内部按需披露工具（load_skill / recall_memory）。"""
        schema = load_skill_schema() if name == LOAD_SKILL_TOOL else recall_memory_schema()

        def _call(**kwargs: Any) -> str:
            return self._run_harness_tool(name, kwargs, disclosure, stash)

        return StructuredTool.from_function(
            func=_call,
            name=schema["name"],
            description=schema["description"],
            args_schema=schema["parameters"] or {"type": "object", "properties": {}},
        )

    def _run_harness_tool(
        self,
        name: str,
        kwargs: dict[str, Any],
        disclosure: dict[str, Any],
        stash: list[dict[str, Any]],
    ) -> str:
        """执行内部披露工具：工具结果只返回确认信息，全文放入 stash 由 call_tools 注入。

        避免同一份技能正文/记忆既出现在 ``role=tool`` 又出现在 system-reminder 中
        造成重复 token；真正加载与去重都在当前 Run 内完成。
        """
        lock = disclosure.get("lock") or threading.Lock()
        if name == LOAD_SKILL_TOOL:
            skill_name = str(kwargs.get("name") or "").strip()
            pool = {s.name: s for s in disclosure.get("skill_pool") or []}
            skill = pool.get(skill_name)
            if skill is None:
                available = ", ".join(sorted(pool)) or "（当前无可用技能）"
                return make_tool_result({
                    "ok": False, "error": "unknown_skill",
                    "message": f"未找到技能 {skill_name!r}，可用技能：{available}",
                })
            with lock:
                if skill.name in disclosure["loaded_skill_set"]:
                    return make_tool_result({
                        "ok": True, "skill": skill.name, "status": "already_loaded",
                        "message": "该技能全文已在当前任务中加载，无需重复加载。",
                    })
                disclosure["loaded_skill_set"].add(skill.name)
                disclosure["loaded_skills"].append(skill.name)
            block = format_skill_block(skill)
            stash.append({
                "tool": name, "args": dict(kwargs), "kind": "skill",
                "name": skill.name, "block": block,
            })
            return make_tool_result({
                "ok": True, "skill": skill.name, "status": "loaded",
                "message": "技能全文已通过 system-reminder 注入后续消息，请严格按其中说明执行。",
            })

        if name == RECALL_MEMORY_TOOL:
            cb = disclosure.get("memory_recall")
            if cb is None:
                return make_tool_result({
                    "ok": False, "error": "memory_unavailable",
                    "message": "当前未启用长期记忆检索。",
                })
            query = str(kwargs.get("query") or "").strip()
            if not query:
                return make_tool_result({
                    "ok": False, "error": "missing_query",
                    "message": "recall_memory 需要非空的 query 参数。",
                })
            raw_top_k = kwargs.get("top_k")
            try:
                top_k = int(raw_top_k) if raw_top_k else int(self.cfg.top_k_memories)
            except (TypeError, ValueError):
                top_k = int(self.cfg.top_k_memories)
            top_k = max(1, min(top_k, 10))
            try:
                memories = list(cb(query, top_k) or [])
            except Exception as exc:  # noqa: BLE001 - 记忆检索失败返回可读错误
                logger.warning("recall_memory failed: %s", exc)
                return make_tool_result({
                    "ok": False, "error": "recall_failed",
                    "message": f"长期记忆检索失败：{exc}",
                })
            added: list[dict[str, Any]] = []
            with lock:
                for m in memories:
                    mid = str(m.get("memory_id") or "")
                    if mid and mid in disclosure["recalled_memory_set"]:
                        continue
                    if mid:
                        disclosure["recalled_memory_set"].add(mid)
                        disclosure["recalled_memory_ids"].append(mid)
                    added.append(m)
            block = format_memory_block(added)
            if not block:
                return make_tool_result({
                    "ok": True, "count": 0,
                    "message": "未检索到新的相关长期记忆。",
                })
            stash.append({
                "tool": name, "args": dict(kwargs), "kind": "memory",
                "count": len(added), "block": block,
            })
            return make_tool_result({
                "ok": True, "count": len(added),
                "message": "相关长期记忆已通过 system-reminder 注入后续消息，仅使用与当前请求相关的内容。",
            })

        return make_tool_result({
            "ok": False, "error": "unknown_harness_tool", "message": str(name),
        })

    def _to_langchain_tools(
        self,
        names: list[str],
        *,
        disclosure: dict[str, Any] | None = None,
        stash: list[dict[str, Any]] | None = None,
    ) -> list[StructuredTool]:
        """把 ToolRegistry 的 ToolSpec 适配为 LangChain StructuredTool。

        执行前先经 PermissionManager.check 校验/审批；通过后走 ToolRegistry.call，
        完整保留参数校验、超时、指数退避重试与 tool_audit；ToolNode 只负责并发调度
        与 ToolMessage 封装。拒绝时返回可读的 permission_denied 结果，让 LLM 在
        当前闭环内继续推理，而不是中断或从头重跑。

        ``load_skill`` / ``recall_memory`` 属于只读的内部披露工具，直接由 Harness
        执行并绕过权限审批，结果通过 system-reminder 注入。
        """
        tools: list[StructuredTool] = []
        disc = disclosure if disclosure is not None else self._new_disclosure_state()
        box = stash if stash is not None else []
        for name in names:
            if name in HARNESS_TOOL_NAMES:
                tools.append(self._make_harness_tool(name, disc, box))
                continue
            spec = self.registry.get(name)
            if spec is None:
                continue

            def _make_adapter(tool_name: str):
                def _call(**kwargs: Any) -> str:
                    allowed, reason = self.permissions.check(tool_name, kwargs)
                    if not allowed:
                        return make_tool_result({
                            "error": "permission_denied",
                            "tool": tool_name,
                            "reason": reason,
                        })
                    return make_tool_result(self.registry.call(tool_name, kwargs))

                return _call

            tools.append(
                StructuredTool.from_function(
                    func=_make_adapter(name),
                    name=spec.name,
                    description=spec.description,
                    args_schema=spec.parameters or {"type": "object", "properties": {}},
                )
            )
        return tools

    def _prepare(
        self,
        query: str,
        *,
        history: Iterable[dict[str, Any]] | None,
        memories: Iterable[dict[str, Any]] | None,
        skills: Iterable[Skill] | None,
        tool_names: Iterable[str] | None,
        max_steps: int | None,
        base_prompt: str,
        memory_recall: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], list[str],
        list[Skill], list[dict[str, Any]], int,
    ]:
        """动态筛选 + Prompt 组装（渐进式披露）。

        - 技能不再按 query 预选并内联正文：全部技能的 name+description 进入
          System Prompt 目录，由模型通过 ``load_skill`` 按需加载正文；
        - 长期记忆不再预召回：可通过 ``recall_memory`` 工具按需检索；
        - 调用方显式传入的 ``memories`` 仍会作为预召回结果注入最新 user 消息；
        - 工具 schema 统一走 OpenAI ``tools`` 字段（skill 声明的全部工具 + MCP +
          内部披露工具）。
        """
        skill_pool = list(skills) if skills is not None else self.skills

        declared_tools: list[str] = []
        for s in skill_pool:
            for t in s.tools:
                if t in self.registry._tools and t not in declared_tools:
                    declared_tools.append(t)
        if tool_names is not None:
            chosen_tools = list(dict.fromkeys(
                [t for t in tool_names if t in self.registry._tools] + declared_tools
            ))
        else:
            chosen_tools = declared_tools
            if not chosen_tools:
                chosen_tools = list(self.registry._tools)
            # MCP 工具视为普通 tool 一并传给模型（即使 skill 声明了别的工具也始终附加）
            mcp_tools = self.registry.mcp_tool_names()
            chosen_tools = list(dict.fromkeys(chosen_tools + mcp_tools))

        # 内部披露工具：技能目录非空即可按需加载；提供记忆回调才暴露 recall_memory
        harness_names: list[str] = []
        if skill_pool:
            harness_names.append(LOAD_SKILL_TOOL)
        if memory_recall is not None:
            harness_names.append(RECALL_MEMORY_TOOL)
        chosen_tools = list(dict.fromkeys(chosen_tools + harness_names))

        # 预召回记忆仅保留调用方显式传入的（渐进式披露下 pipeline 不再传）
        memory_pool = list(memories or [])
        if memory_pool and any("relevance" in m or "rank_score" in m for m in memory_pool):
            memory_pool.sort(
                key=lambda m: (
                    -float(m.get("rank_score", m.get("relevance", 0.0)) or 0.0),
                    -float(m.get("relevance", 0.0) or 0.0),
                )
            )
        else:
            memory_pool.sort(
                key=lambda m: (
                    float(m.get("importance", 0.5)),
                    float(m.get("retrievability", 1.0)),
                ),
                reverse=True,
            )
        top_memories = memory_pool[: self.cfg.top_k_memories]

        messages = self._build_messages(
            query,
            history=history,
            skills=skill_pool,
            memories=top_memories,
            tool_names=chosen_tools,
            base_prompt=base_prompt,
            memory_available=memory_recall is not None,
        )

        registry_tools = [t for t in chosen_tools if t not in HARNESS_TOOL_NAMES]
        schemas = self.registry.list_schemas(registry_tools)
        schemas.extend(harness_tool_schemas(
            has_skills=bool(skill_pool), memory_available=memory_recall is not None
        ))
        budget = max_steps or self.cfg.max_steps
        return messages, schemas, chosen_tools, skill_pool, top_memories, budget

    def _context_update(
        self,
        ctx: ContextResult,
        base: dict[str, Any],
        *,
        phase: str,
    ) -> dict[str, Any]:
        stats = dict(base)
        stats.update(
            {
                "last_phase": phase,
                "tokens": ctx.tokens,
                "budget": ctx.budget,
                "truncated_tools": stats.get("truncated_tools", 0) + ctx.truncated_tools,
                "dropped_turns": stats.get("dropped_turns", 0) + ctx.dropped_turns,
                "summarized": stats.get("summarized", False) or ctx.summarized,
            }
        )
        return stats

    def build_graph(
        self,
        schemas: list[dict[str, Any]],
        selected_tools: list[str],
        budget: int,
        *,
        checkpointer: Any = None,
        reporter: EventReporter | None = None,
        on_token: Callable[[str], None] | None = None,
        stream_stats: dict[str, Any] | None = None,
        disclosure: dict[str, Any] | None = None,
    ) -> Any:
        """编译并返回 LangGraph ReAct 状态图（可 invoke / stream / get_state）。"""
        cp = checkpointer if checkpointer is not None else self.checkpointer
        rep = reporter or get_reporter()
        disc = disclosure if disclosure is not None else self._new_disclosure_state()
        disclosure_stash: list[dict[str, Any]] = []
        lc_tools = self._to_langchain_tools(
            selected_tools, disclosure=disc, stash=disclosure_stash
        )
        bound_llm = self.llm.bind_tools(schemas) if schemas else self.llm
        model_name = self.model_name
        tool_node = (
            (ParallelToolNode if self.cfg.tool_parallel else SequentialToolNode)(lc_tools)
            if lc_tools
            else None
        )

        def call_model(state: HarnessState) -> dict[str, Any]:
            with io_context(state["step"] + 1, "main"):
                return _call_model(state, state["step"] + 1)

        def _call_model(state: HarnessState, step: int) -> dict[str, Any]:
            t0 = time.perf_counter()
            stats = dict(state.get("context_stats") or {})
            # 1) 调用前 token 窗口检测与压缩
            pre = self.context.fit(state["messages"], model_name=model_name, phase="pre")
            stats = self._context_update(pre, stats, phase="pre")
            base_msgs = list(pre.messages)
            msg_updates: list[Any] = (
                [RemoveMessage(id=REMOVE_ALL_MESSAGES)] + base_msgs if pre.changed else []
            )
            if rep:
                rep.emit(
                    "llm_start",
                    message="LLM 推理中…",
                    step=step,
                    model=model_name,
                    phase="main",
                    messages=len(base_msgs),
                    tokens=pre.tokens,
                    budget=pre.budget,
                    tools=[s.get("name") for s in schemas],
                    prompt=preview(base_msgs[-1].content if base_msgs else ""),
                )

            trace_ctx = (
                self.trace_callback.llm_span(
                    model_name or "llm", {"messages": _to_chat_dicts(base_msgs)}
                )
                if self.trace_callback is not None
                else contextlib.nullcontext()
            )
            # 内置 ChatModel 已在 llm.py 记录完整 I/O；自定义 ChatModel 在此补齐
            custom_llm_io = not isinstance(bound_llm, (OpenAIChatModel, MockChatModel, FallbackChatModel))
            llm_dicts = _to_chat_dicts(base_msgs)
            custom_io_in = (
                record_io("llm_input", model=model_name, step=step, phase="main",
                          messages=llm_dicts, tool_schemas=schemas)
                if custom_llm_io else None
            )
            stream_ctx = {"first_token_ms": None}

            def _on_token(delta: str) -> None:
                if stream_ctx["first_token_ms"] is None:
                    stream_ctx["first_token_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    if stream_stats is not None and not stream_stats.get("first_token_ms"):
                        stream_stats["first_token_ms"] = stream_ctx["first_token_ms"]
                    if rep:
                        rep.emit(
                            "llm_first_token",
                            message="LLM 首个 token 已返回",
                            step=step,
                            model=model_name,
                            phase="main",
                            first_token_ms=stream_ctx["first_token_ms"],
                        )
                if on_token is not None:
                    on_token(delta)

            with trace_ctx as span:
                try:
                    response, interrupted = _invoke_llm_with_stream(
                        bound_llm, llm_dicts, _on_token if on_token is not None else None, self.interrupt
                    )
                except InterruptedError:
                    interrupted = True
                    response = LLMResponse(content="")
                except Exception as exc:  # noqa: BLE001 - 记录失败后向上抛出
                    if custom_io_in is not None:
                        record_io("llm_error", model=model_name, step=step, phase="main",
                                  error=str(exc), error_type=type(exc).__name__, io_seq=custom_io_in["seq"])
                    if rep:
                        rep.emit(
                            "llm_error",
                            message="LLM 调用失败",
                            step=step,
                            model=model_name,
                            error=str(exc),
                            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                        )
                    raise
                if custom_io_in is not None:
                    record_io(
                        "llm_output", model=model_name, step=step, phase="main",
                        response={
                            "content": response.content,
                            "tool_calls": [c.__dict__ if hasattr(c, "__dict__") else c
                                           for c in response.tool_calls],
                            "usage": getattr(response, "usage", {}),
                        },
                        io_seq=custom_io_in["seq"],
                    )
                if span is not None:
                    span["outputs"] = {
                        "content": response.content,
                        "tool_calls": [c.__dict__ if hasattr(c, "__dict__") else c
                                       for c in response.tool_calls],
                    }
            calls = [
                {"id": c.id or f"call_{uuid.uuid4().hex[:8]}", "name": c.name, "args": c.arguments}
                for c in response.tool_calls
            ]
            ai_msg = AIMessage(content=response.content, tool_calls=calls)
            after_msgs = base_msgs + [ai_msg]
            trace: dict[str, Any] = {
                "step": step,
                "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in response.tool_calls],
                "tool_results": [],
                "latency_ms": (time.perf_counter() - t0) * 1000,
                "first_token_ms": stream_ctx["first_token_ms"],
            }
            if rep:
                rep.emit(
                    "llm_end",
                    message=f"LLM 第 {step} 轮完成",
                    step=step,
                    model=model_name,
                    latency_ms=round(trace["latency_ms"], 2),
                    tool_calls=[c.name for c in response.tool_calls],
                    response=preview(response.content),
                    interrupted=interrupted,
                )

            # 2) 每轮调用后检测 token 窗口，超出则启用历史摘要
            if self.cfg.context_check_after_llm and self.context.is_over_window(
                after_msgs, model_name=model_name
            ):
                post = self.context.fit(
                    after_msgs, model_name=model_name, force_summary=True, phase="post"
                )
                stats = self._context_update(post, stats, phase="post")
                msg_updates = [RemoveMessage(id=REMOVE_ALL_MESSAGES)] + list(post.messages)
            else:
                msg_updates.append(ai_msg)
                stats["tokens"] = count_messages_tokens(after_msgs)

            return {
                "messages": msg_updates,
                "step": step,
                "traces": state["traces"] + [trace],
                "interrupted": interrupted,
                "context_stats": stats,
            }

        def should_continue(state: HarnessState) -> Literal["call_tools", "__end__"]:
            if state.get("interrupted"):
                if rep:
                    rep.emit("interrupt_detected", message="检测到终止信号，停止调度", step=state["step"])
                return END
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "call_tools"
            return END

        def call_tools(state: HarnessState) -> dict[str, Any]:
            with io_context(state["step"], "tools"):
                return _call_tools(state)

        def _call_tools(state: HarnessState) -> dict[str, Any]:
            assert tool_node is not None
            step = state["step"]
            last_msg = state["messages"][-1]
            pending = [
                {"id": c.get("id", ""), "name": c["name"], "arguments": c.get("args", {})}
                for c in ((last_msg.tool_calls or []) if isinstance(last_msg, AIMessage) else [])
            ]
            io_batch_in = record_io(
                "tool_batch_before",
                step=step,
                parallel=self.cfg.tool_parallel,
                calls=pending,
            )
            if rep:
                rep.emit(
                    "tool_batch_start",
                    message=f"并发执行 {len(pending)} 个工具…" if self.cfg.tool_parallel else "顺序执行工具…",
                    step=step,
                    parallel=self.cfg.tool_parallel,
                    calls=pending,
                    io_seq=io_batch_in["seq"],
                )
            t0 = time.perf_counter()
            out = tool_node.invoke({"messages": state["messages"]})
            tool_msgs: list[ToolMessage] = [
                m for m in (out.get("messages") or []) if isinstance(m, ToolMessage)
            ]
            injected = self._drain_disclosure_stash(pending, disclosure_stash)
            new_msgs: list[BaseMessage] = list(tool_msgs)
            reminder_text = ""
            if injected:
                reminder_text = self._render_disclosure_reminder(injected)
                if reminder_text:
                    new_msgs.append(
                        HumanMessage(
                            content=reminder_text,
                            additional_kwargs={"kat_system_reminder": True},
                        )
                    )
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            results = [
                {
                    "tool_call_id": m.tool_call_id or "",
                    "name": m.name or "",
                    "ok": getattr(m, "status", "success") == "success",
                    "result": str(m.content),
                }
                for m in tool_msgs
            ]
            io_batch_out = record_io(
                "tool_batch_after",
                step=step,
                count=len(tool_msgs),
                latency_ms=latency_ms,
                results=results,
                io_seq=io_batch_in["seq"],
            )
            if reminder_text:
                injected_items = [
                    {
                        "kind": it.get("kind", ""),
                        "name": it.get("name", ""),
                        "chars": len(str(it.get("block", ""))),
                    }
                    for it in injected
                ]
                record_io(
                    "context_injected",
                    step=step,
                    items=injected_items,
                    content=reminder_text,
                )
                if rep:
                    rep.emit(
                        "context_injected",
                        message="按需注入技能/记忆上下文（system-reminder）",
                        step=step,
                        items=injected_items,
                        chars=len(reminder_text),
                    )
            traces = [dict(t) for t in state["traces"]]
            if traces:
                traces[-1]["tool_results"] = results
            if rep:
                rep.emit(
                    "tool_batch_end",
                    message="工具批次完成",
                    step=step,
                    count=len(tool_msgs),
                    latency_ms=latency_ms,
                    results=[{"name": r["name"], "ok": r["ok"], "result": preview(r["result"])}
                             for r in results],
                    io_seq=io_batch_out["seq"],
                )
            return {"messages": new_msgs, "traces": traces}

        def after_tools(state: HarnessState) -> Literal["call_model", "wrap_up"]:
            return "wrap_up" if state["step"] >= budget else "call_model"

        def wrap_up(state: HarnessState) -> dict[str, Any]:
            """达到预算上限且仍有工具调用时，再让 LLM 汇总一次（不带工具）。"""
            with io_context(state["step"], "wrap_up"):
                if rep:
                    rep.emit("wrap_up", message="达到步数预算，汇总结果中…", step=state["step"], budget=budget)
                pre = self.context.fit(state["messages"], model_name=model_name, phase="wrap_up")
                msg_updates: list[Any] = (
                    [RemoveMessage(id=REMOVE_ALL_MESSAGES)] + list(pre.messages) if pre.changed else []
                )
                t_wrap = time.perf_counter()
                wrap_first = {"done": False}

                def _wrap_on_token(delta: str) -> None:
                    if not wrap_first["done"] and stream_stats is not None:
                        wrap_first["done"] = True
                        stream_stats["first_token_ms"] = round(
                            (time.perf_counter() - t_wrap) * 1000, 2
                        )
                    if on_token is not None:
                        on_token(delta)

                response, interrupted = _invoke_llm_with_stream(
                    self.llm,
                    _to_chat_dicts(pre.messages),
                    _wrap_on_token if on_token is not None else None,
                    self.interrupt,
                )
                msg_updates.append(AIMessage(content=response.content))
                return {
                    "messages": msg_updates,
                    "interrupted": interrupted,
                    "context_stats": self._context_update(
                        pre, dict(state.get("context_stats") or {}), phase="wrap_up"
                    ),
                }

        graph = StateGraph(HarnessState)
        graph.add_node("call_model", call_model)
        graph.add_node("wrap_up", wrap_up)
        if tool_node is not None:
            graph.add_node("call_tools", call_tools)
            graph.add_edge(START, "call_model")
            graph.add_conditional_edges(
                "call_model", should_continue, {"call_tools": "call_tools", END: END}
            )
            graph.add_conditional_edges(
                "call_tools", after_tools, {"call_model": "call_model", "wrap_up": "wrap_up"}
            )
        else:
            graph.add_edge(START, "call_model")
            graph.add_edge("call_model", END)
        graph.add_edge("wrap_up", END)
        return graph.compile(checkpointer=cp)

    def run(
        self,
        query: str,
        *,
        history: Iterable[dict[str, Any]] | None = None,
        memories: Iterable[dict[str, Any]] | None = None,
        skills: Iterable[Skill] | None = None,
        tool_names: Iterable[str] | None = None,
        max_steps: int | None = None,
        base_prompt: str = "",
        checkpointer: Any = None,
        thread_id: str | None = None,
        interrupt: InterruptController | None = None,
        reporter: EventReporter | None = None,
        progress: Any = None,
        run_id: str = "",
        session_id: str = "",
        conversation_id: str = "",
        request_id: str = "",
        user_id: str = "",
        callbacks: Any = None,
        on_token: Callable[[str], None] | None = None,
        memory_recall: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> RunResult:
        """执行一次 LangGraph ReAct 闭环。

        ``on_token`` 非空时启用 LLM token 级流式输出：每收到一个文本增量就回调一次
        （支持流式的 ChatModel 走 stream，其他自定义模型自动退回 invoke 不回调）。

        ``memory_recall`` 非空时暴露 ``recall_memory`` 工具，供模型按需检索长期记忆；
        技能正文通过 ``load_skill`` 工具按需加载。
        """
        t0 = time.perf_counter()
        rep = reporter or (
            get_reporter()
            if progress is None
            else make_reporter(
                progress=progress, run_id=run_id, session_id=session_id,
                conversation_id=conversation_id, request_id=request_id, user_id=user_id,
                cfg=self.cfg,
            )
        )
        if rep is None:
            rep = make_reporter(
                run_id=run_id, session_id=session_id,
                conversation_id=conversation_id, request_id=request_id, user_id=user_id,
                cfg=self.cfg,
            )
        token = set_reporter(rep)
        controller = interrupt or self.interrupt
        controller.clear()
        if interrupt is None and self._owns_interrupt:
            # 仅在 Agent 闭环执行期间接管 SIGINT，结束后恢复，避免污染
            # REPL 的 Ctrl+C 或 /traces --serve 等阻塞命令
            controller.install()
        try:
            messages, schemas, chosen_tools, selected_skills, top_memories, budget = self._prepare(
                query,
                history=history,
                memories=memories,
                skills=skills,
                tool_names=tool_names,
                max_steps=max_steps,
                base_prompt=base_prompt,
                memory_recall=memory_recall,
            )
            disclosure = self._new_disclosure_state(selected_skills, memory_recall)
            cp = checkpointer if checkpointer is not None else self.checkpointer
            # 配有 checkpointer 时必须给 thread_id；未显式指定则生成一次性 id，避免串状态
            if cp and not thread_id:
                thread_id = rep.run_id
            agent_io_in = record_io(
                "agent_input",
                query=query,
                model=self.model_name,
                messages=messages,
                tool_schemas=schemas,
                selected_skills=[s.name for s in selected_skills],
                selected_tools=chosen_tools,
                used_memories=[str(m.get("memory_id", "")) for m in top_memories],
                history_turns=len(list(history or [])),
                max_steps=budget,
                token_window=self.cfg.token_window_for(self.model_name),
                permission_mode=self.permissions.mode,
            )
            rep.emit(
                "run_start",
                message="开始执行 Agent 闭环",
                query=query,
                model=self.model_name,
                thread_id=thread_id or "",
                skills=[s.name for s in selected_skills],
                tools=chosen_tools,
                memories=[str(m.get("memory_id", "")) for m in top_memories],
                history_turns=len(list(history or [])),
                max_steps=budget,
                token_window=self.cfg.token_window_for(self.model_name),
                permission_mode=self.permissions.mode,
                io_seq=agent_io_in["seq"],
            )
            stream_stats: dict[str, Any] = {"first_token_ms": None}
            graph = self.build_graph(
                schemas, chosen_tools, budget, checkpointer=cp, reporter=rep,
                on_token=on_token, stream_stats=stream_stats, disclosure=disclosure,
            )
            config: dict[str, Any] = (
                {"configurable": {"thread_id": thread_id}} if thread_id else {}
            )
            # 本地优先的 LangSmith 兼容 Run 追踪（回调失败不影响主链路）
            trace_callbacks = list(callbacks or []) + build_callbacks(
                self.cfg.langsmith, self.trace_callback
            )
            if trace_callbacks:
                config["callbacks"] = trace_callbacks

            initial: HarnessState = {
                "messages": _from_chat_dicts(messages),
                "step": 0,
                "traces": [],
                "answer": "",
                "interrupted": False,
                "context_stats": {},
            }
            final = graph.invoke(initial, config=config or None)

            final_messages = _to_chat_dicts(final["messages"])
            answer = ""
            for m in reversed(final_messages):
                if m["role"] == "assistant" and m.get("content"):
                    answer = m["content"]
                    break
            if final.get("interrupted") and not answer:
                answer = "（已因中断信号终止）"
            latency_ms = (time.perf_counter() - t0) * 1000
            agent_io_out = record_io(
                "agent_output",
                answer=answer,
                messages=final_messages,
                latency_ms=round(latency_ms, 2),
                first_token_ms=stream_stats.get("first_token_ms"),
                steps=final["step"],
                interrupted=bool(final.get("interrupted")),
                loaded_skills=list(disclosure.get("loaded_skills") or []),
                recalled_memory_ids=list(disclosure.get("recalled_memory_ids") or []),
                context_stats=dict(final.get("context_stats") or {}),
                io_seq=agent_io_in["seq"],
            )
            rep.emit(
                "run_end",
                message="Agent 闭环结束",
                answer=preview(answer),
                latency_ms=round(latency_ms, 2),
                first_token_ms=stream_stats.get("first_token_ms"),
                steps=final["step"],
                interrupted=bool(final.get("interrupted")),
                context_stats=dict(final.get("context_stats") or {}),
                io_seq=agent_io_out["seq"],
                io_file=agent_io_out["io_file"],
            )
            loaded_skills = list(disclosure.get("loaded_skills") or [])
            used_memories = [str(m.get("memory_id", "")) for m in top_memories]
            used_memories.extend(
                mid for mid in (disclosure.get("recalled_memory_ids") or [])
                if mid not in used_memories
            )
            return RunResult(
                answer=answer,
                messages=final_messages,
                traces=[StepTrace(**t) for t in final["traces"]],
                selected_skills=loaded_skills,
                selected_tools=chosen_tools,
                used_memories=used_memories,
                latency_ms=latency_ms,
                interrupted=bool(final.get("interrupted")),
                context_stats=dict(final.get("context_stats") or {}),
                run_id=rep.run_id,
                first_token_ms=float(stream_stats.get("first_token_ms") or 0.0),
            )
        finally:
            if self._owns_interrupt and interrupt is None:
                controller.restore()
            reset_reporter(token)

    def stats(self) -> dict[str, Any]:
        return {
            "skills": len(self.skills),
            "tools": list(self.registry._tools),
            "llm": type(self.llm).__name__,
            "model": self.model_name,
            "max_steps": self.cfg.max_steps,
            "graph": "LangGraph StateGraph",
            "checkpointer": type(self.checkpointer).__name__ if self.checkpointer else None,
            "token_window": self.cfg.token_window_for(self.model_name),
            "tool_parallel": self.cfg.tool_parallel,
            "permission_mode": self.permissions.mode,
            "langsmith": self.cfg.langsmith.as_dict(),
            "mcp": self.mcp.summary() if self.mcp is not None else {
                "enabled": bool(getattr(getattr(self.cfg, "mcp", None), "enabled", False)),
                "servers": [],
                "tools": [],
            },
        }


def render_transcript(result: RunResult) -> str:
    """把一次运行轨迹格式化为可读文本。"""
    lines = []
    for tr in result.traces:
        for c in tr.tool_calls:
            lines.append(f"  -> tool: {c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}")
        for r in tr.tool_results:
            lines.append(f"  <- {'OK' if r['ok'] else 'ERR'} [{r['name']}] {r['result'][:180]}")
    return "\n".join(lines)
