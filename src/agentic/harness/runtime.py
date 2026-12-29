# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""通用 Agent Harness / Runtime：基于 LangGraph 的 ReAct 调度闭环。

用 LangGraph StateGraph 表达标准 ReAct 循环：

    START -> call_model -> should_continue
                             |-- 有 tool_calls 且未达预算 --> call_tools -> after_tools
                             |                                  |-- 未达预算 --> call_model
                             |                                  +-- 达预算 --> wrap_up -> END
                             +-- 无 tool_calls --> END

特点：
- 完全通用，不绑定客服场景；由外部注入 skills / memories / tools 决定用途；
- 不自动生成 tool，也不做周期性 tool 校验增强；
- 动态筛选 Top-K Memory / Skills / Tools，控制 Prompt 体积；
- ToolRegistry 通过 StructuredTool 适配为 LangGraph ToolNode，保留参数校验、
  指数退避重试与 tool_audit；
- 支持注入 checkpointer（如 InMemorySaver / SqliteSaver）实现多轮状态持久化；
- 对外 API（AgentRuntime.run / RunResult / StepTrace / render_transcript）保持不变。
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Iterable, Literal, TypedDict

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
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import get_config_list

from ..config import AgenticConfig
from ..llm import ChatModel, LLMResponse, ToolCall, create_chat_model
from .skills import Skill, select_top_k
from .tools import ToolRegistry, make_tool_result

logger = logging.getLogger(__name__)


class HarnessState(TypedDict):
    """LangGraph 节点之间流转的状态（messages 由 add_messages reducer 累积）。"""

    messages: Annotated[list[BaseMessage], add_messages]
    step: int
    traces: list[dict[str, Any]]
    answer: str


@dataclass
class StepTrace:
    step: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0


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


class SequentialToolNode(ToolNode):
    """顺序执行 tool_calls 的 LangGraph ToolNode。

    官方 ToolNode 默认用线程池并行执行多个 tool call，而本地 SQLite 连接
    （LocalStore / HybridStore）是单线程创建的，跨线程会触发
    ``SQLite objects created in a thread can only be used in that same thread``。
    此处仅把并行 map 改为顺序执行，其余（参数校验、错误回灌、ToolMessage 封装）
    完全复用 ToolNode，保证与本地存储兼容。
    """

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


class AgentRuntime:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        registry: ToolRegistry | None = None,
        llm: ChatModel | None = None,
        skills: list[Skill] | None = None,
        checkpointer: Any = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.registry = registry or ToolRegistry(self.cfg)
        self.llm = llm or create_chat_model(self.cfg.llm)
        self.skills = skills if skills is not None else []
        self.checkpointer = checkpointer

    def build_prompt(
        self,
        query: str,
        skills: list[Skill],
        memories: list[dict[str, Any]],
        tool_names: list[str],
        base_prompt: str = "",
    ) -> str:
        """Prompt Build：拼装角色设定 + 动态 Top-K 记忆/技能 + 工具使用约定。"""
        parts = [base_prompt or "你是一个可靠、简洁的 AI 助手，基于给定信息与工具回答用户问题。"]
        if memories:
            lines = [f"- [{m.get('kind', 'memory')}] {m['content']}" for m in memories]
            parts.append("## 相关记忆\n" + "\n".join(lines))
        if skills:
            blocks = [f"### {s.name}\n{s.content}" for s in skills if s.content]
            if blocks:
                parts.append("## 可用技能指引\n" + "\n\n".join(blocks))
        if tool_names:
            parts.append("## 可用工具\n" + ", ".join(tool_names) + "\n调用工具后依据返回结果作答，不要臆造工具输出。")
        parts.append(f"## 用户问题\n{query}")
        return "\n\n".join(parts)

    def _to_langchain_tools(self, names: list[str]) -> list[StructuredTool]:
        """把 ToolRegistry 的 ToolSpec 适配为 LangChain StructuredTool。

        实际执行仍走 ToolRegistry.call，从而完整保留参数校验、指数退避重试与
        tool_audit；ToolNode 只负责调度与 ToolMessage 封装。
        """
        tools: list[StructuredTool] = []
        for name in names:
            spec = self.registry.get(name)
            if spec is None:
                continue

            def _make_adapter(tool_name: str):
                def _call(**kwargs: Any) -> str:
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
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[Skill], list[dict[str, Any]], int]:
        """动态 Top-K 筛选 + Prompt Build，返回建图所需的初始输入。"""
        skill_pool = list(skills) if skills is not None else self.skills
        selected_skills = select_top_k(skill_pool, query, self.cfg.top_k_skills)

        # 技能可声明其依赖工具，与显式指定工具合并去重
        declared_tools: list[str] = []
        for s in selected_skills:
            for t in s.tools:
                if t in self.registry._tools and t not in declared_tools:
                    declared_tools.append(t)
        chosen_tools = list(dict.fromkeys(
            ([t for t in (tool_names or []) if t in self.registry._tools] if tool_names is not None else declared_tools)
            + declared_tools
        ))
        if tool_names is None and not chosen_tools:
            chosen_tools = list(self.registry._tools)

        top_memories = sorted(
            list(memories or []),
            key=lambda m: (float(m.get("importance", 0.5)), float(m.get("retrievability", 1.0))),
            reverse=True,
        )[: self.cfg.top_k_memories]

        system_prompt = self.build_prompt(
            query, selected_skills, top_memories, chosen_tools, base_prompt=base_prompt
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for h in list(history or [])[-10:]:
            messages.append({"role": h.get("role", "user"), "content": h.get("content", "")})
        messages.append({"role": "user", "content": query})

        schemas = self.registry.list_schemas(chosen_tools)
        budget = max_steps or self.cfg.max_steps
        return messages, schemas, chosen_tools, selected_skills, top_memories, budget

    def build_graph(
        self,
        schemas: list[dict[str, Any]],
        selected_tools: list[str],
        budget: int,
        *,
        checkpointer: Any = None,
    ) -> Any:
        """编译并返回 LangGraph ReAct 状态图（可 invoke / stream / get_state）。

        - schemas 决定绑定给 LLM 的工具声明；
        - selected_tools 决定 ToolNode 可执行的工具集合；
        - budget 为最大 ReAct 步数，由 should_continue / after_tools 条件边控制；
        - checkpointer 默认取 self.checkpointer，可为 None。
        """
        cp = checkpointer if checkpointer is not None else self.checkpointer
        lc_tools = self._to_langchain_tools(selected_tools)
        bound_llm = self.llm.bind_tools(schemas) if schemas else self.llm
        tool_node = SequentialToolNode(lc_tools) if lc_tools else None

        def call_model(state: HarnessState) -> dict[str, Any]:
            t0 = time.perf_counter()
            dict_msgs = _to_chat_dicts(state["messages"])
            response: LLMResponse = bound_llm.invoke(dict_msgs)
            calls = [
                {"id": c.id or f"call_{uuid.uuid4().hex[:8]}", "name": c.name, "args": c.arguments}
                for c in response.tool_calls
            ]
            trace: dict[str, Any] = {
                "step": state["step"] + 1,
                "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in response.tool_calls],
                "tool_results": [],
                "latency_ms": (time.perf_counter() - t0) * 1000,
            }
            return {
                "messages": [AIMessage(content=response.content, tool_calls=calls)],
                "step": state["step"] + 1,
                "traces": state["traces"] + [trace],
            }

        def should_continue(state: HarnessState) -> Literal["call_tools", "__end__"]:
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "call_tools"
            return END

        def call_tools(state: HarnessState) -> dict[str, Any]:
            assert tool_node is not None
            out = tool_node.invoke({"messages": state["messages"]})
            new_msgs: list[ToolMessage] = out.get("messages") or []
            traces = [dict(t) for t in state["traces"]]
            if traces:
                traces[-1]["tool_results"] = [
                    {
                        "name": m.name or "",
                        "ok": getattr(m, "status", "success") == "success",
                        "result": str(m.content),
                    }
                    for m in new_msgs
                ]
            return {"messages": new_msgs, "traces": traces}

        def after_tools(state: HarnessState) -> Literal["call_model", "wrap_up"]:
            return "wrap_up" if state["step"] >= budget else "call_model"

        def wrap_up(state: HarnessState) -> dict[str, Any]:
            """达到预算上限且仍有工具调用时，再让 LLM 汇总一次（不带工具）。"""
            response = self.llm.invoke(_to_chat_dicts(state["messages"]))
            return {"messages": [AIMessage(content=response.content)]}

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
    ) -> RunResult:
        """执行一次 LangGraph ReAct 闭环。"""
        t0 = time.perf_counter()
        messages, schemas, chosen_tools, selected_skills, top_memories, budget = self._prepare(
            query,
            history=history,
            memories=memories,
            skills=skills,
            tool_names=tool_names,
            max_steps=max_steps,
            base_prompt=base_prompt,
        )
        cp = checkpointer if checkpointer is not None else self.checkpointer
        # 配有 checkpointer 时必须给 thread_id；未显式指定则生成一次性 id，避免串状态
        if cp and not thread_id:
            thread_id = f"run_{uuid.uuid4().hex[:12]}"
        graph = self.build_graph(schemas, chosen_tools, budget, checkpointer=cp)
        config = {"configurable": {"thread_id": thread_id}} if thread_id else None

        initial: HarnessState = {
            "messages": _from_chat_dicts(messages),
            "step": 0,
            "traces": [],
            "answer": "",
        }
        final = graph.invoke(initial, config=config) if config else graph.invoke(initial)

        final_messages = _to_chat_dicts(final["messages"])
        answer = ""
        for m in reversed(final_messages):
            if m["role"] == "assistant" and m.get("content"):
                answer = m["content"]
                break
        return RunResult(
            answer=answer,
            messages=final_messages,
            traces=[StepTrace(**t) for t in final["traces"]],
            selected_skills=[s.name for s in selected_skills],
            selected_tools=chosen_tools,
            used_memories=[str(m.get("memory_id", "")) for m in top_memories],
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "skills": len(self.skills),
            "tools": list(self.registry._tools),
            "llm": type(self.llm).__name__,
            "max_steps": self.cfg.max_steps,
            "graph": "LangGraph StateGraph",
            "checkpointer": type(self.checkpointer).__name__ if self.checkpointer else None,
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
