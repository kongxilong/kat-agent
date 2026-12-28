# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""通用 Agent Harness / Runtime：ReAct 调度闭环。

Prompt Build -> LLM -> Tool Calling -> State Update -> (循环直至无工具调用或达 max_steps)。
特点：
- 完全通用，不绑定客服场景；由外部注入 skills / memories / tools 决定用途；
- 不自动生成 tool，也不做周期性 tool 校验增强；
- 动态筛选 Top-K Memory / Skills / Tools，控制 Prompt 体积。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..config import AgenticConfig
from ..llm import ChatModel, LLMResponse, create_chat_model
from .skills import Skill, select_top_k
from .tools import ToolRegistry, make_tool_result

logger = logging.getLogger(__name__)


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


class AgentRuntime:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        registry: ToolRegistry | None = None,
        llm: ChatModel | None = None,
        skills: list[Skill] | None = None,
    ):
        self.cfg = cfg or AgenticConfig.load()
        self.registry = registry or ToolRegistry(self.cfg)
        self.llm = llm or create_chat_model(self.cfg.llm)
        self.skills = skills if skills is not None else []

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
    ) -> RunResult:
        """执行一次 ReAct 闭环。"""
        t0 = time.perf_counter()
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
        llm = self.llm.bind_tools(schemas) if schemas else self.llm
        budget = max_steps or self.cfg.max_steps
        traces: list[StepTrace] = []

        for step in range(1, budget + 1):
            st = time.perf_counter()
            response: LLMResponse = llm.invoke(messages)
            trace = StepTrace(step=step, latency_ms=(time.perf_counter() - st) * 1000)
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [c.__dict__ for c in response.tool_calls],
                }
            )
            if not response.has_tool_calls:
                traces.append(trace)
                break

            for call in response.tool_calls:
                trace.tool_calls.append({"name": call.name, "arguments": call.arguments})
                try:
                    result = self.registry.call(call.name, call.arguments)
                    ok = True
                except Exception as exc:  # noqa: BLE001 - 工具失败回灌给 LLM 自纠
                    result = {"error": str(exc)}
                    ok = False
                content = make_tool_result(result)
                trace.tool_results.append({"name": call.name, "ok": ok, "result": content})
                messages.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "tool_call_id": call.id,
                        "content": content,
                    }
                )
            traces.append(trace)
            # 若最后一步仍触发工具调用，则进入下一轮让 LLM 汇总；到预算上限时收尾
            if step == budget:
                wrap = llm.invoke(messages)
                messages.append({"role": "assistant", "content": wrap.content})
                break

        answer = ""
        for m in reversed(messages):
            if m["role"] == "assistant" and m.get("content"):
                answer = m["content"]
                break
        return RunResult(
            answer=answer,
            messages=messages,
            traces=traces,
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
