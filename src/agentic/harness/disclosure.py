# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Claude Code 风格渐进式上下文披露（Progressive Disclosure）。

对齐 Claude Agent Skills 的分层加载思路：

- **Level 1 元数据**：技能 ``name + description`` 常驻 System Prompt，仅作为目录；
- **Level 2 技能正文**：模型判断当前任务需要某技能时，调用 ``load_skill`` 工具，
  由 Harness 把 ``SKILL.md`` 全文以 ``<system-reminder>`` 包裹的 user 消息
  注入当前轮（而不是每轮固定拼在历史消息之前）；
- **长期记忆**：不再每轮预先召回注入，模型需要时调用 ``recall_memory`` 按当前
  问题检索，召回结果同样以 ``<system-reminder>`` user 消息注入，内部保留
  ``<user_memory>`` 标签。

所有注入内容只在当前 Run 内有效，不写入短期记忆 turns。
"""

from __future__ import annotations

from typing import Any, Iterable

from ..prompts import prompt_loader

LOAD_SKILL_TOOL = "load_skill"
RECALL_MEMORY_TOOL = "recall_memory"
HARNESS_TOOL_NAMES: tuple[str, ...] = (LOAD_SKILL_TOOL, RECALL_MEMORY_TOOL)

SYSTEM_REMINDER_OPEN = "<system-reminder>"
SYSTEM_REMINDER_CLOSE = "</system-reminder>"


def load_skill_schema() -> dict[str, Any]:
    """load_skill 工具的 OpenAI function schema（与 ToolRegistry.as_schema 同构）。"""
    return {
        "name": LOAD_SKILL_TOOL,
        "description": (
            "加载指定技能的完整说明（SKILL.md 正文）。System Prompt 中只列出了可用技能的"
            "名称与简介；当判断当前任务需要某个技能时，先调用本工具加载全文，再严格按技能"
            "说明执行。同一技能在一个任务内只需加载一次。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "要加载的技能名称，必须是 System Prompt 可用技能列表中列出的名称之一。",
                }
            },
            "required": ["name"],
        },
        "keywords": ["技能", "skill", "加载"],
    }


def recall_memory_schema() -> dict[str, Any]:
    """recall_memory 工具的 OpenAI function schema。"""
    return {
        "name": RECALL_MEMORY_TOOL,
        "description": (
            "按需检索当前用户的长期记忆（偏好、历史咨询事实等）。只有当问题需要回忆用户"
            "长期信息或历史上下文时才调用，传入与问题相关的检索词；返回的记忆会以 "
            "system-reminder 形式注入后续消息，仅使用与当前请求相关的内容。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索长期记忆的查询词或问题描述，尽量具体。",
                },
                "top_k": {
                    "type": "integer",
                    "description": "最多返回多少条记忆，默认使用配置 top_k_memories。",
                },
            },
            "required": ["query"],
        },
        "keywords": ["记忆", "memory", "回忆", "偏好"],
    }


def harness_tool_schemas(
    *, has_skills: bool = False, memory_available: bool = False
) -> list[dict[str, Any]]:
    """按当前 Runtime 能力返回需要绑定给模型的内部工具 schema。"""
    out: list[dict[str, Any]] = []
    if has_skills:
        out.append(load_skill_schema())
    if memory_available:
        out.append(recall_memory_schema())
    return out


def build_skill_catalog(skills: Iterable[Any]) -> str:
    """把技能元数据（name + description）渲染为 System Prompt 目录块。"""
    items: list[str] = []
    for s in skills:
        name = str(getattr(s, "name", "") or "").strip()
        if not name:
            continue
        desc = " ".join(str(getattr(s, "description", "") or "").split())
        items.append(f"- {name}: {desc}" if desc else f"- {name}")
    if not items:
        return ""
    return prompt_loader.get_prompt("skill_catalog", items="\n".join(items))


def build_memory_hint() -> str:
    """长期记忆按需检索的 System Prompt 说明块。"""
    return prompt_loader.get_prompt("memory_hint")


def format_skill_block(skill: Any) -> str:
    """把单个技能全文渲染为 ``<skills>`` 标签块。"""
    name = str(getattr(skill, "name", "") or "").strip()
    content = str(getattr(skill, "content", "") or "").strip()
    return f"<skills>\n### {name}\n{content}\n</skills>"


def format_memory_block(memories: Iterable[dict[str, Any]]) -> str:
    """把召回的记忆列表渲染为 ``<user_memory>`` 标签块。"""
    lines = [
        f"- [{m.get('kind', 'memory')}] {str(m.get('content', '')).strip()}"
        for m in memories
        if str(m.get("content", "")).strip()
    ]
    if not lines:
        return ""
    return "<user_memory>\n" + "\n".join(lines) + "\n</user_memory>"


def wrap_system_reminder(blocks: Iterable[str]) -> str:
    """用 ``<system-reminder>`` 包裹一组上下文块（对齐 Claude Code 的注入形式）。"""
    inner = [b.strip() for b in blocks if b and str(b).strip()]
    if not inner:
        return ""
    return (
        f"{SYSTEM_REMINDER_OPEN}\n"
        + "\n\n".join(inner)
        + f"\n{SYSTEM_REMINDER_CLOSE}"
    )


def is_system_reminder_text(text: Any) -> bool:
    """判断消息内容是否为 harness 注入的 system-reminder 上下文（兼容多模态块列表）。"""
    if isinstance(text, list):
        parts: list[str] = []
        for item in text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        text = "\n".join(parts)
    return str(text or "").lstrip().startswith(SYSTEM_REMINDER_OPEN)
