# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""SKILL.md 加载与 Top-K 动态筛选。

复用并简化原 cli 的 front-matter 约定，支持：
---
name: knowledge-qa
description: ...
keywords: [知识, 问答, 客服]
tools: [knowledge_search, crag_reflect]
---
正文（作为 Prompt 的 skill 指引）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Skill:
    name: str
    description: str
    content: str
    keywords: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    path: str = ""

    def relevance(self, text: str) -> float:
        low = text.lower()
        score = 0.0
        for kw in self.keywords:
            if kw.lower() in low:
                score += 2.0
        for tok in re.findall(r"[a-z0-9\u4e00-\u9fff]{2,}", self.description.lower()):
            if tok in low:
                score += 0.3
        return score


def _parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    meta: dict[str, Any] = {}
    key: str | None = None
    for line in lines[1:end]:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("- ") and key:
            meta.setdefault(key, [])
            if not isinstance(meta[key], list):
                meta[key] = [meta[key]]
            meta[key].append(s[2:].strip())
            continue
        if ":" in s:
            k, v = s.split(":", 1)
            key = k.strip()
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                try:
                    meta[key] = json.loads(v)
                except json.JSONDecodeError:
                    meta[key] = [x.strip() for x in v[1:-1].split(",") if x.strip()]
            else:
                meta[key] = v.strip("\"'")
    return meta, "\n".join(lines[end + 1:]).strip()


def load_skills(skills_dir: str | Path) -> list[Skill]:
    root = Path(skills_dir)
    if not root.exists():
        return []
    skills: list[Skill] = []
    for path in sorted(root.rglob("SKILL.md")):
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        keywords = meta.get("keywords") or []
        tools = meta.get("tools") or []
        if isinstance(keywords, str):
            keywords = [x.strip() for x in keywords.split(",") if x.strip()]
        if isinstance(tools, str):
            tools = [x.strip() for x in tools.split(",") if x.strip()]
        skills.append(
            Skill(
                name=str(meta.get("name") or path.parent.name),
                description=str(meta.get("description") or ""),
                content=body,
                keywords=[str(k) for k in keywords],
                tools=[str(t) for t in tools],
                metadata=meta,
                path=str(path),
            )
        )
    return skills


def select_top_k(skills: list[Skill], query: str, top_k: int = 3) -> list[Skill]:
    """按关键词/描述匹配度动态筛选 Top-K skills，按分数降序。"""
    scored = [(s.relevance(query), i, s) for i, s in enumerate(skills)]
    ranked = [item for item in scored if item[0] > 0]
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [s for _, _, s in ranked[:top_k]]
