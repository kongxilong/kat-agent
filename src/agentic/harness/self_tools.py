# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Agent 自省类工具：使用文档、可用工具/技能、当前模式与配置说明。

这些工具让模型在用户询问「怎么使用这个 Agent」「你有哪些工具/技能」
「你现在是什么模式、模式怎么配置」时，直接读取运行时的真实注册表与工程文档，
而不是凭空编造。所有工具均为只读，默认权限模式下自动放行。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable

SELF_TOOL_NAMES: tuple[str, ...] = (
    "agent_docs",
    "list_tools",
    "list_skills",
    "agent_status",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-/]+|[\u4e00-\u9fff]+")


def _find_docs_root() -> Path | None:
    """定位工程文档根目录：环境变量 > 包路径回溯 > 当前工作目录。"""
    candidates: list[Path] = []
    env = os.environ.get("KAT_AGENTIC_DOCS_DIR")
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve()
    # <repo>/src/agentic/harness/self_tools.py -> <repo>
    for parent in list(here.parents)[:5]:
        candidates.append(parent)
    candidates.append(Path.cwd())
    seen: set[Path] = set()
    for root in candidates:
        try:
            root = root.resolve()
        except OSError:
            continue
        if root in seen:
            continue
        seen.add(root)
        if (root / "docs").is_dir() or (root / "README.md").is_file():
            return root
    return None


def _doc_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    for name in ("README.md", "README_EN.md"):
        p = root / name
        if p.is_file():
            paths.append(p)
    docs = root / "docs"
    if docs.is_dir():
        paths.extend(sorted(p for p in docs.rglob("*.md") if p.is_file()))
    return paths


def _doc_title(text: str) -> str:
    for line in text.splitlines()[:30]:
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip()
    return ""


def _query_terms(query: str) -> list[str]:
    """把中文查询拆成整词 + bigram，英文按单词拆分，用于词面检索打分。"""
    terms: list[str] = []
    for tok in _TOKEN_RE.findall(str(query or "").lower()):
        if _CJK_RE.fullmatch(tok):
            terms.append(tok)
            if len(tok) >= 2:
                terms.extend(tok[i:i + 2] for i in range(len(tok) - 1))
        elif len(tok) >= 2:
            terms.append(tok)
    # 去重保序
    return list(dict.fromkeys(terms))


def _snippets(text: str, terms: list[str], *, max_snippets: int = 3, width: int = 500) -> list[str]:
    lines = text.splitlines()
    hit_idx: list[int] = []
    lowered_terms = [t for t in terms if t]
    for i, line in enumerate(lines):
        low = line.lower()
        if any(t in low for t in lowered_terms):
            hit_idx.append(i)
    windows: list[tuple[int, int]] = []
    for idx in hit_idx:
        start = max(0, idx - 1)
        end = min(len(lines), idx + 2)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], end))
        else:
            windows.append((start, end))
    out: list[str] = []
    for start, end in windows[:max_snippets]:
        block = "\n".join(lines[start:end]).strip()
        if len(block) > width:
            block = block[:width].rstrip() + "…"
        if block:
            out.append(block)
    if not out and lines:
        out.append("\n".join(lines[:12])[:width])
    return out


def _resolve_doc(root: Path, raw_path: str) -> Path | None:
    """只在允许的文档集合内解析 path，防止路径穿越读取任意文件。"""
    raw = str(raw_path or "").strip()
    if not raw:
        return None
    allowed = {p.resolve() for p in _doc_paths(root)}
    if not allowed:
        return None
    cand = Path(raw)
    target = cand.resolve() if cand.is_absolute() else (root / cand).resolve()
    if target in allowed:
        return target
    low = raw.lstrip("/").lower()
    name = cand.name.lower()
    matches = [
        p for p in sorted(allowed)
        if str(p.relative_to(root)).lower() == low or p.name.lower() == name
    ]
    if not matches:
        return None
    return min(matches, key=lambda p: len(str(p)))


def register_self_tools(
    registry: Any,
    cfg: Any,
    *,
    skills_provider: Callable[[], Iterable[Any]] | None = None,
    permissions: Any = None,
    docs_root: str | Path | None = None,
) -> list[str]:
    """向 ToolRegistry 注册 Agent 自省工具，返回已注册的工具名列表。"""
    root_override = Path(docs_root).expanduser().resolve() if docs_root else None

    def _docs_root() -> Path | None:
        if root_override is not None:
            return root_override
        return _find_docs_root()

    def agent_docs(query: str = "", path: str = "", max_chars: int = 3000) -> dict[str, Any]:
        """读取本工程内部使用文档（README、docs/**/*.md），用于回答「这个 Agent 怎么用」。

        Args:
            query: 关键词或问题，按词面相关性检索相关文档片段；为空且未传 path 时返回文档目录。
            path: 指定文档的相对路径，如 docs/agentic/06-permissions.md，读取其正文片段。
            max_chars: 返回正文的最大字符数，默认 3000，范围 200-8000。
        """
        root = _docs_root()
        if root is None or not root.exists():
            return {
                "ok": False,
                "error": "docs_not_found",
                "message": "未找到工程文档目录，可设置环境变量 KAT_AGENTIC_DOCS_DIR 指向 docs 所在目录。",
            }
        paths = _doc_paths(root)
        if not paths:
            return {
                "ok": False,
                "error": "docs_empty",
                "message": f"文档目录 {root} 下没有可读取的 Markdown 文档。",
            }
        limit = max(200, min(int(max_chars or 3000), 8000))

        if path:
            target = _resolve_doc(root, path)
            allowed_list = [str(p.relative_to(root)) for p in paths]
            if target is None:
                return {
                    "ok": False,
                    "error": "doc_not_found",
                    "message": f"未找到文档 {path!r}，只能读取 README 与 docs/**/*.md。",
                    "available": allowed_list,
                }
            text = target.read_text(encoding="utf-8", errors="replace")
            return {
                "ok": True,
                "path": str(target.relative_to(root)),
                "title": _doc_title(text),
                "total_chars": len(text),
                "truncated": len(text) > limit,
                "content": text[:limit],
            }

        if not query.strip():
            docs = []
            for p in paths:
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                docs.append({
                    "path": str(p.relative_to(root)),
                    "title": _doc_title(text),
                    "chars": len(text),
                })
            return {
                "ok": True,
                "root": str(root),
                "count": len(docs),
                "documents": docs,
                "hint": "传 query 可按关键词检索文档片段，或传 path 读取指定文档正文。",
            }

        terms = _query_terms(query)
        scored: list[tuple[float, Path, str]] = []
        for p in paths:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            low = text.lower()
            score = 0.0
            for term in terms:
                hits = low.count(term)
                if hits:
                    score += hits * (3.0 if len(term) >= 2 else 1.0)
            title = _doc_title(text).lower()
            if title and any(t in title for t in terms):
                score += 12.0
            if score > 0:
                scored.append((score, p, text))
        scored.sort(key=lambda item: (-item[0], str(item[1])))
        matches: list[dict[str, Any]] = []
        remaining = limit
        for score, p, text in scored[:3]:
            if remaining <= 0:
                break
            snippets = _snippets(text, terms)
            used: list[str] = []
            for sn in snippets:
                if remaining <= 0:
                    break
                piece = sn[:remaining]
                used.append(piece)
                remaining -= len(piece)
            matches.append({
                "path": str(p.relative_to(root)),
                "title": _doc_title(text),
                "score": round(score, 2),
                "snippets": used,
            })
        if not matches:
            return {
                "ok": True,
                "query": query,
                "matches": [],
                "available": [str(p.relative_to(root)) for p in paths],
                "hint": "未匹配到相关片段，可换更具体的关键词，或传 path 读取具体文档。",
            }
        return {"ok": True, "query": query, "matches": matches}

    def list_tools() -> dict[str, Any]:
        """列出当前运行时已注册且可用的全部工具（名称、说明、参数、来源、权限判定）。

        当用户询问「你可以使用哪些工具 / tools」「某个工具是做什么的」时调用。
        """
        tools: list[dict[str, Any]] = []
        registry_tools = getattr(registry, "_tools", {}) or {}
        for spec in registry_tools.values():
            name = str(getattr(spec, "exposed_name", None) or getattr(spec, "name", "") or "")
            if not name:
                continue
            params = getattr(spec, "parameters", None) or {}
            props = params.get("properties") if isinstance(params, dict) else None
            item: dict[str, Any] = {
                "name": name,
                "description": str(getattr(spec, "description", "") or ""),
                "keywords": list(getattr(spec, "keywords", None) or []),
                "kind": "mcp" if getattr(spec, "is_mcp", False) else "local",
                "args": list(props.keys()) if isinstance(props, dict) else [],
            }
            if getattr(spec, "is_mcp", False):
                item["mcp_server"] = getattr(spec, "mcp_server", "")
            if permissions is not None:
                try:
                    decision, _ = permissions.evaluate(name)
                    item["permission"] = decision
                except Exception:  # noqa: BLE001 - 权限信息只是辅助展示
                    pass
            tools.append(item)
        tools.sort(key=lambda t: t["name"])
        return {
            "ok": True,
            "count": len(tools),
            "tools": tools,
            "note": "内部按需披露工具 load_skill / recall_memory 由 Harness 动态注入，不在此列表内。",
        }

    def list_skills() -> dict[str, Any]:
        """列出当前已加载、可供使用的技能（skills）及其说明、关键词和声明工具。

        当用户询问「你支持哪些技能 / skills」「你能做什么」时调用；需要技能完整步骤时再调用 load_skill。
        """
        skills = list(skills_provider() or []) if callable(skills_provider) else []
        items: list[dict[str, Any]] = []
        for s in skills:
            items.append({
                "name": str(getattr(s, "name", "") or ""),
                "description": str(getattr(s, "description", "") or ""),
                "keywords": list(getattr(s, "keywords", None) or []),
                "tools": list(getattr(s, "tools", None) or []),
                "content_chars": len(str(getattr(s, "content", "") or "")),
            })
        return {
            "ok": True,
            "count": len(items),
            "skills_dir": str(getattr(cfg, "skills_dir", "") or ""),
            "skills": items,
            "hint": "以上仅为技能目录；需要某个技能的完整操作步骤时，请调用 load_skill(name=技能名)。",
        }

    def agent_status() -> dict[str, Any]:
        """查看 Agent 当前运行模式与关键配置，并给出模式配置方式。

        当用户询问「你现在是什么模式」「权限模式是什么」「模式/配置怎么改」时调用。
        """
        pm = permissions
        summary: dict[str, Any] = {}
        if pm is not None:
            try:
                summary = pm.summary()
            except Exception:  # noqa: BLE001
                summary = {}
        permission_info = {
            "mode": summary.get("mode") or getattr(cfg.permissions, "mode", "default"),
            "enabled": bool(
                summary.get("enabled", getattr(cfg.permissions, "enabled", False))
            ),
            "approval_channel": bool(summary.get("approval_handler", False)),
            "custom_rules": summary.get("rules", {
                "allow": list(getattr(cfg.permissions, "allow", []) or []),
                "ask": list(getattr(cfg.permissions, "ask", []) or []),
                "deny": list(getattr(cfg.permissions, "deny", []) or []),
            }),
            "session_allow": list(summary.get("session_allow", []) or []),
            "available_modes": {
                name: {
                    "description": str(info.get("description", "")),
                    "allow": list(info.get("allow", [])),
                    "ask": list(info.get("ask", [])),
                    "deny": list(info.get("deny", [])),
                }
                for name, info in (summary.get("modes") or {}).items()
            },
            "how_to_configure": [
                "conf.yaml 的 AGENTIC.permissions：enabled: true + mode: default|accept_edits|auto|plan|ask|deny + allow/ask/deny 规则",
                "启动参数：--permission-mode <模式名>",
                "交互终端：/permissions mode <模式名>；/permissions test <工具名>；/permissions allow|ask|deny <工具或通配>",
                "环境变量：KAT_AGENTIC_PERMISSION_MODE，或 KAT_AGENTIC_PERMISSIONS_ALLOW/ASK/DENY",
                "详细说明见 docs/agentic/06-permissions.md，可调用 agent_docs(path='docs/agentic/06-permissions.md') 读取",
            ],
        }
        skills = list(skills_provider() or []) if callable(skills_provider) else []
        registry_tools = getattr(registry, "_tools", {}) or {}
        llm_cfg = getattr(cfg, "llm", None)
        model = str(getattr(llm_cfg, "model", "") or "") if llm_cfg is not None else ""
        fallback = (
            str(getattr(llm_cfg, "fallback_model_name", "") or "")
            if llm_cfg is not None else ""
        )
        return {
            "ok": True,
            "permission": permission_info,
            "runtime": {
                "model": model or "(未配置真实模型，离线/Mock 模式)",
                "fallback_model": fallback,
                "stream": bool(getattr(cfg, "stream", False)),
                "agent_profile": (
                    cfg.resolved_agent_profile()
                    if hasattr(cfg, "resolved_agent_profile") else ""
                ),
                "workspace": str(
                    getattr(cfg, "workspace", "")
                    or os.getcwd()
                ),
                "builtin_tools_enabled": bool(
                    getattr(cfg, "builtin_tools_enabled", False)
                ),
                "sandbox_mode": str(getattr(cfg, "sandbox_mode", "off") or "off"),
                "lsp_enabled": bool(getattr(cfg, "lsp_enabled", True)),
                "artifacts_dir": str(getattr(cfg, "artifacts_dir", "") or ""),
                "token_window": (
                    int(cfg.token_window_for(model or ""))
                    if hasattr(cfg, "token_window_for") else 0
                ),
                "max_steps": int(getattr(cfg, "max_steps", 0) or 0),
                "skills_count": len(skills),
                "tools_count": len(registry_tools),
                "top_k_memories": int(getattr(cfg, "top_k_memories", 0) or 0),
                "memory_min_relevance": float(
                    getattr(cfg, "memory_min_relevance", 0.0) or 0.0
                ),
            },
            "note": (
                "交互终端始终启用权限校验；单轮 chat 与程序化调用默认按 conf.yaml 的 "
                "AGENTIC.permissions.enabled 决定是否启用。"
            ),
        }

    registrations = [
        (
            "agent_docs",
            "读取本工程内部使用文档（README、docs/**/*.md）。当用户询问这个 Agent 怎么使用、"
            "如何配置、某项功能说明时调用；可先按 query 检索片段，或按 path 读取指定文档。",
            agent_docs,
            ["怎么用", "使用", "帮助", "文档", "docs", "说明", "配置", "help"],
        ),
        (
            "list_tools",
            "列出当前运行时已注册且可用的全部工具（名称、说明、参数、来源与权限判定）。"
            "当用户询问「你有哪些工具 / tools / 某个工具能做什么」时调用。",
            list_tools,
            ["工具", "tools", "能力", "能做什么"],
        ),
        (
            "list_skills",
            "列出当前已加载、可供使用的技能（skills）目录（名称、说明、关键词、声明工具）。"
            "当用户询问「你支持哪些技能 / skills / 你能做什么」时调用。",
            list_skills,
            ["技能", "skills", "能力", "能做什么"],
        ),
        (
            "agent_status",
            "查看 Agent 当前运行模式与关键配置（权限模式、规则、模型、技能/工具数量等），"
            "并给出模式配置方式。当用户询问「你现在是什么模式 / 权限模式 / 模式怎么配置」时调用。",
            agent_status,
            ["模式", "权限", "配置", "mode", "permission", "status"],
        ),
    ]
    registered: list[str] = []
    for name, desc, fn, keywords in registrations:
        registry.register(name, desc, fn, keywords=keywords)
        registered.append(name)
    return registered
