# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""工具执行前权限校验与交互式审批（对齐 Claude Code 的权限模型）。

两层能力：
1. **权限模式**：``default / auto / plan / ask / deny``，每种模式自带
   ``allow / ask / deny`` 三类工具列表（支持 ``*`` 通配符与前缀匹配，如 ``create_*``）；
2. **自定义规则组**：配置中的 ``permissions.allow / ask / deny`` 在模式之上叠加，
   分别代表「允许的工具组 / 需要询问的工具组 / 拒绝使用的工具组」。

判定优先级：**规则具体度优先**（精确工具名 > 前缀通配 > ``*``），
具体度相同时按 ``deny > ask > allow``，无匹配规则时默认 ``ask``。
因此 ``auto`` 模式下配置 ``deny: [create_ticket]`` 可精确禁用单个工具，
``default`` 模式下配置 ``allow: [create_ticket]`` 可精确放行单个工具。

审批闭环：``PermissionManager.check`` 在工具真正执行前调用；当判定为 ``ask`` 时，
调用注入的 ``approval_handler``（CLI 终端与用户交互），拿到审批结果后继续当前
LangGraph 执行流，无需从头重跑。拒绝时返回可读的拒绝结果供 LLM 继续推理。
"""

from __future__ import annotations

import copy
import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Literal


PermissionDecision = Literal["allow", "ask", "deny"]
ApprovalChoice = Literal["allow", "allow_always", "deny"]
RuleKind = Literal["allow", "ask", "deny"]

# 审批回调：返回 True / "allow" / "allow_always" / "always" / "a" / False / "deny" / "n"
# 或 ApprovalResult；抛异常与 None 均按拒绝处理。
ApprovalHandler = Callable[[str, dict[str, Any], str], "ApprovalResult | bool | str | None"]


@dataclass
class ApprovalResult:
    decision: ApprovalChoice = "deny"
    reason: str = ""


@dataclass
class PermissionMode:
    """单一权限模式的工具清单。"""

    name: str
    description: str = ""
    allow: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "PermissionMode":
        return cls(
            name=name,
            description=str(data.get("description", "")),
            allow=_as_rules(data.get("allow")),
            ask=_as_rules(data.get("ask")),
            deny=_as_rules(data.get("deny")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "allow": list(self.allow),
            "ask": list(self.ask),
            "deny": list(self.deny),
        }


# 只读工具：查询、检索、自反思、按需加载技能/记忆、Agent 自省（文档/工具/技能/模式），
# 以及 Claude 风格内置工具中的只读项（Read/Glob/Grep、任务清单读写、交互提问、
# 规划模式切换、工具检索、LSP 查询、Cron 列表、Monitor）。
# 写文件/命令/联网/编排类内置工具（Write/Edit/NotebookEdit/Bash/WebFetch/WebSearch/
# Agent/Workflow/Artifact/Worktree/CronCreate 等）默认走 ask 审批。
_READ_ONLY_TOOLS = [
    "knowledge_search", "crag_reflect", "query_order",
    "load_skill", "recall_memory",
    "agent_docs", "list_tools", "list_skills", "agent_status",
    "Read", "Glob", "Grep",
    "BashOutput", "KillShell",
    "TaskCreate", "TaskGet", "TaskList", "TaskUpdate", "TodoWrite",
    "AskUserQuestion",
    "EnterPlanMode", "ExitPlanMode", "ToolSearch", "LSP", "CronList", "Monitor",
]
_WRITE_TOOLS = [
    "knowledge_ingest", "create_ticket",
    "Write", "Edit", "NotebookEdit", "Bash",
    "Agent", "Workflow", "Artifact",
    "EnterWorktree", "ExitWorktree", "CronCreate", "CronDelete",
]


def is_read_only_tool(name: str) -> bool:
    """工具是否只读（无文件/系统副作用）：只读工具默认自动放行且结果可安全缓存。"""
    return str(name or "") in _READ_ONLY_TOOLS

BUILTIN_MODES: dict[str, PermissionMode] = {
    "default": PermissionMode(
        name="default",
        description="只读工具自动放行，其余工具需用户审批（推荐）",
        allow=list(_READ_ONLY_TOOLS),
        ask=["*"],
        deny=[],
    ),
    "accept_edits": PermissionMode(
        name="accept_edits",
        description="接受编辑模式：只读工具与 Write/Edit/NotebookEdit 自动放行，Bash/Web/MCP/编排等仍需审批",
        allow=list(_READ_ONLY_TOOLS) + ["Write", "Edit", "NotebookEdit"],
        ask=["*"],
        deny=[],
    ),
    "auto": PermissionMode(
        name="auto",
        description="自动放行所有工具，仅受自定义 deny 规则约束",
        allow=["*"],
        ask=[],
        deny=[],
    ),
    "plan": PermissionMode(
        name="plan",
        description="只读规划模式：仅放行只读工具，禁止写入/副作用工具",
        allow=list(_READ_ONLY_TOOLS),
        ask=[],
        deny=["*"],
    ),
    "ask": PermissionMode(
        name="ask",
        description="严格审批模式：所有工具调用都需用户确认",
        allow=[],
        ask=["*"],
        deny=[],
    ),
    "deny": PermissionMode(
        name="deny",
        description="禁止模式：拒绝一切工具调用",
        allow=[],
        ask=[],
        deny=["*"],
    ),
}


def _as_rules(value: Any) -> list[str]:
    """兼容列表与逗号分隔字符串。"""
    if value is None:
        return []
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        items = [str(x) for x in value]
    else:
        return []
    return list(dict.fromkeys(x.strip() for x in items if str(x).strip()))


def _match(pattern: str, tool_name: str) -> bool:
    """``*`` 通配：支持 ``*``、``create_*``、``*_ticket`` 与精确匹配。"""
    if pattern == "*" or pattern == tool_name:
        return True
    if "*" not in pattern:
        return False
    parts = pattern.split("*")
    if not tool_name.startswith(parts[0]):
        return False
    if len(parts) == 2:
        return tool_name.endswith(parts[1]) and len(tool_name) >= len(parts[0]) + len(parts[1])
    # 多通配符：按顺序贪心匹配
    pos = 0
    for i, part in enumerate(parts):
        if not part:
            continue
        idx = tool_name.find(part, pos)
        if idx < 0:
            return False
        if i == 0 and idx != 0:
            return False
        pos = idx + len(part)
    return not parts[-1] or tool_name.endswith(parts[-1])


def _specificity(pattern: str) -> int:
    """精确匹配最高，其次带具体字符的前缀/通配，最后 ``*``。"""
    if "*" not in pattern:
        return 1000 + len(pattern)
    return len(pattern.replace("*", ""))


_RANK: dict[RuleKind, int] = {"allow": 1, "ask": 2, "deny": 3}


def _emit(event_name: str, **data: Any) -> None:
    """延迟导入避免与 config 形成循环依赖；无运行上下文时静默。"""
    from .observability import emit

    emit(event_name, **data)


@dataclass
class PermissionConfig:
    # 未显式配置权限、也未注入审批回调时默认关闭，避免破坏既有程序化调用；
    # 交互终端、AGENTIC.permissions 配置、--permission-mode 与 /permissions 均会启用。
    enabled: bool = False
    mode: str = "default"
    allow: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    modes: dict[str, PermissionMode] = field(
        default_factory=lambda: copy.deepcopy(BUILTIN_MODES)
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None = None) -> "PermissionConfig":
        data = data or {}
        modes = copy.deepcopy(BUILTIN_MODES)
        for name, raw in (data.get("modes") or {}).items():
            if isinstance(raw, dict):
                modes[str(name)] = PermissionMode.from_dict(str(name), raw)
        env_keys = (
            "KAT_AGENTIC_PERMISSION_MODE", "KAT_AGENTIC_PERMISSIONS_ALLOW",
            "KAT_AGENTIC_PERMISSIONS_ASK", "KAT_AGENTIC_PERMISSIONS_DENY",
        )
        env_active = any(k in os.environ for k in env_keys)
        enabled = bool(data.get("enabled", bool(data) or env_active))
        mode = str(os.environ.get("KAT_AGENTIC_PERMISSION_MODE") or data.get("mode") or "default")
        if mode not in modes:
            mode = "default"
        return cls(
            enabled=enabled,
            mode=mode,
            allow=_as_rules(os.environ.get("KAT_AGENTIC_PERMISSIONS_ALLOW", data.get("allow"))),
            ask=_as_rules(os.environ.get("KAT_AGENTIC_PERMISSIONS_ASK", data.get("ask"))),
            deny=_as_rules(os.environ.get("KAT_AGENTIC_PERMISSIONS_DENY", data.get("deny"))),
            modes=modes,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "allow": list(self.allow),
            "ask": list(self.ask),
            "deny": list(self.deny),
            "available_modes": {
                name: m.as_dict() for name, m in self.modes.items()
            },
        }

    def active_mode(self) -> PermissionMode:
        return self.modes.get(self.mode) or BUILTIN_MODES["default"]

    def set_mode(self, mode: str) -> None:
        if mode not in self.modes:
            raise ValueError(f"未知权限模式: {mode}（可选: {', '.join(self.modes)}）")
        self.mode = mode
        self.enabled = True

    def add_rule(self, kind: RuleKind, pattern: str) -> None:
        if kind not in ("allow", "ask", "deny"):
            raise ValueError(f"未知规则类型: {kind}（可选 allow/ask/deny）")
        self.enabled = True
        rules = getattr(self, kind)
        if pattern not in rules:
            rules.append(pattern)

    def remove_rule(self, kind: RuleKind, pattern: str) -> bool:
        if kind not in ("allow", "ask", "deny"):
            raise ValueError(f"未知规则类型: {kind}（可选 allow/ask/deny）")
        rules = getattr(self, kind)
        if pattern in rules:
            rules.remove(pattern)
            return True
        return False

    def effective_rules(self) -> list[tuple[RuleKind, str]]:
        """模式自带规则 + 自定义规则组（后者叠加在前，便于查看）。"""
        m = self.active_mode()
        out: list[tuple[RuleKind, str]] = []
        for kind in ("allow", "ask", "deny"):
            out.extend((kind, p) for p in getattr(m, kind))
            out.extend((kind, p) for p in getattr(self, kind))
        return out

    def decide(self, tool_name: str, arguments: dict[str, Any] | None = None) -> PermissionDecision:
        best: tuple[int, int, PermissionDecision] = (-1, -1, "ask")
        for kind, pattern in self.effective_rules():
            if not _match(pattern, tool_name):
                continue
            cand = (_specificity(pattern), _RANK[kind], kind)
            if (cand[0], cand[1]) >= (best[0], best[1]):
                best = (cand[0], cand[1], cand[2])
        return best[2]


def _parse_approval(raw: ApprovalResult | bool | str | None) -> tuple[ApprovalChoice, str]:
    if isinstance(raw, ApprovalResult):
        return raw.decision, raw.reason
    if raw is True:
        return "allow", ""
    if raw is False or raw is None:
        return "deny", ""
    text = str(raw).strip().lower()
    if text in ("y", "yes", "1", "allow", "true", "ok", "允许", "同意"):
        return "allow", ""
    if text in ("a", "always", "allow_always", "allow-always", "始终允许", "总是允许"):
        return "allow_always", ""
    return "deny", ""


# 对外公开别名：Harness 恢复 interrupt 时复用同一套审批结果解析
parse_approval = _parse_approval


def _normalize_approval_value(raw: Any) -> ApprovalResult:
    """把审批返回值（含 dict 形式）归一化为 ApprovalResult。"""
    if isinstance(raw, dict):
        choice, note = parse_approval(raw.get("decision", raw.get("choice")))
        reason = str(raw.get("reason") or note or "")
        return ApprovalResult(choice, reason)
    choice, note = parse_approval(raw)
    return ApprovalResult(choice, note)


class PermissionManager:
    """执行前权限闸门 + 审批回调调度。

    ``check`` 返回 ``(allowed, reason)``；拒绝时不抛异常，由调用方把拒绝原因
    作为工具结果反馈给 LLM，保证当前 ReAct 闭环可以继续执行。
    """

    def __init__(
        self,
        config: PermissionConfig | None = None,
        approval_handler: ApprovalHandler | None = None,
    ):
        self.config = config or PermissionConfig()
        self.approval_handler = approval_handler
        self._lock = threading.RLock()
        self._session_allow: set[str] = set()
        self._session_deny: set[str] = set()

    @property
    def mode(self) -> str:
        return self.config.mode

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.config.set_mode(mode)

    def set_approval_handler(self, handler: ApprovalHandler | None) -> None:
        self.approval_handler = handler
        if handler is not None:
            self.config.enabled = True

    def reset_session(self) -> None:
        with self._lock:
            self._session_allow.clear()
            self._session_deny.clear()

    def remember_allow(self, tool_name: str) -> None:
        """记录本会话始终允许的工具（allow_always 生效）。"""
        with self._lock:
            self._session_deny.discard(tool_name)
            self._session_allow.add(tool_name)

    def remember_deny(self, tool_name: str) -> None:
        """记录本会话拒绝的工具。"""
        with self._lock:
            self._session_allow.discard(tool_name)
            self._session_deny.add(tool_name)

    def evaluate(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[PermissionDecision, str]:
        """纯判定（不触发交互审批）：返回 ``(allow|ask|deny, reason)``。

        LangGraph Harness 在工具执行节点内先调用本方法完成前置校验，
        再把所有 ``ask`` 的工具合并为一次 ``interrupt()`` 审批。
        """
        if not self.config.enabled and self.approval_handler is None:
            return "allow", "permissions_disabled"
        with self._lock:
            if tool_name in self._session_allow:
                return "allow", "session_allow"
            if tool_name in self._session_deny:
                return "deny", "session_deny"
        decision = self.config.decide(tool_name, arguments or {})
        if decision == "deny":
            return "deny", f"工具 {tool_name} 被权限策略拒绝（mode={self.mode}）"
        if decision == "allow":
            return "allow", "allowed"
        return "ask", f"工具 {tool_name} 需要审批（mode={self.mode}）"

    def _normalize_batch(
        self, raw_map: Any, requests: list[dict[str, Any]]
    ) -> dict[str, ApprovalResult]:
        """把批量审批回调返回值归一化为 {tool_call_id: ApprovalResult}。"""
        out: dict[str, ApprovalResult] = {}
        items = raw_map
        if isinstance(items, dict) and isinstance(items.get("decisions"), dict):
            items = items["decisions"]
        if not isinstance(items, dict):
            scalar = _normalize_approval_value(items)
            for r in requests:
                rid = str(r.get("tool_call_id") or r.get("name") or "")
                if scalar.decision == "allow_always":
                    self.remember_allow(str(r.get("name") or ""))
                out[rid] = ApprovalResult(scalar.decision, scalar.reason)
            return out
        for r in requests:
            rid = str(r.get("tool_call_id") or r.get("name") or "")
            name = str(r.get("name") or "")
            raw = items.get(rid)
            if raw is None:
                raw = items.get(name)
            if raw is None:
                out[rid] = ApprovalResult("deny", "未收到审批结果")
                continue
            result = _normalize_approval_value(raw)
            if result.decision == "allow_always":
                self.remember_allow(name)
            out[rid] = result
        return out

    def request_approvals(
        self, requests: list[dict[str, Any]]
    ) -> dict[str, ApprovalResult]:
        """对一批待审批工具调用统一发起一次审批（不触发 LangGraph 事件）。

        回调优先级：
        1. ``approval_handler.approve_batch(requests, mode)``：一次交互授权多个工具；
        2. 旧版单工具回调 ``approval_handler(tool, args, mode)``：逐个询问；
        3. 无审批通道：全部拒绝并给出可读原因。
        返回 ``{tool_call_id: ApprovalResult}``；``allow_always`` 会写入会话允许表。
        """
        out: dict[str, ApprovalResult] = {}
        if not requests:
            return out
        handler = self.approval_handler
        if handler is None:
            reason = "当前无交互审批通道，已拒绝执行（可在交互终端运行或使用 auto 模式）"
            for r in requests:
                rid = str(r.get("tool_call_id") or r.get("name") or "")
                out[rid] = ApprovalResult("deny", reason)
            return out

        batch = getattr(handler, "approve_batch", None)
        if callable(batch):
            try:
                raw_map = batch(requests, self.mode)
            except Exception as exc:  # noqa: BLE001 - 审批异常一律按拒绝处理
                reason = f"审批异常: {exc}"
                for r in requests:
                    rid = str(r.get("tool_call_id") or r.get("name") or "")
                    out[rid] = ApprovalResult("deny", reason)
                return out
            return self._normalize_batch(raw_map, requests)

        with self._lock:
            for r in requests:
                rid = str(r.get("tool_call_id") or r.get("name") or "")
                name = str(r.get("name") or "")
                args = dict(r.get("arguments") or {})
                try:
                    raw = handler(name, args, self.mode)
                except Exception as exc:  # noqa: BLE001
                    choice, note = "deny", f"审批异常: {exc}"
                else:
                    choice, note = parse_approval(raw)
                if choice == "allow_always":
                    self.remember_allow(name)
                out[rid] = ApprovalResult(choice, note)
        return out

    def decide(self, tool_name: str, arguments: dict[str, Any] | None = None) -> PermissionDecision:
        with self._lock:
            if tool_name in self._session_allow:
                return "allow"
            if tool_name in self._session_deny:
                return "deny"
        return self.config.decide(tool_name, arguments)

    def check(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> tuple[bool, str]:
        if not self.config.enabled and self.approval_handler is None:
            return True, "permissions_disabled"
        args = arguments or {}
        decision = self.decide(tool_name, args)
        if decision == "allow":
            _emit(
                "permission_allowed",
                message=f"权限放行工具 {tool_name}",
                tool=tool_name, mode=self.mode, decision=decision, arguments=args,
            )
            return True, "allowed"

        if decision == "deny":
            reason = f"工具 {tool_name} 被权限策略拒绝（mode={self.mode}）"
            _emit(
                "permission_denied",
                message=reason,
                tool=tool_name, mode=self.mode, decision=decision, arguments=args,
            )
            return False, reason

        handler = self.approval_handler
        if handler is None:
            reason = (
                f"工具 {tool_name} 需要审批，但当前无交互审批通道，已拒绝执行"
                f"（mode={self.mode}；可在交互终端运行或使用 auto 模式）"
            )
            _emit(
                "permission_denied",
                message=reason,
                tool=tool_name, mode=self.mode, decision="ask", arguments=args,
            )
            return False, reason

        # 并行工具调用可能同时触发审批，用锁串行化终端输入
        with self._lock:
            _emit(
                "permission_request",
                message=f"请求审批工具 {tool_name}…",
                tool=tool_name, mode=self.mode, arguments=args,
            )
            try:
                raw = handler(tool_name, args, self.mode)
            except Exception as exc:  # noqa: BLE001 - 审批异常一律按拒绝处理
                choice, note = "deny", f"审批异常: {exc}"
            else:
                choice, note = _parse_approval(raw)

            if choice == "allow_always":
                self._session_allow.add(tool_name)
            _emit(
                "permission_approval",
                message=f"工具 {tool_name} 审批结果: {choice}",
                tool=tool_name, mode=self.mode, decision=choice,
                approved=choice != "deny", reason=note, arguments=args,
            )
            if choice == "deny":
                reason = f"用户拒绝执行工具 {tool_name}"
                if note:
                    reason += f"（{note}）"
                return False, reason
            return True, "user_approved"

    def summary(self) -> dict[str, Any]:
        """供 /permissions 与 /config 展示。"""
        return {
            "enabled": self.config.enabled,
            "mode": self.mode,
            "modes": {
                name: {
                    "description": m.description,
                    "allow": list(m.allow),
                    "ask": list(m.ask),
                    "deny": list(m.deny),
                }
                for name, m in self.config.modes.items()
            },
            "rules": {
                "allow": list(self.config.allow),
                "ask": list(self.config.ask),
                "deny": list(self.config.deny),
            },
            "session_allow": sorted(self._session_allow),
            "approval_handler": self.approval_handler is not None,
        }
