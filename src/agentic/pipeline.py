# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""端到端编排：把四大责任块装配成一条客服问答链路。

流程：
  意图路由(规则/缓存/小模型) -> 闲聊/转人工直接返回
                            -> QA：读取分层记忆 -> 通用 ReAct Harness（多轮改写仅用于缓存键）
                               (动态 Top-K skills/tools/memory，CRAG 工具按需自反思)
                            -> 写回会话轮次、长期记忆、语义缓存。

同时保持通用性：若不需要客服路由，可直接用 AgentRuntime + 任意 skills/tools 跑别的用途。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AgenticConfig
from .db_log import configure_db_query_log
from .harness import (
    AgentRuntime,
    PlanModeController,
    Skill,
    ToolRegistry,
    load_skills,
    register_builtin_tools,
    render_transcript,
)
from .harness.self_tools import register_self_tools
from .knowledge import (
    CRAGReflector,
    HybridRetriever,
    KnowledgeIngestor,
    register_knowledge_tools,
)
from .llm import ChatModel, create_chat_model
from .memory import MemoryManager
from .permissions import (
    ApprovalHandler,
    PermissionConfig,
    PermissionManager,
    is_read_only_tool,
)
from .prompts import prompt_loader
from .observability import (
    EventReporter,
    configure_logging,
    emit,
    get_reporter,
    make_reporter,
    new_request_id,
    new_session_id,
    preview,
    reset_reporter,
    set_reporter,
)
from .router import IntentRouter, QueryRewriter, RouteDecision, SemanticCache
from .storage import LocalStore


@dataclass
class PipelineResponse:
    query: str
    answer: str
    intent: str
    route_reason: str
    rewritten_query: str
    cache_hit: str = ""
    selected_skills: list[str] = field(default_factory=list)
    selected_tools: list[str] = field(default_factory=list)
    transcripts: str = ""
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    session_id: str = ""
    conversation_id: str = ""
    request_id: str = ""


class AgenticPipeline:
    def __init__(
        self,
        cfg: AgenticConfig | None = None,
        *,
        store: LocalStore | None = None,
        llm: ChatModel | None = None,
        skills: list[Skill] | None = None,
        extra_tools: bool = True,
    ):
        self.cfg = cfg or AgenticConfig.load()
        if self.cfg.log_enabled:
            configure_logging(self.cfg)
        configure_db_query_log(
            enabled=self.cfg.db_query_log_enabled,
            max_rows=self.cfg.db_query_log_max_rows,
            max_chars=self.cfg.db_query_log_max_chars,
            include_ddl=self.cfg.db_query_log_include_ddl,
        )
        self.store = store or LocalStore(self.cfg.db_path, dim=self.cfg.embed_dim)
        self.llm = llm or create_chat_model(self.cfg.llm)
        self.skills = skills if skills is not None else load_skills(self.cfg.skills_dir)

        self.ingestor = KnowledgeIngestor(self.cfg, self.store, llm=self.llm)
        self.retriever = HybridRetriever(self.cfg, self.store)
        self.crag = CRAGReflector(self.cfg, self.retriever, llm=self.llm)
        self.cache = SemanticCache(self.cfg, self.store)
        self.rewriter = QueryRewriter(self.cfg, self.llm)
        self.router = IntentRouter(self.cfg, self.cache, self.rewriter, self.llm)
        self.memory = MemoryManager(self.cfg, self.store, embedder=self.retriever.embedder)

        self.registry = ToolRegistry(self.cfg, self.store)
        self._ask_user_handler: Any = None
        register_knowledge_tools(
            self.registry, ingestor=self.ingestor, retriever=self.retriever, crag=self.crag
        )
        self.permissions = PermissionManager(self.cfg.permissions)
        # 规划模式控制器（EnterPlanMode / ExitPlanMode 与权限层联动）
        self._plan_controller = PlanModeController(self.permissions, ask_user=self._ask_user)
        if extra_tools:
            self._register_default_tools()
        # Agent 自省工具：使用文档 / 可用 tools / 可用 skills / 当前模式与配置
        register_self_tools(
            self.registry,
            self.cfg,
            skills_provider=lambda: self.skills,
            permissions=self.permissions,
        )
        # Claude 风格内置工具（基础工具 + 子代理/规划/Worktree/Cron/Monitor/Workflow/Artifact/LSP 等）
        if getattr(self.cfg, "builtin_tools_enabled", True):
            register_builtin_tools(
                self.registry,
                self.cfg,
                llm=self.llm,
                ask_user=self._ask_user,
                sandbox_mode=getattr(self.cfg, "sandbox_mode", "off"),
                artifacts_dir=getattr(self.cfg, "artifacts_dir", None),
                lsp_servers=getattr(self.cfg, "lsp_servers", None),
                lsp_enabled=getattr(self.cfg, "lsp_enabled", True),
                cron_runner=self._run_cron_job,
                subagent_runner=self._run_subagent,
                tool_runner=self._run_workflow_tool,
                tool_provider=lambda: self.registry.list_schemas(),
                plan_controller=self._plan_controller,
                on_workspace_change=self._on_builtin_workspace_change,
            )
        workspace = str(getattr(self.cfg, "workspace", "") or "").strip()
        self.runtime = AgentRuntime(
            self.cfg, self.registry, self.llm, self.skills, permissions=self.permissions,
            cwd=workspace or None,
        )

    def set_approval_handler(self, handler: ApprovalHandler | None) -> None:
        """供 CLI/服务注入交互式审批回调，与 runtime 共享同一个权限闸门。"""
        self.permissions.set_approval_handler(handler)

    def set_ask_user_handler(self, handler: Any) -> None:
        """供 CLI/服务注入 AskUserQuestion 交互回调 ``(questions) -> {question: answer}``。"""
        self._ask_user_handler = handler

    def workspace(self) -> str:
        """当前文件/命令工具的工作目录（未显式配置时为进程当前目录）。"""
        raw = str(getattr(self.cfg, "workspace", "") or "").strip()
        return str(Path(raw).expanduser().resolve()) if raw else str(Path.cwd().resolve())

    def set_workspace(self, path: str | Path) -> str:
        """切换工作目录：同步 cfg.workspace、内置工具状态（含 LSP）、runtime.cwd 与 KAT.md 查找目录。"""
        target = Path(path).expanduser().resolve()
        if not target.exists() or not target.is_dir():
            raise ValueError(f"工作目录不存在或不是目录: {target}")
        self.cfg.workspace = str(target)
        setter = getattr(self.registry, "set_builtin_workspace", None)
        if callable(setter):
            setter(str(target))
        self.runtime.cwd = target
        return str(target)

    def _on_builtin_workspace_change(self, path: Path) -> None:
        """内置工具（EnterWorktree / ExitWorktree）切换工作目录后的同步回调。"""
        target = Path(path).expanduser().resolve()
        self.cfg.workspace = str(target)
        self.runtime.cwd = target

    def _run_workflow_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Workflow 的工具步骤执行器：先过权限闸门，再调用注册表中的工具。"""
        allowed, reason = self.permissions.check(name, arguments or {})
        if not allowed:
            return json.dumps(
                {"ok": False, "error": "permission_denied", "tool": name, "reason": reason},
                ensure_ascii=False,
            )
        try:
            result = self.registry.call(name, arguments or {})
        except Exception as exc:  # noqa: BLE001 - 单步失败作为结果返回给工作流
            return json.dumps(
                {"ok": False, "error": str(exc), "tool": name}, ensure_ascii=False
            )
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)

    def _run_cron_job(self, job: Any) -> str:
        """Cron 到期任务执行器：把 job.prompt 作为一次独立请求交给 Pipeline 处理。"""
        prompt = str(getattr(job, "prompt", "") or "").strip()
        if not prompt:
            return ""
        resp = self.handle(
            prompt,
            conversation_id=f"cron_{getattr(job, 'id', 'job')}",
            use_cache=False,
            remember=False,
        )
        return str(resp.answer or "")

    def _run_subagent(
        self, prompt: str, subagent_type: str = "general-purpose",
        max_steps: int | None = None,
    ) -> str:
        """Agent 子代理执行器：创建轻量子 Runtime 复用同一模型 / 工具 / 权限 / 工作目录。

        - general-purpose：可用除 Agent / 交互 / 工作流编排外的全部工具，沿用父权限管理器；
        - explore / plan：仅暴露只读工具，并强制使用只读的 plan 权限管理器；
        - 子代理独立 thread、不读写父会话历史（conversation_id 为空），不能递归调用 Agent。
        """
        stype = (subagent_type or "general-purpose").strip().lower()
        excluded = {
            "Agent", "AskUserQuestion", "EnterPlanMode", "ExitPlanMode",
            "EnterWorktree", "ExitWorktree", "CronCreate", "CronDelete", "Workflow",
        }
        if stype in ("explore", "plan"):
            tools = [
                n for n in self.registry.tool_names()
                if n not in excluded and is_read_only_tool(n)
            ]
            perm = PermissionManager(PermissionConfig(enabled=True, mode="plan"))
            prompt_name = "subagent_explore"
        else:
            tools = [n for n in self.registry.tool_names() if n not in excluded]
            perm = self.permissions
            prompt_name = "subagent_general"
        if not tools:
            return "Error: 没有可供子代理使用的工具。"
        child = AgentRuntime(
            self.cfg,
            self.registry,
            self.llm,
            skills=[],
            permissions=perm,
            mcp_manager=getattr(self.runtime, "mcp", None),
            cwd=self.workspace(),
            interrupt=self.runtime.interrupt,
        )
        try:
            result = child.run(
                prompt,
                tool_names=tools,
                max_steps=max_steps or 12,
                base_prompt=prompt_loader.get_prompt(prompt_name),
            )
            return str(result.answer or "")
        finally:
            child.close()

    def close(self) -> None:
        closer = getattr(self.registry, "close_builtin_tools", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001 - 清理后台进程失败不影响退出
                pass
        close = getattr(self.runtime, "close", None)
        if callable(close):
            close()

    def _ask_user(self, questions: list[dict[str, Any]]) -> Any:
        """AskUserQuestion 的桥接：未注入交互通道时返回 None（工具会提示改用文字提问）。"""
        handler = self._ask_user_handler
        if handler is None:
            return None
        return handler(questions)

    @property
    def mcp(self) -> Any:
        """Runtime 持有的 MCPManager（未配置 MCP 时为 None）。"""
        return getattr(self.runtime, "mcp", None)

    # close() 已在上面与内置工具后台进程清理一并实现

    def __enter__(self) -> "AgenticPipeline":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _register_default_tools(self) -> None:
        """演示用业务工具：订单查询与转工单，展示「注册 tools 即扩展能力」。"""
        orders = {
            "ORD1001": {"status": "已发货", "amount": 299, "eta": "2 天内送达"},
            "ORD1002": {"status": "待付款", "amount": 128, "eta": ""},
        }

        def query_order(order_id: str) -> dict[str, Any]:
            """根据订单号查询订单状态与物流信息。

            Args:
                order_id: 订单编号，例如 ORD1001。
            """
            return orders.get(order_id, {"error": f"未找到订单 {order_id}"})

        def create_ticket(
            question: str, user_id: str = "default", source: str = "tool_call"
        ) -> dict[str, Any]:
            tid = f"T{int(time.time() * 1000) % 100000000}"
            rep = get_reporter()
            self.store.add_handoff_ticket(
                tid,
                question,
                user_id=user_id,
                session_id=rep.session_id if rep else "",
                conversation_id=rep.conversation_id if rep else "",
                request_id=rep.request_id if rep else "",
                reason=source,
            )
            return {"ticket_id": tid, "status": "已创建人工工单", "question": question}

        self.registry.register(
            "query_order", "根据订单号查询订单状态与物流信息。", query_order,
            keywords=["订单", "物流", "发货", "快递"],
        )
        self.registry.register(
            "create_ticket", "为无法自动解决的问题创建人工客服工单。", create_ticket,
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "需要转人工的问题描述"},
                    "user_id": {"type": "string", "description": "用户标识，默认 default"},
                },
                "required": ["question"],
            },
            keywords=["工单", "人工", "投诉"],
        )

    def handle(
        self,
        query: str,
        *,
        conversation_id: str = "",
        session_id: str = "",
        request_id: str = "",
        user_id: str = "default",
        dept: str | None = None,
        use_cache: bool = True,
        remember: bool = True,
        reporter: EventReporter | None = None,
        progress: Any = None,
        run_id: str = "",
        on_token: Any = None,
    ) -> PipelineResponse:
        """处理一次用户请求。

        标识解析优先级：
        - session_id：一次 CLI/API 会话；未显式传入时继承 reporter 或按 conversation_id 生成。
        - conversation_id：业务层多轮上下文；未传入时默认等于 session_id（新会话天然隔离）。
        - request_id：本次请求唯一标识；未传入则每次 handle 生成新 ID。
        """
        t0 = time.perf_counter()
        request_id = request_id or (reporter.request_id if reporter else "") or new_request_id()
        session_id = (
            session_id or (reporter.session_id if reporter else "")
            or conversation_id or new_session_id()
        )
        conversation_id = conversation_id or session_id
        rep = reporter or get_reporter()
        if rep is None:
            rep = make_reporter(
                progress=progress, run_id=run_id, session_id=session_id,
                conversation_id=conversation_id, request_id=request_id, user_id=user_id,
                cfg=self.cfg,
            )
        elif reporter is not None:
            # 显式传入的 reporter 同步本次请求标识（评测等场景按样本复用 reporter 实例）
            rep.session_id = session_id
            rep.conversation_id = conversation_id
            rep.request_id = request_id
            rep.user_id = user_id
        token = set_reporter(rep)
        try:
            rep.emit(
                "query_received",
                message="正在理解问题…",
                query=query,
                session_id=session_id,
                conversation_id=conversation_id,
                request_id=request_id,
                user_id=user_id,
                dept=dept or "",
                use_cache=use_cache,
            )
            history = self.memory.short_term(conversation_id)
            profile = self.cfg.resolved_agent_profile()
            # 编码 Agent 的动作型请求不走语义缓存（避免跳过文件/命令执行或返回过期结果）
            cache_allowed = bool(use_cache) and profile != "coding"
            decision: RouteDecision = self.router.route(query, history, use_cache=cache_allowed)
            rep.emit(
                "route_decision",
                message="意图路由完成",
                intent=decision.intent,
                reason=decision.reason,
                rewritten_query=decision.rewritten_query,
                cache_hit=bool(decision.cache_hit),
            )

            run_interrupted = False
            assistant_meta: dict[str, Any] = {}
            # 闲聊 / 转人工 / 缓存：轻量应答，不调用复杂 Agent
            if decision.intent == "chitchat":
                answer = "您好，我是 Kat Agent，有什么可以帮您？"
            elif decision.intent == "handoff":
                allowed, reason = self.permissions.check(
                    "create_ticket", {"question": query, "user_id": user_id}
                )
                if allowed:
                    ticket = self.registry.call(
                        "create_ticket",
                        {"question": query, "user_id": user_id, "source": "intent_handoff"},
                    )
                    answer = f"已为您转接人工客服，工单号：{ticket.get('ticket_id')}，请稍候。"
                else:
                    answer = f"当前权限不允许转接人工客服：{reason}"
            elif decision.cache_hit is not None:
                answer = decision.cache_hit.answer
                rep.emit("cache_hit", message="命中语义缓存", level=decision.cache_hit.level,
                         answer=preview(answer))
            else:
                ctx = self.memory.build_context(
                    conversation_id,
                    user_id=user_id,
                    current_query=query,
                    include_memories=False,
                )
                rep.emit(
                    "memory_context",
                    message="加载分层记忆与上下文",
                    history_turns=len(ctx["history"]),
                    memories=0,
                    memory_mode="on_demand",
                    summary=preview(ctx["summary"]),
                )

                # 渐进式披露：长期记忆由模型调用 recall_memory 按需检索，
                # 同一 Run 内已计过引用的记忆不重复累加。
                cited_memory_ids: set[str] = set()

                def _recall_memory(q: str, top_k: int) -> list[dict[str, Any]]:
                    mems = self.memory.recall(
                        user_id,
                        query=q,
                        top_k=top_k or self.cfg.top_k_memories,
                        mark_cited=False,
                    )
                    fresh = [
                        m for m in mems
                        if str(m.get("memory_id") or "") not in cited_memory_ids
                    ]
                    if fresh:
                        self.memory.mark_cited(fresh)
                        cited_memory_ids.update(
                            str(m.get("memory_id") or "") for m in fresh
                        )
                    return mems

                # Harness 接收用户原始 query（附带完整历史消息），
                # 由模型在 ReAct 循环中自行消解指代；改写结果仅用于缓存查询/审计。
                run = self.runtime.run(
                    query,
                    history=ctx["history"],
                    memory_recall=_recall_memory,
                    reporter=rep,
                    on_token=on_token,
                    conversation_id=conversation_id,
                    base_prompt=prompt_loader.get_prompt(
                        self.cfg.profile_prompt_name(), summary=ctx["summary"]
                    ),
                )
                answer = run.answer
                run_interrupted = bool(getattr(run, "interrupted", False))
                assistant_meta = {"skills": run.selected_skills, "tools": run.selected_tools}
                if run_interrupted:
                    assistant_meta["interrupted"] = True
                called_tools = [
                    str(call.get("name") or "")
                    for trace in (getattr(run, "traces", None) or [])
                    for call in (getattr(trace, "tool_calls", None) or [])
                ]
                has_side_effect = any(
                    name and not is_read_only_tool(name) for name in called_tools
                )
                if (
                    cache_allowed and answer and not answer.startswith('{"error"')
                    and not run_interrupted and not has_side_effect
                ):
                    self.cache.put(decision.rewritten_query, answer)
                if remember and answer:
                    self.memory.remember(
                        f"用户咨询：{query[:80]}", user_id=user_id,
                        conversation_id=conversation_id, kind="episode", importance=0.3,
                    )

            cache_hit = decision.cache_hit.level if decision.cache_hit else ""
            latency_ms = (time.perf_counter() - t0) * 1000
            # 本轮问题已得到最终答案：同一事务写入完整一轮（user -> assistant）
            self.store.add_exchange(
                conversation_id, query, answer,
                session_id=session_id, request_id=request_id,
                intent=decision.intent, rewritten_query=decision.rewritten_query,
                cache_hit=cache_hit, latency_ms=latency_ms,
                assistant_meta=assistant_meta,
            )
            rep.emit(
                "answer_final",
                message="问答完成",
                intent=decision.intent,
                answer=preview(answer),
                cache_hit=cache_hit,
                interrupted=run_interrupted,
                latency_ms=round(latency_ms, 2),
            )
            return PipelineResponse(
                query=query,
                answer=answer,
                intent=decision.intent,
                route_reason=decision.reason,
                rewritten_query=decision.rewritten_query,
                cache_hit=cache_hit,
                latency_ms=latency_ms,
                meta={
                    "dept": dept, "user_id": user_id,
                    "conversation_id": conversation_id, "session_id": session_id,
                    "request_id": request_id, "interrupted": run_interrupted,
                },
                run_id=rep.run_id,
                session_id=session_id,
                conversation_id=conversation_id,
                request_id=request_id,
            )
        finally:
            reset_reporter(token)
