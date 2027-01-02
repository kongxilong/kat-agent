# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat Agentic RAG 平台命令行入口。

直接运行 ``python -m src.agentic.cli`` 进入交互式多轮会话；
也可使用子命令（``python -m src.agentic.cli <command>``）做脚本化调用。
交互终端内所有子命令均可用 ``/<command> [参数]`` 形式调用。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

warnings.filterwarnings("ignore", message=r"invalid escape sequence", category=SyntaxWarning)

from .config import AgenticConfig
from .harness import Spinner, ToolRegistry, load_skills
from .knowledge import KnowledgeIngestor
from .mcp.manager import MCPManager
from .memory import MemoryManager
from .db_log import configure_db_query_log
from .io_log import DB_FILE_NAME, IO_FILE_NAME, load_io_records
from .models import active_model_name, build_llm_config, find_model_option, load_model_options
from .paths import resolve_kat_path
from .observability import (
    EventReporter,
    configure_logging,
    get_event_logger,
    new_request_id,
    new_session_id,
    set_session_context,
    set_session_logger,
)
from .permissions import ApprovalResult
from .pipeline import AgenticPipeline
from .sessions import SessionInfo, discover_sessions, find_session, recent_session_groups
from .storage import (
    LocalStore,
    TABLE_DOCS,
    format_init_summary,
    init_databases,
)
from .tracing import LocalTraceStore, format_tree, serve_local_ui
from .usage import load_all_usage, load_session_usage, summarize_usage, usage_path


class _Ansi:
    RESET = "\033[0m"
    DIM = "\033[2m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"


def _color(text: str, code: str) -> str:
    """对齐 cli/cli.py 的着色策略，支持 CLI_COLOR / NO_COLOR。"""
    mode = (os.environ.get("CLI_COLOR") or "auto").strip().lower()
    if mode in ("never", "no", "false", "0", "off"):
        return text
    if mode not in ("always", "yes", "true", "1", "on", "force"):
        if "NO_COLOR" in os.environ or not sys.stdout.isatty():
            return text
    return f"{code}{text}{_Ansi.RESET}"


def _write_stream(delta: str) -> None:
    """把流式 token 增量立即写到标准输出（不换行，逐段 flush）。"""
    if not delta:
        return
    sys.stdout.write(delta)
    sys.stdout.flush()


def _add_db_arg(parser: argparse.ArgumentParser) -> None:
    """子命令也接受全局开关（置于子命令前后均可），且不覆盖已解析的全局值。"""
    parser.add_argument("--db", default=argparse.SUPPRESS, help="SQLite 数据库路径（覆盖配置）")
    parser.add_argument("--log-level", default=argparse.SUPPRESS, help="运行日志级别")
    parser.add_argument("--log-dir", default=argparse.SUPPRESS, help="运行日志目录")
    parser.add_argument("--permission-mode", default=argparse.SUPPRESS,
                        help="权限模式（default/auto/accept_edits/plan/ask/deny）")
    parser.add_argument("--workspace", default=argparse.SUPPRESS,
                        help="文件/命令工具的工作目录（覆盖 AGENTIC.workspace）")
    parser.add_argument("--agent-profile", choices=["auto", "coding", "assistant", "customer_service"],
                        default=argparse.SUPPRESS,
                        help="Agent 角色：auto/coding/assistant/customer_service")
    parser.add_argument("--sandbox", choices=["off", "workspace", "strict"],
                        default=argparse.SUPPRESS,
                        help="Bash 操作系统级沙箱模式：off/workspace/strict")
    parser.add_argument("--resume", default=argparse.SUPPRESS,
                        help="启动交互终端时直接续接指定 session（按综合会话目录解析）")
    parser.add_argument("--no-session-select", action="store_true", default=argparse.SUPPRESS,
                        help="启动交互终端时不询问，直接创建新 session")
    parser.add_argument("--langsmith-mode", choices=["local", "self_hosted", "off"],
                        default=argparse.SUPPRESS,
                        help="本地 LangSmith 追踪模式（local/self_hosted/off）")
    for flag in ("--log-json", "--log-console", "--no-log", "--no-spinner",
                 "--no-stream", "--no-log-per-session"):
        parser.add_argument(flag, action="store_true", default=argparse.SUPPRESS)


def _add_session_arg(parser: argparse.ArgumentParser, name: str, help_text: str) -> None:
    # 子命令不覆盖根解析器的同名全局参数
    parser.add_argument(name, default=argparse.SUPPRESS, help=help_text)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kat Agentic RAG 智能客服平台")
    p.add_argument("--db", default=None, help="SQLite 数据库路径（覆盖配置）")
    p.add_argument("--session-id", default=None, help="交互会话 ID（不填启动时从已有会话中选择或新建）")
    p.add_argument("--resume", default=None, help="启动交互终端时直接续接指定 session（按综合会话目录解析）")
    p.add_argument("--no-session-select", action="store_true",
                   help="启动交互终端时不询问，直接创建新 session")
    p.add_argument("--conversation-id", default=None, help="业务会话 ID（不填等于 session-id）")
    p.add_argument("--user-id", default="default", help="交互用户 ID")
    p.add_argument("--log-level", default=None, help="运行日志级别（DEBUG/INFO/WARNING/ERROR）")
    p.add_argument("--log-dir", default=None, help="运行日志目录（默认 ~/.kat/logs）")
    p.add_argument("--log-json", action="store_true", help="文本日志使用 JSON 格式")
    p.add_argument("--log-console", action="store_true", help="同时在控制台输出运行日志")
    p.add_argument("--no-log", action="store_true", help="关闭运行日志落盘")
    p.add_argument("--no-log-per-session", action="store_true",
                   help="关闭按 session 分文件夹存储日志（默认每个 session 一个目录）")
    p.add_argument("--no-spinner", action="store_true", help="关闭终端转圈动画")
    p.add_argument("--no-stream", action="store_true",
                   help="关闭 LLM token 级流式输出（等待完整响应后一次性打印）")
    p.add_argument("--permission-mode", default=None,
                   help="工具权限模式（default/auto/accept_edits/plan/ask/deny，可在终端用 /permissions 切换）")
    p.add_argument("--workspace", default=None,
                   help="文件/命令工具的工作目录（默认使用 AGENTIC.workspace 或进程当前目录，可在终端用 /workspace 切换）")
    p.add_argument("--agent-profile", choices=["auto", "coding", "assistant", "customer_service"],
                   default=None,
                   help="Agent 角色：auto（默认：启用内置工具时用 coding）/ coding / assistant / customer_service")
    p.add_argument("--sandbox", choices=["off", "workspace", "strict"], default=None,
                   help="Bash 操作系统级沙箱模式：off（默认）/ workspace（仅可写工作目录与临时目录）/ strict（再禁网）")
    p.add_argument("--langsmith-mode", choices=["local", "self_hosted", "off"], default=None,
                   help="本地 LangSmith 追踪模式（默认 local，数据不出本机）")
    # 不带子命令时直接进入交互式多轮会话（类似 cli/cli.py）
    sub = p.add_subparsers(dest="command", required=False)

    s = sub.add_parser("ingest", help="离线知识入库（目录/文件/jsonl）")
    _add_db_arg(s)
    s.add_argument("path")
    s.add_argument("--mode", choices=["incremental", "full"], default="incremental")
    s.add_argument("--dept", default=None, help="按部门权限过滤入库")
    s.add_argument("--hyde", action="store_true", help="启用 HyDE 增强")

    s = sub.add_parser("chat", help="单轮问答（带意图路由/缓存/记忆）")
    _add_db_arg(s)
    s.add_argument("query")
    _add_session_arg(s, "--session-id", "会话 ID（不填自动生成）")
    _add_session_arg(s, "--conversation-id", "业务会话 ID（不填则等于 session-id）")
    _add_session_arg(s, "--user-id", "用户 ID")
    s.add_argument("--request-id", default=None, help="本次请求 ID（不填自动生成）")
    s.add_argument("--dept", default=None)
    s.add_argument("--no-cache", action="store_true")

    s = sub.add_parser("repl", help="显式进入多轮交互式对话（与无子命令等价）")
    _add_db_arg(s)
    _add_session_arg(s, "--session-id", "会话 ID（不填启动时自动生成）")
    _add_session_arg(s, "--conversation-id", "业务会话 ID（不填则等于 session-id）")
    _add_session_arg(s, "--user-id", "用户 ID")

    s = sub.add_parser("maintain", help="离线记忆整理与过期缓存清理")
    _add_db_arg(s)
    s.add_argument("--min-retrievability", type=float, default=0.1)

    s = sub.add_parser("skills", help="列出已加载的 skills")
    _add_db_arg(s)
    s = sub.add_parser("tables", help="列出所有数据表及用途说明")
    _add_db_arg(s)
    s = sub.add_parser("stats", help="查看库统计")
    _add_db_arg(s)

    s = sub.add_parser("demo", help="运行内置端到端演示（入库+问答+路由+记忆）")
    _add_db_arg(s)
    _add_session_arg(s, "--session-id", "演示会话 ID（不填自动生成）")

    s = sub.add_parser("search", help="直接检索知识库（混合/文本/语义 + 模型精排）")
    _add_db_arg(s)
    s.add_argument("query")
    s.add_argument("--mode", choices=["hybrid", "fts", "vector"], default="hybrid")
    s.add_argument("--top-k", type=int, default=5)
    s.add_argument("--dept", default=None)
    s.add_argument("--no-rerank", action="store_true", help="关闭模型精排")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("benchmark", help="运行 BEIR 自动化基准测试")
    _add_db_arg(s)
    s.add_argument("--dataset", default="scifact")
    s.add_argument("--max-corpus", type=int, default=None)
    s.add_argument("--max-queries", type=int, default=None)
    s.add_argument("--modes", default="fts,vector,hybrid")
    s.add_argument("--skip-ingest", action="store_true")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("evaluate", help="RAG 评测（MRR/Recall@K 过程指标 + RAGAS 结果指标）")
    _add_db_arg(s)
    s.add_argument("dataset", help="评测集 JSONL 路径")
    s.add_argument("--mode", choices=["pipeline", "retrieval"], default="pipeline")
    s.add_argument("--ks", default="1,5,10", help="K 列表（逗号分隔）")
    s.add_argument("--quality", choices=["auto", "ragas", "offline", "none"], default="auto")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--no-cache", action="store_true", help="pipeline 模式关闭语义缓存")
    s.add_argument("--save", default=None, help="保存评测报告 JSON 到指定路径")
    _add_session_arg(s, "--session-id", "评测会话 ID（不填自动生成）")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("model", help="列出当前配置的可选模型（交互终端可用 /model <名称> 切换）")
    _add_db_arg(s)
    s.add_argument("name", nargs="?", default=None, help="按槽位名或模型名查看指定模型")
    s.add_argument("--conf", default=None, help="指定配置文件路径（默认 ~/.kat/conf.yaml）")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("stat", help="查看当前 session 的模型与 token 消耗统计")
    _add_db_arg(s)
    _add_session_arg(s, "--session-id", "按会话 ID 统计（默认当前会话）")
    s.add_argument("--all", action="store_true", help="汇总所有 session 的 token 消耗")
    s.add_argument("--recent", type=int, default=0, help="同时显示最近 N 次模型调用明细")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("sessions", help="综合当前会话、SQLite 记忆与日志目录列出会话")
    _add_db_arg(s)
    _add_session_arg(s, "--session-id", "当前会话 ID（不填则只列记忆与日志中的会话）")
    _add_session_arg(s, "--conversation-id", "当前业务会话 ID")
    s.add_argument("--user-id", default=None, help="按用户过滤 SQLite 记忆会话")
    s.add_argument("--source", choices=["all", "current", "memory", "log"], default="all",
                   help="会话来源过滤（默认 all）")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("logs", help="查看 Agent 结构化运行日志")
    _add_db_arg(s)
    s.add_argument("--limit", type=int, default=30)
    s.add_argument("--name", default=None, help="按事件名过滤（如 llm_start / tool_call_start）")
    s.add_argument("--run-id", default=None)
    _add_session_arg(s, "--session-id", "按会话 ID 过滤（默认当前会话）")
    _add_session_arg(s, "--conversation-id", "按业务会话 ID 过滤")
    s.add_argument("--request-id", default=None, help="按请求 ID 过滤")
    s.add_argument("--all", action="store_true", help="跨所有会话文件夹汇总日志")
    s.add_argument("--io", action="store_true", help="查看完整 LLM / 工具入参与响应（agent_io.jsonl，不截断）")
    s.add_argument("--kind", default=None, help="配合 --io 按类型过滤（agent_input/llm_input/llm_output/tool_before/tool_after/...）")
    s.add_argument("--db-log", action="store_true", help="查看 SQLite 查询日志（agent_db.jsonl，含查询前参数与查询后返回结果）")
    s.add_argument("--sql", default=None, help="配合 --db-log 按 SQL / 参数关键词过滤")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("traces", help="查看本地 LangSmith 兼容 Run 追踪（--serve 启动本地 Web UI）")
    _add_db_arg(s)
    s.add_argument("--serve", action="store_true", help="启动本地 Web UI（默认 127.0.0.1:1985）")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=1985)
    s.add_argument("--run-id", default=None, help="查看指定 Run 的完整调用树")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--session-id", default=None)
    s.add_argument("--request-id", default=None)
    s.add_argument("--prune-days", type=int, default=None, help="清理 N 天前的本地 Run")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("mcp", help="查看/连接 MCP Server 配置与工具（--connect 实际握手并列出工具）")
    _add_db_arg(s)
    s.add_argument("--conf", default=None, help="指定配置文件路径（默认 ~/.kat/conf.yaml）")
    s.add_argument("--connect", action="store_true", help="实际连接各 MCP Server 并列出已注册的远端工具")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("init-db", help="初始化 SQLite 数据库（主库 + 追踪库，幂等；--reset 清空重建）")
    _add_db_arg(s)
    s.add_argument("--conf", default=None, help="指定配置文件路径（默认 ~/.kat/conf.yaml）")
    s.add_argument("--dim", type=int, default=None, help="向量维度（默认读取配置 embed_dim）")
    s.add_argument("--trace-db", default=None, help="覆盖 LangSmith 追踪库路径")
    s.add_argument("--no-trace", action="store_true", help="不创建/升级追踪库")
    s.add_argument("--retrieval-db", default=None, help="额外创建独立检索库（HybridStore 单库模式）")
    s.add_argument("--reset", action="store_true", help="删除已有库文件（含 -wal/-shm）后重建，会清空数据")
    s.add_argument("--json", action="store_true")

    return p


def _cfg(args: argparse.Namespace) -> AgenticConfig:
    # 交互终端内的 /cmd 复用启动时已装配的配置，避免重复装配与副作用
    bound = getattr(args, "_cfg_obj", None)
    if bound is not None:
        configure_db_query_log(
            enabled=bound.db_query_log_enabled,
            max_rows=bound.db_query_log_max_rows,
            max_chars=bound.db_query_log_max_chars,
            include_ddl=bound.db_query_log_include_ddl,
        )
        return copy.copy(bound)
    conf_path = getattr(args, "conf", None)
    cfg = AgenticConfig.load(conf_path) if conf_path else AgenticConfig.load()
    if getattr(args, "db", None):
        cfg.db_path = args.db
    if getattr(args, "log_level", None):
        cfg.log_level = args.log_level
    if getattr(args, "log_dir", None):
        cfg.log_dir = args.log_dir
    if getattr(args, "log_json", False):
        cfg.log_json = True
    if getattr(args, "log_console", False):
        cfg.log_console = True
    if getattr(args, "no_log", False):
        cfg.log_enabled = False
    if getattr(args, "no_log_per_session", False):
        cfg.log_per_session = False
    if getattr(args, "no_spinner", False):
        cfg.spinner = False
    if getattr(args, "no_stream", False):
        cfg.stream = False
    if getattr(args, "permission_mode", None):
        try:
            cfg.permissions.set_mode(args.permission_mode)
        except ValueError as exc:
            print(_color(f"[权限模式] {exc}", _Ansi.YELLOW))
    if getattr(args, "workspace", None):
        ws = Path(args.workspace).expanduser().resolve()
        if not ws.is_dir():
            print(_color(f"[workspace] 目录不存在: {ws}", _Ansi.YELLOW))
        else:
            cfg.workspace = str(ws)
    if getattr(args, "agent_profile", None):
        cfg.agent_profile = args.agent_profile
    if getattr(args, "sandbox", None):
        cfg.sandbox_mode = args.sandbox
    if getattr(args, "langsmith_mode", None):
        cfg.langsmith.mode = args.langsmith_mode
        cfg.langsmith.enabled = args.langsmith_mode != "off"
    configure_logging(
        cfg,
        enabled=cfg.log_enabled,
        log_level=cfg.log_level,
        json_format=cfg.log_json,
        console=cfg.log_console,
    )
    configure_db_query_log(
        enabled=cfg.db_query_log_enabled,
        max_rows=cfg.db_query_log_max_rows,
        max_chars=cfg.db_query_log_max_chars,
        include_ddl=cfg.db_query_log_include_ddl,
    )
    return cfg


def _spinner(cfg: AgenticConfig, message: str = "正在处理…") -> Spinner:
    """按配置创建终端 Spinner（非 TTY 自动静默）。"""
    return Spinner(enabled=cfg.spinner)


def cmd_ingest(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    with _spinner(cfg, "知识切片入库中…"), LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        ing = KnowledgeIngestor(cfg, store)
        path = Path(args.path)
        if path.suffix == ".jsonl":
            report = ing.ingest_jsonl(path, mode=args.mode, dept=args.dept, hyde=args.hyde)
        else:
            report = ing.ingest_dir(path, mode=args.mode, dept=args.dept, hyde=args.hyde)
        print(json.dumps(report.__dict__, ensure_ascii=False, indent=2))


def cmd_chat(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    pipe = AgenticPipeline(cfg)
    sid = args.session_id or new_session_id()
    rid = args.request_id or new_request_id()
    conv = args.conversation_id or sid
    try:
        set_session_logger(sid, cfg=cfg)
        set_session_context(sid)
        streamed = {"started": False}
        with _spinner(cfg, "正在理解问题…") as sp:
            def on_token(delta: str) -> None:
                if not delta:
                    return
                if not streamed["started"]:
                    streamed["started"] = True
                if sp.is_running():
                    sp.stop()
                _write_stream(delta)

            kwargs: dict[str, Any] = dict(
                conversation_id=conv, session_id=sid, request_id=rid,
                user_id=args.user_id, dept=args.dept,
                use_cache=not args.no_cache, progress=sp.on_event,
            )
            if cfg.stream:
                kwargs["on_token"] = on_token
            resp = pipe.handle(args.query, **kwargs)
        if streamed["started"]:
            _write_stream("\n")
        print(f"[{resp.intent} | {resp.route_reason} | cache={resp.cache_hit or '-'} | "
              f"session={sid} | request={rid} | {resp.latency_ms:.0f}ms]")
        if not streamed["started"]:
            print(resp.answer)
        if resp.rewritten_query != resp.query:
            print(f"(rewritten: {resp.rewritten_query})")
    finally:
        pipe.close()


def cmd_repl(args: argparse.Namespace) -> None:
    """兼容旧入口；与不带子命令启动的交互终端完全一致。"""
    _interactive_loop(args)


def cmd_maintain(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    with _spinner(cfg, "离线记忆整理中…"), LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        result = MemoryManager(cfg, store).maintain(min_retrievability=args.min_retrievability)
        print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_skills(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    for s in load_skills(cfg.skills_dir):
        print(f"- {s.name}: {s.description} | tools={s.tools} | keywords={s.keywords}")


def cmd_tables(args: argparse.Namespace) -> None:
    for name, doc in TABLE_DOCS.items():
        print(f"\n[{name}] {doc['role']}")
        print(f"  字段: {doc['columns']}")
        print(f"  用途: {doc['usage']}")


def cmd_stats(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        print(json.dumps(store.stats(), ensure_ascii=False, indent=2))


def _mcp_config_summary(cfg: AgenticConfig) -> dict[str, Any]:
    """未实际连接时的 MCP 配置摘要（用于 /mcp 与 mcp 子命令展示）。"""
    return {
        "enabled": cfg.mcp.enabled,
        "fail_fast": cfg.mcp.fail_fast,
        "servers": [
            {
                "name": s.name,
                "enabled": s.enabled,
                "status": "configured" if s.enabled else "disabled",
                "transport": s.transport,
                "endpoint": s.endpoint,
                "timeout": s.timeout,
                "tool_allowlist": s.tool_allowlist,
                "tool_denylist": s.tool_denylist,
                "tools": [],
                "error": "",
            }
            for s in cfg.mcp.servers
        ],
        "tools": [],
    }


def _print_mcp_summary(cfg: AgenticConfig, summary: dict[str, Any],
                       say: Callable[[Any], None] = print) -> None:
    servers = summary.get("servers") or []
    say(f"[mcp] enabled={summary.get('enabled', cfg.mcp.enabled)} | "
        f"servers={len(servers)} | tools={len(summary.get('tools') or [])}")
    if not servers:
        say("  未配置 MCP Server：在 conf.yaml 的 AGENTIC.mcp.servers 中添加，"
            "或设置环境变量 KAT_AGENTIC_MCP_SERVERS")
        return
    for s in servers:
        status = s.get("status") or ("enabled" if s.get("enabled", True) else "disabled")
        detail = f"  - {s.get('name')} [{status}] {s.get('transport')} {s.get('endpoint') or ''}".rstrip()
        tools = s.get("tools") or []
        if tools:
            detail += f" | tools={', '.join(tools)}"
        policy = []
        if s.get("tool_allowlist"):
            policy.append(f"allow={s['tool_allowlist']}")
        if s.get("tool_denylist"):
            policy.append(f"deny={s['tool_denylist']}")
        if policy:
            detail += f" | {', '.join(policy)}"
        say(detail)
        if s.get("error"):
            say(f"      error: {s['error']}")


def cmd_mcp(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    if getattr(args, "connect", False) and cfg.mcp.servers:
        registry = ToolRegistry(cfg)
        manager = MCPManager(cfg.mcp, registry)
        try:
            manager.connect_all()
            summary = manager.summary()
        finally:
            manager.close()
    else:
        summary = _mcp_config_summary(cfg)
    if getattr(args, "json", False):
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return
    _print_mcp_summary(cfg, summary)


def cmd_init_db(args: argparse.Namespace) -> None:
    """显式初始化/升级 SQLite 库（幂等）；交互终端内禁止 --reset。"""
    cfg = _cfg(args)
    if getattr(args, "reset", False) and getattr(args, "_cfg_obj", None) is not None:
        print(_color(
            "[init-db] 交互终端内不支持 --reset（避免误删数据），请在命令行执行: "
            ".venv/bin/python -m src.agentic.cli init-db --reset",
            _Ansi.YELLOW,
        ))
        return
    result = init_databases(
        cfg,
        dim=getattr(args, "dim", None),
        trace_db_path=getattr(args, "trace_db", None),
        with_trace=not getattr(args, "no_trace", False),
        retrieval_db_path=getattr(args, "retrieval_db", None),
        reset=bool(getattr(args, "reset", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    for line in format_init_summary(result):
        print(line)


def cmd_demo(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = _cfg(args)
    if not getattr(args, "db", None):
        cfg.db_path = resolve_kat_path(None, "db/agentic_demo.sqlite")
    cfg.skills_dir = str(root / "example" / "agentic" / "skills")
    kb = root / "example" / "agentic" / "knowledge"
    pipe = AgenticPipeline(cfg)
    with _spinner(cfg, "演示知识入库中…"):
        rep = pipe.ingestor.ingest_dir(kb, mode="full")
    sid = args.session_id or new_session_id()
    set_session_logger(sid, cfg=cfg)
    set_session_context(sid)
    print(f"[demo] 入库 {rep.added} 篇文档 / {rep.chunks} 个切片 | session_id={sid}")
    for q in [
        "你好",
        "年假怎么申请？",
        "那要提前几天提交？",
        "年假怎么申请？",
        "我要转人工投诉",
        "订单 ORD1001 发货了吗？",
    ]:
        rid = new_request_id()
        with _spinner(cfg, "正在理解问题…") as sp:
            r = pipe.handle(
                q, conversation_id="demo_conv", session_id=sid, request_id=rid,
                user_id="demo_user", progress=sp.on_event,
            )
        print(f"\nQ: {q}  (request_id={rid})")
        print(f"  intent={r.intent} reason={r.route_reason} cache={r.cache_hit or '-'} rewritten={r.rewritten_query}")
        print(f"  A: {r.answer[:220].replace(chr(10), ' ')}")
    print("\n[demo] 库统计:", json.dumps(pipe.store.stats(), ensure_ascii=False))


def cmd_search(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    with _spinner(cfg, "检索知识库中…"), LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        if args.no_rerank:
            cfg.rerank_enabled = False
        from .knowledge import HybridRetriever

        hits = HybridRetriever(cfg, store).search(args.query, top_k=args.top_k, dept=args.dept)
        if args.json:
            print(json.dumps([h.__dict__ for h in hits], ensure_ascii=False, indent=2))
            return
        print(f"query: {args.query} | mode={args.mode} | rerank={cfg.rerank_enabled}")
        for i, h in enumerate(hits, 1):
            print(
                f"\n[{i}] score={h.score:.5f} doc={h.doc_id} "
                f"fts_rank={h.fts_rank} vec_rank={h.vec_rank} expanded={h.expanded}"
            )
            print("    " + h.text.replace("\n", " ")[:240])


def cmd_benchmark(args: argparse.Namespace) -> None:
    from .retrieval.benchmark import load_beir, evaluate_mode, run_beir_benchmark
    from .retrieval.store import HybridStore

    cfg = _cfg(args)
    db = args.db or str(Path("data") / f"beir_{args.dataset}.sqlite")
    ds = load_beir(args.dataset, max_corpus=args.max_corpus, max_queries=args.max_queries)
    print(
        f"[benchmark] dataset={ds.name} docs={len(ds.corpus)} "
        f"queries={len(ds.queries)} qrels={len(ds.qrels)}"
    )
    with _spinner(cfg, "BEIR 基准评测中…"), HybridStore(db) as store:
        if args.skip_ingest:
            print(f"[benchmark] 复用已有库：{store.stats()['chunks']} 个切片")
            queries = (
                dict(list(ds.queries.items())[: args.max_queries])
                if args.max_queries
                else ds.queries
            )
            results = {
                mode: evaluate_mode(store, queries, ds.qrels, mode=mode)
                for mode in args.modes.split(",")
            }
        else:
            store.clear()
            results = run_beir_benchmark(
                store, ds, modes=tuple(args.modes.split(",")),
                max_queries=args.max_queries,
            )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print("\n[benchmark] 结果汇总")
        for mode, r in results.items():
            print(
                f"  {mode:6s} nDCG@10={r['ndcg@10']:.4f} "
                f"Recall@10={r['recall@10']:.4f} Recall@100={r['recall@100']:.4f} "
                f"MRR@10={r['mrr@10']:.4f} avg_latency={r['avg_latency_ms']:.2f}ms"
            )


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluation import (
        EvalSample,
        evaluate_pipeline,
        evaluate_retriever,
        evaluate_samples,
        load_eval_jsonl,
    )

    cfg = _cfg(args)
    samples = load_eval_jsonl(args.dataset, limit=args.limit)
    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    sid = args.session_id or new_session_id()
    with _spinner(cfg, "RAG 评测中…") as sp:
        parent = EventReporter(
            session_id=sid,
            conversation_id=f"eval_{sid}",
            request_id=new_request_id(),
            progress=sp.on_event,
        )
        if args.mode == "pipeline":
            pipe = AgenticPipeline(cfg)
            report = evaluate_pipeline(
                pipe, samples, ks=ks, quality_backend=args.quality,
                use_cache=not args.no_cache, progress=sp.on_event, parent=parent,
            )
        else:
            from .knowledge import HybridRetriever

            with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
                report = evaluate_retriever(
                    HybridRetriever(cfg, store), samples, ks=ks,
                    quality_backend="none", progress=sp.on_event, parent=parent,
                )
            if args.quality != "none":
                enriched = [EvalSample(**s) for s in report.samples]
                report.quality = evaluate_samples(
                    enriched, ks=ks, quality_backend=args.quality, cfg=cfg
                ).quality
                report.quality_backend = report.quality.get("backend", "none")
                report.notice = report.quality.get("notice", "")

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return
    print(f"[evaluate] mode={report.mode} samples={len(samples)} "
          f"quality_backend={report.quality_backend} session_id={sid}")
    metrics = report.process.get("metrics", {})
    print("  过程指标: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    qm = report.quality.get("metrics", {})
    print("  结果指标: " + (" ".join(f"{k}={v:.4f}" for k, v in qm.items()) if qm else "（未启用）"))
    if report.runtime_stats:
        print("  运行统计: " + " ".join(f"{k}={v}" for k, v in report.runtime_stats.items() if v is not None))
    if report.notice:
        print(f"  提示: {report.notice}")


def _filter_sessions(
    entries: list[SessionInfo], source: str = "all"
) -> list[SessionInfo]:
    if source == "all":
        return list(entries)
    return [e for e in entries if source in e.sources]


def cmd_sessions(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    entries = discover_sessions(
        cfg,
        current_session_id=getattr(args, "session_id", None) or "",
        current_conversation_id=getattr(args, "conversation_id", None) or "",
        user_id=getattr(args, "user_id", None),
    )
    entries = _filter_sessions(entries, getattr(args, "source", "all"))
    if args.json:
        print(json.dumps([e.as_dict() for e in entries], ensure_ascii=False, indent=2))
        return
    print(f"[sessions] 当前会话 + SQLite 记忆 + 日志目录 | db={cfg.db_path} | "
          f"log_dir={get_event_logger().base_log_dir}")
    for i, e in enumerate(entries, 1):
        mark = " *" if e.is_current else ""
        detail = f"来源:{e.source_text} | turns={e.turn_count} | memories={e.memory_count}"
        if e.title:
            detail += f" | title={e.title}"
        if e.updated_at:
            detail += f" | updated={e.updated_at}"
        suffix = f"  ({detail})"
        if e.log_dir:
            suffix += f"  {e.log_dir}"
        print(f"  {i:2d}. {e.session_id}{mark}{suffix}")


def _show_models(
    cfg: AgenticConfig,
    say: Callable[[Any], None],
    *,
    conf_path: str | None = None,
    name: str | None = None,
    json_out: bool = False,
) -> None:
    options = load_model_options(cfg, conf_path)
    if name:
        opt = find_model_option(options, name)
        if opt is None:
            say(_color(f"[model] 未找到模型: {name}（输入 /model 查看可选模型）", _Ansi.YELLOW))
            return
        if json_out:
            say(json.dumps(opt.as_dict(), ensure_ascii=False, indent=2))
            return
        say(_color(f"[model] {opt.slot} -> {opt.model}", _Ansi.CYAN))
        say(f"  base_url={opt.base_url or '-'} | token_limit={opt.token_limit} | "
            f"api_key={'已配置' if opt.api_key_set else '未配置'} | "
            f"enabled={opt.enabled} | role={opt.role}")
        if opt.note:
            say(f"  说明: {opt.note}")
        return
    if json_out:
        say(json.dumps(
            {"active": active_model_name(cfg), "options": [o.as_dict() for o in options]},
            ensure_ascii=False, indent=2,
        ))
        return
    active = active_model_name(cfg)
    say(_color(f"[model] 当前生效模型: {active} | "
               f"{'真实 API' if cfg.llm.enabled else '离线 MockChatModel（AGENTIC.LLM 未配置）'}",
               _Ansi.CYAN))
    say(_color("当前配置的可选模型（来自 conf.yaml / AGENTIC.LLM / KAT_AGENTIC_*）:", _Ansi.DIM))
    for o in options:
        mark = "*" if o.role == "active" else ("~" if o.role == "fallback" else " ")
        note = f" | {o.note}" if o.note else ""
        say(_color(
            f" {mark} {o.slot:26s} {o.model:28s} {(o.base_url or '-'):36s} "
            f"token_limit={o.token_limit} api_key={'已配置' if o.api_key_set else '未配置'}{note}",
            _Ansi.DIM,
        ))
    say(_color("用法: /model <槽位名或模型名> 切换当前会话模型；/model mock 切回离线模型", _Ansi.DIM))


def cmd_model(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    _show_models(cfg, print, conf_path=args.conf, name=args.name, json_out=args.json)


def _show_stat(
    cfg: AgenticConfig,
    session_id: str,
    conversation_id: str,
    say: Callable[[Any], None],
    *,
    all_sessions: bool = False,
    recent: int = 0,
    json_out: bool = False,
) -> None:
    records = load_all_usage(cfg=cfg) if all_sessions else load_session_usage(session_id, cfg=cfg)
    summary = summarize_usage(records)
    recent_records = records[-max(0, recent):] if recent > 0 else []
    if json_out:
        say(json.dumps({
            "scope": "all" if all_sessions else "session",
            "session_id": session_id,
            "conversation_id": conversation_id,
            "active_model": active_model_name(cfg),
            "usage_file": None if all_sessions else str(usage_path(session_id, cfg=cfg)),
            "summary": summary,
            "recent": recent_records,
        }, ensure_ascii=False, indent=2))
        return
    say(_color(f"[stat] 范围: {'全部 session' if all_sessions else '当前 session'} | "
               f"session_id={session_id} | conversation_id={conversation_id}", _Ansi.CYAN))
    say(f"当前模型: {active_model_name(cfg)} "
        f"({'真实 API' if cfg.llm.enabled else '离线 MockChatModel'})")
    say(f"模型调用: {summary['calls']} 次（API 精确 {summary['api_calls']} / "
        f"估算 {summary['estimated_calls']}）")
    say(f"Token 合计: input={summary['input_tokens']} output={summary['output_tokens']} "
        f"total={summary['total_tokens']} | cache_read={summary['cache_read_tokens']} "
        f"cache_creation={summary['cache_creation_tokens']}")
    if summary["models"]:
        say(_color("分模型统计:", _Ansi.DIM))
        for model, m in summary["models"].items():
            say(_color(
                f"  {model:28s} calls={m['calls']:3d} input={m['input_tokens']:6d} "
                f"output={m['output_tokens']:6d} total={m['total_tokens']:6d}", _Ansi.DIM
            ))
    else:
        say(_color("暂无模型调用记录（每次模型调用自动记录到 usage.jsonl）", _Ansi.DIM))
    if recent_records:
        say(_color(f"最近 {len(recent_records)} 次调用:", _Ansi.DIM))
        for r in recent_records:
            say(_color(
                f"  {r.get('time', '')} | session={r.get('session_id', '-')} | "
                f"request={r.get('request_id', '-')} | {r.get('model', '-')} | "
                f"in={r.get('input_tokens', 0)} out={r.get('output_tokens', 0)} "
                f"total={r.get('total_tokens', 0)} | {r.get('source', '-')}", _Ansi.DIM
            ))
    if not all_sessions:
        say(_color(f"记录文件: {usage_path(session_id, cfg=cfg)} | "
                   "用法: /stat [--all] [--recent N] [--json]", _Ansi.DIM))


def cmd_stat(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    sid = getattr(args, "session_id", None) or new_session_id()
    _show_stat(
        cfg, sid, getattr(args, "conversation_id", None) or sid, print,
        all_sessions=getattr(args, "all", False),
        recent=getattr(args, "recent", 0), json_out=args.json,
    )


def cmd_logs(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    db_log = getattr(args, "db_log", False)
    if getattr(args, "io", False) or db_log:
        records = load_io_records(
            limit=args.limit,
            kind=getattr(args, "kind", None) or args.name,
            session_id=getattr(args, "session_id", None),
            request_id=args.request_id,
            all_sessions=getattr(args, "all", False),
            cfg=cfg,
            file_name=DB_FILE_NAME if db_log else IO_FILE_NAME,
        )
        if db_log and getattr(args, "sql", None):
            needle = str(args.sql).lower()
            records = [
                r for r in records
                if needle in str(r.get("sql", "")).lower()
                or needle in str(r.get("params", "")).lower()
            ]
        if args.json:
            print(json.dumps(records, ensure_ascii=False, indent=2, default=str))
            return
        meta_keys = ("session_id", "request_id", "run_id", "step", "query_id", "db") if db_log else (
            "session_id", "request_id", "run_id", "step"
        )
        for r in records:
            meta = " ".join(
                f"{k}={r.get(k)}" for k in meta_keys
                if r.get(k) not in ("", None)
            )
            body = json.dumps(
                {k: v for k, v in r.items() if k not in (
                    "ts", "time", "kind", "session_id", "conversation_id",
                    "request_id", "run_id", "step", "phase", "io_file", "seq",
                    *(("query_id", "db") if db_log else ()),
                )},
                ensure_ascii=False, default=str,
            )
            print(f"{r.get('time', '')} [seq={r.get('seq')} {meta}] {r.get('kind', '')} | {body}")
        return
    el = get_event_logger()
    events = el.read_events(
        limit=args.limit, name=args.name, run_id=args.run_id,
        session_id=getattr(args, "session_id", None),
        conversation_id=getattr(args, "conversation_id", None),
        request_id=args.request_id,
        all_sessions=getattr(args, "all", False),
    )
    if args.json:
        print(json.dumps(events, ensure_ascii=False, indent=2))
        return
    for ev in events:
        data = " | ".join(
            f"{k}={v}" for k, v in ev.get("data", {}).items()
            if v != "" and k != "session_id"  # session_id 已在 [ids] 中展示
        )
        ids = " ".join(
            f"{k}={ev.get(k)}" for k in ("session_id", "conversation_id", "request_id", "run_id")
            if ev.get(k)
        )
        print(f"{ev.get('time', '')} [{ids}] {ev.get('name', '')} | {data}")


def cmd_traces(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    ls = cfg.langsmith
    store = LocalTraceStore(ls.db_path)
    if args.prune_days is not None:
        n = store.prune(args.prune_days)
        print(f"[traces] 已清理 {n} 条 {args.prune_days} 天前的本地 Run")
        return
    if args.serve:
        serve_local_ui(ls, host=args.host, port=args.port)
        return
    if args.run_id:
        tree = store.get_run_tree(args.run_id)
        if tree is None:
            print(_color(f"[traces] 未找到 Run: {args.run_id}", _Ansi.YELLOW))
            return
        if args.json:
            print(json.dumps(tree, ensure_ascii=False, indent=2))
            return
        print("\n".join(format_tree(tree)))
        return
    roots = store.root_trees(
        limit=args.limit, session_id=getattr(args, "session_id", None) or "",
        request_id=getattr(args, "request_id", None) or "",
    )
    if args.json:
        print(json.dumps(roots, ensure_ascii=False, indent=2))
        return
    stats = store.stats()
    print(f"[traces] mode={ls.mode} db={ls.db_path} | 共 {stats['total_runs']} 个 Run，"
          f"显示最近 {len(roots)} 个根 Run（--run-id <id> 查看调用树，--serve 打开本地 Web UI）")
    for r in roots:
        print(f"  {str(r.get('trace_id') or r['run_id'])[:8]} | {r['run_type']:8s} | "
              f"{r['status']:7s} | {r.get('latency_ms', 0):8.1f}ms | "
              f"@{r.get('start_local') or '-'} | {r['name']} | "
              f"session={r.get('session_id') or '-'} request={r.get('request_id') or '-'}")


COMMANDS: dict[str, Callable[[argparse.Namespace], None]] = {
    "ingest": cmd_ingest, "chat": cmd_chat,
    "maintain": cmd_maintain, "skills": cmd_skills, "tables": cmd_tables,
    "stats": cmd_stats, "demo": cmd_demo, "search": cmd_search,
    "benchmark": cmd_benchmark, "evaluate": cmd_evaluate,
    "model": cmd_model, "stat": cmd_stat,
    "sessions": cmd_sessions, "logs": cmd_logs, "traces": cmd_traces,
    "mcp": cmd_mcp, "init-db": cmd_init_db,
}

_INTERACTIVE_HELP = """\
命令（/cmd，参数与同名子命令一致，输入 /help 查看本帮助）：
  会话   /help              显示帮助
         exit, quit, /exit, /quit   退出（无需斜杠）
         /sessions [--source all|current|memory|log]
                            综合列出当前会话 + SQLite 记忆会话 + 日志目录
         /session [id]      查看或切换会话（支持列表序号 / session_id / conversation_id）
         /switch <id>       /session <id> 的别名
         /new               开启全新会话
         /config            查看当前配置与会话标识
         /permissions       查看/切换权限模式与 allow/ask/deny 工具组
         /workspace [路径]   查看或切换文件/命令工具的工作目录
         启动参数 --sandbox off|workspace|strict  控制 Bash 操作系统级沙箱
         /model [名称]      查看当前配置的可选模型，或切换当前会话模型
         /stat [--all]      查看当前 session 的模型与 token 消耗统计
  查询   /chat <问题>       等价于直接输入问题
         /search <问题>     直接检索知识库 [--mode --top-k --dept --no-rerank --json]
         /logs [选项]       查看运行日志 [--limit --name --session-id --all --io --db-log --sql --json]
         /traces [选项]     本地 LangSmith Run 追踪 [--run-id --serve --port --json --limit]
  运维   /skills            列出可用 skills
         /tables            列出所有数据表
         /stats             查看库统计
         /init-db           初始化/升级 SQLite 库（幂等；--reset 仅命令行可用）
         /mcp [--connect]   查看 MCP Server 配置 / 实际连接并列出已注册的远端工具
         /ingest <路径>     知识入库 [--mode --dept --hyde]
         /maintain          记忆整理 [--min-retrievability]
         /demo              运行端到端演示
         /benchmark         BEIR 基准评测 [--dataset --modes ...]
         /evaluate <数据集> RAG 评测 [--mode --ks --quality ...]
  提示   启动时从已有会话中选择续接或新建（--session-id/--resume 跳过选择）；
         直接输入自然语言问题即进入多轮会话；每次模型调用的 token 用量自动记入
         <log_dir>/<session_id>/usage.jsonl，可用 /stat 查看；模型未就绪时仍可用 /skills、/tables 等。
"""


def _print_interactive_help(out: Callable[[Any], None] = print) -> None:
    out(_color(_INTERACTIVE_HELP.rstrip(), _Ansi.DIM))


class _ApprovalBridge:
    """把 harness 的审批回调桥接到 CLI 终端输入。

    审批期间暂停 Spinner、打印工具名与参数、读取用户 y/a/n 选择；
    返回后 harness 在当前 LangGraph 闭环内继续，不重跑已执行的步骤。
    """

    def __init__(
        self,
        read: Callable[[str], str],
        say: Callable[[Any], None],
        spinner_box: dict[str, Any],
    ):
        self.read = read
        self.say = say
        self.spinner_box = spinner_box

    def __call__(self, tool_name: str, arguments: dict[str, Any], mode: str) -> ApprovalResult:
        sp = self.spinner_box.get("current")
        if sp is not None:
            sp.stop()
        try:
            args_text = json.dumps(arguments or {}, ensure_ascii=False, default=str)
            self.say(_color(f"\n[工具审批] 工具 {tool_name} 需要确认（mode={mode}）", _Ansi.YELLOW))
            self.say(_color(f"  参数: {args_text[:600]}", _Ansi.DIM))
            try:
                raw = self.read(
                    _color("  允许本次 [y] / 本会话始终允许 [a] / 拒绝 [n]: ", _Ansi.CYAN)
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                self.say(_color("  审批中断，已拒绝执行。", _Ansi.RED))
                return ApprovalResult("deny", "输入中断")
            if raw in ("y", "yes", "1", "允许", "同意"):
                self.say(_color(f"  [已允许] {tool_name}", _Ansi.GREEN))
                return ApprovalResult("allow")
            if raw in ("a", "always", "allow_always", "始终允许", "总是允许"):
                self.say(_color(f"  [本会话始终允许] {tool_name}", _Ansi.GREEN))
                return ApprovalResult("allow_always")
            self.say(_color(f"  [已拒绝] {tool_name}", _Ansi.RED))
            return ApprovalResult("deny")
        finally:
            if sp is not None and getattr(sp, "_enabled", False):
                sp.start("正在理解问题…")

    def approve_batch(
        self, requests: list[dict[str, Any]], mode: str
    ) -> dict[str, ApprovalResult]:
        """统一发起一次审批：多个工具合并展示，可一次授权全部或逐个确认。

        Harness 通过 LangGraph ``interrupt()`` 暂停后，把同批需审批的工具合并为
        ``requests`` 请求本方法；返回 ``{tool_call_id: ApprovalResult}`` 作为
        ``Command(resume=...)`` 的恢复值。
        """
        if not requests:
            return {}
        if len(requests) == 1:
            r = requests[0]
            rid = str(r.get("tool_call_id") or r.get("name") or "")
            return {rid: self(str(r.get("name") or ""), dict(r.get("arguments") or {}), mode)}
        sp = self.spinner_box.get("current")
        if sp is not None:
            sp.stop()
        try:
            self.say(_color(f"\n[工具审批] 共 {len(requests)} 个工具需要确认（mode={mode}）", _Ansi.YELLOW))
            for i, r in enumerate(requests, 1):
                args_text = json.dumps(r.get("arguments") or {}, ensure_ascii=False, default=str)
                self.say(_color(f"  {i}. {r.get('name')}  参数: {args_text[:400]}", _Ansi.DIM))
            prompt = (
                "  统一授权? 全部允许本次 [y] / 全部本会话始终允许 [a] / "
                "全部拒绝 [n] / 逐个确认 [s]: "
            )
            try:
                raw = self.read(_color(prompt, _Ansi.CYAN)).strip().lower()
            except (EOFError, KeyboardInterrupt):
                self.say(_color("  审批中断，已全部拒绝执行。", _Ansi.RED))
                return {
                    str(r.get("tool_call_id") or r.get("name") or ""): ApprovalResult("deny", "输入中断")
                    for r in requests
                }
            if raw in ("y", "yes", "1", "允许", "同意"):
                for r in requests:
                    self.say(_color(f"  [已允许] {r.get('name')}", _Ansi.GREEN))
                return {
                    str(r.get("tool_call_id") or r.get("name") or ""): ApprovalResult("allow")
                    for r in requests
                }
            if raw in ("a", "always", "allow_always", "始终允许", "总是允许"):
                for r in requests:
                    self.say(_color(f"  [本会话始终允许] {r.get('name')}", _Ansi.GREEN))
                return {
                    str(r.get("tool_call_id") or r.get("name") or ""): ApprovalResult("allow_always")
                    for r in requests
                }
            if raw in ("s", "one", "逐个", "逐个确认"):
                return {
                    str(r.get("tool_call_id") or r.get("name") or ""): self(
                        str(r.get("name") or ""), dict(r.get("arguments") or {}), mode
                    )
                    for r in requests
                }
            for r in requests:
                self.say(_color(f"  [已拒绝] {r.get('name')}", _Ansi.RED))
            return {
                str(r.get("tool_call_id") or r.get("name") or ""): ApprovalResult("deny")
                for r in requests
            }
        finally:
            if sp is not None and getattr(sp, "_enabled", False):
                sp.start("正在理解问题…")

    def ask_user(self, questions: list[dict[str, Any]]) -> dict[str, Any]:
        """AskUserQuestion 的终端交互：展示选项并读取序号或自定义回答。"""
        sp = self.spinner_box.get("current")
        if sp is not None:
            sp.stop()
        answers: dict[str, Any] = {}
        try:
            for q in questions or []:
                qtext = str(q.get("question") or "").strip()
                if not qtext:
                    continue
                header = str(q.get("header") or "").strip()
                options = list(q.get("options") or [])
                title = f"[提问]{(' ' + header) if header else ''} {qtext}"
                self.say(_color(f"\n{title}", _Ansi.CYAN))
                for i, opt in enumerate(options, 1):
                    desc = str(opt.get("description") or "").strip()
                    suffix = f" - {desc}" if desc else ""
                    self.say(f"  {i}. {opt.get('label', '')}{suffix}")
                multi = bool(q.get("multiSelect", False))
                hint = (
                    "  可多选（逗号分隔序号），或直接输入自定义回答: "
                    if multi else "  输入序号选择，或直接输入自定义回答: "
                )
                try:
                    raw = self.read(_color(hint, _Ansi.CYAN)).strip()
                except (EOFError, KeyboardInterrupt):
                    answers[qtext] = "（用户未回答）"
                    continue
                if not raw:
                    answers[qtext] = "（用户未回答）"
                    continue
                if multi:
                    picks: list[str] = []
                    customs: list[str] = []
                    for part in [x.strip() for x in re.split(r"[,，\s]+", raw) if x.strip()]:
                        if part.isdigit() and 1 <= int(part) <= len(options):
                            picks.append(str(options[int(part) - 1].get("label", "")))
                        else:
                            customs.append(part)
                    answers[qtext] = ", ".join(picks + customs) if (picks or customs) else raw
                elif raw.isdigit() and 1 <= int(raw) <= len(options):
                    answers[qtext] = str(options[int(raw) - 1].get("label", ""))
                else:
                    answers[qtext] = raw
        finally:
            if sp is not None and getattr(sp, "_enabled", False):
                sp.start("正在理解问题…")
        return answers


def _print_permissions(cfg: AgenticConfig, pipe: Any, say: Callable[[Any], None]) -> None:
    pc = cfg.permissions
    pm = getattr(pipe, "permissions", None)
    active = pc.active_mode()
    say(_color(f"权限校验: {'已启用' if pc.enabled else '未启用'} | "
               f"当前模式: {pc.mode} — {active.description}", _Ansi.CYAN))
    say(f"自定义规则组: allow={pc.allow} ask={pc.ask} deny={pc.deny}")
    if pm is not None:
        say(f"会话内始终允许: {sorted(pm._session_allow)} | 交互审批: "
            f"{'已启用' if pm.approval_handler is not None else '未启用（ask 将拒绝）'}")
    say(_color("可用模式（allow / ask / deny 工具列表）:", _Ansi.DIM))
    for name, m in pc.modes.items():
        mark = "*" if name == pc.mode else " "
        say(_color(
            f" {mark} {name:8s} allow={m.allow} ask={m.ask} deny={m.deny}", _Ansi.DIM
        ))
    say(_color(
        "用法: /permissions mode <name> | /permissions allow|ask|deny <工具或通配> "
        "| /permissions remove <kind> <pattern> | /permissions reset | /permissions test <tool>",
        _Ansi.DIM,
    ))


def _handle_permission_command(
    cfg: AgenticConfig, tokens: list[str], pipe: Any, say: Callable[[Any], None]
) -> None:
    pc = cfg.permissions
    args = tokens[1:]
    if not args or args[0] in ("show", "list"):
        _print_permissions(cfg, pipe, say)
        return
    op = args[0].lower()
    if op == "mode" and len(args) >= 2:
        try:
            pc.set_mode(args[1])
        except ValueError as exc:
            say(_color(f"[permissions] {exc}", _Ansi.RED))
            return
        say(_color(f"[permissions] 已切换模式: {pc.mode}", _Ansi.GREEN))
        return
    if op in ("allow", "ask", "deny") and len(args) >= 2:
        pc.add_rule(op, args[1])
        say(_color(f"[permissions] 已添加 {op}: {args[1]}", _Ansi.GREEN))
        return
    if op == "remove" and len(args) >= 3:
        ok = pc.remove_rule(args[1], args[2])  # type: ignore[arg-type]
        say(_color(f"[permissions] {'已移除' if ok else '未找到'} {args[1]}: {args[2]}",
                   _Ansi.GREEN if ok else _Ansi.YELLOW))
        return
    if op == "reset":
        pc.allow.clear(); pc.ask.clear(); pc.deny.clear()
        if pipe is not None and hasattr(pipe, "permissions"):
            pipe.permissions.reset_session()
        say(_color("[permissions] 已清空自定义规则与会话记忆", _Ansi.GREEN))
        return
    if op == "test" and len(args) >= 2:
        pm = getattr(pipe, "permissions", None)
        decision = pm.decide(args[1]) if pm is not None else pc.decide(args[1])
        say(f"[permissions] {args[1]} -> {decision} (mode={pc.mode})")
        return
    say(_color("[permissions] 参数有误，输入 /permissions 查看用法", _Ansi.YELLOW))


def _is_libedit(readline_module: Any) -> bool:
    """macOS 系统 Python 的 ``readline`` 实际是 libedit，补全与绑定语法都与 GNU readline 不同。"""
    doc = (getattr(readline_module, "__doc__", None) or "").lower()
    return "libedit" in doc or "editline" in doc


_COMPLETION_SPECS_CACHE: dict[str, Any] | None = None
_PERMISSION_SUBCOMMANDS = ("show", "list", "mode", "allow", "ask", "deny", "remove", "reset", "test")
_PERMISSION_MODES = ("default", "accept_edits", "auto", "plan", "ask", "deny")
_LOG_EVENT_NAMES = (
    "query_received", "route_decision", "cache_hit", "memory_context",
    "agent_input", "llm_decision", "llm_call", "tool_batch_start", "tool_batch_end",
    "permission_request", "permission_approval", "permission_allowed", "permission_denied",
    "approval_resume", "answer_final", "run_end", "llm_error", "interrupt_detected",
)


def _argparse_completion_specs() -> dict[str, dict[str, Any]]:
    """从 argparse 自动提取每个子命令的选项与可选值，保证补全与参数定义同步。"""
    specs: dict[str, dict[str, Any]] = {}
    try:
        parser = _build_parser()
    except Exception:  # noqa: BLE001 - 解析器异常不应阻塞终端补全
        return specs
    for action in getattr(parser, "_actions", []):
        if not isinstance(action, argparse._SubParsersAction):
            continue
        for name, sub in action.choices.items():
            options: list[str] = []
            choices: dict[str, list[str]] = {}
            for a in getattr(sub, "_actions", []):
                opts = list(getattr(a, "option_strings", []) or [])
                if not opts:
                    continue
                options.extend(opts)
                values = getattr(a, "choices", None)
                if values:
                    for opt in opts:
                        choices[opt] = [str(v) for v in values]
            specs[f"/{name}"] = {
                "options": sorted(set(options)),
                "choices": choices,
            }
    return specs


def _completion_specs() -> dict[str, dict[str, Any]]:
    """返回交互命令补全规格（带缓存）：命令选项 / 可选值 / /permissions 子命令。"""
    global _COMPLETION_SPECS_CACHE
    if _COMPLETION_SPECS_CACHE is not None:
        return _COMPLETION_SPECS_CACHE
    specs = _argparse_completion_specs()
    # 所有命令的 --permission-mode / --sandbox 都补全可选值
    for spec in specs.values():
        choices = spec.setdefault("choices", {})
        choices.setdefault("--permission-mode", list(_PERMISSION_MODES))
        choices.setdefault("--sandbox", ["off", "workspace", "strict"])
    perm = specs.setdefault("/permissions", {"options": [], "choices": {}})
    perm["subcommands"] = list(_PERMISSION_SUBCOMMANDS)
    perm["choices"]["mode"] = list(_PERMISSION_MODES)
    logs = specs.get("/logs")
    if logs is not None:
        logs.setdefault("choices", {})["--name"] = list(_LOG_EVENT_NAMES)
    _COMPLETION_SPECS_CACHE = specs
    return specs


def _damerau_le1(a: str, b: str) -> bool:
    """判断等长字符串是否相差一次替换或一次相邻换位（容错补全用）。"""
    if a == b:
        return True
    if len(a) != len(b):
        return False
    diffs = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diffs) == 1:
        return True
    if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
        i, j = diffs
        return a[i] == b[j] and a[j] == b[i]
    return False


def _fuzzy_command_matches(word: str, names: list[str]) -> list[str]:
    """无精确前缀命中时，按首段一次输入误差匹配命令（如 /pre -> /permissions）。"""
    if len(word) < 4 or not word.startswith("/"):
        return []
    out: list[str] = []
    for cand in names:
        if len(cand) < len(word):
            continue
        if _damerau_le1(word.lower(), cand[: len(word)].lower()):
            out.append(cand)
    return sorted(out)


def _completion_candidates(
    line: str,
    names: list[str],
    specs: dict[str, dict[str, Any]],
) -> tuple[list[str], str]:
    """按当前行内容给出候选；返回 ``(candidates, context)``，context 为 root/arg。

    ``line`` 为光标前的完整输入（如 ``"/per"``、``"/permissions mo"``、``"/permissions "``）。
    """
    if not line.startswith("/"):
        return [], "root"
    if " " not in line:
        typed = line.strip()
        matches = [n for n in names if n.startswith(typed)]
        if not matches:
            matches = _fuzzy_command_matches(typed, names)
        return matches, "root"
    trailing_space = line.endswith(" ")
    stripped = line.rstrip()
    tokens = stripped.split()
    if not tokens:
        return [], "arg"
    cmd = tokens[0].lower()
    spec = specs.get(cmd)
    if spec is None:
        return [], "arg"
    args = tokens[1:]
    if trailing_space:
        cur = ""
        entered = list(args)
    else:
        cur = tokens[-1] if len(tokens) > 1 else ""
        entered = list(args[:-1]) if args else []
    prev = entered[-1] if entered else ""
    choices = spec.get("choices") or {}
    if prev and prev in choices and not cur.startswith("-"):
        return [c for c in choices[prev] if c.startswith(cur)], "arg"
    if cmd == "/permissions":
        subs = spec.get("subcommands") or []
        if not entered:
            return [s for s in subs if s.startswith(cur)], "arg"
        return [], "arg"
    options = spec.get("options") or []
    if cur == "" or cur.startswith("-"):
        cands = [o for o in options if o.startswith(cur)]
        if cur == "" and not entered:
            subs = spec.get("subcommands") or []
            if subs:
                cands = list(dict.fromkeys(list(subs) + cands))
        return cands, "arg"
    return [], "arg"


def _build_completer(
    names: list[str],
    readline_module: Any,
    specs: dict[str, dict[str, Any]] | None = None,
) -> Callable[[str, int], str | None]:
    """构造 ``/cmd`` 补全器，同时兼容 GNU readline 与 libedit 的 ``text`` / 光标下标差异。"""
    completion_specs = specs if specs is not None else _completion_specs()

    def complete(text: str, state: int) -> str | None:
        # libedit 把 "/" 当作分词符，补全词只会是 "he" 而不是 "/he"，
        # 因此统一从行缓冲区还原“已输入行 + 当前补全词”的完整前缀。
        try:
            buf = readline_module.get_line_buffer()
            beg = readline_module.get_begidx()
            end = readline_module.get_endidx()
        except Exception:  # noqa: BLE001 - 兼容不支持 begidx/endidx 的实现
            buf, beg, end = text, 0, len(text)
        if beg < 0 or end < 0 or end > len(buf) or end < beg:
            buf, beg, end = text, 0, len(text)
        head = buf[:beg]
        word = buf[beg:end] or text
        prefix = head + word
        matches, context = _completion_candidates(prefix, names, completion_specs)
        if state >= len(matches):
            return None
        cand = matches[state]
        if context == "root" and cand.startswith(head):
            # readline 只用返回值替换 [beg, end)，需去掉 beg 之前已经输入过的部分
            return cand[len(head):] + " "
        return cand + " "

    return complete


def _init_input_support() -> None:
    """TTY 下启用历史记录与 /cmd 的 Tab 补全（兼容 GNU readline 与 macOS libedit）。"""
    if not sys.stdin.isatty():
        return
    try:
        import locale
        import readline

        try:
            locale.setlocale(locale.LC_ALL, "")
        except locale.Error:
            pass
        names = sorted({"/" + c for c in COMMANDS} | {
            "/help", "/exit", "/quit", "/new", "/session", "/sessions", "/switch",
            "/config", "/permissions", "/workspace", "/model", "/stat", "/traces", "/chat", "/repl",
        })

        readline.set_completer(_build_completer(names, readline, _completion_specs()))
        if _is_libedit(readline):
            # libedit 不认 GNU readline 的 "tab: complete"：解析失败后 Tab 未被绑定，
            # 按键会作为字面字符 \t 插入行内，退格时先删掉这个看不见的 Tab，
            # 表现出来就是“输入的字符删不掉”。
            readline.parse_and_bind("bind ^I rl_complete")
        else:
            readline.parse_and_bind("tab: complete")
        readline.set_history_length(1000)
    except Exception:  # noqa: BLE001 - 输入增强不可用时静默降级
        pass


def _run_slash_command(
    cfg: AgenticConfig,
    tokens: list[str],
    say: Callable[[Any], None] = print,
) -> bool:
    """把 ``/<command> [args]`` 解析为子命令 Namespace 并复用对应 cmd_* 实现。"""
    name = tokens[0].lstrip("/").lower()
    if name not in COMMANDS:
        return False
    try:
        args = _build_parser().parse_args([name, *tokens[1:]])
    except SystemExit:
        say(_color(f"[{name}] 参数有误，输入 /help 查看用法", _Ansi.YELLOW))
        return True
    args._cfg_obj = cfg
    try:
        COMMANDS[name](args)
    except SystemExit:
        pass
    except Exception as exc:  # noqa: BLE001 - 交互终端不应因单个命令崩溃
        say(_color(f"[{name}] 执行失败: {exc}", _Ansi.RED))
    return True


def _handle_query(
    cfg: AgenticConfig,
    pipe: Any,
    query: str,
    *,
    session_id: str,
    conversation_id: str,
    user_id: str,
    say: Callable[[Any], None] = print,
    spinner_box: dict[str, Any] | None = None,
    stream_out: Callable[[str], None] | None = None,
) -> None:
    rid = new_request_id()
    write = stream_out or _write_stream
    streamed = {"started": False}
    with _spinner(cfg, "正在理解问题…") as sp:
        if spinner_box is not None:
            spinner_box["current"] = sp

        def on_token(delta: str) -> None:
            if not delta:
                return
            if not streamed["started"]:
                streamed["started"] = True
            if sp.is_running():
                sp.stop()
            write(delta)

        try:
            kwargs: dict[str, Any] = dict(
                conversation_id=conversation_id, session_id=session_id,
                request_id=rid, user_id=user_id, progress=sp.on_event,
            )
            if cfg.stream:
                kwargs["on_token"] = on_token
            resp = pipe.handle(query, **kwargs)
        finally:
            if spinner_box is not None:
                spinner_box["current"] = None
    if streamed["started"]:
        write("\n")
        say(f"[{resp.intent} | {resp.route_reason} | cache={resp.cache_hit or '-'} | "
            f"request={rid}]")
    else:
        say(f"[{resp.intent} | {resp.route_reason} | cache={resp.cache_hit or '-'} | "
            f"request={rid}] {resp.answer}")


def _activate_session(cfg: AgenticConfig, session_id: str) -> None:
    """把全局日志器与日志上下文切到当前 session（关闭分会话模式时回到根目录）。"""
    if cfg.log_per_session:
        set_session_logger(session_id, cfg=cfg)
    else:
        set_session_logger(None, cfg=cfg)
    set_session_context(session_id)


def _list_sessions(
    cfg: AgenticConfig,
    current_sid: str,
    say: Callable[[Any], None],
    *,
    current_conv: str = "",
    user_id: str | None = None,
    source: str = "all",
) -> list[SessionInfo]:
    """综合当前会话、SQLite 记忆与日志目录列出会话，返回可用于切换的条目。"""
    entries = _filter_sessions(
        discover_sessions(
            cfg,
            current_session_id=current_sid,
            current_conversation_id=current_conv,
            user_id=user_id,
        ),
        source,
    )
    el = get_event_logger()
    if not entries:
        say(_color("[sessions] 暂无会话（当前会话 / SQLite 记忆 / 日志目录均为空）", _Ansi.DIM))
        return []
    say(_color(f"[sessions] 会话来源: 当前 + SQLite 记忆({cfg.db_path}) + 日志目录"
               f"({el.base_log_dir}) | --source 可过滤", _Ansi.DIM))
    for i, e in enumerate(entries, 1):
        say(_color(_format_session_entry(e, i), _Ansi.DIM))
    return entries


def _format_session_entry(
    e: SessionInfo,
    index: int,
    current_sid: str = "",
    *,
    tag: str = "",
) -> str:
    mark = " *" if e.is_current or (current_sid and e.session_id == current_sid) else ""
    detail = f"来源:{e.source_text} | turns={e.turn_count} | memories={e.memory_count}"
    if e.title:
        detail += f" | title={e.title}"
    if e.conversation_id and e.conversation_id != e.session_id:
        detail += f" | conv={e.conversation_id}"
    active_at = e.activity_at()
    if active_at:
        detail += f" | 最近活跃={active_at}"
    suffix = f"  ({detail})"
    if e.log_dir:
        suffix += f"  {e.log_dir}"
    return f"  {index:2d}. {e.session_id}{mark}{tag}{suffix}"


def _choose_startup_session(
    cfg: AgenticConfig,
    args: argparse.Namespace,
    read: Callable[[str], str],
    say: Callable[[Any], None],
    *,
    uid: str,
    input_fn_given: bool,
) -> tuple[str, str, bool]:
    """启动交互终端时选择续接已有 session 或新建；返回 (sid, conv, resumed)。"""
    explicit = getattr(args, "session_id", None) or getattr(args, "resume", None)
    explicit_conv = getattr(args, "conversation_id", None)
    if explicit:
        entries = discover_sessions(cfg, user_id=uid)
        match = find_session(entries, explicit) if not explicit_conv else None
        return explicit, explicit_conv or (match.conversation_id if match else explicit), match is not None
    if getattr(args, "no_session_select", False):
        sid = new_session_id()
        return sid, sid, False
    entries = [e for e in discover_sessions(cfg, user_id=uid) if not e.is_current]
    if not entries:
        sid = new_session_id()
        return sid, sid, False
    # 非 TTY 且无注入 read 时，避免把管道中的第一条提问当成选择
    if not input_fn_given and not sys.stdin.isatty():
        sid = new_session_id()
        return sid, sid, False
    recent, extra = recent_session_groups(entries, recent=3, extra=7)
    shown = recent + extra
    say(_color(f"[session] 发现 {len(entries)} 个已有会话（当前 / SQLite 记忆 / 日志），"
               "按真实交互优先 + 时间倒序：", _Ansi.CYAN))
    if recent:
        say(_color(f"  ── 最近 {len(recent)} 次会话（上次对话优先）──", _Ansi.CYAN))
        for i, e in enumerate(recent, 1):
            tag = "  ← 上次会话" if i == 1 else ""
            say(_color(_format_session_entry(e, i, tag=tag), _Ansi.DIM))
    if extra:
        say(_color(f"  ── 其他最近 {len(extra)} 次会话 ──", _Ansi.DIM))
        for i, e in enumerate(extra, len(recent) + 1):
            say(_color(_format_session_entry(e, i), _Ansi.DIM))
    say(_color("  直接回车 = 续接上次会话（第 1 条）；n / new = 新建会话；"
               "也可输入序号、session_id 或 conversation_id", _Ansi.DIM))
    try:
        choice = read(_color("选择会话 [1]: ", _Ansi.GREEN)).strip()
    except (EOFError, KeyboardInterrupt):
        choice = ""
    if not choice:
        if shown:
            selected = shown[0]
            return selected.session_id, selected.conversation_id or selected.session_id, True
        sid = new_session_id()
        return sid, sid, False
    if choice.lower() in ("n", "new", "0", "none"):
        sid = new_session_id()
        return sid, sid, False
    selected: SessionInfo | None = None
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(shown):
            selected = shown[idx - 1]
        else:
            say(_color(f"[session] 序号越界: {choice}，将新建会话", _Ansi.YELLOW))
    else:
        selected = find_session(entries, choice)
        if selected is None:
            say(_color(f"[session] 未找到会话 {choice}，将新建会话", _Ansi.YELLOW))
    if selected is None:
        sid = new_session_id()
        return sid, sid, False
    return selected.session_id, selected.conversation_id or selected.session_id, True


def _interactive_loop(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] | None = None,
    pipe_factory: Callable[[AgenticConfig], Any] | None = None,
    out: Callable[[Any], None] | None = None,
) -> None:
    """交互式入口：自然语言走多轮会话，``/cmd`` 调用原有子命令。"""
    _init_input_support()
    cfg = _cfg(args)
    cfg.permissions.enabled = True  # 交互终端始终启用执行前权限校验
    read = input_fn or input
    say = out or print
    factory = pipe_factory or AgenticPipeline
    uid = getattr(args, "user_id", None) or "default"
    sid, conv, resumed = _choose_startup_session(
        cfg, args, read, say, uid=uid, input_fn_given=input_fn is not None
    )
    _activate_session(cfg, sid)
    pipe: Any = None
    spinner_box: dict[str, Any] = {"current": None}
    approval = _ApprovalBridge(read, say, spinner_box)

    say(_color("您好，欢迎使用Kat Agent RAG ^_^", _Ansi.CYAN))
    say(f"session_id={sid} | conversation_id={conv} | user_id={uid} | "
        f"session={'续接' if resumed else '新建'} | "
        f"model={active_model_name(cfg)} | profile={cfg.resolved_agent_profile()} | "
        f"workspace={cfg.workspace or os.getcwd()} | "
        f"permission_mode={cfg.permissions.mode} | sandbox={getattr(cfg, 'sandbox_mode', 'off')} | "
        f"langsmith={cfg.langsmith.mode} | "
        f"log_dir={get_event_logger().log_dir}")
    say(_color("Ready. 直接输入问题进行多轮咨询，输入 /help 查看命令，exit 或 /exit 退出。", _Ansi.DIM))

    def get_pipe() -> Any:
        nonlocal pipe
        if pipe is None:
            try:
                pipe = factory(cfg)
                if hasattr(pipe, "set_approval_handler"):
                    pipe.set_approval_handler(approval)
                if hasattr(pipe, "set_ask_user_handler"):
                    pipe.set_ask_user_handler(approval.ask_user)
            except Exception as exc:  # noqa: BLE001 - 保持终端可用
                say(_color(f"[初始化失败] {exc}", _Ansi.RED))
                say(_color("模型/依赖就绪后再次提问即可；/skills、/tables、/logs 等命令仍可用。",
                           _Ansi.DIM))
        return pipe

    while True:
        try:
            line = read(_color(">>> ", _Ansi.GREEN)).strip()
        except EOFError:
            say("\nBye.")
            return
        except KeyboardInterrupt:
            say("\n（输入 exit 或 /exit 退出，或继续提问）")
            continue
        if not line:
            continue
        set_session_context(sid)
        if line.lower() in ("exit", "quit"):
            say("Bye.")
            return
        if not line.startswith("/"):
            p = get_pipe()
            if p is not None:
                _handle_query(cfg, p, line, session_id=sid,
                              conversation_id=conv, user_id=uid, say=say,
                              spinner_box=spinner_box)
            continue

        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            say(_color(f"[命令解析失败] {exc}", _Ansi.RED))
            continue
        if not tokens:
            continue
        cmd = tokens[0][1:].lower()
        if cmd in ("exit", "quit"):
            say("Bye.")
            return
        if cmd in ("help", "h", "?"):
            _print_interactive_help(say)
            continue
        if cmd == "sessions":
            if "--json" in tokens[1:]:
                _run_slash_command(cfg, tokens, say)
                continue
            source = "all"
            if "--source" in tokens:
                idx = tokens.index("--source")
                if idx + 1 < len(tokens):
                    source = tokens[idx + 1].lower()
            if source not in ("all", "current", "memory", "log"):
                say(_color("用法: /sessions [--source all|current|memory|log]", _Ansi.YELLOW))
                continue
            _list_sessions(cfg, sid, say, current_conv=conv, user_id=uid, source=source)
            continue
        if cmd == "new":
            sid = new_session_id()
            conv = sid
            _activate_session(cfg, sid)
            say(_color(f"[new session] session_id={sid} | conversation_id={conv} | "
                       f"log_dir={get_event_logger().log_dir}", _Ansi.YELLOW))
            continue
        if cmd in ("session", "switch"):
            entries = discover_sessions(
                cfg, current_session_id=sid, current_conversation_id=conv, user_id=uid
            )
            if len(tokens) > 1:
                target = tokens[1]
                selected: SessionInfo | None = None
                if target.isdigit():
                    visible = _list_sessions(cfg, sid, say, current_conv=conv, user_id=uid)
                    idx = int(target)
                    if not (1 <= idx <= len(visible)):
                        say(_color(f"[session] 序号越界: {target}", _Ansi.RED))
                        continue
                    selected = visible[idx - 1]
                else:
                    selected = find_session(entries, target)
                if selected is not None:
                    sid = selected.session_id
                    conv = selected.conversation_id or sid
                    detail = (f" [记忆: turns={selected.turn_count}, "
                              f"memories={selected.memory_count}]"
                              if "memory" in selected.sources else "")
                else:
                    # 全新 ID：兼容直接切换到尚未落库/写日志的会话
                    sid = target
                    conv = target
                    detail = ""
                _activate_session(cfg, sid)
                say(_color(f"[resume session] session_id={sid} | conversation_id={conv} | "
                           f"log_dir={get_event_logger().log_dir}{detail}", _Ansi.YELLOW))
            elif cmd == "session":
                say(f"[session] session_id={sid} | conversation_id={conv} | "
                    f"log_dir={get_event_logger().log_dir}")
                _list_sessions(cfg, sid, say, current_conv=conv, user_id=uid)
            else:
                say(_color("用法: /switch <session_id / conversation_id / /sessions 序号>",
                           _Ansi.YELLOW))
            continue
        if cmd == "config":
            say(json.dumps({
                "session_id": sid, "conversation_id": conv, "user_id": uid,
                "db_path": cfg.db_path, "skills_dir": cfg.skills_dir,
                "embed_model": cfg.embed_model, "spinner": cfg.spinner,
                "stream": cfg.stream,
                "model": active_model_name(cfg),
                "fallback_model": cfg.llm.fallback_model_name,
                "fallback_retries": cfg.llm.fallback_retries,
                "log_dir": cfg.log_dir, "log_per_session": cfg.log_per_session,
                "session_log_dir": str(get_event_logger().log_dir),
                "log_enabled": cfg.log_enabled,
                "permission_mode": cfg.permissions.mode,
                "workspace": cfg.workspace or os.getcwd(),
                "agent_profile": cfg.resolved_agent_profile(),
                "builtin_tools_enabled": cfg.builtin_tools_enabled,
                "sandbox_mode": getattr(cfg, "sandbox_mode", "off"),
                "lsp_enabled": bool(getattr(cfg, "lsp_enabled", True)),
                "artifacts_dir": getattr(cfg, "artifacts_dir", ""),
                "token_window": cfg.token_window_for(active_model_name(cfg)),
                "max_steps": cfg.max_steps,
                "permissions": {
                    "allow": cfg.permissions.allow,
                    "ask": cfg.permissions.ask,
                    "deny": cfg.permissions.deny,
                },
                "langsmith": cfg.langsmith.as_dict(),
                "mcp": {
                    "enabled": cfg.mcp.enabled,
                    "servers": [s.name for s in cfg.mcp.servers],
                    "tools": pipe.mcp.summary()["tools"] if pipe is not None and getattr(pipe, "mcp", None) else [],
                },
            }, ensure_ascii=False, indent=2))
            continue
        if cmd == "mcp":
            live = getattr(pipe, "mcp", None) if pipe is not None else None
            if live is not None:
                summary = live.summary()
                if "--json" in tokens[1:]:
                    say(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
                else:
                    _print_mcp_summary(cfg, summary, say)
                continue
            _run_slash_command(cfg, tokens, say)
            continue
        if cmd == "workspace":
            if len(tokens) > 1:
                target = tokens[1]
                try:
                    if pipe is not None and hasattr(pipe, "set_workspace"):
                        resolved = pipe.set_workspace(target)
                    else:
                        rp = Path(target).expanduser().resolve()
                        if not rp.is_dir():
                            raise ValueError(f"工作目录不存在或不是目录: {rp}")
                        cfg.workspace = str(rp)
                        resolved = str(rp)
                except Exception as exc:  # noqa: BLE001 - 终端命令错误可读提示
                    say(_color(f"[workspace] {exc}", _Ansi.RED))
                    continue
                say(_color(f"[workspace] 已切换工作目录: {resolved}", _Ansi.GREEN))
            else:
                say(f"[workspace] 当前工作目录: {cfg.workspace or os.getcwd()}")
            continue
        if cmd == "permissions":
            _handle_permission_command(cfg, tokens, pipe, say)
            continue
        if cmd == "model":
            name = next((t for t in tokens[1:] if not t.startswith("-")), None)
            if "--json" in tokens[1:]:
                _run_slash_command(cfg, tokens, say)
                continue
            if name:
                options = load_model_options(cfg)
                opt = find_model_option(options, name)
                if opt is None:
                    say(_color(f"[model] 未找到模型: {name}（输入 /model 查看可选模型）", _Ansi.YELLOW))
                    continue
                try:
                    cfg.llm = build_llm_config(cfg, opt)
                except ValueError as exc:
                    say(_color(f"[model] {exc}", _Ansi.RED))
                    continue
                old_pipe = pipe
                pipe = None  # 下次提问用新模型重建 pipeline
                if old_pipe is not None:
                    close_pipe = getattr(old_pipe, "close", None)
                    if callable(close_pipe):
                        try:
                            close_pipe()
                        except Exception:  # noqa: BLE001 - 清理失败不影响切换
                            pass
                say(_color(f"[model] 已切换当前会话模型: {active_model_name(cfg)}", _Ansi.GREEN))
            _show_models(cfg, say)
            continue
        if cmd == "stat":
            argv = ["stat", *tokens[1:]]
            if not any(t in ("--session-id", "--all") for t in tokens[1:]):
                argv += ["--session-id", sid]
            try:
                st_args = _build_parser().parse_args(argv)
            except SystemExit:
                say(_color("[stat] 参数有误，输入 /help 查看用法", _Ansi.YELLOW))
                continue
            st_args._cfg_obj = cfg
            _show_stat(
                cfg, st_args.session_id or sid, conv, say,
                all_sessions=st_args.all, recent=st_args.recent, json_out=st_args.json,
            )
            continue
        if cmd == "chat":  # 兼容 "/chat 问题"，等价于直接提问
            q = line.split(maxsplit=1)[1].strip() if len(line.split(maxsplit=1)) > 1 else ""
            if q:
                p = get_pipe()
                if p is not None:
                    _handle_query(cfg, p, q, session_id=sid,
                                  conversation_id=conv, user_id=uid, say=say,
                                  spinner_box=spinner_box)
            else:
                say(_color("用法: /chat <问题>", _Ansi.YELLOW))
            continue
        if cmd == "repl":
            say(_color("已在多轮交互终端中，直接输入问题即可。", _Ansi.DIM))
            continue
        if cmd == "logs" and not any(t in ("--session-id", "--all") for t in tokens[1:]):
            # 交互终端下 /logs 默认只看当前会话
            tokens = [tokens[0], "--session-id", sid, *tokens[1:]]
        if cmd == "traces" and not any(t == "--session-id" for t in tokens[1:]):
            # 交互终端下 /traces 默认只看当前会话
            tokens = [tokens[0], "--session-id", sid, *tokens[1:]]
        if not _run_slash_command(cfg, tokens, say):
            say(_color(f"未知命令 /{cmd}，输入 /help 查看可用命令。", _Ansi.YELLOW))


def main() -> None:
    args = _build_parser().parse_args()
    if args.command is None or args.command == "repl":
        _interactive_loop(args)
        return
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
