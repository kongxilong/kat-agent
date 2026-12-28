# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat Agentic RAG 平台命令行入口：python -m src.agentic.cli <command>"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=r"invalid escape sequence", category=SyntaxWarning)

from .config import AgenticConfig
from .harness import load_skills
from .knowledge import KnowledgeIngestor
from .memory import MemoryManager
from .pipeline import AgenticPipeline
from .storage import LocalStore, TABLE_DOCS


def _add_db_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=None, help="SQLite 数据库路径（覆盖配置）")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kat Agentic RAG 智能客服平台")
    p.add_argument("--db", default=None, help="SQLite 数据库路径（覆盖配置）")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="离线知识入库（目录/文件/jsonl）")
    _add_db_arg(s)
    s.add_argument("path")
    s.add_argument("--mode", choices=["incremental", "full"], default="incremental")
    s.add_argument("--dept", default=None, help="按部门权限过滤入库")
    s.add_argument("--hyde", action="store_true", help="启用 HyDE 增强")

    s = sub.add_parser("chat", help="单轮问答（带意图路由/缓存/记忆）")
    _add_db_arg(s)
    s.add_argument("query")
    s.add_argument("--conversation-id", default="default")
    s.add_argument("--user-id", default="default")
    s.add_argument("--dept", default=None)
    s.add_argument("--no-cache", action="store_true")

    s = sub.add_parser("repl", help="多轮交互式对话")
    _add_db_arg(s)
    s.add_argument("--conversation-id", default="default")
    s.add_argument("--user-id", default="default")

    s = sub.add_parser("maintain", help="离线记忆整理与过期缓存清理")
    _add_db_arg(s)
    s.add_argument("--min-retrievability", type=float, default=0.1)

    s = sub.add_parser("skills", help="列出已加载的 skills")
    _add_db_arg(s)
    s = sub.add_parser("tables", help="列出所有数据表及用途说明")
    s = sub.add_parser("stats", help="查看库统计")
    _add_db_arg(s)

    s = sub.add_parser("demo", help="运行内置端到端演示（入库+问答+路由+记忆）")
    _add_db_arg(s)
    return p


def _cfg(args: argparse.Namespace) -> AgenticConfig:
    cfg = AgenticConfig.load()
    if getattr(args, "db", None):
        cfg.db_path = args.db
    return cfg


def cmd_ingest(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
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
    resp = pipe.handle(
        args.query, conversation_id=args.conversation_id, user_id=args.user_id,
        dept=args.dept, use_cache=not args.no_cache,
    )
    print(f"[{resp.intent} | {resp.route_reason} | cache={resp.cache_hit or '-'} | {resp.latency_ms:.0f}ms]")
    print(resp.answer)
    if resp.rewritten_query != resp.query:
        print(f"(rewritten: {resp.rewritten_query})")


def cmd_repl(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    pipe = AgenticPipeline(cfg)
    print("Kat Agentic RAG 多轮对话。输入 /exit 退出，/stats 查看统计。")
    while True:
        try:
            q = input(">>> ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q in ("/exit", "/quit"):
            break
        if q == "/stats":
            print(json.dumps(pipe.store.stats(), ensure_ascii=False))
            continue
        resp = pipe.handle(q, conversation_id=args.conversation_id, user_id=args.user_id)
        print(f"[{resp.intent} | {resp.route_reason} | cache={resp.cache_hit or '-'}] {resp.answer}")


def cmd_maintain(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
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


def cmd_demo(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = _cfg(args)
    if not getattr(args, "db", None):
        cfg.db_path = "data/agentic_demo.sqlite"
    cfg.skills_dir = str(root / "example" / "agentic" / "skills")
    kb = root / "example" / "agentic" / "knowledge"
    pipe = AgenticPipeline(cfg)
    rep = pipe.ingestor.ingest_dir(kb, mode="full")
    print(f"[demo] 入库 {rep.added} 篇文档 / {rep.chunks} 个切片")
    for q in [
        "你好",
        "年假怎么申请？",
        "那要提前几天提交？",
        "年假怎么申请？",
        "我要转人工投诉",
        "订单 ORD1001 发货了吗？",
    ]:
        r = pipe.handle(q, conversation_id="demo_conv", user_id="demo_user")
        print(f"\nQ: {q}")
        print(f"  intent={r.intent} reason={r.route_reason} cache={r.cache_hit or '-'} rewritten={r.rewritten_query}")
        print(f"  A: {r.answer[:220].replace(chr(10), ' ')}")
    print("\n[demo] 库统计:", json.dumps(pipe.store.stats(), ensure_ascii=False))


def main() -> None:
    args = _build_parser().parse_args()
    {
        "ingest": cmd_ingest, "chat": cmd_chat, "repl": cmd_repl,
        "maintain": cmd_maintain, "skills": cmd_skills, "tables": cmd_tables,
        "stats": cmd_stats, "demo": cmd_demo,
    }[args.command](args)


if __name__ == "__main__":
    main()
