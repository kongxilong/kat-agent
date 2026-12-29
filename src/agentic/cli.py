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
from .harness import Spinner, load_skills
from .knowledge import KnowledgeIngestor
from .memory import MemoryManager
from .observability import (
    EventReporter,
    configure_logging,
    get_event_logger,
    new_request_id,
    new_session_id,
)
from .pipeline import AgenticPipeline
from .storage import LocalStore, TABLE_DOCS


def _add_db_arg(parser: argparse.ArgumentParser) -> None:
    # 不覆盖主解析器已解析的全局 --db
    parser.add_argument("--db", default=argparse.SUPPRESS, help="SQLite 数据库路径（覆盖配置）")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kat Agentic RAG 智能客服平台")
    p.add_argument("--db", default=None, help="SQLite 数据库路径（覆盖配置）")
    p.add_argument("--log-level", default=None, help="运行日志级别（DEBUG/INFO/WARNING/ERROR）")
    p.add_argument("--log-dir", default=None, help="运行日志目录（默认 data/logs）")
    p.add_argument("--log-json", action="store_true", help="文本日志使用 JSON 格式")
    p.add_argument("--log-console", action="store_true", help="同时在控制台输出运行日志")
    p.add_argument("--no-log", action="store_true", help="关闭运行日志落盘")
    p.add_argument("--no-spinner", action="store_true", help="关闭终端转圈动画")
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
    s.add_argument("--session-id", default=None, help="会话 ID（不填自动生成）")
    s.add_argument("--conversation-id", default=None, help="业务会话 ID（不填则等于 session-id）")
    s.add_argument("--request-id", default=None, help="本次请求 ID（不填自动生成）")
    s.add_argument("--user-id", default="default")
    s.add_argument("--dept", default=None)
    s.add_argument("--no-cache", action="store_true")

    s = sub.add_parser("repl", help="多轮交互式对话")
    _add_db_arg(s)
    s.add_argument("--session-id", default=None, help="会话 ID（不填启动时自动生成）")
    s.add_argument("--conversation-id", default=None, help="业务会话 ID（不填则等于 session-id）")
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
    s.add_argument("--session-id", default=None, help="演示会话 ID（不填自动生成）")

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
    s.add_argument("--session-id", default=None, help="评测会话 ID（不填自动生成）")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("logs", help="查看 Agent 结构化运行日志")
    s.add_argument("--limit", type=int, default=30)
    s.add_argument("--name", default=None, help="按事件名过滤（如 llm_start / tool_call_start）")
    s.add_argument("--run-id", default=None)
    s.add_argument("--session-id", default=None, help="按会话 ID 过滤")
    s.add_argument("--conversation-id", default=None, help="按业务会话 ID 过滤")
    s.add_argument("--request-id", default=None, help="按请求 ID 过滤")
    s.add_argument("--json", action="store_true")

    return p


def _cfg(args: argparse.Namespace) -> AgenticConfig:
    cfg = AgenticConfig.load()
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
    if getattr(args, "no_spinner", False):
        cfg.spinner = False
    configure_logging(
        cfg,
        enabled=cfg.log_enabled,
        log_dir=cfg.log_dir,
        log_level=cfg.log_level,
        json_format=cfg.log_json,
        console=cfg.log_console,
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
    with _spinner(cfg, "正在理解问题…") as sp:
        resp = pipe.handle(
            args.query, conversation_id=conv, session_id=sid, request_id=rid,
            user_id=args.user_id, dept=args.dept,
            use_cache=not args.no_cache, progress=sp.on_event,
        )
    print(f"[{resp.intent} | {resp.route_reason} | cache={resp.cache_hit or '-'} | "
          f"session={sid} | request={rid} | {resp.latency_ms:.0f}ms]")
    print(resp.answer)
    if resp.rewritten_query != resp.query:
        print(f"(rewritten: {resp.rewritten_query})")


def cmd_repl(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    pipe = AgenticPipeline(cfg)
    sid = args.session_id or new_session_id()
    conv = args.conversation_id or sid
    print(f"Kat Agentic RAG 多轮对话 | session_id={sid} | conversation_id={conv}")
    print("输入 /exit 退出，/stats 查看统计，/session 查看会话，/session <id> 切换会话，/new 开启新会话。")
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
        if q == "/new":
            sid = new_session_id()
            conv = sid
            print(f"[new session] session_id={sid} | conversation_id={conv}")
            continue
        if q.startswith("/session"):
            parts = q.split(maxsplit=1)
            if len(parts) > 1:
                sid = parts[1].strip()
                conv = sid
                print(f"[resume session] session_id={sid} | conversation_id={conv}")
            else:
                print(f"[session] session_id={sid} | conversation_id={conv}")
            continue
        rid = new_request_id()
        with _spinner(cfg, "正在理解问题…") as sp:
            resp = pipe.handle(
                q, conversation_id=conv, session_id=sid, request_id=rid,
                user_id=args.user_id, progress=sp.on_event,
            )
        print(f"[{resp.intent} | {resp.route_reason} | cache={resp.cache_hit or '-'} | "
              f"request={rid}] {resp.answer}")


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


def cmd_demo(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = _cfg(args)
    if not getattr(args, "db", None):
        cfg.db_path = "data/agentic_demo.sqlite"
    cfg.skills_dir = str(root / "example" / "agentic" / "skills")
    kb = root / "example" / "agentic" / "knowledge"
    pipe = AgenticPipeline(cfg)
    with _spinner(cfg, "演示知识入库中…"):
        rep = pipe.ingestor.ingest_dir(kb, mode="full")
    sid = args.session_id or new_session_id()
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


def cmd_logs(args: argparse.Namespace) -> None:
    cfg = _cfg(args)
    events = get_event_logger().read_events(
        limit=args.limit, name=args.name, run_id=args.run_id,
        session_id=args.session_id, conversation_id=args.conversation_id,
        request_id=args.request_id,
    )
    if args.json:
        print(json.dumps(events, ensure_ascii=False, indent=2))
        return
    for ev in events:
        data = " | ".join(f"{k}={v}" for k, v in ev.get("data", {}).items() if v != "")
        ids = " ".join(
            f"{k}={ev.get(k)}" for k in ("session_id", "conversation_id", "request_id", "run_id")
            if ev.get(k)
        )
        print(f"{ev.get('time', '')} [{ids}] {ev.get('name', '')} | {data}")


def main() -> None:
    args = _build_parser().parse_args()
    {
        "ingest": cmd_ingest, "chat": cmd_chat, "repl": cmd_repl,
        "maintain": cmd_maintain, "skills": cmd_skills, "tables": cmd_tables,
        "stats": cmd_stats, "demo": cmd_demo, "search": cmd_search,
        "benchmark": cmd_benchmark, "evaluate": cmd_evaluate, "logs": cmd_logs,
    }[args.command](args)


if __name__ == "__main__":
    main()
