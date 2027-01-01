# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""命令行入口：python -m src.agentic.retrieval.cli <command>"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore", message=r"invalid escape sequence", category=SyntaxWarning
)

from ..paths import resolve_kat_path
from .benchmark import evaluate_mode, load_beir, run_beir_benchmark
from .store import HybridStore

DEFAULT_DB = Path(resolve_kat_path(None, "db/retrieval.sqlite"))
SAMPLE_DIR = Path(__file__).resolve().parents[3] / "example" / "retrieval"


def _add_db_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=None, help="SQLite 数据库路径")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kat 本地混合检索引擎")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("add", help="入库文档（支持 .txt/.md/.jsonl 或目录）")
    _add_db_arg(s)
    s.add_argument("path", help="文件或目录")
    s.add_argument("--doc-id", help="单文件 doc_id，默认使用文件名")
    s.add_argument("--lang", help="语言标签，如 zh / en / mixed")
    s.add_argument("--chunk-size", type=int, default=400)

    s = sub.add_parser("search", help="执行检索")
    _add_db_arg(s)
    s.add_argument("query")
    s.add_argument("--mode", choices=["hybrid", "fts", "vector"], default="hybrid")
    s.add_argument("--top-k", type=int, default=5)
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("stats", help="查看库统计")
    _add_db_arg(s)

    s = sub.add_parser("demo", help="运行自带中/英/混合样例实测")
    _add_db_arg(s)
    s.add_argument("--chunk-size", type=int, default=400)

    s = sub.add_parser("benchmark", help="运行 BEIR 自动化基准测试")
    _add_db_arg(s)
    s.add_argument("--dataset", default="scifact", help="BEIR 数据集名，如 scifact / nfcorpus")
    s.add_argument("--max-corpus", type=int, default=None)
    s.add_argument("--max-queries", type=int, default=None)
    s.add_argument("--chunk-size", type=int, default=400)
    s.add_argument("--modes", default="fts,vector,hybrid")
    s.add_argument("--skip-ingest", action="store_true", help="复用已入库的数据库，仅重跑评测")
    s.add_argument("--json", action="store_true")
    return p


def _load_files(path: Path, lang: str | None, chunk_size: int) -> list[dict]:
    if path.is_file() and path.suffix == ".jsonl":
        docs = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                obj.setdefault("chunk_size", chunk_size)
                if lang:
                    obj.setdefault("lang", lang)
                docs.append(obj)
        return docs
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    docs = []
    for f in files:
        if not f.is_file() or f.suffix.lower() not in (".txt", ".md", ".markdown"):
            continue
        docs.append(
            {
                "doc_id": f.stem,
                "title": f.stem,
                "text": f.read_text(encoding="utf-8"),
                "source": str(f),
                "lang": lang,
                "chunk_size": chunk_size,
            }
        )
    return docs


def _resolve_db(args: argparse.Namespace, default: Path = DEFAULT_DB) -> str:
    return args.db or str(default)


def cmd_add(args: argparse.Namespace) -> None:
    path = Path(args.path)
    docs = _load_files(path, args.lang, args.chunk_size)
    if args.doc_id and len(docs) == 1:
        docs[0]["doc_id"] = args.doc_id
    if not docs:
        print(f"未找到可入库文档：{path}", file=sys.stderr)
        raise SystemExit(1)
    db = _resolve_db(args)
    with HybridStore(db) as store:
        counts = store.add_documents(docs)
        print(f"已入库 {len(docs)} 篇文档，{sum(counts)} 个切片 -> {db}")


def cmd_search(args: argparse.Namespace) -> None:
    with HybridStore(_resolve_db(args)) as store:
        hits = store.search(args.query, mode=args.mode, top_k=args.top_k)
        if args.json:
            print(json.dumps([h.__dict__ for h in hits], ensure_ascii=False, indent=2))
            return
        print(f"query: {args.query} | mode={args.mode} | top_k={args.top_k}")
        for i, h in enumerate(hits, 1):
            print(
                f"\n[{i}] score={h.score:.5f} doc={h.doc_id} "
                f"fts_rank={h.fts_rank} vec_rank={h.vector_rank}"
            )
            print("    " + h.text.replace("\n", " ")[:240])


def cmd_stats(args: argparse.Namespace) -> None:
    with HybridStore(_resolve_db(args)) as store:
        print(json.dumps(store.stats(), ensure_ascii=False, indent=2))


def cmd_demo(args: argparse.Namespace) -> None:
    docs_path = SAMPLE_DIR / "docs.jsonl"
    queries_path = SAMPLE_DIR / "queries.jsonl"
    docs = [
        json.loads(line)
        for line in docs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = [
        json.loads(line)
        for line in queries_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qrels = {q["query_id"]: {d: 1 for d in q["relevant_docs"]} for q in queries}
    qtexts = {q["query_id"]: q["text"] for q in queries}

    db = args.db or str(Path("data") / "retrieval_demo.sqlite")
    with HybridStore(db, chunk_size=args.chunk_size) as store:
        store.clear()
        counts = store.add_documents(docs)
        print(f"[demo] 入库 {len(docs)} 篇文档 / {sum(counts)} 个切片（中/英/混合）")
        mode_results = {}
        for mode in ("fts", "vector", "hybrid"):
            mode_results[mode] = evaluate_mode(store, qtexts, qrels, mode=mode, top_k=20)
            r = mode_results[mode]
            print(
                f"[demo] {mode:6s} nDCG@10={r['ndcg@10']:.4f} "
                f"Recall@10={r['recall@10']:.4f} MRR@10={r['mrr@10']:.4f} "
                f"latency={r['avg_latency_ms']:.2f}ms"
            )
        print("\n[demo] 样例查询展示 (hybrid):")
        for q in queries[:3]:
            print(f"\nQ: {q['text']}")
            for h in store.search(q["text"], mode="hybrid", top_k=3):
                print(f"  - {h.doc_id} | {h.text[:100].replace(chr(10), ' ')}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    db = args.db or str(Path("data") / f"beir_{args.dataset}.sqlite")
    ds = load_beir(args.dataset, max_corpus=args.max_corpus, max_queries=args.max_queries)
    print(
        f"[benchmark] dataset={ds.name} docs={len(ds.corpus)} "
        f"queries={len(ds.queries)} qrels={len(ds.qrels)}"
    )
    with HybridStore(db, chunk_size=args.chunk_size) as store:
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
                store,
                ds,
                modes=tuple(args.modes.split(",")),
                max_queries=args.max_queries,
                chunk_size=args.chunk_size,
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


def main() -> None:
    args = _build_parser().parse_args()
    {
        "add": cmd_add,
        "search": cmd_search,
        "stats": cmd_stats,
        "demo": cmd_demo,
        "benchmark": cmd_benchmark,
    }[args.command](args)


if __name__ == "__main__":
    main()
