#!/usr/bin/env python3
# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""初始化工程所需的 SQLite 数据库（首次使用 / 升级 / 重建）。

工程运行时各 Store 首次构造也会自动建表；本脚本用于首次拉取代码后一次性显式建好：

- 主库 ``AGENTIC.db_path``（默认 ``~/.kat/db/agentic.sqlite``）：
  业务表 + Redis mock 缓存表 + 检索底座表（documents/chunks/FTS5/sqlite-vec）。
- 本地追踪库 ``AGENTIC.langsmith.db_path``（默认 ``~/.kat/logs/langsmith_traces.sqlite``）：``runs`` 表。

脚本幂等，可重复执行；``--reset`` 会先删除已有库文件（含 -wal/-shm）再重建，**会清空数据**。

用法示例：

    .venv/bin/python scripts/init_db.py
    .venv/bin/python scripts/init_db.py --json
    .venv/bin/python scripts/init_db.py --db-path ~/.kat/db/demo.sqlite --dim 512
    .venv/bin/python scripts/init_db.py --retrieval-db ~/.kat/db/retrieval.sqlite
    .venv/bin/python scripts/init_db.py --reset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agentic.config import AgenticConfig  # noqa: E402
from src.agentic.storage.init_db import format_init_summary, init_databases  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="init_db.py",
        description="初始化 Kat Agentic 的 SQLite 数据库（幂等；--reset 清空重建）",
    )
    p.add_argument("--conf", default=None, help="配置文件路径（默认 ~/.kat/conf.yaml）")
    p.add_argument("--db-path", default=None, help="覆盖主库路径（默认 AGENTIC.db_path）")
    p.add_argument("--dim", type=int, default=None, help="向量维度（默认 AGENTIC.embed_dim=512）")
    p.add_argument("--trace-db", default=None, help="覆盖 LangSmith 追踪库路径（默认 AGENTIC.langsmith.db_path）")
    p.add_argument("--no-trace", action="store_true", help="不创建/升级追踪库")
    p.add_argument("--retrieval-db", default=None, help="额外创建独立检索库（HybridStore 单库模式）")
    p.add_argument("--reset", action="store_true", help="先删除已有库文件（含 -wal/-shm）再重建，会清空数据")
    p.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = AgenticConfig.load(args.conf) if args.conf else AgenticConfig.load()
    result = init_databases(
        cfg,
        db_path=args.db_path,
        dim=args.dim,
        trace_db_path=args.trace_db,
        with_trace=not args.no_trace,
        retrieval_db_path=args.retrieval_db,
        reset=args.reset,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for line in format_init_summary(result):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
