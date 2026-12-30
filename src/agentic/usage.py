# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""模型 token 用量本地账本（参考 Claude Code 按会话记录 usage 的做法）。

每次模型调用完成后追加一行 JSON 到 ``<log_dir>/<session_id>/usage.jsonl``
（关闭 ``log_per_session`` 时写 ``<log_dir>/usage.jsonl``），字段含
session_id / conversation_id / request_id / model / input_tokens /
output_tokens / cache_* / latency_ms / source(api|estimated)。

统计时按 session 读取并合计，可区分 API 精确用量与离线估算用量，
并给出分模型、分请求的明细，无需上传任何数据。
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import AgenticConfig
from .observability import (
    emit,
    get_event_logger,
    get_reporter,
    get_session_context,
    new_session_id,
    safe_session_dir,
)

USAGE_FILENAME = "usage.jsonl"
_LOCK = threading.RLock()


def estimate_tokens(text: str) -> int:
    """中英混合 token 估算：汉字约 1.5 token/字，其余约 0.35 token/字符。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.5 + other * 0.35))


def usage_path(session_id: str, *, cfg: AgenticConfig | None = None) -> Path:
    """返回该 session 的用量账本地文件路径。"""
    base = cfg or get_event_logger().cfg
    base_dir = Path(base.log_dir)
    if base.log_per_session:
        return base_dir / safe_session_dir(session_id) / USAGE_FILENAME
    return base_dir / USAGE_FILENAME


def _resolve_context(
    session_id: str, conversation_id: str, request_id: str, run_id: str,
    cfg: AgenticConfig | None,
) -> tuple[str, str, str, str, AgenticConfig]:
    rep = get_reporter()
    if rep is not None:
        session_id = session_id or rep.session_id
        conversation_id = conversation_id or rep.conversation_id
        request_id = request_id or rep.request_id
        run_id = run_id or rep.run_id
        cfg = cfg or (rep.event_logger.cfg if rep.event_logger is not None else None)
    if not session_id:
        session_id, request_id = get_session_context()
    if not session_id:
        session_id = new_session_id()
    cfg = cfg or get_event_logger().cfg
    conversation_id = conversation_id or session_id
    return session_id, conversation_id, request_id, run_id, cfg


def record_llm_usage(
    *,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int | None = None,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
    latency_ms: float = 0.0,
    phase: str = "main",
    source: str = "api",
    session_id: str = "",
    conversation_id: str = "",
    request_id: str = "",
    run_id: str = "",
    cfg: AgenticConfig | None = None,
) -> dict[str, Any]:
    """追加一条模型调用用量记录，并同步发射 ``llm_usage`` 运行事件。"""
    sid, conv, rid, run, cfg = _resolve_context(
        session_id, conversation_id, request_id, run_id, cfg
    )
    inp = max(0, int(input_tokens or 0))
    out = max(0, int(output_tokens or 0))
    record = {
        "ts": time.time(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "session_id": sid,
        "conversation_id": conv,
        "request_id": rid,
        "run_id": run,
        "model": str(model or "unknown"),
        "phase": str(phase or "main"),
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": int(total_tokens) if total_tokens is not None else inp + out,
        "cache_read_tokens": max(0, int(cache_read_tokens or 0)),
        "cache_creation_tokens": max(0, int(cache_creation_tokens or 0)),
        "latency_ms": round(float(latency_ms or 0.0), 2),
        "source": "estimated" if source == "estimated" else "api",
    }
    if cfg.log_enabled:
        path = usage_path(sid, cfg=cfg)
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    emit(
        "llm_usage",
        message=f"token usage: {record['total_tokens']}",
        model=record["model"],
        phase=record["phase"],
        input_tokens=record["input_tokens"],
        output_tokens=record["output_tokens"],
        total_tokens=record["total_tokens"],
        cache_read_tokens=record["cache_read_tokens"],
        cache_creation_tokens=record["cache_creation_tokens"],
        source=record["source"],
        latency_ms=record["latency_ms"],
    )
    return record


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def load_session_usage(
    session_id: str, *, cfg: AgenticConfig | None = None
) -> list[dict[str, Any]]:
    """读取指定 session 的全部模型调用用量记录。"""
    return _read_jsonl(usage_path(session_id, cfg=cfg))


def load_all_usage(*, cfg: AgenticConfig | None = None) -> list[dict[str, Any]]:
    """汇总所有 session 的用量记录（分会话目录 + 扁平旧文件）。"""
    base = cfg or get_event_logger().cfg
    base_dir = Path(base.log_dir)
    paths: list[Path] = []
    if base_dir.is_dir():
        for child in sorted(base_dir.iterdir()):
            if child.is_dir():
                p = child / USAGE_FILENAME
                if p.is_file():
                    paths.append(p)
        flat = base_dir / USAGE_FILENAME
        if flat.is_file():
            paths.append(flat)
    records: list[dict[str, Any]] = []
    for p in paths:
        records.extend(_read_jsonl(p))
    return sorted(records, key=lambda r: r.get("ts", 0))


def summarize_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """按 Claude Code 风格汇总 token 消耗：总量 + 分模型 + 分请求。"""
    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                 "total_tokens": 0, "cache_read_tokens": 0, "cache_creation_tokens": 0,
                 "api_calls": 0, "estimated_calls": 0}
    )
    by_request: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                 "total_tokens": 0, "models": []}
    )
    totals = {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "api_calls": 0,
        "estimated_calls": 0,
    }
    for r in records:
        model = str(r.get("model") or "unknown")
        inp = int(r.get("input_tokens") or 0)
        out = int(r.get("output_tokens") or 0)
        tok = int(r.get("total_tokens") or (inp + out))
        cache_r = int(r.get("cache_read_tokens") or 0)
        cache_c = int(r.get("cache_creation_tokens") or 0)
        is_api = r.get("source") != "estimated"
        totals["calls"] += 1
        totals["input_tokens"] += inp
        totals["output_tokens"] += out
        totals["total_tokens"] += tok
        totals["cache_read_tokens"] += cache_r
        totals["cache_creation_tokens"] += cache_c
        totals["api_calls" if is_api else "estimated_calls"] += 1

        m = by_model[model]
        m["calls"] += 1
        m["input_tokens"] += inp
        m["output_tokens"] += out
        m["total_tokens"] += tok
        m["cache_read_tokens"] += cache_r
        m["cache_creation_tokens"] += cache_c
        m["api_calls" if is_api else "estimated_calls"] += 1

        rid = str(r.get("request_id") or "-")
        req = by_request[rid]
        req["calls"] += 1
        req["input_tokens"] += inp
        req["output_tokens"] += out
        req["total_tokens"] += tok
        if model not in req["models"]:
            req["models"].append(model)

    return {
        **totals,
        "models": dict(sorted(by_model.items(), key=lambda kv: kv[1]["total_tokens"], reverse=True)),
        "requests": dict(by_request),
        "first_ts": records[0].get("ts") if records else None,
        "last_ts": records[-1].get("ts") if records else None,
    }
