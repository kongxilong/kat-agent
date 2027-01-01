# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""本地优先的 LangSmith 兼容可观测：采集 LangChain/LangGraph Run 树并在本地查看。

设计原则（数据不出本机）：
- 默认 ``mode=local``：通过 LangChain BaseCallbackHandler 采集 chain / llm / tool
  的 Run 树，按 LangSmith 的 Run 数据模型（run_id / parent_run_id / run_type /
  inputs / outputs / error / latency_ms / tokens / 会话标识）落本地 SQLite；
- 可选 ``mode=self_hosted``：额外通过官方 ``langsmith.Client`` 转发到**本机或内网**
  自托管 LangSmith（默认 ``http://localhost:1984``），并强制校验端点非云端；
- 可选 ``mode=off``：关闭采集。

本地查看方式：
- CLI：``traces`` / ``/traces`` 查看 Run 树，``traces --serve`` 启动本地 Web UI；
- 数据文件默认 ``~/.kat/logs/langsmith_traces.sqlite``，可直接用 sqlite3 查询或导出 JSON。
"""

from __future__ import annotations

import contextlib
import contextvars
import ipaddress
import json
import logging
import os
import signal
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import parse_qs, urlparse

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage

from .db_log import wrap_sqlite_connection
from .paths import resolve_kat_path

logger = logging.getLogger(__name__)

TraceMode = Literal["local", "self_hosted", "off"]
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


@dataclass
class LangSmithConfig:
    enabled: bool = True
    mode: TraceMode = "local"
    endpoint: str = "http://localhost:1984"  # 自托管 LangSmith 本地地址，绝不默认指向云端
    api_key: str = ""
    project: str = "kat-agentic"
    db_path: str = field(
        default_factory=lambda: resolve_kat_path(None, "logs/langsmith_traces.sqlite")
    )
    tags: list[str] = field(default_factory=list)
    max_payload_chars: int = 6000
    allow_cloud: bool = False  # 默认禁止上传云端；显式开启才允许外部端点

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None = None) -> "LangSmithConfig":
        data = data or {}
        env = os.environ

        def _bool(name: str, default: bool) -> bool:
            raw = env.get(name)
            return default if raw is None else str(raw).strip().lower() in ("1", "true", "yes", "on")

        raw_tags = env.get("KAT_AGENTIC_LANGSMITH_TAGS", data.get("tags", []))
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        elif isinstance(raw_tags, (list, tuple)):
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        else:
            tags = []

        mode = str(env.get("KAT_AGENTIC_LANGSMITH_MODE") or data.get("mode") or "local")
        if mode not in ("local", "self_hosted", "off"):
            mode = "local"
        return cls(
            enabled=_bool("KAT_AGENTIC_LANGSMITH_ENABLED", bool(data.get("enabled", True))),
            mode=mode,  # type: ignore[arg-type]
            endpoint=str(env.get("KAT_AGENTIC_LANGSMITH_ENDPOINT") or data.get("endpoint")
                         or "http://localhost:1984"),
            api_key=str(env.get("KAT_AGENTIC_LANGSMITH_API_KEY") or data.get("api_key") or ""),
            project=str(env.get("KAT_AGENTIC_LANGSMITH_PROJECT") or data.get("project")
                        or "kat-agentic"),
            db_path=resolve_kat_path(
                env.get("KAT_AGENTIC_LANGSMITH_DB_PATH") or data.get("db_path"),
                "logs/langsmith_traces.sqlite",
            ),
            tags=tags,
            max_payload_chars=int(env.get("KAT_AGENTIC_LANGSMITH_MAX_PAYLOAD_CHARS")
                                  or data.get("max_payload_chars") or 6000),
            allow_cloud=_bool("KAT_AGENTIC_LANGSMITH_ALLOW_CLOUD",
                              bool(data.get("allow_cloud", False))),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "endpoint": self.endpoint,
            "project": self.project,
            "db_path": self.db_path,
            "tags": list(self.tags),
            "allow_cloud": self.allow_cloud,
        }


def assert_local_endpoint(endpoint: str, allow_cloud: bool = False) -> str:
    """校验 LangSmith 端点为本地/内网地址；阻止意外把数据上传到云端。"""
    parsed = urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"无效的 LangSmith 端点: {endpoint}")
    local = host in _LOCAL_HOSTS or host.endswith(".localhost") or host.endswith(".local")
    if not local:
        try:
            local = ipaddress.ip_address(host).is_private
        except ValueError:
            local = False
    if not local and not allow_cloud:
        raise ValueError(
            f"拒绝向云端端点 {endpoint} 上传追踪数据；本地可观测请使用 "
            "http://localhost:1984（自托管 LangSmith）或 mode=local。"
            "如确需上传云端，须显式设置 allow_cloud: true。"
        )
    return endpoint


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _dump(value: Any, limit: int = 6000) -> str:
    """安全序列化为 JSON 字符串，超长截断，避免大 payload 撑爆本地库。"""
    try:
        if isinstance(value, BaseMessage):
            value = {"type": value.type, "content": value.content}
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


class LocalTraceStore:
    """LangSmith 兼容 Run 表的本地 SQLite 存储。"""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    parent_run_id TEXT DEFAULT '',
                    name TEXT NOT NULL,
                    run_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    start_time TEXT NOT NULL,
                    end_time TEXT DEFAULT '',
                    latency_ms REAL DEFAULT 0,
                    inputs TEXT DEFAULT '{}',
                    outputs TEXT DEFAULT '{}',
                    error TEXT DEFAULT '',
                    serialized TEXT DEFAULT '{}',
                    tags TEXT DEFAULT '[]',
                    metadata TEXT DEFAULT '{}',
                    session_id TEXT DEFAULT '',
                    conversation_id TEXT DEFAULT '',
                    request_id TEXT DEFAULT '',
                    user_id TEXT DEFAULT '',
                    project TEXT DEFAULT '',
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_runs_start ON runs(start_time DESC)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id, request_id)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_runs_parent ON runs(parent_run_id)")

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=10.0)
        con.row_factory = sqlite3.Row
        return wrap_sqlite_connection(con, db="traces", db_path=str(self.db_path))

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        for key in ("inputs", "outputs", "serialized", "tags", "metadata"):
            try:
                out[key] = json.loads(out.get(key) or ("[]" if key in ("tags",) else "{}"))
            except (TypeError, ValueError):
                pass
        return out

    def create_run(self, run_id: str, *, name: str, run_type: str,
                   start_time: str | None = None, **fields: Any) -> None:
        cols = {
            "run_id": run_id, "name": name, "run_type": run_type,
            "start_time": start_time or _now_iso(),
        }
        for k, v in fields.items():
            if k in ("inputs", "outputs", "serialized", "tags", "metadata"):
                cols[k] = _dump(v)
            elif k in ("parent_run_id", "status", "end_time", "error", "session_id",
                       "conversation_id", "request_id", "user_id", "project"):
                cols[k] = str(v or "")
            elif k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                cols[k] = int(v or 0)
            elif k == "latency_ms":
                cols[k] = float(v or 0)
        keys = list(cols)
        sql = (
            f"INSERT OR REPLACE INTO runs ({', '.join(keys)}) "
            f"VALUES ({', '.join('?' for _ in keys)})"
        )
        with self._lock, self._connect() as con:
            con.execute(sql, [cols[k] for k in keys])

    def finish_run(self, run_id: str, *, status: str, outputs: Any = None,
                   error: str = "", latency_ms: float = 0.0,
                   token_usage: dict[str, int] | None = None) -> None:
        usage = token_usage or {}
        with self._lock, self._connect() as con:
            con.execute(
                """
                UPDATE runs SET status=?, end_time=?, outputs=?, error=?, latency_ms=?,
                    prompt_tokens=?, completion_tokens=?, total_tokens=?
                WHERE run_id=?
                """,
                (
                    status, _now_iso(), _dump(outputs or {}), str(error or ""),
                    round(float(latency_ms), 2),
                    int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                    int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
                    int(usage.get("total_tokens") or 0),
                    run_id,
                ),
            )

    def list_runs(
        self, *, limit: int = 50, session_id: str = "", request_id: str = "",
        run_type: str = "", name: str = "",
    ) -> list[dict[str, Any]]:
        clauses, params = [], []
        if session_id:
            clauses.append("session_id=?"); params.append(session_id)
        if request_id:
            clauses.append("request_id=?"); params.append(request_id)
        if run_type:
            clauses.append("run_type=?"); params.append(run_type)
        if name:
            clauses.append("name LIKE ?"); params.append(f"%{name}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM runs {where} ORDER BY start_time DESC LIMIT ?"
        params.append(int(limit))
        with self._lock, self._connect() as con:
            return [self._row_to_dict(r) for r in con.execute(sql, params)]

    @staticmethod
    def _annotate_tree(
        node: dict[str, Any], trace_id: str,
        counters: dict[str, int] | None = None,
        seq: list[int] | None = None,
    ) -> dict[str, Any]:
        """为每个 Run 补充 trace_id / 调用序号 / 本地毫秒时间 / 模型与层标识。"""
        counters = counters if counters is not None else {}
        seq = seq if seq is not None else [0]
        node["trace_id"] = trace_id
        seq[0] += 1
        node["seq"] = seq[0]
        rt = str(node.get("run_type") or "")
        counters[rt] = counters.get(rt, 0) + 1
        node["call_index"] = counters[rt]
        node["step"] = _extract_step(node)
        node["model_name"] = _extract_model_name(node)
        node["span_layer"] = _extract_span_layer(node)
        node["start_local"] = _local_time(str(node.get("start_time") or ""))
        node["end_local"] = _local_time(str(node.get("end_time") or ""))
        children = node.get("children") or []
        children.sort(key=lambda c: str(c.get("start_time") or ""))
        for child in children:
            LocalTraceStore._annotate_tree(child, trace_id, counters, seq)
        return node

    @staticmethod
    def _trace_root_id(run_id: str, rows: list[dict[str, Any]]) -> str:
        by_id = {r["run_id"]: r for r in rows}
        cur, seen = run_id, set()
        while cur in by_id and cur not in seen:
            seen.add(cur)
            parent = str(by_id[cur].get("parent_run_id") or "")
            if not parent or parent not in by_id:
                return cur
            cur = parent
        return run_id

    @staticmethod
    def _assemble_forest(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """把按 start_time 升序返回的扁平 Run 列表组装成 parent -> children 字典。"""
        by_id: dict[str, dict[str, Any]] = {
            r["run_id"]: {**r, "children": []} for r in rows
        }
        for r in rows:
            pid = str(r.get("parent_run_id") or "")
            parent = by_id.get(pid)
            if pid and parent is not None and pid != r["run_id"]:
                parent["children"].append(by_id[r["run_id"]])
        return by_id

    def _rows_for_tree(
        self, con: sqlite3.Connection, root_ids: list[str]
    ) -> list[dict[str, Any]]:
        """单次递归 CTE 查出若干 root 的完整子树，替代逐棵树的全表扫描。"""
        ids = [str(rid) for rid in root_ids if rid]
        if not ids:
            return []
        placeholders = ", ".join("?" for _ in ids)
        sql = f"""
            WITH RECURSIVE tree(run_id) AS (
                SELECT run_id FROM runs WHERE run_id IN ({placeholders})
                UNION
                SELECT r.run_id FROM runs r
                JOIN tree t ON r.parent_run_id = t.run_id
            )
            SELECT r.* FROM runs r
            JOIN tree t ON r.run_id = t.run_id
            ORDER BY r.start_time ASC
        """
        return [self._row_to_dict(r) for r in con.execute(sql, ids)]

    def _trace_root_of(self, con: sqlite3.Connection, run_id: str) -> str | None:
        """沿 parent_run_id 向上找到 trace 根节点；run 不存在时返回 None。"""
        sql = """
            WITH RECURSIVE up(run_id, parent_run_id, depth) AS (
                SELECT run_id, parent_run_id, 0 FROM runs WHERE run_id=?
                UNION ALL
                SELECT r.run_id, r.parent_run_id, up.depth + 1
                FROM runs r JOIN up ON r.run_id = up.parent_run_id
                WHERE up.depth < 200
            )
            SELECT run_id FROM up ORDER BY depth DESC LIMIT 1
        """
        row = con.execute(sql, (run_id,)).fetchone()
        return str(row[0]) if row is not None else None

    def get_run_tree(self, run_id: str) -> dict[str, Any] | None:
        """以 run_id 为根返回其向下子树（trace_id 标注为所属完整 Trace 的根节点）。"""
        with self._lock, self._connect() as con:
            trace_root = self._trace_root_of(con, run_id)
            if trace_root is None:
                return None
            rows = self._rows_for_tree(con, [run_id])
        by_id = self._assemble_forest(rows)
        node = by_id.get(run_id)
        if node is None:
            return None
        return self._annotate_tree(node, trace_root)

    def trace_by_run(self, run_id: str) -> list[dict[str, Any]]:
        """按任意 run_id 定位其所属的完整 Trace 树（用于页面点击 run/trace 追踪）。"""
        with self._lock, self._connect() as con:
            trace_root = self._trace_root_of(con, run_id)
        if trace_root is None:
            return []
        tree = self.get_run_tree(trace_root)
        return [tree] if tree else []

    def root_trees(self, *, limit: int = 5, session_id: str = "",
                   request_id: str = "") -> list[dict[str, Any]]:
        """返回最近 ``limit`` 个顶层 Trace 树。

        只查根 Run（无父节点或父节点已不存在），再用一次递归 CTE 批量取这些根
        的子树，避免旧实现「取 10000 条 + 每棵树一次全表扫描」导致的加载缓慢。
        """
        limit = max(0, int(limit))
        if limit == 0:
            return []
        clauses = [
            "(r.parent_run_id = '' OR r.parent_run_id IS NULL OR NOT EXISTS ("
            "SELECT 1 FROM runs p WHERE p.run_id = r.parent_run_id))"
        ]
        params: list[Any] = []
        if session_id:
            clauses.append("r.session_id = ?")
            params.append(session_id)
        if request_id:
            clauses.append("r.request_id = ?")
            params.append(request_id)
        params.append(limit)
        roots_sql = (
            f"SELECT r.run_id FROM runs r WHERE {' AND '.join(clauses)} "
            "ORDER BY r.start_time DESC LIMIT ?"
        )
        with self._lock, self._connect() as con:
            root_ids = [str(r[0]) for r in con.execute(roots_sql, params)]
            rows = self._rows_for_tree(con, root_ids)
        by_id = self._assemble_forest(rows)
        out: list[dict[str, Any]] = []
        for rid in root_ids:
            node = by_id.get(rid)
            if node is not None:
                out.append(self._annotate_tree(node, rid))
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as con:
            total = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            by_type = {r[0]: r[1] for r in con.execute(
                "SELECT run_type, COUNT(*) FROM runs GROUP BY run_type"
            )}
            by_status = {r[0]: r[1] for r in con.execute(
                "SELECT status, COUNT(*) FROM runs GROUP BY status"
            )}
            sessions = con.execute("SELECT COUNT(DISTINCT session_id) FROM runs").fetchone()[0]
            latest = con.execute("SELECT MAX(start_time) FROM runs").fetchone()[0]
        return {
            "total_runs": total, "by_type": by_type, "by_status": by_status,
            "sessions": sessions, "latest": latest, "db_path": str(self.db_path),
        }

    def prune(self, keep_days: int = 7) -> int:
        cutoff = time.time() - max(1, keep_days) * 86400
        with self._lock, self._connect() as con:
            cur = con.execute("DELETE FROM runs WHERE start_time < ?", (_iso_from_ts(cutoff),))
            return cur.rowcount


def _iso_from_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds")


def _local_time(value: str) -> str:
    """把 ISO 时间转成「本地时间 HH:MM:SS.mmm」（毫秒级），便于区分同一次请求内的调用。"""
    if not value:
        return ""
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%H:%M:%S.%f")[:-3]
    except ValueError:
        return str(value)


def _extract_model_name(node: dict[str, Any]) -> str:
    """从 metadata / serialized / span 名称中提取模型名，让 LLM 调用具备区分度。"""
    for key in ("model_name", "model", "ls_model_name"):
        meta = node.get("metadata")
        if isinstance(meta, dict) and meta.get(key):
            return str(meta[key])
    ser = node.get("serialized")
    if isinstance(ser, dict):
        kwargs = ser.get("kwargs")
        if isinstance(kwargs, dict):
            for key in ("model_name", "model", "model_id"):
                if kwargs.get(key):
                    return str(kwargs[key])
    name = str(node.get("name") or "")
    if node.get("run_type") == "llm" and name and name not in ("llm", "chat_model"):
        return name
    return ""


def _extract_step(node: dict[str, Any]) -> int:
    meta = node.get("metadata")
    if isinstance(meta, dict) and meta.get("langgraph_step") is not None:
        try:
            return int(meta["langgraph_step"])
        except (TypeError, ValueError):
            pass
    return 0


def _extract_span_layer(node: dict[str, Any]) -> str:
    """区分 runtime 显式 span（llm_span）与 LangChain 回调 span，避免误判为重复调用。"""
    meta = node.get("metadata")
    if isinstance(meta, dict):
        if meta.get("span_layer"):
            return str(meta["span_layer"])
        if any(k.startswith("langgraph_") for k in meta):
            return "langchain"
    ser = node.get("serialized")
    if isinstance(ser, dict) and ("lc" in ser or ser.get("id")):
        return "langchain"
    return "runtime"


def _extract_tokens(outputs: Any) -> dict[str, int]:
    if not isinstance(outputs, dict):
        return {}
    for key in ("llm_output", "usage_metadata", "response_metadata"):
        val = outputs.get(key)
        if isinstance(val, dict):
            usage = val.get("token_usage") or val.get("usage") or val
            if any(k in usage for k in ("total_tokens", "prompt_tokens", "completion_tokens",
                                        "input_tokens", "output_tokens")):
                return {k: int(v) for k, v in usage.items() if isinstance(v, (int, float))}
    return {}


class LangSmithTraceCallback(BaseCallbackHandler):
    """LangChain/LangGraph 回调：把 Run 树写入本地 LangSmith 兼容存储。"""

    def __init__(self, cfg: LangSmithConfig | None = None,
                 store: LocalTraceStore | None = None):
        self.cfg = cfg or LangSmithConfig.from_dict()
        self.store = store or LocalTraceStore(self.cfg.db_path)
        self.raises_error = False  # 观测失败不应影响主链路
        self._starts: dict[str, float] = {}
        self._lock = threading.RLock()
        self._active_chain: contextvars.ContextVar[list[str]] = contextvars.ContextVar(
            "kat_langsmith_active_chain", default=[]
        )

    def current_chain_run_id(self) -> str:
        stack = self._active_chain.get()
        return stack[-1] if stack else ""

    @contextlib.contextmanager
    def llm_span(self, name: str, inputs: Any):
        """为非 LangChain Runnable 的自研 ChatModel 显式记录 llm Run。"""
        rid = uuid.uuid4().hex
        self._start(rid, name=name, run_type="llm", inputs=inputs,
                    parent_run_id=self.current_chain_run_id(),
                    metadata={"span_layer": "runtime"})
        span: dict[str, Any] = {"outputs": {}, "error": "", "status": "success"}
        try:
            yield span
        except Exception as exc:
            span["status"] = "error"
            span["error"] = str(exc)
            raise
        finally:
            self._end(rid, outputs=span.get("outputs") or {},
                      status=span.get("status", "success"), error=span.get("error", ""))

    def _context_ids(self) -> dict[str, str]:
        try:
            from .observability import get_reporter
            rep = get_reporter()
        except Exception:  # pragma: no cover
            rep = None
        return {
            "session_id": getattr(rep, "session_id", "") or "",
            "conversation_id": getattr(rep, "conversation_id", "") or "",
            "request_id": getattr(rep, "request_id", "") or "",
            "user_id": getattr(rep, "user_id", "") or "",
        }

    def _start(
        self, run_id: uuid.UUID | str, *, name: str, run_type: str,
        inputs: Any, parent_run_id: uuid.UUID | str | None = None,
        serialized: dict[str, Any] | None = None,
        tags: list[str] | None = None, metadata: dict[str, Any] | None = None,
    ) -> None:
        rid = str(run_id)
        with self._lock:
            self._starts[rid] = time.perf_counter()
            if run_type == "chain":
                self._active_chain.set([*self._active_chain.get(), rid])
        meta = metadata or {}
        if run_type == "chain" and meta.get("langgraph_node"):
            name = f"chain:{meta['langgraph_node']}"
        try:
            self.store.create_run(
                rid,
                parent_run_id=str(parent_run_id or ""),
                name=name or run_type,
                run_type=run_type,
                inputs=inputs,
                serialized=serialized or {},
                tags=(tags or []) + list(self.cfg.tags),
                metadata=metadata or {},
                project=self.cfg.project,
                **self._context_ids(),
            )
        except Exception as exc:  # pragma: no cover
            logger.debug("local trace start failed: %s", exc)

    def _end(
        self, run_id: uuid.UUID | str, *, outputs: Any = None,
        status: str = "success", error: str = "",
    ) -> None:
        rid = str(run_id)
        with self._lock:
            t0 = self._starts.pop(rid, None)
            stack = self._active_chain.get()
            if stack and stack[-1] == rid:
                self._active_chain.set(stack[:-1])
        latency = (time.perf_counter() - t0) * 1000 if t0 is not None else 0.0
        try:
            self.store.finish_run(
                rid, status=status, outputs=outputs, error=error,
                latency_ms=latency, token_usage=_extract_tokens(outputs),
            )
        except Exception as exc:  # pragma: no cover
            logger.debug("local trace end failed: %s", exc)

    @staticmethod
    def _name(serialized: dict[str, Any] | None, default: str) -> str:
        if not serialized:
            return default
        name = serialized.get("name")
        if name:
            return str(name)
        sid = serialized.get("id")
        if isinstance(sid, list) and sid:
            return str(sid[0])
        return default

    # LangChain 回调入口
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                       tags=None, metadata=None, **kwargs):
        self._start(run_id, name=self._name(serialized, "chain"), run_type="chain",
                    inputs=inputs, parent_run_id=parent_run_id, serialized=serialized,
                    tags=tags, metadata=metadata)

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, outputs=outputs)

    def on_chain_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, status="error", error=str(error))

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None,
                     tags=None, metadata=None, **kwargs):
        self._start(run_id, name=self._name(serialized, "llm"), run_type="llm",
                    inputs={"prompts": prompts}, parent_run_id=parent_run_id,
                    serialized=serialized, tags=tags, metadata=metadata)

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None,
                            tags=None, metadata=None, **kwargs):
        self._start(run_id, name=self._name(serialized, "chat_model"), run_type="llm",
                    inputs={"messages": [[_dump(m) for m in group] for group in messages]},
                    parent_run_id=parent_run_id, serialized=serialized,
                    tags=tags, metadata=metadata)

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        data: dict[str, Any] = {}
        try:
            data["generations"] = [
                [getattr(g, "text", str(g)) for g in group]
                for group in response.generations
            ]
        except Exception:
            data["response"] = str(response)
        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            data["llm_output"] = llm_output
        self._end(run_id, outputs=data)

    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, status="error", error=str(error))

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None,
                      tags=None, metadata=None, inputs=None, **kwargs):
        self._start(run_id, name=self._name(serialized, "tool"), run_type="tool",
                    inputs=inputs if inputs is not None else {"input_str": input_str},
                    parent_run_id=parent_run_id, serialized=serialized,
                    tags=tags, metadata=metadata)

    def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, outputs={"output": output})

    def on_tool_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, status="error", error=str(error))

    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None,
                           tags=None, metadata=None, **kwargs):
        self._start(run_id, name=self._name(serialized, "retriever"), run_type="retriever",
                    inputs={"query": query}, parent_run_id=parent_run_id,
                    serialized=serialized, tags=tags, metadata=metadata)

    def on_retriever_end(self, documents, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, outputs={"documents": [_dump(d) for d in (documents or [])]})

    def on_retriever_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self._end(run_id, status="error", error=str(error))


def build_callbacks(
    cfg: LangSmithConfig | None = None,
    local_callback: LangSmithTraceCallback | None = None,
) -> list[BaseCallbackHandler]:
    """按配置返回本地采集器 + 可选的自托管 LangSmith 官方 Tracer。"""
    cfg = cfg or LangSmithConfig.from_dict()
    if not cfg.enabled or cfg.mode == "off":
        return []
    callbacks: list[BaseCallbackHandler] = [local_callback or LangSmithTraceCallback(cfg)]
    if cfg.mode == "self_hosted":
        try:
            assert_local_endpoint(cfg.endpoint, cfg.allow_cloud)
            from langchain_core.tracers import LangChainTracer
            from langsmith import Client

            client = Client(
                api_url=cfg.endpoint,
                api_key=cfg.api_key or "local",
                auto_batch_tracing=False,
            )
            callbacks.append(LangChainTracer(client=client, project_name=cfg.project,
                                             tags=cfg.tags))
        except Exception as exc:  # noqa: BLE001 - 远端不可用时本地追踪仍有效
            logger.warning("自托管 LangSmith 不可用，仅保留本地追踪: %s", exc)
    return callbacks


# ---------------- 本地 Web UI ----------------

_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Kat Agentic · 本地 LangSmith Traces</title>
<style>
:root{--bg:#0e1117;--card:#161b22;--fg:#e6edf3;--dim:#8b949e;--line:#30363d;--accent:#58a6ff;--ok:#3fb950;--err:#f85149;--tool:#d2a8ff;--warn:#d29922}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:14px 20px;border-bottom:1px solid var(--line)}
h1{font-size:15px;margin:0 8px 0 0;color:var(--accent)}
input,select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 10px}
button{background:#238636;color:#fff;border:0;border-radius:6px;padding:6px 12px;cursor:pointer}
button.ghost{background:#21262d;color:var(--fg)}
main{padding:16px 20px}
.run{border:1px solid var(--line);border-left:3px solid var(--line);border-radius:6px;background:var(--card);margin:6px 0;padding:8px 12px}
.run.llm{border-left-color:var(--accent)}.run.tool{border-left-color:var(--tool)}
.run.retriever{border-left-color:var(--ok)}.run.error{border-left-color:var(--err)}
.head{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.badge{font-size:11px;border-radius:4px;padding:1px 6px;background:#21262d;color:var(--accent)}
.badge.tool{color:var(--tool)}.badge.llm{color:#79c0ff}.badge.retriever{color:var(--ok)}.badge.error{color:var(--err)}
.name{font-weight:600}.dim{color:var(--dim)}
.tag{font-size:11px;color:var(--dim);background:#21262d;border-radius:4px;padding:1px 6px}
.tag.layer{color:var(--warn)}
.ms{color:var(--ok);font-variant-numeric:tabular-nums}
.time{color:var(--dim);font-variant-numeric:tabular-nums}
.tokens{color:var(--warn);font-variant-numeric:tabular-nums}
.ids{display:flex;gap:6px 14px;align-items:flex-start;flex-wrap:wrap;margin-top:4px;font-size:11px;color:var(--dim);word-break:break-all;line-height:1.6}
.ids a{color:var(--accent);cursor:pointer;text-decoration:none}
.ids a:hover{text-decoration:underline}
pre{margin:8px 0 0;padding:8px;background:#0d1117;border:1px solid var(--line);border-radius:4px;
white-space:pre-wrap;word-break:break-all;max-height:260px;overflow:auto;color:var(--dim)}
details{margin-top:6px} summary{cursor:pointer;color:var(--accent)}
</style></head><body>
<header><h1>Kat Agentic · 本地 Traces（数据不出本机）</h1>
<input id="sid" placeholder="session_id">
<input id="rid" placeholder="request_id">
<input id="tid" placeholder="trace / run_id">
<select id="type"><option value="">全部类型</option><option value="llm">llm</option><option value="tool">tool</option><option value="chain">chain</option><option value="retriever">retriever</option></select>
<select id="limit"><option value="5" selected>最近 5 个请求</option><option value="10">最近 10 个请求</option><option value="20">最近 20 个请求</option><option value="50">最近 50 个请求</option></select>
<button onclick="load()">刷新</button><button class="ghost" onclick="clearFilters()">清空</button>
<span class="dim" id="stats"></span></header>
<main id="rows"></main>
<script>
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function clearFilters(){sid.value='';rid.value='';tid.value='';type.value='';load();}
function focusTrace(id){tid.value=id;rid.value='';load();}
function filterTree(n,t){
 if(!t)return n;
 const kids=(n.children||[]).map(c=>filterTree(c,t)).filter(Boolean);
 return (n.run_type===t||kids.length)?{...n,children:kids}:null;
}
function countNodes(list){return list.reduce((a,n)=>a+1+countNodes(n.children||[]),0);}
async function load(){
 const p=new URLSearchParams({limit:limit.value});
 if(sid.value)p.set('session_id',sid.value);
 if(rid.value)p.set('request_id',rid.value);
 if(tid.value)p.set('run_id',tid.value);
 const [s,r]=await Promise.all([fetch('/api/stats').then(x=>x.json()),fetch('/api/runs?'+p).then(x=>x.json())]);
 const shown=type.value?r.map(t=>filterTree(t,type.value)).filter(Boolean):r;
 document.getElementById('stats').textContent=
   `总 Run ${s.total_runs} · 会话 ${s.sessions} · 当前显示 ${countNodes(shown)} 个 Run · 库 ${s.db_path}`;
 const box=document.getElementById('rows'); box.innerHTML='';
 if(!shown.length){box.innerHTML='<div class="dim">暂无追踪数据，先在终端提问一次。</div>';return;}
 for(const tree of shown) box.appendChild(render(tree,0));
}
function render(n,depth){
 const d=document.createElement('div');
 d.className='run '+esc(n.run_type||'')+(n.status==='error'?' error':'');
 d.style.marginLeft=(depth*18)+'px';
 const cls='badge '+(n.run_type==='tool'?'tool':n.run_type==='llm'?'llm':n.run_type==='retriever'?'retriever':'')+(n.status==='error'?' error':'');
 const label=(n.model_name&&n.model_name!==n.name)?`${esc(n.name)} · ${esc(n.model_name)}`:esc(n.name);
 const tags=[];
 if(n.call_index)tags.push(`<span class="tag" title="同类型第 ${n.call_index} 次调用">#${n.call_index}</span>`);
 if(n.step)tags.push(`<span class="tag" title="LangGraph step">step ${n.step}</span>`);
 if(n.span_layer==='runtime')tags.push('<span class="tag layer" title="runtime 显式 span，与 LangChain 回调同属一次模型调用">runtime</span>');
 if(n.total_tokens>0)tags.push(`<span class="tokens">${n.total_tokens} tok</span>`);
 const trace=n.trace_id||n.run_id||'';
 d.innerHTML=`<div class="head"><span class="${cls}">${esc(n.run_type)}</span>
 <span class="name">${label}</span>${tags.join('')}
 <span class="ms">${esc(n.latency_ms)}ms</span>
 <span class="time" title="本地开始时间（毫秒级）">${esc(n.start_local||n.start_time||'')}</span>
 <span class="dim">${esc(n.status)}</span></div>
 <div class="ids">
 <span>trace=<a onclick="focusTrace('${esc(trace)}')">${esc(trace||'-')}</a></span>
 <span>run=<a onclick="focusTrace('${esc(n.run_id||'')}')">${esc(n.run_id||'-')}</a></span>
 ${n.parent_run_id?`<span>parent=${esc(n.parent_run_id)}</span>`:''}
 <span title="同一请求内所有 Run 共享 session_id / request_id">session=${esc(n.session_id||'-')} req=${esc(n.request_id||'-')}</span>
 </div>`;
 if(n.error){const e=document.createElement('div');e.style.color='var(--err)';e.textContent=n.error;d.appendChild(e);}
 const det=document.createElement('details');det.innerHTML='<summary>inputs / outputs / 元数据</summary>';
 const pre=document.createElement('pre');
 pre.textContent=[
   '开始时间: '+(n.start_time||'')+(n.start_local?'  (本地 '+n.start_local+')':''),
   '结束时间: '+(n.end_time||'')+(n.end_local?'  (本地 '+n.end_local+')':''),
   '耗时: '+n.latency_ms+'ms  tokens: '+(n.total_tokens||0),
   'trace_id: '+(n.trace_id||''),
   'run_id: '+(n.run_id||''),
   'parent_run_id: '+(n.parent_run_id||''),
   'session_id: '+(n.session_id||'')+'  request_id: '+(n.request_id||''),
   'model_name: '+(n.model_name||'-')+'  span_layer: '+(n.span_layer||'-')+'  step: '+(n.step||0),
   'inputs: '+JSON.stringify(n.inputs,null,2),
   'outputs: '+JSON.stringify(n.outputs,null,2),
   ...(n.metadata&&Object.keys(n.metadata).length?['metadata: '+JSON.stringify(n.metadata,null,2)]:[])
 ].join('\\n');
 det.appendChild(pre);d.appendChild(det);
 for(const c of (n.children||[])) d.appendChild(render(c,depth+1));
 return d;
}
for(const id of ['sid','rid','tid']){document.getElementById(id).addEventListener('keydown',e=>{if(e.key==='Enter')load()});}
type.addEventListener('change',load);limit.addEventListener('change',load);
load();
</script></body></html>"""


def serve_local_ui(cfg: LangSmithConfig | None = None, *, host: str = "127.0.0.1",
                   port: int = 1985) -> None:
    """启动本地只读 Trace Web UI（仅绑定 127.0.0.1，数据不上传）。"""
    cfg = cfg or LangSmithConfig.from_dict()
    store = LocalTraceStore(cfg.db_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("trace ui: " + fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(200, _HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            try:
                if parsed.path == "/api/stats":
                    data = store.stats()
                elif parsed.path == "/api/runs":
                    run_id = (qs.get("run_id") or [""])[0]
                    if run_id:
                        data = store.trace_by_run(run_id)
                    else:
                        data = store.root_trees(
                            limit=int((qs.get("limit") or ["5"])[0]),
                            session_id=(qs.get("session_id") or [""])[0],
                            request_id=(qs.get("request_id") or [""])[0],
                        )
                elif parsed.path.startswith("/api/run/"):
                    data = store.get_run_tree(parsed.path.rsplit("/", 1)[-1]) or {}
                else:
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"),
                           "application/json; charset=utf-8")
            except Exception as exc:  # pragma: no cover
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"),
                           "application/json; charset=utf-8")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"本地 LangSmith Trace UI: http://{host}:{port}  (Ctrl+C 停止)")
    print(f"Trace SQLite: {store.db_path}")

    # 宿主（如 AgentRuntime 的 InterruptController）可能接管 SIGINT 且只置位事件、
    # 不抛出 KeyboardInterrupt；此时 serve_forever() 会忽略 Ctrl+C 而卡死。
    # 这里临时接管 SIGINT：第一次按 Ctrl+C 优雅 shutdown，连续第二次则强制中断。
    stop_requested = threading.Event()
    prev_handler: Any = None
    installed = False

    def _on_sigint(signum: int, frame: Any) -> None:
        if not stop_requested.is_set():
            stop_requested.set()
            # shutdown() 必须在 serve_forever() 之外的线程调用，否则死锁
            threading.Thread(target=server.shutdown, daemon=True).start()
            return
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        try:
            prev_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_sigint)
            installed = True
        except (ValueError, OSError):  # pragma: no cover - 非主线程/受限环境
            installed = False

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if installed:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal.SIGINT, prev_handler)
        server.server_close()
        print("本地 Trace UI 已停止（输入 exit 退出会话）")


def format_tree(node: dict[str, Any], *, depth: int = 0,
                max_chars: int = 220) -> list[str]:
    """把 Run 树格式化为终端可读文本（含唯一 run_id、trace_id 与毫秒级时间）。"""
    pad = "  " * depth
    name = str(node.get("name") or "")
    model = str(node.get("model_name") or "")
    if model and model != name:
        name = f"{name} · {model}"
    extras = []
    if node.get("call_index"):
        extras.append(f"#{node['call_index']}")
    if node.get("step"):
        extras.append(f"step={node['step']}")
    if node.get("span_layer") == "runtime":
        extras.append("runtime")
    head = (f"{pad}- [{node.get('run_type', '')}/{node.get('status', '')}] "
            f"{name} {node.get('latency_ms', 0)}ms")
    if node.get("start_local"):
        head += f" @{node['start_local']}"
    if extras:
        head += " " + " ".join(extras)
    ids = []
    if node.get("trace_id") or node.get("run_id"):
        ids.append(f"trace={node.get('trace_id') or node.get('run_id')}")
        if node.get("run_id"):
            ids.append(f"run={node['run_id']}")
    if node.get("session_id"):
        ids.append(f"session={node['session_id']} request={node.get('request_id', '')}")
    if ids:
        head += " | " + " ".join(ids)
    lines = [head]
    if node.get("error"):
        lines.append(f"{pad}  ERROR: {node['error']}")
    for c in node.get("children") or []:
        lines.extend(format_tree(c, depth=depth + 1, max_chars=max_chars))
    return lines
