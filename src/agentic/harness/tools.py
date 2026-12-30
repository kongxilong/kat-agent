# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""本地 Tool 注册中心与统一调用器。

设计要点：
- 通过 @register_tool 注册本地 Python 函数，自动从类型注解/JSON Schema 校验参数；
- 统一本地 Tool 与 MCP Tool 的调用契约（name/description/parameters/call）；
- 指数退避重试 + 可选 Fallback；每次调用写 tool_audit 表；
- 不做运行时自动生成代码，也不做周期性 tool 校验增强。
"""

from __future__ import annotations

import contextvars
import inspect
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import AgenticConfig
from ..io_log import record_io
from ..observability import emit, get_reporter
from ..storage import LocalStore

logger = logging.getLogger(__name__)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    keywords: list[str] = field(default_factory=list)
    fn: Callable[..., Any] | None = None
    # MCP 工具预留：mcp_endpoint 不为空时走 MCP 客户端适配器
    mcp_endpoint: str = ""

    def as_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "keywords": self.keywords,
        }


class ToolRegistry:
    def __init__(self, cfg: AgenticConfig | None = None, store: LocalStore | None = None):
        self.cfg = cfg or AgenticConfig.load()
        self.store = store
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        fn: Callable[..., Any] | None = None,
        *,
        parameters: dict[str, Any] | None = None,
        keywords: list[str] | None = None,
        mcp_endpoint: str = "",
    ) -> ToolSpec:
        if parameters is None and fn is not None:
            parameters = _infer_schema(fn)
        spec = ToolSpec(
            name=name, description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            keywords=keywords or [], fn=fn, mcp_endpoint=mcp_endpoint,
        )
        self._tools[name] = spec
        return spec

    def register_mcp(self, name: str, description: str, endpoint: str,
                     parameters: dict[str, Any] | None = None,
                     keywords: list[str] | None = None) -> ToolSpec:
        """注册远端 MCP 工具；实际调用通过 mcp_adapter 钩子接入，未配置时给出明确错误。"""
        return self.register(
            name, description, None, parameters=parameters,
            keywords=keywords, mcp_endpoint=endpoint,
        )

    def decorator(self, name: str | None = None, description: str = "",
                  keywords: list[str] | None = None):
        """用法：@registry.tool(name='...', description='...', keywords=[...])"""
        def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(
                name or fn.__name__, description or (fn.__doc__ or "").strip(),
                fn, keywords=keywords,
            )
            return fn
        return wrap

    tool = decorator

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        chosen = names if names is not None else list(self._tools)
        return [self._tools[n].as_schema() for n in chosen if n in self._tools]

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """校验参数并调用工具，失败时指数退避重试。"""
        spec = self._tools.get(name)
        args = arguments or {}
        if spec is None:
            raise KeyError(f"Tool not registered: {name}")
        self.validate_arguments(spec, args)

        max_retries = self.cfg.tool_retry_max
        backoff = self.cfg.tool_retry_backoff
        t0 = time.perf_counter()
        last_err: Exception | None = None
        io_in = record_io(
            "tool_before",
            tool=name,
            arguments=args,
            max_retries=max_retries,
            expected_schema=spec.parameters,
        )
        emit(
            "tool_call_start",
            message=f"执行工具 {name}…",
            tool=name,
            arguments=args,
            max_retries=max_retries,
            io_seq=io_in["seq"],
            io_file=io_in["io_file"],
        )
        for attempt in range(1, max_retries + 1):
            try:
                result = self._invoke_with_timeout(spec, args)
                latency_ms = (time.perf_counter() - t0) * 1000
                self._audit(spec.name, args, result, success=True, retries=attempt - 1,
                            latency_ms=latency_ms)
                io_out = record_io(
                    "tool_after",
                    tool=name,
                    ok=True,
                    attempt=attempt,
                    retries=attempt - 1,
                    latency_ms=round(latency_ms, 2),
                    result=result,
                    io_seq=io_in["seq"],
                )
                emit(
                    "tool_call_end",
                    message=f"工具 {name} 完成",
                    tool=name,
                    ok=True,
                    attempt=attempt,
                    retries=attempt - 1,
                    latency_ms=round(latency_ms, 2),
                    result=result,
                    io_seq=io_out["seq"],
                )
                return result
            except Exception as exc:  # noqa: BLE001 - 统一重试策略
                last_err = exc
                logger.warning("Tool %s attempt %d/%d failed: %s", name, attempt, max_retries, exc)
                record_io(
                    "tool_error",
                    tool=name,
                    attempt=attempt,
                    max_retries=max_retries,
                    error=str(exc),
                    error_type=type(exc).__name__,
                    io_seq=io_in["seq"],
                )
                emit(
                    "tool_call_retry" if attempt < max_retries else "tool_call_error",
                    message=f"工具 {name} 第 {attempt}/{max_retries} 次失败",
                    tool=name,
                    attempt=attempt,
                    max_retries=max_retries,
                    error=str(exc),
                    io_seq=io_in["seq"],
                )
                if attempt < max_retries:
                    time.sleep(backoff * (2 ** (attempt - 1)))
        latency_ms = (time.perf_counter() - t0) * 1000
        self._audit(spec.name, args, f"ERROR: {last_err}", success=False, retries=max_retries - 1,
                    latency_ms=latency_ms)
        emit(
            "tool_call_error",
            message=f"工具 {name} 调用失败",
            tool=name,
            ok=False,
            retries=max_retries - 1,
            latency_ms=round(latency_ms, 2),
            error=str(last_err),
            io_seq=io_in["seq"],
        )
        raise last_err  # type: ignore[misc]

    @staticmethod
    def validate_arguments(spec: ToolSpec, args: dict[str, Any]) -> None:
        schema = spec.parameters or {}
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        missing = [k for k in required if k not in args or args[k] is None]
        if missing:
            raise ValueError(f"Tool {spec.name} missing required args: {missing}")
        types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}
        for k, v in args.items():
            if k in props:
                expected = types.get(props[k].get("type"))
                if expected and not isinstance(v, expected):
                    raise ValueError(
                        f"Tool {spec.name} arg '{k}' expects {props[k].get('type')}, got {type(v).__name__}"
                    )

    def _invoke_with_timeout(self, spec: ToolSpec, args: dict[str, Any]) -> Any:
        """单次工具调用超时控制；超时会触发 call() 中的指数退避重试。"""
        timeout = float(self.cfg.tool_timeout or 0)
        if timeout <= 0:
            return self._invoke(spec, args)
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            # 超时隔离线程不继承 ContextVar，显式复制以保留 run_id / EventReporter
            future = pool.submit(contextvars.copy_context().run, self._invoke, spec, args)
            try:
                return future.result(timeout=timeout)
            except FuturesTimeoutError as exc:
                future.cancel()
                raise TimeoutError(
                    f"Tool {spec.name} timed out after {timeout}s"
                ) from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _invoke(self, spec: ToolSpec, args: dict[str, Any]) -> Any:
        if spec.mcp_endpoint:
            return mcp_adapter(spec, args)
        if spec.fn is None:
            raise RuntimeError(f"Tool {spec.name} has neither local fn nor mcp_endpoint")
        result = spec.fn(**args)
        if inspect.isawaitable(result):
            import asyncio
            return asyncio.run(result)
        return result

    def _audit(self, name: str, args: dict[str, Any], result: Any,
               *, success: bool, retries: int, latency_ms: float) -> None:
        if self.store is None:
            return
        try:
            rep = get_reporter()
            self.store.log_tool_call(
                name, args, result, success=success,
                retries=retries, latency_ms=latency_ms,
                session_id=rep.session_id if rep else "",
                conversation_id=rep.conversation_id if rep else "",
                request_id=rep.request_id if rep else "",
            )
        except Exception as exc:  # pragma: no cover
            logger.debug("tool audit failed: %s", exc)


def mcp_adapter(spec: ToolSpec, args: dict[str, Any]) -> Any:
    """MCP 工具统一调用预留钩子。

    接入真实 MCP Server 时，可在此用 mcp SDK 连接 spec.mcp_endpoint 并调用 tools/call。
    默认是明确报错，避免静默返回假结果。
    """
    raise NotImplementedError(
        f"MCP adapter not configured for tool '{spec.name}' at {spec.mcp_endpoint}. "
        "Implement mcp_adapter() or register a local tool."
    )


def _infer_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """从函数签名与类型注解推断简易 JSON Schema（兼容 PEP 563 字符串注解）。"""
    sig = inspect.signature(fn)
    py_to_json = {
        str: "string", int: "integer", float: "number",
        bool: "boolean", dict: "object", list: "array",
    }
    name_to_json = {v.__name__: k for v, k in py_to_json.items()}
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname == "self":
            continue
        ann = param.annotation
        if ann is inspect.Parameter.empty:
            jtype = "string"
        elif isinstance(ann, str):
            jtype = name_to_json.get(ann.strip().lower(), "string")
        else:
            jtype = py_to_json.get(ann, "string")
        prop: dict[str, Any] = {"type": jtype}
        if param.default is not inspect.Parameter.empty and param.default is not None:
            prop["default"] = param.default
        props[pname] = prop
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


def make_tool_result(data: Any) -> str:
    """统一工具返回为可序列化字符串，便于 LLM 消费与缓存。"""
    if isinstance(data, str):
        return data
    return json.dumps(data, ensure_ascii=False, default=str)
