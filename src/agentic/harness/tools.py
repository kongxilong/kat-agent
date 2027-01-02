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
import re
import time
import types as pytypes
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Dict, List, Literal, Mapping, Sequence, Union, get_args, get_origin, get_type_hints

from ..config import AgenticConfig
from ..io_log import record_io
from ..mcp.config import MCP_TOOL_PREFIX
from ..observability import emit, get_reporter
from ..storage import LocalStore

logger = logging.getLogger(__name__)


def strip_mcp_prefix(name: str) -> str:
    """去掉 MCP 工具名开头的 mcp_ 前缀，得到远端真实工具名。"""
    if name.startswith(MCP_TOOL_PREFIX) and len(name) > len(MCP_TOOL_PREFIX):
        return name[len(MCP_TOOL_PREFIX):]
    return name


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    keywords: list[str] = field(default_factory=list)
    fn: Callable[..., Any] | None = None
    # MCP 工具：mcp_client / mcp_endpoint 任一存在时走 MCP 客户端适配器
    mcp_endpoint: str = ""
    mcp_client: Any = None
    mcp_tool_name: str = ""
    mcp_server: str = ""
    # 单次调用超时（秒）；0 表示沿用 cfg.tool_timeout（Bash/Web 等慢工具可单独放宽）
    timeout: float = 0.0

    @property
    def is_mcp(self) -> bool:
        return bool(
            self.mcp_client is not None or self.mcp_endpoint
            or self.mcp_tool_name or self.mcp_server
        )

    @property
    def remote_tool_name(self) -> str:
        """MCP 远端工具真实名称：显式记录优先，否则剥离 mcp_ 前缀。"""
        return self.mcp_tool_name or strip_mcp_prefix(self.name)

    @property
    def exposed_name(self) -> str:
        """对外暴露的工具名（模型 / CLI / list_tools / 权限规则）：MCP 工具用远端原名。

        内部注册键（``self.name``）仍沿用 ``mcp_`` 前缀约定，仅用于内部区分与适配。
        """
        return self.remote_tool_name if self.is_mcp else self.name

    def as_schema(self) -> dict[str, Any]:
        return {
            "name": self.exposed_name,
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
        mcp_client: Any = None,
        mcp_tool_name: str = "",
        mcp_server: str = "",
        timeout: float = 0.0,
    ) -> ToolSpec:
        if parameters is None and fn is not None:
            parameters = _infer_schema(fn)
        spec = ToolSpec(
            name=name, description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            keywords=keywords or [], fn=fn, mcp_endpoint=mcp_endpoint,
            mcp_client=mcp_client, mcp_tool_name=mcp_tool_name, mcp_server=mcp_server,
            timeout=timeout,
        )
        self._tools[name] = spec
        return spec

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def mcp_tool_names(self) -> list[str]:
        """已注册的 MCP 工具对外名（远端原名，不含内部 mcp_ 前缀）。"""
        return [spec.exposed_name for spec in self._tools.values() if spec.is_mcp]

    def tool_names(self) -> list[str]:
        """全部工具的对外名称（本地工具原名，MCP 工具远端原名）。"""
        return [spec.exposed_name for spec in self._tools.values()]

    def register_mcp(
        self,
        name: str,
        description: str,
        endpoint: str = "",
        parameters: dict[str, Any] | None = None,
        keywords: list[str] | None = None,
        *,
        client: Any = None,
        tool_name: str = "",
        server: str = "",
    ) -> ToolSpec:
        """注册远端 MCP 工具。

        ``name`` 可传远端原名（如 ``echo``）或沿用内部约定的 ``mcp_echo``；
        对外暴露名始终是远端原名（``tool_name`` 优先），内部注册键统一为 ``mcp_<远端名>``，
        执行时按远端原名向 MCP Server 发起 ``tools/call``。
        未提供 ``client`` 且 ``endpoint`` 为空时，调用会给出明确错误。
        """
        resolved_tool = tool_name or strip_mcp_prefix(name)
        internal_name = f"{MCP_TOOL_PREFIX}{resolved_tool}"
        return self.register(
            internal_name, description, None, parameters=parameters,
            keywords=keywords, mcp_endpoint=endpoint, mcp_client=client,
            mcp_tool_name=resolved_tool, mcp_server=server,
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

    def _resolve(self, name: str) -> ToolSpec | None:
        """按对外名称（或内部控制名）解析工具，对外名称优先匹配。"""
        spec = self._tools.get(name)
        if spec is not None and spec.exposed_name == name:
            return spec
        for existing in self._tools.values():
            if existing.exposed_name == name:
                return existing
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._resolve(name)

    def has(self, name: str) -> bool:
        return self._resolve(name) is not None

    def list_schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        if names is None:
            return [spec.as_schema() for spec in self._tools.values()]
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for n in names:
            spec = self._resolve(n)
            if spec is not None and spec.name not in seen:
                seen.add(spec.name)
                out.append(spec.as_schema())
        return out

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """校验参数并调用工具，失败时指数退避重试（MCP 业务错误不重试）。"""
        spec = self._resolve(name)
        args = arguments or {}
        if spec is None:
            raise KeyError(f"Tool not registered: {name}")
        name = spec.exposed_name
        self.validate_arguments(spec, args)

        max_retries = self.cfg.tool_retry_max
        backoff = self.cfg.tool_retry_backoff
        t0 = time.perf_counter()
        last_err: Exception | None = None
        is_mcp = spec.is_mcp
        mcp_meta: dict[str, Any] = {}
        if is_mcp:
            mcp_meta = {
                "mcp": True,
                "mcp_server": spec.mcp_server,
                "mcp_remote_tool": spec.remote_tool_name,
                "mcp_endpoint": spec.mcp_endpoint,
            }
        io_in = record_io(
            "tool_before",
            tool=name,
            arguments=args,
            max_retries=max_retries,
            expected_schema=spec.parameters,
            **mcp_meta,
        )
        emit(
            "tool_call_start",
            message=f"执行工具 {name}…",
            tool=name,
            arguments=args,
            max_retries=max_retries,
            io_seq=io_in["seq"],
            io_file=io_in["io_file"],
            **mcp_meta,
        )
        attempts_done = 0
        for attempt in range(1, max_retries + 1):
            attempts_done = attempt
            try:
                result = self._invoke_with_timeout(spec, args)
                latency_ms = (time.perf_counter() - t0) * 1000
                self._audit(spec.exposed_name, args, result, success=True, retries=attempt - 1,
                            latency_ms=latency_ms)
                io_out = record_io(
                    "tool_after",
                    tool=name,
                    ok=True,
                    attempt=attempt,
                    retries=attempt - 1,
                    latency_ms=round(latency_ms, 2),
                    result=result,
                    **mcp_meta,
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
                    **mcp_meta,
                )
                return result
            except Exception as exc:  # noqa: BLE001 - 统一重试策略
                last_err = exc
                retryable = bool(getattr(exc, "retryable", True))
                logger.warning(
                    "Tool %s attempt %d/%d failed: %s", name, attempt, max_retries, exc
                )
                record_io(
                    "tool_error",
                    tool=name,
                    attempt=attempt,
                    max_retries=max_retries,
                    error=str(exc),
                    error_type=type(exc).__name__,
                    retryable=retryable,
                    **mcp_meta,
                    io_seq=io_in["seq"],
                )
                will_retry = attempt < max_retries and retryable
                emit(
                    "tool_call_retry" if will_retry else "tool_call_error",
                    message=f"工具 {name} 第 {attempt}/{max_retries} 次失败",
                    tool=name,
                    attempt=attempt,
                    max_retries=max_retries,
                    error=str(exc),
                    io_seq=io_in["seq"],
                    **mcp_meta,
                )
                if will_retry:
                    time.sleep(backoff * (2 ** (attempt - 1)))
                    continue
                break
        latency_ms = (time.perf_counter() - t0) * 1000
        retries_used = max(attempts_done - 1, 0)
        self._audit(spec.exposed_name, args, f"ERROR: {last_err}", success=False, retries=retries_used,
                    latency_ms=latency_ms)
        emit(
            "tool_call_error",
            message=f"工具 {name} 调用失败",
            tool=name,
            ok=False,
            retries=retries_used,
            latency_ms=round(latency_ms, 2),
            error=str(last_err),
            io_seq=io_in["seq"],
            **mcp_meta,
        )
        raise last_err  # type: ignore[misc]

    @staticmethod
    def validate_arguments(spec: ToolSpec, args: dict[str, Any]) -> None:
        schema = spec.parameters or {}
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        missing = [k for k in required if k not in args or args[k] is None]
        if missing:
            raise ValueError(f"Tool {spec.exposed_name} missing required args: {missing}")
        types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}
        for k, v in args.items():
            if k in props:
                expected = types.get(props[k].get("type"))
                if expected and not isinstance(v, expected):
                    raise ValueError(
                        f"Tool {spec.exposed_name} arg '{k}' expects {props[k].get('type')}, got {type(v).__name__}"
                    )

    def _invoke_with_timeout(self, spec: ToolSpec, args: dict[str, Any]) -> Any:
        """单次工具调用超时控制；超时会触发 call() 中的指数退避重试。"""
        timeout = float(spec.timeout or self.cfg.tool_timeout or 0)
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
        if spec.is_mcp:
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
    """MCP 工具执行适配：剥离 mcp_ 前缀后向对应 MCP Server 发起 tools/call。

    - 优先使用注册时绑定的 ``mcp_client``（MCPManager 自动接入）；
    - 兼容 ``registry.register_mcp(name, desc, endpoint)`` 旧用法：
      endpoint 为 http(s) URL 时按需建立 HTTP 客户端并握手；
    - 未注入客户端且没有可用 endpoint 时明确报错，避免静默返回假结果。
    """
    remote_tool = spec.remote_tool_name
    client = spec.mcp_client
    if client is None and spec.mcp_endpoint:
        if spec.mcp_endpoint.startswith(("http://", "https://")):
            from ..mcp.client import HttpMCPClient

            with HttpMCPClient(spec.mcp_endpoint, timeout=30.0) as ephemeral:
                ephemeral.initialize()
                return ephemeral.call_tool_text(remote_tool, args)
        raise NotImplementedError(
            f"MCP adapter for tool '{spec.name}' requires an injected mcp_client "
            f"(endpoint={spec.mcp_endpoint}). 请通过 AGENTIC.mcp.servers 配置或 "
            "registry.register_mcp(..., client=...) 注入 MCP 客户端。"
        )
    if client is None:
        raise NotImplementedError(
            f"MCP adapter not configured for tool '{spec.name}' at {spec.mcp_endpoint or '<none>'}. "
            "Configure AGENTIC.mcp.servers or register an MCP client."
        )
    return client.call_tool_text(remote_tool, args)


_PY_TO_JSON = {
    str: "string", int: "integer", float: "number",
    bool: "boolean", dict: "object", list: "array",
}
_DOC_PARAM_RE = re.compile(r"^(?:-\s*)?(\w+)\s*(?:\([^)]*\))?\s*[:：]\s*(.+)$")
_DOC_ARGS_HEADER_RE = re.compile(r"^(Args|Arguments|Parameters|参数)\s*[:：]?\s*$")
_DOC_NEXT_SECTION_RE = re.compile(
    r"^(Returns|Raises|Yields|Examples|Notes|See Also|返回|异常|示例|注意)\s*[:：]?\s*$"
)


def _split_top_level(text: str) -> list[str]:
    """按顶层逗号切分（忽略 [] () 引号内部），用于解析泛型字符串注解。"""
    parts: list[str] = []
    depth = 0
    quote = ""
    buf: list[str] = []
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch in "[(":
            depth += 1
            buf.append(ch)
        elif ch in "])":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _string_annotation_schema(raw: str) -> dict[str, Any]:
    """解析字符串化注解（PEP 563 / 前向引用）为简版 JSON Schema。"""
    text = raw.strip().strip("'\"")
    low = text.lower()
    if low in ("none", "nonetype"):
        return {"type": "string"}
    if low.startswith("optional[") and text.endswith("]"):
        return _string_annotation_schema(text[len("optional["):-1])
    if low.startswith("annotated[") and text.endswith("]"):
        parts = _split_top_level(text[len("annotated["):-1])
        schema = _string_annotation_schema(parts[0]) if parts else {"type": "string"}
        for meta in parts[1:]:
            m = meta.strip().strip("'\"")
            if m and not m.startswith(("Field", "field")):
                schema.setdefault("description", m)
        return schema
    if low.startswith("literal[") and text.endswith("]"):
        values = [v.strip().strip("'\"") for v in _split_top_level(text[len("literal["):-1])]
        return {"type": "string", "enum": values}
    if low.startswith(("list[", "sequence[", "tuple[", "set[")) and text.endswith("]"):
        items = _split_top_level(text[text.index("[") + 1:-1])
        schema: dict[str, Any] = {"type": "array"}
        if items:
            schema["items"] = _string_annotation_schema(items[0])
        return schema
    if low.startswith(("dict[", "mapping[")):
        return {"type": "object"}
    if "|" in text:
        for part in text.split("|"):
            if part.strip().lower() not in ("none", "nonetype"):
                return _string_annotation_schema(part)
    simple = {
        "str": "string", "int": "integer", "float": "number", "bool": "boolean",
        "dict": "object", "list": "array", "any": "string",
        "list[str]": "array",
    }
    return {"type": simple.get(low, "string")}


def _annotation_schema(ann: Any) -> dict[str, Any]:
    """把类型注解转为 JSON Schema 片段（支持 Annotated/Optional/Literal/容器）。"""
    if ann is inspect.Parameter.empty or ann is Any:
        return {"type": "string"}
    if isinstance(ann, str):
        return _string_annotation_schema(ann)
    origin = get_origin(ann)
    if origin is Annotated:
        args = get_args(ann)
        schema = _annotation_schema(args[0]) if args else {"type": "string"}
        for meta in args[1:]:
            if isinstance(meta, str) and meta.strip():
                schema.setdefault("description", meta.strip())
        return schema
    if origin is Literal:
        values = list(get_args(ann))
        schema = {"type": "string"}
        if values:
            jtype = _PY_TO_JSON.get(type(values[0]))
            if jtype:
                schema["type"] = jtype
            schema["enum"] = values
        return schema
    if origin in (Union, pytypes.UnionType):
        args = [a for a in get_args(ann) if a is not type(None)]
        return _annotation_schema(args[0]) if args else {"type": "string"}
    if origin in (list, List, Sequence, tuple, set, frozenset):
        args = get_args(ann)
        schema = {"type": "array"}
        if args:
            schema["items"] = _annotation_schema(args[0])
        return schema
    if origin in (dict, Dict, Mapping):
        return {"type": "object"}
    jtype = _PY_TO_JSON.get(ann)
    if jtype:
        return {"type": jtype}
    return {"type": "string"}


def _parse_docstring_params(doc: str) -> dict[str, str]:
    """从 docstring 解析参数说明，支持 Google 风格 Args: 与 Sphinx :param:。"""
    if not doc:
        return {}
    out: dict[str, str] = {}
    for m in re.finditer(r":param\s+\w+\s+(\w+)\s*:\s*(.+)", doc):
        out[m.group(1).strip()] = m.group(2).strip()
    lines = doc.splitlines()
    in_args = False
    cur: str | None = None
    for line in lines:
        stripped = line.strip()
        if _DOC_ARGS_HEADER_RE.match(stripped):
            in_args = True
            cur = None
            continue
        if not in_args:
            continue
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            in_args = False
            cur = None
            if _DOC_NEXT_SECTION_RE.match(stripped):
                continue
            continue
        m = _DOC_PARAM_RE.match(stripped)
        if m:
            cur = m.group(1)
            out[cur] = m.group(2).strip()
        elif cur:
            out[cur] = (out[cur] + " " + stripped).strip()
    return out


def _safe_type_hints(fn: Callable[..., Any]) -> dict[str, Any]:
    try:
        return get_type_hints(fn, include_extras=True)
    except Exception:  # noqa: BLE001 - 无法解析时回退原始注解
        return {}


def _infer_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """从函数签名、类型注解与 docstring 推断 JSON Schema（兼容 PEP 563 字符串注解）。

    参数描述来源优先级：``Annotated[T, "desc"]`` 元数据 > docstring 参数说明；
    支持 Optional/Union/Annotated/Literal/list/dict 等常见注解，并标记 required/default。
    """
    sig = inspect.signature(fn)
    hints = _safe_type_hints(fn)
    doc = inspect.getdoc(fn) or ""
    doc_params = _parse_docstring_params(doc)
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        ann = hints.get(pname, param.annotation)
        prop = _annotation_schema(ann)
        if param.default is not inspect.Parameter.empty and param.default is not None:
            prop["default"] = param.default
        desc = doc_params.get(pname, "")
        if desc and not prop.get("description"):
            prop["description"] = desc
        props[pname] = prop
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


def make_tool_result(data: Any) -> str:
    """统一工具返回为可序列化字符串，便于 LLM 消费与缓存。"""
    if isinstance(data, str):
        return data
    return json.dumps(data, ensure_ascii=False, default=str)
