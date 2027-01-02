# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""LSP（Language Server Protocol）轻量客户端与结果格式化。

供 ``LSP`` 内置工具使用：按文件后缀选择语言服务器（经 stdio JSON-RPC 通信），
支持 goToDefinition / findReferences / hover / documentSymbol / workspaceSymbol /
goToImplementation / prepareCallHierarchy / incomingCalls / outgoingCalls。

语言服务器命令映射优先级：``AGENTIC.lsp_servers``（或 ``KAT_AGENTIC_LSP_SERVERS``）> 内置默认表。
默认表：python → ``pyright-langserver --stdio``，typescript/javascript →
``typescript-language-server --stdio``，go → ``gopls``，rust → ``rust-analyzer``。
服务器命令不在 PATH 中时返回可读错误并提示如何配置，不抛异常中断 ReAct 循环。

离线测试可向 ``LspManager`` 注入 ``client_factory(command, root)`` 替换真实子进程客户端。
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

DEFAULT_LSP_SERVERS: dict[str, list[str]] = {
    "python": ["pyright-langserver", "--stdio"],
    "typescript": ["typescript-language-server", "--stdio"],
    "javascript": ["typescript-language-server", "--stdio"],
    "go": ["gopls"],
    "rust": ["rust-analyzer"],
}

_EXT_LANGUAGE: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".go": "go", ".rs": "rust",
}

SYMBOL_KINDS: dict[int, str] = {
    1: "File", 2: "Module", 3: "Namespace", 4: "Package", 5: "Class",
    6: "Method", 7: "Property", 8: "Field", 9: "Constructor", 10: "Enum",
    11: "Interface", 12: "Function", 13: "Variable", 14: "Constant", 15: "String",
    16: "Number", 17: "Boolean", 18: "Array", 19: "Object", 20: "Key",
    21: "Null", 22: "EnumMember", 23: "Struct", 24: "Event", 25: "Operator",
    26: "TypeParameter",
}


class LspError(RuntimeError):
    """LSP 调用失败（服务器不可用、请求超时或返回错误）。"""


def encode_lsp_message(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


def read_lsp_message(stream: Any) -> dict[str, Any] | None:
    """从二进制流读取一条 LSP 消息（Content-Length 分帧）；EOF 返回 None。"""
    headers: dict[str, str] = {}
    while True:
        line = stream.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        key, _, value = line.decode("ascii", errors="replace").partition(":")
        headers[key.strip().lower()] = value.strip()
    try:
        length = int(headers.get("content-length") or 0)
    except ValueError:
        return None
    if length <= 0:
        return None
    body = stream.read(length)
    if not body or len(body) < length:
        return None
    try:
        return json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None


class StdioLspClient:
    """基于 stdio JSON-RPC 的最小 LSP 客户端（initialize + 单文件请求）。"""

    def __init__(self, command: list[str], root: Path, timeout: float = 20.0):
        self.command = [str(c) for c in command]
        self.root = Path(root).expanduser().resolve()
        self.timeout = timeout
        self.proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._seq = 0
        self._opened: dict[str, str] = {}  # path -> 上次打开时的文本内容
        self._reader: threading.Thread | None = None
        self._closed = False

    # ---------- 生命周期 ----------
    def start(self) -> None:
        if self.proc is not None:
            return
        try:
            self.proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=str(self.root),
                bufsize=0,
            )
        except OSError as exc:
            raise LspError(f"启动语言服务器失败（{self.command[0]}）: {exc}") from exc
        self._reader = threading.Thread(
            target=self._read_loop, name="kat-lsp-reader", daemon=True
        )
        self._reader.start()
        self._request("initialize", {
            "processId": None,
            "rootUri": self.root.as_uri(),
            "capabilities": {
                "textDocument": {
                    "hover": {"contentFormat": ["markdown", "plaintext"]},
                    "definition": {}, "references": {}, "documentSymbol": {},
                    "implementation": {}, "callHierarchy": {},
                },
                "workspace": {"symbol": {}},
            },
        })
        self._notify("initialized", {})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                self._notify("exit", {})
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass

    # ---------- 传输 ----------
    def _read_loop(self) -> None:
        stream = self.proc.stdout if self.proc is not None else None
        while stream is not None:
            msg = read_lsp_message(stream)
            if msg is None:
                break
            msg_id = msg.get("id")
            if msg_id is not None and "method" in msg:
                # 服务器发起的请求（如 window/workDoneProgress/create）：回空结果
                try:
                    self._write({"jsonrpc": "2.0", "id": msg_id, "result": None})
                except Exception:  # noqa: BLE001
                    pass
                continue
            if msg_id is None:
                continue
            with self._lock:
                waiter = self._pending.get(int(msg_id))
            if waiter is not None:
                event, box = waiter
                box["msg"] = msg
                event.set()

    def _write(self, payload: dict[str, Any]) -> None:
        proc = self.proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise LspError("语言服务器进程未运行")
        with self._write_lock:
            try:
                proc.stdin.write(encode_lsp_message(payload))
                proc.stdin.flush()
            except OSError as exc:
                raise LspError(f"写入语言服务器失败: {exc}") from exc

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        with self._lock:
            self._seq += 1
            req_id = self._seq
            event = threading.Event()
            box: dict[str, Any] = {}
            self._pending[req_id] = (event, box)
        try:
            self._write({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            if not event.wait(timeout=self.timeout):
                raise LspError(f"LSP 请求超时（{method}，{self.timeout:g}s）")
        finally:
            with self._lock:
                self._pending.pop(req_id, None)
        msg = box.get("msg") or {}
        if "error" in msg:
            err = msg.get("error") or {}
            raise LspError(f"LSP 错误（{method}）: {err.get('message') or err}")
        return msg.get("result")

    # ---------- 高层请求 ----------
    def open_document(self, path: Path) -> None:
        key = str(path)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise LspError(f"无法读取文件 {path}: {exc}") from exc
        uri = path.as_uri()
        language = _EXT_LANGUAGE.get(path.suffix.lower(), "plaintext")
        previous = self._opened.get(key)
        if previous is None:
            self._notify("textDocument/didOpen", {
                "textDocument": {
                    "uri": uri, "languageId": language, "version": 1, "text": text,
                }
            })
        elif previous != text:
            self._notify("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": 2},
                "contentChanges": [{"text": text}],
            })
        self._opened[key] = text

    def request_for_file(self, path: Path, method: str, extra: dict[str, Any]) -> Any:
        self.open_document(path)
        params = {"textDocument": {"uri": path.as_uri()}}
        params.update(extra)
        return self._request(method, params)

    def request_workspace(self, method: str, params: dict[str, Any]) -> Any:
        return self._request(method, params)


class LspManager:
    """按语言懒启动并缓存语言服务器；关闭时统一回收子进程。"""

    def __init__(
        self,
        workspace: str | Path,
        servers: dict[str, list[str]] | None = None,
        *,
        enabled: bool = True,
        client_factory: Callable[[list[str], Path], Any] | None = None,
    ):
        self.workspace = Path(workspace).expanduser().resolve()
        merged = {k: list(v) for k, v in DEFAULT_LSP_SERVERS.items()}
        for lang, cmd in (servers or {}).items():
            if isinstance(cmd, (list, tuple)) and cmd:
                merged[str(lang).lower()] = [str(c) for c in cmd]
        self.servers = merged
        self.enabled = bool(enabled)
        self._client_factory = client_factory or (lambda cmd, root: StdioLspClient(cmd, root))
        self._clients: dict[str, Any] = {}
        self._lock = threading.RLock()

    @staticmethod
    def language_for(path: str | Path) -> str | None:
        return _EXT_LANGUAGE.get(Path(path).suffix.lower())

    def command_for(self, language: str) -> list[str] | None:
        cmd = self.servers.get(str(language).lower())
        if not cmd:
            return None
        exe = shutil.which(cmd[0])
        if not exe:
            return None
        return [exe, *cmd[1:]]

    def client_for(self, path: Path) -> Any:
        if not self.enabled:
            raise LspError("LSP 工具未启用（AGENTIC.lsp_enabled=false）")
        language = self.language_for(path)
        if language is None:
            raise LspError(f"不支持的文件类型: {path.suffix or '(无后缀)'}（支持 python/ts/js/go/rust）")
        with self._lock:
            client = self._clients.get(language)
            if client is not None:
                return client
            cmd = self.command_for(language)
            if cmd is None:
                configured = self.servers.get(language)
                raise LspError(
                    f"未找到 {language} 语言服务器（命令: {' '.join(configured or [])} 不在 PATH 中）；"
                    "请安装对应 language server 或在 AGENTIC.lsp_servers / KAT_AGENTIC_LSP_SERVERS 配置"
                )
            client = self._client_factory(cmd, self.workspace)
            start = getattr(client, "start", None)
            if callable(start):
                start()
            self._clients[language] = client
            return client

    def request(self, path: Path, operation: str, *, line: int, character: int,
                query: str = "") -> Any:
        client = self.client_for(path)
        zero_line = max(0, int(line) - 1)
        zero_char = max(0, int(character) - 1)
        position = {"line": zero_line, "character": zero_char}
        if operation == "goToDefinition":
            return client.request_for_file(path, "textDocument/definition", {"position": position})
        if operation == "findReferences":
            return client.request_for_file(path, "textDocument/references", {
                "position": position, "context": {"includeDeclaration": True},
            })
        if operation == "hover":
            return client.request_for_file(path, "textDocument/hover", {"position": position})
        if operation == "documentSymbol":
            return client.request_for_file(path, "textDocument/documentSymbol", {})
        if operation == "workspaceSymbol":
            return client.request_workspace("workspace/symbol", {"query": str(query or "")})
        if operation == "goToImplementation":
            return client.request_for_file(path, "textDocument/implementation", {"position": position})
        if operation == "prepareCallHierarchy":
            return client.request_for_file(
                path, "textDocument/prepareCallHierarchy", {"position": position}
            )
        raise LspError(f"不支持的 LSP 操作: {operation}")

    def call_hierarchy_request(self, path: Path, method: str, items: Any) -> Any:
        client = self.client_for(path)
        return client.request_workspace(method, {"item": items})

    def set_workspace(self, path: str | Path) -> None:
        """工作目录变化时关闭已启动的语言服务器，下次请求按新根目录重新启动。"""
        self.close()
        self.workspace = Path(path).expanduser().resolve()

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            try:
                closer = getattr(client, "close", None)
                if callable(closer):
                    closer()
            except Exception:  # noqa: BLE001
                pass


def _uri_to_display(uri: str, workspace: Path) -> str:
    text = str(uri or "")
    if text.startswith("file://"):
        parsed = urllib.parse.urlparse(text)
        path = Path(urllib.parse.unquote(parsed.path))
        try:
            return path.relative_to(workspace).as_posix()
        except ValueError:
            return str(path)
    return text


def _format_location(loc: dict[str, Any], workspace: Path) -> str:
    uri = loc.get("uri") or loc.get("targetUri") or ""
    rng = loc.get("range") or loc.get("targetSelectionRange") or loc.get("targetRange") or {}
    start = rng.get("start") or {}
    line = int(start.get("line", 0)) + 1
    col = int(start.get("character", 0)) + 1
    return f"{_uri_to_display(uri, workspace)}:{line}:{col}"


def _hover_text(contents: Any) -> str:
    if isinstance(contents, str):
        return contents
    if isinstance(contents, dict):
        if "value" in contents:
            return str(contents.get("value") or "")
        return json.dumps(contents, ensure_ascii=False, default=str)
    if isinstance(contents, list):
        return "\n".join(_hover_text(item) for item in contents if item)
    return str(contents or "")


def _format_symbols(
    symbols: Any, workspace: Path, indent: int = 0, default_uri: str = ""
) -> list[str]:
    out: list[str] = []
    for sym in symbols or []:
        if not isinstance(sym, dict):
            continue
        name = str(sym.get("name") or "")
        kind = SYMBOL_KINDS.get(int(sym.get("kind") or 0), "Symbol")
        loc = sym.get("location")
        if not isinstance(loc, dict):
            loc = sym
        # DocumentSymbol 不带 uri（文件由请求参数确定），补上当前文件以显示相对路径
        if default_uri and not (loc.get("uri") or loc.get("targetUri")):
            loc = {**loc, "uri": default_uri}
        loc_text = _format_location(loc, workspace) if (loc.get("uri") or loc.get("range")) else ""
        detail = str(sym.get("detail") or "")
        line = f"{'  ' * indent}{kind} {name}"
        if detail:
            line += f" — {detail}"
        if loc_text:
            line += f"  {loc_text}"
        out.append(line)
        children = sym.get("children")
        if isinstance(children, list) and children:
            out.extend(_format_symbols(children, workspace, indent + 1, default_uri=default_uri))
    return out


def format_lsp_result(
    operation: str, result: Any, workspace: str | Path, file_path: str | Path | None = None
) -> str:
    """把 LSP 原始 JSON-RPC 结果格式化为模型可读文本。"""
    ws = Path(workspace).expanduser().resolve()
    if result is None or result == [] or result == {}:
        return "No results."
    if operation in ("goToDefinition", "findReferences", "goToImplementation"):
        items = result if isinstance(result, list) else [result]
        lines = []
        seen: set[str] = set()
        for item in items:
            if isinstance(item, dict):
                loc = item.get("uri") or item.get("targetUri")
                if loc:
                    text = _format_location(item, ws)
                    if text not in seen:
                        seen.add(text)
                        lines.append(text)
        return "\n".join(lines) or "No results."
    if operation == "hover":
        text = _hover_text(result.get("contents") if isinstance(result, dict) else result).strip()
        return text or "No hover information."
    if operation == "documentSymbol":
        default_uri = ""
        if file_path:
            try:
                default_uri = Path(file_path).expanduser().resolve().as_uri()
            except (OSError, ValueError):
                default_uri = ""
        return "\n".join(_format_symbols(result, ws, default_uri=default_uri)) or "No symbols found."
    if operation == "workspaceSymbol":
        return "\n".join(_format_symbols(result, ws)) or "No symbols found."
    if operation == "prepareCallHierarchy":
        items = result if isinstance(result, list) else [result]
        lines = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            kind = SYMBOL_KINDS.get(int(item.get("kind") or 0), "Symbol")
            uri = item.get("uri") or ""
            rng = item.get("selectionRange") or item.get("range") or {}
            start = rng.get("start") or {}
            loc = f"{_uri_to_display(uri, ws)}:{int(start.get('line', 0)) + 1}:{int(start.get('character', 0)) + 1}"
            lines.append(f"{kind} {name}  {loc}")
        return "\n".join(lines) or "No call hierarchy items."
    if operation in ("incomingCalls", "outgoingCalls"):
        lines = []
        for entry in result if isinstance(result, list) else []:
            if not isinstance(entry, dict):
                continue
            peer = entry.get("from") if operation == "incomingCalls" else entry.get("to")
            if not isinstance(peer, dict):
                continue
            name = str(peer.get("name") or "")
            kind = SYMBOL_KINDS.get(int(peer.get("kind") or 0), "Symbol")
            uri = peer.get("uri") or ""
            rng = peer.get("selectionRange") or peer.get("range") or {}
            start = rng.get("start") or {}
            loc = f"{_uri_to_display(uri, ws)}:{int(start.get('line', 0)) + 1}:{int(start.get('character', 0)) + 1}"
            ranges = entry.get("fromRanges") or []
            suffixes = []
            for r in ranges:
                st = (r or {}).get("start") or {}
                suffixes.append(f"L{int(st.get('line', 0)) + 1}:{int(st.get('character', 0)) + 1}")
            suffix = f"  (calls at {', '.join(suffixes)})" if suffixes else ""
            lines.append(f"{kind} {name}  {loc}{suffix}")
        return "\n".join(lines) or "No call hierarchy calls."
    return json.dumps(result, ensure_ascii=False, default=str)[:4000]
