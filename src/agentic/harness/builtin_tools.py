# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Claude Code 风格内置工具（对齐 Claude 内置工具能力）。

覆盖范围：
- 文件与代码：``Read``（含图片多模态读取） / ``Write`` / ``Edit`` / ``Glob`` / ``Grep`` /
  ``NotebookEdit`` / ``LSP``
- 命令执行：``Bash``（可选操作系统级沙箱）/ ``BashOutput`` / ``KillShell`` / ``Monitor``
- 联网：``WebFetch`` / ``WebSearch``
- 任务清单：``TaskCreate`` / ``TaskGet`` / ``TaskList`` / ``TaskUpdate``（含 ``TodoWrite`` 兼容）
- 交互提问：``AskUserQuestion``
- 编排与规划：``Agent``（子代理）/ ``EnterPlanMode`` / ``ExitPlanMode`` / ``ToolSearch`` /
  ``Workflow`` / ``Artifact`` / ``EnterWorktree`` / ``ExitWorktree`` /
  ``CronCreate`` / ``CronDelete`` / ``CronList``

约定：
- 文件类工具以 ``workspace`` 为工作根目录（默认进程当前目录，可用
  ``cfg.workspace`` / ``KAT_AGENTIC_WORKSPACE`` 覆盖），支持相对路径与绝对路径；
- 工具错误统一返回 ``Error: ...`` 文本（不抛异常），避免触发 ToolRegistry 的重试；
- 通过 ``Read`` 读过的文件会记录在工具集状态中，``Edit`` / ``NotebookEdit`` 与覆盖已有文件的
  ``Write`` 需要先 ``Read``（对齐 Claude Code 的 read-before-edit 约束）；
- 任务清单在本工具集实例内共享，``TodoWrite`` 与 ``TaskCreate/Get/List/Update`` 共用同一份数据；
- 只读工具名见 ``BUILTIN_READ_ONLY_TOOLS``，权限层默认自动放行；写文件 / 执行命令 /
  联网工具默认需审批（与 Claude Code 权限模型一致）；
- 扩展编排工具（Agent / 规划模式 / Worktree / Cron / Monitor / Workflow / Artifact / LSP /
  NotebookEdit / ToolSearch）在 ``advanced_tools.py`` 中实现，由 ``register_builtin_tools`` 一并注册。
"""

from __future__ import annotations

import atexit
import contextvars
import fnmatch
import glob as _globlib
import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from ..prompts import prompt_loader
from .builtin_names import (
    ADVANCED_TOOL_NAMES,
    BASE_TOOL_NAMES,
    BUILTIN_READ_ONLY_TOOLS,
    BUILTIN_TOOL_NAMES,
)
from .sandbox import build_sandbox_command

_SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env",
    "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "dist", "build", ".tox", ".idea", ".next", ".cache", "site-packages",
}

_TYPE_GLOBS: dict[str, list[str]] = {
    "py": ["*.py", "*.pyi"], "python": ["*.py", "*.pyi"],
    "js": ["*.js", "*.jsx", "*.mjs", "*.cjs"], "javascript": ["*.js", "*.jsx", "*.mjs", "*.cjs"],
    "jsx": ["*.jsx"], "ts": ["*.ts", "*.mts", "*.cts"], "typescript": ["*.ts", "*.tsx"],
    "tsx": ["*.tsx"],
    "go": ["*.go"], "rust": ["*.rs"], "rs": ["*.rs"],
    "java": ["*.java"], "kotlin": ["*.kt", "*.kts"], "kt": ["*.kt", "*.kts"],
    "c": ["*.c", "*.h"], "cpp": ["*.cpp", "*.cc", "*.cxx", "*.hpp", "*.hh", "*.h"],
    "c++": ["*.cpp", "*.cc", "*.cxx", "*.hpp", "*.hh", "*.h"],
    "csharp": ["*.cs"], "cs": ["*.cs"], "ruby": ["*.rb"], "rb": ["*.rb"],
    "php": ["*.php"], "swift": ["*.swift"], "scala": ["*.scala"],
    "md": ["*.md", "*.markdown"], "markdown": ["*.md", "*.markdown"],
    "json": ["*.json"], "yaml": ["*.yaml", "*.yml"], "yml": ["*.yaml", "*.yml"],
    "toml": ["*.toml"], "ini": ["*.ini", "*.cfg", "*.conf"],
    "xml": ["*.xml"], "html": ["*.html", "*.htm"], "css": ["*.css", "*.scss", "*.sass", "*.less"],
    "sh": ["*.sh", "*.bash", "*.zsh"], "bash": ["*.sh", "*.bash"], "shell": ["*.sh", "*.bash", "*.zsh"],
    "sql": ["*.sql"], "txt": ["*.txt"], "text": ["*.txt"],
    "vue": ["*.vue"], "svelte": ["*.svelte"], "proto": ["*.proto"],
    "dockerfile": ["Dockerfile", "Dockerfile.*"], "make": ["Makefile", "*.mk"],
}

_MAX_GREP_FILE_BYTES = 2_000_000
_MAX_FETCH_BYTES = 2_000_000
_MAX_OUTPUT_DEFAULT = 30_000
_MAX_IMAGE_BYTES = 5_000_000
_IMAGE_MIME: dict[str, str] = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}


@dataclass
class FetchedPage:
    """WebFetch 注入式抓取结果（便于离线测试 / 自定义网络层）。"""

    content_type: str = ""
    body: bytes = b""


class TaskStore:
    """进程内任务清单存储（Task* 与 TodoWrite 共用）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._next_id = 1

    def create(self, subject: str, description: str = "", active_form: str = "",
               metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            tid = str(self._next_id)
            self._next_id += 1
            task = {
                "id": tid,
                "subject": subject,
                "description": description,
                "activeForm": active_form,
                "status": "pending",
                "owner": "",
                "blocks": [],
                "blockedBy": [],
                "metadata": dict(metadata or {}),
            }
            self._tasks[tid] = task
            return dict(task)

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(str(task_id))
            return dict(task) if task else None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = sorted(self._tasks, key=lambda x: (len(x), x))
            return [dict(self._tasks[i]) for i in ids]

    def update(self, task_id: str, **changes: Any) -> tuple[dict[str, Any] | None, str]:
        with self._lock:
            tid = str(task_id)
            task = self._tasks.get(tid)
            if task is None:
                return None, f"Task not found: {tid}"
            status = changes.get("status")
            if status == "deleted":
                self._tasks.pop(tid, None)
                for other in self._tasks.values():
                    other["blocks"] = [x for x in other["blocks"] if x != tid]
                    other["blockedBy"] = [x for x in other["blockedBy"] if x != tid]
                return task, "deleted"
            if status is not None:
                if status not in ("pending", "in_progress", "completed"):
                    return None, f"Invalid status: {status} (expected pending/in_progress/completed/deleted)"
                task["status"] = status
            for field_name in ("subject", "description", "activeForm", "owner"):
                if changes.get(field_name) is not None:
                    task[field_name] = changes[field_name]
            if isinstance(changes.get("metadata"), dict):
                task["metadata"].update(changes["metadata"])
            for other_id in changes.get("addBlocks") or []:
                oid = str(other_id)
                if oid in self._tasks and oid != tid:
                    if oid not in task["blocks"]:
                        task["blocks"].append(oid)
                    if tid not in self._tasks[oid]["blockedBy"]:
                        self._tasks[oid]["blockedBy"].append(tid)
            for blocker_id in changes.get("addBlockedBy") or []:
                bid = str(blocker_id)
                if bid in self._tasks and bid != tid:
                    if bid not in task["blockedBy"]:
                        task["blockedBy"].append(bid)
                    if tid not in self._tasks[bid]["blocks"]:
                        self._tasks[bid]["blocks"].append(tid)
            return dict(task), "updated"

    def replace_todos(self, todos: list[dict[str, Any]]) -> tuple[list[dict[str, Any]] | None, str]:
        """TodoWrite 语义：用新清单整体替换当前任务列表。"""
        for item in todos:
            if not isinstance(item, dict) or not str(item.get("content", "")).strip():
                return None, "Each todo must be an object with non-empty 'content'"
            if item.get("status") not in ("pending", "in_progress", "completed"):
                return None, (
                    f"Invalid todo status: {item.get('status')} "
                    "(expected pending/in_progress/completed)"
                )
        with self._lock:
            self._tasks.clear()
            self._next_id = 1
            created: list[dict[str, Any]] = []
            for item in todos:
                tid = str(self._next_id)
                self._next_id += 1
                task = {
                    "id": tid,
                    "subject": str(item["content"]).strip(),
                    "description": "",
                    "activeForm": str(item.get("activeForm") or ""),
                    "status": item["status"],
                    "owner": "",
                    "blocks": [],
                    "blockedBy": [],
                    "metadata": {},
                }
                self._tasks[tid] = task
                created.append(dict(task))
            return created, "replaced"


# 子代理嵌套深度：ContextVar 会随 ToolRegistry 的 copy_context() 传入超时隔离线程，
# 避免"每次工具调用都在新线程里、threading.local 读不到外层深度"导致递归保护失效。
_SUBAGENT_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "kat_subagent_depth", default=0
)


@dataclass
class _BuiltinState:
    workspace: Path
    tasks: TaskStore = field(default_factory=TaskStore)
    read_files: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)
    ask_user: Callable[[list[dict[str, Any]]], Any] | None = None
    summarize: Callable[[str, str], str] | None = None
    fetcher: Callable[[str, float], Any] | None = None
    searcher: Callable[[str, int], list[dict[str, Any]]] | None = None
    web_timeout: float = 20.0
    web_search_limit: int = 8
    max_read_lines: int = 2000
    max_read_line_chars: int = 2000
    max_bash_output_chars: int = _MAX_OUTPUT_DEFAULT
    max_fetch_chars_for_llm: int = 40_000
    max_fetch_return_chars: int = 20_000
    shells: dict[str, "_BgShell"] = field(default_factory=dict)
    shell_seq: int = 0
    shells_lock: threading.Lock = field(default_factory=threading.Lock)
    atexit_registered: bool = False
    # --- 扩展能力（0.1.0.26）---
    # Bash 操作系统级沙箱模式：off / workspace / strict
    sandbox_mode: str = "off"
    # Read 图片的待注入队列：[(path, mime, base64)]，由 Runtime 在工具轮后转成 image_url 消息
    pending_images: list[dict[str, str]] = field(default_factory=list)
    images_lock: threading.Lock = field(default_factory=threading.Lock)
    # 外部注入回调（由 Pipeline / 调用方装配）
    tool_provider: Callable[[], list[dict[str, Any]]] | None = None
    tool_runner: Callable[[str, dict[str, Any]], str] | None = None
    subagent_runner: Callable[[str, str, int | None], str] | None = None
    plan_controller: Any = None
    lsp: Any = None
    cron_store: Any = None
    artifacts_dir: Path | None = None
    on_workspace_change: Callable[[Path], None] | None = None
    worktree_prev: dict[str, str] | None = None
    # 子代理嵌套深度（ContextVar，可随 copy_context 传入超时隔离线程），上限见 max_subagent_depth
    max_subagent_depth: int = 1

    def mark_read(self, path: Path) -> None:
        with self.lock:
            self.read_files.add(str(path))

    def was_read(self, path: Path) -> bool:
        with self.lock:
            return str(path) in self.read_files

    def add_image(self, path: Path, mime: str, raw: bytes) -> None:
        """记录一张待注入给模型的图片（base64 编码，最多保留最近 4 张）。"""
        import base64

        item = {
            "path": str(path),
            "mime": mime,
            "data": base64.b64encode(raw).decode("ascii"),
            "bytes": str(len(raw)),
        }
        with self.images_lock:
            self.pending_images.append(item)
            if len(self.pending_images) > 4:
                self.pending_images = self.pending_images[-4:]

    def pop_images(self) -> list[dict[str, str]]:
        with self.images_lock:
            items = list(self.pending_images)
            self.pending_images.clear()
            return items

    def enter_subagent(self) -> bool:
        depth = _SUBAGENT_DEPTH.get()
        if depth >= self.max_subagent_depth:
            return False
        _SUBAGENT_DEPTH.set(depth + 1)
        return True

    def leave_subagent(self) -> None:
        _SUBAGENT_DEPTH.set(max(0, _SUBAGENT_DEPTH.get() - 1))

    def close_shells(self) -> None:
        """终止全部后台 Shell 进程（Pipeline.close / atexit 兜底）。"""
        with self.shells_lock:
            shells = list(self.shells.values())
        for shell in shells:
            _terminate_shell(shell)

    def close_all(self) -> None:
        """清理后台 Shell、LSP 语言服务器与 Cron 调度线程。"""
        self.close_shells()
        lsp = self.lsp
        if lsp is not None:
            try:
                closer = getattr(lsp, "close", None)
                if callable(closer):
                    closer()
            except Exception:  # noqa: BLE001
                pass
        cron = self.cron_store
        if cron is not None:
            try:
                stopper = getattr(cron, "stop", None)
                if callable(stopper):
                    stopper()
            except Exception:  # noqa: BLE001
                pass


class _BgShell:
    """后台 Shell 进程：持续收集输出，支持增量读取（BashOutput）与终止（KillShell）。"""

    _BUFFER_LIMIT = 400_000

    def __init__(self, shell_id: str, command: str, proc: "subprocess.Popen[bytes]"):
        self.shell_id = shell_id
        self.command = command
        self.proc = proc
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.output = ""
        self.read_pos = 0
        self.done = False
        self.exit_code: int | None = None
        self.dropped_chars = 0
        self.reader = threading.Thread(
            target=self._pump, name=f"kat-bg-{shell_id}", daemon=True
        )
        self.reader.start()

    def _pump(self) -> None:
        stream = self.proc.stdout
        try:
            if stream is not None:
                fd = stream.fileno()
                while True:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        break
                    self._append(chunk.decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001 - 管道关闭/进程被杀时静默结束
            pass
        try:
            code = self.proc.wait()
        except Exception:  # noqa: BLE001
            code = None
        with self.cond:
            self.done = True
            self.exit_code = code
            self.cond.notify_all()

    def _append(self, text: str) -> None:
        with self.cond:
            self.output += text
            if len(self.output) > self._BUFFER_LIMIT:
                cut = len(self.output) - self._BUFFER_LIMIT
                self.output = self.output[cut:]
                self.dropped_chars += cut
                self.read_pos = max(0, self.read_pos - cut)
            self.cond.notify_all()


def _terminate_shell(shell: _BgShell, grace: float = 2.0) -> bool:
    """终止后台 Shell 所在进程组；返回是否真正发送了信号。"""
    if shell.proc.poll() is not None:
        return False
    try:
        os.killpg(os.getpgid(shell.proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            shell.proc.terminate()
        except OSError:
            return False
    try:
        shell.proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(shell.proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                shell.proc.kill()
            except OSError:
                pass
        try:
            shell.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    try:
        shell.reader.join(timeout=1.0)
    except RuntimeError:
        pass
    return True


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------

def _workspace_root(workspace: str | Path | None) -> Path:
    if workspace:
        return Path(workspace).expanduser().resolve()
    return Path.cwd().resolve()


def _resolve_path(raw: Any, workspace: Path) -> Path | None:
    s = str(raw or "").strip()
    if not s:
        return None
    p = Path(os.path.expanduser(s))
    if not p.is_absolute():
        p = workspace / p
    try:
        return p.resolve()
    except OSError:
        return p.absolute()


def _rel_display(path: Path, workspace: Path) -> str:
    try:
        return path.relative_to(workspace).as_posix()
    except ValueError:
        return str(path)


def _clip(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = max(limit - head - 40, 0)
    omitted = len(text) - head - tail
    if tail <= 0:
        return text[:head] + f"\n... (truncated, {omitted} chars omitted)"
    return text[:head] + f"\n... ({omitted} chars omitted) ...\n" + text[-tail:]


def _count_lines(text: str) -> int:
    return len(text.splitlines())


def _parse_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]
    return []


def _expand_braces(pattern: str) -> list[str]:
    """展开 ``*.{json,yaml}`` 形式的简单花括号（递归支持多组）。"""
    m = re.search(r"\{([^{}]+)\}", pattern)
    if not m:
        return [pattern]
    out: list[str] = []
    for part in m.group(1).split(","):
        out.extend(_expand_braces(pattern[:m.start()] + part + pattern[m.end():]))
    return out


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """把 glob 转成支持 ``**`` 的正则（``**/`` 可匹配零层或多层目录）。"""
    i = 0
    parts: list[str] = ["^"]
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                i += 2
                if i < n and pattern[i] == "/":
                    parts.append("(?:.*/)?")
                    i += 1
                else:
                    parts.append(".*")
                continue
            parts.append("[^/]*")
        elif c == "?":
            parts.append("[^/]")
        elif c == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                parts.append(r"\[")
            else:
                cls = pattern[i + 1:j]
                if cls.startswith("!"):
                    cls = "^" + cls[1:]
                parts.append(f"[{cls}]")
                i = j
        else:
            parts.append(re.escape(c))
        i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _match_any_glob(rel: str, name: str, patterns: list[str]) -> bool:
    for raw in patterns:
        for pat in _expand_braces(raw.replace("\\", "/")):
            pat = pat.lstrip("./") if pat.startswith("./") else pat
            if "/" in pat:
                if _glob_to_regex(pat).match(rel):
                    return True
            elif fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat):
                return True
    return False


def _iter_search_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fn in sorted(filenames):
            files.append(Path(dirpath) / fn)
    return files


def _read_text_file(path: Path) -> str | None:
    try:
        if path.stat().st_size > _MAX_GREP_FILE_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:4096]:
        return None
    return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Read / Write / Edit
# ---------------------------------------------------------------------------

def _tool_read(state: _BuiltinState, file_path: Any = "", offset: Any = None,
               limit: Any = None, **_: Any) -> str:
    path = _resolve_path(file_path, state.workspace)
    if path is None:
        return "Error: file_path is required"
    if not path.exists():
        return f"Error: File does not exist: {path}"
    if path.is_dir():
        return f"Error: {path} is a directory, not a file. Use Bash `ls` or Glob to list directories."
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return f"Error: cannot read {path}: {exc}"
    mime = _IMAGE_MIME.get(path.suffix.lower())
    if mime:
        if not raw:
            return f"Error: image file is empty: {path}"
        if len(raw) > _MAX_IMAGE_BYTES:
            return (
                f"Error: image file too large ({len(raw)} bytes; limit {_MAX_IMAGE_BYTES}); "
                "resize or crop the image first."
            )
        state.add_image(path, mime, raw)
        return (
            f"Image file: {path}\nMedia type: {mime}\nSize: {len(raw)} bytes\n"
            "[Image content is attached to the next user message for visual inspection.]"
        )
    if b"\x00" in raw[:8192]:
        return f"Error: {path} appears to be a binary file and cannot be read as text."
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        state.mark_read(path)
        return f"File is empty: {path}"

    start = max(1, _parse_int(offset, 1) if offset is not None else 1)
    max_lines = max(1, min(_parse_int(limit, state.max_read_lines), 5000))
    if start > total:
        return f"Error: offset {start} is beyond end of file ({total} lines)"
    selected = lines[start - 1:start - 1 + max_lines]
    if not selected:
        return f"Error: offset {start} is beyond end of file ({total} lines)"

    rendered: list[str] = []
    for i, line in enumerate(selected):
        if len(line) > state.max_read_line_chars:
            line = line[:state.max_read_line_chars] + " ... [line truncated]"
        rendered.append(f"{start + i:>6}\t{line}")
    state.mark_read(path)
    out = "\n".join(rendered)
    consumed = len(selected)
    if start - 1 + consumed < total:
        remaining = total - (start - 1 + consumed)
        out += (
            f"\n\n... ({remaining} more lines; call Read with "
            f"offset={start + consumed} to continue)"
        )
    return out


def _tool_write(state: _BuiltinState, file_path: Any = "", content: Any = "", **_: Any) -> str:
    path = _resolve_path(file_path, state.workspace)
    if path is None:
        return "Error: file_path is required"
    if not isinstance(content, str):
        return "Error: content must be a string"
    if path.exists() and path.is_dir():
        return f"Error: {path} is a directory, not a file."
    existed = path.exists()
    if existed and not state.was_read(path):
        return (
            f"Error: File has not been read yet. Read it first before writing to it: {path}"
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Error: failed to write {path}: {exc}"
    state.mark_read(path)
    action = "updated" if existed else "created"
    return f"File {action} successfully at: {path} ({len(content)} chars)"


def _tool_edit(state: _BuiltinState, file_path: Any = "", old_string: Any = "",
               new_string: Any = "", replace_all: Any = False, **_: Any) -> str:
    path = _resolve_path(file_path, state.workspace)
    if path is None:
        return "Error: file_path is required"
    if not path.exists():
        return f"Error: File does not exist: {path}"
    if path.is_dir():
        return f"Error: {path} is a directory, not a file."
    if not state.was_read(path):
        return f"Error: File has not been read yet. Read it first before editing it: {path}"
    if not isinstance(old_string, str) or old_string == "":
        return "Error: old_string must be a non-empty string"
    if not isinstance(new_string, str):
        return "Error: new_string must be a string"
    if old_string == new_string:
        return "Error: No changes to make: old_string and new_string are exactly the same."
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"Error: failed to read {path} as UTF-8 text: {exc}"

    count = text.count(old_string)
    if count == 0:
        return (
            "Error: String to replace not found in file.\n"
            f"File: {path}\nString: {old_string[:300]}"
        )
    if count > 1 and not bool(replace_all):
        return (
            f"Error: Found {count} matches of the string to replace, but replace_all is false. "
            "To replace all occurrences, set replace_all to true. To replace only one occurrence, "
            "please provide more context to uniquely identify the instance.\n"
            f"String: {old_string[:300]}"
        )
    new_text = text.replace(old_string, new_string) if bool(replace_all) else text.replace(old_string, new_string, 1)
    try:
        path.write_text(new_text, encoding="utf-8")
    except OSError as exc:
        return f"Error: failed to write {path}: {exc}"
    replacements = count if bool(replace_all) else 1

    idx = text.find(old_string)
    line_no = text[:idx].count("\n") + 1 if idx >= 0 else 1
    lines = new_text.splitlines()
    span = max(1, new_string.count("\n") + 1)
    start = max(1, line_no - 3)
    end = min(len(lines), line_no + span + 2)
    snippet = "\n".join(f"{n:>6}\t{lines[n - 1]}" for n in range(start, end + 1))
    return (
        f"The file {path} has been updated successfully "
        f"({replacements} replacement{'s' if replacements != 1 else ''}).\n"
        f"Here's a snippet of the edited file:\n{snippet}"
    )


# ---------------------------------------------------------------------------
# Glob / Grep
# ---------------------------------------------------------------------------

def _tool_glob(state: _BuiltinState, pattern: Any = "", path: Any = None,
               limit: Any = 100, **_: Any) -> str:
    pat = str(pattern or "").strip()
    if not pat:
        return "Error: pattern is required"
    base = _resolve_path(path, state.workspace) if path else state.workspace
    if base is None:
        base = state.workspace
    if not base.exists():
        return f"Error: Path does not exist: {base}"
    results: list[tuple[float, Path]] = []
    seen: set[str] = set()
    for expanded in _expand_braces(pat):
        full_pat = expanded if os.path.isabs(expanded) else os.path.join(str(base), expanded)
        for matched in _globlib.glob(full_pat, recursive=True):
            p = Path(matched)
            if not p.is_file():
                continue
            try:
                rp = p.resolve()
                mtime = rp.stat().st_mtime
            except OSError:
                continue
            key = str(rp)
            if key in seen:
                continue
            seen.add(key)
            results.append((mtime, rp))
    results.sort(key=lambda item: (-item[0], str(item[1])))
    lim = max(1, min(_parse_int(limit, 100), 1000))
    total = len(results)
    if total == 0:
        return "No files found"
    shown = [p for _, p in results[:lim]]
    lines = [_rel_display(p, state.workspace) for p in shown]
    if total > lim:
        lines.append(
            f"... ({total - lim} more files, showing first {lim}; "
            "narrow the pattern or increase limit)"
        )
    return "\n".join(lines)


def _tool_grep(state: _BuiltinState, pattern: Any = "", path: Any = None, glob: Any = None,
               type: Any = None, output_mode: Any = "files_with_matches",
               head_limit: Any = 250, offset: Any = 0, **kw: Any) -> str:
    pat = str(pattern or "")
    if not pat:
        return "Error: pattern is required"
    mode = str(output_mode or "files_with_matches").strip().lower()
    if mode not in ("content", "files_with_matches", "count"):
        return (
            f"Error: Invalid output_mode: {output_mode} "
            "(expected content / files_with_matches / count)"
        )
    ignore_case = bool(kw.get("-i", False))
    line_number = bool(kw.get("-n", True))
    only_matching = bool(kw.get("-o", False))
    multiline = bool(kw.get("multiline", False))
    before = _parse_int(kw.get("-B", 0), 0) + _parse_int(kw.get("-C", 0), 0)
    after = _parse_int(kw.get("-A", 0), 0) + _parse_int(kw.get("-C", 0), 0)
    before = max(0, before)
    after = max(0, after)

    flags = 0
    if ignore_case:
        flags |= re.IGNORECASE
    if multiline:
        flags |= re.MULTILINE | re.DOTALL
    try:
        regex = re.compile(pat, flags)
    except re.error as exc:
        return f"Error: invalid regular expression '{pat}': {exc}"

    root = _resolve_path(path, state.workspace) if path else state.workspace
    if root is None:
        root = state.workspace
    if not root.exists():
        return f"Error: Path does not exist: {root}"

    type_globs: list[str] = []
    if type:
        type_key = str(type).strip().lower()
        type_globs = _TYPE_GLOBS.get(type_key, [])
        if not type_globs:
            return f"Error: Unknown file type: {type}"
    glob_patterns = _as_str_list(glob)

    files = _iter_search_files(root)
    entries: list[str] = []
    count_entries: list[str] = []
    total_matches = 0
    matched_files = 0

    for file_path in files:
        try:
            rel = _rel_display(file_path.resolve(), state.workspace)
        except OSError:
            rel = str(file_path)
        name = file_path.name
        if type_globs and not _match_any_glob(rel, name, type_globs):
            continue
        if glob_patterns and not _match_any_glob(rel, name, glob_patterns):
            continue
        text = _read_text_file(file_path)
        if text is None:
            continue

        if multiline:
            spans = list(regex.finditer(text))
            if not spans:
                continue
            total_matches += len(spans)
            matched_files += 1
            if mode == "count":
                count_entries.append(f"{rel}:{len(spans)}")
            elif mode == "files_with_matches":
                entries.append(rel)
            else:
                for m in spans:
                    line_no = text.count("\n", 0, m.start()) + 1
                    shown = m.group(0) if only_matching else m.group(0)
                    entries.append(
                        f"{rel}:{line_no}:{shown}" if line_number else f"{rel}:{shown}"
                    )
            continue

        lines = text.splitlines()
        match_idxs = [i for i, line in enumerate(lines) if regex.search(line)]
        if not match_idxs:
            continue
        total_matches += len(match_idxs)
        matched_files += 1
        if mode == "count":
            count_entries.append(f"{rel}:{len(match_idxs)}")
            continue
        if mode == "files_with_matches":
            entries.append(rel)
            continue
        if before == 0 and after == 0:
            for idx in match_idxs:
                line = lines[idx]
                if only_matching:
                    m = regex.search(line)
                    line = m.group(0) if m else ""
                entries.append(f"{rel}:{idx + 1}:{line}" if line_number else f"{rel}:{line}")
            continue
        # 合并上下文窗口，按行号输出（匹配行用 ':'，上下文行用 '-'）
        shown_lines: dict[int, bool] = {}
        for idx in match_idxs:
            lo = max(0, idx - before)
            hi = min(len(lines) - 1, idx + after)
            for k in range(lo, hi + 1):
                is_match = regex.search(lines[k]) is not None
                if k not in shown_lines or is_match:
                    shown_lines[k] = is_match
        for k in sorted(shown_lines):
            line = lines[k]
            sep = ":" if shown_lines[k] else "-"
            if shown_lines[k] and only_matching:
                m = regex.search(line)
                line = m.group(0) if m else ""
            if line_number:
                entries.append(f"{rel}{sep}{k + 1}{sep}{line}")
            else:
                entries.append(f"{rel}{sep}{line}")

    dedup_files = list(dict.fromkeys(entries)) if mode == "files_with_matches" else entries
    if mode == "count":
        result_entries = count_entries
    else:
        result_entries = dedup_files

    start = max(0, _parse_int(offset, 0))
    lim = max(1, _parse_int(head_limit, 250))
    if start:
        result_entries = result_entries[start:]
    total_entries = len(result_entries)
    truncated = total_entries > lim
    result_entries = result_entries[:lim]

    if total_matches == 0 or not result_entries:
        return "No matches found"

    body = "\n".join(result_entries)
    if mode == "count":
        body += f"\n\nTotal: {total_matches} matches in {matched_files} files"
    if truncated:
        remaining = total_entries - lim
        body += (
            f"\n... ({remaining} more entries; use offset/head_limit "
            "or narrow the search)"
        )
    return body


# ---------------------------------------------------------------------------
# Bash
# ---------------------------------------------------------------------------

def _bash_argv(state: _BuiltinState, cmd: str) -> tuple[list[str], str]:
    """构造 Bash 启动参数；按 sandbox_mode 包装操作系统级沙箱，返回 (argv, 沙箱说明)。"""
    argv = ["/bin/bash", "-c", cmd]
    mode = str(getattr(state, "sandbox_mode", "off") or "off")
    if mode == "off":
        return argv, ""
    wrapped, note = build_sandbox_command(argv, state.workspace, mode)
    if wrapped is None:
        return argv, note
    return wrapped, note


def _start_background_bash(state: _BuiltinState, cmd: str) -> str:
    env = dict(os.environ)
    env["KAT_AGENTIC_WORKSPACE"] = str(state.workspace)
    argv, sandbox_note = _bash_argv(state, cmd)
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(state.workspace),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            bufsize=0,
        )
    except OSError as exc:
        return f"Error: failed to start background command: {exc}"
    with state.shells_lock:
        state.shell_seq += 1
        shell_id = f"bash_{state.shell_seq}"
        state.shells[shell_id] = _BgShell(shell_id, cmd, proc)
        if not state.atexit_registered:
            atexit.register(state.close_all)
            state.atexit_registered = True
    note = f"Sandbox: {sandbox_note}\n" if sandbox_note else ""
    return (
        f"Command running in background with ID: {shell_id}\n"
        f"{note}"
        "Use BashOutput to read its output (block=true waits for new output) and "
        "KillShell to stop it."
    )


def _tool_bash(state: _BuiltinState, command: Any = "", timeout: Any = None,
               description: Any = None, run_in_background: Any = False, **_: Any) -> str:
    cmd = str(command or "").strip()
    if not cmd:
        return "Error: command is required"
    if bool(run_in_background):
        return _start_background_bash(state, cmd)
    timeout_ms = timeout if isinstance(timeout, (int, float)) and timeout > 0 else 120_000
    timeout_s = max(0.1, min(float(timeout_ms) / 1000.0, 600.0))
    env = dict(os.environ)
    env["KAT_AGENTIC_WORKSPACE"] = str(state.workspace)
    argv, sandbox_note = _bash_argv(state, cmd)
    try:
        proc = subprocess.run(
            argv,
            cwd=str(state.workspace),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
        note = f"Sandbox: {sandbox_note}\n" if sandbox_note else ""
        return (
            f"Error: Command timed out after {timeout_s:g}s.\n"
            f"{note}"
            f"Stdout:\n{_clip(out, state.max_bash_output_chars) or '(empty)'}\n"
            f"Stderr:\n{_clip(err, state.max_bash_output_chars) or '(empty)'}"
        )
    except OSError as exc:
        return f"Error: failed to run command: {exc}"
    stdout = _clip(proc.stdout or "", state.max_bash_output_chars)
    stderr = _clip(proc.stderr or "", state.max_bash_output_chars)
    parts = [f"Exit code: {proc.returncode}"]
    if sandbox_note:
        parts.append(f"Sandbox: {sandbox_note}")
    if stdout.strip():
        parts.append(f"Stdout:\n{stdout}")
    if stderr.strip():
        parts.append(f"Stderr:\n{stderr}")
    if not stdout.strip() and not stderr.strip():
        parts.append("(no output)")
    return "\n".join(parts)


def _tool_bash_output(state: _BuiltinState, bash_id: Any = "", block: Any = False,
                      timeout: Any = None, filter: Any = None, **_: Any) -> str:
    bid = str(bash_id or "").strip()
    if not bid:
        return "Error: bash_id is required (get it from a Bash run_in_background call)"
    with state.shells_lock:
        shell = state.shells.get(bid)
    if shell is None:
        known = ", ".join(sorted(state.shells)) or "(none)"
        return f"Error: No background shell with ID {bid}. Known IDs: {known}"
    wait_s = 0.0
    if bool(block):
        if isinstance(timeout, (int, float)) and timeout > 0:
            wait_s = float(timeout) / 1000.0
        else:
            wait_s = 30.0
        wait_s = max(0.0, min(wait_s, 60.0))
        if wait_s > 0:
            deadline = time.monotonic() + wait_s
            with shell.cond:
                start_len = len(shell.output)
                while not shell.done and len(shell.output) <= max(start_len, shell.read_pos):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    shell.cond.wait(timeout=min(remaining, 0.25))
    with shell.lock:
        raw = shell.output[shell.read_pos:]
        running = not shell.done
        exit_code = shell.exit_code
        dropped = shell.dropped_chars
    pattern = str(filter or "").strip()
    if pattern:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"Error: invalid filter regex: {exc}"
        raw = "\n".join(line for line in raw.splitlines() if rx.search(line))
    take = min(len(raw), state.max_bash_output_chars)
    chunk = raw[:take]
    truncated = len(raw) > take
    with shell.lock:
        # 仅在未做过滤时精确推进读游标；过滤场景避免把未匹配输出误认为已消费
        if not pattern:
            shell.read_pos += take
        elif truncated:
            shell.read_pos = len(shell.output)
    parts = [f"Status: {'running' if running else 'completed'}"]
    if not running:
        parts.append(f"Exit code: {exit_code}")
    if dropped:
        parts.append(f"(older output dropped: {dropped} chars)")
    if chunk.strip():
        parts.append(f"Output:\n{chunk}")
    else:
        parts.append("(no new output)")
    if truncated:
        parts.append("... (output truncated; call BashOutput again to read more)")
    return "\n".join(parts)


def _tool_kill_shell(state: _BuiltinState, bash_id: Any = "", **_: Any) -> str:
    bid = str(bash_id or "").strip()
    if not bid:
        return "Error: bash_id is required"
    with state.shells_lock:
        shell = state.shells.get(bid)
    if shell is None:
        return f"Error: No background shell with ID {bid}"
    if shell.proc.poll() is not None:
        return f"Shell {bid} already exited with code {shell.exit_code}."
    _terminate_shell(shell)
    code = shell.proc.poll()
    return (
        f"Killed shell {bid} (command: {shell.command[:120]}; "
        f"exit code: {code if code is not None else 'terminated'})."
    )


# ---------------------------------------------------------------------------
# WebFetch / WebSearch
# ---------------------------------------------------------------------------

class _HTMLTextExtractor(HTMLParser):
    """轻量 HTML → 文本/Markdown 提取（去脚本样式，保留标题、段落、列表、链接）。"""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "head", "iframe", "template", "canvas"}
    _BLOCK_TAGS = {
        "p", "div", "section", "article", "header", "footer", "main", "aside",
        "br", "hr", "table", "tr", "blockquote", "pre", "ul", "ol", "li",
        "h1", "h2", "h3", "h4", "h5", "h6", "title",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []
        self._link_href: str | None = None
        self._link_text: list[str] = []
        self._pending_heading = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n\n")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._pending_heading = "#" * int(tag[1]) + " "
        if tag == "li":
            self._parts.append("- ")
        if tag == "a":
            attrs_map = dict(attrs)
            self._link_href = attrs_map.get("href")
            self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag == "a":
            text = "".join(self._link_text).strip()
            href = (self._link_href or "").strip()
            if href.startswith(("http://", "https://")) and text:
                self._parts.append(f"[{text}]({href})")
            elif text:
                self._parts.append(text)
            self._link_href = None
            self._link_text = []
            return
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._link_href is not None:
            self._link_text.append(data)
            return
        if self._pending_heading:
            self._parts.append("\n\n" + self._pending_heading)
            self._pending_heading = ""
        self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in raw.splitlines()]
        out: list[str] = []
        blank = 0
        for line in lines:
            if not line:
                blank += 1
                if blank <= 2 and out:
                    out.append("")
                continue
            blank = 0
            out.append(line)
        return "\n".join(out).strip()


def _html_to_text(html_text: str) -> str:
    parser = _HTMLTextExtractor()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:  # noqa: BLE001 - 解析失败退回正则粗提取
        stripped = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_text, flags=re.I | re.S)
        return re.sub(r"<[^>]+>", " ", stripped).strip()
    return parser.text()


def _decode_body(body: bytes, content_type: str) -> str:
    charset = ""
    m = re.search(r"charset=([\w\-]+)", content_type or "", re.I)
    if m:
        charset = m.group(1)
    if not charset:
        m = re.search(rb'<meta[^>]+charset=["\']?([\w\-]+)', body[:4096], re.I)
        if m:
            charset = m.group(1).decode("ascii", "ignore")
    for enc in (charset, "utf-8"):
        if not enc:
            continue
        try:
            return body.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return body.decode("utf-8", errors="replace")


def _default_fetch(url: str, timeout: float) -> FetchedPage:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; KatAgent/0.2; +https://github.com/kat-agent)",
            "Accept": "text/html,application/xhtml+xml,application/json,text/plain,*/*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - 仅允许 http(s)
        content_type = resp.headers.get("Content-Type", "") or ""
        raw = resp.read(_MAX_FETCH_BYTES + 1)
        return FetchedPage(content_type=content_type, body=raw[:_MAX_FETCH_BYTES])


def _tool_web_fetch(state: _BuiltinState, url: Any = "", prompt: Any = "", **_: Any) -> str:
    u = str(url or "").strip()
    if not u:
        return "Error: url is required"
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme not in ("http", "https"):
        return f"Error: URL must start with http:// or https:// (got: {u})"
    prompt_text = str(prompt or "").strip()
    fetcher = state.fetcher or _default_fetch
    try:
        page = fetcher(u, state.web_timeout)
    except Exception as exc:  # noqa: BLE001 - 网络错误转为可读文本交给模型
        return f"Error: failed to fetch {u}: {exc}"
    if not isinstance(page, FetchedPage):
        return "Error: internal fetcher returned an unexpected result type"
    content_type = page.content_type or ""
    text = _decode_body(page.body, content_type)
    if "html" in content_type.lower() or (
        not content_type and re.search(r"<html|<body|<div|<p\b", text[:2000], re.I)
    ):
        text = _html_to_text(text)
    text = text.strip()
    if not text:
        return f"Error: fetched {u} but the page contains no readable text."

    if prompt_text and state.summarize is not None:
        try:
            summary = state.summarize(prompt_text, text[:state.max_fetch_chars_for_llm])
        except Exception as exc:  # noqa: BLE001 - 摘要失败时退回原文
            summary = ""
            note = f"（摘要模型调用失败，返回原文：{exc}）\n"
        else:
            note = ""
        if summary:
            return f"URL: {u}\nContent-Type: {content_type or 'unknown'}\n\n{summary.strip()}"

    clipped = _clip(text, state.max_fetch_return_chars)
    header = f"URL: {u}\nContent-Type: {content_type or 'unknown'}\n"
    if prompt_text:
        header += f"Prompt: {prompt_text}\n"
    truncated = "\n\n... (content truncated)" if len(text) > len(clipped) else ""
    return header + "\n" + clipped + truncated


def _clean_ddg_url(href: str) -> str:
    href = (href or "").strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        target = (qs.get("uddg") or [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return href


class _DDGResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._cur: dict[str, str] | None = None
        self._in_title = False
        self._in_snippet = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_map = dict(attrs)
        cls = attrs_map.get("class") or ""
        if tag == "a" and "result__a" in cls:
            self._cur = {
                "title": "",
                "url": _clean_ddg_url(attrs_map.get("href") or ""),
                "snippet": "",
            }
            self._in_title = True
        elif self._cur is not None and (
            (tag == "a" and "result__snippet" in cls)
            or (tag in ("div", "span") and "result__snippet" in cls)
        ):
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        if self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            if self._cur is not None:
                self.results.append(self._cur)
                self._cur = None

    def handle_data(self, data: str) -> None:
        if self._cur is None:
            return
        if self._in_title:
            self._cur["title"] += data
        elif self._in_snippet:
            self._cur["snippet"] += data


def _parse_ddg_results(html_text: str) -> list[dict[str, str]]:
    parser = _DDGResultParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:  # noqa: BLE001
        pass
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in parser.results:
        title = re.sub(r"\s+", " ", item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        snippet = re.sub(r"\s+", " ", item.get("snippet") or "").strip()
        if not url or not url.startswith(("http://", "https://")):
            continue
        if url in seen:
            continue
        seen.add(url)
        out.append({"title": title or url, "url": url, "snippet": snippet})
    return out


def _default_search(query: str, limit: int, timeout: float = 15.0) -> list[dict[str, str]]:
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    req = urllib.request.Request(
        "https://html.duckduckgo.com/html/",
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; KatAgent/0.2; +https://github.com/kat-agent)",
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        html_text = resp.read(_MAX_FETCH_BYTES).decode("utf-8", errors="replace")
    return _parse_ddg_results(html_text)[:limit]


def _domain_match(host: str, domain: str) -> bool:
    d = domain.lower().strip().lstrip(".")
    return host == d or host.endswith("." + d)


def _tool_web_search(state: _BuiltinState, query: Any = "",
                     allowed_domains: Any = None, blocked_domains: Any = None,
                     **_: Any) -> str:
    q = str(query or "").strip()
    if not q:
        return "Error: query is required"
    allowed = [d.lower().lstrip(".") for d in _as_str_list(allowed_domains)]
    blocked = [d.lower().lstrip(".") for d in _as_str_list(blocked_domains)]
    searcher = state.searcher or (
        lambda query_text, limit: _default_search(query_text, limit, timeout=state.web_timeout)
    )
    try:
        raw = searcher(q, state.web_search_limit)
    except Exception as exc:  # noqa: BLE001
        return f"Error: web search failed: {exc}"

    results: list[dict[str, str]] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        if allowed and not any(_domain_match(host, d) for d in allowed):
            continue
        if blocked and any(_domain_match(host, d) for d in blocked):
            continue
        results.append({
            "title": str(item.get("title") or url).strip(),
            "url": url,
            "snippet": str(item.get("snippet") or "").strip(),
        })
    if not results:
        return f"No search results for query: {q}"

    lines = [f'Search results for "{q}":', ""]
    for i, item in enumerate(results, 1):
        lines.append(f"{i}. {item['title']}")
        lines.append(f"   {item['url']}")
        if item["snippet"]:
            lines.append(f"   {_clip(item['snippet'], 300)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 任务清单（TaskCreate / TaskGet / TaskList / TaskUpdate / TodoWrite）
# ---------------------------------------------------------------------------

def _task_view(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": task.get("id", ""),
        "subject": task.get("subject", ""),
        "description": task.get("description", ""),
        "activeForm": task.get("activeForm", ""),
        "status": task.get("status", "pending"),
        "owner": task.get("owner", ""),
        "blocks": list(task.get("blocks") or []),
        "blockedBy": list(task.get("blockedBy") or []),
        "metadata": dict(task.get("metadata") or {}),
    }


def _tool_task_create(state: _BuiltinState, subject: Any = "", description: Any = "",
                      activeForm: Any = "", metadata: Any = None, **_: Any) -> str:
    subj = str(subject or "").strip()
    if not subj:
        return "Error: subject is required"
    task = state.tasks.create(
        subj,
        description=str(description or ""),
        active_form=str(activeForm or ""),
        metadata=metadata if isinstance(metadata, dict) else None,
    )
    return f"Task #{task['id']} created successfully: {task['subject']}"


def _tool_task_get(state: _BuiltinState, taskId: Any = "", **_: Any) -> str:
    tid = str(taskId or "").strip()
    if not tid:
        return "Error: taskId is required"
    task = state.tasks.get(tid)
    if task is None:
        return f"Error: Task not found: {tid}"
    return json.dumps(_task_view(task), ensure_ascii=False, indent=2)


def _tool_task_list(state: _BuiltinState, **_: Any) -> str:
    tasks = [_task_view(t) for t in state.tasks.list()]
    return json.dumps(tasks, ensure_ascii=False, indent=2)


def _tool_task_update(state: _BuiltinState, taskId: Any = "", status: Any = None,
                      subject: Any = None, description: Any = None, activeForm: Any = None,
                      owner: Any = None, metadata: Any = None, addBlocks: Any = None,
                      addBlockedBy: Any = None, **_: Any) -> str:
    tid = str(taskId or "").strip()
    if not tid:
        return "Error: taskId is required"
    changes: dict[str, Any] = {}
    for key, value in (
        ("status", status), ("subject", subject), ("description", description),
        ("activeForm", activeForm), ("owner", owner), ("metadata", metadata),
        ("addBlocks", addBlocks), ("addBlockedBy", addBlockedBy),
    ):
        if value is not None:
            changes[key] = value
    if not changes:
        return f"Error: no fields to update for task {tid}"
    task, outcome = state.tasks.update(tid, **changes)
    if task is None:
        return f"Error: {outcome}"
    if outcome == "deleted":
        return f"Task #{tid} deleted"
    fields = ", ".join(sorted(k for k in changes if k not in ("addBlocks", "addBlockedBy")))
    suffix = f" ({fields})" if fields else ""
    return f"Updated task #{tid}{suffix}"


def _tool_todo_write(state: _BuiltinState, todos: Any = None, **_: Any) -> str:
    if not isinstance(todos, list):
        return "Error: todos must be an array of {content, status, activeForm}"
    created, outcome = state.tasks.replace_todos(todos)
    if created is None:
        return f"Error: {outcome}"
    return (
        "Todos have been modified successfully. Ensure that you continue to use the todo "
        "list to track your progress. Please proceed with the current tasks if applicable."
    )


# ---------------------------------------------------------------------------
# AskUserQuestion
# ---------------------------------------------------------------------------

def _validate_questions(questions: Any) -> tuple[list[dict[str, Any]] | None, str]:
    if not isinstance(questions, list) or not questions:
        return None, "Error: questions must be a non-empty array"
    if len(questions) > 4:
        return None, "Error: at most 4 questions are allowed per call"
    cleaned: list[dict[str, Any]] = []
    for i, q in enumerate(questions):
        if not isinstance(q, dict) or not str(q.get("question") or "").strip():
            return None, f"Error: questions[{i}].question is required"
        options = q.get("options")
        if not isinstance(options, list) or not options:
            return None, f"Error: questions[{i}].options must be a non-empty array"
        if len(options) > 4:
            return None, f"Error: questions[{i}] supports at most 4 options"
        clean_options: list[dict[str, str]] = []
        for j, opt in enumerate(options):
            if not isinstance(opt, dict) or not str(opt.get("label") or "").strip():
                return None, f"Error: questions[{i}].options[{j}].label is required"
            clean_options.append({
                "label": str(opt.get("label")).strip(),
                "description": str(opt.get("description") or "").strip(),
            })
        cleaned.append({
            "question": str(q.get("question")).strip(),
            "header": str(q.get("header") or "").strip(),
            "options": clean_options,
            "multiSelect": bool(q.get("multiSelect", False)),
        })
    return cleaned, ""


def _tool_ask_user_question(state: _BuiltinState, questions: Any = None, **_: Any) -> str:
    cleaned, err = _validate_questions(questions)
    if cleaned is None:
        return err
    if state.ask_user is None:
        return (
            "Error: AskUserQuestion 当前没有可用的交互通道，无法向用户展示选项。"
            "请直接在回复中用文字向用户提问。"
        )
    try:
        raw = state.ask_user(cleaned)
    except Exception as exc:  # noqa: BLE001 - 交互中断/异常交还模型
        return f"Error: AskUserQuestion failed: {exc}"
    if raw is None:
        return (
            "Error: AskUserQuestion 当前没有可用的交互通道，无法向用户展示选项。"
            "请直接在回复中用文字向用户提问。"
        )
    answers: dict[str, Any] = {}
    if isinstance(raw, dict):
        for q in cleaned:
            qtext = q["question"]
            if qtext in raw:
                answers[qtext] = raw[qtext]
            elif q.get("header") and q["header"] in raw:
                answers[qtext] = raw[q["header"]]
    elif isinstance(raw, str):
        answers[cleaned[0]["question"]] = raw
    if not answers:
        answers = {q["question"]: "（用户未回答）" for q in cleaned}
    return json.dumps({"answers": answers}, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Schema 定义
# ---------------------------------------------------------------------------

def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


_SCHEMAS: dict[str, dict[str, Any]] = {
    "Read": _obj(
        {
            "file_path": {"type": "string", "description": "文件路径（绝对路径或相对 workspace 的路径）"},
            "offset": {"type": "integer", "description": "起始行号（从 1 开始），默认 1"},
            "limit": {"type": "integer", "description": "最多读取的行数，默认 2000"},
        },
        ["file_path"],
    ),
    "Write": _obj(
        {
            "file_path": {"type": "string", "description": "文件路径（绝对路径或相对 workspace；自动创建父目录）"},
            "content": {"type": "string", "description": "要写入的完整文件内容（覆盖写）"},
        },
        ["file_path", "content"],
    ),
    "Edit": _obj(
        {
            "file_path": {"type": "string", "description": "要编辑的文件路径"},
            "old_string": {"type": "string", "description": "要被精确替换的原文片段（非空；默认要求全文件唯一）"},
            "new_string": {"type": "string", "description": "替换后的新文本"},
            "replace_all": {"type": "boolean", "description": "为 true 时替换全部匹配（默认 false，只替换唯一匹配）"},
        },
        ["file_path", "old_string", "new_string"],
    ),
    "Glob": _obj(
        {
            "pattern": {"type": "string", "description": "glob 模式，如 **/*.py 或 src/**/*.{ts,tsx}"},
            "path": {"type": "string", "description": "搜索目录，默认 workspace 根目录"},
            "limit": {"type": "integer", "description": "最多返回文件数，默认 100"},
        },
        ["pattern"],
    ),
    "Grep": _obj(
        {
            "pattern": {"type": "string", "description": "正则表达式"},
            "path": {"type": "string", "description": "搜索的文件或目录，默认 workspace"},
            "glob": {"type": "string", "description": "按文件名/路径过滤，如 *.py 或 src/**/*.ts"},
            "type": {"type": "string", "description": "按文件类型过滤，如 py / ts / go / md / json"},
            "output_mode": {
                "type": "string",
                "description": "输出模式：files_with_matches（默认）/ content / count",
                "enum": ["files_with_matches", "content", "count"],
            },
            "-i": {"type": "boolean", "description": "忽略大小写"},
            "-n": {"type": "boolean", "description": "显示行号（content 模式，默认 true）"},
            "-o": {"type": "boolean", "description": "只输出匹配到的部分"},
            "-A": {"type": "integer", "description": "匹配行之后显示的行数"},
            "-B": {"type": "integer", "description": "匹配行之前显示的行数"},
            "-C": {"type": "integer", "description": "匹配行前后各显示的行数"},
            "multiline": {"type": "boolean", "description": "允许模式跨行匹配"},
            "head_limit": {"type": "integer", "description": "最多返回条目数，默认 250"},
            "offset": {"type": "integer", "description": "跳过前 N 个条目"},
        },
        ["pattern"],
    ),
    "Bash": _obj(
        {
            "command": {"type": "string", "description": "要执行的 Shell 命令（bash -c，工作目录为 workspace）"},
            "timeout": {"type": "integer", "description": "超时毫秒数，默认 120000，最大 600000（后台运行时不生效）"},
            "description": {"type": "string", "description": "命令用途的简短描述"},
            "run_in_background": {
                "type": "boolean",
                "description": "为 true 时在后台启动并立即返回 shell ID（开发服务器/watch/长任务用），用 BashOutput 查看输出、KillShell 结束",
            },
        },
        ["command"],
    ),
    "BashOutput": _obj(
        {
            "bash_id": {"type": "string", "description": "Bash run_in_background 返回的 shell ID，如 bash_1"},
            "block": {"type": "boolean", "description": "为 true 时等待新输出或进程结束（最多 timeout 毫秒）"},
            "timeout": {"type": "integer", "description": "block 等待超时毫秒数，默认 30000，最大 60000"},
            "filter": {"type": "string", "description": "可选正则：仅返回匹配该正则的输出行"},
        },
        ["bash_id"],
    ),
    "KillShell": _obj(
        {"bash_id": {"type": "string", "description": "要终止的后台 shell ID"}},
        ["bash_id"],
    ),
    "WebFetch": _obj(
        {
            "url": {"type": "string", "description": "要抓取的 http(s) URL"},
            "prompt": {"type": "string", "description": "希望从页面中提取的信息描述"},
        },
        ["url"],
    ),
    "WebSearch": _obj(
        {
            "query": {"type": "string", "description": "搜索关键词"},
            "allowed_domains": {"type": "array", "items": {"type": "string"}, "description": "只保留这些域名下的结果"},
            "blocked_domains": {"type": "array", "items": {"type": "string"}, "description": "排除这些域名下的结果"},
        },
        ["query"],
    ),
    "TaskCreate": _obj(
        {
            "subject": {"type": "string", "description": "任务标题（简短）"},
            "description": {"type": "string", "description": "任务详细说明"},
            "activeForm": {"type": "string", "description": "进行中状态展示文案"},
            "metadata": {"type": "object", "description": "可选元数据"},
        },
        ["subject"],
    ),
    "TaskGet": _obj(
        {"taskId": {"type": "string", "description": "任务 ID"}},
        ["taskId"],
    ),
    "TaskList": _obj({}),
    "TaskUpdate": _obj(
        {
            "taskId": {"type": "string", "description": "任务 ID"},
            "status": {
                "type": "string",
                "description": "新状态：pending / in_progress / completed / deleted",
                "enum": ["pending", "in_progress", "completed", "deleted"],
            },
            "subject": {"type": "string", "description": "新标题"},
            "description": {"type": "string", "description": "新说明"},
            "activeForm": {"type": "string", "description": "进行中文案"},
            "owner": {"type": "string", "description": "负责人"},
            "metadata": {"type": "object", "description": "要合并的元数据"},
            "addBlocks": {"type": "array", "items": {"type": "string"}, "description": "当前任务阻塞的任务 ID 列表"},
            "addBlockedBy": {"type": "array", "items": {"type": "string"}, "description": "阻塞当前任务的任务 ID 列表"},
        },
        ["taskId"],
    ),
    "TodoWrite": _obj(
        {
            "todos": {
                "type": "array",
                "description": "完整待办清单（整体替换）",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "待办内容"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                            "description": "状态",
                        },
                        "activeForm": {"type": "string", "description": "进行中文案"},
                    },
                    "required": ["content", "status"],
                },
            }
        },
        ["todos"],
    ),
    "AskUserQuestion": _obj(
        {
            "questions": {
                "type": "array",
                "description": "向用户提出的问题（1-4 个，每题 1-4 个选项）",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "完整问题"},
                        "header": {"type": "string", "description": "短标签（≤12 字符）"},
                        "options": {
                            "type": "array",
                            "description": "选项列表",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string", "description": "选项名"},
                                    "description": {"type": "string", "description": "选项说明"},
                                },
                                "required": ["label"],
                            },
                        },
                        "multiSelect": {"type": "boolean", "description": "是否允许多选"},
                    },
                    "required": ["question", "options"],
                },
            }
        },
        ["questions"],
    ),
}


_TOOL_META: dict[str, tuple[str, list[str]]] = {
    "Read": (
        "读取文件内容（带行号）。支持 offset/limit 分段读取；二进制文件会报错并提示不可读。",
        ["读文件", "查看文件", "打开文件", "read file"],
    ),
    "Write": (
        "创建新文件或覆盖写入已有文件（自动创建父目录）。覆盖已有文件前需先 Read。",
        ["写文件", "创建文件", "保存文件", "write file"],
    ),
    "Edit": (
        "对文件做精确字符串替换（old_string → new_string）。要求先 Read 且 old_string 唯一；"
        "可设 replace_all 替换全部匹配。",
        ["编辑文件", "修改文件", "替换文本", "edit file"],
    ),
    "Glob": (
        "按 glob 模式查找文件（支持 ** 与 {a,b} 花括号），按修改时间倒序返回。",
        ["查找文件", "匹配文件", "glob"],
    ),
    "Grep": (
        "用正则搜索文件内容：支持 glob/type 过滤、上下文行、输出模式（files_with_matches/content/count）。",
        ["内容搜索", "全文搜索", "grep", "搜索代码"],
    ),
    "Bash": (
        "在 workspace 下执行 Shell 命令（bash -c），返回退出码、stdout 与 stderr；"
        "支持 timeout（毫秒）；run_in_background=true 时后台运行并返回 shell ID（用于开发服务器/长任务）。",
        ["终端", "执行命令", "shell", "bash"],
    ),
    "BashOutput": (
        "读取后台 Shell 的增量输出与运行状态；block=true 可等待新输出或进程结束，filter 可正则过滤行。",
        ["后台输出", "查看输出", "bash output"],
    ),
    "KillShell": (
        "终止由 Bash run_in_background 启动的后台 Shell（向进程组发 SIGTERM/SIGKILL）。",
        ["终止命令", "停止服务", "kill shell"],
    ),
    "WebFetch": (
        "抓取指定 http(s) URL 的内容并转为文本；配置了模型时按 prompt 提取/总结，否则返回页面正文。",
        ["网页抓取", "抓取网页", "webfetch", "url"],
    ),
    "WebSearch": (
        "执行网页搜索并返回标题、URL 与摘要；支持 allowed_domains / blocked_domains 过滤。",
        ["联网搜索", "网页搜索", "web search"],
    ),
    "TaskCreate": (
        "在任务清单中创建任务（subject/description/activeForm/metadata），返回任务 ID。",
        ["待办", "任务清单", "task", "todo"],
    ),
    "TaskGet": (
        "按 ID 获取任务详情（状态、描述、依赖等）。",
        ["任务详情", "task get"],
    ),
    "TaskList": (
        "列出当前任务清单中的全部任务及其状态。",
        ["任务列表", "待办列表", "task list"],
    ),
    "TaskUpdate": (
        "更新任务状态/标题/说明/负责人/依赖（addBlocks/addBlockedBy），status=deleted 删除任务。",
        ["更新任务", "任务状态", "task update"],
    ),
    "TodoWrite": (
        "整体替换待办清单（兼容 Claude 旧版 TodoWrite）：todos 为 {content, status, activeForm} 数组。",
        ["todo list", "待办事项", "todowrite"],
    ),
    "AskUserQuestion": (
        "向用户提出 1-4 个带选项的问题（支持单选/多选）以消除歧义；需要交互终端，"
        "非交互环境会提示改用文字提问。",
        ["询问用户", "让用户选择", "ask user question"],
    ),
}


def set_builtin_workspace(registry: Any, workspace: str | Path) -> str:
    """切换内置工具的 workspace（文件工具 / Bash / LSP 立即生效）。"""
    state = getattr(registry, "_builtin_state", None)
    target = Path(workspace).expanduser().resolve()
    if state is not None:
        state.workspace = target
        lsp = getattr(state, "lsp", None)
        setter = getattr(lsp, "set_workspace", None)
        if callable(setter):
            setter(target)
    return str(target)


def close_builtin_tools(registry: Any) -> None:
    """清理内置工具持有的后台 Shell、LSP 语言服务器与 Cron 调度线程。"""
    state = getattr(registry, "_builtin_state", None)
    if state is not None:
        state.close_all()


def register_builtin_tools(
    registry: Any,
    cfg: Any = None,
    *,
    workspace: str | Path | None = None,
    llm: Any = None,
    summarize: Callable[[str, str], str] | None = None,
    ask_user: Callable[[list[dict[str, Any]]], Any] | None = None,
    fetcher: Callable[[str, float], Any] | None = None,
    searcher: Callable[[str, int], list[dict[str, Any]]] | None = None,
    read_only_names: tuple[str, ...] | None = None,
    sandbox_mode: str | None = None,
    artifacts_dir: str | Path | None = None,
    lsp_servers: dict[str, list[str]] | None = None,
    lsp_enabled: bool | None = None,
    lsp_client_factory: Callable[[list[str], Path], Any] | None = None,
    cron_runner: Callable[[Any], str] | None = None,
    cron_tick_interval: float = 15.0,
    subagent_runner: Callable[[str, str, int | None], str] | None = None,
    tool_runner: Callable[[str, dict[str, Any]], str] | None = None,
    tool_provider: Callable[[], list[dict[str, Any]]] | None = None,
    plan_controller: Any = None,
    on_workspace_change: Callable[[Path], None] | None = None,
    register_advanced: bool = True,
) -> list[str]:
    """注册 Claude 风格内置工具，返回已注册工具名列表。

    - ``workspace``：文件/命令工具的根目录；缺省取 ``cfg.workspace`` 或当前进程目录；
    - ``llm`` / ``summarize``：WebFetch 的页面提取模型（可选，未提供时返回正文）；
    - ``ask_user``：AskUserQuestion 的交互回调 ``(questions) -> {question: answer}``；
    - ``fetcher``：WebFetch 抓取函数 ``(url, timeout) -> FetchedPage``，默认 urllib；
    - ``searcher``：WebSearch 搜索函数 ``(query, limit) -> [{title, url, snippet}]``，默认 DuckDuckGo HTML；
    - ``sandbox_mode``：Bash 沙箱模式（缺省取 ``cfg.sandbox_mode``）；
    - ``artifacts_dir`` / ``lsp_servers`` / ``lsp_enabled`` / ``lsp_client_factory``：
      Artifact 目录与 LSP 语言服务器配置（缺省取 cfg 对应字段）；
    - ``cron_runner(job) -> str``：Cron 到期任务执行回调（未提供时只登记不触发）；
    - ``subagent_runner(prompt, subagent_type, max_steps) -> str``：Agent 子代理执行回调；
    - ``tool_runner(name, arguments) -> str``：Workflow 工具步骤执行回调（应做权限校验）；
    - ``tool_provider() -> list[schema]``：ToolSearch 可检索的工具 schema 列表；
    - ``plan_controller``：规划模式控制器（EnterPlanMode / ExitPlanMode）；
    - ``on_workspace_change(path)``：EnterWorktree / ExitWorktree 切换工作目录后的同步回调。
    """
    if workspace is None and cfg is not None:
        workspace = getattr(cfg, "workspace", "") or None
    if sandbox_mode is None:
        sandbox_mode = str(getattr(cfg, "sandbox_mode", "off") or "off")
    if artifacts_dir is None and cfg is not None:
        artifacts_dir = getattr(cfg, "artifacts_dir", "") or None
    if lsp_servers is None and cfg is not None:
        lsp_servers = getattr(cfg, "lsp_servers", None) or {}
    if lsp_enabled is None and cfg is not None:
        lsp_enabled = bool(getattr(cfg, "lsp_enabled", True))
    artifacts_path = Path(artifacts_dir).expanduser().resolve() if artifacts_dir else None
    lsp_manager = None
    if lsp_enabled:
        from .lsp_client import LspManager

        lsp_manager = LspManager(
            _workspace_root(workspace),
            servers=lsp_servers,
            enabled=bool(lsp_enabled),
            client_factory=lsp_client_factory,
        )
    cron_store = None
    from .scheduler import CronStore

    cron_store = CronStore(cron_runner, tick_interval=cron_tick_interval)
    state = _BuiltinState(
        workspace=_workspace_root(workspace),
        ask_user=ask_user,
        fetcher=fetcher,
        searcher=searcher,
        sandbox_mode=str(sandbox_mode),
        pending_images=[],
        tool_provider=tool_provider,
        tool_runner=tool_runner,
        subagent_runner=subagent_runner,
        plan_controller=plan_controller,
        lsp=lsp_manager,
        cron_store=cron_store,
        artifacts_dir=artifacts_path,
        on_workspace_change=on_workspace_change,
    )
    if summarize is None and llm is not None:
        def _default_summarize(prompt: str, content: str) -> str:
            messages = [{
                "role": "user",
                "content": prompt_loader.get_prompt(
                    "web_fetch_extract", prompt=prompt, content=content
                ),
            }]
            resp = llm.invoke(messages)
            return str(getattr(resp, "content", "") or "").strip()

        state.summarize = _default_summarize
    elif summarize is not None:
        state.summarize = summarize

    handlers: dict[str, Callable[..., str]] = {
        "Read": _tool_read,
        "Write": _tool_write,
        "Edit": _tool_edit,
        "Glob": _tool_glob,
        "Grep": _tool_grep,
        "Bash": _tool_bash,
        "BashOutput": _tool_bash_output,
        "KillShell": _tool_kill_shell,
        "WebFetch": _tool_web_fetch,
        "WebSearch": _tool_web_search,
        "TaskCreate": _tool_task_create,
        "TaskGet": _tool_task_get,
        "TaskList": _tool_task_list,
        "TaskUpdate": _tool_task_update,
        "TodoWrite": _tool_todo_write,
        "AskUserQuestion": _tool_ask_user_question,
    }
    # Bash/Web 工具自身有更长超时，避免被默认 tool_timeout(30s) 提前截断
    tool_timeouts = {
        "Bash": 620.0, "BashOutput": 70.0, "KillShell": 15.0,
        "WebFetch": 60.0, "WebSearch": 60.0,
    }
    # 供 Pipeline.set_workspace / close 访问内置工具状态（后台进程、工作目录）
    registry._builtin_state = state
    if not hasattr(registry, "set_builtin_workspace"):
        registry.set_builtin_workspace = (
            lambda path: set_builtin_workspace(registry, path)
        )
        registry.close_builtin_tools = lambda: close_builtin_tools(registry)

    registered: list[str] = []
    for name in BASE_TOOL_NAMES:
        handler = handlers[name]

        def _make(fn: Callable[..., str]):
            def _call(**kwargs: Any) -> str:
                return fn(state, **kwargs)
            return _call

        description, keywords = _TOOL_META[name]
        registry.register(
            name,
            description,
            _make(handler),
            parameters=_SCHEMAS[name],
            keywords=list(keywords),
            timeout=tool_timeouts.get(name, 0.0),
        )
        registered.append(name)
    if register_advanced:
        from .advanced_tools import register_advanced_tools

        registered.extend(register_advanced_tools(registry, state))
    return registered
