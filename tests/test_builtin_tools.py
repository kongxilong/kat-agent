# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Claude 风格内置工具测试（全离线）：文件/命令/联网/任务/提问工具。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import (
    BUILTIN_READ_ONLY_TOOLS,
    BUILTIN_TOOL_NAMES,
    AgentRuntime,
    FetchedPage,
    InterruptController,
    Skill,
    ToolRegistry,
    register_builtin_tools,
)
from src.agentic.llm import LLMResponse
from src.agentic.permissions import PermissionConfig, PermissionManager


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "builtin_tools.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = False
    cfg.llm = LLMConfig()
    return cfg


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _registry(tmp_path: Path, **kwargs: Any) -> tuple[ToolRegistry, Path]:
    cfg = _cfg(tmp_path)
    ws = _workspace(tmp_path)
    reg = ToolRegistry(cfg)
    kwargs.setdefault("workspace", ws)
    register_builtin_tools(reg, cfg, **kwargs)
    return reg, ws


# ---------------------------------------------------------------------------
# 注册 / schema / 权限
# ---------------------------------------------------------------------------

def test_builtin_tools_registered_with_schemas_and_permission_modes(tmp_path):
    cfg = _cfg(tmp_path)
    ws = _workspace(tmp_path)
    reg = ToolRegistry(cfg)
    names = register_builtin_tools(reg, cfg, workspace=ws)
    assert names == list(BUILTIN_TOOL_NAMES)
    assert set(names) <= set(reg.tool_names())

    schemas = {s["name"]: s for s in reg.list_schemas()}
    assert schemas["Read"]["parameters"]["required"] == ["file_path"]
    assert schemas["Edit"]["parameters"]["required"] == ["file_path", "old_string", "new_string"]
    assert schemas["Glob"]["parameters"]["required"] == ["pattern"]
    assert schemas["Grep"]["parameters"]["properties"]["output_mode"]["enum"] == [
        "files_with_matches", "content", "count"
    ]
    assert schemas["Bash"]["parameters"]["required"] == ["command"]
    assert schemas["WebFetch"]["parameters"]["required"] == ["url"]
    assert schemas["WebSearch"]["parameters"]["required"] == ["query"]
    assert schemas["TaskCreate"]["parameters"]["required"] == ["subject"]
    assert schemas["TaskUpdate"]["parameters"]["properties"]["status"]["enum"] == [
        "pending", "in_progress", "completed", "deleted"
    ]
    assert schemas["AskUserQuestion"]["parameters"]["required"] == ["questions"]

    # 默认模式：只读类内置工具自动放行；写文件/命令/联网需审批
    default_pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
    for name in BUILTIN_READ_ONLY_TOOLS:
        assert default_pm.evaluate(name)[0] == "allow", name
    for name in ("Write", "Edit", "Bash", "WebFetch", "WebSearch"):
        assert default_pm.evaluate(name)[0] == "ask", name

    plan_pm = PermissionManager(PermissionConfig(enabled=True, mode="plan"))
    assert plan_pm.evaluate("Read")[0] == "allow"
    assert plan_pm.evaluate("Write")[0] == "deny"
    assert plan_pm.evaluate("Bash")[0] == "deny"
    # 单工具超时：Bash/Web 放宽，避免被默认 30s 截断
    assert reg.get("Bash").timeout >= 600
    assert reg.get("WebFetch").timeout > 0


# ---------------------------------------------------------------------------
# Read / Write / Edit
# ---------------------------------------------------------------------------

def test_read_write_edit_flow_and_guards(tmp_path):
    reg, ws = _registry(tmp_path)
    target = ws / "a.txt"
    target.write_text("hello\nworld\n", encoding="utf-8")

    out = reg.call("Read", {"file_path": "a.txt"})
    assert "     1\thello" in out and "     2\tworld" in out

    out = reg.call("Read", {"file_path": "a.txt", "offset": 2, "limit": 1})
    assert "world" in out and "hello" not in out and "more lines" not in out

    out = reg.call("Read", {"file_path": "a.txt", "offset": 9})
    assert out.startswith("Error:") and "beyond end of file" in out
    assert reg.call("Read", {"file_path": "missing.txt"}).startswith("Error: File does not exist")
    (ws / "bin.dat").write_bytes(b"\x00\x01\x02binary")
    assert "binary file" in reg.call("Read", {"file_path": "bin.dat"})

    # 未 Read 不允许写/编辑已有文件
    unread = ws / "unread.txt"
    unread.write_text("original\n", encoding="utf-8")
    assert "has not been read yet" in reg.call("Write", {"file_path": "unread.txt", "content": "x"})
    assert "has not been read yet" in reg.call(
        "Edit", {"file_path": "unread.txt", "old_string": "original", "new_string": "hi"}
    )
    assert unread.read_text(encoding="utf-8") == "original\n"

    out = reg.call("Write", {"file_path": "a.txt", "content": "line1\nline2\nline2\n"})
    assert "updated" in out
    assert target.read_text(encoding="utf-8") == "line1\nline2\nline2\n"

    # 新文件可直接 Write（自动建父目录）
    out = reg.call("Write", {"file_path": "sub/new.txt", "content": "nested"})
    assert "created" in out and (ws / "sub" / "new.txt").read_text(encoding="utf-8") == "nested"

    # Edit 唯一匹配 / 多匹配保护 / replace_all / 未找到 / 无变化
    reg.call("Read", {"file_path": "a.txt"})
    assert "Found 2 matches" in reg.call(
        "Edit", {"file_path": "a.txt", "old_string": "line2", "new_string": "L2"}
    )
    out = reg.call(
        "Edit", {"file_path": "a.txt", "old_string": "line2", "new_string": "L2", "replace_all": True}
    )
    assert "2 replacements" in out
    assert target.read_text(encoding="utf-8") == "line1\nL2\nL2\n"
    assert "not found" in reg.call(
        "Edit", {"file_path": "a.txt", "old_string": "nope", "new_string": "x"}
    )
    assert "exactly the same" in reg.call(
        "Edit", {"file_path": "a.txt", "old_string": "L2", "new_string": "L2"}
    )
    assert "non-empty" in reg.call(
        "Edit", {"file_path": "a.txt", "old_string": "", "new_string": "x"}
    )


# ---------------------------------------------------------------------------
# Glob / Grep
# ---------------------------------------------------------------------------

def test_glob_patterns_order_limit_and_braces(tmp_path):
    reg, ws = _registry(tmp_path)
    (ws / "a.py").write_text("a", encoding="utf-8")
    (ws / "b.txt").write_text("b", encoding="utf-8")
    (ws / "sub").mkdir()
    (ws / "sub" / "c.py").write_text("c", encoding="utf-8")
    (ws / "sub" / "d.json").write_text("{}", encoding="utf-8")
    os.utime(ws / "a.py", (1000, 1000))
    os.utime(ws / "sub" / "c.py", (2000, 2000))

    out = reg.call("Glob", {"pattern": "**/*.py"})
    lines = out.splitlines()
    assert lines == ["sub/c.py", "a.py"]  # 按 mtime 倒序

    out = reg.call("Glob", {"pattern": "*.{py,txt}"})
    assert set(out.splitlines()) == {"a.py", "b.txt"}

    out = reg.call("Glob", {"pattern": "**/*.py", "limit": 1})
    assert out.splitlines()[0] == "sub/c.py" and "more files" in out
    assert reg.call("Glob", {"pattern": "*.py", "limit": 1}) == "a.py"

    out = reg.call("Glob", {"pattern": "*.json", "path": "sub"})
    assert out == "sub/d.json"
    assert reg.call("Glob", {"pattern": "*.zzz"}) == "No files found"
    assert reg.call("Glob", {"pattern": ""}).startswith("Error:")


def test_grep_modes_filters_context_and_errors(tmp_path):
    reg, ws = _registry(tmp_path)
    (ws / "app.py").write_text("def hello():\n    return 'Hello world'\n# TODO fix\n", encoding="utf-8")
    (ws / "notes.md").write_text("TODO: write docs\n", encoding="utf-8")
    (ws / "sub").mkdir()
    (ws / "sub" / "util.py").write_text("print('hello')\n", encoding="utf-8")

    out = reg.call("Grep", {"pattern": "hello"})
    assert set(out.splitlines()) == {"app.py", "sub/util.py"}

    out = reg.call("Grep", {"pattern": "hello", "output_mode": "content"})
    assert "app.py:1:def hello():" in out and "sub/util.py:1:print('hello')" in out

    out = reg.call("Grep", {"pattern": "hello", "output_mode": "content", "-i": True, "type": "py"})
    assert "app.py:2:    return 'Hello world'" in out
    assert "notes.md" not in out

    out = reg.call("Grep", {"pattern": "TODO", "glob": "*.md"})
    assert out == "notes.md"

    out = reg.call("Grep", {"pattern": "hello", "output_mode": "content", "-i": True, "-C": 1})
    assert "app.py:2:    return 'Hello world'" in out
    # 上下文行使用 '-' 分隔
    assert "app.py-3-# TODO fix" in out

    out = reg.call("Grep", {"pattern": "hello", "output_mode": "count", "-i": True})
    assert "app.py:2" in out and "sub/util.py:1" in out and "Total: 3 matches" in out

    out = reg.call("Grep", {"pattern": "hello", "output_mode": "content", "head_limit": 1})
    assert "more entries" in out

    out = reg.call("Grep", {"pattern": "hello", "path": "app.py"})
    assert out == "app.py"
    assert reg.call("Grep", {"pattern": "zzz"}) == "No matches found"
    assert "invalid regular expression" in reg.call("Grep", {"pattern": "["})
    assert "Unknown file type" in reg.call("Grep", {"pattern": "x", "type": "nope"})
    assert "Invalid output_mode" in reg.call("Grep", {"pattern": "x", "output_mode": "bad"})

    # 跨行匹配
    out = reg.call(
        "Grep", {"pattern": r"def hello.*return 'Hello", "output_mode": "content", "multiline": True}
    )
    assert "app.py:1:" in out


# ---------------------------------------------------------------------------
# Bash
# ---------------------------------------------------------------------------

def test_bash_execution_exit_code_and_timeout(tmp_path):
    reg, ws = _registry(tmp_path)
    out = reg.call("Bash", {"command": "echo hi; pwd"})
    assert "Exit code: 0" in out and "hi" in out and str(ws) in out

    out = reg.call("Bash", {"command": "echo oops >&2; exit 3"})
    assert "Exit code: 3" in out and "Stderr:" in out and "oops" in out

    out = reg.call("Bash", {"command": "sleep 2", "timeout": 100})
    assert out.startswith("Error: Command timed out")

    assert reg.call("Bash", {"command": "   "}).startswith("Error: command is required")


# ---------------------------------------------------------------------------
# WebFetch / WebSearch
# ---------------------------------------------------------------------------

def test_webfetch_html_extraction_summarize_and_errors(tmp_path):
    html = (
        "<html><head><title>T</title><style>.x{color:red}</style></head>"
        "<body><h1>Title</h1><p>Hello <a href='https://example.com'>link</a></p>"
        "<script>alert(1)</script></body></html>"
    )

    def fetcher(url: str, timeout: float) -> FetchedPage:
        if "boom" in url:
            raise RuntimeError("network down")
        return FetchedPage(content_type="text/html; charset=utf-8", body=html.encode("utf-8"))

    reg, ws = _registry(tmp_path, fetcher=fetcher)
    out = reg.call("WebFetch", {"url": "https://example.com/page"})
    assert "Title" in out and "Hello" in out and "[link](https://example.com)" in out
    assert "alert" not in out and "color:red" not in out

    assert "URL must start with" in reg.call("WebFetch", {"url": "ftp://example.com"})
    assert "failed to fetch" in reg.call("WebFetch", {"url": "https://boom.test/"})

    seen: dict[str, str] = {}

    def summarize(prompt: str, content: str) -> str:
        seen["prompt"] = prompt
        seen["content"] = content
        return "摘要结果"

    reg2, _ = _registry(tmp_path, fetcher=fetcher, summarize=summarize)
    out = reg2.call("WebFetch", {"url": "https://example.com/page", "prompt": "提取标题"})
    assert "摘要结果" in out and seen["prompt"] == "提取标题" and "Hello" in seen["content"]

    # 抓取异常 / 空内容
    def empty_fetcher(url: str, timeout: float) -> FetchedPage:
        return FetchedPage(content_type="text/plain", body=b"   ")

    reg3, _ = _registry(tmp_path, fetcher=empty_fetcher)
    assert "no readable text" in reg3.call("WebFetch", {"url": "https://example.com/empty"})


def test_websearch_filters_and_errors(tmp_path):
    results = [
        {"title": "A", "url": "https://a.com/x", "snippet": "snippet a"},
        {"title": "B", "url": "https://docs.b.com/y", "snippet": "snippet b"},
        {"title": "C", "url": "https://c.org/z", "snippet": "snippet c"},
    ]

    def searcher(query: str, limit: int) -> list[dict[str, str]]:
        if query == "boom":
            raise RuntimeError("search down")
        return results

    reg, _ = _registry(tmp_path, searcher=searcher)
    out = reg.call("WebSearch", {"query": "hello"})
    assert "1. A" in out and "https://docs.b.com/y" in out and "snippet c" in out

    out = reg.call("WebSearch", {"query": "hello", "allowed_domains": ["b.com"]})
    assert "docs.b.com" in out and "a.com" not in out and "c.org" not in out

    out = reg.call("WebSearch", {"query": "hello", "blocked_domains": ["a.com", "b.com"]})
    assert "c.org" in out and "a.com" not in out and "b.com" not in out

    out = reg.call("WebSearch", {"query": "hello", "allowed_domains": ["nope.dev"]})
    assert out.startswith("No search results")
    assert "web search failed" in reg.call("WebSearch", {"query": "boom"})
    assert reg.call("WebSearch", {"query": ""}).startswith("Error:")


# ---------------------------------------------------------------------------
# 任务清单
# ---------------------------------------------------------------------------

def test_task_tools_and_todowrite(tmp_path):
    reg, _ = _registry(tmp_path)
    assert reg.call("TaskCreate", {"subject": "任务 A", "description": "说明"}) == (
        "Task #1 created successfully: 任务 A"
    )
    assert "Task #2 created successfully" in reg.call("TaskCreate", {"subject": "任务 B"})

    task = json.loads(reg.call("TaskGet", {"taskId": "1"}))
    assert task["subject"] == "任务 A" and task["status"] == "pending" and task["id"] == "1"
    assert "Task not found" in reg.call("TaskGet", {"taskId": "99"})

    assert "Updated task #2" in reg.call("TaskUpdate", {"taskId": "2", "status": "in_progress"})
    tasks = {t["id"]: t for t in json.loads(reg.call("TaskList", {}))}
    assert tasks["2"]["status"] == "in_progress"

    reg.call("TaskUpdate", {"taskId": "2", "addBlockedBy": ["1"]})
    tasks = {t["id"]: t for t in json.loads(reg.call("TaskList", {}))}
    assert tasks["2"]["blockedBy"] == ["1"] and tasks["1"]["blocks"] == ["2"]

    assert "Invalid status" in reg.call("TaskUpdate", {"taskId": "2", "status": "weird"})
    assert "no fields" in reg.call("TaskUpdate", {"taskId": "2"})
    assert "deleted" in reg.call("TaskUpdate", {"taskId": "2", "status": "deleted"})
    assert [t["id"] for t in json.loads(reg.call("TaskList", {}))] == ["1"]

    # TodoWrite 兼容：整体替换为待办清单
    out = reg.call("TodoWrite", {"todos": [
        {"content": "写测试", "status": "completed", "activeForm": "写测试中"},
        {"content": "跑回归", "status": "pending"},
    ]})
    assert "Todos have been modified successfully" in out
    tasks = json.loads(reg.call("TaskList", {}))
    assert [t["subject"] for t in tasks] == ["写测试", "跑回归"]
    assert tasks[0]["status"] == "completed" and tasks[1]["status"] == "pending"
    assert "Invalid todo status" in reg.call("TodoWrite", {"todos": [{"content": "x", "status": "bad"}]})


# ---------------------------------------------------------------------------
# AskUserQuestion
# ---------------------------------------------------------------------------

def test_ask_user_question_handler_validation_and_no_channel(tmp_path):
    questions = [{
        "question": "选哪个方案？",
        "header": "方案",
        "options": [
            {"label": "方案 A", "description": "先做 A"},
            {"label": "方案 B", "description": "先做 B"},
        ],
        "multiSelect": False,
    }]
    captured: dict[str, Any] = {}

    def handler(qs: list[dict[str, Any]]) -> dict[str, str]:
        captured["qs"] = qs
        return {"选哪个方案？": "方案 A"}

    reg, _ = _registry(tmp_path, ask_user=handler)
    out = json.loads(reg.call("AskUserQuestion", {"questions": questions}))
    assert out["answers"]["选哪个方案？"] == "方案 A"
    assert captured["qs"][0]["header"] == "方案" and captured["qs"][0]["options"][0]["label"] == "方案 A"

    assert "non-empty array" in reg.call("AskUserQuestion", {"questions": []})
    assert "label is required" in reg.call("AskUserQuestion", {
        "questions": [{"question": "q", "options": [{"description": "no label"}]}]
    })

    reg_no, _ = _registry(tmp_path)
    assert "没有可用的交互通道" in reg_no.call("AskUserQuestion", {"questions": questions})


# ---------------------------------------------------------------------------
# Runtime / Pipeline 接入
# ---------------------------------------------------------------------------

def test_runtime_auto_attaches_registered_builtin_tools(tmp_path):
    cfg = _cfg(tmp_path)
    ws = _workspace(tmp_path)
    reg = ToolRegistry(cfg)
    reg.register("echo", "回显", lambda text: text)
    register_builtin_tools(reg, cfg, workspace=ws)

    class _Scripted:
        def __init__(self) -> None:
            self.bound: list[dict[str, Any]] = []

        def bind_tools(self, tools: Any) -> "_Scripted":
            self.bound = list(tools or [])
            return self

        def invoke(self, messages: Any) -> LLMResponse:
            return LLMResponse(content="ok")

    llm = _Scripted()
    pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
    rt = AgentRuntime(cfg, reg, llm=llm, permissions=pm, interrupt=InterruptController(install_signal=False))
    skill = Skill(name="s", description="d", content="c", tools=["echo"])
    res = rt.run("你好", skills=[skill], tool_names=None)
    assert res.answer == "ok"
    bound = {t["name"] for t in llm.bound}
    assert set(BUILTIN_TOOL_NAMES) <= bound
    assert set(BUILTIN_TOOL_NAMES) <= set(res.selected_tools)

    # 显式 tool_names 时才限制工具集
    rt.run("你好", skills=[], tool_names=["echo"])
    assert [t["name"] for t in llm.bound] == ["echo"]


def test_pipeline_registers_builtin_tools_and_can_disable(tmp_path):
    from src.agentic.pipeline import AgenticPipeline

    cfg = _cfg(tmp_path)
    cfg.permissions.enabled = True
    cfg.permissions.mode = "default"
    pipe = AgenticPipeline(cfg, llm=_NoToolLLM(), extra_tools=True)
    try:
        assert pipe.registry.has("Read") and pipe.registry.has("Bash")
        assert pipe.permissions.evaluate("Read")[0] == "allow"
        assert pipe.permissions.evaluate("Write")[0] == "ask"
        # 未注入提问通道时 AskUserQuestion 返回可读错误
        out = pipe.registry.call("AskUserQuestion", {"questions": [{
            "question": "q", "options": [{"label": "a"}],
        }]})
        assert "没有可用的交互通道" in out
        # 注入回调后生效
        pipe.set_ask_user_handler(lambda qs: {qs[0]["question"]: "a"})
        out = json.loads(pipe.registry.call("AskUserQuestion", {"questions": [{
            "question": "q", "options": [{"label": "a"}],
        }]}))
        assert out["answers"]["q"] == "a"
    finally:
        pipe.close()

    cfg2 = _cfg(tmp_path)
    cfg2.builtin_tools_enabled = False
    pipe2 = AgenticPipeline(cfg2, llm=_NoToolLLM(), extra_tools=False)
    try:
        assert not pipe2.registry.has("Read")
    finally:
        pipe2.close()


class _NoToolLLM:
    def bind_tools(self, tools: Any) -> "_NoToolLLM":
        return self

    def invoke(self, messages: Any) -> LLMResponse:
        return LLMResponse(content="ok")
