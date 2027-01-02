# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""扩展内置工具与平台编排能力测试（全离线）。

覆盖：子代理 Agent、EnterPlanMode/ExitPlanMode、ToolSearch、NotebookEdit、LSP（含 stdio 分帧）、
Read 图片多模态注入、EnterWorktree/ExitWorktree、Cron、Monitor、Workflow、Artifact、
Bash 沙箱包装、token_window 默认值与权限分类。
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import (
    AgentRuntime,
    InterruptController,
    PlanModeController,
    ToolRegistry,
    close_builtin_tools,
    register_builtin_tools,
)
from src.agentic.harness.builtin_names import BUILTIN_TOOL_NAMES
from src.agentic.harness.lsp_client import (
    LspManager,
    StdioLspClient,
    encode_lsp_message,
    format_lsp_result,
    read_lsp_message,
)
from src.agentic.harness.sandbox import build_sandbox_command, build_seatbelt_profile
from src.agentic.harness.scheduler import CronError, CronStore, parse_cron
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.permissions import PermissionConfig, PermissionManager, is_read_only_tool
from src.agentic.pipeline import AgenticPipeline
from src.agentic.storage import LocalStore

SAMPLE_SKILLS = Path(__file__).resolve().parents[1] / "example" / "agentic" / "skills"
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _cfg(tmp_path: Path, **overrides: Any) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "adv.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.skills_dir = str(SAMPLE_SKILLS)
    cfg.llm = LLMConfig()
    cfg.rerank_enabled = False
    cfg.log_enabled = False
    cfg.tool_retry_backoff = 0.0
    cfg.artifacts_dir = str(tmp_path / "artifacts")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _reg(tmp_path: Path, ws: Path, **kwargs: Any) -> tuple[ToolRegistry, AgenticConfig]:
    cfg = _cfg(tmp_path)
    reg = ToolRegistry(cfg)
    register_builtin_tools(reg, cfg, workspace=ws, **kwargs)
    return reg, cfg


class _SeqLLM:
    def __init__(self, responses: list[LLMResponse] | None = None):
        self._responses = list(responses or [])
        self.calls: list[list[dict[str, Any]]] = []

    def bind_tools(self, tools: Any) -> "_SeqLLM":
        return self

    def invoke(self, messages: Any) -> LLMResponse:
        self.calls.append([dict(m) for m in messages])
        if not self._responses:
            return LLMResponse(content="done")
        return self._responses.pop(0)


# ---------------------------------------------------------------------------
# 注册 / 权限 / 配置
# ---------------------------------------------------------------------------

def test_advanced_tools_registered_and_classified(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    reg, _ = _reg(tmp_path, ws)
    try:
        for name in BUILTIN_TOOL_NAMES:
            assert reg.has(name), name
        assert reg.has("Agent") and reg.has("EnterPlanMode") and reg.has("ExitPlanMode")
        assert reg.has("ToolSearch") and reg.has("NotebookEdit") and reg.has("LSP")
        assert reg.has("EnterWorktree") and reg.has("ExitWorktree")
        assert reg.has("CronCreate") and reg.has("CronDelete") and reg.has("CronList")
        assert reg.has("Monitor") and reg.has("Workflow") and reg.has("Artifact")
        for name in ("ToolSearch", "LSP", "Monitor", "CronList", "EnterPlanMode", "ExitPlanMode"):
            assert is_read_only_tool(name), name
        for name in ("Agent", "NotebookEdit", "Workflow", "Artifact", "CronCreate", "EnterWorktree"):
            assert not is_read_only_tool(name), name

        pm_default = PermissionManager(PermissionConfig(enabled=True, mode="default"))
        assert pm_default.evaluate("ToolSearch")[0] == "allow"
        assert pm_default.evaluate("NotebookEdit")[0] == "ask"

        pm_edit = PermissionManager(PermissionConfig(enabled=True, mode="accept_edits"))
        assert pm_edit.evaluate("NotebookEdit")[0] == "allow"
        assert pm_edit.evaluate("LSP")[0] == "allow"
        assert pm_edit.evaluate("Workflow")[0] == "ask"

        pm_plan = PermissionManager(PermissionConfig(enabled=True, mode="plan"))
        assert pm_plan.evaluate("ExitPlanMode")[0] == "allow"
        assert pm_plan.evaluate("NotebookEdit")[0] == "deny"
        assert pm_plan.evaluate("Agent")[0] == "deny"
        assert pm_plan.evaluate("LSP")[0] == "allow"
    finally:
        close_builtin_tools(reg)


def test_token_window_default_and_new_config_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = AgenticConfig()
    assert cfg.token_window == 128000
    assert cfg.token_window_for("unknown-model") == 128000
    assert cfg.sandbox_mode == "off"
    assert cfg.lsp_enabled is True
    assert cfg.lsp_servers == {}
    assert cfg.artifacts_dir.replace("\\", "/").endswith("artifacts")

    monkeypatch.setenv("KAT_AGENTIC_SANDBOX_MODE", "strict")
    monkeypatch.setenv("KAT_AGENTIC_LSP_SERVERS", '{"python": ["pyright-langserver", "--stdio"]}')
    loaded = AgenticConfig.load(tmp_path / "missing-conf.yaml")
    assert loaded.sandbox_mode == "strict"
    assert loaded.lsp_servers == {"python": ["pyright-langserver", "--stdio"]}
    monkeypatch.setenv("KAT_AGENTIC_SANDBOX_MODE", "bogus")
    assert AgenticConfig.load(tmp_path / "missing-conf.yaml").sandbox_mode == "off"


# ---------------------------------------------------------------------------
# 图片多模态读取
# ---------------------------------------------------------------------------

def test_read_image_injects_multimodal_message_and_sanitizes_history(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "pixel.png").write_bytes(_PNG_1X1)
    reg, cfg = _reg(tmp_path, ws)
    pm = PermissionManager(PermissionConfig(enabled=True, mode="auto"))
    llm = _SeqLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="call_img", name="Read", arguments={"file_path": "pixel.png"}),
        ]),
        LLMResponse(content="看到了一个像素点"),
    ])
    rt = AgentRuntime(
        cfg, reg, llm=llm, skills=[], permissions=pm,
        interrupt=InterruptController(install_signal=False),
    )
    try:
        result = rt.run("看下 pixel.png", conversation_id="conv_image", tool_names=None)
        assert result.answer == "看到了一个像素点"
        tool_msgs = [m for m in result.messages if m["role"] == "tool"]
        assert any("Image file:" in str(m["content"]) for m in tool_msgs)

        second_call = llm.calls[-1]
        last_user = [m for m in second_call if m["role"] == "user"][-1]
        content = last_user["content"]
        assert isinstance(content, list)
        assert content[0]["type"] == "text" and "<system-reminder>" in content[0]["text"]
        image_blocks = [b for b in content if b.get("type") == "image_url"]
        assert len(image_blocks) == 1
        url = image_blocks[0]["image_url"]["url"]
        assert url.startswith("data:image/png;base64,") and "iVBORw0KGgo" in url

        # 最终结果与跨轮会话历史已做脱敏：不含 base64，仅 [image] 占位
        dumped = json.dumps(result.messages, ensure_ascii=False)
        assert "iVBORw0KGgo" not in dumped
        assert "[image]" in dumped
        stored = rt._conversations.get("conv_image") or []
        assert any("[image]" in str(m.get("content", "")) for m in stored)
        assert "iVBORw0KGgo" not in json.dumps(stored, ensure_ascii=False)
    finally:
        close_builtin_tools(reg)


# ---------------------------------------------------------------------------
# ToolSearch / 规划模式 / NotebookEdit
# ---------------------------------------------------------------------------

def test_tool_search_select_and_keywords(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _cfg(tmp_path)
    reg = ToolRegistry(cfg)
    register_builtin_tools(reg, cfg, workspace=ws, tool_provider=lambda: reg.list_schemas())
    try:
        selected = json.loads(reg.call("ToolSearch", {"query": "select:Read,Bash"}))
        assert [t["name"] for t in selected["tools"]] == ["Read", "Bash"]
        assert "parameters" in selected["tools"][0]

        kw = json.loads(reg.call("ToolSearch", {"query": "搜索代码 grep"}))
        names = [t["name"] for t in kw["tools"]]
        assert "Grep" in names

        limited = json.loads(reg.call("ToolSearch", {"query": "file", "max_results": 1}))
        assert len(limited["tools"]) == 1

        assert reg.call("ToolSearch", {"query": "select:NotARealTool"}).startswith("No tools matched")
        assert reg.call("ToolSearch", {"query": ""}).startswith("Error:")
    finally:
        close_builtin_tools(reg)


def test_plan_mode_enter_and_exit_with_approval(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
    answers: list[dict[str, Any]] = []
    approve = {"value": True}

    def ask_user(questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers.append(questions[0])
        return {questions[0]["question"]: "批准并执行" if approve["value"] else "继续规划"}

    controller = PlanModeController(pm, ask_user=ask_user)
    reg, _cfg_obj = _reg(tmp_path, ws, plan_controller=controller)
    try:
        entered = reg.call("EnterPlanMode", {"reason": "先分析"})
        assert "规划模式" in entered
        assert pm.mode == "plan"
        assert pm.evaluate("Write")[0] == "deny"
        assert pm.evaluate("Read")[0] == "allow"

        approve["value"] = False
        rejected = reg.call("ExitPlanMode", {"plan": "1. 修改 a.py"})
        assert "尚未批准" in rejected
        assert pm.mode == "plan"
        assert answers and "是否批准" in answers[-1]["question"]

        approve["value"] = True
        approved = reg.call("ExitPlanMode", {"plan": "1. 修改 a.py"})
        assert "计划已批准" in approved and "default" in approved
        assert pm.mode == "default"

        assert reg.call("ExitPlanMode", {"plan": ""}).startswith("Error:")
    finally:
        close_builtin_tools(reg)


def test_notebook_edit_replace_insert_delete(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    nb = {
        "cells": [{
            "cell_type": "code", "id": "c1", "metadata": {},
            "source": ["print(1)\n"], "outputs": [], "execution_count": None,
        }],
        "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
    }
    (ws / "nb.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    reg, _cfg_obj = _reg(tmp_path, ws)
    try:
        guard = reg.call("NotebookEdit", {
            "notebook_path": "nb.ipynb", "cell_id": "c1", "new_source": "print(2)\n",
        })
        assert "not been read" in guard
        assert "print(1)" in reg.call("Read", {"file_path": "nb.ipynb"})

        out = reg.call("NotebookEdit", {
            "notebook_path": "nb.ipynb", "cell_id": "c1", "new_source": "print(2)\n",
            "edit_mode": "replace",
        })
        assert "Replaced cell c1" in out
        data = json.loads((ws / "nb.ipynb").read_text(encoding="utf-8"))
        assert data["cells"][0]["source"] == ["print(2)\n"]

        out = reg.call("NotebookEdit", {
            "notebook_path": "nb.ipynb", "cell_id": "c1", "new_source": "# 标题\n",
            "cell_type": "markdown", "edit_mode": "insert",
        })
        assert "Inserted new markdown cell" in out
        data = json.loads((ws / "nb.ipynb").read_text(encoding="utf-8"))
        assert len(data["cells"]) == 2
        assert data["cells"][1]["cell_type"] == "markdown"
        assert data["cells"][1]["source"] == ["# 标题\n"]
        assert "outputs" not in data["cells"][1]

        out = reg.call("NotebookEdit", {
            "notebook_path": "nb.ipynb", "cell_number": 1, "edit_mode": "delete",
        })
        assert "Deleted cell" in out
        data = json.loads((ws / "nb.ipynb").read_text(encoding="utf-8"))
        assert len(data["cells"]) == 1
        assert data["cells"][0]["id"] == "c1"

        assert reg.call("NotebookEdit", {
            "notebook_path": "nb.ipynb", "cell_number": 9, "edit_mode": "delete",
        }).startswith("Error:")
        assert reg.call("NotebookEdit", {
            "notebook_path": "nb.ipynb", "edit_mode": "bogus",
        }).startswith("Error:")
    finally:
        close_builtin_tools(reg)


# ---------------------------------------------------------------------------
# LSP
# ---------------------------------------------------------------------------

class _FakeLspClient:
    def __init__(self, workspace: Path, path: Path):
        self.workspace = workspace
        self.path = path
        self.closed = False

    def request_for_file(self, path: Path, method: str, extra: dict[str, Any]) -> Any:
        if method == "textDocument/documentSymbol":
            return [{"name": "hello", "kind": 12, "range": {"start": {"line": 0, "character": 0}}}]
        if method == "textDocument/hover":
            return {"contents": {"kind": "markdown", "value": "```python\ndef hello() -> str\n```"}}
        if method == "textDocument/definition":
            return [{"uri": path.as_uri(), "range": {"start": {"line": 9, "character": 4}}}]
        if method == "textDocument/prepareCallHierarchy":
            return [{
                "name": "hello", "kind": 12, "uri": path.as_uri(),
                "selectionRange": {"start": {"line": 0, "character": 0}},
            }]
        return []

    def request_workspace(self, method: str, params: dict[str, Any]) -> Any:
        if method == "workspace/symbol":
            return [{
                "name": "hello", "kind": 12,
                "location": {
                    "uri": self.path.as_uri(),
                    "range": {"start": {"line": 2, "character": 0}},
                },
            }]
        if method == "callHierarchy/incomingCalls":
            return [{
                "from": {
                    "name": "main", "kind": 12, "uri": self.path.as_uri(),
                    "selectionRange": {"start": {"line": 20, "character": 0}},
                },
                "fromRanges": [{"start": {"line": 21, "character": 4}}],
            }]
        if method == "callHierarchy/outgoingCalls":
            return [{
                "to": {
                    "name": "helper", "kind": 12, "uri": self.path.as_uri(),
                    "selectionRange": {"start": {"line": 30, "character": 0}},
                },
                "fromRanges": [],
            }]
        return []

    def close(self) -> None:
        self.closed = True


def test_lsp_tool_operations_and_close(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    src = ws / "a.py"
    src.write_text("def hello():\n    return 'hi'\n", encoding="utf-8")
    (ws / "b.txt").write_text("plain", encoding="utf-8")
    fake_clients: list[_FakeLspClient] = []

    def factory(cmd: list[str], root: Path) -> _FakeLspClient:
        client = _FakeLspClient(ws, src)
        fake_clients.append(client)
        return client

    reg, _cfg_obj = _reg(
        tmp_path, ws,
        lsp_servers={"python": [sys.executable, "-c", "pass"]},
        lsp_client_factory=factory,
    )
    try:
        symbols = reg.call("LSP", {
            "operation": "documentSymbol", "filePath": "a.py", "line": 1, "character": 1,
        })
        assert "Function hello" in symbols and "a.py:1:1" in symbols

        hover = reg.call("LSP", {
            "operation": "hover", "filePath": "a.py", "line": 1, "character": 1,
        })
        assert "def hello() -> str" in hover

        definition = reg.call("LSP", {
            "operation": "goToDefinition", "filePath": "a.py", "line": 2, "character": 12,
        })
        assert "a.py:10:5" in definition

        ws_symbol = reg.call("LSP", {
            "operation": "workspaceSymbol", "filePath": "a.py", "query": "hello",
        })
        assert "Function hello" in ws_symbol and "a.py:3:1" in ws_symbol

        incoming = reg.call("LSP", {
            "operation": "incomingCalls", "filePath": "a.py", "line": 1, "character": 1,
        })
        assert "Function main" in incoming and "a.py:21:1" in incoming and "L22:5" in incoming

        outgoing = reg.call("LSP", {
            "operation": "outgoingCalls", "filePath": "a.py", "line": 1, "character": 1,
        })
        assert "Function helper" in outgoing

        assert reg.call("LSP", {
            "operation": "bogus", "filePath": "a.py",
        }).startswith("Error:")
        assert "不支持的文件类型" in reg.call("LSP", {
            "operation": "documentSymbol", "filePath": "b.txt",
        })
        assert reg.call("LSP", {
            "operation": "documentSymbol", "filePath": "missing.py",
        }).startswith("Error:")
    finally:
        close_builtin_tools(reg)
    assert fake_clients and all(c.closed for c in fake_clients)


def test_lsp_framing_and_stdio_roundtrip(tmp_path: Path):
    payload = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    raw = encode_lsp_message(payload)
    assert raw.startswith(b"Content-Length: ")
    stream = io.BytesIO(raw)
    assert read_lsp_message(stream) == payload
    assert read_lsp_message(stream) is None

    server = tmp_path / "fake_lsp.py"
    server.write_text(
        "import json, sys\n"
        "def read():\n"
        "    headers = {}\n"
        "    while True:\n"
        "        line = sys.stdin.buffer.readline()\n"
        "        if not line:\n"
        "            return None\n"
        "        if line in (b'\\r\\n', b'\\n'):\n"
        "            break\n"
        "        k, _, v = line.decode().partition(':')\n"
        "        headers[k.strip().lower()] = v.strip()\n"
        "    body = sys.stdin.buffer.read(int(headers['content-length']))\n"
        "    return json.loads(body)\n"
        "def send(obj):\n"
        "    data = json.dumps(obj).encode()\n"
        "    sys.stdout.buffer.write(f'Content-Length: {len(data)}\\r\\n\\r\\n'.encode() + data)\n"
        "    sys.stdout.buffer.flush()\n"
        "while True:\n"
        "    msg = read()\n"
        "    if msg is None:\n"
        "        break\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        send({'jsonrpc': '2.0', 'id': msg['id'], 'result': {'capabilities': {}}})\n"
        "    elif method == 'textDocument/documentSymbol':\n"
        "        send({'jsonrpc': '2.0', 'id': msg['id'], 'result': [\n"
        "            {'name': 'foo', 'kind': 12, 'range': {'start': {'line': 0, 'character': 0}}}\n"
        "        ]})\n"
        "    else:\n"
        "        send({'jsonrpc': '2.0', 'id': msg['id'], 'result': []})\n",
        encoding="utf-8",
    )
    target = tmp_path / "demo.py"
    target.write_text("def foo():\n    pass\n", encoding="utf-8")
    client = StdioLspClient([sys.executable, str(server)], tmp_path, timeout=8.0)
    try:
        client.start()
        result = client.request_for_file(target, "textDocument/documentSymbol", {})
        assert result == [{"name": "foo", "kind": 12, "range": {"start": {"line": 0, "character": 0}}}]
    finally:
        client.close()

    manager = LspManager(tmp_path, servers={"python": [sys.executable, str(server)]})
    try:
        assert manager.language_for("x.py") == "python"
        out = format_lsp_result(
            "documentSymbol",
            [{"name": "foo", "kind": 12, "range": {"start": {"line": 0, "character": 0}}}],
            tmp_path,
        )
        assert "Function foo" in out
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# Agent 子代理
# ---------------------------------------------------------------------------

def test_agent_tool_validation_and_depth_guard(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    seen: list[tuple[str, str, int | None]] = []

    def runner(prompt: str, stype: str, steps: int | None) -> str:
        seen.append((prompt, stype, steps))
        if prompt == "outer":
            return reg.call("Agent", {"prompt": "inner"})
        return f"done:{prompt}:{stype}:{steps}"

    reg, _cfg_obj = _reg(tmp_path, ws, subagent_runner=runner)
    try:
        assert reg.call("Agent", {"prompt": ""}).startswith("Error:")
        assert reg.call("Agent", {"prompt": "x", "subagent_type": "bad"}).startswith("Error:")
        out = reg.call("Agent", {
            "prompt": "分析", "subagent_type": "explore", "max_steps": 5,
        })
        assert "[subagent:explore]" in out and "done:分析:explore:5" in out
        assert seen[-1] == ("分析", "explore", 5)

        nested = reg.call("Agent", {"prompt": "outer"})
        assert "嵌套深度已达上限" in nested
    finally:
        close_builtin_tools(reg)

    bare_cfg = _cfg(tmp_path)
    bare_reg = ToolRegistry(bare_cfg)
    register_builtin_tools(bare_reg, bare_cfg, workspace=ws)
    try:
        assert "subagent_runner" in bare_reg.call("Agent", {"prompt": "x"})
    finally:
        close_builtin_tools(bare_reg)


def test_agent_subagent_integration_with_pipeline(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("print('hi')\n", encoding="utf-8")
    cfg = _cfg(
        tmp_path, workspace=str(ws), agent_profile="coding",
        permissions=PermissionConfig(enabled=True, mode="auto"),
    )
    llm = _SeqLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="call_agent", name="Agent",
                     arguments={"prompt": "探索项目结构", "subagent_type": "explore"}),
        ]),
        LLMResponse(content="结论：只有 app.py"),
        LLMResponse(content="子代理发现：只有 app.py"),
    ])
    store = LocalStore(cfg.db_path, dim=cfg.embed_dim)
    try:
        pipe = AgenticPipeline(cfg, store=store, llm=llm, skills=[])
        try:
            resp = pipe.handle("帮我看看项目结构", conversation_id="conv_agent", use_cache=False)
            assert resp.answer == "子代理发现：只有 app.py"
            systems = [call[0]["content"] for call in llm.calls]
            assert any("只读探索子代理" in s for s in systems)
            # 父 run 的 tool 消息包含子代理结果
            tool_msgs = [
                m.get("content", "")
                for call in llm.calls for m in call
                if m.get("role") == "tool"
            ]
            assert any("结论：只有 app.py" in str(t) for t in tool_msgs)

            # Workflow 工具步骤执行器会过权限闸门（default 模式下 Write 被拒绝）
            gate_cfg = _cfg(
                tmp_path, workspace=str(ws),
                permissions=PermissionConfig(enabled=True, mode="default"),
            )
            gate_pipe = AgenticPipeline(gate_cfg, store=store, llm=_SeqLLM(), skills=[])
            try:
                denied = json.loads(gate_pipe._run_workflow_tool(
                    "Write", {"file_path": "x.txt", "content": "1"}
                ))
                assert denied["ok"] is False and denied["error"] == "permission_denied"
                allowed = gate_pipe._run_workflow_tool("Read", {"file_path": "app.py"})
                assert "print('hi')" in allowed
            finally:
                gate_pipe.close()
        finally:
            pipe.close()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Git Worktree
# ---------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_worktree_enter_exit_keep_and_remove(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    env_cmds = ["git", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run([*env_cmds, "commit", "-q", "-m", "init"], cwd=repo, check=True)

    changes: list[Path] = []
    reg, _cfg_obj = _reg(tmp_path, repo, on_workspace_change=changes.append)
    try:
        out = reg.call("EnterWorktree", {"name": "Feature-1"})
        assert "已创建并切换到 Git worktree" in out
        wt = repo / ".kat" / "worktrees" / "feature-1"
        assert wt.is_dir()
        state = reg._builtin_state
        assert state.workspace == wt.resolve()
        assert changes and changes[-1] == wt.resolve()
        reg.call("Write", {"file_path": "only-in-wt.txt", "content": "x"})
        assert (wt / "only-in-wt.txt").exists() and not (repo / "only-in-wt.txt").exists()

        out = reg.call("ExitWorktree", {"action": "keep"})
        assert "恢复工作目录" in out and "已保留 worktree" in out
        assert state.workspace == repo.resolve()
        assert wt.exists()

        # 再次进入另一个 worktree 并在退出时移除
        reg.call("EnterWorktree", {"name": "tmp2"})
        wt2 = repo / ".kat" / "worktrees" / "tmp2"
        assert wt2.is_dir()
        out = reg.call("ExitWorktree", {"action": "remove"})
        assert "已移除 worktree" in out
        assert not wt2.exists()
        branches = subprocess.run(
            ["git", "branch", "--list", "worktree-tmp2"], cwd=repo,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert branches == ""
        assert reg.call("ExitWorktree", {}).startswith("Error:")
    finally:
        close_builtin_tools(reg)

    # 非 git 目录
    plain = tmp_path / "plain"
    plain.mkdir()
    plain_reg, _ = _reg(tmp_path, plain)
    try:
        assert "不是 Git 仓库" in plain_reg.call("EnterWorktree", {"name": "x"})
    finally:
        close_builtin_tools(plain_reg)


# ---------------------------------------------------------------------------
# Cron / Monitor / Workflow / Artifact
# ---------------------------------------------------------------------------

def test_cron_parse_store_and_tools(tmp_path: Path):
    sched = parse_cron("*/15 * * * *")
    assert sched.minutes == frozenset({0, 15, 30, 45})
    nxt = sched.next_fire(datetime(2027, 1, 2, 10, 7))
    assert nxt == datetime(2027, 1, 2, 10, 15)
    daily = parse_cron("@daily")
    assert daily.next_fire(datetime(2027, 1, 2, 10, 7)) == datetime(2027, 1, 3, 0, 0)
    with pytest.raises(CronError):
        parse_cron("bad expr")
    with pytest.raises(CronError):
        parse_cron("61 * * * *")

    fired: list[str] = []

    def runner(job: Any) -> str:
        fired.append(job.id)
        return "ok:" + job.prompt

    store = CronStore(runner)
    try:
        job = store.add("*/5 * * * *", "巡检", name="check")
        assert job.next_run is not None
        assert store.tick(now=job.next_run.replace(second=0) - __import__("datetime").timedelta(minutes=1)) == []
        fired_ids = store.tick(now=job.next_run)
        assert fired_ids == [job.id] and fired == [job.id]
        current = store.get(job.id)
        assert current is not None and current.last_result == "ok:巡检"
        assert current.next_run is not None and current.next_run > job.created_at
        assert store.delete(job.id) is True and store.delete(job.id) is False

        once = store.add("* * * * *", "一次性", recurring=False)
        assert store.tick(now=once.next_run) == [once.id]
        assert store.get(once.id) is None
    finally:
        store.stop()

    ws = tmp_path / "ws"
    ws.mkdir()
    reg, _cfg_obj = _reg(tmp_path, ws, cron_runner=runner, cron_tick_interval=3600)
    try:
        created = json.loads(reg.call("CronCreate", {
            "cron": "0 9 * * *", "prompt": "早报", "name": "日报",
        }))
        assert created["ok"] is True and created["id"]
        assert created["next_run"].endswith("09:00:00")
        listing = json.loads(reg.call("CronList", {}))
        assert listing["count"] == 1 and listing["jobs"][0]["prompt"] == "早报"
        assert listing["scheduler_running"] is True
        deleted = reg.call("CronDelete", {"job_id": created["id"]})
        assert "deleted" in deleted
        assert reg.call("CronDelete", {"job_id": created["id"]}).startswith("Error:")
        assert reg.call("CronCreate", {"cron": "bad", "prompt": "x"}).startswith("Error:")
    finally:
        close_builtin_tools(reg)


def test_monitor_shell_output_and_file_pattern(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    reg, _cfg_obj = _reg(tmp_path, ws)
    try:
        out = reg.call("Bash", {
            "command": "sleep 0.2; echo READY-line; sleep 10", "run_in_background": True,
        })
        bid = out.split("ID: ")[1].split()[0]
        matched = reg.call("Monitor", {
            "bash_id": bid, "pattern": "READY", "timeout": 5000, "poll_interval": 100,
        })
        assert "Status: matched" in matched and "READY-line" in matched

        log = ws / "app.log"
        log.write_text("booting\n", encoding="utf-8")
        timeout_out = reg.call("Monitor", {
            "file_path": "app.log", "pattern": "ready", "timeout": 400, "poll_interval": 100,
        })
        assert "Status: timeout" in timeout_out and "booting" in timeout_out

        timer = threading.Timer(0.2, lambda: log.write_text("booting\nready now\n", encoding="utf-8"))
        timer.start()
        try:
            matched_file = reg.call("Monitor", {
                "file_path": "app.log", "pattern": "ready", "timeout": 3000, "poll_interval": 100,
            })
        finally:
            timer.cancel()
        assert "Status: matched" in matched_file and "ready now" in matched_file

        assert reg.call("Monitor", {}).startswith("Error:")
        assert reg.call("Monitor", {"bash_id": bid, "file_path": "app.log"}).startswith("Error:")
        assert reg.call("Monitor", {"file_path": "app.log"}).startswith("Error:")
        assert reg.call("Monitor", {"bash_id": bid, "pattern": "(", "timeout": 200}).startswith("Error:")
    finally:
        close_builtin_tools(reg)


def test_workflow_dag_prompt_placeholders_and_failure(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[tuple[str, str]] = []

    def tool_runner(name: str, args: dict[str, Any]) -> str:
        calls.append((name, json.dumps(args, ensure_ascii=False)))
        if name == "Echo":
            return f"echo:{args.get('text', '')}"
        if name == "Fail":
            return "Error: boom"
        return ""

    def subagent_runner(prompt: str, stype: str, steps: int | None) -> str:
        return f"agent[{stype}]:{prompt}"

    reg, _cfg_obj = _reg(
        tmp_path, ws, tool_runner=tool_runner, subagent_runner=subagent_runner
    )
    try:
        out = json.loads(reg.call("Workflow", {
            "name": "demo",
            "steps": [
                {"id": "a", "tool": "Echo", "arguments": {"text": "hello"}},
                {"id": "b", "tool": "Echo", "arguments": {"text": "{{steps.a.result}} world"},
                 "depends_on": ["a"]},
                {"id": "c", "agent": "总结 {{steps.b.result}}", "subagent_type": "explore",
                 "depends_on": ["b"]},
            ],
        }))
        assert out["ok"] is True and out["name"] == "demo"
        steps = {s["id"]: s for s in out["steps"]}
        assert steps["a"]["result"] == "echo:hello"
        assert steps["b"]["result"] == "echo:echo:hello world"
        assert steps["c"]["result"] == "agent[explore]:总结 echo:echo:hello world"

        failed = json.loads(reg.call("Workflow", {
            "name": "partial", "fail_fast": False,
            "steps": [
                {"id": "f", "tool": "Fail"},
                {"id": "d", "tool": "Echo", "arguments": {"text": "after"},
                 "depends_on": ["f"]},
                {"id": "e", "tool": "Echo", "arguments": {"text": "independent"}},
            ],
        }))
        assert failed["ok"] is False
        by_id = {s["id"]: s for s in failed["steps"]}
        assert by_id["f"]["ok"] is False
        assert by_id["d"]["ok"] is False and "dependency failed" in by_id["d"]["error"]
        assert by_id["e"]["ok"] is True and by_id["e"]["result"] == "echo:independent"

        cycle = reg.call("Workflow", {"steps": [
            {"id": "x", "tool": "Echo", "depends_on": ["y"]},
            {"id": "y", "tool": "Echo", "depends_on": ["x"]},
        ]})
        assert "cycle" in cycle
        both = reg.call("Workflow", {"steps": [
            {"id": "x", "tool": "Echo", "agent": "x"},
        ]})
        assert "exactly one" in both
        assert reg.call("Workflow", {"steps": []}).startswith("Error:")
    finally:
        close_builtin_tools(reg)


def test_artifact_create_list_get(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    reg, _cfg_obj = _reg(tmp_path, ws)
    try:
        created = json.loads(reg.call("Artifact", {
            "title": "周报 Demo", "content": "<h1>Weekly</h1>", "kind": "html",
        }))
        assert created["ok"] is True
        art_id = created["id"]
        assert art_id.startswith("周报-demo-")
        path = Path(created["file"])
        assert path.exists() and path.name == "index.html"
        assert created["url"].startswith("file://")

        md = json.loads(reg.call("Artifact", {
            "title": "Notes", "content": "# 标题\n内容", "kind": "markdown",
        }))
        assert md["ok"] is True and md["id"] != art_id

        listing = json.loads(reg.call("Artifact", {"action": "list"}))
        assert listing["count"] == 2
        titles = {a["title"] for a in listing["artifacts"]}
        assert {"周报 Demo", "Notes"} <= titles

        fetched = json.loads(reg.call("Artifact", {"action": "get", "id": art_id}))
        assert fetched["ok"] is True and fetched["content"] == "<h1>Weekly</h1>"

        assert reg.call("Artifact", {"title": "", "content": "x"}).startswith("Error:")
        assert reg.call("Artifact", {"title": "x", "content": ""}).startswith("Error:")
        assert reg.call("Artifact", {"title": "x", "content": "y", "kind": "bogus"}).startswith("Error:")
        assert reg.call("Artifact", {"action": "get", "id": "../etc"}).startswith("Error:")
        assert reg.call("Artifact", {"action": "get", "id": "missing"}).startswith("Error:")
        assert reg.call("Artifact", {"action": "bogus"}).startswith("Error:")
    finally:
        close_builtin_tools(reg)


# ---------------------------------------------------------------------------
# Bash 沙箱
# ---------------------------------------------------------------------------

def test_sandbox_command_builders(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    profile = build_seatbelt_profile(ws, "workspace")
    assert "(deny file-write*)" in profile
    assert f'(allow file-write* (subpath "{ws.resolve()}"))' in profile
    assert "network" not in profile
    assert "(deny network*)" in build_seatbelt_profile(ws, "strict")

    argv = ["/bin/bash", "-c", "ls"]
    wrapped, note = build_sandbox_command(argv, ws, "off")
    assert wrapped == argv and note == ""

    wrapped, note = build_sandbox_command(
        argv, ws, "workspace", platform_name="Darwin",
        which=lambda name: "/usr/bin/sandbox-exec" if name == "sandbox-exec" else None,
    )
    assert wrapped is not None and wrapped[:2] == ["/usr/bin/sandbox-exec", "-p"]
    assert wrapped[-3:] == argv and note == "workspace(sandbox-exec)"

    wrapped, note = build_sandbox_command(
        argv, ws, "strict", platform_name="Linux",
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
    )
    assert wrapped is not None and wrapped[0] == "/usr/bin/bwrap"
    assert "--ro-bind" in wrapped and "--unshare-net" in wrapped
    assert note == "strict(bwrap)"

    wrapped, note = build_sandbox_command(
        argv, ws, "workspace", platform_name="Linux", which=lambda name: None,
    )
    assert wrapped is None and "sandbox_unavailable" in note


def test_bash_reports_sandbox_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[tuple[list[str], Any, str]] = []

    def fake_wrap(argv: list[str], workspace: Any, mode: str = "workspace"):
        calls.append((argv, workspace, mode))
        return ["/bin/bash", "-c", "echo inside-sandbox"], "workspace(mock)"

    monkeypatch.setattr(
        "src.agentic.harness.builtin_tools.build_sandbox_command", fake_wrap
    )
    reg, _cfg_obj = _reg(tmp_path, ws, sandbox_mode="workspace")
    try:
        out = reg.call("Bash", {"command": "echo should-not-run"})
        assert "Exit code: 0" in out
        assert "Sandbox: workspace(mock)" in out
        assert "inside-sandbox" in out
        assert calls and calls[0][2] == "workspace"
    finally:
        close_builtin_tools(reg)
