# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""编码 Agent 能力测试（全离线）：角色提示词、环境信息、跨轮工具轨迹、后台命令、
工作目录切换、accept_edits 权限模式与语义缓存安全。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import (
    AgentRuntime,
    InterruptController,
    ToolRegistry,
    close_builtin_tools,
    register_builtin_tools,
    set_builtin_workspace,
)
from src.agentic.llm import LLMResponse, ToolCall
from src.agentic.permissions import PermissionConfig, PermissionManager, is_read_only_tool
from src.agentic.prompts import prompt_loader
from src.agentic.pipeline import AgenticPipeline
from src.agentic.storage import LocalStore, query_hash

SAMPLE_SKILLS = Path(__file__).resolve().parents[1] / "example" / "agentic" / "skills"


def _cfg(tmp_path: Path, **overrides: Any) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "coding.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.skills_dir = str(SAMPLE_SKILLS)
    cfg.llm = LLMConfig()
    cfg.rerank_enabled = False
    cfg.log_enabled = False
    cfg.tool_retry_backoff = 0.0
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class _SeqLLM:
    """按顺序返回预设响应的脚本模型；记录每次调用的消息。"""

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


def _builtin_registry(tmp_path: Path, ws: Path) -> tuple[ToolRegistry, AgenticConfig]:
    cfg = _cfg(tmp_path)
    reg = ToolRegistry(cfg)
    register_builtin_tools(reg, cfg, workspace=ws)
    return reg, cfg


# ---------------------------------------------------------------------------
# 角色提示词与环境信息
# ---------------------------------------------------------------------------

def test_agent_profile_resolution_and_coding_prompt():
    cfg = AgenticConfig()
    cfg.builtin_tools_enabled = True
    cfg.agent_profile = "auto"
    assert cfg.resolved_agent_profile() == "coding"
    assert cfg.profile_prompt_name() == "system_coding"

    cfg.builtin_tools_enabled = False
    assert cfg.resolved_agent_profile() == "customer_service"
    assert cfg.profile_prompt_name() == "system_customer_service"

    cfg.agent_profile = "assistant"
    assert cfg.profile_prompt_name() == "system_assistant"

    cfg.agent_profile = "invalid-profile"
    assert cfg.resolved_agent_profile() == "customer_service"  # 非法值归一化为 auto

    prompt = prompt_loader.get_prompt("system_coding")
    for marker in ("编码智能体", "Read", "Edit", "Write", "Bash", "run_in_background",
                   "BashOutput", "TaskCreate", "AskUserQuestion"):
        assert marker in prompt, marker
    rendered = prompt_loader.get_prompt("system_coding", summary="之前创建了 app.py")
    assert "之前创建了 app.py" in rendered


def test_environment_block_injected_only_when_coding_tools_registered(tmp_path):
    ws = tmp_path / "proj"
    ws.mkdir()
    cfg = _cfg(tmp_path, workspace=str(ws))
    reg = ToolRegistry(cfg)
    register_builtin_tools(reg, cfg, workspace=ws)
    rt = AgentRuntime(cfg, reg, llm=_SeqLLM(), interrupt=InterruptController(install_signal=False))
    system = rt.build_system_prompt("")
    # 未传 base 时 build_system_prompt 回落 system_assistant；显式传编码提示词验证环境块
    system = rt.build_system_prompt(prompt_loader.get_prompt("system_coding"))
    assert "编码智能体" in system
    assert "运行环境" in system and str(ws.resolve()) in system
    assert "Shell" in system

    plain_cfg = _cfg(tmp_path)
    plain_reg = ToolRegistry(plain_cfg)
    plain_reg.register("echo", "回显", lambda text: text)
    plain_rt = AgentRuntime(
        plain_cfg, plain_reg, llm=_SeqLLM(), interrupt=InterruptController(install_signal=False)
    )
    assert "运行环境" not in plain_rt.build_system_prompt(prompt_loader.get_prompt("system_coding"))


# ---------------------------------------------------------------------------
# 跨轮工具轨迹
# ---------------------------------------------------------------------------

def test_conversation_history_keeps_tool_trace_across_turns(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    reg, cfg = _builtin_registry(tmp_path, ws)
    pm = PermissionManager(PermissionConfig(enabled=True, mode="auto"))
    llm = _SeqLLM([
        LLMResponse(content="", tool_calls=[
            ToolCall(id="call_w1", name="Write",
                     arguments={"file_path": "app.py", "content": "print('hi')\n"}),
        ]),
        LLMResponse(content="已创建 app.py"),
        LLMResponse(content="上一轮创建了 app.py"),
    ])
    rt = AgentRuntime(
        cfg, reg, llm=llm, skills=[], permissions=pm,
        interrupt=InterruptController(install_signal=False),
    )

    r1 = rt.run("帮我创建 app.py", conversation_id="conv_trace", tool_names=None)
    assert r1.answer == "已创建 app.py"
    assert (ws / "app.py").read_text(encoding="utf-8") == "print('hi')\n"

    r2 = rt.run("刚才创建了什么文件？", conversation_id="conv_trace", tool_names=None)
    assert r2.answer == "上一轮创建了 app.py"

    messages = llm.calls[-1]
    roles = [m["role"] for m in messages]
    assert roles[0] == "system"
    assert roles.count("tool") >= 1
    assistant_tool = [m for m in messages if m["role"] == "assistant" and m.get("tool_calls")]
    assert assistant_tool, "历史中应保留上一轮 assistant 的 tool_calls"
    assert assistant_tool[0]["tool_calls"][0]["name"] == "Write"
    assert assistant_tool[0]["tool_calls"][0]["arguments"]["file_path"] == "app.py"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert "created" in tool_msgs[0]["content"]
    assert messages[-1] == {"role": "user", "content": "刚才创建了什么文件？"}
    # 历史中包含上一轮 user 与最终回答（真实交替）
    contents = [m.get("content", "") for m in messages]
    assert "帮我创建 app.py" in contents and "已创建 app.py" in contents
    # KAT.md 提示前缀不会被重复存进历史
    assert not any(
        m["role"] == "user" and "<system-reminder>" in str(m.get("content", ""))
        for m in messages
    )


def test_conversation_history_falls_back_to_caller_history_for_new_process(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    reg, cfg = _builtin_registry(tmp_path, ws)
    llm = _SeqLLM([LLMResponse(content="继续")])
    rt = AgentRuntime(cfg, reg, llm=llm, skills=[], interrupt=InterruptController(install_signal=False))
    history = [
        {"role": "user", "content": "之前的请求"},
        {"role": "assistant", "content": "之前的回答"},
    ]
    rt.run("继续", history=history, conversation_id="fresh_conv", tool_names=["Read"])
    assert [m["role"] for m in llm.calls[-1]] == ["system", "user", "assistant", "user"]
    assert llm.calls[-1][1] == {"role": "user", "content": "之前的请求"}


# ---------------------------------------------------------------------------
# 后台 Bash / BashOutput / KillShell
# ---------------------------------------------------------------------------

def _wait_bg(reg: ToolRegistry, bash_id: str, needle: str, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        last = reg.call("BashOutput", {"bash_id": bash_id, "block": True, "timeout": 1000})
        if needle in last:
            return last
    return last


def test_background_bash_output_and_kill(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    reg, _cfg_obj = _builtin_registry(tmp_path, ws)
    try:
        out = reg.call("Bash", {
            "command": "pwd; echo hello-bg; sleep 30",
            "run_in_background": True,
        })
        assert "background with ID: bash_1" in out
        bid = "bash_1"
        out = _wait_bg(reg, bid, "hello-bg")
        assert str(ws.resolve()) in out
        assert "Status: running" in out
        # 增量读取：没有新输出
        out2 = reg.call("BashOutput", {"bash_id": bid})
        assert "(no new output)" in out2
        # 用 filter 时只返回匹配行
        killed = reg.call("KillShell", {"bash_id": bid})
        assert "Killed shell bash_1" in killed
        deadline = time.monotonic() + 3
        status = ""
        while time.monotonic() < deadline:
            status = reg.call("BashOutput", {"bash_id": bid})
            if "Status: completed" in status:
                break
            time.sleep(0.05)
        assert "Status: completed" in status
        # 已结束的 shell 再次 kill 有明确提示
        assert "already exited" in reg.call("KillShell", {"bash_id": bid})

        # 短命令后台运行：退出码与输出均可读取
        out = reg.call("Bash", {
            "command": "printf 'alpha\\nbeta\\ngamma\\n'",
            "run_in_background": True,
        })
        bid2 = out.split("ID: ")[1].split()[0]
        chunks: list[str] = []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            piece = reg.call("BashOutput", {"bash_id": bid2, "block": True, "timeout": 500})
            chunks.append(piece)
            if "Status: completed" in piece:
                break
        done = "\n".join(chunks)
        assert "Status: completed" in chunks[-1] and "Exit code: 0" in chunks[-1]
        assert "alpha" in done and "gamma" in done

        # filter 仅返回匹配行
        out = reg.call("Bash", {
            "command": "printf 'alpha\\nbeta\\ngamma\\n'",
            "run_in_background": True,
        })
        bid3 = out.split("ID: ")[1].split()[0]
        time.sleep(0.2)
        filtered = reg.call("BashOutput", {"bash_id": bid3, "filter": "beta"})
        assert "beta" in filtered and "alpha" not in filtered

        assert reg.call("BashOutput", {"bash_id": "nope"}).startswith("Error:")
        assert reg.call("KillShell", {"bash_id": "nope"}).startswith("Error:")
        assert reg.call("BashOutput", {"bash_id": bid3, "filter": "("}).startswith("Error:")
    finally:
        close_builtin_tools(reg)


def test_background_shell_registered_as_read_only_tool(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    reg, _cfg_obj = _builtin_registry(tmp_path, ws)
    assert reg.has("BashOutput") and reg.has("KillShell")
    pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
    assert pm.evaluate("BashOutput")[0] == "allow"
    assert pm.evaluate("KillShell")[0] == "allow"
    assert is_read_only_tool("BashOutput") and is_read_only_tool("Read")
    assert not is_read_only_tool("Write") and not is_read_only_tool("Bash")


# ---------------------------------------------------------------------------
# 权限模式 / 工作目录
# ---------------------------------------------------------------------------

def test_accept_edits_permission_mode():
    pm = PermissionManager(PermissionConfig(enabled=True, mode="accept_edits"))
    for name in ("Read", "Glob", "Grep", "Write", "Edit", "TaskList", "BashOutput"):
        assert pm.evaluate(name)[0] == "allow", name
    for name in ("Bash", "WebFetch", "WebSearch", "custom_tool"):
        assert pm.evaluate(name)[0] == "ask", name

    cfg = AgenticConfig()
    cfg.permissions.set_mode("accept_edits")
    assert cfg.permissions.mode == "accept_edits"

    from src.agentic.cli import _PERMISSION_MODES, _completion_specs

    assert "accept_edits" in _PERMISSION_MODES
    specs = _completion_specs()
    assert "accept_edits" in specs["/permissions"]["choices"]["mode"]


def test_set_builtin_workspace_switches_file_and_bash_root(tmp_path):
    ws1, ws2 = tmp_path / "w1", tmp_path / "w2"
    ws1.mkdir(); ws2.mkdir()
    reg, _cfg_obj = _builtin_registry(tmp_path, ws1)
    try:
        reg.call("Write", {"file_path": "a.txt", "content": "one"})
        assert (ws1 / "a.txt").exists()
        resolved = set_builtin_workspace(reg, ws2)
        assert resolved == str(ws2.resolve())
        reg.call("Write", {"file_path": "b.txt", "content": "two"})
        assert (ws2 / "b.txt").exists() and not (ws1 / "b.txt").exists()
        assert str(ws2.resolve()) in reg.call("Bash", {"command": "pwd"})
    finally:
        close_builtin_tools(reg)


def test_pipeline_set_workspace_and_coding_system_prompt(tmp_path):
    ws1, ws2 = tmp_path / "p1", tmp_path / "p2"
    ws1.mkdir(); ws2.mkdir()
    cfg = _cfg(tmp_path, agent_profile="coding")
    store = LocalStore(cfg.db_path, dim=cfg.embed_dim)
    try:
        pipe = AgenticPipeline(cfg, store=store, llm=_SeqLLM())
        try:
            base = prompt_loader.get_prompt(cfg.profile_prompt_name(), summary="")
            system_prompt = pipe.runtime.build_system_prompt(base)
            assert "编码智能体" in system_prompt and "运行环境" in system_prompt
            resolved = pipe.set_workspace(ws2)
            assert resolved == str(ws2.resolve())
            assert cfg.workspace == resolved
            assert pipe.workspace() == resolved
            assert pipe.runtime.cwd == ws2.resolve()
            assert resolved in pipe.runtime.build_system_prompt(base)
            pipe.registry.call("Write", {"file_path": "x.txt", "content": "1"})
            assert (ws2 / "x.txt").exists()
        finally:
            pipe.close()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 语义缓存安全
# ---------------------------------------------------------------------------

def _pipeline(tmp_path: Path, cfg: AgenticConfig, llm: _SeqLLM, store: LocalStore) -> AgenticPipeline:
    return AgenticPipeline(cfg, store=store, llm=llm, skills=[])


def test_coding_profile_bypasses_semantic_cache(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _cfg(tmp_path, workspace=str(ws), agent_profile="coding")
    store = LocalStore(cfg.db_path, dim=cfg.embed_dim)
    try:
        llm = _SeqLLM([
            LLMResponse(content="", tool_calls=[
                ToolCall(id="c1", name="Write",
                         arguments={"file_path": "app.py", "content": "print(1)\n"}),
            ]),
            LLMResponse(content="已创建 app.py"),
        ])
        pipe = _pipeline(tmp_path, cfg, llm, store)
        try:
            pipe.cache.put("帮我创建 app.py", "缓存的旧答案")
            resp = pipe.handle("帮我创建 app.py", conversation_id="conv_code", use_cache=True)
            assert resp.cache_hit == ""
            assert resp.answer == "已创建 app.py"
            assert (ws / "app.py").exists()
        finally:
            pipe.close()
    finally:
        store.close()


def test_side_effect_tool_runs_are_not_written_to_cache(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = _cfg(tmp_path, workspace=str(ws), agent_profile="customer_service")
    store = LocalStore(cfg.db_path, dim=cfg.embed_dim)
    try:
        llm = _SeqLLM([
            LLMResponse(content="", tool_calls=[
                ToolCall(id="c1", name="Write",
                         arguments={"file_path": "app.py", "content": "print(1)\n"}),
            ]),
            LLMResponse(content="已创建 app.py"),
            LLMResponse(content="第二次回答"),
        ])
        pipe = _pipeline(tmp_path, cfg, llm, store)
        try:
            first = pipe.handle("帮我创建 app.py", conversation_id="conv_c", use_cache=True)
            assert first.answer == "已创建 app.py"
            assert first.cache_hit == ""
            assert store.cache_get(query_hash(first.rewritten_query)) is None
            second = pipe.handle("帮我创建 app.py", conversation_id="conv_c", use_cache=True)
            assert second.cache_hit == ""
            assert second.answer == "第二次回答"
        finally:
            pipe.close()
    finally:
        store.close()
