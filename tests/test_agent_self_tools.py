# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Agent 自省工具测试：文档读取、工具/技能清单、当前模式与配置说明。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import AgentRuntime, InterruptController, Skill, ToolRegistry
from src.agentic.harness.self_tools import SELF_TOOL_NAMES, register_self_tools
from src.agentic.llm import LLMResponse
from src.agentic.permissions import PermissionConfig, PermissionManager


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "self_tools.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = False
    cfg.llm = LLMConfig()
    cfg.permissions.enabled = True
    cfg.permissions.mode = "default"
    return cfg


def _docs_tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "docs" / "agentic").mkdir(parents=True)
    (root / "README.md").write_text(
        "# Kat Agent\n\n使用 `kat-agent` 启动交互终端，输入问题即可对话。\n",
        encoding="utf-8",
    )
    (root / "docs" / "agentic" / "06-permissions.md").write_text(
        "# 06 · 权限审批\n\n权限模式包括 default/auto/plan/ask/deny。\n"
        "通过 /permissions mode ask 切换模式。\n" + "权限说明" * 100,
        encoding="utf-8",
    )
    (root / "conf.yaml").write_text("AGENTIC: {}\n", encoding="utf-8")
    return root


def _skills() -> list[Skill]:
    return [
        Skill(
            name="leave_skill", description="请假流程指引", content="按流程申请年假",
            keywords=["年假"], tools=["query_order"],
        )
    ]


def test_self_tools_registered_with_schemas_and_readonly_permissions(tmp_path):
    cfg = _cfg(tmp_path)
    root = _docs_tree(tmp_path)
    reg = ToolRegistry(cfg)
    reg.register("query_order", "查询订单", lambda order_id: {"order_id": order_id})
    pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
    names = register_self_tools(
        reg, cfg, skills_provider=_skills, permissions=pm, docs_root=root,
    )
    assert names == list(SELF_TOOL_NAMES)
    schemas = {s["name"]: s for s in reg.list_schemas()}
    assert {"agent_docs", "list_tools", "list_skills", "agent_status"} <= set(schemas)
    docs_props = schemas["agent_docs"]["parameters"]["properties"]
    assert set(docs_props) == {"query", "path", "max_chars"}
    assert schemas["agent_docs"]["parameters"].get("required") in (None, [])
    # 默认权限模式下自省工具是只读放行的
    for name in SELF_TOOL_NAMES:
        assert pm.evaluate(name)[0] == "allow"


def test_agent_docs_list_query_path_and_path_traversal_blocked(tmp_path):
    cfg = _cfg(tmp_path)
    root = _docs_tree(tmp_path)
    reg = ToolRegistry(cfg)
    register_self_tools(reg, cfg, skills_provider=_skills, docs_root=root)

    listed = reg.call("agent_docs", {})
    assert listed["ok"] is True
    paths = [d["path"] for d in listed["documents"]]
    assert "README.md" in paths and "docs/agentic/06-permissions.md" in paths

    res = reg.call("agent_docs", {"query": "权限模式怎么切换"})
    assert res["ok"] is True and res["matches"]
    assert any(m["path"] == "docs/agentic/06-permissions.md" for m in res["matches"])
    assert any("权限" in sn for m in res["matches"] for sn in m["snippets"])

    doc = reg.call("agent_docs", {"path": "docs/agentic/06-permissions.md", "max_chars": 200})
    assert doc["ok"] is True and doc["truncated"] is True
    assert len(doc["content"]) == 200 and "权限" in doc["content"]

    # 只允许读取 README 与 docs 下的 md；路径穿越必须拒绝
    bad = reg.call("agent_docs", {"path": "../conf.yaml"})
    assert bad["ok"] is False and bad["error"] == "doc_not_found"
    bad2 = reg.call("agent_docs", {"path": str(root / "conf.yaml")})
    assert bad2["ok"] is False and bad2["error"] == "doc_not_found"
    missing = reg.call("agent_docs", {"path": "docs/nope.md"})
    assert missing["ok"] is False and "available" in missing


def test_list_tools_and_skills_reflect_runtime_state(tmp_path):
    cfg = _cfg(tmp_path)
    root = _docs_tree(tmp_path)
    reg = ToolRegistry(cfg)
    reg.register("query_order", "查询订单状态", lambda order_id: {}, keywords=["订单"])
    reg.register("create_ticket", "创建工单", lambda question: {}, keywords=["工单"])
    pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
    register_self_tools(reg, cfg, skills_provider=_skills, permissions=pm, docs_root=root)

    tools_res = reg.call("list_tools", {})
    assert tools_res["ok"] and tools_res["count"] == len(reg._tools)
    by_name = {t["name"]: t for t in tools_res["tools"]}
    assert "query_order" in by_name and "create_ticket" in by_name
    assert by_name["query_order"]["kind"] == "local"
    assert "order_id" in by_name["query_order"]["args"]
    assert by_name["query_order"]["permission"] == "allow"
    assert by_name["create_ticket"]["permission"] == "ask"

    skills_res = reg.call("list_skills", {})
    assert skills_res["ok"] and skills_res["count"] == 1
    sk = skills_res["skills"][0]
    assert sk["name"] == "leave_skill" and sk["description"] == "请假流程指引"
    assert "load_skill" in skills_res["hint"]


def test_agent_status_reports_mode_and_configuration(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.stream = True
    cfg.permissions.mode = "ask"
    root = _docs_tree(tmp_path)
    reg = ToolRegistry(cfg)
    reg.register("query_order", "查询订单状态", lambda order_id: {})
    pm = PermissionManager(cfg.permissions)
    register_self_tools(reg, cfg, skills_provider=_skills, permissions=pm, docs_root=root)

    st = reg.call("agent_status", {})
    assert st["ok"] is True
    perm = st["permission"]
    assert perm["mode"] == "ask" and perm["enabled"] is True
    assert "default" in perm["available_modes"] and "ask" in perm["available_modes"]
    assert any("AGENTIC.permissions" in x for x in perm["how_to_configure"])
    assert any("/permissions mode" in x for x in perm["how_to_configure"])
    assert st["runtime"]["skills_count"] == 1
    assert st["runtime"]["tools_count"] == len(reg._tools)
    assert st["runtime"]["stream"] is True


def test_self_tools_bound_to_model_when_registered(tmp_path):
    cfg = _cfg(tmp_path)
    root = _docs_tree(tmp_path)
    reg = ToolRegistry(cfg)
    pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
    register_self_tools(reg, cfg, skills_provider=_skills, permissions=pm, docs_root=root)

    class _Scripted:
        model_name = "fake"

        def __init__(self) -> None:
            self.bound: list[dict[str, Any]] = []

        def bind_tools(self, tools: Any) -> "_Scripted":
            self.bound = list(tools or [])
            return self

        def invoke(self, messages: Any) -> LLMResponse:
            return LLMResponse(content="可以直接问我。")

    llm = _Scripted()
    rt = AgentRuntime(cfg, reg, llm=llm, permissions=pm, interrupt=InterruptController(install_signal=False))
    res = rt.run("你怎么使用？", skills=_skills(), tool_names=None)
    assert res.answer == "可以直接问我。"
    bound_names = {t["name"] for t in llm.bound}
    assert set(SELF_TOOL_NAMES) <= bound_names
    assert set(SELF_TOOL_NAMES) <= set(res.selected_tools)
