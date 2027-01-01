# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Prompt 模板外置与加载器测试（全离线）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic.prompts import PromptLoader, prompt_loader
from src.agentic.prompts.loader import resolve_template_dir

ROOT = Path(__file__).resolve().parents[1]


def test_builtin_prompt_templates_exist_and_render():
    available = prompt_loader.available()
    for name in (
        "system_assistant.md",
        "system_customer_service.md",
        "intent_classifier.md",
        "query_rewriter.md",
        "history_summarizer.md",
        "crag_evidence_eval.md",
        "crag_query_rewrite.md",
        "crag_answer.md",
        "hyde_question.md",
        "skill_catalog.md",
        "memory_hint.md",
        "disclosure_skill_notice.md",
        "disclosure_memory_notice.md",
    ):
        assert name in available

    sys_prompt = prompt_loader.get_prompt("system_assistant")
    assert "AI 助手" in sys_prompt

    cs = prompt_loader.get_prompt("system_customer_service", summary="")
    assert "企业内部知识答疑" in cs and "[历史摘要]" not in cs
    cs_sum = prompt_loader.get_prompt("system_customer_service", summary="用户询问年假")
    assert cs_sum.endswith("[历史摘要] 用户询问年假")

    intent = prompt_loader.get_prompt("intent_classifier")
    assert "我上次问了什么" in intent and "qa" in intent


def test_prompt_loader_reads_custom_dir_and_reloads(tmp_path):
    (tmp_path / "hello.md").write_text("你好 {{ name }}！", encoding="utf-8")
    loader = PromptLoader(tmp_path)
    assert loader.get_prompt("hello", name="世界") == "你好 世界！"
    assert loader.available() == ["hello.md"]

    # 直接修改 md 后下一次调用生效
    (tmp_path / "hello.md").write_text("Hello {{ name }}", encoding="utf-8")
    assert loader.get_prompt("hello.md", name="Kat") == "Hello Kat"

    with pytest.raises(FileNotFoundError):
        loader.get_prompt("not_exists")


def test_resolve_template_dir_prefers_env(monkeypatch, tmp_path):
    monkeypatch.setenv("KAT_AGENTIC_PROMPTS_DIR", str(tmp_path))
    assert resolve_template_dir() == tmp_path.resolve()
    loader = PromptLoader()
    assert loader.template_dir == tmp_path.resolve()


def test_hardcoded_prompts_removed_from_source():
    """关键提示词不应再以硬编码形式散落在业务源码中。"""
    checked = {
        "src/agentic/router/intent.py": ["你是客服意图分类器"],
        "src/agentic/router/rewrite.py": ["你是多轮对话查询改写器"],
        "src/agentic/harness/context.py": ["请将对话历史压缩为简洁摘要"],
        "src/agentic/knowledge/crag.py": ["评估检索证据是否足以回答用户问题"],
        "src/agentic/knowledge/offline.py": ["用 1-2 句话写出这段知识可能回答的用户问题"],
        "src/agentic/pipeline.py": ["你是企业内部知识答疑与智能客服助手"],
        "src/agentic/harness/runtime.py": ["你是一个可靠、简洁的 AI 助手"],
        "src/agentic/harness/disclosure.py": ["# 可用技能（Skills）", "# 长期记忆"],
    }
    for rel, snippets in checked.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        for snippet in snippets:
            assert snippet not in text, f"{rel} 仍包含硬编码提示词片段: {snippet}"
