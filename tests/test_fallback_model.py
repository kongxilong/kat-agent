# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""fallback_model 配置与 AgentRuntime 备用模型能力单测（全部离线可运行）。"""

from __future__ import annotations

import pytest

from src.agentic.config import AgenticConfig, LLMConfig


@pytest.fixture(autouse=True)
def _clean_agentic_env(monkeypatch):
    """隔离外部 KAT_AGENTIC_* 环境变量，避免本机 conf.yaml/环境影响单测。"""
    for key in (
        "KAT_AGENTIC_BASE_URL", "KAT_AGENTIC_API_KEY", "KAT_AGENTIC_MODEL",
        "KAT_AGENTIC_LLM_FALLBACK_MODEL", "KAT_AGENTIC_LLM_FALLBACK_BASE_URL",
        "KAT_AGENTIC_LLM_FALLBACK_API_KEY", "KAT_AGENTIC_LLM_FALLBACKS",
    ):
        monkeypatch.delenv(key, raising=False)

from src.agentic.harness import AgentRuntime, InterruptController
from src.agentic.llm import FallbackChatModel, LLMResponse, create_chat_model
from src.agentic.models import build_llm_config, load_model_options


def test_fallback_model_config_string_and_dict(tmp_path):
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        "AGENTIC:\n"
        "  LLM:\n"
        "    base_url: https://api.example.com/v1\n"
        "    api_key: sk-primary\n"
        "    model: primary\n"
        "    fallback_model: backup-short\n"
        "    fallbacks:\n"
        "      - model: backup-list\n",
        encoding="utf-8",
    )
    cfg = AgenticConfig.load(conf)
    assert cfg.llm.fallback_model_name == "backup-short"
    assert cfg.fallback_model == "backup-short"
    assert [c.model for c in cfg.llm.candidates()] == [
        "primary", "backup-short", "backup-list"
    ]
    assert cfg.llm.candidates()[1].base_url == "https://api.example.com/v1"
    assert isinstance(create_chat_model(cfg.llm), FallbackChatModel)

    # 顶层 AGENTIC.fallback_model 别名 + 字典形式
    conf.write_text(
        "AGENTIC:\n"
        "  fallback_model:\n"
        "    model: backup-dict\n"
        "    base_url: https://backup.example.com/v1\n"
        "    api_key: sk-backup\n"
        "  LLM:\n"
        "    base_url: https://api.example.com/v1\n"
        "    api_key: sk-primary\n"
        "    model: primary\n",
        encoding="utf-8",
    )
    cfg = AgenticConfig.load(conf)
    assert cfg.fallback_model == cfg.llm.fallback_model
    assert cfg.llm.fallback_model_name == "backup-dict"
    cands = cfg.llm.candidates()
    assert [c.model for c in cands] == ["primary", "backup-dict"]
    assert cands[1].base_url == "https://backup.example.com/v1"
    assert cands[1].api_key == "sk-backup"


def test_fallback_model_env_override(tmp_path, monkeypatch):
    conf = tmp_path / "conf.yaml"
    conf.write_text("AGENTIC:\n  LLM:\n    model: primary\n", encoding="utf-8")
    monkeypatch.setenv("KAT_AGENTIC_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("KAT_AGENTIC_MODEL", "primary")
    monkeypatch.setenv("KAT_AGENTIC_LLM_FALLBACK_MODEL", "env-backup")
    monkeypatch.setenv("KAT_AGENTIC_LLM_FALLBACK_BASE_URL", "https://env.example.com/v1")
    cfg = AgenticConfig.load(conf)
    assert cfg.llm.fallback_model_name == "env-backup"
    cands = cfg.llm.candidates()
    assert cands[1].model == "env-backup"
    assert cands[1].base_url == "https://env.example.com/v1"


def test_agent_runtime_fallback_model_param(tmp_path):
    class FlakyLLM:
        model_name = "primary"

        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("429 rate limit")
            return LLMResponse(content="from fallback")

    class BackupLLM:
        model_name = "backup-runtime"

        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            return LLMResponse(content="backup ok")

    cfg = AgenticConfig.load(tmp_path / "none.yaml")
    cfg.db_path = str(tmp_path / "rt.sqlite")
    cfg.log_enabled = False
    cfg.llm.fallback_retries = 1
    cfg.llm.retry_backoff = 0.0
    primary, backup = FlakyLLM(), BackupLLM()
    rt = AgentRuntime(
        cfg, llm=primary, fallback_model=backup,
        interrupt=InterruptController(install_signal=False),
    )
    assert rt.fallback_model is backup
    assert rt.fallback_model_name == "backup-runtime"
    res = rt.run("你好")
    assert res.answer == "backup ok"
    assert primary.calls == 1 and backup.calls == 1


def test_agent_runtime_fallback_model_from_config(tmp_path):
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        "AGENTIC:\n"
        "  LLM:\n"
        "    base_url: https://api.example.com/v1\n"
        "    api_key: sk-k\n"
        "    model: primary\n"
        "    fallback_model: backup-config\n"
        "    fallback_retries: 1\n"
        "    retry_backoff: 0.0\n",
        encoding="utf-8",
    )
    cfg = AgenticConfig.load(conf)
    cfg.db_path = str(tmp_path / "rt2.sqlite")
    cfg.log_enabled = False
    rt = AgentRuntime(cfg, interrupt=InterruptController(install_signal=False))
    assert rt.fallback_model_name == "backup-config"
    assert isinstance(rt.llm, FallbackChatModel)
    assert [c.model_name for c in rt.llm.candidates] == ["primary", "backup-config"]


def test_model_switch_preserves_fallback_and_lists_option(tmp_path):
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        "AGENTIC:\n"
        "  LLM:\n"
        "    base_url: https://api.example.com/v1\n"
        "    api_key: sk-k\n"
        "    model: primary\n"
        "    fallback_model: backup-config\n",
        encoding="utf-8",
    )
    cfg = AgenticConfig.load(conf)
    options = load_model_options(cfg, conf)
    fb = [o for o in options if o.slot == "AGENTIC.LLM.fallback_model"]
    assert len(fb) == 1 and fb[0].model == "backup-config" and fb[0].role == "fallback"

    switched = build_llm_config(cfg, options[0])
    assert switched.fallback_model == cfg.llm.fallback_model
    assert [c.model for c in switched.candidates()] == ["primary", "backup-config"]


def test_fallback_model_validation(tmp_path):
    cfg = AgenticConfig.load(tmp_path / "none.yaml")
    llm = LLMConfig(base_url="https://api.example.com/v1", model="primary")
    with pytest.raises(ValueError, match="base_url"):
        from src.agentic.llm import fallback_chat_model

        fallback_chat_model(LLMConfig(model="primary"), {"model": "x"})
    assert fallback_chat_model(llm, "mock").__class__.__name__ == "MockChatModel"
