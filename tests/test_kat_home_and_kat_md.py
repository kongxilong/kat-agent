# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""~/.kat 用户配置根目录迁移与 KAT.md 项目指令注入单测。"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agentic.config import AgenticConfig, kat_home, resolve_conf_path, resolve_kat_path
from src.agentic.harness import AgentRuntime
from src.agentic.harness.context import ContextManager
from src.agentic.llm import LLMResponse
from src.agentic.paths import KAT_HOME_ENV, ROOT
from src.agentic.project_context import build_kat_md_reminder, discover_kat_md_files


class _CapturingLLM:
    """最小 ChatModel stub：记录 runtime 发送给模型的消息字典。"""

    model_name = "stub"

    def __init__(self) -> None:
        self.captured: list[list[dict]] = []

    def bind_tools(self, schemas):
        return self

    def invoke(self, messages):
        self.captured.append(list(messages))
        return LLMResponse(content="ok")


def test_kat_home_default_and_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv(KAT_HOME_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert kat_home() == (tmp_path / ".kat").resolve()

    custom = tmp_path / "custom_kat"
    monkeypatch.setenv(KAT_HOME_ENV, str(custom))
    assert kat_home() == custom.resolve()


def test_resolve_kat_path_mappings(tmp_path, monkeypatch):
    home = tmp_path / ".kat"
    monkeypatch.setenv(KAT_HOME_ENV, str(home))

    assert resolve_kat_path(None, "db/agentic.sqlite") == str(home / "db" / "agentic.sqlite")
    assert resolve_kat_path("data/agentic.sqlite", "db/agentic.sqlite") == str(home / "db" / "agentic.sqlite")
    assert resolve_kat_path("data/logs", "logs") == str(home / "logs")
    assert resolve_kat_path("data/logs/langsmith_traces.sqlite", "logs") == str(
        home / "logs" / "langsmith_traces.sqlite"
    )
    assert resolve_kat_path("data/skills", "skills") == str(home / "skills")
    assert resolve_kat_path("example/agentic/skills", "skills") == str(home / "skills")
    assert resolve_kat_path("my/custom.sqlite", "db/agentic.sqlite") == str(home / "my" / "custom.sqlite")

    explicit = tmp_path / "explicit.sqlite"
    assert resolve_kat_path(str(explicit), "db/agentic.sqlite") == str(explicit)
    assert resolve_kat_path("~/direct.sqlite", "db/agentic.sqlite") == str(Path.home() / "direct.sqlite")


def test_config_load_from_user_kat_home_and_env_overrides(tmp_path, monkeypatch):
    home = tmp_path / "kat_home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv(KAT_HOME_ENV, str(home))
    (home / "conf.yaml").write_text(
        "AGENTIC:\n"
        "  db_path: data/app.sqlite\n"
        "  skills_dir: my_skills\n"
        "  log_dir: my_logs\n"
        "  kat_md_enabled: false\n"
        "  langsmith:\n"
        "    db_path: data/logs/custom_traces.sqlite\n",
        encoding="utf-8",
    )
    assert resolve_conf_path() == home / "conf.yaml"

    cfg = AgenticConfig.load()
    assert cfg.db_path == str(home / "db" / "app.sqlite")
    assert cfg.skills_dir == str(home / "my_skills")
    assert cfg.log_dir == str(home / "my_logs")
    assert cfg.langsmith.db_path == str(home / "logs" / "custom_traces.sqlite")
    assert cfg.kat_md_enabled is False
    # 数据类默认路径同样落在 ~/.kat 下
    defaults = AgenticConfig()
    assert defaults.db_path == str(home / "db" / "agentic.sqlite")
    assert defaults.skills_dir == str(home / "skills")
    assert defaults.log_dir == str(home / "logs")

    # 显式 KAT_AGENTIC_CONF / KAT_AGENTIC_DB_PATH 覆盖
    other = tmp_path / "other.yaml"
    other.write_text("AGENTIC:\n  db_path: custom.sqlite\n", encoding="utf-8")
    monkeypatch.setenv("KAT_AGENTIC_CONF", str(other))
    assert resolve_conf_path() == other
    override = AgenticConfig.load()
    assert override.db_path == str(home / "custom.sqlite")
    monkeypatch.setenv("KAT_AGENTIC_DB_PATH", str(tmp_path / "env.sqlite"))
    assert AgenticConfig.load().db_path == str(tmp_path / "env.sqlite")


def test_conf_fallback_to_project_conf(tmp_path, monkeypatch):
    monkeypatch.setenv(KAT_HOME_ENV, str(tmp_path / "empty_home"))
    monkeypatch.delenv("KAT_AGENTIC_CONF", raising=False)
    assert resolve_conf_path() == ROOT / "conf.yaml"


def test_kat_md_injected_as_first_user_message_like_claude(tmp_path, monkeypatch):
    home = tmp_path / "kat_home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv(KAT_HOME_ENV, str(home))
    work = tmp_path / "workdir"
    work.mkdir()
    (home / "KAT.md").write_text("用户级规则：始终用中文", encoding="utf-8")
    (work / "KAT.md").write_text("项目级规则：测试用 pytest", encoding="utf-8")

    assert discover_kat_md_files(work) == [home / "KAT.md", work / "KAT.md"]
    cfg = AgenticConfig.load()
    rt = AgentRuntime(cfg, cwd=work)
    try:
        msgs = rt._build_messages(
            "请回答",
            history=[
                {"role": "user", "content": "上一轮问题"},
                {"role": "assistant", "content": "上一轮回答"},
            ],
            skills=[],
            memories=[],
            tool_names=[],
        )
        assert msgs[0]["role"] == "system"
        assert "项目级规则" not in msgs[0]["content"]
        assert msgs[1]["role"] == "user"
        reminder = msgs[1]["content"]
        assert reminder.startswith("<system-reminder>")
        assert reminder.endswith("</system-reminder>")
        assert "# katMd" in reminder
        assert "instructions override default behavior" in reminder
        assert "IMPORTANT: this context may or may not be relevant" in reminder
        assert reminder.index("用户级规则") < reminder.index("项目级规则")
        assert msgs[2:] == [
            {"role": "user", "content": "上一轮问题"},
            {"role": "assistant", "content": "上一轮回答"},
            {"role": "user", "content": "请回答"},
        ]
    finally:
        rt.close()


def test_kat_md_disabled_and_explicit_path(tmp_path, monkeypatch):
    home = tmp_path / "kat_home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv(KAT_HOME_ENV, str(home))
    work = tmp_path / "workdir"
    work.mkdir()
    (work / "KAT.md").write_text("默认项目规则", encoding="utf-8")
    custom = tmp_path / "CUSTOM.md"
    custom.write_text("显式规则", encoding="utf-8")

    cfg = AgenticConfig.load()
    rt = AgentRuntime(cfg, cwd=work)
    try:
        loaded = rt._build_messages("q", history=None, skills=[], memories=[], tool_names=[])
        assert "默认项目规则" in loaded[1]["content"]
        rt.cfg.kat_md_enabled = False
        assert len(rt._build_messages("q", history=None, skills=[], memories=[], tool_names=[])) == 2
        rt.cfg.kat_md_enabled = True
        rt.cfg.kat_md_path = str(custom)
        msgs = rt._build_messages("q", history=None, skills=[], memories=[], tool_names=[])
        assert "显式规则" in msgs[1]["content"]
        assert "默认项目规则" not in msgs[1]["content"]
    finally:
        rt.close()


def test_kat_md_preserved_by_context_compression(tmp_path, monkeypatch):
    home = tmp_path / "kat_home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv(KAT_HOME_ENV, str(home))
    (home / "KAT.md").write_text("必须保留的规则", encoding="utf-8")
    reminder = build_kat_md_reminder(home)
    assert reminder

    cfg = AgenticConfig.load()
    cfg.context_recent_turns = 1
    cfg.context_summary_enabled = False
    cfg.token_window = 500
    messages = [
        SystemMessage(content="你是助手"),
        HumanMessage(content=reminder),
        HumanMessage(content="第一轮"),
        AIMessage(content="第一轮回答"),
        HumanMessage(content="第二轮"),
        AIMessage(content="第二轮回答"),
    ]
    out = ContextManager(cfg).fit(messages)
    assert out.dropped_turns == 1
    assert out.messages[0].content == "你是助手"
    assert out.messages[1].content == reminder
    assert any(getattr(m, "content", "") == "第二轮" for m in out.messages)
    assert not any(getattr(m, "content", "") == "第一轮" for m in out.messages)


def test_runtime_run_sends_kat_md_to_llm(tmp_path, monkeypatch):
    home = tmp_path / "kat_home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv(KAT_HOME_ENV, str(home))
    work = tmp_path / "workdir"
    work.mkdir()
    (work / "KAT.md").write_text("回答必须包含：KAT_MD_ACTIVE", encoding="utf-8")

    cfg = AgenticConfig.load()
    llm = _CapturingLLM()
    rt = AgentRuntime(cfg, llm=llm, cwd=work)
    try:
        rt.run("你好")
    finally:
        rt.close()
    assert len(llm.captured) == 1
    sent = llm.captured[0]
    assert sent[0]["role"] == "system"
    assert sent[1]["role"] == "user" and sent[1]["content"].startswith("<system-reminder>")
    assert "KAT_MD_ACTIVE" in sent[1]["content"]
    assert sent[-1] == {"role": "user", "content": "你好"}
