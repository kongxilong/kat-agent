# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""src.agentic.cli 交互式终端（默认多轮会话 + /cmd 斜杠命令）单测。"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agentic import cli as agentic_cli
from src.agentic.config import AgenticConfig

ROOT = Path(__file__).resolve().parents[1]


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "cli.sqlite")
    cfg.skills_dir = str(ROOT / "example" / "agentic" / "skills")
    cfg.log_enabled = False
    cfg.spinner = False
    return cfg


class FakePipe:
    """不依赖本地向量模型的会话替身。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def handle(self, query: str, **kwargs) -> SimpleNamespace:
        self.calls.append((query, kwargs))
        return SimpleNamespace(
            intent="faq", route_reason="rule", cache_hit="", answer=f"答: {query}"
        )


def _runner(lines: list[str]):
    out: list[str] = []
    it = iter(lines)

    def read(_prompt: str) -> str:
        try:
            return next(it)
        except StopIteration as exc:
            raise EOFError from exc

    def say(value) -> None:
        out.append(str(value))

    return read, say, out


def test_parser_without_subcommand_enters_interactive() -> None:
    parser = agentic_cli._build_parser()
    args = parser.parse_args([])
    assert args.command is None
    assert args.session_id is None
    assert args.user_id == "default"

    args = parser.parse_args(["--session-id", "sess_x", "--user-id", "u1"])
    assert args.command is None and args.session_id == "sess_x" and args.user_id == "u1"

    # 原有子命令与 repl 仍可脚本化调用
    assert parser.parse_args(["repl"]).command == "repl"
    assert parser.parse_args(["skills"]).command == "skills"
    assert parser.parse_args(["chat", "年假怎么申请？"]).query == "年假怎么申请？"
    assert parser.parse_args(["logs", "--session-id", "s1"]).session_id == "s1"
    # 全局 --session-id 不被子命令默认值覆盖
    assert parser.parse_args(["--session-id", "s1", "chat", "hi"]).session_id == "s1"


def test_interactive_loop_chat_and_slash_commands(tmp_path: Path, capsys) -> None:
    cfg = _cfg(tmp_path)
    pipe = FakePipe()
    lines = [
        "年假怎么申请？",
        "那要提前几天提交？",
        "/skills",
        "/config",
        "/session",
        "/unknown",
        "/chat 你好",
        "/new",
        "新会话问题",
        "/exit",
    ]
    read, say, out = _runner(lines)
    args = argparse.Namespace(
        session_id="sess_test", conversation_id=None, user_id="u1", _cfg_obj=cfg
    )
    agentic_cli._interactive_loop(args, input_fn=read, pipe_factory=lambda _c: pipe, out=say)
    text = "\n".join(out) + capsys.readouterr().out  # /skills 等子命令仍用 print 输出

    assert "Ready. 直接输入问题进行多轮咨询" in text
    assert "- knowledge-qa:" in text                 # /skills 复用子命令
    assert '"session_id": "sess_test"' in text      # /config
    assert "[session] session_id=sess_test" in text
    assert "未知命令 /unknown" in text
    assert out[-1] == "Bye."

    assert len(pipe.calls) == 4
    queries = [q for q, _ in pipe.calls]
    assert queries == ["年假怎么申请？", "那要提前几天提交？", "你好", "新会话问题"]
    kwargs = [kw for _, kw in pipe.calls]
    assert all(kw["session_id"] == "sess_test" for kw in kwargs[:3])
    assert all(kw["conversation_id"] == "sess_test" for kw in kwargs[:3])
    assert all(kw["user_id"] == "u1" for kw in kwargs)
    # 每次提问都是独立 request_id
    assert len({kw["request_id"] for kw in kwargs}) == 4
    assert kwargs[3]["session_id"] != "sess_test"     # /new 开启新会话
    assert kwargs[3]["conversation_id"] == kwargs[3]["session_id"]


def test_slash_command_reuses_cfg_and_handles_bad_args(tmp_path: Path, capsys) -> None:
    cfg = _cfg(tmp_path)
    out: list[str] = []
    say = out.append
    assert agentic_cli._run_slash_command(cfg, ["/tables"], say) is True
    assert "[turns]" in capsys.readouterr().out

    # 参数错误不应抛出 SystemExit 终止交互终端
    assert agentic_cli._run_slash_command(cfg, ["/search"], say) is True
    assert any("参数有误" in x for x in out)
    assert agentic_cli._run_slash_command(cfg, ["/nonexistent"], say) is False

    # _cfg 复用交互配置，返回副本避免 /demo 之类的命令污染会话配置
    bound = agentic_cli._cfg(argparse.Namespace(_cfg_obj=cfg))
    assert bound is not cfg and bound.db_path == cfg.db_path


def test_model_init_failure_keeps_terminal_alive(tmp_path: Path, capsys) -> None:
    cfg = _cfg(tmp_path)
    read, say, out = _runner(["年假怎么申请？", "/tables", "/exit"])

    def broken(_cfg_obj):
        raise ValueError("Could not load model BAAI/bge-small-zh-v1.5")

    agentic_cli._interactive_loop(
        argparse.Namespace(session_id="sess_x", conversation_id=None,
                           user_id="default", _cfg_obj=cfg),
        input_fn=read, pipe_factory=broken, out=say,
    )
    text = "\n".join(out) + capsys.readouterr().out
    assert "[初始化失败]" in text
    assert "[turns]" in text       # 其余 /cmd 仍可用
    assert out[-1] == "Bye."


def test_main_defaults_to_interactive(monkeypatch, tmp_path: Path) -> None:
    called = {}

    def fake_loop(args):
        called["command"] = args.command
        called["session_id"] = args.session_id

    monkeypatch.setattr(agentic_cli, "_interactive_loop", fake_loop)
    monkeypatch.setattr("sys.argv", ["src.agentic.cli", "--session-id", "sess_main"])
    agentic_cli.main()
    assert called == {"command": None, "session_id": "sess_main"}

    monkeypatch.setattr("sys.argv", ["src.agentic.cli", "repl"])
    agentic_cli.main()
    assert called["command"] == "repl"
