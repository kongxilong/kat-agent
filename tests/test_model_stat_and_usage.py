# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""可选模型、token 用量本地账本、/stat 与启动时会话选择。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.agentic import AgenticConfig
from src.agentic.llm import LLMResponse, MockChatModel, _extract_usage
from src.agentic.models import active_model_name, load_model_options
from src.agentic.observability import set_session_context, set_session_logger
from src.agentic.storage import LocalStore
from src.agentic.usage import (
    load_all_usage,
    load_session_usage,
    record_llm_usage,
    summarize_usage,
    usage_path,
)


def _cfg(tmp_path: Path) -> AgenticConfig:
    cfg = AgenticConfig.load()
    cfg.db_path = str(tmp_path / "agentic.sqlite")
    cfg.log_dir = str(tmp_path / "logs")
    cfg.log_enabled = True
    cfg.log_per_session = True
    cfg.rerank_enabled = False
    cfg.embed_dim = 8
    cfg.tool_retry_backoff = 0.0
    return cfg


def test_llm_calls_record_usage_and_summarize(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    set_session_logger("sess_usage", cfg=cfg)
    set_session_context("sess_usage")
    model = MockChatModel(cfg.llm)

    r1 = model.invoke([{"role": "user", "content": "你好，请问年假怎么申请？"}])
    r2 = model.invoke([{"role": "user", "content": "那要提前几天提交？"}])
    assert r1.usage["source"] == "estimated" and r1.usage["total_tokens"] > 0
    assert r2.usage["source"] == "estimated"

    recs = load_session_usage("sess_usage", cfg=cfg)
    assert len(recs) == 2
    assert all(r["session_id"] == "sess_usage" for r in recs)
    summary = summarize_usage(recs)
    assert summary["calls"] == 2
    assert summary["estimated_calls"] == 2
    assert summary["total_tokens"] == r1.usage["total_tokens"] + r2.usage["total_tokens"]
    assert summary["models"]["mock"]["calls"] == 2
    assert usage_path("sess_usage", cfg=cfg).is_file()
    assert len(load_all_usage(cfg=cfg)) == 2


def test_extract_api_usage_and_cache_tokens(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    set_session_logger("sess_api", cfg=cfg)
    set_session_context("sess_api")
    ai = SimpleNamespace(
        content="答案",
        tool_calls=[],
        usage_metadata={
            "input_tokens": 120,
            "output_tokens": 45,
            "input_token_details": {"cache_read": 60, "cache_creation": 10},
        },
        response_metadata={},
    )
    usage = _extract_usage(ai, [{"role": "user", "content": "问题"}], LLMResponse(content="答案"))
    assert usage["source"] == "api"
    assert usage["input_tokens"] == 120 and usage["output_tokens"] == 45
    assert usage["cache_read_tokens"] == 60 and usage["cache_creation_tokens"] == 10

    record_llm_usage(model="deepseek-chat", session_id="sess_api", cfg=cfg, **{
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "cache_read_tokens": usage["cache_read_tokens"],
        "cache_creation_tokens": usage["cache_creation_tokens"],
        "source": "api",
    })
    summary = summarize_usage(load_session_usage("sess_api", cfg=cfg))
    assert summary["api_calls"] == 1 and summary["total_tokens"] == 165
    assert summary["cache_read_tokens"] == 60


def test_model_options_and_cli_model_stat(tmp_path: Path, capsys) -> None:
    from src.agentic.cli import _build_parser, _interactive_loop, cmd_model, cmd_stat

    cfg = _cfg(tmp_path)
    options = load_model_options(cfg)
    slots = {o.slot for o in options}
    assert "BASIC_MODEL" in slots and "AGENTIC.LLM" in slots and "mock" in slots
    assert active_model_name(cfg) == "mock"
    assert not any("sk-fb680ea22a7d4dc0b1716a31bc5132b4" in json.dumps(o.as_dict()) for o in options)

    # 子命令 --json
    args = _build_parser().parse_args(["model", "--db", cfg.db_path, "--json"])
    args._cfg_obj = cfg
    cmd_model(args)
    data = json.loads(capsys.readouterr().out)
    assert data["active"] == "mock" and any(o["slot"] == "BASIC_MODEL" for o in data["options"])

    # 交互终端 /model 与 /stat
    set_session_logger("sess_stat", cfg=cfg)
    set_session_context("sess_stat")
    record_llm_usage(model="mock", session_id="sess_stat", cfg=cfg,
                     input_tokens=10, output_tokens=20, source="estimated")
    script = iter(["/model", "/stat --recent 1", "/model mock", "/stat --json", "exit"])
    out: list[str] = []
    args_repl = SimpleNamespace(
        session_id="sess_stat", conversation_id=None, user_id="u1", _cfg_obj=cfg,
    )
    _interactive_loop(args_repl, input_fn=lambda _p: next(script),
                      pipe_factory=lambda _c: None, out=out.append)
    text = "\n".join(out)
    assert "BASIC_MODEL" in text and "当前生效模型: mock" in text
    assert "[model] 已切换当前会话模型: mock" in text
    stat_json = [json.loads(line) for line in out if line.startswith("{")]
    assert stat_json and stat_json[-1]["summary"]["total_tokens"] == 30
    assert "Token 合计: input=10 output=20 total=30" in text


def test_startup_session_selection(tmp_path: Path) -> None:
    from src.agentic.cli import _interactive_loop

    cfg = _cfg(tmp_path)
    with LocalStore(cfg.db_path, dim=cfg.embed_dim) as store:
        store.upsert_conversation("conv_history", user_id="u1", title="历史订单")
        store.add_turn("conv_history", "user", "ORD1001 发货了吗？",
                       session_id="sess_history", request_id="req_old")

    # 1) 选择序号 1 -> 续接 SQLite 记忆中的 session 与 conversation_id
    script = iter(["1", "/session", "exit"])
    out: list[str] = []
    args = SimpleNamespace(session_id=None, conversation_id=None, user_id="u1", _cfg_obj=cfg)
    _interactive_loop(args, input_fn=lambda _p: next(script),
                      pipe_factory=lambda _c: None, out=out.append)
    text = "\n".join(out)
    assert "发现 1 个已有会话" in text
    assert "[session] session_id=sess_history | conversation_id=conv_history" in text
    assert "session=续接" in text

    # 2) 输入 n -> 新建会话
    script2 = iter(["n", "/session", "exit"])
    out2: list[str] = []
    _interactive_loop(args, input_fn=lambda _p: next(script2),
                      pipe_factory=lambda _c: None, out=out2.append)
    assert "session=新建" in "\n".join(out2)
    assert "[session] session_id=sess_history" not in "\n".join(out2)

    # 3) --resume 跳过选择
    args_resume = SimpleNamespace(
        session_id=None, resume="sess_history", no_session_select=False,
        conversation_id=None, user_id="u1", _cfg_obj=cfg,
    )
    _interactive_loop(args_resume, input_fn=lambda _p: "exit",
                      pipe_factory=lambda _c: None, out=out2.append)
    assert "session_id=sess_history | conversation_id=conv_history | user_id=u1 | session=续接" in "\n".join(out2[-3:])
