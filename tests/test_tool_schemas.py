# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""工具描述与入参 Schema 拼接测试：验证 OpenAI tools 协议携带完整描述与参数，且不写入 user 消息。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal, Optional

import pytest

from src.agentic.config import AgenticConfig, LLMConfig
from src.agentic.harness import AgentRuntime, InterruptController, ToolRegistry
from langchain_openai import ChatOpenAI

from src.agentic.llm import LLMResponse


class _ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.last_messages = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.last_messages = messages
        item = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return item


@pytest.fixture
def cfg(tmp_path):
    c = AgenticConfig.load()
    c.db_path = str(tmp_path / "schemas.sqlite")
    c.log_dir = str(tmp_path / "logs")
    c.skills_dir = str(Path(__file__).resolve().parents[1] / "example" / "agentic" / "skills")
    c.llm = LLMConfig()
    c.rerank_enabled = False
    c.log_enabled = False
    c.tool_retry_backoff = 0.0
    return c


def test_infer_schema_reads_docstring_and_typed_annotations(cfg):
    reg = ToolRegistry(cfg)

    def search(
        query: Annotated[str, "检索关键词"],
        top_k: int = 5,
        dept: Optional[str] = None,
        mode: Literal["fast", "full"] = "fast",
        tags: list[str] | None = None,
    ) -> dict:
        """检索知识库。

        Args:
            query: 用户问题
            top_k: 返回片段数量，默认 5
            dept: 部门过滤条件
            mode: 检索模式
            tags: 标签过滤
        """
        return {}

    reg.register("search", "检索知识库", search)
    schema = reg.list_schemas(["search"])[0]["parameters"]
    props = schema["properties"]
    assert schema["required"] == ["query"]
    assert props["query"] == {"type": "string", "description": "检索关键词"}
    assert props["top_k"] == {"type": "integer", "default": 5, "description": "返回片段数量，默认 5"}
    assert props["dept"]["type"] == "string" and props["dept"]["description"] == "部门过滤条件"
    assert props["mode"]["type"] == "string" and props["mode"]["enum"] == ["fast", "full"]
    assert props["mode"]["default"] == "fast"
    assert props["tags"]["type"] == "array" and props["tags"]["items"] == {"type": "string"}


def test_builtin_tools_expose_arg_descriptions(cfg):
    from src.agentic.pipeline import AgenticPipeline

    pipe = AgenticPipeline(cfg, extra_tools=True)
    schemas = {s["name"]: s for s in pipe.registry.list_schemas()}
    ks = schemas["knowledge_search"]["parameters"]["properties"]
    assert ks["query"]["description"] and ks["top_k"]["description"] and ks["dept"]["description"]
    qo = schemas["query_order"]["parameters"]["properties"]["order_id"]
    assert "订单编号" in qo["description"]
    pipe.close()


def test_openai_tools_payload_has_description_and_args_schema(cfg):
    reg = ToolRegistry(cfg)

    def query_order(order_id: str, verbose: bool = False) -> dict:
        """查询订单。

        Args:
            order_id: 订单编号，如 ORD1001
            verbose: 是否返回完整物流轨迹
        """
        return {}

    reg.register("query_order", "根据订单号查询订单状态与物流信息。", query_order)
    schemas = reg.list_schemas()
    bound = ChatOpenAI(base_url="http://localhost:1", api_key="EMPTY", model="m").bind_tools(schemas)
    tools = bound.kwargs["tools"]
    assert len(tools) == 1
    fn = tools[0]["function"]
    assert tools[0]["type"] == "function"
    assert fn["name"] == "query_order"
    assert fn["description"] == "根据订单号查询订单状态与物流信息。"
    assert fn["parameters"]["type"] == "object"
    assert fn["parameters"]["required"] == ["order_id"]
    assert fn["parameters"]["properties"]["order_id"]["description"] == "订单编号，如 ORD1001"
    assert fn["parameters"]["properties"]["verbose"]["default"] is False
    # 与模型入参日志中的 schema 一致
    assert fn["parameters"] == schemas[0]["parameters"]


def test_tools_not_in_user_message_and_follow_openai_tools_block(cfg):
    reg = ToolRegistry(cfg)

    def echo(text: str) -> str:
        """回显输入文本。

        Args:
            text: 要回显的文本
        """
        return text

    reg.register("echo", "回显工具", echo)
    schemas = reg.list_schemas()
    bound = ChatOpenAI(base_url="http://localhost:1", api_key="EMPTY", model="m").bind_tools(schemas)
    fn = bound.kwargs["tools"][0]["function"]
    assert fn["description"] == "回显工具"
    assert fn["parameters"]["properties"]["text"]["description"] == "要回显的文本"
    assert "required" in fn["parameters"]

    llm = _ScriptedLLM([LLMResponse(content="final")])
    rt = AgentRuntime(cfg, reg, llm=llm, interrupt=InterruptController(install_signal=False))
    rt.run("请回显 hi", tool_names=["echo"], skills=[])

    user_msgs = [m for m in llm.last_messages if m["role"] == "user"]
    content = user_msgs[-1]["content"]
    assert "<tools>" not in content and "回显工具" not in content
    assert "echo" not in content
