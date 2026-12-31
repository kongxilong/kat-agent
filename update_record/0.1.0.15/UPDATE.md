# 版本 0.1.0.15 更新记录

- **日期**：2026-12-31
- **需求**：对照 Yunjue-Agent 检查工具描述与参数如何按 OpenAI 协议传给模型；补齐当前项目工具入参说明（参数 description），并让 Prompt `<tools>` 块与 OpenAI tools 协议字段一致。

## 结论（核查）

- kat-agent 的工具并非没有描述/入参：`ToolRegistry.list_schemas()` 的 `{name, description, parameters}` 会经 `ChatOpenAI.bind_tools()` → `convert_to_openai_tool()` 组装为 OpenAI `tools[].function` 字段（含 `description` 与 `parameters` JSON Schema）随请求发送；模型据此选择工具与构造入参。
- 但原实现存在不足：
  - `_infer_schema()` 只推断参数 `type/default/required`，不读取 docstring 参数说明，参数级 `description` 缺失（只有 `create_ticket` 手写 schema 有）；
  - 不支持 `Annotated` / `Optional` / `Literal` / `list[...]` 等注解；
  - Prompt 的 `<tools>` 块只列工具名，未展示工具描述与参数写法，和 API tools 字段割裂。

## 本次实现

- `src/agentic/harness/tools.py`
  - 重写 `_infer_schema()`：支持 `Annotated` 描述、`Optional/Union`、`Literal`（enum）、`list/dict` 容器、PEP 563 字符串注解；
  - 解析 docstring 参数说明（Google `Args:` 与 Sphinx `:param:` 风格），写入参数 JSON Schema 的 `description`。
- `src/agentic/knowledge/tools.py`、`src/agentic/pipeline.py`
  - `knowledge_search` / `crag_reflect` / `knowledge_ingest` / `query_order` 补充 docstring 参数说明。
- `src/agentic/harness/runtime.py`
  - `<tools>` 文本块改为逐工具输出「工具名: 描述；参数: name(type, 必填/默认/可选值, 说明)」，与 OpenAI tools 协议字段保持一致。

## 测试与归档

- 新增 `tests/test_tool_schemas.py`（4 用例）：docstring/Annotated/Optional/Literal/list 推断；内置工具参数描述；OpenAI `bound.kwargs["tools"]` 载荷（`type=function`、`function.description`、`function.parameters`）与 registry schema 一致；`<tools>` 文本块包含描述与入参。
- 更新 `docs/agentic/08-harness-and-extensions.md`；新增本版本记录与索引。

## 验证

- `pytest tests/test_tool_schemas.py`：4 passed；
- 相关回归（工具、记忆/提示词、Harness、MCP、流式、短期记忆）：59 passed，1 failed（既有 `test_interrupt_after_llm_round` 基线问题）。
