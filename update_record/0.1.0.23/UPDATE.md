# 版本 0.1.0.23 更新记录

- **日期**：2027-01-01
- **需求**：`mcp_` 前缀不作为配置项、也不暴露给用户，只作为内部约定。

## 改动

- **删除前缀配置**
  - `MCPConfig.tool_prefix`、`MCPServerConfig.prefix` / `effective_prefix()` 移除；`as_dict()` 不再输出前缀字段；
  - 移除环境变量 `KAT_AGENTIC_MCP_TOOL_PREFIX`；
  - 旧配置里遗留的 `tool_prefix` / `prefix` 键会被静默忽略，不再生效。
- **前缀仅作内部约定**
  - `MCP_TOOL_PREFIX = "mcp_"` 移至 `src/agentic/mcp/config.py` 作为内部常量（`harness.tools` 复用导出）；
  - 远端工具在 `ToolRegistry` 内部仍以 `mcp_<远端名>` 为注册键（仅内部使用）；
  - `ToolSpec.exposed_name`：对外（模型 schema / CLI / `list_tools` / 权限规则）统一使用**远端原名**（如 `echo`），`as_schema()`、`StructuredTool.name`、`selected_tools` 均为远端原名；
  - `ToolRegistry` 新增 `has()` / `tool_names()`，`get()` / `call()` / `list_schemas()` 支持按对外名称解析；
  - `MCPManager` 注册/状态/摘要均输出远端原名（`summary()` 不再含 `tool_prefix`，`status().tools` 为远端名）；重名（与本地工具或已注册 MCP 工具）跳过并 warning。
- **调用方适配**
  - `AgentRuntime._prepare/_to_langchain_tools/call_tools/stats` 改为基于 `registry.has/get/tool_names` 解析，技能声明与 `tool_names` 均支持远端原名；
  - 权限校验、审批请求、事件与 `tool_audit` 均使用对外工具名；
  - `self_tools.list_tools()` 按对外名称输出并按名称排序；
  - CLI `mcp` / `/mcp` / `config` 展示不再输出前缀字段与内部注册名。
- **文档**
  - 更新 `docs/agentic/09-mcp.md`（删除 `tool_prefix`/`prefix`/环境变量说明，示例与权限规则改为远端原名）、`06-permissions.md`、`08-harness-and-extensions.md`、`03-cli-reference.md`、`docs/agentic.md`、`README.md`。
- **测试**
  - 更新 `tests/test_mcp.py`：配置解析（旧前缀键忽略）、Manager 注册/状态/摘要输出远端原名、重名冲突、权限规则按远端原名、Runtime 工具 schema 与调用、CLI 展示。

## 验证

- `tests/test_mcp.py`：17 passed
- 离线全量 `pytest`：除既有失败（`test_interrupt_after_llm_round`、`test_model_options_and_cli_model_stat`）与并行提交 `b14b828` 新增的 `tests/test_kat_home_and_kat_md.py` 在当前沙箱下 `mkdir(exist_ok=True)` 报 `EEXIST` 的环境问题外，其余全部通过。
- 与并行提交合并：原 0.1.0.22 已被 `~/.kat`/`KAT.md` 提交占用，本记录顺延为 0.1.0.23。
