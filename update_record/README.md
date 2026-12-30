# 更新记录（update_record）

每次更新在 `update_record/<版本号>/UPDATE.md` 独立归档，版本号形如 `0.1.0.1`、`0.1.0.2`（递增最后一位；示例格式 `0.1.0.123`）。记录内容包含本次版本的更新摘要、变更文件与验证结果。

| 版本 | 日期 | 更新摘要 |
| --- | --- | --- |
| [0.1.0.1](0.1.0.1/UPDATE.md) | 2026-12-30 | 新增 `fallback_model` 配置与 `AgentRuntime` 能力；拆分 `agentic_rag.md` 为系列文档；建立本更新记录机制；重写中英文 README |
| [0.1.0.2](0.1.0.2/UPDATE.md) | 2026-12-30 | 修复多轮工具调用 `tool_calls` 丢失导致的 OpenAI 400；400 客户端错误不再无效重试；新增 `agent_io.jsonl` 完整 LLM/工具 I/O 落盘与 `/logs --io`；兼容大写 fallback 键名并修复文档链接 |
