# 版本 0.1.0.6 更新记录

- **日期**：2026-12-30
- **背景**：用户反馈 `/traces --serve` 页面里 LLM 调用缺少区分度，tool call 不显示毫秒级调用时间，每个节点显示的 `session_id` / `request_id` 都相同，无法区分单次调用。

## 根因分析

1. 本地 SQLite `runs` 表其实已保存每个 Run 唯一的 `run_id`、毫秒级 `start_time` / `end_time` / `latency_ms`、`serialized` / `metadata` / `total_tokens`，但旧 Web UI 只渲染 `run_type / name / latency_ms / status / session_id / request_id`，未展示 `run_id`、时间戳、模型名、调用序号等区分信息。
2. `session_id`（同一次 CLI 会话共享）与 `request_id`（同一次提问共享）按 LangSmith 语义本就相同；缺少 `trace_id`（根 Run ID）与 `run_id`（单次调用 ID）让多个 LLM / tool 调用看起来难以分辨。
3. 一次模型调用会同时产生 `runtime` 显式 Span（`LangSmithTraceCallback.llm_span`，以模型名命名）与 `langchain` 回调 Span（`ChatOpenAI`），旧页面未标注层级，容易被误认为多次调用。

## 本次更新内容

### 1. Run 树标注（兼容历史数据，无需迁移）

- `src/agentic/tracing.py`：
  - 新增 `_local_time` / `_extract_model_name` / `_extract_step` / `_extract_span_layer`，并在 `LocalTraceStore._annotate_tree` 为每个节点补充 `trace_id`（向上追溯根 Run）、`seq`、`call_index`（同类型第 N 次调用）、`step`、`model_name`、`span_layer`、`start_local` / `end_local`（本地 `HH:MM:SS.mmm`）。
  - 新增 `LocalTraceStore.trace_by_run(run_id)`：按任意 Run ID 反查其所属完整 Trace 树；`/api/runs?run_id=...` 支持该定位。
  - `llm_span()` 写入 `metadata={"span_layer": "runtime"}`，与 LangChain 回调 Span 区分。

### 2. Web UI / CLI 展示增强

- `_HTML`：每个 Run 头部展示模型名、调用序号 `#N`、`step`、`span_layer`、token、耗时、**本地毫秒开始时间**、可点击的 `trace=` / `run=` 短 ID；`session/req` 弱化为次要信息。新增 `trace / run_id` 与 `run_type` 过滤、最近 20/50/100 切换、清空按钮；展开详情显示完整起止时间、全部 ID、metadata 与 token 明细。
- `format_tree` 与 `cmd_traces`：终端输出同步增加 `@HH:MM:SS.mmm`、`#N`、`step`、`trace=` / `run=`。

### 3. 文档与测试

- `docs/agentic/07-local-tracing.md`：补充标识语义（`session_id` / `request_id` / `trace_id` / `run_id`）、调用区分度说明与新版 Run 树示例。
- `tests/test_tracing.py`：新增 `test_trace_tree_annotations_and_run_lookup`，覆盖 trace_id / 调用序号 / 毫秒本地时间 / 模型名与层标识 / `trace_by_run`。

## 变更文件

- 代码：`src/agentic/tracing.py`、`src/agentic/cli.py`
- 测试：`tests/test_tracing.py`
- 文档：`docs/agentic/07-local-tracing.md`
- 归档：`update_record/0.1.0.6/UPDATE.md`、`update_record/README.md`

## 验证结果

- `pytest tests/test_tracing.py`：**8 passed**。
- 真实 `data/logs/langsmith_traces.sqlite` 端到端验证：用用户截图中的 `create_ticket` run_id 反查整条 Trace，13 个 Run 均具备唯一 `run=...`、共享 `trace=898b9ae0`、毫秒级 `@19:50:12.649` 等本地开始时间、`#1..#5` LLM 调用序号与 `ChatOpenAI · deepseek-flash` / `deepseek-flash [runtime]` 模型与层标识。
