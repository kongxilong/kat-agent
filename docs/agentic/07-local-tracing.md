# 07 · 本地 LangSmith 兼容可观测（数据不出本机）

> 系列文档：[返回使用主文档](../agentic.md)

默认启用 **LangSmith 兼容的本地 Run 追踪**：通过 LangChain 回调 + 显式 LLM Span 采集
`chain / llm / tool / retriever` 的完整调用树，按 LangSmith Run 数据模型
（`run_id / parent_run_id / run_type / inputs / outputs / error / latency_ms / tokens /
session_id / conversation_id / request_id / user_id`）写入本机 SQLite，
默认路径 `~/.kat/logs/langsmith_traces.sqlite`。**默认不会向云端发送任何数据**。

## 快速使用（零外部服务）

直接提问即自动采集，然后用 `traces` 查看：

```bash
.venv/bin/python -m src.agentic.cli chat "年假怎么申请？"
.venv/bin/python -m src.agentic.cli traces                # 最近 20 个根 Run 列表
.venv/bin/python -m src.agentic.cli traces --run-id <id>  # 查看单次请求的完整调用树
.venv/bin/python -m src.agentic.cli traces --json         # 导出 JSON（便于接入自建看板）
.venv/bin/python -m src.agentic.cli traces --serve        # 启动本地 Web UI: http://127.0.0.1:1985
.venv/bin/python -m src.agentic.cli traces --prune-days 7 # 清理 7 天前的本地 Run
```

交互终端内同样可用：`/traces`（默认按当前 `session_id` 过滤）、`/traces --serve`、
`/traces --run-id <id>`、`/traces --json`。`--serve` 仅绑定 `127.0.0.1`，提供 Run 树瀑布视图、
`session_id` / `request_id` / `trace·run_id` / 类型过滤与 inputs/outputs 展开，且无需外部 CDN 或联网。
Web UI 默认只加载**最近 5 个请求**（右上角可切换 5/10/20/50），后端用单次递归 CTE 批量取根与子树，请求数很多时首屏也不会卡。
按 Ctrl+C 停止本地 Web UI 并返回终端（输入 `exit` 退出会话）。

### 标识语义与调用区分度

- `session_id`：同一次 CLI 会话的所有请求共享；`request_id`：同一次提问的所有 Run 共享。
  因此同一棵 Run 树内两者的值相同是**预期行为**，它们标识「会话 / 请求」，不标识单次调用。
- `trace_id`：根 Run 的 `run_id`，标识一次请求的完整调用树；`run_id`：每个 Run 的唯一 ID。
  Web UI 与 `/traces` 均**完整展示** `trace_id`、`run_id`、`parent_run_id`、`session_id`、`request_id`（不截断）；
  点击页面上的 `trace=` / `run=` 可按任意 Run 反查整条 Trace。
- 每个节点额外展示：**本地毫秒级开始时间**（`@HH:MM:SS.mmm`）、耗时（ms）、
  同类型调用序号（`#1`、`#2`…）、LangGraph `step`、模型名（如 `ChatOpenAI · deepseek-flash`）、
  `span_layer`（`runtime` 显式 LLM Span / `langchain` 回调 Span）与 token 用量；
  展开 `inputs / outputs / 元数据` 可见完整起止时间、完整 ID、metadata 与 token 明细。

### 怎么读这棵树（一个大框里为什么有多个子框）

- 根 `chain`（`#1`）：一次用户请求的 `AgentRuntime.run()`，耗时即端到端耗时。
- `chain:call_model`（`step 1`）：LangGraph 的模型节点；其下通常有 3 类子节点：
  - `llm:deepseek-flash` + 标签 `runtime`：harness 显式包裹的 LLM Span，记录请求/响应与 usage；
  - `llm:ChatOpenAI · deepseek-flash`：LangChain 回调记录的真正 HTTP 模型调用，嵌套在 runtime Span 内，
    **与上一层是同一次模型调用**（两层耗时接近），不是调用了两次；
  - 同名 `chain:call_model`（通常仅几 ms、`tags=seq:step:N`）：LangGraph 的条件边/路由判定，
    `outputs` 是下一个要走的节点名（如 `call_tools`），不是模型调用。
- `chain:call_tools`（`step 2`）：工具节点；若模型一次返回多个 `tool_calls`，会看到多个 `tool:*`
  子框的开始时间几乎相同、耗时重叠（`ParallelToolNode` 线程池并行），总耗时约等于最慢的那个而非求和；
  末尾的同名 `chain:call_tools`（几 ms）同样只是路由判定。
- 排查瓶颈时直接看每层耗时最长或 `error` 的子节点；`#序号` 表示同类型第几次调用，`step` 表示 LangGraph 步数。

> 说明：一次模型调用可能同时产生 `runtime` 与 `langchain` 两层 LLM Span（由 `llm_span`
> 与 LangChain `ChatOpenAI` 回调分别记录），二者时间戳与模型名一致，属于同一次调用而非重复请求。

Run 树示例：

```text
- [chain/success] chain 78.18ms @19:50:12.649 #1 trace=898b9ae0-... run=898b9ae0-... | session=sess_t2 request=req_t2
  - [chain/success] chain:call_model 19.53ms @19:50:12.654 #2 step=1 trace=898b9ae0-... run=8b56123e-... | session=sess_t2 request=req_t2
    - [llm/success] ChatOpenAI · deepseek-flash 2.06ms @19:50:12.660 #1 step=1 trace=898b9ae0-... run=d229a1cc-... | session=sess_t2 request=req_t2
  - [chain/success] chain:call_tools 27.45ms @19:50:15.057 #3 step=2 trace=898b9ae0-... run=93ad3588-... | session=sess_t2 request=req_t2
    - [tool/success] echo 11.38ms @19:50:15.063 #1 step=2 trace=898b9ae0-... run=171e0f7c-... | session=sess_t2 request=req_t2
```

## 可选：对接本机自托管 LangSmith（仍不上传云端）

如需使用 LangSmith 官方 UI，可在本地启动自托管 LangSmith（需要 Docker）：

```bash
# 参考 LangSmith 官方文档的 self-hosted 快速启动，默认 API 端口 1984
# 启动后访问 http://localhost:1984
```

然后在 `conf.yaml` 中开启转发（本地 Run 仍同步落盘，远端不可用时自动降级为纯本地追踪）：

```yaml
AGENTIC:
  langsmith:
    enabled: true
    mode: self_hosted
    endpoint: http://localhost:1984
    project: kat-agentic
    db_path: ~/.kat/logs/langsmith_traces.sqlite
```

也可通过启动参数或环境变量覆盖：`--langsmith-mode local|self_hosted|off`、
`KAT_AGENTIC_LANGSMITH_MODE`、`KAT_AGENTIC_LANGSMITH_ENDPOINT`、
`KAT_AGENTIC_LANGSMITH_PROJECT`、`KAT_AGENTIC_LANGSMITH_DB_PATH`、
`KAT_AGENTIC_LANGSMITH_ENABLED`、`KAT_AGENTIC_LANGSMITH_TAGS`。

**云端防护**：`self_hosted` 模式下 `assert_local_endpoint` 仅允许 `localhost / 127.0.0.1 / ::1`、
`.localhost / .local` 与私有网段（如 `192.168.x.x`）。指向 `api.smith.langchain.com` 等云端地址
会直接报错拒绝上传；确需上传云端时必须显式配置 `allow_cloud: true`（或
`KAT_AGENTIC_LANGSMITH_ALLOW_CLOUD=1`）。`mode=off` 可完全关闭追踪采集。

## Python API 读取追踪

```python
from src.agentic.tracing import LocalTraceStore, LangSmithConfig

store = LocalTraceStore(LangSmithConfig.from_dict().db_path)
print(store.stats())                       # 总数、按类型/状态统计、会话数
roots = store.root_trees(limit=10)         # 含 children 的 Run 树（默认 limit=5）
tree = store.get_run_tree("<run_id>")      # 单次请求的完整 Run 树
```
