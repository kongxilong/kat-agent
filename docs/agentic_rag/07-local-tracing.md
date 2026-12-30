# 07 · 本地 LangSmith 兼容可观测（数据不出本机）

> 系列文档：[返回使用主文档](../agentic_rag.md)

默认启用 **LangSmith 兼容的本地 Run 追踪**：通过 LangChain 回调 + 显式 LLM Span 采集
`chain / llm / tool / retriever` 的完整调用树，按 LangSmith Run 数据模型
（`run_id / parent_run_id / run_type / inputs / outputs / error / latency_ms / tokens /
session_id / conversation_id / request_id / user_id`）写入本机 SQLite，
默认路径 `data/logs/langsmith_traces.sqlite`。**默认不会向云端发送任何数据**。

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
`session_id` / `request_id` 过滤与 inputs/outputs 展开，且无需外部 CDN 或联网。

Run 树示例：

```text
- [chain/success] chain 78.18ms | session=sess_t2 request=req_t2
  - [chain/success] chain:call_model 19.53ms | session=sess_t2 request=req_t2
    - [llm/success] mock 2.06ms | session=sess_t2 request=req_t2
  - [chain/success] chain:call_tools 27.45ms | session=sess_t2 request=req_t2
    - [tool/success] echo 11.38ms | session=sess_t2 request=req_t2
  - [chain/success] chain:call_model 17.65ms | session=sess_t2 request=req_t2
    - [llm/success] mock 2.15ms | session=sess_t2 request=req_t2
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
    db_path: data/logs/langsmith_traces.sqlite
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
roots = store.root_trees(limit=10)         # 含 children 的 Run 树
tree = store.get_run_tree("<run_id>")      # 单次请求的完整 Run 树
```
