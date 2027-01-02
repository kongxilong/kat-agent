# 05 · 模型配置、fallback_model 与 token 统计

> 系列文档：[返回使用主文档](../agentic.md)

## 配置主模型与备用模型

在 `conf.yaml` 的 `AGENTIC` 段增加（或用环境变量 `KAT_AGENTIC_BASE_URL` / `KAT_AGENTIC_API_KEY` / `KAT_AGENTIC_MODEL`）：

```yaml
AGENTIC:
  db_path: data/agentic.sqlite
  skills_dir: example/agentic/skills
  embed_model: BAAI/bge-small-zh-v1.5
  embed_dim: 512
  max_steps: 8
  top_k_skills: 3
  top_k_memories: 5
  tool_parallel: true
  tool_timeout: 30.0
  tool_retry_max: 3
  tool_retry_backoff: 0.5
  # token 窗口与上下文压缩（可按模型覆盖；默认 token_window=128000）
  token_window: 128000
  model_token_windows:
    your-model: 128000
    backup-model: 64000
  context_recent_turns: 6
  context_preview_after_turns: 4
  context_tool_preview_chars: 2000
  context_summary_trigger_turns: 5
  context_summary_enabled: true
  context_check_after_llm: true
  rerank_enabled: true
  rerank_model: Xenova/ms-marco-MiniLM-L-6-v2
  rerank_weight: 0.05
  semantic_cache_threshold: 0.92
  cache_ttl_seconds: 1800
  LLM:
    base_url: https://your-openai-compatible-endpoint/v1
    api_key: your-key
    model: your-model
    temperature: 0.2
    fallback_model: backup-model       # 单个备用模型（简写，继承主模型 base_url/api_key）
    # 或字典形式，可覆盖端点与密钥：
    # fallback_model:
    #   model: backup-model
    #   base_url: https://backup-endpoint/v1
    #   api_key: backup-key
    fallback_retries: 3                # 主备模型循环尝试总次数
    retry_backoff: 0.5                 # 退避基数（指数退避 0.5, 1, 2, ... 秒）
    fallbacks:                         # 更多备用模型列表（fallback_model 优先）
      - model: backup-model-2
        base_url: https://backup2-endpoint/v1
        api_key: backup2-key
```

- 同时兼容大写键名：`AGENTIC.LLM.FALLBACK_LLM` / `AGENTIC.FALLBACK_LLM` / 顶层 `FALLBACK_LLM` 与 `AGENTIC.LLM.FALLBACK_LLMS`，便于沿用既有 `conf.yaml` 风格；两种大小写可任选其一。
- 主模型 400 `invalid_request_error`（如消息组装非法）或 401/403 鉴权错误属于确定性客户端错误，不会浪费重试次数，会立即失败并在 `agent_io.jsonl` 记录完整 `llm_input` / `llm_error`，便于快速定位。
- 环境变量：`KAT_AGENTIC_LLM_FALLBACK_MODEL`（模型名字符串或 JSON 字典）、`KAT_AGENTIC_LLM_FALLBACK_BASE_URL`、`KAT_AGENTIC_LLM_FALLBACK_API_KEY`、`KAT_AGENTIC_LLM_FALLBACKS`（JSON 列表）、`KAT_AGENTIC_LLM_FALLBACK_RETRIES`、`KAT_AGENTIC_LLM_RETRY_BACKOFF`。
- 主模型任何调用失败（限流 429、超时、连接错误、5xx 等）时，`FallbackChatModel` 按 `fallback_retries` 轮循环尝试主模型 + 备用模型，指数退避后切换，并发出 `llm_fallback` 事件。
- 未配置 `LLM` 时自动使用离线 `MockChatModel`，可无密钥跑通全链路与 demo。完整参数见 `src/agentic/config.py`。

## Python API 指定备用模型

`AgentRuntime` 支持 `fallback_model` 参数（ChatModel 实例 / `LLMConfig` / 模型名字符串 / 配置字典），与原有 `backup_llms` 兼容；同时提供 `runtime.fallback_model` 与 `runtime.fallback_model_name` 属性：

```python
from src.agentic import AgenticConfig, ToolRegistry, AgentRuntime

cfg = AgenticConfig.load()
rt = AgentRuntime(
    cfg,
    ToolRegistry(cfg),
    fallback_model="backup-model",  # 或 {"model": "...", "base_url": "...", "api_key": "..."}
)
print(rt.model_name, "->", rt.fallback_model_name)
```

## `/model` 与 `/stat`

`/model` 列出当前配置的可选模型（`conf.yaml` 顶层 `*_MODEL` 槽位、`AGENTIC.LLM` 主模型、`fallback_model` 与 `fallbacks`），并标明当前生效模型；`/model <槽位名或模型名>` 可在当前会话切换实际调用模型（`/model mock` 切回离线模型，下次提问生效），切换时保留备用模型配置。API Key 只显示「已配置/未配置」，绝不回显。

```bash
.venv/bin/python -m src.agentic.cli model --json
.venv/bin/python -m src.agentic.cli stat --json
.venv/bin/python -m src.agentic.cli stat --all --recent 10
```

交互终端内：

```
>>> /model
>>> /model BASIC_MODEL
>>> /stat
>>> /stat --recent 5
>>> /stat --all --json
```

token 统计与账本格式详见 [04-sessions-and-logs.md](04-sessions-and-logs.md)。
