# Kat Agentic RAG 评测指南（RAGAS + MRR/Recall@K 过程指标）

## 0. 现状评估与结论

- 引入前：仅有 `src/agentic/retrieval/benchmark.py` 的 BEIR 离线检索评测（nDCG@10 / Recall@10 / Recall@100 / MRR@10），**无 RAGAS 结果评测**，也没有面向 Agent 运行链路的过程指标统计。
- 引入后：新增 `src/agentic/evaluation/` 包，提供
  1. **RAGAS 结果评测**（`faithfulness`、`answer_relevancy`、`context_precision`、`context_recall`、`answer_correctness`），基于 `ragas>=0.4.0`；
  2. **过程指标**（`MRR@K`、`Recall@K`、`nDCG@K`、`Precision@K`、`Hit@K`、`MAP@K`），直接从 Agent 运行事件中抽取真实检索到的 doc_id，支持多 K；
  3. **运行过程统计**（LLM 调用数、tool 调用/失败数、上下文压缩/截断/摘要次数、缓存命中、路由准确率、延迟）；
  4. **无密钥离线降级**：未安装 ragas 或未配置真实 LLM 时，自动使用启发式近似指标（明确标注 `backend=offline_heuristic`），保证 CI 可跑通。

## 1. 安装

```bash
uv pip install 'ragas>=0.4.0'
# 或用可选依赖
uv pip install -e '.[eval]'
```

真实 RAGAS 指标需要配置 OpenAI 兼容模型（在 `conf.yaml` 的 `AGENTIC.LLM` 或环境变量 `KAT_AGENTIC_BASE_URL` / `KAT_AGENTIC_API_KEY` / `KAT_AGENTIC_MODEL`），评测 Embedding 复用本地 `BAAI/bge-small-zh-v1.5`（无需额外 Embedding 服务）。

## 2. 评测集格式（JSONL）

每行一条 JSON，示例见 `example/evaluation/samples.jsonl`：

```json
{
  "id": "q001",
  "query": "年假怎么申请？",
  "relevant_doc_ids": ["leave_policy"],
  "reference_answer": "员工需在 OA 系统「休假管理」模块提交年假申请，提前至少 3 个工作日……",
  "reference_contexts": ["员工需在 OA 系统「休假管理」模块提交年假申请……"],
  "expected_intent": "qa"
}
```

| 字段 | 作用 |
| --- | --- |
| `query` | 必填，用户问题 |
| `relevant_doc_ids` / `qrels` | 过程指标 MRR@K / Recall@K 的正样本（必填才有过程指标） |
| `reference_answer` | `answer_correctness` / 离线近似答案 F1 |
| `reference_contexts` | `context_recall` / 离线近似上下文召回 |
| `expected_intent` | 可选，计算 `route_accuracy` |
| `answer` / `retrieved_contexts` | 可选，预先生成的答案与上下文，配合 `evaluate_samples()` 离线打分 |

## 3. 命令行使用

```bash
# 1) 完整客服链路评测（过程指标 + RAGAS/离线结果指标）
python -m src.agentic.cli evaluate example/evaluation/samples.jsonl \
  --mode pipeline --ks 1,5,10 --quality auto

# 2) 只跑检索链路，快速做 MRR@K / Recall@K 回归
python -m src.agentic.cli evaluate example/evaluation/samples.jsonl \
  --mode retrieval --ks 1,5,10 --quality none

# 3) 强制真实 RAGAS（需配置真实 LLM 并安装 ragas）
python -m src.agentic.cli evaluate example/evaluation/samples.jsonl \
  --quality ragas --save data/eval_report.json

# 4) 输出完整 JSON 报告
python -m src.agentic.cli evaluate example/evaluation/samples.jsonl --json
```

`--quality` 选项：`auto`（默认，满足条件自动启用 RAGAS，否则离线近似）、`ragas`、`offline`、`none`。
`--session-id` 可指定本次评测会话 ID；每个样本自动分配独立 `request_id`，可用 `logs --session-id <id> --request-id <rid>` 回放单条样本的完整运行轨迹。

输出示例：

```text
[evaluate] mode=pipeline samples=5 quality_backend=offline_heuristic
  过程指标: mrr@1=0.8000 mrr@5=0.8000 mrr@10=0.8000 recall@1=0.8000 recall@5=1.0000 ...
  结果指标: faithfulness=0.62 ... answer_correctness=0.51 ...
  运行统计: llm_calls=10 tool_calls=5 context_compressions=0 ... route_accuracy=1.0
```

## 4. Python API

```python
from src.agentic.config import AgenticConfig
from src.agentic.evaluation import (
    EvalSample, evaluate_pipeline, evaluate_retriever, load_eval_jsonl,
)
from src.agentic.pipeline import AgenticPipeline

cfg = AgenticConfig.load()
pipe = AgenticPipeline(cfg)
samples = load_eval_jsonl("example/evaluation/samples.jsonl", limit=20)

report = evaluate_pipeline(
    pipe, samples,
    ks=(1, 5, 10),
    quality_backend="auto",   # ragas | offline | none | auto
)
print(report.process["metrics"]["mrr@10"])
print(report.process["metrics"]["recall@10"])
print(report.quality["metrics"])
print(report.runtime_stats)

# 单独对某批 rank 结果计算过程指标
from src.agentic.evaluation import compute_process_metrics
print(compute_process_metrics(
    {"q1": ["doc_a", "doc_b"]}, {"q1": {"doc_b": 1}}, ks=(1, 5, 10)
)["mrr@5"])
```

## 5. 指标口径说明

- **MRR@K**：首个相关文档出现在前 K 位的倒数排名均值；无命中记 0。
- **Recall@K**：前 K 位命中的相关文档数 / 该 query 全部相关文档数。
- **nDCG@K / Precision@K / Hit@K / MAP@K**：按去重后的 doc_id 有序列表计算（同一文档多个切片只按首次出现计分）。
- **过程指标来源**：`evaluate_pipeline` 通过 `EventReporter` 监听运行过程中的 `retrieval` 事件，采集真实 `doc_ids` 与 `contexts`，不是事后重跑检索，因此能反映路由、缓存、CRAG 改写、权限过滤等整条链路的真实召回表现。
- **RAGAS 指标**：调用 `ragas.evaluate`（0.4.x `collections` 指标），LLM 走 `AGENTIC.LLM` 的 OpenAI 兼容端点，Embedding 用量本地 `LocalEmbedder` 适配的 `BaseRagasEmbedding`。
- **离线近似指标**：使用中文 2-gram + 英文词元的覆盖度 / F1 计算，仅用于回归和无密钥验证，不等同于 RAGAS 的 LLM 语义评判；报告中的 `notice` 与 `backend` 会明确提示。

## 6. 与 BEIR 基准的关系

| 评测入口 | 适用对象 | 指标 |
| --- | --- | --- |
| `python -m src.agentic.cli benchmark` | BEIR 公开数据集（如 scifact），离线检索底座对比 | nDCG@10 / Recall@10 / Recall@100 / MRR@10 |
| `python -m src.agentic.cli evaluate --mode retrieval` | 自有业务评测集，检索链路回归 | MRR@K / Recall@K / nDCG@K / Precision@K / Hit@K / MAP@K |
| `python -m src.agentic.cli evaluate --mode pipeline` | 自有业务评测集，完整 Agent 客服链路 | 上述过程指标 + RAGAS 结果指标 + 运行统计 |
