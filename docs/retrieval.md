# Kat 本地混合检索引擎使用指南

本文说明如何使用 `src/agentic/retrieval/` 下的本地检索引擎，把手头的新 `.md` 文档拆分、入库，并做关键词匹配与向量检索。全部能力在**单个 `.sqlite` 文件**内完成，零外部服务、可离线运行。

## 1. 架构与能力

| 环节 | 实现 | 说明 |
|---|---|---|
| 文档拆分 | `chunker.py` | 段落 → 句子 → 字符窗口递归拆分，兼容中英文标点，支持块间重叠 |
| 中文分词 | `tokenizer.py` | jieba 预分词 + 2-gram 兜底，写入与查询共用同一套逻辑 |
| 关键词检索 | SQLite FTS5 (BM25) | 精确命中专有名词、错误码、API 名等 |
| 向量检索 | `sqlite-vec` + FastEmbed | `BAAI/bge-small-zh-v1.5`（512 维 ONNX，无 PyTorch），语义近似匹配 |
| 结果融合 | RRF (k=60) | 融合两路排序，兼顾字面匹配与语义召回 |
| 模型精排 | `reranker.py` | Cross-Encoder（`Xenova/ms-marco-MiniLM-L-6-v2`，ONNX）逐对打分重排；离线自动降级启发式 |

核心类 `HybridStore` 提供 `add_document` / `add_documents` / `search` / `search_candidates` / `delete_document` / `clear` / `stats`。精排服务通过 `create_reranker()` 获取，在 `HybridRetriever` 中接入，可用 `KAT_AGENTIC_RERANK_ENABLED` 开关、`KAT_AGENTIC_RERANK_MODEL` 切换模型（中文更强可选 `BAAI/bge-reranker-v2-m3-int8`）。

> **与 Agentic RAG 的关系**：本模块已完全内聚到 `src/agentic/retrieval/`，是 Agentic RAG 的唯一检索引擎（原独立 `src/retrieval/` 已移除）。`ddl(dim)` 定义了 `documents / chunks / chunks_fts / chunks_vec` 四张检索表的唯一结构，`HybridStore` 支持注入外部 `sqlite3.Connection` 与分层切片（`level` / `parent_chunk_id`）。`src/agentic/knowledge.HybridRetriever` 直接复用本模块的召回与 RRF 粗排，再叠加权限过滤、模型精排（`reranker.py`）与 Small-to-Big，详见 `docs/agentic_rag.md`。

## 2. 环境准备

依赖已加入 `pyproject.toml` 的 `retrieval` 可选组，需在 Python 3.12 环境下安装：

```bash
# 若尚未安装依赖
uv sync --extra retrieval
# 或
uv pip install --python .venv/bin/python fastembed sqlite-vec jieba
```

首次运行会自动下载约 95MB 的 ONNX 模型。代码默认走国内镜像 `HF_ENDPOINT=https://hf-mirror.com`；模型与数据集下载一次后缓存在本地，之后可离线使用。若想改用官方源，可提前设置 `HF_ENDPOINT=https://huggingface.co`。

> 如运行 BEIR 基准测试，还需 `datasets` 与 `huggingface_hub`（`uv pip install --python .venv/bin/python datasets`）。

以下命令均以项目根目录为工作目录，解释器使用 `.venv/bin/python`。

## 3. 快速上手：一份新 md 文档从拆分到检索

下面用仓库自带的示例文档 `example/retrieval/sample.md`（一段中英混合的缓存技术笔记）走通完整流程。换成你自己的 `.md` 文件只需替换路径。

### 3.1 命令行方式（推荐，最少代码）

**① 入库（自动完成拆分 + 分词 + 向量化）**

```bash
.venv/bin/python -m src.agentic.retrieval.cli add example/retrieval/sample.md \
  --db data/my_kb.sqlite \
  --doc-id cache_notes \
  --chunk-size 200 \
  --lang zh
```

输出：

```text
已入库 1 篇文档，3 个切片 -> data/my_kb.sqlite
```

**② 检索**

```bash
.venv/bin/python -m src.agentic.retrieval.cli search "热点 key 过期瞬间并发请求如何处理" \
  --mode hybrid --top-k 2 --db data/my_kb.sqlite
```

输出：

```text
query: 热点 key 过期瞬间并发请求如何处理 | mode=hybrid | top_k=2

[1] score=0.03252 doc=cache_notes fts_rank=1 vec_rank=2
    数据库。 常见解决方案有两种：一是布隆过滤器在缓存层之前拦截非法 key；... ## 缓存击穿 缓存击穿发生在某个热点 key 过期的瞬间...
```

**③ 查看库状态**

```bash
.venv/bin/python -m src.agentic.retrieval.cli stats --db data/my_kb.sqlite
```

```json
{
  "db_path": "data/my_kb.sqlite",
  "documents": 1,
  "chunks": 3,
  "fts_rows": 3,
  "vec_rows": 3,
  "embed_model": "BAAI/bge-small-zh-v1.5",
  "dim": 512
}
```

### 3.2 Python 方式（可先预览拆分结果，再入库检索）

```python
from src.agentic.retrieval import HybridStore, chunk_text

md_path = "example/retrieval/sample.md"
doc_id = "cache_notes"
text = open(md_path, encoding="utf-8").read()

# ① 单独拆分，先看看会切成几块（不需要加载模型）
chunks = chunk_text(text, doc_id=doc_id, chunk_size=200, overlap=30)
print(f"预计切成 {len(chunks)} 个切片")
for c in chunks:
    print(f"  [{c.chunk_id}] {len(c.text)} 字 | {c.text[:50].replace(chr(10), ' ')}")

# ② 入库：拆分 + FTS5 + 向量 一步完成
with HybridStore("data/my_kb.sqlite", chunk_size=200, overlap=30) as store:
    store.add_document(
        doc_id=doc_id,
        text=text,
        title="缓存系统设计与故障处理",
        source=md_path,
        lang="zh",
    )

    # ③ 检索
    hits = store.search("热点 key 过期瞬间并发请求如何处理", mode="hybrid", top_k=3)
    for i, h in enumerate(hits, 1):
        print(f"[{i}] score={h.score:.5f} fts_rank={h.fts_rank} vec_rank={h.vector_rank}")
        print("   ", h.text[:120].replace("\n", " "))
```

`SearchResult` 字段：`chunk_id`、`doc_id`、`text`、`score`（RRF 分数）、`fts_rank`、`vector_rank`、`meta`。

## 4. 文档拆分详解

### 4.1 拆分策略

`chunk_text(text, doc_id, chunk_size=400, overlap=60, meta=None)`：

1. 先按空行切段落；段落 ≤ `chunk_size` 时保留整段。
2. 超长段落按中英文句末标点切句子，再顺序打包到不超过 `chunk_size` 的块中。
3. 合并过短的相邻段落，减少碎片；最后在块间保留 `overlap` 个字符的重叠上下文。
4. 每个切片 ID 形如 `{doc_id}:{seq}`（如 `cache_notes:0`）。

> `chunk_size` / `overlap` 单位是**字符数**，不是 token。中文建议 256–512 / 50–60；若文档段落很长可适当调大。

### 4.2 批量入库多个 md 文件

`add` 支持目录递归，会自动读取目录下所有 `.txt` / `.md` / `.markdown` 文件，以**文件名（不含扩展名）作为 `doc_id`**：

```bash
# 整个目录入库（注意重名文件会互相覆盖，见 6.2）
.venv/bin/python -m src.agentic.retrieval.cli add ./my_docs --db data/my_kb.sqlite --chunk-size 400
```

如需自定义每篇文档的 `title`、`lang`、`meta` 或不同 `chunk_size`，可用 JSONL 格式（每行一个 JSON 对象，字段 `doc_id`、`text` 必填，其余可选）：

```jsonl
{"doc_id": "doc_a", "title": "标题A", "text": "文档正文……", "lang": "zh", "chunk_size": 300, "meta": {"category": "技术"}}
{"doc_id": "doc_b", "title": "Title B", "text": "English body ...", "lang": "en"}
```

```bash
.venv/bin/python -m src.agentic.retrieval.cli add ./docs.jsonl --db data/my_kb.sqlite
```

Python 批量接口：

```python
docs = [
    {"doc_id": "doc_a", "text": "……", "title": "标题A", "lang": "zh"},
    {"doc_id": "doc_b", "text": "……", "title": "Title B", "lang": "en"},
]
with HybridStore("data/my_kb.sqlite") as store:
    counts = store.add_documents(docs)  # 返回每篇文档生成的切片数
    print(counts)
```

## 5. 检索详解

### 5.1 三种模式

| `--mode` | 原理 | 适合场景 |
|---|---|---|
| `hybrid`（默认） | FTS5 + 向量两路结果用 RRF 融合 | 通用首选，兼顾专有名词与语义 |
| `fts` | BM25 关键词匹配，中文 jieba + 2-gram | 精确词、型号、报错码、短词 |
| `vector` | 512 维余弦相似度 KNN | 语义相近但措辞不同的查询 |

```bash
.venv/bin/python -m src.agentic.retrieval.cli search "布隆过滤器" --mode fts --db data/my_kb.sqlite
.venv/bin/python -m src.agentic.retrieval.cli search "如何处理数据库瞬时压力骤增" --mode vector --db data/my_kb.sqlite
.venv/bin/python -m src.agentic.retrieval.cli search "缓存失效重建" --mode hybrid --top-k 5 --json --db data/my_kb.sqlite
```

`--json` 输出结构化结果，便于程序消费。

### 5.2 Python 进阶参数

```python
hits = store.search(
    "缓存失效重建",
    mode="hybrid",        # hybrid | fts | vector
    top_k=10,             # 返回条数
    candidate_k=40,       # 每路候选数（自动保证 >= top_k * 2）
    rrf_k=60,             # RRF 平滑常数
)
```

关键词通道与向量通道都返回**切片级**结果；同一个文档可能被多个切片命中。

## 6. 文档增删改与增量更新

```python
with HybridStore("data/my_kb.sqlite") as store:
    # 相同 doc_id 再次 add 会覆盖旧版本（含切片、FTS5、向量），可用于增量更新
    store.add_document(doc_id="cache_notes", text="更新后的 Markdown 内容……")

    # 删除单篇文档
    store.delete_document("cache_notes")

    # 清空整个库
    # store.clear()

    print(store.stats())
```

注意：覆盖更新时应保持相同的 `chunk_size` / 模型维度，避免残留不一致的向量。

## 7. 参数调优与模型切换

- **中文 / 中英混合**：默认 `BAAI/bge-small-zh-v1.5`（512 维）即可；中文查询优先用 `hybrid`，因为中文关键词通道通常更强。
- **英文为主**：可通过环境变量切换为英文模型重建库（换模型后必须重新入库，且 `dim` 需匹配）：

```bash
KAT_EMBED_MODEL=BAAI/bge-small-en-v1.5 KAT_EMBED_DIM=512 \
  .venv/bin/python -m src.agentic.retrieval.cli add ./en_docs --db data/en_kb.sqlite
```

- **`chunk_size` 选择**：太小会割裂上下文，太大则单块语义发散、稀释向量。中文笔记/文档一般 300–500 字符较稳。
- **`--mode` 选择**：若查询多为精确术语，`fts` 往往最准；若查询是口语化描述，`vector` / `hybrid` 更合适。

## 8. 自带实测与 BEIR 基准

```bash
# 运行内置中/英/混合样例，输出 fts/vector/hybrid 的 nDCG@10、Recall@10、MRR@10
.venv/bin/python -m src.agentic.retrieval.cli demo

# 运行 BEIR 基准（默认 scifact；首次会下载数据集）
.venv/bin/python -m src.agentic.retrieval.cli benchmark --dataset scifact --db data/beir_scifact.sqlite

# 调参时复用已入库数据库，免于重复编码
.venv/bin/python -m src.agentic.retrieval.cli benchmark --dataset scifact \
  --db data/beir_scifact.sqlite --skip-ingest

# 单元测试
.venv/bin/python -m pytest tests/test_retrieval.py -q -o addopts=""
```

基准指标包括 nDCG@10 / Recall@10 / Recall@100 / MRR@10，在完整 corpus 上检索、仅在 qrels 上计分（BEIR 标准口径）。

## 9. 常见问题

**Q：中文查询召回差？**
确认入库和查询都走本模块（写入前已用 `tokenize_for_fts` 预分词）；FTS5 默认 `unicode61` 无法切连续中文，本模块已用 jieba + 2-gram 解决，不要绕过 `HybridStore` 直接写 FTS5 表。

**Q：模型下载失败 / SSL 报错？**
代码默认设置 `HF_ENDPOINT=https://hf-mirror.com`。如需覆盖：`export HF_ENDPOINT=https://hf-mirror.com` 后重试。

**Q：换了 Embedding 模型后检索结果异常？**
向量维度或模型变了必须删掉旧 `.sqlite` 重新入库，否则向量空间不一致。可用 `stats` 查看 `embed_model` 与 `dim` 是否与建库时一致。

**Q：CLI 的 `--db` 放哪里？**
`--db` 是各子命令的通用选项，放在子命令后即可，例如 `add ... --db data/kb.sqlite` 或 `stats --db data/kb.sqlite`。
