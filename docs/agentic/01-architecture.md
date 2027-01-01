# 01 · 架构与模块

> 系列文档：[返回使用主文档](../agentic.md)

面向内部知识答疑与智能客服场景，从 0 到 1 搭建的通用 Agentic RAG 平台。全部代码在 `src/agentic/`，**新增独立包，不改动旧的 `cli/`、`src/core/`、`src/agents/`**。

平台具备两种用法：

1. **Agentic RAG 客服**：启用意图路由、语义缓存、多轮改写、分层记忆、知识检索与 CRAG，通过 `AgenticPipeline` 一条链跑通；
2. **通用 Agent**：只用 `AgentRuntime` + 任意 SKILL.md + 注册的本地/MCP Tools，跑与客服无关的任务（不自动生成 tool，不做周期性 tool 校验增强）。

## 模块清单

| 模块 | 文件 | 职责 | 对应项目责任 |
|---|---|---|---|
| 配置 / 用户根目录 | `config.py` / `paths.py` / `project_context.py` | 读取 `~/.kat/conf.yaml`（回退工程 `conf.yaml`）的 `AGENTIC` 段与环境变量；相对路径映射到 `~/.kat`；加载工作目录 `KAT.md` 注入 prompt | — |
| LLM 适配 | `llm.py` | `ChatModel` 协议；配了真实模型走 ChatOpenAI + `fallback_model`/`fallbacks` 主备切换，否则离线 `MockChatModel` | 2 |
| 模型清单与用量 | `models.py` / `usage.py` | 可选模型汇总、会话级切换；按次记录 token 消耗的本地账本 | 2 |
| 存储底座 | `storage/` | 单 SQLite 分表模拟 Redis + MySQL，内嵌 FTS5/vec0 | 1/2/3/4 |
| 意图路由 | `router/` | 规则 + 精准/向量语义缓存 + 小模型分类；多轮改写 | 1 |
| Agent Harness | `harness/` | LangGraph StateGraph ReAct 闭环、Top-K 动态加载、Tool 注册与重试、权限校验 | 2 |
| 记忆系统 | `memory/` | 短期会话 + 长期记忆、艾宾浩斯保鲜、离线整理、上下文预算 | 3 |
| 知识链路 | `knowledge/` / `retrieval/` | 离线 Dump、混合检索、RRF、Small-to-Big、CRAG | 3/4 |
| 可观测 | `observability.py` / `tracing.py` / `sessions.py` | 分会话日志与事件流、本地 LangSmith Run 树、综合会话目录 | — |

## 请求链路（客服模式）

```
用户问题
  -> 意图路由（规则 / 精准缓存 / 向量语义缓存 / 小模型分类）
       ├─ chitchat -> 轻量寒暄应答
       ├─ handoff  -> 创建人工工单
       └─ qa
            ├─ 命中语义缓存 -> 直接返回答案
            └─ 多轮改写 -> 分层记忆+上下文预算 -> 通用 ReAct Harness
                 -> 动态加载 Top-K Skills/Tools/Memory
                 -> knowledge_search / crag_reflect / query_order ...
                 -> 写回会话、长期记忆、语义缓存
```

## 四大责任的实现要点

### 1. 意图路由与多轮改写（`router/`）

- 成本递增：规则匹配 → `cache_kv` 精准缓存 → `cache_vec` 向量语义缓存 → 小模型分类（`llm.enabled` 时启用）。
- 三类分流：`chitchat`（寒暄）、`handoff`（投诉/转人工，自动建工单）、`qa`（复杂问答）。
- 防误判约束：规则层先识别“回顾历史/明确追问”（如「我上次问了什么？」「聊到哪里了？」）与“寒暄词 + 明确提问”的混合问句，均判为 `qa` 而非 `chitchat`；模型分类结果还会经 `looks_like_question / is_history_question / is_pure_chitchat` 做 guard 兜底纠正，避免把追问误判成闲聊导致语义缓存跳过问答。
- 改写：指代补全、同义词替换、Step-forward；真实 LLM 下做语义改写，离线走规则。
- 所有 Prompt 文本集中在 `src/agentic/prompts/templates/*.md`（Jinja2 模板），经 `prompt_loader.get_prompt(name, **kw)` 读取，可用 `KAT_AGENTIC_PROMPTS_DIR` 指向自定义模板目录。

### 2. Agent Harness 与 Runtime（`harness/`）

- 基于 **LangGraph `StateGraph`** 实现 ReAct 闭环：节点用 `Command(goto=..., update=...)` 声明式路由（无 conditional edges）：`START → call_model → call_tools → call_model / wrap_up → END`，默认最多 `max_steps=8` 轮；`HarnessState` 用 `add_messages` reducer 累积消息；默认内置 `InMemorySaver` 检查点，支持 `interrupt()` 审批与时光旅行（`history/resume/time_travel`）。
- LLM 主备 fallback + 重试次数；调用前/每轮调用后 token 窗口检测、tool 输出预览、历史截断与早期轮次摘要。
- `ToolRegistry` 经 `StructuredTool` 适配为 `ParallelToolNode`（并发执行、按 LLM 输出顺序组装 ToolMessage），保留参数校验、超时与指数退避重试、`tool_audit`；本地 Tool 与 MCP Tool 统一契约。
- 执行前权限校验（`permissions.py`）：模式 + allow/ask/deny 规则 + CLI 审批闭环，不重跑。
- 渐进式上下文披露：System Prompt 常驻技能目录（name + description），技能正文与长期记忆分别由 `load_skill` / `recall_memory` 工具按需加载并以 `<system-reminder>` user 消息注入当前轮；每轮 LLM 调用后检测 Ctrl+C 终止信号；工具执行前权限校验使用 LangGraph `interrupt()`（多个待审批工具合并为一次统一授权），`Command(resume=...)` 从检查点恢复；支持 `checkpointer` + `thread_id` 状态持久化、`build_graph()` 原生调用与时光旅行。

### 3. 记忆系统与上下文管理（`memory/`）

- 短期记忆 = `turns` 表最近 N 轮；长期记忆 = `memories` 表。
- 长期记忆召回先做相关性打分/精排：`0.75 * 语义向量相似度 + 0.25 * 词面覆盖度`（模型不可用时退词面），低于 `memory_min_relevance`（默认 0.5）的记忆直接过滤，不再按重要度硬塞；被选入 Prompt 的记忆 `cited_count + 1` 并刷新 `last_cited_at`。
- Prompt 分层（Claude 渐进式披露）：消息顺序固定为 `system -> 历史消息（真实 user/assistant 交替）-> 最新 user`。System Prompt 由「角色设定 + 可用技能目录（仅 name/description）+ 长期记忆工具提示」组成且保持稳定，便于命中服务端前缀缓存；技能正文不再每轮内联，模型判断需要时调用 `load_skill`，Harness 将 SKILL.md 全文以 `<system-reminder><skills>...</skills></system-reminder>` user 消息注入当前轮（`role=tool` 只返回确认）；长期记忆不预先召回，模型调用 `recall_memory` 按需检索，召回结果以 `<system-reminder><user_memory>...</user_memory></system-reminder>` 注入，且只对实际注入的记忆 `cited_count + 1`；同一 Run 内已加载技能/已注入记忆不重复注入。工具统一通过 OpenAI 协议顶层 `tools` 字段（`ChatOpenAI.bind_tools` 的 `type=function` + `name/description/parameters`）传给模型。
- 写入策略：只有 `AgenticPipeline.handle()` 在一轮问题得到最终答案后统一写记忆——`store.add_exchange()` 单事务按 `user -> assistant` 顺序写入完整轮次（QA/闲聊/缓存命中/转人工一致）；多轮改写、模型摘要、意图路由与 Harness 工具循环等中间环节不写 `turns`；中断回答在 assistant `meta_json` 标记 `interrupted=true`；运行异常则不落库。
- 转人工工单独立落 `handoff_tickets` 表（`reason` 区分意图转人工/模型调用工具），不复用 `turns`。
- 艾宾浩斯：`R = (1 + t/S)^-1`，复习提升稳定性 `S`；`maintain` 定期衰减、淘汰低可提取度/超期记忆并清理过期缓存。
- 上下文预算递进：遗忘低重要度记忆 → 截断历史 → 摘要被丢弃轮次；CRAG 由 `crag_reflect` 工具提供知识评估与改写再检索。

### 4. 检索链路与知识保鲜（`retrieval/` + `knowledge/`）

- 全部检索能力内聚在 `src/agentic/retrieval/`：离线拆分（`chunk_text`）、中文分词（`tokenize_for_fts`）、向量化（`LocalEmbedder`）、存储与 FTS5/vec0 索引（`HybridStore`）、在线 BM25+向量召回与 RRF 粗排（`search_candidates`）、模型精排（`reranker.py`）。
- 离线 Dump（`knowledge/offline.py`）：`check_permission` 权限校验 → 父/子分层切片 → HyDE 增强（可选）→ `incremental`（按 `content_hash` 跳过未变）或 `full`（删除消失文档），任务记 `ingest_jobs`。
- 在线融合（`knowledge/online.py`）：底座 `search_candidates()` 完成双路召回与 RRF → 权限过滤 → Cross-Encoder 模型精排（`KAT_AGENTIC_RERANK_ENABLED` 开关，`KAT_AGENTIC_RERANK_MODEL` 切模型，离线自动降级 `HeuristicReranker`）→ 去重 → Small-to-Big 用父块扩召回。
