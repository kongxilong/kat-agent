# Prompt 模板目录

本目录集中存放所有发送给模型的提示词（Markdown 文件，Jinja2 语法）。
修改对应 `.md` 后下一次调用即生效，无需改 Python 代码；部署时可用环境变量
`KAT_AGENTIC_PROMPTS_DIR` 指向自定义目录覆盖本目录。

## 当前生效的模板

| 模板文件 | 用途 | 使用位置 |
| --- | --- | --- |
| `system_assistant.md` | 通用 Agent 默认 System Prompt | `harness/runtime.py` |
| `system_customer_service.md` | 客服/知识答疑 Agent System Prompt（变量 `summary` 为历史摘要） | `pipeline.py` |
| `system_coding.md` | 编码 Agent System Prompt（写代码/建工程工作流；变量 `summary` 为历史摘要） | `pipeline.py` |
| `agent_environment.md` | 编码 Agent 的运行环境块（变量 `workspace` / `os` / `shell` / `date`） | `harness/runtime.py` |
| `subagent_general.md` | `Agent` 子代理（general-purpose）系统提示词 | `pipeline.py` |
| `subagent_explore.md` | `Agent` 子代理（explore / plan，只读）系统提示词 | `pipeline.py` |
| `intent_classifier.md` | 前置意图分类（chitchat / handoff / qa） | `router/intent.py` |
| `query_rewriter.md` | 多轮查询改写（指代消解 / 检索改写） | `router/rewrite.py` |
| `history_summarizer.md` | 上下文窗口超限后的历史摘要 | `harness/context.py` |
| `crag_evidence_eval.md` | CRAG 证据相关性评估 | `knowledge/crag.py` |
| `crag_query_rewrite.md` | CRAG 证据不足时的查询改写 | `knowledge/crag.py` |
| `crag_answer.md` | CRAG 基于证据生成回答 | `knowledge/crag.py` |
| `hyde_question.md` | HyDE 假设性问题生成 | `knowledge/offline.py` |
| `skill_catalog.md` | System Prompt 中的技能目录块（变量 `items`） | `harness/disclosure.py` |
| `memory_hint.md` | System Prompt 中的长期记忆检索提示 | `harness/disclosure.py` |
| `disclosure_skill_notice.md` | `load_skill` 后注入 `system-reminder` 的引导语 | `harness/runtime.py` |
| `disclosure_memory_notice.md` | `recall_memory` 召回记忆注入的引导语 | `harness/runtime.py` |
| `web_fetch_extract.md` | WebFetch 按 prompt 从网页正文提取/总结信息（变量 `prompt` / `content`） | `harness/builtin_tools.py` |

## 约定

- 提示词只放这里，不要再写死在 Python 中；新模板请在表格登记。
- 变量使用 `{{ name }}`，条件块使用 `{% if summary %}`；模板输出会自动去除首尾空白。
- 本目录中其余文件（`worker.md`、`toolsmiths_agent.md`、`step_tool_analyzer*.md` 等）
  是历史遗留模板，当前代码未引用，保持原样未删除。
- 工具自身的 schema 描述（工具名、参数说明）属于工具契约，仍定义在对应工具注册代码中。
