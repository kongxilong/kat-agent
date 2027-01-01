# 版本 0.1.0.21 更新记录

- **日期**：2027-01-01
- **需求**：(1) CLI 命令前缀 Tab 无响应，增强补全；(2) 抽取所有硬编码 Prompt 到可编辑的 md 文件；(3) 新增 Agent 自省工具（使用文档 / 工具清单 / 技能清单 / 当前模式）；(4) 前置意图分类不得把明确追问判成闲聊。

## 1. CLI 命令 Tab 补全增强

- 问题根因：`/pre` 不是 `/permissions` 的字面前缀（libedit 下 `/` 还会被当作分词符），旧补全只做 `startswith` 判定，导致无候选。
- 重写 `src/agentic/cli.py` 补全逻辑：
  - `_argparse_completion_specs()` 从 `_build_parser()` 自动提取各子命令的选项与 `choices`，补充 `/permissions` 子命令与模式取值、`/logs --name` 事件名；
  - `_completion_candidates(line, names, specs)` 区分根命令与参数上下文，返回候选与上下文；
  - `_damerau_le1` / `_fuzzy_command_matches` 提供 Damerau-Levenshtein 距离 ≤ 1 的拼写容错（`/pre` → `/permissions`、`perm` → 权限事件）；
  - `_build_completer` 同时兼容 macOS libedit（`bind ^I rl_complete`，需从 `get_line_buffer/get_begidx/get_endidx` 还原被 `/` 切掉的前缀）与 GNU readline；
  - 支持命令 / 子命令参数 / `--option` / 选项取值四级补全，且不会干扰普通自然语言输入。
- 真实 libedit pty 实测：输入 `"/pre\t mo\t au\t"` 得到 `/permissions  mode  auto `。

## 2. Prompt 独立为可编辑 md 模板

- 重写 `src/agentic/prompts/loader.py` 与 `__init__.py`：`PromptLoader` 基于 Jinja2 渲染 `templates/*.md`，`get_prompt(name, **kw)` 读取、`get_raw`、`available`、`reload`；支持 `KAT_AGENTIC_PROMPTS_DIR` 覆盖目录。
- 新增模板（13 个）：`system_assistant.md`、`system_customer_service.md`、`intent_classifier.md`、`query_rewriter.md`、`history_summarizer.md`、`crag_evidence_eval.md`、`crag_query_rewrite.md`、`crag_answer.md`、`hyde_question.md`、`skill_catalog.md`、`memory_hint.md`、`disclosure_skill_notice.md`、`disclosure_memory_notice.md`，并新增 `README.md` 说明约定。
- 改造调用点：`harness/runtime.py`（默认 system prompt、披露提示）、`pipeline.py`（客服 system prompt）、`router/intent.py`、`router/rewrite.py`、`harness/context.py`、`harness/disclosure.py`、`knowledge/crag.py`、`knowledge/offline.py`，源码不再内联提示词文案。

## 3. Agent 自省工具

- 新增 `src/agentic/harness/self_tools.py`：`agent_docs`（文档列表 / 关键词检索 / 按路径读取，路径白名单防穿越）、`list_tools`、`list_skills`、`agent_status`（当前模式、配置方式、运行参数）。
- `AgentRuntime._prepare` 在未限定 `tool_names` 时自动附加自省工具；`permissions._READ_ONLY_TOOLS` 纳入 4 个工具，默认只读放行。
- `self_tools` 从 `harness/__init__.py` 导出；`pipeline.py` 装配时注册并注入 `skills_provider` 与 `permissions`。

## 4. 意图分类防误判

- `src/agentic/router/intent.py`：新增 `looks_like_question`、`is_pure_chitchat`、`is_history_question` 与相应正则/寒暄词表；规则层历史回顾类问句直接判 `qa`，寒暄词 + 明确提问且非纯寒暄判 `qa`；模型分类对 `chitchat` 结果做 guard 兜底纠正；句尾 `？`、`吗/呢/怎么/为什么/什么/哪` 等视为明确提问。
- `intent_classifier.md` 明确约束：明确提问、历史回顾、询问能力/工具/技能/模式均不得判 `chitchat`。

## 文档与测试

- 更新 `docs/agentic/03-cli-reference.md`（Tab 补全四类内容与容错）、`docs/agentic/01-architecture.md`（意图防误判、Prompt 模板）、`docs/agentic/06-permissions.md`（只读工具清单补充自省工具）、`docs/agentic/08-harness-and-extensions.md`（自省工具与 Prompt 模板章节）。
- 新增测试：`tests/test_cli_readline.py`（模糊补全、子命令/选项/取值补全）、`tests/test_prompt_loader_and_extraction.py`、`tests/test_agent_self_tools.py`、`tests/test_intent_router_history.py`。
- 验证：离线全量 `pytest` 180 passed，2 个既有失败（`test_interrupt_after_llm_round`、`test_model_options_and_cli_model_stat`，与本次改动无关）。
