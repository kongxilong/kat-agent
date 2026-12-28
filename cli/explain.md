

读完 `cli.py` 后，结论很清晰：**`react.py` 是「一个干活的执行体」，而 `cli.py` 是「把它包起来的上层编排壳 + 产品入口」**。`cli.py` 里那些"额外 agent 能力"，本质是把单个 ReAct 循环升级成了一个**多智能体（Multi-Agent）协作图**。下面分三块讲。

## 一、cli.py 的整体定位与运行过程

`cli.py` 顶部最关键的一行是：

```python
from src.core import build_graph
graph = build_graph().compile()
```

注意：**它不再自己定义 ReActAgent，而是从 `src.core` 里拿一张编译好的图**。也就是说 `react.py` 的 ReAct 循环被"降级"成了这张大图里的一个子节点（执行者），而 `cli.py` 负责的是更上层的编排、技能选择、配置管理和终端交互。

### 启动流程（`main` 函数）

```
main()
 └─ _init_input_support / _suppress_console_logging   # 终端编码、日志、Tab补全
 └─ _load_existing_config → 读 conf.yaml               # 模型/模式/技能目录配置
 └─ _print_banner                                      # Yunjue CLI 横幅
 └─ 交互判断 sys.stdin.isatty():
      ├─ 选 skills_dir → _ensure_skills_dir_exists → _persist_skills_dir
      ├─ 内部工具s(skills_dir)                        # 扫描所有 SKILL.md
      ├─ 选 mode: auto / manual
      │    └─ manual → _multi_select_list 让用户勾选"允许哪些 skill"
      ├─ _has_valid_model_config? 否则 _configure_model_interactive 引导填 base_url/api_key/model
      └─ 进入 _interactive_loop（REPL） 或 单次 _run_task_with_mode
```

### 单次任务流程（`_run_task_with_mode` → `_run_task_with_live_output`）

```
用户任务
 → select_skills_auto(pool, task)        # 用一次 LLM 调用做"技能路由"，挑出必要 skill
 → build_final_prompt(selected, task)    # 把选中 SKILL.md 全文拼进指令
 → graph_event_stream(final_prompt)      # 喂给多智能体图，开始 astream
 → EventParser.parse → _format_payload   # 把图事件翻译成终端可读的输出
 → 实时 print（带 _Spinner 转圈动画）
 → 最终拿到 Final answer
```

REPL 里支持 `/help /skills /mode /model /exit`，可以随时换技能模式、切模型。

## 二、关键发现：cli 里藏着一套多智能体架构

最强的证据在 `_format_payload`——它要按不同 **role** 渲染事件，而这些 role 恰好暴露了图里的几种 agent：

| role | 角色职责 | 关键字段 | 对应什么 |
|------|---------|---------|---------|
| **manager** | **编排者/规划者**：拆解任务、决定需要哪些工具、给使用建议、做上下文摘要 | `required_tool_names`、`pending_tool_requests`、`tool_usage_guidance`、`context_summary` | 上层大脑 |
| **tool_developer** | **工具开发者**：manager 发现缺工具时，由它**现场造工具** | `created_tools`，spinner 显示 "Tool Developer is building X" | 动态工具合成 |
| **executor** | **执行者**：真正跑 ReAct 循环、调模型、执行工具 | `human/ai/tool/context_summary`，带 `tool_calls` | **就是 react.py 的 ReActAgent** |
| **integrator** | **整合者**：汇总全过程，产出最终答案 | `final_answer`、`reasoning_summary` | 收口输出 |

这套结构是典型的 **Supervisor（管理者）+ Worker（执行者）** 分层架构，运行关系大致是：

```
        用户任务 + 选中 Skills
                  │
                  ▼
          ┌───────────────┐
          │    Manager    │  判断：这个任务需要哪些工具？现有工具有没有？
          └───────────────┘
             │ 缺工具              │ 工具齐了
             ▼                    ▼
    ┌─────────────────┐    ┌─────────────────┐
    │ Tool Developer  │    │   Executor      │  ← react.py 的 ReActAgent
    │ 现场写/补工具     │───▶│  (ReAct 循环)    │  思考→调工具→观察→反思→自愈
    │ 写入 dynamic_tools│    │  带工具执行任务   │
    └─────────────────┘    └─────────────────┘
                                    │ 执行结果/轨迹
                                    ▼
                            ┌───────────────┐
                            │  Integrator   │  整合轨迹 → 最终答案 + 推理摘要
                            └───────────────┘
```

## 三、既然有 react.py，为什么 cli 还要这些额外 agent？区别在哪

核心一句话：**react.py 解决的是"一个 agent 怎么把带工具的任务跑完、跑稳"，但它假设工具都已经存在、任务范围单一。cli 里的额外 agent 解决的是 react.py 够不着的三个问题——能力规划、工具从哪来、结果怎么收口。**

具体区分如下：

**1. 抽象层级不同**
- `react.py` = **底层执行引擎（inner loop）**：单个 LLM + 一批已有工具 + 上下文裁剪 + 空响应回滚 + 工具自我增强。它只管"怎么把这个循环跑好"。
- `cli.py` 的图 = **上层编排（outer orchestration）**：先规划要哪些工具、缺了让谁去造、造完交给 executor 跑、最后谁来汇总。它是"谁来做、按什么顺序做"的调度。

**2. 工具来源不同（最本质的差异）**
- react.py 里工具是**入参就给定**的（`tools=[...]` 绑定到 LLM）。它的 `enhance_tools` 只是**修复已有工具代码**。
- cli.py 多了 **tool_developer**，它能在运行时**凭空生成新工具**并写进 `dynamic_tools_dir`（`graph_event_stream` 专门传了这个目录）。`build_final_prompt` 里那句指令也印证了："If a required tool is missing to implement a skill, create the tool yourself."——即 **skill 描述要什么能力，tool_developer 负责把缺的能力现场补出来**。

**3. 有"任务理解技能匹配"这一层，react.py 没有**
- cli 的 `select_skills_auto` 会用一次 LLM 做**技能路由**，从一堆 `SKILL.md`（就像你现在对话里用的 office 技能体系）里挑出必要项，再 `build_final_prompt` 把全文注入。这是"先想清楚该按哪套方法论做"，react.py 本身不做这件事。
- manager 的 `required_tool_names` 也是这一层的产物：把任务翻译成"需要哪些工具/skill"。

**4. 有明确的结果整合角色**
- react.py 跑到无 tool_calls 就 END，输出就是最后一条 AI 消息。
- cli 加了 **integrator**，专门把整条多 agent 轨迹收敛成一个带 `reasoning_summary` 的 `final_answer`，交付形态更干净。

### 用一个类比收尾

- **react.py** ≈ 一个**熟练工人**：给他工具和目标，他能反复"思考—动手—检查—修工具"直到做完。
- **cli.py** ≈ 一家**小型项目公司**：有**经理(manager)** 派活、有**工具车间(tool_developer)** 现场造没见过的工具、把活交给**工人(executor，即 react.py)** 干、最后由**交付员(integrator)** 出成品，而且门外还配了一套**技能手册库(skills)** 和一个**终端前台(REPL/config)**。

两者是**包含关系而非替代关系**：cli 的多智能体图在执行环节复用了 react.py 这套 ReAct 引擎，只是在其外面套了"规划、工具合成、技能匹配、结果整合"四层能力，把"能跑的单循环"升级成了"能应对未知工具需求的完整 agent 系统"。

---

需要我把这份「react.py 执行引擎 vs cli.py 多智能体架构」的对比和分层流程图整理成一份 Word 文档，或画成一张可视化架构图吗？