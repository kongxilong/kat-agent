# 06 · 工具执行前权限校验与审批

> 系列文档：[返回使用主文档](../agentic.md)

对齐 Claude Code 的权限模型：工具真正执行前先判定 `allow / ask / deny`；`ask` 的工具在 LangGraph `call_tools` 节点内合并为**一次** `interrupt()` 暂停并落检查点，用户审批后通过 `Command(resume=...)` 从检查点现场恢复，不重跑已执行的步骤。

当前实现要点：

- 纯判定：`PermissionManager.evaluate(tool, args) -> (allow|ask|deny, reason)`，不触发交互；
- 批量审批：同一轮模型输出里多个 `ask` 工具合并到一次审批请求；
- 检查点恢复：`interrupt({"type": "tool_approval", ...})` → `Command(resume={tool_call_id 或工具名: 决定})`；
- 统一入口：`AgentRuntime.run(..., auto_resume=True)` 自动通过审批回调完成整批询问并恢复；CLI 交互终端一次性展示整批工具；
- 审计事件：`permission_allowed / permission_request / permission_approval / permission_denied / approval_resume`。

---

## 1. 判定流程

```
LLM 返回 tool_calls（可能多个）
   │
   ▼  call_tools 节点：逐个工具 evaluate()
   ├─ allow  → 直接执行
   ├─ deny   → 不执行，构造 permission_denied 的 ToolMessage 交还模型
   └─ ask    → 收集为 approval_requests
                 │
                 ▼ 非空时一次性 interrupt({"type": "tool_approval", "requests": [...]})
                 图状态写入 checkpointer，调用返回 __interrupt__
                 │
                 ▼ 审批通道（CLI 终端 / approve_batch 回调 / 旧单工具回调）
                 Command(resume={tool_call_id: "allow" | "allow_always" | "deny"})
                 │
                 ▼ 恢复节点：仅执行获批工具；被拒工具按 LLM 原始顺序生成 permission_denied
```

补充规则：

- `allow_always`（终端输入 `a`）会把工具名写入会话允许表，之后同进程内不再询问；`reset_session()` 或重启后失效。
- 权限拒绝/审批拒绝**不会中断 ReAct 闭环**，模型会收到拒绝原因并继续推理或给出替代回答。
- 内部披露工具 `load_skill` / `recall_memory` 不经过权限判定（节点内直接放行）。
- 未注册的工具名不做了权限判定，交由 ToolNode 产出可读错误。

## 2. 内置模式

| 模式 | allow | ask | deny | 说明 |
| --- | --- | --- | --- | --- |
| `default` | 只读工具 | `*` | 无 | 只读自动放行，其余需审批（推荐） |
| `accept_edits` | 只读工具 + `Write` / `Edit` / `NotebookEdit` | `*` | 无 | 接受编辑：文件编辑自动放行，`Bash` / 联网 / MCP 仍需审批（编码推荐） |
| `auto` | `*` | 无 | 无 | 全部自动放行，仅受自定义 `deny` 约束 |
| `plan` | 只读工具 | 无 | `*` | 只读规划模式，写操作直接拒绝（不弹窗） |
| `ask` | 无 | `*` | 无 | 所有工具调用都要确认 |
| `deny` | 无 | 无 | `*` | 拒绝一切工具调用 |

只读工具（`_READ_ONLY_TOOLS`）：`knowledge_search`、`crag_reflect`、`query_order`、`load_skill`、`recall_memory`，Agent 自省工具 `agent_docs`、`list_tools`、`list_skills`、`agent_status`，以及 Claude 风格内置工具中的只读项 `Read`、`Glob`、`Grep`、`BashOutput`、`KillShell`、`TaskCreate`、`TaskGet`、`TaskList`、`TaskUpdate`、`TodoWrite`、`AskUserQuestion`、`EnterPlanMode`、`ExitPlanMode`、`ToolSearch`、`LSP`、`CronList`、`Monitor`（均不修改任何状态，永不触发审批；`ExitPlanMode` 的批准动作经 `ask_user` 通道；详见 [08 · 扩展 Skills / Tools](08-harness-and-extensions.md)、[10 · 内置工具](10-builtin-tools.md) 与 [12 · 扩展内置工具与编排能力](12-advanced-tools.md)）。
非只读（`_WRITE_TOOLS` 语义上的写操作）：`knowledge_ingest`、`create_ticket`，内置工具中的 `Write`、`Edit`、`NotebookEdit`、`Bash`、`WebFetch`、`WebSearch`、`Agent`、`EnterWorktree`、`ExitWorktree`、`CronCreate`、`CronDelete`、`Workflow`、`Artifact`，所有 MCP 远端工具与自定义工具。
其中 `Workflow` 内部的工具步骤会逐个再做一次权限校验（被拒绝的步骤返回 `permission_denied`），`Agent` 的子代理在 `explore` / `plan` 类型下使用独立的只读权限（`plan` 模式）。

## 3. 规则优先级

在模式之上叠加自定义 `allow / ask / deny` 规则组，支持 `*`、`create_*`、`*_ticket` 等通配：

- 具体度优先：精确工具名（`1000+长度`）> 带字面量的通配 > 纯 `*`；
- 具体度相同：`deny > ask > allow`；
- 自定义规则与模式规则具体度、类别都相同时，后加入的自定义规则生效；
- 无任何规则命中时默认 `ask`。

例：`default` 模式下配置 `allow: [create_ticket]` 可放行单个写工具；`auto` 模式下配置 `deny: [create_ticket]` 可精确禁用单个工具。

## 4. 配置与启用方式

### 4.1 conf.yaml

```yaml
AGENTIC:
  permissions:
    enabled: true
    mode: default
    allow: []       # 允许直接执行的工具组
    ask: []         # 需要用户审批的工具组
    deny: []        # 拒绝执行的工具组
    # 也支持自定义模式:
    # modes:
    #   custom: {description: "自定义", allow: [knowledge_search], ask: [create_*], deny: [knowledge_ingest]}
```

> 未配置 `AGENTIC.permissions` 且未设置环境变量、也没有注入审批回调时，`enabled=False`，权限校验整体关闭（`evaluate` 返回 `allow / permissions_disabled`），不会触发审批。

### 4.2 环境变量

| 变量 | 作用 |
| --- | --- |
| `KAT_AGENTIC_PERMISSION_MODE` | 指定模式（`default/accept_edits/auto/plan/ask/deny` 或自定义模式名） |
| `KAT_AGENTIC_PERMISSIONS_ALLOW` | 覆盖/追加 allow 规则（逗号分隔） |
| `KAT_AGENTIC_PERMISSIONS_ASK` | 覆盖/追加 ask 规则 |
| `KAT_AGENTIC_PERMISSIONS_DENY` | 覆盖/追加 deny 规则 |

设置任一权限环境变量即视为启用权限校验。

### 4.3 启动参数

```bash
.venv/bin/python -m src.agentic.cli repl --permission-mode default
```

`--permission-mode` 调用 `PermissionConfig.set_mode()`，会同时把 `enabled` 置为 `True`。

### 4.4 交互终端热切换

```
>>> /permissions                     # 查看当前模式、模式清单、自定义规则与审批通道状态
>>> /permissions mode auto           # 切换模式
>>> /permissions mode ask            # 最适合验证审批流程：所有工具都询问
>>> /permissions deny create_ticket  # 追加拒绝规则
>>> /permissions ask create_*        # 追加询问规则
>>> /permissions allow query_order   # 追加放行规则
>>> /permissions remove deny create_ticket
>>> /permissions test create_ticket  # 查看某工具当前判定（allow/ask/deny）
>>> /permissions reset               # 清空自定义规则与会话允许/拒绝记忆
```

## 5. 什么情况下会触发审批

| 入口 | 权限是否启用 | 有审批通道？ | `ask` 工具的实际行为 |
| --- | --- | --- | --- |
| 交互终端（`repl` 或无子命令启动） | **始终强制 `enabled=True`** | 是（`_ApprovalBridge` 绑定终端输入） | 触发 `interrupt` 并弹出审批提示，从检查点恢复 |
| 单轮 `chat "问题"`（本地 `conf.yaml` 无 `permissions` 节） | 否 | 否 | 不触发审批，直接放行（`permissions_disabled`） |
| 单轮 `chat --permission-mode ask/default` | 是（参数 enabled） | 否 | 触发 `interrupt`，但 `auto_resume` 找不到审批通道 → 整批以「当前无交互审批通道」拒绝，模型收到 `permission_denied` |
| 直接调用 `AgenticPipeline(cfg)` | 取决于 conf/环境变量 | 否（除非 `set_approval_handler`） | 同上：无通道时 ask 全部拒绝 |
| `AgentRuntime.run(..., auto_resume=False)` | 取决于传入的 `PermissionManager`/`PermissionConfig` | 由调用方审批 | 立刻返回 `RunResult(pending_approval=..., thread_id=..., checkpoint_id=...)`，由外部 `resume()` |

**默认 `default` 模式下**，在当前示例技能（`order-support` 声明 `query_order, create_ticket`，`knowledge-qa` 声明 `knowledge_search, crag_reflect`）里，最容易验证的是：

- `query_order`、`knowledge_search`、`crag_reflect`：自动放行，不打断；
- `create_ticket`：`ask` → 触发审批（交互终端下弹出 `[工具审批]`）；
- 开启 MCP 后的远端工具（按远端原名匹配）、另行绑定的 `knowledge_ingest`、自定义工具：`ask`。

## 6. 终端交互示例

### 单工具审批

```
[工具审批] 工具 create_ticket 需要确认（mode=default）
  参数: {"question": "订单一直未发货，帮我转人工", "user_id": "default"}
  允许本次 [y] / 本会话始终允许 [a] / 拒绝 [n]:
```

### 多工具统一审批（同一步多个工具需审批时合并为一次）

```
[工具审批] 共 2 个工具需要确认（mode=ask）
  1. knowledge_search  参数: {"query": "退货政策", "top_k": 5}
  2. query_order  参数: {"order_id": "A1001"}
  统一授权? 全部允许本次 [y] / 全部本会话始终允许 [a] / 全部拒绝 [n] / 逐个确认 [s]:
```

- `y`：全部本次允许；`a`：全部本会话始终允许；`n`：全部拒绝；`s`：逐个工具按单工具提示确认；
- 输入 `EOF`/`Ctrl+C`：整批拒绝并提示。

## 7. 事件、日志与排查

审批过程会发出以下结构化事件（写入 `~/.kat/logs/<session_id>/agentic_events.jsonl` 与 LangSmith 本地追踪）：

| 事件 | 时机 | 关键字段 |
| --- | --- | --- |
| `permission_allowed` | `allow` 放行 | `tool`, `mode`, `decision`, `arguments`, `step` |
| `permission_request` | `ask` 工具**首次**触发中断时（恢复重跑节点时不重复） | `tools`, `count`, `requests`, `mode`, `step` |
| `permission_approval` | 审批结果确定（逐个工具） | `tool`, `tool_call_id`, `decision`, `approved`, `reason` |
| `permission_denied` | 策略 `deny`（或旧 `check()` 无通道拒绝） | `tool`, `mode`, `arguments` |
| `approval_resume` | 拿到审批结果并 `Command(resume=...)` 恢复前 | `approvals`, `thread_id`, `step` |

排查命令：

```bash
.venv/bin/python -m src.agentic.cli logs --name permission_request --limit 20
.venv/bin/python -m src.agentic.cli logs --name approval_resume
# agent_io.jsonl 中 agent_output 记录包含 awaiting_approval / pending_approval / thread_id / checkpoint_id
```

执行顺序应为：`permission_request` →（终端输入）→ `permission_approval` → `approval_resume` → `tool_batch_start`。若 `auto_resume=False`，`run_end` 与 `agent_output` 中会带 `awaiting_approval=True`、`pending_approval`、`thread_id`、`checkpoint_id`。

## 8. 程序化使用

### 8.1 复用规则判定 / 统一审批

```python
from src.agentic.permissions import PermissionConfig, PermissionManager

pm = PermissionManager(PermissionConfig(enabled=True, mode="default"))
decision, reason = pm.evaluate("create_ticket", {"question": "..."})   # ('ask', '工具 create_ticket 需要审批（mode=default）')

# 自定义批量审批回调：优先于单工具回调被调用
def approve_batch(requests, mode):
    # requests: [{"tool_call_id", "name", "arguments", "reason"}, ...]
    return {r["tool_call_id"]: "allow" for r in requests}   # 或 "allow_always" / "deny"

pm.set_approval_handler(approve_batch)       # 设置后 enabled 自动为 True
results = pm.request_approvals([{"tool_call_id": "c1", "name": "create_ticket", "arguments": {}}])
print(results)   # {'c1': ApprovalResult(decision='allow', reason='')}
```

兼容旧式单工具回调 `handler(tool_name, arguments, mode)`：当 handler 没有 `approve_batch` 方法时，`request_approvals` 会逐个调用它。`remember_allow(name)` / `remember_deny(name)` / `reset_session()` 用于管理会话内记忆。

### 8.2 外部审批（关闭自动恢复）

```python
from src.agentic import AgenticConfig, ToolRegistry, AgentRuntime
from src.agentic.harness import InterruptController
from src.agentic.llm import create_chat_model

cfg = AgenticConfig.load()
cfg.permissions.enabled = True
cfg.permissions.mode = "default"
runtime = AgentRuntime(cfg, registry)     # 默认内置 InMemorySaver 检查点

paused = runtime.run("帮我建个工单", tool_names=["create_ticket"], auto_resume=False)
if paused.awaiting_approval:
    req = paused.pending_approval[0]      # {"tool_call_id", "name", "arguments", "reason"}
    # 业务侧审批结果回填
    done = runtime.resume(paused.thread_id, approvals={req["tool_call_id"]: "allow"})
    print(done.answer)
```

`resume(thread_id, approvals=...)` 的取值格式：

- `{"<tool_call_id>": "allow" | "allow_always" | "deny"}`，也允许用工具名作 key；
- value 支持 `"y"/"yes"/"1"/True`、`"a"/"always"`、`"n"/False`、`{"decision": ..., "reason": ...}`、`ApprovalResult`；
- 整体也用单一决定（如 `"allow"`）应用到整批，或 `{"decisions": {...}}`；
- 通过 `resume=` 可直接传原始 `Command(resume=...)` 值（优先于 `approvals`）。

### 8.3 时光旅行与审批检查点

```python
# 查看检查点历史（含是否停在审批 interrupt）
for cp in runtime.history(paused.thread_id):
    print(cp["checkpoint_id"], cp["step"], cp["next"], cp["awaiting_approval"], cp["pending_approval"])

# 从停着审批的检查点现场恢复
runtime.time_travel(paused.thread_id, checkpoint_id="<cp_id>", resume={"c1": "allow"})

# 以历史检查点为基线改输入分叉重跑（新线程，原线程不变）
fork = runtime.time_travel(paused.thread_id, checkpoint_id="<cp_id>",
                           update={"messages": [{"role": "user", "content": "换个问题"}]})
```

> 约束：`resume()` / `time_travel()` 需要同一 `AgentRuntime` 实例仍持有已编译图（最多保留最近 64 个 thread 会话）；`history()` 也可用同一 checkpointer 在其他实例只读查询。进程重启后默认 `InMemorySaver` 状态消失，生产可注入持久化 checkpointer。

### 8.4 自定义审批回调（CLI 之外的接入）

实现 `approval_handler(tool_name, arguments, mode) -> bool | str | ApprovalResult | None`，或额外实现 `approve_batch(requests, mode) -> dict[key, decision]` 以一次性处理整批工具。返回值 `"allow_always"` 或 `ApprovalResult("allow_always")` 会写入会话允许表。

## 9. 验证与测试

已有确定性用例（假 LLM 直接构造 tool_calls，不依赖真实模型）：

```bash
KAT_AGENTIC_LLM_FALLBACK_MODEL='{}' KAT_AGENTIC_BASE_URL="" KAT_AGENTIC_API_KEY="" KAT_AGENTIC_MODEL="" \
.venv/bin/python -m pytest -o addopts="" tests/test_command_graph_and_interrupt.py -q
```

`tests/test_command_graph_and_interrupt.py` 覆盖：

- `Command` 路由（无 conditional edges）；
- 单工具 `ask` → `interrupt` → 审批通过后从检查点恢复；
- 拒绝路径、`allow_always` 会话内持久；
- 多工具合并为**一次** interrupt、逐工具审批结果与 `ToolMessage` 顺序；
- `approve_batch` 统一审批只询问一次；
- 恢复重跑节点不重复发出 `permission_request`；
- `history` / 检查点重放 / 分叉 / 中断检查点恢复；
- CLI `_ApprovalBridge.approve_batch` 的“一次统一提示”与“逐个确认”。

手工验证（交互终端）：

```bash
.venv/bin/python -m src.agentic.cli repl
>>> /permissions test create_ticket      # 应输出 -> ask (mode=default)
>>> /permissions mode ask                # 所有工具都审批
>>> 公司年假怎么申请？                     # 触发 knowledge_search 审批
# 或默认模式直接触发写工具：
>>> /permissions mode default
>>> 我的订单一直没发货，帮我建个工单转人工  # 触发 create_ticket 审批
```

## 10. 常见误区

- **`chat` 单轮不会弹窗**：`cmd_chat` 不安装终端审批回调。加 `--permission-mode ask` 只会走到「无审批通道 → 整批拒绝」路径，这是预期行为，不是审批失效；要体验终端审批请用 `repl`/交互终端或 `auto_resume=False` 的 API。
- **`conf.yaml` 默认未开启权限**：本地 `conf.yaml` 若没有 `AGENTIC.permissions` 节，程序化调用中 `enabled=False`，所有工具直接放行；交互终端会强制开启。
- **`allow_always` 是按工具名生效的会话级记忆**，不是永久配置；重启或 `/permissions reset` 后需要重新审批。
- **审批只作用于工具执行前**：它不改变知识检索的部门/文档 ACL 过滤（那是 `knowledge/offline.py` 与 `hybrid` 检索的独立权限校验）。
- **MCP 工具**：直接以远端工具名参与规则匹配（如 `ask: [echo]`），详见 [09 · MCP](09-mcp.md)。
