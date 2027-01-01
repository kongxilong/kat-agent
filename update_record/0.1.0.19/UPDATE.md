# 版本 0.1.0.19 更新记录

- **日期**：2027-01-01
- **需求**：
  1. Agent Harness 的 LangGraph 编排由写死的 conditional edges 改为 `Command` 声明式路由，并支持时光旅行；
  2. 工具执行前的权限审批改用 LangGraph `interrupt()`，审批通过后从检查点现场恢复；
  3. 同批多个工具需要审批时，统一发起一次审批授权。

## 1. Command 路由（替换 conditional edges）

`src/agentic/harness/runtime.py`：

- `call_model` 节点返回 `Command(goto=..., update=...)`：有 `tool_calls` 且未中断 → `call_tools`；否则/中断 → `END`；
- `call_tools` 返回 `Command(goto="call_model" | "wrap_up", update=...)`（达到步数预算时转 `wrap_up`）；
- `wrap_up` 返回 `Command(goto=END, update=...)`；
- 删除 `should_continue` / `after_tools` 两个条件函数与 `graph.add_conditional_edges`，改用 `add_node(..., destinations=(...))` 声明路由目标；
- 无工具时图结构退化为 `START -> call_model -> END`。

## 2. 权限审批改用 LangGraph interrupt

- `src/agentic/permissions.py`：
  - 新增 `PermissionManager.evaluate(tool, args)` 纯判定（`allow / ask / deny`，不触发交互）；
  - 新增 `request_approvals(requests)`：对一批待审批工具统一发起审批，优先调用 `approval_handler.approve_batch(requests, mode)`，否则回退为旧单工具回调逐个询问，无审批通道则全部拒绝并附原因；
  - 新增 `remember_allow` / `remember_deny`；`allow_always` 写入会话允许表；
  - 导出 `parse_approval` 与归一化辅助，供 Harness 解析 `Command(resume=...)` 的决定值。
- `src/agentic/harness/runtime.py`：
  - `AgentRuntime` 默认使用 `InMemorySaver` 检查点（也可传入持久化 checkpointer）；
  - `call_tools` 节点内先做执行前权限判定：`allow` 的直接执行、`deny` 的返回 `permission_denied` ToolMessage、`ask` 的合并为**一次** `interrupt({"type": "tool_approval", "requests": [...], "mode": ...})`，图状态落检查点后暂停；
  - 恢复值支持 `{tool_call_id 或工具名: "allow"/"allow_always"/"deny"/bool}`、单一决定、`{"decisions": {...}}` 与字典形式 `{decision, reason}`；恢复后仅执行获批工具，被拒工具按 LLM 原始 `tool_calls` 顺序构造 `permission_denied` 结果；
  - `permission_request` 只在首次中断发出（恢复重跑节点不重复）；新增 `approval_resume` 事件；
  - Tool 适配器不再在工具函数内做权限检查，统一前移到节点层，避免并行审批与重复询问。

## 3. 统一批量审批

- `src/agentic/harness/runtime.py`：`run(..., auto_resume=True)` 默认在 `run` 内发现审批中断后，调用 `PermissionManager.request_approvals(pending_approval)` **一次性**询问整批工具，再用 `Command(resume=approvals)` 从检查点恢复；`auto_resume=False` 时立即返回 `RunResult(pending_approval=[...], thread_id=..., checkpoint_id=...)`，由外部审批后 `resume()`；
- `src/agentic/cli.py`：`_ApprovalBridge` 新增 `approve_batch(requests, mode)`：多个工具合并显示并一次提示（`y` 全部允许 / `a` 全部本会话始终允许 / `n` 全部拒绝 / `s` 逐个确认）；单工具仍走原单工具提示。

## 4. 时光旅行

`AgentRuntime` 新增 API：

- `history(thread_id, limit=None)`：列出检查点历史（`checkpoint_id` / `step` / `next` / `answer` / `pending_approval` / `awaiting_approval` 等），无序会话时也可用同一 checkpointer 只读查询；
- `resume(thread_id, approvals=..., resume=..., auto_resume=False)`：从 interrupt 检查点恢复（支持审批通过后的现场恢复）；
- `time_travel(thread_id, checkpoint_id=None, *, update=None, resume=None, new_thread_id=None)`：
  - 不传 `update`：从历史检查点重放后续节点，或带 `resume` 恢复该检查点上的审批中断；
  - 传 `update`：以该检查点状态为基线合并（`messages` 走 `add_messages`）后在新分支线程 `thread_id:fork:<suffix>` 重跑，原线程历史不变。
- `RunResult` 新增 `pending_approval` / `awaiting_approval` / `thread_id` / `checkpoint_id`；`agent_output` IO 与 `run_end` 事件同步记录 `awaiting_approval` / `thread_id` / `checkpoint_id`；
- `stats()` 增加 `graph_routing: "Command"`、`time_travel: True`、`checkpoint_sessions`。

## 测试与文档

- 新增 `tests/test_command_graph_and_interrupt.py`（11 个用例）：Command 路由无 conditional edges、interrupt 暂停与审批后检查点恢复、拒绝路径、`allow_always` 会话持久、多工具单次 interrupt 与逐工具决定顺序、统一 `approve_batch` 只询问一次、`permission_request` 恢复后不重复、`history` / 重放 / 分叉 / 中断检查点恢复、错误提示；另含 CLI `_ApprovalBridge.approve_batch` 一次提示与逐个确认测试。
- 更新 `docs/agentic/01-architecture.md`、`08-harness-and-extensions.md`、`README.md`、`README_EN.md` 与版本索引。

## 验证

- 离线全量测试：162 passed，2 个既有失败（`test_interrupt_after_llm_round`、`test_model_options_and_cli_model_stat`，改动前已存在）。
- 新增测试文件单独运行：11 passed。
