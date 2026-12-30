# 版本 0.1.0.5 更新记录

- **日期**：2026-12-30
- **背景**：交互终端执行 `/traces --serve` 后，按 Ctrl+C 无法停止本地 Trace UI，会话卡死。

## 根因分析

`AgentRuntime` 构造时安装的 `InterruptController` 会接管 `SIGINT`，其处理器只置位 `threading.Event`、不抛出 `KeyboardInterrupt`，用于 LangGraph 轮次间优雅停止。该处理器原先仅在 `graph.invoke()` 正常返回时恢复；一旦处于 `/traces --serve` 的 `serve_forever()` 阻塞中，Ctrl+C 只会被置位事件而不会中断 `serve_forever()`，导致无论按多少次 Ctrl+C 都退不出来。

复现方式：先安装 `InterruptController(install_signal=True)`，再调用 `serve_local_ui()`，发送 `SIGINT` 后服务持续阻塞。

## 本次更新内容

### 1. 本地 Trace UI 自管 SIGINT（直接修复）

- `src/agentic/tracing.py`：`serve_local_ui()` 启动期间临时接管 `SIGINT` 并在 `finally` 恢复先前处理器；首次 Ctrl+C 在守护线程调用 `server.shutdown()` 让 `serve_forever()` 干净退出（避免死锁），连续第二次按才抛 `KeyboardInterrupt` 强制中断；退出后打印「本地 Trace UI 已停止（输入 exit 退出会话）」，明确区分「停止 Web UI」与「退出 CLI 会话」。

### 2. 收敛 SIGINT 接管范围（根治）

- `src/agentic/harness/interrupt.py`：新增幂等 `install()`，构造时的安装逻辑复用该方法。
- `src/agentic/harness/runtime.py`：`run()` 每次开始时 `controller.clear()` 并在 `interrupt is None and self._owns_interrupt` 时 `controller.install()`；在 `run()` 最外层 `finally`（与 `reset_reporter` 一并）执行 `controller.restore()`，确保无论正常结束还是异常（如 `_prepare` 失败）都不残留 SIGINT 处理器与中断事件，不污染 REPL 后续命令。

### 3. 回归测试

- `tests/test_tracing.py` 新增 2 用例：
  - `test_serve_local_ui_stops_on_single_ctrl_c_when_sigint_swallowed`：模拟宿主吞掉 SIGINT，验证单次 Ctrl+C 即停止服务并恢复原处理器；
  - `test_runtime_restores_sigint_after_run_and_on_error`：验证 `AgentRuntime.run()` 正常与异常路径均恢复 SIGINT 处理器。

## 变更文件

- 代码：`src/agentic/tracing.py`、`src/agentic/harness/interrupt.py`、`src/agentic/harness/runtime.py`
- 测试：`tests/test_tracing.py`
- 归档：`update_record/0.1.0.5/UPDATE.md`、`update_record/README.md`

## 验证结果

- `pytest tests/test_tracing.py`：**7 passed**（含 2 个新增用例）。
- `compileall` 通过。
- 端到端验证：真实 CLI 子进程输入 `/traces --serve --port 19891`，端口就绪后发送 `SIGINT`，本地 Trace UI 打印停止提示并返回 `>>>`，随后输入 `exit` 以退出码 0 正常结束。
