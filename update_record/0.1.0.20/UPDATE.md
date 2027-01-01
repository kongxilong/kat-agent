# 版本 0.1.0.20 更新记录

- **日期**：2027-01-01
- **需求**：补齐权限审批使用文档（此前 `docs/agentic/06-permissions.md` 停留在 0.1.0.19 改造前）。

## 文档更新

- 重写 `docs/agentic/06-permissions.md`，覆盖：
  - 判定流程（`allow / deny / ask` → 批量 `interrupt()` → `Command(resume=...)` 恢复）；
  - 内置模式、规则优先级与当前只读工具清单；
  - `conf.yaml` / 环境变量 / `--permission-mode` / `/permissions` 配置方式；
  - 各入口的触发条件矩阵（交互终端、单轮 `chat`、程序化调用、`auto_resume=False`）与当前默认配置下可触发的工具；
  - 单工具与多工具统一审批的终端提示、`resume` 值格式、`allow_always` 会话记忆；
  - `history / resume / time_travel` 与审批检查点恢复；
  - 事件、日志字段与排查命令；
  - 程序化 API（`evaluate / request_approvals / approve_batch`）与手工验证/测试命令；
  - 常见误区。
- `docs/agentic.md` 系列文档索引同步更新 06 的描述；`docs/agentic/03-cli-reference.md` 增加权限审批入口示例。
