# 06 · 工具执行前权限校验与审批

> 系列文档：[返回使用主文档](../agentic_rag.md)

对齐 Claude Code 的权限模型：工具真正执行前由 `PermissionManager.check` 统一校验；判定为 `ask` 时，交互终端会暂停 Spinner 并提示：

```
[工具审批] 工具 create_ticket 需要确认（mode=default）
  参数: {"question": "...", "user_id": "default"}
  允许本次 [y] / 本会话始终允许 [a] / 拒绝 [n]:
```

用户选择后 harness 在**当前 LangGraph 闭环内继续执行**（批准则执行工具，拒绝则把 `permission_denied` 作为工具结果反馈给 LLM 继续推理），不会从头重跑。非交互场景没有审批通道时，`ask` 一律按拒绝处理。

## 内置模式

| 模式 | allow | ask | deny |
| --- | --- | --- | --- |
| `default` | 只读工具（检索/自反思/订单查询） | 其余工具 | 无 |
| `auto` | `*` | 无 | 无 |
| `plan` | 只读工具 | 无 | `*` |
| `ask` | 无 | `*` | 无 |
| `deny` | 无 | 无 | `*` |

## allow / ask / deny 规则组

在模式之上支持 `allow / ask / deny` 自定义工具组（支持 `*`、`create_*` 等通配符；具体度优先，同级 `deny > ask > allow`），可在 `conf.yaml` 的 `AGENTIC.permissions` 配置：

```yaml
AGENTIC:
  permissions:
    enabled: true
    mode: default
    allow: []       # 允许直接执行的工具组
    ask: []         # 需要用户审批的工具组
    deny: []        # 拒绝执行的工具组
    # 自定义模式:
    # modes:
    #   custom: {description: "自定义", allow: [knowledge_search], ask: [create_*], deny: [knowledge_ingest]}
```

终端内用 `/permissions` 热切换：

```
>>> /permissions                     # 查看当前模式、所有模式的工具清单与自定义规则
>>> /permissions mode auto           # 切换模式
>>> /permissions deny create_ticket  # 追加拒绝规则
>>> /permissions ask create_*        # 追加询问规则
>>> /permissions allow query_order   # 追加放行规则
>>> /permissions remove deny create_ticket
>>> /permissions test create_ticket  # 查看某工具当前判定
>>> /permissions reset               # 清空自定义规则与会话内始终允许记录
```

启动参数 `--permission-mode auto` 或环境变量 `KAT_AGENTIC_PERMISSION_MODE` 也可指定模式；事件流中新增 `permission_allowed / permission_request / permission_approval / permission_denied` 便于审计。
