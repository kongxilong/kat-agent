---
name: order-support
description: 查询订单状态与物流信息，无法解决时创建人工客服工单。
keywords: [订单, 物流, 发货, 快递, 工单]
tools: [query_order, create_ticket]
---

# 订单支持技能

1. 用户提供订单号时调用 `query_order` 查询状态与预计送达时间。
2. 若订单不存在或问题超出自动处理范围，调用 `create_ticket` 生成人工工单并告知工单号。
