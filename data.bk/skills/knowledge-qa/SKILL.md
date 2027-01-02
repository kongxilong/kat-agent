---
name: knowledge-qa
description: 基于内部知识库回答员工政策、制度与流程类问题，必要时用 CRAG 自反思再检索。
keywords: [年假, 报销, 政策, 制度, 流程, 规定, 怎么申请, 多少天]
tools: [knowledge_search, crag_reflect]
---

# 内部知识答疑技能

1. 优先调用 `knowledge_search` 检索知识库，依据返回的 doc_id 与片段作答。
2. 若证据不足或问题含糊，调用 `crag_reflect` 做相关性评估与改写再检索。
3. 回答需注明依据（如「根据《员工年假申请规定》」），不得编造制度细节。
4. 若知识库无相关信息，明确说明无法确认，并建议转人工客服。
