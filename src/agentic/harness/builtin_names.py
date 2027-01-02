# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Claude 风格内置工具名称清单（被内置工具、权限层、Runtime 共用）。"""

from __future__ import annotations

# 基础内置工具（文件 / 命令 / 联网 / 任务清单 / 提问）
BASE_TOOL_NAMES: tuple[str, ...] = (
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "Bash",
    "BashOutput",
    "KillShell",
    "WebFetch",
    "WebSearch",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskUpdate",
    "TodoWrite",
    "AskUserQuestion",
)

# 编排 / 规划 / 开发体验扩展工具（子代理、规划模式、工具检索、Notebook、LSP、
# Git Worktree、定时任务、监控、工作流、Artifact）
ADVANCED_TOOL_NAMES: tuple[str, ...] = (
    "Agent",
    "EnterPlanMode",
    "ExitPlanMode",
    "ToolSearch",
    "NotebookEdit",
    "LSP",
    "EnterWorktree",
    "ExitWorktree",
    "CronCreate",
    "CronDelete",
    "CronList",
    "Monitor",
    "Workflow",
    "Artifact",
)

BUILTIN_TOOL_NAMES: tuple[str, ...] = BASE_TOOL_NAMES + ADVANCED_TOOL_NAMES

# 只读/无文件副作用的工具：权限层默认自动放行（对齐 Claude Code 权限表）
BUILTIN_READ_ONLY_TOOLS: tuple[str, ...] = (
    "Read",
    "Glob",
    "Grep",
    "BashOutput",
    "KillShell",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskUpdate",
    "TodoWrite",
    "AskUserQuestion",
    "EnterPlanMode",
    "ExitPlanMode",
    "ToolSearch",
    "LSP",
    "CronList",
    "Monitor",
)
