# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""兼容导入路径：权限模型实现位于 ``src/agentic/permissions.py``。"""

from ..permissions import (
    BUILTIN_MODES,
    ApprovalChoice,
    ApprovalHandler,
    ApprovalResult,
    PermissionConfig,
    PermissionDecision,
    PermissionManager,
    PermissionMode,
    RuleKind,
)

__all__ = [
    "BUILTIN_MODES", "ApprovalChoice", "ApprovalHandler", "ApprovalResult",
    "PermissionConfig", "PermissionDecision", "PermissionManager",
    "PermissionMode", "RuleKind",
]
