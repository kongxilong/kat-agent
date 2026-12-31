# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat Agentic RAG 智能客服平台（通用 Agent Harness + 知识/记忆/路由能力）。"""

from .config import AgenticConfig, LLMConfig
from .harness import AgentRuntime, Skill, ToolRegistry, load_skills
from .io_log import IO_FILE_NAME, load_io_records, record_io
from .knowledge import (
    CRAGReflector, HybridRetriever, KnowledgeIngestor, register_knowledge_tools,
)
from .memory import MemoryManager
from .mcp import (
    BaseMCPClient, HttpMCPClient, InMemoryMCPClient, MCPClientError, MCPConfig,
    MCPManager, MCPServer, MCPServerConfig, MCPToolError, StdioMCPClient,
    build_demo_server,
)
from .models import ModelOption, active_model_name, load_model_options
from .observability import AgentEvent, EventLogger, EventReporter, configure_logging
from .permissions import (
    BUILTIN_MODES, ApprovalResult, PermissionConfig, PermissionManager, PermissionMode,
)
from .pipeline import AgenticPipeline, PipelineResponse
from .retrieval import (
    CrossEncoderReranker, HeuristicReranker, HybridStore, LocalEmbedder,
    chunk_text, create_reranker, tokenize_for_fts,
)
from .router import IntentRouter, QueryRewriter, SemanticCache
from .sessions import SessionInfo, discover_sessions, find_session
from .tracing import (
    LangSmithConfig, LangSmithTraceCallback, LocalTraceStore, build_callbacks,
)
from .storage import TABLE_DOCS, LocalStore
from .usage import load_session_usage, record_llm_usage, summarize_usage

__all__ = [
    "AgenticConfig", "LLMConfig", "AgentRuntime", "Skill", "ToolRegistry", "load_skills",
    "KnowledgeIngestor", "HybridRetriever", "CRAGReflector", "register_knowledge_tools",
    "MemoryManager", "AgenticPipeline", "PipelineResponse",
    "IntentRouter", "QueryRewriter", "SemanticCache",
    "LocalStore", "TABLE_DOCS",
    "HybridStore", "LocalEmbedder", "chunk_text", "tokenize_for_fts",
    "CrossEncoderReranker", "HeuristicReranker", "create_reranker",
    "AgentEvent", "EventLogger", "EventReporter", "configure_logging",
    "SessionInfo", "discover_sessions", "find_session",
    "ModelOption", "active_model_name", "load_model_options",
    "record_llm_usage", "load_session_usage", "summarize_usage",
    "IO_FILE_NAME", "load_io_records", "record_io",
    "BUILTIN_MODES", "ApprovalResult", "PermissionConfig", "PermissionManager", "PermissionMode",
    "LangSmithConfig", "LangSmithTraceCallback", "LocalTraceStore", "build_callbacks",
    "MCPConfig", "MCPServerConfig", "MCPServer", "MCPManager",
    "BaseMCPClient", "StdioMCPClient", "HttpMCPClient", "InMemoryMCPClient",
    "MCPClientError", "MCPToolError", "build_demo_server",
]
