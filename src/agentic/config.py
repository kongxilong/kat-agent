# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat Agentic RAG 配置：集中管理 LLM、存储、检索与运行时参数。

配置优先级：环境变量 > ``~/.kat/conf.yaml`` 的 AGENTIC 段 > 默认值。
配置根目录默认为 ``~/.kat``（可用 ``KAT_HOME`` 覆盖）；db / skills / logs 等
相对路径均相对该目录解析，历史 ``data/...`` 路径自动映射到 ``~/.kat``。
真实 LLM 只需在 conf.yaml 填好 AGENTIC.LLM 或在环境变量提供
KAT_AGENTIC_BASE_URL / KAT_AGENTIC_API_KEY / KAT_AGENTIC_MODEL；
未配置时自动降级为离线 MockLLM，保证链路可脱离密钥跑通。

LLM 容错与上下文窗口：
  AGENTIC.LLM.max_retries / retry_backoff 控制主备模型循环重试；
  AGENTIC.LLM.fallback_model 为单个备用模型（字符串模型名或含 base_url/api_key/model 的字典），
  AGENTIC.FALLBACK_LLM 为其顶层别名；
  AGENTIC.LLM.FALLBACK_LLMS 为备用模型列表（每项可带 base_url/api_key/model）；
  AGENTIC.token_window 为默认 token 窗口，model_token_windows 可按模型覆盖；
  AGENTIC.context_* 控制 tool 输出预览、历史截断与历史摘要；
  AGENTIC.tool_parallel / tool_timeout 控制并发工具调用与超时；
  AGENTIC.log_* 控制运行日志（文本 + JSONL 事件流，log_per_session 分会话文件夹），
  AGENTIC.db_query_log_* 控制 SQLite 查询日志（agent_db.jsonl，查询前参数 + 查询后结果），
  spinner 控制终端动画；stream 控制 LLM token 级流式输出（KAT_AGENTIC_STREAM / --no-stream）；
  AGENTIC.permissions 控制工具执行前权限模式与 allow/ask/deny 规则组
  （KAT_AGENTIC_PERMISSION_MODE 等环境变量可覆盖）；
  AGENTIC.langsmith 控制本地优先的 LangSmith 兼容 Run 追踪与查看
  （KAT_AGENTIC_LANGSMITH_* 环境变量可覆盖，默认不上传云端）；
  AGENTIC.mcp 配置 MCP（Model Context Protocol）Server（stdio/http），
  启动时连接并拉取工具，以远端原名注册进 ToolRegistry 供模型调用
  （KAT_AGENTIC_MCP_ENABLED / KAT_AGENTIC_MCP_SERVERS 环境变量可覆盖）；
  AGENTIC.kat_md_enabled / kat_md_path 控制工作目录 KAT.md 的项目指令注入
  （对齐 Claude Code 的 CLAUDE.md，作为 system prompt 之后的第一条 user 消息）；
  AGENTIC.builtin_tools_enabled / workspace 控制 Claude 风格内置工具
  （Read/Write/Edit/Glob/Grep/Bash/BashOutput/KillShell/WebFetch/WebSearch/任务族/AskUserQuestion，
  以及 Agent 子代理、规划模式、ToolSearch、NotebookEdit、LSP、Worktree、Cron、Monitor、Workflow、Artifact）
  是否注册，以及文件/命令工具的工作根目录（默认当前进程目录，KAT_AGENTIC_WORKSPACE 可覆盖）；
  AGENTIC.agent_profile 选择 System Prompt 角色：auto（默认：启用内置工具时用 coding，
  否则 customer_service）/ coding / assistant / customer_service（KAT_AGENTIC_AGENT_PROFILE 可覆盖）；
  AGENTIC.sandbox_mode 控制 Bash 的操作系统级沙箱：off（默认）/ workspace（仅允许写工作目录与临时目录）
  / strict（再禁用网络），macOS 使用 sandbox-exec，Linux 使用 bwrap（KAT_AGENTIC_SANDBOX_MODE 可覆盖）；
  AGENTIC.lsp_servers / lsp_enabled 控制 LSP 语言服务器命令映射（KAT_AGENTIC_LSP_SERVERS 可覆盖）；
  AGENTIC.artifacts_dir 为 Artifact 工具的内容目录（默认 ~/.kat/artifacts）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .mcp.config import MCPConfig
from .paths import ROOT, kat_home, resolve_conf_path, resolve_kat_path
from .permissions import PermissionConfig
from .tracing import LangSmithConfig

__all__ = [
    "ROOT", "AgenticConfig", "LLMConfig", "kat_home",
    "resolve_conf_path", "resolve_kat_path", "_load_yaml",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _env_json(name: str, default: Any) -> Any:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _env_json_or_str(name: str, default: Any) -> Any:
    """环境变量可为 JSON（字典/列表）或裸字符串（如模型名）。"""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


@dataclass
class LLMConfig:
    # 可插拔 LLM：填好 base_url/api_key/model 即启用真实 ChatOpenAI；留空则离线 Mock
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 2000
    timeout: float = 60.0
    max_retries: int = 2
    # 主备模型 fallback：总尝试次数（主模型 + backup 循环）与退避基数
    fallback_retries: int = 3
    retry_backoff: float = 0.5
    # 单个备用模型：字符串模型名（复用主模型 base_url/api_key），或含 model/base_url/api_key 的字典
    fallback_model: str | dict[str, Any] = ""
    fallbacks: list[dict[str, Any]] = field(default_factory=list)
    # 该模型的 token 窗口（0 表示回落到 AgenticConfig.token_window）
    token_window: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)

    @property
    def fallback_model_name(self) -> str:
        """fallback_model 的模型名（未配置时为空字符串）。"""
        if isinstance(self.fallback_model, dict):
            return str(self.fallback_model.get("model") or "").strip()
        return str(self.fallback_model or "").strip()

    def fallback_specs(self) -> list[dict[str, Any]]:
        """返回有序备用模型规格：fallback_model 优先，其次 fallbacks 列表。"""
        specs: list[dict[str, Any]] = []
        if isinstance(self.fallback_model, dict):
            spec = dict(self.fallback_model)
        elif self.fallback_model_name:
            spec = {"model": self.fallback_model_name}
        else:
            spec = {}
        if str(spec.get("model") or "").strip():
            specs.append(spec)
        for item in self.fallbacks or []:
            if isinstance(item, dict) and str(item.get("model") or "").strip():
                specs.append(dict(item))
        return specs

    def with_fallback_model(self, model: str | dict[str, Any]) -> "LLMConfig":
        """返回附加了指定备用模型的新 LLMConfig，不修改原对象。"""
        from dataclasses import replace

        return replace(self, fallback_model=model)

    def candidates(self) -> list["LLMConfig"]:
        """返回主模型 + backup 模型的有序尝试列表（按 base_url/model 去重）。"""
        out = [self]
        seen = {(self.base_url, self.model)}
        for item in self.fallback_specs():
            base = str(item.get("base_url") or self.base_url)
            model = str(item.get("model") or "").strip()
            key = (base, model)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                LLMConfig(
                    base_url=base,
                    api_key=str(item.get("api_key") or self.api_key),
                    model=model,
                    temperature=float(item.get("temperature", self.temperature)),
                    max_tokens=int(item.get("max_tokens", self.max_tokens)),
                    timeout=float(item.get("timeout", self.timeout)),
                    max_retries=int(item.get("max_retries", self.max_retries)),
                    token_window=int(item.get("token_window", 0)),
                )
            )
        return [c for c in out if c.enabled]


VALID_AGENT_PROFILES = ("auto", "coding", "assistant", "customer_service")
VALID_SANDBOX_MODES = ("off", "workspace", "strict")
_PROFILE_PROMPT_NAMES = {
    "coding": "system_coding",
    "assistant": "system_assistant",
    "customer_service": "system_customer_service",
}


def _normalize_agent_profile(value: Any) -> str:
    profile = str(value or "auto").strip().lower() or "auto"
    return profile if profile in VALID_AGENT_PROFILES else "auto"


def _normalize_sandbox_mode(value: Any) -> str:
    mode = str(value or "off").strip().lower() or "off"
    return mode if mode in VALID_SANDBOX_MODES else "off"


@dataclass
class AgenticConfig:
    # 单 SQLite 文件，同时模拟 Redis（KV/TTL/语义缓存）与 MySQL（业务表）
    db_path: str = field(default_factory=lambda: resolve_kat_path(None, "db/agentic.sqlite"))
    skills_dir: str = field(default_factory=lambda: resolve_kat_path(None, "skills"))
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    embed_dim: int = 512

    # 工作目录 KAT.md 项目指令（对齐 Claude Code 的 CLAUDE.md 注入位置）
    kat_md_enabled: bool = True
    kat_md_path: str = ""  # 留空自动读取 <cwd>/KAT.md 与 ~/.kat/KAT.md

    # Claude 风格内置工具（文件/命令/联网/任务族/提问 + 子代理/规划/Worktree/Cron/Monitor/Workflow/Artifact）
    builtin_tools_enabled: bool = True
    workspace: str = ""  # 文件与命令工具的工作根目录；留空使用进程当前工作目录
    # Agent 角色：auto / coding / assistant / customer_service
    agent_profile: str = "auto"
    # Bash 操作系统级沙箱：off / workspace / strict
    sandbox_mode: str = "off"
    # LSP 工具：语言 -> 启动命令列表；留空使用内置默认（pyright / typescript-language-server / gopls / rust-analyzer）
    lsp_enabled: bool = True
    lsp_servers: dict[str, list[str]] = field(default_factory=dict)
    # Artifact 工具内容目录
    artifacts_dir: str = field(default_factory=lambda: resolve_kat_path(None, "artifacts"))

    # Harness
    max_steps: int = 24
    top_k_skills: int = 3  # 兼容保留：渐进式披露后技能目录全量展示，正文由 load_skill 按需加载
    top_k_memories: int = 5
    tool_retry_max: int = 3
    tool_retry_backoff: float = 0.5
    tool_timeout: float = 30.0
    tool_parallel: bool = True

    # Token 窗口与上下文压缩（默认按主流长上下文模型 128k 设置，可按模型覆盖）
    token_window: int = 128000
    model_token_windows: dict[str, int] = field(default_factory=dict)
    context_recent_turns: int = 6
    context_preview_after_turns: int = 4
    context_tool_preview_chars: int = 2000
    context_summary_trigger_turns: int = 5
    context_summary_enabled: bool = True
    context_check_after_llm: bool = True

    # 检索（离线拆分/向量化/存储/召回 + 在线精排）
    chunk_size: int = 400
    chunk_overlap: int = 60
    rrf_k: int = 60
    recall_top_k: int = 20
    small_to_big_expand: int = 1
    rerank_enabled: bool = True
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_weight: float = 0.05
    semantic_cache_threshold: float = 0.92
    cache_ttl_seconds: int = 1800

    # 意图路由 / 记忆
    handoff_keywords: tuple[str, ...] = ("转人工", "人工客服", "投诉", "找人工")
    chitchat_keywords: tuple[str, ...] = ("你好", "在吗", "谢谢", "再见", "hi", "hello")
    memory_retention_days: int = 90
    # 记忆召回相关性阈值：低于该值的记忆不进入 Prompt（语义相似度 + 词面覆盖度混合分）
    memory_min_relevance: float = 0.5
    context_token_budget: int = 6000

    # 运行日志与终端 Spinner
    log_enabled: bool = True
    log_dir: str = field(default_factory=lambda: resolve_kat_path(None, "logs"))
    log_per_session: bool = True
    log_level: str = "INFO"
    log_json: bool = False
    log_console: bool = False
    log_preview_chars: int = 500
    db_query_log_enabled: bool = True
    db_query_log_max_rows: int = 50
    db_query_log_max_chars: int = 2000
    db_query_log_include_ddl: bool = False
    spinner: bool = True
    # LLM token 级流式输出（CLI 逐字打印；关闭后仍等待完整响应）
    stream: bool = True

    # 备用模型顶层别名（与 AGENTIC.LLM.fallback_model 同步）
    fallback_model: str | dict[str, Any] = ""

    llm: LLMConfig = field(default_factory=LLMConfig)
    permissions: PermissionConfig = field(default_factory=PermissionConfig)
    langsmith: LangSmithConfig = field(default_factory=LangSmithConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.fallback_model and not self.llm.fallback_model:
            self.llm.fallback_model = self.fallback_model
        elif not self.fallback_model and self.llm.fallback_model:
            self.fallback_model = self.llm.fallback_model

    def resolved_agent_profile(self) -> str:
        """解析实际使用的 Agent 角色：auto 在启用内置工具时选 coding，否则客服。"""
        profile = _normalize_agent_profile(self.agent_profile)
        if profile == "auto":
            return "coding" if self.builtin_tools_enabled else "customer_service"
        return profile

    def profile_prompt_name(self) -> str:
        """当前角色对应的 System Prompt 模板名。"""
        return _PROFILE_PROMPT_NAMES.get(self.resolved_agent_profile(), "system_assistant")

    def token_window_for(self, model_name: str = "") -> int:
        """按模型名解析 token 窗口：模型级配置 > LLM 级 > 全局默认。"""
        if model_name and model_name in self.model_token_windows:
            return int(self.model_token_windows[model_name])
        if self.llm.token_window:
            return int(self.llm.token_window)
        return int(self.token_window)

    @classmethod
    def load(cls, conf_path: str | Path | None = None) -> "AgenticConfig":
        path = Path(conf_path) if conf_path else resolve_conf_path()
        raw = _load_yaml(path)
        section = raw.get("AGENTIC", {}) or {}
        if not isinstance(section, dict):
            section = {}

        llm_raw = section.get("LLM", {}) or {}
        # 兼容大小写两种键名（用户配置常用 FALLBACK_LLM / FALLBACK_LLMS）
        fallbacks = _env_json(
            "KAT_AGENTIC_LLM_FALLBACKS",
            llm_raw.get("FALLBACK_LLMS", llm_raw.get("fallbacks", [])),
        )
        if not isinstance(fallbacks, list):
            fallbacks = []
        fallback_model = _env_json_or_str(
            "KAT_AGENTIC_LLM_FALLBACK_MODEL",
            llm_raw.get("FALLBACK_LLM")
            or llm_raw.get("fallback_model")
            or section.get("FALLBACK_LLM")
            or section.get("fallback_model")
            or raw.get("FALLBACK_LLM")
            or {},
        )
        fb_base = os.environ.get("KAT_AGENTIC_LLM_FALLBACK_BASE_URL", "")
        fb_key = os.environ.get("KAT_AGENTIC_LLM_FALLBACK_API_KEY", "")
        if isinstance(fallback_model, dict):
            fb_spec = dict(fallback_model)
            if fb_base:
                fb_spec["base_url"] = fb_base
            if fb_key:
                fb_spec["api_key"] = fb_key
            fallback_model = fb_spec
        elif isinstance(fallback_model, str) and fallback_model.strip():
            fb_default_base = llm_raw.get("FALLBACK_BASE_URL", llm_raw.get("fallback_base_url", ""))
            fb_default_key = llm_raw.get("FALLBACK_API_KEY", llm_raw.get("fallback_api_key", ""))
            if fb_base or fb_key or fb_default_base or fb_default_key:
                fallback_model = {
                    "model": fallback_model.strip(),
                    "base_url": fb_base or fb_default_base,
                    "api_key": fb_key or fb_default_key,
                }
        else:
            fallback_model = {}
        llm = LLMConfig(
            base_url=os.environ.get("KAT_AGENTIC_BASE_URL", llm_raw.get("base_url", "")),
            api_key=os.environ.get("KAT_AGENTIC_API_KEY", llm_raw.get("api_key", "")),
            model=os.environ.get("KAT_AGENTIC_MODEL", llm_raw.get("model", "")),
            temperature=_env_float("KAT_AGENTIC_TEMPERATURE", llm_raw.get("temperature", 0.2)),
            max_tokens=_env_int("KAT_AGENTIC_MAX_TOKENS", llm_raw.get("max_tokens", 2000)),
            timeout=_env_float("KAT_AGENTIC_TIMEOUT", llm_raw.get("timeout", 60.0)),
            max_retries=_env_int("KAT_AGENTIC_MAX_RETRIES", llm_raw.get("max_retries", 2)),
            fallback_retries=_env_int(
                "KAT_AGENTIC_LLM_FALLBACK_RETRIES", llm_raw.get("fallback_retries", 3)
            ),
            retry_backoff=_env_float(
                "KAT_AGENTIC_LLM_RETRY_BACKOFF", llm_raw.get("retry_backoff", 0.5)
            ),
            fallback_model=fallback_model,
            fallbacks=fallbacks,
            token_window=_env_int("KAT_AGENTIC_LLM_TOKEN_WINDOW", llm_raw.get("token_window", 0)),
        )

        def g(key: str, default: Any) -> Any:
            return os.environ.get(f"KAT_AGENTIC_{key.upper()}", section.get(key, default))

        def p(key: str, default_subpath: str) -> str:
            """路径字段统一相对 ~/.kat 解析（兼容历史 data/... 配置）。"""
            return resolve_kat_path(g(key, ""), default_subpath)

        model_windows = _env_json(
            "KAT_AGENTIC_MODEL_TOKEN_WINDOWS", section.get("model_token_windows", {})
        )
        if not isinstance(model_windows, dict):
            model_windows = {}

        mcp_raw = section.get("mcp") or {}
        mcp_raw = dict(mcp_raw) if isinstance(mcp_raw, dict) else {}
        env_servers = _env_json("KAT_AGENTIC_MCP_SERVERS", None)
        if env_servers is not None:
            mcp_raw["servers"] = env_servers
        mcp_raw["enabled"] = _env_bool("KAT_AGENTIC_MCP_ENABLED", mcp_raw.get("enabled", True))
        mcp_cfg = MCPConfig.from_dict(mcp_raw)

        return cls(
            db_path=p("db_path", "db/agentic.sqlite"),
            skills_dir=p("skills_dir", "skills"),
            kat_md_enabled=_env_bool("KAT_AGENTIC_KAT_MD_ENABLED", section.get("kat_md_enabled", True)),
            kat_md_path=str(g("kat_md_path", "")),
            builtin_tools_enabled=_env_bool(
                "KAT_AGENTIC_BUILTIN_TOOLS_ENABLED", section.get("builtin_tools_enabled", True)
            ),
            workspace=str(g("workspace", "")),
            agent_profile=_normalize_agent_profile(
                os.environ.get("KAT_AGENTIC_AGENT_PROFILE") or section.get("agent_profile", "auto")
            ),
            sandbox_mode=_normalize_sandbox_mode(
                os.environ.get("KAT_AGENTIC_SANDBOX_MODE") or section.get("sandbox_mode", "off")
            ),
            lsp_enabled=_env_bool("KAT_AGENTIC_LSP_ENABLED", section.get("lsp_enabled", True)),
            lsp_servers={
                str(k): [str(x) for x in v]
                for k, v in (
                    _env_json("KAT_AGENTIC_LSP_SERVERS", section.get("lsp_servers", {})) or {}
                ).items()
                if isinstance(v, (list, tuple)) and v
            },
            artifacts_dir=p("artifacts_dir", "artifacts"),
            embed_model=str(g("embed_model", "BAAI/bge-small-zh-v1.5")),
            embed_dim=_env_int("KAT_AGENTIC_EMBED_DIM", section.get("embed_dim", 512)),
            max_steps=_env_int("KAT_AGENTIC_MAX_STEPS", section.get("max_steps", 24)),
            top_k_skills=_env_int("KAT_AGENTIC_TOP_K_SKILLS", section.get("top_k_skills", 3)),
            top_k_memories=_env_int("KAT_AGENTIC_TOP_K_MEMORIES", section.get("top_k_memories", 5)),
            tool_retry_max=_env_int("KAT_AGENTIC_TOOL_RETRY_MAX", section.get("tool_retry_max", 3)),
            tool_retry_backoff=_env_float("KAT_AGENTIC_TOOL_RETRY_BACKOFF", section.get("tool_retry_backoff", 0.5)),
            tool_timeout=_env_float("KAT_AGENTIC_TOOL_TIMEOUT", section.get("tool_timeout", 30.0)),
            tool_parallel=_env_bool("KAT_AGENTIC_TOOL_PARALLEL", section.get("tool_parallel", True)),
            token_window=_env_int("KAT_AGENTIC_TOKEN_WINDOW", section.get("token_window", 128000)),
            model_token_windows={str(k): int(v) for k, v in model_windows.items()},
            context_recent_turns=_env_int("KAT_AGENTIC_CONTEXT_RECENT_TURNS", section.get("context_recent_turns", 6)),
            context_preview_after_turns=_env_int(
                "KAT_AGENTIC_CONTEXT_PREVIEW_AFTER_TURNS", section.get("context_preview_after_turns", 4)
            ),
            context_tool_preview_chars=_env_int(
                "KAT_AGENTIC_CONTEXT_TOOL_PREVIEW_CHARS", section.get("context_tool_preview_chars", 2000)
            ),
            context_summary_trigger_turns=_env_int(
                "KAT_AGENTIC_CONTEXT_SUMMARY_TRIGGER_TURNS", section.get("context_summary_trigger_turns", 5)
            ),
            context_summary_enabled=_env_bool(
                "KAT_AGENTIC_CONTEXT_SUMMARY_ENABLED", section.get("context_summary_enabled", True)
            ),
            context_check_after_llm=_env_bool(
                "KAT_AGENTIC_CONTEXT_CHECK_AFTER_LLM", section.get("context_check_after_llm", True)
            ),
            chunk_size=_env_int("KAT_AGENTIC_CHUNK_SIZE", section.get("chunk_size", 400)),
            chunk_overlap=_env_int("KAT_AGENTIC_CHUNK_OVERLAP", section.get("chunk_overlap", 60)),
            rrf_k=_env_int("KAT_AGENTIC_RRF_K", section.get("rrf_k", 60)),
            recall_top_k=_env_int("KAT_AGENTIC_RECALL_TOP_K", section.get("recall_top_k", 20)),
            small_to_big_expand=_env_int("KAT_AGENTIC_SMALL_TO_BIG_EXPAND", section.get("small_to_big_expand", 1)),
            rerank_enabled=_env_bool("KAT_AGENTIC_RERANK_ENABLED", section.get("rerank_enabled", True)),
            rerank_model=str(os.environ.get("KAT_AGENTIC_RERANK_MODEL", section.get("rerank_model", "Xenova/ms-marco-MiniLM-L-6-v2"))),
            rerank_weight=_env_float("KAT_AGENTIC_RERANK_WEIGHT", section.get("rerank_weight", 0.05)),
            semantic_cache_threshold=_env_float(
                "KAT_AGENTIC_SEMANTIC_CACHE_THRESHOLD",
                section.get("semantic_cache_threshold", 0.92),
            ),
            cache_ttl_seconds=_env_int("KAT_AGENTIC_CACHE_TTL", section.get("cache_ttl_seconds", 1800)),
            memory_retention_days=_env_int("KAT_AGENTIC_MEMORY_RETENTION_DAYS", section.get("memory_retention_days", 90)),
            memory_min_relevance=_env_float(
                "KAT_AGENTIC_MEMORY_MIN_RELEVANCE", section.get("memory_min_relevance", 0.5)
            ),
            context_token_budget=_env_int("KAT_AGENTIC_CONTEXT_TOKEN_BUDGET", section.get("context_token_budget", 6000)),
            log_enabled=_env_bool("KAT_AGENTIC_LOG_ENABLED", section.get("log_enabled", True)),
            log_dir=p("log_dir", "logs"),
            log_per_session=_env_bool(
                "KAT_AGENTIC_LOG_PER_SESSION", section.get("log_per_session", True)
            ),
            log_level=str(g("log_level", "INFO")),
            log_json=_env_bool("KAT_AGENTIC_LOG_JSON", section.get("log_json", False)),
            log_console=_env_bool("KAT_AGENTIC_LOG_CONSOLE", section.get("log_console", False)),
            log_preview_chars=_env_int("KAT_AGENTIC_LOG_PREVIEW_CHARS", section.get("log_preview_chars", 500)),
            db_query_log_enabled=_env_bool(
                "KAT_AGENTIC_DB_QUERY_LOG_ENABLED", section.get("db_query_log_enabled", True)
            ),
            db_query_log_max_rows=_env_int(
                "KAT_AGENTIC_DB_QUERY_LOG_MAX_ROWS", section.get("db_query_log_max_rows", 50)
            ),
            db_query_log_max_chars=_env_int(
                "KAT_AGENTIC_DB_QUERY_LOG_MAX_CHARS", section.get("db_query_log_max_chars", 2000)
            ),
            db_query_log_include_ddl=_env_bool(
                "KAT_AGENTIC_DB_QUERY_LOG_INCLUDE_DDL", section.get("db_query_log_include_ddl", False)
            ),
            spinner=_env_bool("KAT_AGENTIC_SPINNER", section.get("spinner", True)),
            stream=_env_bool("KAT_AGENTIC_STREAM", section.get("stream", True)),
            fallback_model=fallback_model,
            llm=llm,
            permissions=PermissionConfig.from_dict(section.get("permissions") or {}),
            langsmith=LangSmithConfig.from_dict(section.get("langsmith") or {}),
            mcp=mcp_cfg,
            raw=section,
        )
