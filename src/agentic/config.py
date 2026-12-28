# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Kat Agentic RAG 配置：集中管理 LLM、存储、检索与运行时参数。

配置优先级：环境变量 > conf.yaml 的 AGENTIC 段 > 默认值。
真实 LLM 只需在 conf.yaml 填好 AGENTIC.LLM 或在环境变量提供
KAT_AGENTIC_BASE_URL / KAT_AGENTIC_API_KEY / KAT_AGENTIC_MODEL；
未配置时自动降级为离线 MockLLM，保证链路可脱离密钥跑通。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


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

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)


@dataclass
class AgenticConfig:
    # 单 SQLite 文件，同时模拟 Redis（KV/TTL/语义缓存）与 MySQL（业务表）
    db_path: str = "data/agentic.sqlite"
    skills_dir: str = "example/agentic/skills"
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    embed_dim: int = 512

    # Harness
    max_steps: int = 8
    top_k_skills: int = 3
    top_k_memories: int = 5
    tool_retry_max: int = 3
    tool_retry_backoff: float = 0.5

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
    context_token_budget: int = 6000

    llm: LLMConfig = field(default_factory=LLMConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, conf_path: str | Path | None = None) -> "AgenticConfig":
        path = Path(conf_path) if conf_path else ROOT / "conf.yaml"
        raw = _load_yaml(path)
        section = raw.get("AGENTIC", {}) or {}
        if not isinstance(section, dict):
            section = {}

        llm_raw = section.get("LLM", {}) or {}
        llm = LLMConfig(
            base_url=os.environ.get("KAT_AGENTIC_BASE_URL", llm_raw.get("base_url", "")),
            api_key=os.environ.get("KAT_AGENTIC_API_KEY", llm_raw.get("api_key", "")),
            model=os.environ.get("KAT_AGENTIC_MODEL", llm_raw.get("model", "")),
            temperature=_env_float("KAT_AGENTIC_TEMPERATURE", llm_raw.get("temperature", 0.2)),
            max_tokens=_env_int("KAT_AGENTIC_MAX_TOKENS", llm_raw.get("max_tokens", 2000)),
            timeout=_env_float("KAT_AGENTIC_TIMEOUT", llm_raw.get("timeout", 60.0)),
            max_retries=_env_int("KAT_AGENTIC_MAX_RETRIES", llm_raw.get("max_retries", 2)),
        )

        def g(key: str, default: Any) -> Any:
            return os.environ.get(f"KAT_AGENTIC_{key.upper()}", section.get(key, default))

        return cls(
            db_path=str(g("db_path", "data/agentic.sqlite")),
            skills_dir=str(g("skills_dir", "example/agentic/skills")),
            embed_model=str(g("embed_model", "BAAI/bge-small-zh-v1.5")),
            embed_dim=_env_int("KAT_AGENTIC_EMBED_DIM", section.get("embed_dim", 512)),
            max_steps=_env_int("KAT_AGENTIC_MAX_STEPS", section.get("max_steps", 8)),
            top_k_skills=_env_int("KAT_AGENTIC_TOP_K_SKILLS", section.get("top_k_skills", 3)),
            top_k_memories=_env_int("KAT_AGENTIC_TOP_K_MEMORIES", section.get("top_k_memories", 5)),
            tool_retry_max=_env_int("KAT_AGENTIC_TOOL_RETRY_MAX", section.get("tool_retry_max", 3)),
            tool_retry_backoff=_env_float("KAT_AGENTIC_TOOL_RETRY_BACKOFF", section.get("tool_retry_backoff", 0.5)),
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
            context_token_budget=_env_int("KAT_AGENTIC_CONTEXT_TOKEN_BUDGET", section.get("context_token_budget", 6000)),
            llm=llm,
            raw=section,
        )
