# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""当前配置的可选模型清单与会话级模型切换。

模型来源包含 ``conf.yaml`` 顶层的 ``*_MODEL`` 槽位（BASIC_MODEL / EVAL_MODEL 等）、
``AGENTIC.LLM`` 主模型及其 ``fallback_model`` / ``fallbacks``；
未配置真实模型时默认离线 MockChatModel。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AgenticConfig, LLMConfig, _load_yaml
from .paths import resolve_conf_path


@dataclass
class ModelOption:
    slot: str
    model: str
    base_url: str = ""
    api_key_set: bool = False
    token_limit: int = 0
    temperature: float = 0.2
    enabled: bool = False
    role: str = "available"  # active / fallback / available / mock
    source: str = "conf.yaml"
    note: str = ""
    api_key: str = field(default="", repr=False)  # 仅用于运行时切换，绝不回显

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_set": self.api_key_set,
            "token_limit": self.token_limit,
            "temperature": self.temperature,
            "enabled": self.enabled,
            "role": self.role,
            "source": self.source,
            "note": self.note,
        }


def active_model_name(cfg: AgenticConfig) -> str:
    """当前 Agentic 实际生效的模型名（未配置真实 LLM 时为 mock）。"""
    return cfg.llm.model if cfg.llm.enabled else "mock"


def load_model_options(
    cfg: AgenticConfig, conf_path: str | Path | None = None
) -> list[ModelOption]:
    """汇总当前配置中的可选模型，标记当前生效模型与备用模型。"""
    raw = _load_yaml(resolve_conf_path(conf_path))
    options: list[ModelOption] = []
    seen: set[tuple[str, str, str]] = set()

    def add(opt: ModelOption) -> None:
        key = (opt.slot, opt.model, opt.base_url)
        if key in seen:
            return
        seen.add(key)
        options.append(opt)

    for slot, val in raw.items():
        if not slot.endswith("_MODEL") or not isinstance(val, dict):
            continue
        model = str(val.get("model") or "").strip()
        base_url = str(val.get("base_url") or "").strip()
        if not model:
            continue
        add(ModelOption(
            slot=slot, model=model, base_url=base_url,
            api_key_set=bool(str(val.get("api_key") or "").strip()),
            api_key=str(val.get("api_key") or "").strip(),
            token_limit=int(val.get("token_limit") or cfg.token_window_for(model)),
            temperature=float(val.get("temperature", 0.2)),
            enabled=bool(base_url and model),
            role="available",
        ))

    # AGENTIC.LLM 主模型（运行时以 cfg.llm 为准，含环境变量覆盖）
    llm = cfg.llm
    active = llm.enabled
    add(ModelOption(
        slot="AGENTIC.LLM", model=llm.model or "(未设置)", base_url=llm.base_url,
        api_key_set=bool(llm.api_key), api_key=llm.api_key,
        token_limit=llm.token_window or cfg.token_window_for(llm.model),
        temperature=llm.temperature, enabled=active,
        role="active" if active else "available",
        source="conf.yaml / KAT_AGENTIC_*",
        note="" if active else "base_url 或 model 未配置，当前未启用",
    ))
    for idx, item in enumerate(llm.fallback_specs()):
        model = str(item.get("model") or "").strip()
        base = str(item.get("base_url") or llm.base_url).strip()
        if not model:
            continue
        is_single = idx == 0 and bool(llm.fallback_model_name)
        add(ModelOption(
            slot="AGENTIC.LLM.fallback_model" if is_single
                 else f"AGENTIC.LLM.fallbacks[{idx - (1 if is_single else 0)}]",
            model=model, base_url=base,
            api_key_set=bool(str(item.get("api_key") or llm.api_key).strip()),
            api_key=str(item.get("api_key") or llm.api_key).strip(),
            token_limit=int(item.get("token_window") or cfg.token_window_for(model)),
            temperature=float(item.get("temperature", llm.temperature)),
            enabled=bool(base and model), role="fallback",
            source="conf.yaml / KAT_AGENTIC_LLM_FALLBACK_MODEL" if is_single
                   else "conf.yaml / KAT_AGENTIC_LLM_FALLBACKS",
        ))

    add(ModelOption(
        slot="mock", model="mock", token_limit=cfg.token_window_for("mock"),
        enabled=True, role="active" if not active else "available",
        source="内置", note="离线确定性模型（无需 API Key）",
    ))
    return options


def find_model_option(options: list[ModelOption], name: str) -> ModelOption | None:
    """按槽位名、模型名或唯一前缀定位候选模型。"""
    key = (name or "").strip()
    if not key:
        return None
    for o in options:
        if key in (o.slot, o.model):
            return o
    matches = [o for o in options if o.slot.startswith(key) or o.model.startswith(key)]
    return matches[0] if len(matches) == 1 else None


def build_llm_config(cfg: AgenticConfig, option: ModelOption) -> LLMConfig:
    """把候选模型转换为运行时 LLMConfig。"""
    if option.model == "mock":
        return LLMConfig()
    if not option.enabled:
        raise ValueError(f"模型 {option.slot} 缺少 base_url/model，无法启用")
    return LLMConfig(
        base_url=option.base_url,
        api_key=option.api_key,
        model=option.model,
        temperature=option.temperature,
        max_tokens=cfg.llm.max_tokens,
        timeout=cfg.llm.timeout,
        max_retries=cfg.llm.max_retries,
        fallback_retries=cfg.llm.fallback_retries,
        retry_backoff=cfg.llm.retry_backoff,
        fallback_model=cfg.llm.fallback_model,
        fallbacks=cfg.llm.fallbacks,
        token_window=option.token_limit,
    )
