# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Prompt 模板加载器：所有模型提示词统一从 Markdown 文件读取。

- 默认目录：``src/agentic/prompts/templates/``；
- 可通过环境变量 ``KAT_AGENTIC_PROMPTS_DIR`` 指向自定义目录（便于部署时覆盖）；
- 模板使用 Jinja2 语法（``{{ var }}`` / ``{% if %}``），修改 md 后下次调用即生效。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, TemplateNotFound

logger = logging.getLogger(__name__)
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def resolve_template_dir(template_dir: str | Path | None = None) -> Path:
    """解析模板目录：显式参数 > 环境变量 > 包内默认目录。"""
    raw = template_dir or os.environ.get("KAT_AGENTIC_PROMPTS_DIR") or TEMPLATE_DIR
    return Path(raw).expanduser().resolve()


class PromptLoader:
    def __init__(self, template_dir: str | Path | None = None):
        self.template_dir = resolve_template_dir(template_dir)
        self.env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def reload(self) -> None:
        """重新读取目录环境变量并重建 Jinja 环境。"""
        self.__init__()  # type: ignore[misc]

    def _normalize_name(self, template_name: str) -> str:
        name = str(template_name or "").strip()
        if not name:
            raise ValueError("模板名不能为空")
        if not name.endswith(".md"):
            name += ".md"
        return name

    def get_prompt(self, template_name: str, **kwargs: Any) -> str:
        """渲染指定 Markdown 模板并返回去首尾空白的文本。"""
        name = self._normalize_name(template_name)
        try:
            template = self.env.get_template(name)
        except TemplateNotFound as exc:
            raise FileNotFoundError(
                f"找不到 Prompt 模板 {name!r}（目录: {self.template_dir}）；"
                "可检查文件是否存在，或用 KAT_AGENTIC_PROMPTS_DIR 指定自定义目录"
            ) from exc
        return template.render(**kwargs).strip()

    def get_raw(self, template_name: str, **kwargs: Any) -> str:
        """同 :meth:`get_prompt`，但保留模板原始首尾空白。"""
        name = self._normalize_name(template_name)
        template = self.env.get_template(name)
        return template.render(**kwargs)

    def available(self) -> list[str]:
        """列出当前模板目录下所有 Markdown 模板（相对文件名）。"""
        if not self.template_dir.exists():
            return []
        return sorted(
            str(p.relative_to(self.template_dir))
            for p in self.template_dir.rglob("*.md")
            if p.is_file()
        )


prompt_loader = PromptLoader()
