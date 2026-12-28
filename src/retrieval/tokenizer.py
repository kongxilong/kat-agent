# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""FTS5 中文/英文混合分词器.

SQLite FTS5 默认 unicode61 对连续中文无法切分，trigram 对 2 字词完全失效。
本模块在写入与查询两端使用同一套分词逻辑：
- 中文连续片段：jieba.cut_for_search 词典词 + 2-gram 兜底（覆盖未登录词与任意 2 字子串）
- 英文/数字：按 ASCII 词切分并转小写
索引列与查询串必须以空格分隔 token，否则 token 空间不一致会导致漏召回。
"""

from __future__ import annotations

import re
import unicodedata

import jieba

_CJK_RUN = re.compile(r"[\u3400-\u9fff]+")
_WORD = re.compile(r"[a-z0-9]+")


def _is_cjk(ch: str) -> bool:
    return "\u3400" <= ch <= "\u9fff"


def _cjk_tokens(run: str) -> list[str]:
    tokens: set[str] = set()
    for word in jieba.cut_for_search(run):
        w = word.strip()
        if len(w) >= 2 and all(_is_cjk(c) for c in w):
            tokens.add(w)
    # 2-gram 兜底：保证任意 2 字连续子串都能命中
    for i in range(len(run) - 1):
        tokens.add(run[i : i + 2])
    return sorted(tokens)


def tokenize_for_fts(text: str) -> str:
    """将文本转换为 FTS5 可直接索引/查询的空格分隔 token 串。"""
    text = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for segment in re.split(r"[\u3400-\u9fff]", text):
        for word in _WORD.findall(segment):
            tokens.append(word)
    for run in _CJK_RUN.findall(text):
        tokens.extend(_cjk_tokens(run))
    return " ".join(tokens)


def build_fts_query(text: str, max_terms: int = 64) -> str:
    """构造 FTS5 MATCH 表达式（OR 连接，兼顾部分匹配与召回）。"""
    tokens = tokenize_for_fts(text).split()
    # 去重且保序，长查询截断避免表达式过长
    unique = list(dict.fromkeys(tokens))[:max_terms]
    if not unique:
        return ""
    return " OR ".join(f'"{t}"' for t in unique)
