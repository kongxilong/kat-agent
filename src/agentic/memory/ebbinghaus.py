# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""艾宾浩斯遗忘曲线记忆保鲜模型。

可提取度（retrievability）采用标准幂律：
    R(t, S) = (1 + t / S) ** -1
其中 t 为距上次复习的天数，S 为记忆稳定性（stability，天）。
每次成功复习提升稳定性：S' = S * exp(0.15 * (1 - difficulty) * (1 - R))，
难度 difficulty ∈ (0,1)，越难提升越慢；复习后 R 重置为 1。
当 R 低于阈值时判定为「待遗忘」，由离线整理作业淘汰或摘要合并。
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any


def _parse_iso(ts: str) -> datetime:
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def retrievability(stability: float, elapsed_days: float) -> float:
    """R = (1 + t / S)^-1，t>=0, S>0。"""
    if stability <= 0:
        return 0.0
    return 1.0 / (1.0 + max(0.0, elapsed_days) / stability)


def next_interval(stability: float, difficulty: float, target_r: float = 0.9) -> float:
    """求使 R 降到 target_r 所需天数：t = S * (1/target_r - 1)。"""
    if target_r <= 0 or target_r >= 1:
        target_r = 0.9
    return stability * (1.0 / target_r - 1.0)


def review_memory(mem: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """复习一次记忆：更新 stability、difficulty、elapsed_days、retrievability 与下次复习时间。"""
    now = now or datetime.now(timezone.utc)
    stability = float(mem.get("stability", 1.0))
    difficulty = min(0.99, max(0.01, float(mem.get("difficulty", 0.3))))
    elapsed = float(mem.get("elapsed_days", 0.0))
    r_before = retrievability(stability, elapsed)

    # 成功回忆：稳定性增长；回忆越吃力（R 低、难度高）增益相对不同
    stability = stability * math.exp(0.25 * (1.0 - difficulty) * (1.0 + (1.0 - r_before)))
    stability = min(max(stability, 0.5), 3650.0)
    # 难度随复习略微下降
    difficulty = max(0.01, difficulty - 0.02 * r_before)
    interval = next_interval(stability, difficulty, target_r=0.9)

    return {
        **mem,
        "stability": round(stability, 3),
        "difficulty": round(difficulty, 3),
        "elapsed_days": 0.0,
        "retrievability": 1.0,
        "repetition": int(mem.get("repetition", 0)) + 1,
        "last_review_at": now.isoformat(),
        "next_review_at": (now + timedelta(days=interval)).isoformat(),
    }


def decay_memory(mem: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    """按当前时间计算记忆的实时可提取度，不修改稳定性。"""
    now = now or datetime.now(timezone.utc)
    last = _parse_iso(str(mem.get("last_review_at") or mem.get("created_at") or now.isoformat()))
    elapsed = max(0.0, (now - last).total_seconds() / 86400.0)
    stability = float(mem.get("stability", 1.0))
    return {
        **mem,
        "elapsed_days": round(elapsed, 3),
        "retrievability": round(retrievability(stability, elapsed), 4),
    }
