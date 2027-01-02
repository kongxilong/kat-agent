# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""进程内轻量 Cron 调度器（供 CronCreate / CronDelete / CronList 工具使用）。

- 支持标准 5 段 cron 表达式（分 时 日 月 周，支持 ``*``、``*/n``、``a-b``、``a-b/n``、逗号列表），
  以及 ``@hourly`` / ``@daily`` / ``@weekly`` / ``@monthly`` / ``@yearly`` 别名；
- 任务由注入的 ``runner(job) -> str`` 执行（由 Pipeline 接到 Agent 链路）；
- 调度线程只在创建首个任务且存在 runner 时延迟启动，每 ``tick_interval`` 秒检查一次到期任务；
  到期任务在独立线程中执行，避免阻塞调度循环；
- ``tick(now)`` 可手动驱动（离线测试用），默认同步执行 runner。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

logger = logging.getLogger(__name__)

CRON_ALIASES: dict[str, str] = {
    "@hourly": "0 * * * *",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 0 * * 0",
    "@monthly": "0 0 1 * *",
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
}


class CronError(ValueError):
    """cron 表达式非法。"""


@dataclass(frozen=True)
class CronSchedule:
    expr: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0=周日, 1=周一 ... 6=周六
    dom_any: bool
    dow_any: bool

    def matches(self, dt: datetime) -> bool:
        if dt.minute not in self.minutes or dt.hour not in self.hours or dt.month not in self.months:
            return False
        dom_ok = dt.day in self.days
        cron_dow = (dt.weekday() + 1) % 7
        dow_ok = cron_dow in self.weekdays
        if not self.dom_any and not self.dow_any:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def next_fire(self, after: datetime) -> datetime:
        """严格晚于 ``after`` 的下一次触发时间（本地朴素时间）。"""
        cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
        limit = cur + timedelta(days=366 * 4)
        while cur <= limit:
            if cur.month not in self.months:
                # 跳到下个月 1 日 00:00
                first = cur.replace(day=1, hour=0, minute=0)
                cur = (first + timedelta(days=32)).replace(day=1, hour=0, minute=0)
                continue
            if cur.hour not in self.hours:
                cur = (cur + timedelta(hours=1)).replace(minute=0)
                continue
            if cur.minute in self.minutes and self.matches(cur):
                return cur
            cur += timedelta(minutes=1)
        raise CronError(f"无法在 4 年内找到满足 {self.expr!r} 的下一次触发时间")


def _parse_int_token(text: str, lo: int, hi: int) -> int:
    if not text.isdigit():
        raise CronError(f"非法字段取值: {text!r}")
    val = int(text)
    if val < lo or val > hi:
        raise CronError(f"字段取值越界: {val}（允许 {lo}-{hi}）")
    return val


def _parse_field(expr: str, lo: int, hi: int, *, dow: bool = False) -> set[int]:
    values: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if not part:
            raise CronError(f"空字段: {expr!r}")
        step = 1
        base = part
        if "/" in part:
            base, step_text = part.split("/", 1)
            if not step_text.isdigit() or int(step_text) <= 0:
                raise CronError(f"非法步长: {part!r}")
            step = int(step_text)
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a, b = base.split("-", 1)
            start = _parse_int_token(a, lo, hi)
            end = _parse_int_token(b, lo, hi)
            if start > end:
                raise CronError(f"范围起点大于终点: {part!r}")
        else:
            start = _parse_int_token(base, lo, hi)
            end = hi if step > 1 else start
        for v in range(start, end + 1, step):
            values.add(0 if (dow and v == 7) else v)
    if dow and 7 in values:
        values.discard(7)
    return values


def parse_cron(expr: str) -> CronSchedule:
    """解析 5 段 cron 表达式（或别名）。"""
    raw = str(expr or "").strip()
    if not raw:
        raise CronError("cron 表达式不能为空")
    normalized = CRON_ALIASES.get(raw.lower(), raw)
    fields = normalized.split()
    if len(fields) != 5:
        raise CronError(f"cron 表达式需要 5 段（分 时 日 月 周），收到: {raw!r}")
    minute_f, hour_f, dom_f, month_f, dow_f = fields
    return CronSchedule(
        expr=normalized,
        minutes=frozenset(_parse_field(minute_f, 0, 59)),
        hours=frozenset(_parse_field(hour_f, 0, 23)),
        days=frozenset(_parse_field(dom_f, 1, 31)),
        months=frozenset(_parse_field(month_f, 1, 12)),
        weekdays=frozenset(_parse_field(dow_f, 0, 7, dow=True)),
        dom_any=dom_f.strip() == "*",
        dow_any=dow_f.strip() == "*",
    )


@dataclass
class CronJob:
    id: str
    name: str
    cron: str
    prompt: str
    recurring: bool = True
    next_run: datetime | None = None
    created_at: datetime = field(default_factory=datetime.now)
    last_run: datetime | None = None
    last_result: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "cron": self.cron,
            "prompt": self.prompt,
            "recurring": self.recurring,
            "next_run": self.next_run.isoformat(timespec="seconds") if self.next_run else "",
            "created_at": self.created_at.isoformat(timespec="seconds"),
            "last_run": self.last_run.isoformat(timespec="seconds") if self.last_run else "",
            "last_result": self.last_result[:500],
        }


class CronStore:
    """线程安全的内存 cron 任务表 + 可选后台调度线程。"""

    def __init__(
        self,
        runner: Callable[[CronJob], str] | None = None,
        *,
        now_fn: Callable[[], datetime] | None = None,
        tick_interval: float = 15.0,
    ):
        self._runner = runner
        self._now = now_fn or datetime.now
        self.tick_interval = tick_interval
        self._lock = threading.RLock()
        self._jobs: dict[str, CronJob] = {}
        self._schedules: dict[str, CronSchedule] = {}
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def has_runner(self) -> bool:
        return self._runner is not None

    def add(self, cron: str, prompt: str, *, name: str = "", recurring: bool = True) -> CronJob:
        prompt_text = str(prompt or "").strip()
        if not prompt_text:
            raise CronError("prompt 不能为空")
        schedule = parse_cron(cron)
        now = self._now()
        next_run = schedule.next_fire(now)
        with self._lock:
            self._seq += 1
            job_id = f"cron_{self._seq}"
            job = CronJob(
                id=job_id,
                name=str(name or "").strip() or prompt_text[:40],
                cron=schedule.expr,
                prompt=prompt_text,
                recurring=bool(recurring),
                next_run=next_run,
                created_at=now,
            )
            self._jobs[job_id] = job
            self._schedules[job_id] = schedule
        self._ensure_thread()
        return job

    def list(self) -> list[CronJob]:
        with self._lock:
            return list(self._jobs.values())

    def get(self, job_id: str) -> CronJob | None:
        with self._lock:
            return self._jobs.get(str(job_id))

    def delete(self, job_id: str) -> bool:
        with self._lock:
            self._schedules.pop(str(job_id), None)
            return self._jobs.pop(str(job_id), None) is not None

    def tick(self, now: datetime | None = None, *, background: bool = False) -> list[str]:
        """检查并触发到期任务；返回本轮触发的任务 ID 列表。"""
        current = now or self._now()
        due: list[CronJob] = []
        with self._lock:
            for job in list(self._jobs.values()):
                if job.next_run is not None and job.next_run <= current:
                    due.append(job)
            if not background:
                fired = [self._fire(job, current) for job in due]
                return [jid for jid in fired if jid]
        if background:
            fired_ids: list[str] = []
            for job in due:
                t = threading.Thread(
                    target=self._fire_async, args=(job, current),
                    name=f"kat-cron-{job.id}", daemon=True,
                )
                t.start()
                fired_ids.append(job.id)
            return fired_ids
        return []

    def _fire(self, job: CronJob, now: datetime) -> str:
        """同步执行单个任务，更新下一次触发时间或移除一次性任务。"""
        result = ""
        if self._runner is not None:
            try:
                result = str(self._runner(job) or "")
            except Exception as exc:  # noqa: BLE001 - 单任务失败不影响调度器
                result = f"Error: {exc}"
                logger.warning("cron job %s failed: %s", job.id, exc)
        with self._lock:
            live = self._jobs.get(job.id)
            schedule = self._schedules.get(job.id)
            if live is None or schedule is None:
                return ""
            live.last_run = now
            live.last_result = result
            if live.recurring:
                try:
                    live.next_run = schedule.next_fire(now)
                except CronError:
                    live.next_run = None
            else:
                self._jobs.pop(job.id, None)
                self._schedules.pop(job.id, None)
        return job.id

    def _fire_async(self, job: CronJob, now: datetime) -> None:
        # 异步执行前先把 next_run 推到下一次，避免同一任务在长耗时期间被重复触发
        with self._lock:
            live = self._jobs.get(job.id)
            schedule = self._schedules.get(job.id)
            if live is None or schedule is None:
                return
            if live.recurring:
                try:
                    live.next_run = schedule.next_fire(now)
                except CronError:
                    live.next_run = None
        self._fire(job, now)

    def _ensure_thread(self) -> None:
        if self._runner is None:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._loop, name="kat-cron-scheduler", daemon=True
            )
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.tick_interval):
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                logger.debug("cron loop tick failed", exc_info=True)

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._thread = None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            jobs = [j.to_dict() for j in self._jobs.values()]
        return {
            "jobs": jobs,
            "count": len(jobs),
            "scheduler_running": bool(self._runner is not None and self._thread and self._thread.is_alive()),
        }
