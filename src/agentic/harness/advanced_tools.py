# Copyright (c) 2026 Kat Tech
# SPDX-License-Identifier: Apache-2.0
"""Claude 风格扩展内置工具（编排 / 规划 / 开发体验）。

包含：
- ``Agent``：子代理（general-purpose / explore / plan），复用当前模型与工具集；
- ``EnterPlanMode`` / ``ExitPlanMode``：进入只读规划模式与提交计划审批；
- ``ToolSearch``：按关键词或 ``select:A,B`` 检索可用工具 schema；
- ``NotebookEdit``：编辑 Jupyter ``.ipynb`` 的 cell（replace / insert / delete）；
- ``LSP``：经语言服务器查询定义 / 引用 / hover / 符号 / 调用层级；
- ``EnterWorktree`` / ``ExitWorktree``：创建并切换 Git worktree，退出时保留或移除；
- ``CronCreate`` / ``CronDelete`` / ``CronList``：进程内定时任务；
- ``Monitor``：监视后台 Shell 输出或文件内容直到匹配正则 / 超时；
- ``Workflow``：内联 DAG 工作流（tool 步骤 + agent 步骤，支持 ``{{steps.ID.result}}`` 传参）；
- ``Artifact``：把 HTML / Markdown / SVG / 文本 / JSON 产物落盘到 artifacts 目录并检索。

所有可配置依赖（子代理执行器、工具检索源、规划控制器、LSP、Cron 执行器、Artifacts 目录）
通过 ``_BuiltinState`` 注入，便于直接使用 ToolRegistry 与离线测试。
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .builtin_names import ADVANCED_TOOL_NAMES
from .builtin_tools import (
    _BuiltinState,
    _as_str_list,
    _clip,
    _obj,
    _parse_int,
    _resolve_path,
)
from .lsp_client import LspError, format_lsp_result
from .scheduler import CronError, CronStore

# ---------------------------------------------------------------------------
# 规划模式控制器（EnterPlanMode / ExitPlanMode）
# ---------------------------------------------------------------------------


class PlanModeController:
    """EnterPlanMode / ExitPlanMode 与权限层的桥接。

    - ``EnterPlanMode``：把 PermissionManager 切到 ``plan``（只读规划）模式并记住原模式；
    - ``ExitPlanMode``：把计划交给用户确认（经 AskUserQuestion 通道），批准后恢复原模式，
      未批准/未回答则保持 ``plan`` 模式继续完善计划；无交互通道时自动恢复并说明。
    """

    def __init__(
        self,
        permissions: Any = None,
        ask_user: Callable[[list[dict[str, Any]]], Any] | None = None,
    ):
        self.permissions = permissions
        self.ask_user = ask_user
        self.active = False
        self.prev_mode = ""

    def enter(self) -> str:
        if self.permissions is not None:
            current = self.permissions.mode
            if current != "plan":
                self.prev_mode = current
                self.permissions.set_mode("plan")
        self.active = True
        prev = self.prev_mode or "(未连接权限层)"
        return (
            f"已进入规划模式（plan，原模式: {prev}）：仅允许只读工具，写入/命令等工具会被拒绝。\n"
            "请先探索代码并制定清晰计划，完成后调用 ExitPlanMode 提交计划等待用户批准。"
        )

    def exit(self, plan: str) -> str:
        plan_text = str(plan or "").strip()
        if not plan_text:
            return "Error: plan is required (describe the proposed plan in ExitPlanMode)"
        approved = True
        note = ""
        if self.ask_user is not None:
            try:
                raw = self.ask_user([{
                    "question": f"是否批准以下计划并退出规划模式？\n\n{plan_text}",
                    "header": "计划审批",
                    "options": [
                        {"label": "批准并执行", "description": "退出规划模式并恢复原权限模式"},
                        {"label": "继续规划", "description": "保持 plan 模式，继续修改计划"},
                    ],
                }])
            except Exception as exc:  # noqa: BLE001 - 交互异常按未批准处理
                raw = None
                note = f"（交互审批异常: {exc}）"
            if raw is None:
                approved = True
                note = "（未配置交互审批通道，自动恢复权限模式）"
            else:
                answer = ""
                if isinstance(raw, dict):
                    for key in raw:
                        if "计划审批" in str(key) or "是否批准" in str(key):
                            answer = str(raw[key] or "")
                            break
                    else:
                        answer = str(next(iter(raw.values()), "") or "")
                else:
                    answer = str(raw)
                lowered = answer.lower()
                rejected = any(k in answer for k in ("继续规划", "拒绝", "不批准", "取消")) or lowered in (
                    "n", "no", "deny", "2"
                )
                approved = not rejected
        else:
            note = "（无交互审批通道，已按批准处理）"
        if not approved:
            return (
                "用户尚未批准该计划，仍保持规划模式（plan）。"
                "请根据反馈修改计划后再次调用 ExitPlanMode。"
                f"{note}"
            )
        restored = self.prev_mode or "default"
        if self.permissions is not None:
            try:
                self.permissions.set_mode(restored)
            except Exception:  # noqa: BLE001
                restored = self.permissions.mode
        self.active = False
        self.prev_mode = ""
        return f"计划已批准，已退出规划模式并恢复为 {restored} 模式。\n\n{plan_text}{note}"


_default_plan_controller: PlanModeController | None = None


def _get_plan_controller(state: _BuiltinState) -> PlanModeController:
    global _default_plan_controller
    if isinstance(state.plan_controller, PlanModeController):
        return state.plan_controller
    if state.plan_controller is not None and hasattr(state.plan_controller, "enter"):
        return state.plan_controller
    if _default_plan_controller is None:
        _default_plan_controller = PlanModeController()
    return _default_plan_controller


# ---------------------------------------------------------------------------
# Agent（子代理）
# ---------------------------------------------------------------------------


def _tool_agent(state: _BuiltinState, prompt: Any = "", subagent_type: Any = "general-purpose",
                max_steps: Any = None, **_: Any) -> str:
    text = str(prompt or "").strip()
    if not text:
        return "Error: prompt is required"
    stype = str(subagent_type or "general-purpose").strip().lower()
    if stype not in ("general-purpose", "explore", "plan"):
        return (
            f"Error: Invalid subagent_type: {subagent_type} "
            "(expected general-purpose / explore / plan)"
        )
    runner = state.subagent_runner
    if runner is None:
        return (
            "Error: Agent 子代理当前不可用（未配置 subagent_runner）。"
            "请在 Pipeline 中使用，或直接在当前对话里完成任务。"
        )
    if not state.enter_subagent():
        return (
            "Error: 子代理嵌套深度已达上限，不能递归创建子代理。"
            "请在当前层级直接完成任务。"
        )
    try:
        steps = None
        if max_steps is not None:
            parsed = _parse_int(max_steps, 0)
            steps = parsed if parsed > 0 else None
        out = runner(text, stype, steps)
    except Exception as exc:  # noqa: BLE001 - 子代理失败转为可读错误
        return f"Error: subagent failed: {exc}"
    finally:
        state.leave_subagent()
    result = str(out or "").strip()
    if not result:
        return "[subagent returned empty result]"
    return f"[subagent:{stype}]\n{_clip(result, 20000)}"


# ---------------------------------------------------------------------------
# EnterPlanMode / ExitPlanMode
# ---------------------------------------------------------------------------


def _tool_enter_plan_mode(state: _BuiltinState, **_: Any) -> str:
    controller = _get_plan_controller(state)
    try:
        return controller.enter()
    except Exception as exc:  # noqa: BLE001
        return f"Error: failed to enter plan mode: {exc}"


def _tool_exit_plan_mode(state: _BuiltinState, plan: Any = "", **_: Any) -> str:
    controller = _get_plan_controller(state)
    try:
        return controller.exit(str(plan or ""))
    except Exception as exc:  # noqa: BLE001
        return f"Error: failed to exit plan mode: {exc}"


# ---------------------------------------------------------------------------
# ToolSearch
# ---------------------------------------------------------------------------


def _tool_tool_search(state: _BuiltinState, query: Any = "", max_results: Any = 5,
                      **_: Any) -> str:
    q = str(query or "").strip()
    if not q:
        return "Error: query is required"
    provider = state.tool_provider
    if provider is None:
        return "Error: ToolSearch 不可用（未配置 tool_provider）"
    try:
        schemas = [s for s in (provider() or []) if isinstance(s, dict)]
    except Exception as exc:  # noqa: BLE001
        return f"Error: tool provider failed: {exc}"
    limit = max(1, min(_parse_int(max_results, 5), 20))
    matched: list[dict[str, Any]]
    if q.lower().startswith("select:"):
        wanted = [x.strip() for x in q[len("select:"):].split(",") if x.strip()]
        by_name = {str(s.get("name") or ""): s for s in schemas}
        matched = [by_name[n] for n in wanted if n in by_name]
    else:
        tokens = [t for t in re.split(r"[\s,，]+", q.lower()) if t]
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for s in schemas:
            name = str(s.get("name") or "")
            desc = str(s.get("description") or "")
            keywords = " ".join(str(k) for k in (s.get("keywords") or []))
            hay = f"{name} {desc} {keywords}".lower()
            score = 0
            for t in tokens:
                if t in name.lower():
                    score += 3
                elif t in hay:
                    score += 1
            if score > 0:
                scored.append((score, name, s))
        scored.sort(key=lambda x: (-x[0], x[1]))
        matched = [s for _, _, s in scored[:limit]]
    if not matched:
        return f"No tools matched query: {q}"
    tools = [
        {
            "name": s.get("name", ""),
            "description": _clip(str(s.get("description") or ""), 500),
            "parameters": s.get("parameters") or {"type": "object", "properties": {}},
        }
        for s in matched
    ]
    return json.dumps({"query": q, "count": len(tools), "tools": tools}, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# NotebookEdit
# ---------------------------------------------------------------------------


def _nb_source_lines(text: str) -> list[str]:
    if not text:
        return []
    return text.splitlines(keepends=True)


def _new_cell_id(existing: set[str]) -> str:
    for i in range(1, 10000):
        cid = f"cell-{i}"
        if cid not in existing:
            return cid
    return f"cell-{int(time.time() * 1000)}"


def _find_cell_index(cells: list[dict[str, Any]], cell_id: str, cell_number: Any) -> int | None:
    if cell_id:
        for idx, cell in enumerate(cells):
            if str(cell.get("id") or "") == cell_id:
                return idx
        return None
    if cell_number is not None:
        try:
            return int(cell_number)
        except (TypeError, ValueError):
            return None
    return None


def _tool_notebook_edit(state: _BuiltinState, notebook_path: Any = "", new_source: Any = None,
                        cell_id: Any = "", cell_number: Any = None, cell_type: Any = "",
                        edit_mode: Any = "replace", **_: Any) -> str:
    path = _resolve_path(notebook_path, state.workspace)
    if path is None:
        return "Error: notebook_path is required"
    if not path.exists():
        return f"Error: File does not exist: {path}"
    if path.is_dir():
        return f"Error: {path} is a directory, not a notebook file."
    if path.suffix.lower() != ".ipynb":
        return f"Error: NotebookEdit only supports .ipynb files (got: {path.name})"
    if not state.was_read(path):
        return (
            f"Error: File has not been read yet. Read it first before editing it: {path}"
        )
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return f"Error: failed to parse notebook {path}: {exc}"
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        return f"Error: {path} is not a valid Jupyter notebook (missing 'cells' list)"
    cells: list[dict[str, Any]] = notebook["cells"]

    mode = str(edit_mode or "replace").strip().lower()
    if mode not in ("replace", "insert", "delete"):
        return f"Error: Invalid edit_mode: {edit_mode} (expected replace/insert/delete)"
    cid = str(cell_id or "").strip()
    ctype = str(cell_type or "").strip().lower()
    if ctype and ctype not in ("code", "markdown"):
        return f"Error: Invalid cell_type: {cell_type} (expected code/markdown)"

    if mode in ("replace", "delete"):
        if not cid and cell_number is None:
            return f"Error: cell_id or cell_number is required for edit_mode={mode}"
        idx = _find_cell_index(cells, cid, cell_number)
        if idx is None:
            return f"Error: cell not found (cell_id={cid or '-'}, cell_number={cell_number})"
        if not (0 <= idx < len(cells)):
            return f"Error: cell_number {cell_number} out of range (0..{len(cells) - 1})"
        if mode == "delete":
            removed = cells.pop(idx)
            rid = str(removed.get("id") or f"#{idx}")
            path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            state.mark_read(path)
            return f"Deleted cell {rid} at index {idx} from {path} ({len(cells)} cells remain)."
        if new_source is None:
            return "Error: new_source is required for edit_mode=replace"
        cell = cells[idx]
        target_type = ctype or str(cell.get("cell_type") or "code")
        cell["source"] = _nb_source_lines(str(new_source))
        if ctype:
            cell["cell_type"] = target_type
        if target_type == "code":
            cell.setdefault("outputs", [])
            cell.setdefault("execution_count", None)
        else:
            cell.pop("outputs", None)
            cell.pop("execution_count", None)
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        state.mark_read(path)
        label = str(cell.get("id") or f"#{idx}")
        return f"Replaced cell {label} at index {idx} in {path} (cell_type={target_type})."

    # insert
    if new_source is None:
        return "Error: new_source is required for edit_mode=insert"
    target_type = ctype or "code"
    existing_ids = {str(c.get("id") or "") for c in cells if isinstance(c, dict)}
    new_cell: dict[str, Any] = {
        "cell_type": target_type,
        "id": _new_cell_id(existing_ids),
        "metadata": {},
        "source": _nb_source_lines(str(new_source)),
    }
    if target_type == "code":
        new_cell["outputs"] = []
        new_cell["execution_count"] = None
    insert_at = len(cells)
    if cid:
        found = _find_cell_index(cells, cid, None)
        if found is None:
            return f"Error: cell_id not found: {cid}"
        insert_at = found + 1
    elif cell_number is not None:
        try:
            insert_at = max(0, min(int(cell_number), len(cells)))
        except (TypeError, ValueError):
            return f"Error: invalid cell_number: {cell_number}"
    cells.insert(insert_at, new_cell)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    state.mark_read(path)
    return (
        f"Inserted new {target_type} cell {new_cell['id']} at index {insert_at} in {path} "
        f"({len(cells)} cells total)."
    )


# ---------------------------------------------------------------------------
# LSP
# ---------------------------------------------------------------------------

LSP_OPERATIONS: tuple[str, ...] = (
    "goToDefinition", "findReferences", "hover", "documentSymbol", "workspaceSymbol",
    "goToImplementation", "prepareCallHierarchy", "incomingCalls", "outgoingCalls",
)


def _tool_lsp(state: _BuiltinState, operation: Any = "", filePath: Any = "",
              line: Any = 1, character: Any = 1, query: Any = "", **_: Any) -> str:
    op = str(operation or "").strip()
    if op not in LSP_OPERATIONS:
        return (
            f"Error: Invalid operation: {operation} "
            f"(expected one of {', '.join(LSP_OPERATIONS)})"
        )
    path = _resolve_path(filePath, state.workspace)
    if path is None:
        return "Error: filePath is required"
    if not path.exists():
        return f"Error: File does not exist: {path}"
    if path.is_dir():
        return f"Error: {path} is a directory, not a file."
    if state.lsp is None:
        return "Error: LSP 未启用（AGENTIC.lsp_enabled=false）"
    line_no = max(1, _parse_int(line, 1))
    char_no = max(1, _parse_int(character, 1))
    try:
        if op in ("incomingCalls", "outgoingCalls"):
            items = state.lsp.request(
                path, "prepareCallHierarchy", line=line_no, character=char_no
            )
            item_list = items if isinstance(items, list) else ([items] if items else [])
            if not item_list:
                return "No call hierarchy item at this position."
            method = (
                "callHierarchy/incomingCalls" if op == "incomingCalls"
                else "callHierarchy/outgoingCalls"
            )
            collected: list[Any] = []
            for item in item_list:
                res = state.lsp.call_hierarchy_request(path, method, item)
                if isinstance(res, list):
                    collected.extend(res)
                elif res:
                    collected.append(res)
            return format_lsp_result(op, collected, state.workspace, file_path=path)
        result = state.lsp.request(
            path, op, line=line_no, character=char_no, query=str(query or "")
        )
        return format_lsp_result(op, result, state.workspace, file_path=path)
    except LspError as exc:
        return f"Error: {exc}"
    except Exception as exc:  # noqa: BLE001 - LSP 异常交还模型处理
        return f"Error: LSP request failed: {exc}"


# ---------------------------------------------------------------------------
# EnterWorktree / ExitWorktree
# ---------------------------------------------------------------------------


def _run_git(args: list[str], cwd: Path, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )


def _set_builtin_workspace(state: _BuiltinState, target: Path) -> None:
    state.workspace = target
    lsp = getattr(state, "lsp", None)
    setter = getattr(lsp, "set_workspace", None)
    if callable(setter):
        try:
            setter(target)
        except Exception:  # noqa: BLE001
            pass
    callback = state.on_workspace_change
    if callback is not None:
        try:
            callback(target)
        except Exception:  # noqa: BLE001 - 同步回调失败不阻断工具结果
            pass


def _tool_enter_worktree(state: _BuiltinState, name: Any = "", **_: Any) -> str:
    if state.worktree_prev is not None:
        return (
            "Error: 已处于 worktree 会话中（"
            f"{state.worktree_prev.get('path')}），请先调用 ExitWorktree 再切换。"
        )
    try:
        top = _run_git(["rev-parse", "--show-toplevel"], state.workspace)
    except OSError as exc:
        return f"Error: 无法执行 git: {exc}"
    if top.returncode != 0:
        return f"Error: 当前工作目录不是 Git 仓库: {state.workspace}"
    repo = Path((top.stdout or "").strip()).resolve()
    raw_name = str(name or "").strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_name).strip("-._").lower()
    if not slug:
        slug = f"wt-{int(time.time())}"
    branch = f"worktree-{slug}"
    wt_dir = repo / ".kat" / "worktrees" / slug
    if wt_dir.exists():
        return f"Error: 目标 worktree 目录已存在: {wt_dir}"
    try:
        wt_dir.parent.mkdir(parents=True, exist_ok=True)
        res = _run_git(["worktree", "add", "-b", branch, str(wt_dir)], repo)
        if res.returncode != 0 and "already exists" in (res.stderr or ""):
            res = _run_git(["worktree", "add", str(wt_dir), branch], repo)
    except OSError as exc:
        return f"Error: 创建 worktree 失败: {exc}"
    if res.returncode != 0:
        detail = _clip(((res.stderr or res.stdout or "").strip()), 1000)
        return f"Error: git worktree add 失败: {detail}"
    prev_workspace = str(state.workspace)
    state.worktree_prev = {
        "workspace": prev_workspace,
        "repo": str(repo),
        "path": str(wt_dir),
        "branch": branch,
    }
    _set_builtin_workspace(state, wt_dir)
    return (
        "已创建并切换到 Git worktree:\n"
        f"- 路径: {wt_dir}\n"
        f"- 分支: {branch}\n"
        f"- 原工作目录: {prev_workspace}\n"
        "文件 / 命令工具已切到新 worktree；完成后调用 ExitWorktree（action=keep|remove）。"
    )


def _tool_exit_worktree(state: _BuiltinState, action: Any = "keep", **_: Any) -> str:
    prev = state.worktree_prev
    if not prev:
        return "Error: 当前不在 worktree 中（未执行过 EnterWorktree）。"
    act = str(action or "keep").strip().lower()
    if act not in ("keep", "remove"):
        return f"Error: Invalid action: {action} (expected keep/remove)"
    restored = Path(prev["workspace"])
    state.worktree_prev = None
    _set_builtin_workspace(state, restored)
    notes = [f"已退出 worktree，恢复工作目录: {restored}"]
    repo = Path(prev["repo"])
    wt_path = str(prev["path"])
    branch = str(prev["branch"])
    if act == "remove":
        try:
            res = _run_git(["worktree", "remove", "--force", wt_path], repo)
        except OSError as exc:
            notes.append(f"移除 worktree 失败: {exc}")
            return "\n".join(notes)
        if res.returncode != 0:
            notes.append(
                "git worktree remove 失败: "
                + _clip((res.stderr or res.stdout or "").strip(), 500)
            )
        else:
            notes.append(f"已移除 worktree: {wt_path}")
            if branch.startswith("worktree-"):
                bres = _run_git(["branch", "-D", branch], repo)
                if bres.returncode == 0:
                    notes.append(f"已删除分支: {branch}")
    else:
        notes.append(f"已保留 worktree 与分支 {branch}: {wt_path}")
    return "\n".join(notes)


# ---------------------------------------------------------------------------
# CronCreate / CronDelete / CronList
# ---------------------------------------------------------------------------


def _require_cron(state: _BuiltinState) -> CronStore | str:
    store = state.cron_store
    if store is None:
        return "Error: Cron 调度器不可用（cron_store 未初始化）"
    return store


def _tool_cron_create(state: _BuiltinState, cron: Any = "", prompt: Any = "",
                      name: Any = "", recurring: Any = True, **_: Any) -> str:
    store = _require_cron(state)
    if isinstance(store, str):
        return store
    try:
        job = store.add(str(cron or ""), str(prompt or ""), name=str(name or ""),
                        recurring=bool(recurring))
    except CronError as exc:
        return f"Error: {exc}"
    data = job.to_dict()
    if not store.has_runner:
        data["note"] = "未配置 cron_runner，任务仅登记不会自动执行（需在 Pipeline 中使用）。"
    return json.dumps({"ok": True, **data}, ensure_ascii=False, indent=2)


def _tool_cron_list(state: _BuiltinState, **_: Any) -> str:
    store = _require_cron(state)
    if isinstance(store, str):
        return store
    return json.dumps({"ok": True, **store.summary()}, ensure_ascii=False, indent=2)


def _tool_cron_delete(state: _BuiltinState, job_id: Any = "", **_: Any) -> str:
    store = _require_cron(state)
    if isinstance(store, str):
        return store
    jid = str(job_id or "").strip()
    if not jid:
        return "Error: job_id is required"
    if store.delete(jid):
        return f"Cron job {jid} deleted."
    return f"Error: Cron job not found: {jid}"


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------


def _tool_monitor(state: _BuiltinState, bash_id: Any = "", file_path: Any = "",
                  pattern: Any = "", timeout: Any = 30000, poll_interval: Any = 500,
                  **_: Any) -> str:
    bid = str(bash_id or "").strip()
    fpath_raw = str(file_path or "").strip()
    if not bid and not fpath_raw:
        return "Error: bash_id or file_path is required"
    if bid and fpath_raw:
        return "Error: provide either bash_id or file_path, not both"
    pat = str(pattern or "")
    rx: re.Pattern[str] | None = None
    if pat:
        try:
            rx = re.compile(pat)
        except re.error as exc:
            return f"Error: invalid regex pattern: {exc}"
    try:
        timeout_s = float(timeout) / 1000.0 if isinstance(timeout, (int, float)) else 30.0
    except (TypeError, ValueError):
        timeout_s = 30.0
    timeout_s = max(0.05, min(timeout_s, 300.0))
    try:
        poll_s = float(poll_interval) / 1000.0 if isinstance(poll_interval, (int, float)) else 0.5
    except (TypeError, ValueError):
        poll_s = 0.5
    poll_s = max(0.05, min(poll_s, 5.0))
    deadline = time.monotonic() + timeout_s

    if bid:
        with state.shells_lock:
            shell = state.shells.get(bid)
        if shell is None:
            with state.shells_lock:
                known = ", ".join(sorted(state.shells)) or "(none)"
            return f"Error: No background shell with ID {bid}. Known IDs: {known}"
        while True:
            with shell.lock:
                text = shell.output
                running = not shell.done
                exit_code = shell.exit_code
            lines = text.splitlines()
            if rx is not None:
                matched = [ln for ln in lines if rx.search(ln)]
                if matched:
                    return (
                        f"Status: matched\nBash ID: {bid}\n"
                        f"Matched lines:\n{_clip(chr(10).join(matched[:50]), 8000)}"
                    )
                if not running:
                    return (
                        f"Status: completed (no match)\nBash ID: {bid}\nExit code: {exit_code}\n"
                        f"Output tail:\n{_clip(chr(10).join(lines[-30:]), 4000) or '(no output)'}"
                    )
            elif not running:
                return (
                    f"Status: completed\nBash ID: {bid}\nExit code: {exit_code}\n"
                    f"Output:\n{_clip(text, 8000) or '(no output)'}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return (
                    f"Status: timeout\nBash ID: {bid}\n"
                    f"Snippet:\n{_clip(text[-4000:], 4000) or '(no output)'}"
                )
            time.sleep(min(poll_s, remaining))

    path = _resolve_path(fpath_raw, state.workspace)
    if path is None:
        return "Error: file_path is required"
    if rx is None:
        return "Error: pattern is required when monitoring a file"
    while True:
        text = ""
        if path.exists():
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
        lines = text.splitlines()
        matched = [ln for ln in lines if rx.search(ln)]
        if matched:
            return (
                f"Status: matched\nFile: {path}\n"
                f"Matched lines:\n{_clip(chr(10).join(matched[:50]), 8000)}"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            tail = "\n".join(lines[-20:]) if lines else ""
            return (
                f"Status: timeout\nFile: {path}\n"
                f"Last lines:\n{_clip(tail, 4000) or '(no content)'}"
            )
        time.sleep(min(poll_s, remaining))


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

_WORKFLOW_PLACEHOLDER = re.compile(r"\{\{\s*steps\.([A-Za-z0-9_.-]+)\.result\s*\}\}")


def _workflow_substitute(value: Any, snapshot: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _WORKFLOW_PLACEHOLDER.sub(lambda m: snapshot.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_workflow_substitute(v, snapshot) for v in value]
    if isinstance(value, dict):
        return {k: _workflow_substitute(v, snapshot) for k, v in value.items()}
    return value


def _looks_like_tool_error(text: str) -> bool:
    stripped = (text or "").lstrip()
    if stripped.startswith("Error:"):
        return True
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            return False
        if isinstance(data, dict):
            if data.get("ok") is False or data.get("error"):
                return True
    return False


def _tool_workflow(state: _BuiltinState, name: Any = "", steps: Any = None,
                   max_parallel: Any = 4, fail_fast: Any = True, **_: Any) -> str:
    if state.tool_runner is None and state.subagent_runner is None:
        return "Error: Workflow 不可用（未注入 tool_runner / subagent_runner）"
    if not isinstance(steps, list) or not steps:
        return "Error: steps must be a non-empty array"
    if len(steps) > 20:
        return "Error: Workflow supports at most 20 steps"
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, raw in enumerate(steps):
        if not isinstance(raw, dict):
            return f"Error: steps[{i}] must be an object"
        sid = str(raw.get("id") or "").strip() or f"step{i + 1}"
        if sid in seen:
            return f"Error: duplicate step id: {sid}"
        seen.add(sid)
        tool_name = str(raw.get("tool") or "").strip()
        agent_prompt = str(raw.get("agent") or "").strip()
        if bool(tool_name) == bool(agent_prompt):
            return (
                f"Error: step {sid} must specify exactly one of 'tool' or 'agent'"
            )
        args = raw.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return f"Error: step {sid} arguments must be an object"
        parsed.append({
            "id": sid,
            "kind": "tool" if tool_name else "agent",
            "tool": tool_name,
            "arguments": args,
            "agent": agent_prompt,
            "subagent_type": str(raw.get("subagent_type") or "general-purpose").strip(),
            "depends_on": _as_str_list(raw.get("depends_on")),
        })
    ids = {p["id"] for p in parsed}
    for p in parsed:
        for dep in p["depends_on"]:
            if dep not in ids:
                return f"Error: step {p['id']} depends_on unknown step: {dep}"
            if dep == p["id"]:
                return f"Error: step {p['id']} cannot depend on itself"
    # 环检测（Kahn）
    indeg = {p["id"]: len(set(p["depends_on"])) for p in parsed}
    dependents: dict[str, list[str]] = {p["id"]: [] for p in parsed}
    for p in parsed:
        for dep in set(p["depends_on"]):
            dependents[dep].append(p["id"])
    queue = [pid for pid, d in indeg.items() if d == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for nxt in dependents[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if visited != len(parsed):
        return "Error: workflow has a dependency cycle"

    parallel = max(1, min(_parse_int(max_parallel, 4), 16))
    ff = bool(fail_fast)
    results: dict[str, dict[str, Any]] = {}
    pending = {p["id"] for p in parsed}
    by_id = {p["id"]: p for p in parsed}
    futures: dict[Any, dict[str, Any]] = {}
    stop_scheduling = False
    t0 = time.perf_counter()

    def _execute(step: dict[str, Any], snapshot: dict[str, str]) -> tuple[bool, str]:
        if step["kind"] == "tool":
            if state.tool_runner is None:
                return False, "tool_runner 未配置"
            try:
                args = _workflow_substitute(step["arguments"], snapshot)
                raw_out = state.tool_runner(step["tool"], args)
            except Exception as exc:  # noqa: BLE001 - 单步异常记为失败
                return False, f"Error: {exc}"
            text = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False, default=str)
            return (not _looks_like_tool_error(text)), text
        if state.subagent_runner is None:
            return False, "subagent_runner 未配置"
        try:
            prompt_text = _workflow_substitute(step["agent"], snapshot)
            out = state.subagent_runner(prompt_text, step["subagent_type"], None)
        except Exception as exc:  # noqa: BLE001
            return False, f"Error: {exc}"
        text = str(out or "")
        return (not _looks_like_tool_error(text)), text

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        while pending or futures:
            # 1) 依赖失败的步骤直接跳过
            for p in list(parsed):
                pid = p["id"]
                if pid not in pending:
                    continue
                failed_deps = [
                    d for d in p["depends_on"]
                    if d in results and not results[d]["ok"]
                ]
                if failed_deps:
                    pending.discard(pid)
                    results[pid] = {
                        "id": pid, "kind": p["kind"], "ok": False,
                        "result": "", "error": f"dependency failed: {', '.join(failed_deps)}",
                    }
            # 2) 提交所有就绪步骤（fail_fast 触发后不再提交新步骤）
            if not stop_scheduling:
                ready = [
                    p for p in parsed
                    if p["id"] in pending
                    and all(d in results and results[d]["ok"] for d in p["depends_on"])
                ]
                if ready:
                    snapshot = {
                        sid: str(item.get("result") or "")
                        for sid, item in results.items()
                        if item.get("ok")
                    }
                    for p in ready:
                        pending.discard(p["id"])
                        fut = pool.submit(_execute, p, snapshot)
                        futures[fut] = p
            # 3) 没有在途任务：结束（剩余未运行步骤标记 skipped）
            if not futures:
                for pid in list(pending):
                    p = by_id[pid]
                    pending.discard(pid)
                    results[pid] = {
                        "id": pid, "kind": p["kind"], "ok": False,
                        "result": "", "error": "skipped",
                    }
                break
            done, _ = wait(list(futures.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                p = futures.pop(fut)
                try:
                    ok, text = fut.result()
                except Exception as exc:  # noqa: BLE001
                    ok, text = False, f"Error: {exc}"
                results[p["id"]] = {
                    "id": p["id"],
                    "kind": p["kind"],
                    "tool": p["tool"],
                    "ok": bool(ok),
                    "result": str(text or ""),
                    "error": "" if ok else _clip(str(text or ""), 500),
                }
                if not ok and ff:
                    stop_scheduling = True

    ordered = [results.get(p["id"]) for p in parsed]
    overall_ok = all(bool(item and item.get("ok")) for item in ordered)
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    payload = {
        "ok": overall_ok,
        "name": str(name or "workflow"),
        "duration_ms": duration_ms,
        "steps": [
            {
                "id": item.get("id", ""),
                "kind": item.get("kind", ""),
                "tool": item.get("tool", ""),
                "ok": bool(item.get("ok")),
                "result": _clip(str(item.get("result") or ""), 4000),
                "error": _clip(str(item.get("error") or ""), 500),
            }
            for item in ordered
            if item is not None
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------

_ARTIFACT_KINDS = {"html": "html", "markdown": "md", "md": "md", "svg": "svg", "text": "txt", "json": "json"}
_ARTIFACT_MEDIA = {"html": "text/html", "markdown": "text/markdown", "svg": "image/svg+xml", "text": "text/plain", "json": "application/json"}


def _artifact_root(state: _BuiltinState) -> Path:
    if state.artifacts_dir is not None:
        return Path(state.artifacts_dir)
    return Path.home() / ".kat" / "artifacts"


def _slugify(title: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", title.strip().lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-_")
    return slug[:40] or "artifact"


def _tool_artifact(state: _BuiltinState, action: Any = "create", title: Any = "",
                   content: Any = None, kind: Any = "markdown", id: Any = "", **_: Any) -> str:
    act = str(action or "create").strip().lower()
    root = _artifact_root(state)
    if act == "create":
        title_text = str(title or "").strip()
        if not title_text:
            return "Error: title is required"
        if not isinstance(content, str) or not content.strip():
            return "Error: content is required and must be a non-empty string"
        kind_key = str(kind or "markdown").strip().lower()
        if kind_key not in _ARTIFACT_KINDS:
            return "Error: kind must be one of html / markdown / svg / text / json"
        canonical = "markdown" if kind_key in ("md", "markdown") else kind_key
        ext = _ARTIFACT_KINDS[kind_key]
        digest = hashlib.sha1(f"{title_text}\n{content}".encode("utf-8")).hexdigest()[:8]
        art_id = f"{_slugify(title_text)}-{digest}"
        target_dir = root / art_id
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            file_path = target_dir / f"index.{ext}"
            file_path.write_text(content, encoding="utf-8")
            meta = {
                "id": art_id,
                "title": title_text,
                "kind": canonical,
                "media_type": _ARTIFACT_MEDIA[canonical],
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "file": str(file_path),
                "chars": len(content),
            }
            (target_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            return f"Error: failed to write artifact: {exc}"
        return json.dumps(
            {"ok": True, **meta, "url": file_path.resolve().as_uri()},
            ensure_ascii=False, indent=2,
        )
    if act == "list":
        items: list[dict[str, Any]] = []
        if root.exists():
            for meta_file in root.glob("*/meta.json"):
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(meta, dict):
                    items.append({
                        "id": meta.get("id", meta_file.parent.name),
                        "title": meta.get("title", ""),
                        "kind": meta.get("kind", ""),
                        "created_at": meta.get("created_at", ""),
                        "file": meta.get("file", ""),
                    })
        items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return json.dumps(
            {"ok": True, "artifacts_dir": str(root), "count": len(items), "artifacts": items},
            ensure_ascii=False, indent=2,
        )
    if act == "get":
        art_id = str(id or "").strip()
        if not art_id:
            return "Error: id is required for action=get"
        if "/" in art_id or "\\" in art_id or ".." in art_id:
            return f"Error: invalid artifact id: {art_id}"
        target_dir = root / art_id
        meta_file = target_dir / "meta.json"
        if not meta_file.exists():
            return f"Error: Artifact not found: {art_id}"
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            file_path = Path(str(meta.get("file") or target_dir / "index.md"))
            text = file_path.read_text(encoding="utf-8", errors="replace") if file_path.exists() else ""
        except (OSError, json.JSONDecodeError) as exc:
            return f"Error: failed to read artifact {art_id}: {exc}"
        return json.dumps(
            {"ok": True, "artifact": meta, "content": _clip(text, 50000)},
            ensure_ascii=False, indent=2,
        )
    return f"Error: Invalid action: {action} (expected create/list/get)"


# ---------------------------------------------------------------------------
# Schema / meta / 注册
# ---------------------------------------------------------------------------

_ADVANCED_SCHEMAS: dict[str, dict[str, Any]] = {
    "Agent": _obj(
        {
            "prompt": {"type": "string", "description": "交给子代理的任务说明（自包含，不依赖当前对话上下文）"},
            "subagent_type": {
                "type": "string",
                "description": "子代理类型：general-purpose（全部工具）/ explore（只读探索）/ plan（只读规划）",
                "enum": ["general-purpose", "explore", "plan"],
            },
            "max_steps": {"type": "integer", "description": "子代理最大推理轮次（默认 12）"},
        },
        ["prompt"],
    ),
    "EnterPlanMode": _obj(
        {
            "reason": {"type": "string", "description": "可选：需要进入规划模式的原因"},
        }
    ),
    "ExitPlanMode": _obj(
        {
            "plan": {"type": "string", "description": "完整计划内容；提交给用户批准后退出规划模式"},
        },
        ["plan"],
    ),
    "ToolSearch": _obj(
        {
            "query": {"type": "string", "description": "关键词（匹配工具名/描述/关键词），或 select:Name1,Name2 精确选取"},
            "max_results": {"type": "integer", "description": "最多返回多少个工具，默认 5，最大 20"},
        },
        ["query"],
    ),
    "NotebookEdit": _obj(
        {
            "notebook_path": {"type": "string", "description": ".ipynb 文件路径"},
            "new_source": {"type": "string", "description": "新的 cell 源码（replace/insert 必填）"},
            "cell_id": {"type": "string", "description": "目标 cell 的 id"},
            "cell_number": {"type": "integer", "description": "目标 cell 的下标（0 起）；insert 时作为插入位置"},
            "cell_type": {
                "type": "string",
                "description": "cell 类型：code / markdown（insert 默认 code；replace 默认保持原类型）",
                "enum": ["code", "markdown"],
            },
            "edit_mode": {
                "type": "string",
                "description": "replace（默认）/ insert / delete",
                "enum": ["replace", "insert", "delete"],
            },
        },
        ["notebook_path"],
    ),
    "LSP": _obj(
        {
            "operation": {
                "type": "string",
                "description": "LSP 操作",
                "enum": list(LSP_OPERATIONS),
            },
            "filePath": {"type": "string", "description": "文件路径（相对 workspace 或绝对路径）"},
            "line": {"type": "integer", "description": "行号（1 起）"},
            "character": {"type": "integer", "description": "列号（1 起）"},
            "query": {"type": "string", "description": "workspaceSymbol 的查询词"},
        },
        ["operation", "filePath"],
    ),
    "EnterWorktree": _obj(
        {
            "name": {"type": "string", "description": "worktree 名称（分支名 worktree-<name>，默认 wt-<时间戳>）"},
        }
    ),
    "ExitWorktree": _obj(
        {
            "action": {
                "type": "string",
                "description": "keep（默认，保留 worktree 与分支）/ remove（移除 worktree 并删除分支）",
                "enum": ["keep", "remove"],
            },
        }
    ),
    "CronCreate": _obj(
        {
            "cron": {"type": "string", "description": "5 段 cron 表达式（分 时 日 月 周）或 @hourly/@daily/@weekly/@monthly/@yearly"},
            "prompt": {"type": "string", "description": "到期时执行的提示词 / 任务说明"},
            "name": {"type": "string", "description": "任务名称"},
            "recurring": {"type": "boolean", "description": "是否重复触发（默认 true；false 为一次性任务）"},
        },
        ["cron", "prompt"],
    ),
    "CronDelete": _obj(
        {"job_id": {"type": "string", "description": "CronCreate 返回的任务 ID"}},
        ["job_id"],
    ),
    "CronList": _obj({}),
    "Monitor": _obj(
        {
            "bash_id": {"type": "string", "description": "要监视的后台 Shell ID（Bash run_in_background 返回）"},
            "file_path": {"type": "string", "description": "要监视的文件路径（与 bash_id 二选一）"},
            "pattern": {"type": "string", "description": "正则；出现匹配行即返回。监视文件时必填；监视 Shell 时可缺省（等待进程退出）"},
            "timeout": {"type": "integer", "description": "最长等待毫秒数，默认 30000，最大 300000"},
            "poll_interval": {"type": "integer", "description": "轮询间隔毫秒数，默认 500"},
        }
    ),
    "Workflow": _obj(
        {
            "name": {"type": "string", "description": "工作流名称"},
            "steps": {
                "type": "array",
                "description": "步骤列表（最多 20 步）；每步提供 id + tool/arguments 或 id + agent[/subagent_type]，"
                "可用 depends_on 声明依赖，参数中可用 {{steps.<id>.result}} 引用上游结果",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "tool": {"type": "string"},
                        "arguments": {"type": "object"},
                        "agent": {"type": "string"},
                        "subagent_type": {"type": "string", "enum": ["general-purpose", "explore", "plan"]},
                        "depends_on": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
            "max_parallel": {"type": "integer", "description": "最大并发步骤数，默认 4"},
            "fail_fast": {"type": "boolean", "description": "某步失败后是否停止调度后续步骤，默认 true"},
        },
        ["steps"],
    ),
    "Artifact": _obj(
        {
            "action": {
                "type": "string",
                "description": "create（默认）/ list / get",
                "enum": ["create", "list", "get"],
            },
            "title": {"type": "string", "description": "产物标题（create 必填）"},
            "content": {"type": "string", "description": "产物内容（create 必填）"},
            "kind": {
                "type": "string",
                "description": "产物类型：html / markdown（默认）/ svg / text / json",
                "enum": ["html", "markdown", "svg", "text", "json"],
            },
            "id": {"type": "string", "description": "产物 ID（get 必填）"},
        }
    ),
}

_ADVANCED_META: dict[str, tuple[str, list[str]]] = {
    "Agent": (
        "启动子代理完成独立子任务（general-purpose 全部工具 / explore 只读探索 / plan 只读规划），"
        "返回子代理最终结果；子代理不共享当前对话历史，不能递归调用 Agent。",
        ["子代理", "subagent", "agent", "委派"],
    ),
    "EnterPlanMode": (
        "进入规划模式（切换为 plan 权限模式，仅允许只读工具），先探索并制定计划，"
        "完成后用 ExitPlanMode 提交计划等待用户批准。",
        ["规划模式", "plan mode", "制定计划"],
    ),
    "ExitPlanMode": (
        "提交计划并请求用户批准以退出规划模式；批准后恢复进入前的权限模式，"
        "未批准则保持规划模式继续完善。",
        ["退出规划", "提交计划", "approve plan"],
    ),
    "ToolSearch": (
        "按关键词或 select:Name1,Name2 检索可用工具的 schema（名称、说明、参数），"
        "用于在工具较多时快速定位要调用的工具。",
        ["搜索工具", "查找工具", "tool search"],
    ),
    "NotebookEdit": (
        "编辑 Jupyter .ipynb 文件的 cell：replace / insert / delete（按 cell_id 或 cell_number 定位，需先 Read）。",
        ["notebook", "jupyter", "ipynb", "编辑单元格"],
    ),
    "LSP": (
        "通过语言服务器查询代码：goToDefinition / findReferences / hover / documentSymbol / "
        "workspaceSymbol / goToImplementation / prepareCallHierarchy / incomingCalls / outgoingCalls。",
        ["lsp", "定义跳转", "引用", "符号", "诊断"],
    ),
    "EnterWorktree": (
        "在当前 Git 仓库创建并切换到新的 worktree（分支 worktree-<name>），"
        "后续文件与命令工具都在该 worktree 中工作。",
        ["worktree", "工作树", "隔离开发", "git worktree"],
    ),
    "ExitWorktree": (
        "退出 worktree 会话并恢复原工作目录；action=keep 保留 worktree 与分支，action=remove 移除。",
        ["退出 worktree", "移除 worktree"],
    ),
    "CronCreate": (
        "创建进程内定时任务（5 段 cron 表达式或 @hourly/@daily 等别名），到期时执行 prompt；"
        "返回任务 ID 与下一次触发时间。",
        ["定时任务", "cron", "计划任务"],
    ),
    "CronDelete": (
        "删除指定 ID 的定时任务。",
        ["删除定时任务", "cron delete"],
    ),
    "CronList": (
        "列出当前已登记的定时任务及其下次触发时间与最近执行结果。",
        ["定时任务列表", "cron list"],
    ),
    "Monitor": (
        "监视后台 Shell 输出或文件内容：pattern 匹配到行、进程结束或超时后返回匹配行/末尾片段；"
        "用于等待服务就绪或日志出现关键字。",
        ["监控", "监视日志", "等待输出", "monitor"],
    ),
    "Workflow": (
        "执行内联 DAG 工作流：steps 中的 tool 步骤调用已注册工具、agent 步骤启动子代理，"
        "支持 depends_on 依赖并行执行与 {{steps.<id>.result}} 传参，返回各步骤结果 JSON。",
        ["工作流", "workflow", "编排", "批处理"],
    ),
    "Artifact": (
        "发布 / 检索本地产物（html / markdown / svg / text / json）：create 写到 artifacts 目录并返回 ID 与 file:// 地址，"
        "list 列出全部，get 读取指定产物内容。",
        ["产物", "artifact", "报告", "页面"],
    ),
}


def register_advanced_tools(registry: Any, state: _BuiltinState) -> list[str]:
    """把扩展内置工具注册到 registry（由 register_builtin_tools 调用）。"""
    handlers: dict[str, Callable[..., str]] = {
        "Agent": _tool_agent,
        "EnterPlanMode": _tool_enter_plan_mode,
        "ExitPlanMode": _tool_exit_plan_mode,
        "ToolSearch": _tool_tool_search,
        "NotebookEdit": _tool_notebook_edit,
        "LSP": _tool_lsp,
        "EnterWorktree": _tool_enter_worktree,
        "ExitWorktree": _tool_exit_worktree,
        "CronCreate": _tool_cron_create,
        "CronDelete": _tool_cron_delete,
        "CronList": _tool_cron_list,
        "Monitor": _tool_monitor,
        "Workflow": _tool_workflow,
        "Artifact": _tool_artifact,
    }
    tool_timeouts = {
        "Agent": 900.0,
        "Workflow": 900.0,
        "Monitor": 320.0,
        "LSP": 60.0,
    }
    registered: list[str] = []
    for name in ADVANCED_TOOL_NAMES:
        handler = handlers[name]

        def _make(fn: Callable[..., str]):
            def _call(**kwargs: Any) -> str:
                return fn(state, **kwargs)
            return _call

        description, keywords = _ADVANCED_META[name]
        registry.register(
            name,
            description,
            _make(handler),
            parameters=_ADVANCED_SCHEMAS[name],
            keywords=list(keywords),
            timeout=tool_timeouts.get(name, 0.0),
        )
        registered.append(name)
    return registered
