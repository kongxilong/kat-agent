#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库查询日志查看器（JSONL）
- 左侧：按顺序列出每条日志（时间、类型、op、SQL 摘要、耗时、行数、错误）
- 右侧：可折叠的 JSON 树，点击任意节点可在下方查看完整内容
- 支持按类型 / 会话 / 关键字过滤，支持 db_query_before 与 db_query_result 配对跳转
- 只依赖 Python 标准库（tkinter）

用法：
    python3 数据库查询日志查看器.py [日志文件.jsonl]
    python3 数据库查询日志查看器.py --check 日志文件.jsonl   # 不开窗口，只打印统计
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except Exception:  # pragma: no cover
    tk = None  # type: ignore


# ---------- 与界面无关的解析逻辑（可单独测试） ----------

def load_records(path: str):
    """逐行解析 jsonl，返回 (records, bad_lines)。"""
    records = []
    bad = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                bad += 1
                records.append({"_line": lineno, "_ok": False, "_raw": line[:500]})
                continue
            if not isinstance(obj, dict):
                obj = {"_value": obj}
            obj["_line"] = lineno
            obj["_ok"] = True
            records.append(obj)
    return records, bad


def _short(v: Any, n: int = 90) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        s = json.dumps(v, ensure_ascii=False)
    else:
        s = str(v)
    s = s.replace("\n", " ").replace("\r", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def build_pairs(records):
    """query_id -> {'before': index, 'result': index}，按出现顺序配对。"""
    pairs: dict[str, dict] = {}
    for i, r in enumerate(records):
        if not r.get("_ok"):
            continue
        qid = r.get("query_id")
        if not qid:
            continue
        kind = r.get("kind") or ""
        p = pairs.setdefault(qid, {})
        if kind.endswith("before") and "before" not in p:
            p["before"] = i
        elif kind.endswith("result") and "result" not in p:
            p["result"] = i
    return pairs


def filter_records(records, kind_filter="全部", session_filter="全部", keyword=""):
    kw = keyword.strip().lower()
    out = []
    for i, r in enumerate(records):
        if r.get("_ok"):
            kind = r.get("kind", "")
            sess = r.get("session_id", "") or ""
        else:
            kind, sess = "解析失败", ""
        if kind_filter != "全部" and kind != kind_filter:
            continue
        if session_filter != "全部" and sess != session_filter:
            continue
        if kw:
            hay = json.dumps(r, ensure_ascii=False).lower()
            if kw not in hay:
                continue
        out.append(i)
    return out


def summary_text(records, pairs):
    """--check 模式输出的统计。"""
    from collections import Counter

    c = Counter(r.get("kind", "解析失败") if r.get("_ok") else "解析失败" for r in records)
    lines = [f"总行数: {len(records)}", "类型分布:"]
    for k, v in c.most_common():
        lines.append(f"  - {k}: {v}")
    complete = sum(1 for p in pairs.values() if "before" in p and "result" in p)
    lines.append(f"配对完整: {complete} / {len(pairs)}")
    ops = Counter(r.get("op", "") for r in records if r.get("_ok") and r.get("op"))
    if ops:
        lines.append("操作类型: " + ", ".join(f"{k}={v}" for k, v in ops.most_common()))
    return "\n".join(lines)


# ---------- 界面 ----------

PREVIEW_LIMIT = 1000


def _value_preview(v: Any) -> str:
    if isinstance(v, dict):
        return f"{{…}}  {len(v)} 个字段"
    if isinstance(v, list):
        return f"[…]  {len(v)} 项"
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        s = v.replace("\n", "\\n").replace("\r", "")
        if len(s) > PREVIEW_LIMIT:
            return s[:PREVIEW_LIMIT] + f"…（共 {len(v)} 字符）"
        return s
    return repr(v)


class JsonTree(ttk.Frame):
    """惰性展开的 JSON 树。"""

    def __init__(self, master, on_select_full=None):
        super().__init__(master)
        self.on_select_full = on_select_full
        self._nodes: dict[str, list] = {}  # iid -> [value, loaded]
        self._seq = 0

        self.tree = ttk.Treeview(self, columns=("value",), show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="字段", anchor="w")
        self.tree.heading("value", text="值", anchor="w")
        self.tree.column("#0", width=220, minwidth=120, stretch=False)
        self.tree.column("value", width=520, minwidth=200, stretch=True)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.tree.bind("<<TreeviewOpen>>", self._on_open)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.tag_configure("key", foreground="#1a4d8f")

    def clear(self):
        for i in self.tree.get_children(""):
            self.tree.delete(i)
        self._nodes.clear()
        self._seq = 0

    def show(self, obj: Any):
        self.clear()
        if isinstance(obj, dict):
            for k, v in obj.items():
                self._add("", str(k), v)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                self._add("", f"[{i}]", v)
        else:
            self._add("", "值", obj)

    def _add(self, parent: str, key: str, value: Any) -> str:
        self._seq += 1
        iid = f"n{self._seq}"
        self.tree.insert(parent, "end", iid=iid, text=key, values=(_value_preview(value),))
        self._nodes[iid] = [value, False]
        if isinstance(value, (dict, list)):
            # 占位子节点，保证出现可展开箭头
            self.tree.insert(iid, "end", iid=f"{iid}_ph", text="…", values=("",))
            self._nodes.setdefault(f"{iid}_ph", [None, True])
        return iid

    def _on_open(self, _event=None):
        iid = self.tree.focus()
        info = self._nodes.get(iid)
        if not info:
            return
        value, loaded = info
        if loaded:
            return
        info[1] = True
        for ch in self.tree.get_children(iid):
            self.tree.delete(ch)
            self._nodes.pop(ch, None)
        if isinstance(value, dict):
            for k, v in value.items():
                self._add(iid, str(k), v)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                self._add(iid, f"[{i}]", v)

    def _on_select(self, _event=None):
        iid = self.tree.focus()
        if iid in self._nodes and self.on_select_full:
            self.on_select_full(self._nodes[iid][0])

    def expand_all(self):
        def walk(iid):
            info = self._nodes.get(iid)
            if info and isinstance(info[0], (dict, list)):
                self.tree.item(iid, open=True)
                self.tree.focus(iid)
                self._on_open()
                for ch in list(self.tree.get_children(iid))[:200]:
                    walk(ch)

        for top in self.tree.get_children(""):
            walk(top)

    def collapse_all(self):
        def walk(iid):
            for ch in self.tree.get_children(iid):
                walk(ch)
            self.tree.item(iid, open=False)

        for top in self.tree.get_children(""):
            walk(top)


class App(tk.Tk):
    COLS = ("line", "time", "kind", "op", "sql", "duration", "rows", "pair")
    HEADS = {
        "line": "#",
        "time": "时间",
        "kind": "类型",
        "op": "操作",
        "sql": "SQL / 摘要",
        "duration": "耗时 ms",
        "rows": "行数",
        "pair": "配对",
    }
    WIDTHS = {"line": 50, "time": 130, "kind": 150, "op": 60, "sql": 420,
              "duration": 70, "rows": 50, "pair": 70}

    def __init__(self, path: str | None = None):
        super().__init__()
        self.title("数据库查询日志查看器")
        self.geometry("1500x900")
        self.minsize(1100, 650)

        self.records: list[dict] = []
        self.pairs: dict[str, dict] = {}
        self.visible: list[int] = []
        self.bad = 0
        self.path: str | None = None

        self._build_menu()
        self._build_toolbar()
        self._build_body()
        self._build_statusbar()

        self.bind_all("<Command-o>", lambda e: self.open_file())
        self.bind_all("<Command-f>", lambda e: self.search_entry.focus_set())

        if path:
            self.load_file(path)

    # ---------- 构建界面 ----------
    def _build_menu(self):
        m = tk.Menu(self)
        fm = tk.Menu(m, tearoff=0)
        fm.add_command(label="打开日志…", accelerator="Cmd+O", command=self.open_file)
        fm.add_command(label="重新加载", command=self.reload)
        fm.add_separator()
        fm.add_command(label="退出", command=self.destroy)
        m.add_cascade(label="文件", menu=fm)
        self.config(menu=m)

    def _build_toolbar(self):
        bar = ttk.Frame(self, padding=(10, 8))
        bar.pack(fill="x")

        ttk.Label(bar, text="类型").pack(side="left")
        self.kind_var = tk.StringVar(value="全部")
        self.kind_box = ttk.Combobox(bar, textvariable=self.kind_var, width=16, state="readonly",
                                     values=["全部"])
        self.kind_box.pack(side="left", padx=(4, 12))
        self.kind_box.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        ttk.Label(bar, text="会话").pack(side="left")
        self.sess_var = tk.StringVar(value="全部")
        self.sess_box = ttk.Combobox(bar, textvariable=self.sess_var, width=28, state="readonly",
                                     values=["全部"])
        self.sess_box.pack(side="left", padx=(4, 12))
        self.sess_box.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        ttk.Label(bar, text="搜索").pack(side="left")
        self.kw_var = tk.StringVar()
        self.search_entry = ttk.Entry(bar, textvariable=self.kw_var, width=32)
        self.search_entry.pack(side="left", padx=(4, 4))
        self.search_entry.bind("<KeyRelease>", lambda e: self.refresh())

        ttk.Button(bar, text="清空", width=6, command=self._clear_filters).pack(side="left", padx=4)

        ttk.Button(bar, text="打开日志…", command=self.open_file).pack(side="right")
        self.file_label = ttk.Label(bar, text="未打开文件", foreground="#666")
        self.file_label.pack(side="right", padx=10)

    def _build_body(self):
        paned = ttk.Panedwindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # 左侧列表
        left = ttk.Frame(paned)
        self.list = ttk.Treeview(left, columns=self.COLS, show="headings", selectmode="browse")
        for c in self.COLS:
            self.list.heading(c, text=self.HEADS[c])
            self.list.column(c, width=self.WIDTHS[c], anchor="w" if c in ("sql", "kind") else "center",
                             stretch=(c == "sql"))
        self.list.column("sql", stretch=True)
        vsb = ttk.Scrollbar(left, orient="vertical", command=self.list.yview)
        self.list.configure(yscrollcommand=vsb.set)
        self.list.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.list.tag_configure("odd", background="#f5f7fa")
        self.list.tag_configure("result", foreground="#1f6f43")
        self.list.tag_configure("err", foreground="#b3261e")
        self.list.bind("<<TreeviewSelect>>", self._on_select_row)
        self.list.bind("<Double-1>", self._on_double_click)
        paned.add(left, weight=3)

        # 右侧：配对信息 + JSON 树 + 完整内容
        right = ttk.Frame(paned)
        right.rowconfigure(1, weight=3)
        right.rowconfigure(2, weight=2)
        right.columnconfigure(0, weight=1)

        self.pair_label = ttk.Label(right, text="选择左侧一条日志查看详情", padding=(4, 6),
                                    justify="left", anchor="w")
        self.pair_label.grid(row=0, column=0, sticky="ew")

        self.jsontree = JsonTree(right, on_select_full=self._show_full)
        self.jsontree.grid(row=1, column=0, sticky="nsew")

        full_frame = ttk.LabelFrame(right, text="完整内容（选中节点）", padding=4)
        full_frame.grid(row=2, column=0, sticky="nsew", pady=(6, 0))
        full_frame.rowconfigure(0, weight=1)
        full_frame.columnconfigure(0, weight=1)
        self.full_text = tk.Text(full_frame, wrap="word", height=8, font=("Menlo", 11))
        fvsb = ttk.Scrollbar(full_frame, orient="vertical", command=self.full_text.yview)
        self.full_text.configure(yscrollcommand=fvsb.set)
        self.full_text.grid(row=0, column=0, sticky="nsew")
        fvsb.grid(row=0, column=1, sticky="ns")
        self.full_text.configure(state="disabled")

        paned.add(right, weight=4)

    def _build_statusbar(self):
        self.status = ttk.Label(self, text="", padding=(10, 4), anchor="w", foreground="#444")
        self.status.pack(fill="x")

    # ---------- 文件加载 ----------
    def open_file(self):
        p = filedialog.askopenfilename(
            title="选择 JSONL 日志文件",
            filetypes=[("JSONL 日志", "*.jsonl *.json *.log"), ("所有文件", "*.*")],
        )
        if p:
            self.load_file(p)

    def reload(self):
        if self.path:
            self.load_file(self.path)

    def load_file(self, path: str):
        try:
            records, bad = load_records(path)
        except Exception as e:
            messagebox.showerror("打开失败", f"{path}\n{e}")
            return
        self.path = path
        self.records = records
        self.bad = bad
        self.pairs = build_pairs(records)

        kinds = sorted({(r.get("kind") or "解析失败") if r.get("_ok") else "解析失败"
                        for r in records})
        sessions = sorted({r.get("session_id") for r in records
                           if r.get("_ok") and r.get("session_id")})
        self.kind_box["values"] = ["全部"] + kinds
        self.sess_box["values"] = ["全部"] + sessions
        self.kind_var.set("全部")
        self.sess_var.set("全部")
        self.kw_var.set("")

        self.file_label.configure(text=os.path.basename(path))
        self.title(f"数据库查询日志查看器 - {os.path.basename(path)}")
        self.refresh()

    def _clear_filters(self):
        self.kind_var.set("全部")
        self.sess_var.set("全部")
        self.kw_var.set("")
        self.refresh()

    # ---------- 列表渲染 ----------
    def refresh(self):
        self.list.delete(*self.list.get_children())
        self.visible = filter_records(self.records, self.kind_var.get(),
                                      self.sess_var.get(), self.kw_var.get())
        for pos, idx in enumerate(self.visible):
            r = self.records[idx]
            tags = ["odd"] if pos % 2 else []
            if not r.get("_ok"):
                iid = f"r{idx}"
                self.list.insert("", "end", iid=iid, values=(
                    r["_line"], "", "解析失败", "", r.get("_raw", "")[:200], "", "", ""), tags=("err",))
                continue

            kind = r.get("kind", "")
            sql = r.get("sql") or _short(r.get("params"), 60) or _short(r.get("rows"), 60)
            dur = r.get("duration_ms", "")
            rows = ""
            if "rows" in r and isinstance(r.get("rows"), list):
                rows = r.get("row_count", len(r["rows"]))
            err = r.get("error") or ""
            if err:
                tags.append("err")
            if kind.endswith("result"):
                tags.append("result")
            pair = self.pairs.get(r.get("query_id") or "", {})
            pair_note = ""
            other = None
            if kind.endswith("before"):
                other = pair.get("result")
            elif kind.endswith("result"):
                other = pair.get("before")
            if other is not None:
                pair_note = f"↔ 第{self.records[other].get('_line', other + 1)}行"

            if err:
                sql = f"[错误] {err}"
            self.list.insert("", "end", iid=f"r{idx}", values=(
                r.get("_line", idx + 1),
                str(r.get("time", ""))[11:23] if r.get("time") else "",
                kind,
                r.get("op", ""),
                _short(sql, 160),
                f"{dur:.2f}" if isinstance(dur, (int, float)) else dur,
                rows,
                pair_note,
            ), tags=tuple(tags))

        self._update_status()

    def _update_status(self):
        self.status.configure(
            text=f"共 {len(self.records)} 行 ｜ 当前显示 {len(self.visible)} 行 ｜ "
                 f"配对 {sum(1 for p in self.pairs.values() if 'before' in p and 'result' in p)} 组 ｜ "
                 f"解析失败 {self.bad} 行 ｜ 双击左侧行可跳到配对记录"
        )

    # ---------- 选中与详情 ----------
    def _current_index(self):
        sel = self.list.selection()
        if not sel:
            return None
        return int(sel[0][1:])

    def _on_select_row(self, _e=None):
        idx = self._current_index()
        if idx is None:
            return
        r = self.records[idx]
        self.jsontree.show(r)
        self._show_pair_info(r)
        self._show_full(r)

    def _on_double_click(self, _e=None):
        idx = self._current_index()
        if idx is None:
            return
        r = self.records[idx]
        qid = r.get("query_id")
        p = self.pairs.get(qid) if qid else None
        if not p:
            return
        target = p.get("result") if (r.get("kind") or "").endswith("before") else p.get("before")
        if target is None:
            return
        iid = f"r{target}"
        if self.list.exists(iid):
            self.list.selection_set(iid)
            self.list.see(iid)

    def _show_pair_info(self, r: dict):
        qid = r.get("query_id")
        p = self.pairs.get(qid) if qid else None
        if not p or "before" not in p or "result" not in p:
            self.pair_label.configure(text=f"query_id: {qid or '-'}（未找到配对记录）")
            return
        b = self.records[p["before"]]
        res = self.records[p["result"]]
        self.pair_label.configure(
            text=f"query_id {qid} ｜ {b.get('op', '')} ｜ 发起: 第{b.get('_line')}行 {b.get('time', '')} ｜ "
                 f"结果: 第{res.get('_line')}行 ｜ 耗时 {res.get('duration_ms', '-')} ms ｜ "
                 f"返回 {res.get('row_count', '-')} 行 ｜ 错误: {res.get('error') or '无'}"
        )

    def _show_full(self, value: Any):
        if isinstance(value, str):
            text = value
        else:
            try:
                text = json.dumps(value, ensure_ascii=False, indent=2)
            except Exception:
                text = repr(value)
        self.full_text.configure(state="normal")
        self.full_text.delete("1.0", "end")
        self.full_text.insert("1.0", text)
        self.full_text.configure(state="disabled")


def main(argv):
    if tk is None:
        print("当前 Python 没有 tkinter，无法启动图形界面。")
        return 2
    args = [a for a in argv[1:] if not a.startswith("--")]
    if "--check" in argv[1:]:
        if not args:
            print("用法: python3 数据库查询日志查看器.py --check 日志文件.jsonl")
            return 2
        records, bad = load_records(args[0])
        pairs = build_pairs(records)
        print(summary_text(records, pairs))
        print(f"解析失败: {bad}")
        return 0
    path = args[0] if args else None
    if path and not os.path.exists(path):
        print(f"文件不存在: {path}")
        return 2
    App(path).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
