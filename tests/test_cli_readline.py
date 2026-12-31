"""交互终端 Tab 补全的回归测试。

背景：macOS 自带 readline 实为 libedit。
1. ``parse_and_bind("tab: complete")`` 是 GNU 语法，libedit 不认，Tab 会作为字面 ``\\t`` 插入行内，
   退格先删掉这个看不见的 Tab，表现为“输入的字符删不掉”；
2. libedit 把 ``/`` 视为分词符，completer 收到的 ``text`` 是 ``"he"`` 而非 ``"/he"``，
   导致原实现 ``text.startswith("/")`` 永远不匹配。
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

from src.agentic import cli as agentic_cli


class _FakeReadline:
    def __init__(self, doc: str, *, buf: str = "", beg: int = 0, end: int = 0) -> None:
        self.__doc__ = doc
        self._buf, self._beg, self._end = buf, beg, end
        self.binds: list[str] = []
        self.completer = None
        self.history_length = None

    def get_line_buffer(self) -> str:
        return self._buf

    def get_begidx(self) -> int:
        return self._beg

    def get_endidx(self) -> int:
        return self._end

    def set_completer(self, fn) -> None:
        self.completer = fn

    def parse_and_bind(self, spec: str) -> None:
        self.binds.append(spec)

    def set_history_length(self, n: int) -> None:
        self.history_length = n


NAMES = ["/help", "/model", "/logs", "/mcp"]


def test_is_libedit_detection() -> None:
    assert agentic_cli._is_libedit(
        SimpleNamespace(__doc__="Importing this module enables command line editing using libedit readline.")
    )
    assert not agentic_cli._is_libedit(
        SimpleNamespace(__doc__="Importing this module enables command line editing using GNU readline.")
    )
    assert not agentic_cli._is_libedit(SimpleNamespace(__doc__=None))


def test_completer_gnu_readline_keeps_full_slash_prefix() -> None:
    fake = _FakeReadline("GNU readline", buf="/he", beg=0, end=3)
    complete = agentic_cli._build_completer(NAMES, fake)

    assert complete("/he", 0) == "/help "
    assert complete("/he", 1) is None


def test_completer_libedit_returns_replacement_for_word_after_slash() -> None:
    # libedit 把 "/" 当分词符：text="he"，beg=1
    fake = _FakeReadline("libedit readline", buf="/he", beg=1, end=3)
    complete = agentic_cli._build_completer(NAMES, fake)

    # 返回值只替换 [beg, end)，不能带前导 "/"（否则会变成 "//help "）
    assert complete("he", 0) == "help "
    assert complete("he", 1) is None


def test_completer_handles_bare_slash_and_non_command_text() -> None:
    fake = _FakeReadline("libedit readline", buf="/", beg=1, end=1)
    complete = agentic_cli._build_completer(NAMES, fake)
    assert complete("", 0) == "help "
    assert complete("", 3) == "mcp "

    fake = _FakeReadline("libedit readline", buf="nihao", beg=0, end=5)
    complete = agentic_cli._build_completer(NAMES, fake)
    # 非 "/" 开头不补全，也不应抛错（否则会打断行编辑）
    assert complete("nihao", 0) is None
    # 参数阶段（已出现空格）不补全
    fake2 = _FakeReadline("libedit readline", buf="/help arg", beg=6, end=9)
    assert agentic_cli._build_completer(NAMES, fake2)("/help arg", 0) is None


def _init_with(monkeypatch, fake: _FakeReadline) -> _FakeReadline:
    monkeypatch.setitem(sys.modules, "readline", fake)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    agentic_cli._init_input_support()
    return fake


def test_init_input_support_binds_rl_complete_on_libedit(monkeypatch) -> None:
    fake = _init_with(monkeypatch, _FakeReadline("Importing ... using libedit readline."))
    # 必须使用 libedit 认识的绑定语法，否则 Tab 会插入字面 \t
    assert fake.binds == ["bind ^I rl_complete"]
    assert fake.completer is not None
    assert fake.history_length == 1000


def test_init_input_support_uses_gnu_syntax_on_gnu_readline(monkeypatch) -> None:
    fake = _init_with(monkeypatch, _FakeReadline("Importing ... using GNU readline."))
    assert fake.binds == ["tab: complete"]


def test_init_input_support_skips_when_not_tty(monkeypatch) -> None:
    fake = _FakeReadline("libedit readline")
    monkeypatch.setitem(sys.modules, "readline", fake)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    agentic_cli._init_input_support()
    assert fake.binds == [] and fake.completer is None
