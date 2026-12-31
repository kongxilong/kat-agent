# 版本 0.1.0.9 更新记录

- **日期**：2026-12-31
- **需求**：修复交互终端输入字符后按 Tab，再退格无法删除字符的问题（macOS 终端下复现）。
- **影响范围**：`src/agentic/cli.py` 的交互输入支持（`_init_input_support`），仅 TTY 下生效。

## 根因

macOS 系统 / 部分 Python 环境里的 `readline` 实际是 **libedit**，与 GNU readline 行为不同：

1. **绑定语法不兼容**：`readline.parse_and_bind("tab: complete")` 是 GNU readline 语法，libedit 无法解析，Tab 根本没有绑定补全函数。于是按 Tab 时，libedit 把 `\t` 当作普通字符插入行内；它不可见只表现为光标后移，之后按退格先删掉的是这个 `\t`，所以用户看到“字符删不掉”。
2. **补全词切分不同**：libedit 把 `/` 当作分词符，completer 回调收到的 `text` 是 `"he"` 而不是 `"/he"`，原实现 `text.startswith("/")` 永远不命中，`/cmd` 补全实际也从未生效。

pty 复现（修复前）：

- 输入 `nihao` + Tab → 行内容为 `'nihao\t'`（长度 6）；
- 再按 5 次退格 → 剩余 `'n'`（`\t` 吃掉了一次退格）；
- 输入 `/he` + Tab → 仍是 `'/he\t'`，未补全。

## 本次修复

- `src/agentic/cli.py`
  - 新增 `_is_libedit(readline_module)`：根据 `readline.__doc__` 区分 libedit / GNU readline。
  - 新增 `_build_completer(names, readline_module)`：统一从 `get_line_buffer() / get_begidx() / get_endidx()` 还原完整前缀，仅补全行首 `/cmd`（出现空格后不补全）；返回值按 `begidx` 截掉已输入部分，兼容 libedit（返回 `help `）与 GNU（返回 `/help `）。
  - `_init_input_support()`：libedit 下改用 `readline.parse_and_bind("bind ^I rl_complete")`，GNU readline 保留 `tab: complete`；其余（历史长度）不变。
- `tests/test_cli_readline.py`（新增，7 用例）：libedit 检测、GNU/libedit 两种 completer 行为、裸 `/` 与非命令/带参数文本、两种绑定选择、非 TTY 跳过。
- `docs/agentic/03-cli-reference.md`：补充交互终端 Tab 补全/历史编辑及 libedit 兼容说明。

## 验证

- pty 复测（真实 `_init_input_support`）：
  - `nihao` + Tab → `'nihao'`（不再插入 `\t`）；再按 5 次退格 → `''`；
  - `/he` + Tab → `'/help '`；`/xyz` + Tab + 3 次退格 → `'/'`。
- 真实 CLI 端到端（pty 启动 `python -m src.agentic.cli --no-session-select --no-spinner`）：输入 `nihao`→Tab→5 退格、`/he`→Tab→退格 6 次 后输入 `exit`，干净退出并输出 `Bye.`。
- 单测：`tests/test_cli_readline.py + tests/test_cli_interactive.py` 12 passed；全量 **108 passed, 6 failed**（6 个为既有真实模型 `deepseek-flash` 与 ragas 版本兼容失败，与本次无关）；`compileall` 通过。
