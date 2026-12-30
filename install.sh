# uv（一个用 Rust 写的、极快的 Python 包管理器）搭建 Python 环境
# 同步项目依赖。 如果当前目录下有 pyproject.toml 或 uv.lock 文件，
# uv sync 会根据锁文件精确还原所有依赖到当前环境中。相当于 pip install -r requirements.txt，但更快且保证可复现。
uv sync  
# 创建一个名为 .dynamic_tools_venv 的虚拟环境。
# 这个虚拟环境与系统 Python 隔离，避免安装的包污染全局环境。相当于 python -m venv .dynamic_tools_venv
uv venv .dynamic_tools_venv
# 激活刚才创建的虚拟环境。 
# 激活后，后续的 pip install、python 等命令都会在这个隔离环境中执行，而不是系统全局环境。
source .dynamic_tools_venv/bin/activate
# 安装/升级 Crawl4AI。 Crawl4AI 是一个专为 AI 场景设计的开源爬虫工具，能把网页内容转成 LLM 友好的 Markdown/JSON 格式。
# -U 表示升级到最新版本。这里用的是 uv pip，即 uv 提供的 pip 兼容接口，速度比原生 pip 快 10~100 倍


#uv pip install -U crawl4ai
#uv pip install "crawl4ai==0.8.0" "cryptography==46.0.0"

# Crawl4AI 的初始化命令。 它会：
# 安装/更新 Playwright 所需的浏览器（Chromium 等）
# 执行操作系统级别的检查（如 Linux 缺少的动态库）
# 确认环境已准备好进行爬取
#crawl4ai-setup
# 安装 Playwright 的系统级依赖。 Playwright 驱动的浏览器（如 Chromium）
# 需要一些系统级的动态库（如 libgbm1、libnss3 等）才能运行。这个命令会自动检测并安装这些依赖，尤其在 Linux/CI 环境中非常必要
#playwright install-deps
# 通过系统包管理器安装 Node.js 的包管理器 npm。 -y 表示自动确认，不弹提示。npm 是安装 Node.js 生态工具的前提
#apt install -y npm
# 全局安装 OpenAI Codex CLI。 这是 OpenAI 推出的命令行编程助手工具，-g 表示全局安装，安装后可以在任意目录下通过 codex 命令调用
#npm install -g @openai/codex