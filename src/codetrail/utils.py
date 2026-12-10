"""通用辅助函数：文件操作、Git 上下文、项目类型识别和异步调度。

本模块避免对项目其他模块产生循环依赖。文件工具提供路径解析、二进制检测、编码回退及输出截断；Git 辅助函数失败时返回空值；项目类型根据标志文件推断；AGENTS.md 从当前目录向祖先收集；异步辅助函数提供线程池调用和有界并发。
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger("codetrail")


# ============================================================================
# 文件辅助函数
# ============================================================================

MAX_RESULT_CHARS: int = 100_000
"""单个工具结果允许的最大字符数；超出后截断，并附加提示告知模型。"""


def safe_resolve(path_str: str, working_dir: Path) -> Path:
    """将 path_str 转为绝对 Path，相对路径以 working_dir 为基准。

    调用 Path.resolve 解析路径，但不限制目录边界，也不提供 chroot 或沙箱；工具使用当前用户的文件系统权限。
    """
    p = Path(path_str)
    if not p.is_absolute():
        p = working_dir / p
    return p.resolve()


def is_binary(path: Path, chunk_size: int = 8192) -> bool:
    """通过前 chunk_size 字节中是否含空字节判断 path 是否可能是二进制文件。

    返回布尔值；这是一种启发式检测，读取失败时返回 False。
    """
    try:
        data = path.read_bytes()[:chunk_size]
        return b"\x00" in data
    except OSError:
        return False


def read_text_safe(path: Path, encoding: str = "utf-8") -> str:
    """读取 path 的文本，优先使用 encoding；发生 UnicodeDecodeError 时回退 latin-1，返回字符串。"""
    try:
        return path.read_text(encoding=encoding)
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def truncate_output(text: str, max_chars: int = MAX_RESULT_CHARS) -> str:
    """text 超过 max_chars 时截断并附提示；否则原样返回。"""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated — {len(text)} chars total]"


# ============================================================================
# Git 上下文辅助函数
# ============================================================================

def _run_git(*args: str, cwd: Path | None = None) -> str:
    """运行 git 命令并返回去除首尾空白的 stdout。

    args 为命令参数，cwd 为工作目录。显式以 UTF-8 解码，避免 Windows 默认 GBK
    导致 subprocess 读取线程报错；异常字节替换显示。命令失败时返回空字符串。
    """
    try:
        result = subprocess.run(
            ["git", "--no-pager", "-c", "i18n.logOutputEncoding=utf-8", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd or Path.cwd(),
            timeout=10,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def git_branch(cwd: Path | None = None) -> str:
    """返回当前 Git 分支名；不在仓库中或查询失败时返回空字符串。"""
    return _run_git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd)


def git_status_short(cwd: Path | None = None) -> str:
    """返回 git status --short 的输出；失败时返回空字符串。"""
    return _run_git("status", "--short", cwd=cwd)


def git_recent_commits(cwd: Path | None = None, n: int = 5) -> str:
    """以单行摘要返回最近 n 次提交。"""
    return _run_git("log", "--oneline", f"-{n}", cwd=cwd)


def git_repo_root(cwd: Path | None = None) -> str | None:
    """返回 Git 仓库根目录；不在仓库中时返回 None。"""
    root = _run_git("rev-parse", "--show-toplevel", cwd=cwd)
    return root or None


def collect_git_context(cwd: Path) -> str:
    """汇总 cwd 的 Git 根目录、分支、状态及近期提交，供系统提示词使用。

    不在仓库中时返回 Not a git repository.。
    """
    root = git_repo_root(cwd)
    if not root:
        return "Not a git repository."
    branch = git_branch(cwd) or "(detached)"
    status = git_status_short(cwd) or "(clean)"
    commits = git_recent_commits(cwd)
    parts = [
        f"Git root : {root}",
        f"Branch   : {branch}",
        f"Status   :\n{status}",
    ]
    if commits:
        parts.append(f"Recent   :\n{commits}")
    return "\n".join(parts)


# ============================================================================
# 项目类型识别
# ============================================================================

_PROJECT_MARKERS: dict[str, str] = {
    "package.json": "Node.js",
    "pyproject.toml": "Python",
    "setup.py": "Python",
    "Cargo.toml": "Rust",
    "go.mod": "Go",
    "pom.xml": "Java/Maven",
    "build.gradle": "Java/Gradle",
    "Makefile": "Make",
    "CMakeLists.txt": "C/C++ (CMake)",
}
"""项目标志文件名到项目类型名称的映射。"""


def detect_project_type(cwd: Path) -> str:
    """扫描 cwd 顶层标志文件，推断项目类型。

    返回逗号分隔的类型名，如 Python, Node.js；没有匹配标志时返回 Unknown。
    """
    found: list[str] = []
    for marker, label in _PROJECT_MARKERS.items():
        if (cwd / marker).exists():
            found.append(label)
    return ", ".join(found) if found else "Unknown"


# ============================================================================
# AGENTS.md 规则加载
# ============================================================================

def load_agents_md(cwd: Path) -> str:
    """从 cwd 向祖先目录收集 AGENTS.md，作为用户提供的规则文本。

    更高层目录内容排在前面；返回拼接文本，未找到时返回空字符串。不会向下扫描子目录。
    """
    parts: list[str] = []
    current = cwd.resolve()
    visited: set[Path] = set()
    while current not in visited:
        visited.add(current)
        md_path = current / "AGENTS.md"
        if md_path.is_file():
            try:
                content = md_path.read_text(encoding="utf-8")
                parts.append(f"# From {md_path}\n{content}")
            except OSError:
                pass
        parent = current.parent
        if parent == current:
            break  # 已到文件系统根目录
        current = parent
    # 反转顺序，使更高层目录内容排在前面。
    return "\n\n".join(reversed(parts))


# ============================================================================
# 异步辅助函数
# ============================================================================

async def run_in_executor(func: Any, *args: Any) -> Any:
    """在线程池执行同步 func(*args)，避免 input 等阻塞调用占用事件循环，返回该函数的结果。"""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, func, *args)


async def gather_with_limit(
    coros: Sequence[Any],
    limit: int = 8,
) -> list[Any]:
    """用信号量限制并发运行的协程数量。

    coros 为可等待对象序列，limit 为并发上限；返回结果顺序与输入一致。
    """
    sem = asyncio.Semaphore(limit)

    async def _wrap(coro: Any) -> Any:
        async with sem:
            return await coro

    return await asyncio.gather(*[_wrap(c) for c in coros])
