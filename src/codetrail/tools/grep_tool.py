"""Grep：搜索文件内容中的正则表达式。

优先使用 PATH 中的 ripgrep（rg），遵循其忽略规则；未安装时回退到 Python 正则扫描，最多处理 500 个候选文件。两条路径都支持忽略大小写和 include 模式，但扫描与结果限制并不完全相同。
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import is_binary, read_text_safe, safe_resolve, truncate_output


class GrepTool(BaseTool):
    """只读搜索工具：在文件内容中匹配正则表达式。"""

    name = "Grep"
    description = (
        "Search for a regex pattern in file contents. Uses ripgrep (rg) if "
        "available, otherwise falls back to Python regex search. "
        "Returns matching lines with file paths and line numbers."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for.",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search (default: working directory).",
            },
            "include": {
                "type": "string",
                "description": "Glob pattern to filter files (e.g. '*.py').",
            },
            "case_insensitive": {
                "type": "boolean",
                "description": "Case-insensitive search (default: false).",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of matching lines (default: 100).",
            },
        },
        "required": ["pattern"],
    }
    is_read_only = True

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """搜索 input_data.pattern，优先 rg，不可用时使用 Python 回退实现。

        可选参数有 path、include、case_insensitive 和 max_results；working_dir 用于解析路径。结果以 文件:行号:内容 形式返回。
        """
        pattern: str = input_data["pattern"]
        search_path = working_dir
        if input_data.get("path"):
            search_path = safe_resolve(input_data["path"], working_dir)
        include: str | None = input_data.get("include")
        case_insensitive: bool = input_data.get("case_insensitive", False)
        max_results: int = input_data.get("max_results", 100)

        # 优先尝试 ripgrep。
        rg_result = await self._try_ripgrep(
            pattern, search_path, include, case_insensitive, max_results
        )
        if rg_result is not None:
            return rg_result

        # 回退到纯 Python 正则搜索。
        return await self._python_grep(
            pattern, search_path, include, case_insensitive, max_results
        )

    # ------------------------------------------------------------------
    # ripgrep 执行路径
    # ------------------------------------------------------------------

    async def _try_ripgrep(
        self,
        pattern: str,
        search_path: Path,
        include: str | None,
        case_insensitive: bool,
        max_results: int,
    ) -> ToolResult | None:
        """调用 rg 返回 ToolResult；找不到 rg 时返回 None，由调用方启动 Python 回退搜索。"""
        args = [
            "rg", "--no-heading", "--line-number",
            f"--max-count={max_results}",
        ]
        if case_insensitive:
            args.append("-i")
        if include:
            args.extend(["-g", include])
        args.append(pattern)
        args.append(str(search_path))

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=30
            )

            # rg 的退出码 2 表示正则或参数等错误。
            if proc.returncode == 2:
                return ToolResult(
                    f"Grep error: {stderr.decode(errors='replace')}",
                    is_error=True,
                )
            output = stdout.decode("utf-8", errors="replace").strip()
            if not output:
                return ToolResult("No matches found.")
            return ToolResult(truncate_output(output))

        except FileNotFoundError:
            # 未安装 ripgrep，通知调用方启用回退实现。
            return None
        except asyncio.TimeoutError:
            return ToolResult("Grep timed out", is_error=True)

    # ------------------------------------------------------------------
    # 纯 Python 回退实现
    # ------------------------------------------------------------------

    async def _python_grep(
        self,
        pattern: str,
        search_path: Path,
        include: str | None,
        case_insensitive: bool,
        max_results: int,
    ) -> ToolResult:
        """无需外部依赖的 Python 正则搜索，最多扫描 500 个候选文件以限制工作量。"""
        flags = re.IGNORECASE if case_insensitive else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            return ToolResult(f"Invalid regex: {exc}", is_error=True)

        results: list[str] = []

        if search_path.is_file():
            files = [search_path]
        else:
            glob_pat = include or "**/*"
            files = [f for f in search_path.glob(glob_pat) if f.is_file()]

        for fpath in files[:500]:
            if is_binary(fpath):
                continue
            try:
                text = read_text_safe(fpath)
            except OSError:
                continue
            for line_no, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    try:
                        rel = fpath.relative_to(search_path)
                    except ValueError:
                        rel = fpath
                    results.append(f"{rel}:{line_no}:{line}")
                    if len(results) >= max_results:
                        break
            if len(results) >= max_results:
                break

        if not results:
            return ToolResult("No matches found.")
        return ToolResult(truncate_output("\n".join(results)))
