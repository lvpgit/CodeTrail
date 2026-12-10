"""Glob：使用 pathlib.Path.glob 匹配路径，无需外部命令，最多返回 200 项。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import safe_resolve


class GlobTool(BaseTool):
    """按 glob 模式查找路径，例如 **/*.py 或 src/**/*.ts；不修改文件系统。"""

    name = "Glob"
    description = (
        "Find files by glob pattern (e.g. '**/*.py', 'src/**/*.ts'). "
        "Returns matching file paths relative to the working directory. "
        "Maximum 200 results returned."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern (e.g. '**/*.py').",
            },
            "path": {
                "type": "string",
                "description": "Directory to search in (default: working directory).",
            },
        },
        "required": ["pattern"],
    }
    is_read_only = True

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """枚举匹配 input_data.pattern 的路径，可选 path 指定目录。

        working_dir 为默认目录和相对路径基准；返回以换行分隔的路径列表。
        """
        pattern: str = input_data["pattern"]
        search_dir = working_dir
        if input_data.get("path"):
            search_dir = safe_resolve(input_data["path"], working_dir)

        try:
            matches = sorted(search_dir.glob(pattern))[:200]
            if not matches:
                return ToolResult("No files matched the pattern.")
            lines: list[str] = []
            for match in matches:
                try:
                    rel = match.relative_to(working_dir)
                except ValueError:
                    rel = match
                lines.append(str(rel))
            return ToolResult("\n".join(lines))
        except Exception as exc:
            return ToolResult(f"Glob error: {exc}", is_error=True)
