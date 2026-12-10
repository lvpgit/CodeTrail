"""Read：读取文件，可按 start/end 指定行区间。

普通文本附带从 1 开始的行号；目录列出直接子项并以 d/f 标识；二进制文件只报告大小，不返回原始字节。行范围有助于减少无关上下文。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import is_binary, read_text_safe, safe_resolve, truncate_output


class FileReadTool(BaseTool):
    """只读工具：读取文件内容，可限制行范围，不修改文件系统。"""

    name = "Read"
    description = (
        "Read a file from disk. Returns the file content with line numbers. "
        "Use `start` and `end` to read a specific line range. "
        "If the file is binary, reports that instead of returning gibberish. "
        "If the path is a directory, lists its contents."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file.",
            },
            "start": {
                "type": "integer",
                "description": "Start line number (1-based, inclusive).",
            },
            "end": {
                "type": "integer",
                "description": "End line number (1-based, inclusive). Use -1 for EOF.",
            },
        },
        "required": ["path"],
    }
    is_read_only = True

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """读取 input_data 的 path 并返回格式化结果。

        可选 start/end 从 1 开始计数；working_dir 用于相对路径解析。返回带行号文本、目录列表或二进制提示。
        """
        path = safe_resolve(input_data["path"], working_dir)

        if not path.exists():
            return ToolResult(f"File not found: {path}", is_error=True)

        # ---- 目录列表 ----
        if path.is_dir():
            items = sorted(path.iterdir())
            lines = []
            for item in items[:200]:
                prefix = "d " if item.is_dir() else "f "
                lines.append(prefix + item.name)
            return ToolResult("\n".join(lines))

        # ---- 二进制文件检查 ----
        if is_binary(path):
            size = path.stat().st_size
            return ToolResult(f"Binary file ({size} bytes): {path}")

        # ---- 文本读取 ----
        content = read_text_safe(path)
        lines = content.splitlines()

        start = input_data.get("start")
        end = input_data.get("end")

        if start is not None:
            start_idx = max(0, start - 1)
            end_idx = (
                len(lines) if (end is None or end == -1) else min(end, len(lines))
            )
            lines = lines[start_idx:end_idx]
            offset = start_idx
        else:
            offset = 0

        # 添加从 1 开始的行号，便于引用。
        numbered = [
            f"{i + offset + 1:>5}. {line}" for i, line in enumerate(lines)
        ]
        return ToolResult(truncate_output("\n".join(numbered)))
