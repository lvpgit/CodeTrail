"""Write：创建或覆盖整个文件，并自动创建父目录。

适用于新文件或整体替换；局部修改已有文件应使用 Edit。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import safe_resolve


class FileWriteTool(BaseTool):
    """使用给定内容创建或覆盖文件；属于写工具，交互模式通常需要确认。"""

    name = "Write"
    description = (
        "Create a new file or overwrite an existing file with the given content. "
        "Parent directories are created automatically. "
        "Use this for new files; use Edit for modifying existing files."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file.",
            },
            "content": {
                "type": "string",
                "description": "The full file content to write.",
            },
        },
        "required": ["path", "content"],
    }

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """将 input_data 中的 content 写入 path，working_dir 用于解析相对路径。

        返回包含写入行数的确认文本；文件操作失败时返回错误结果。
        """
        path = safe_resolve(input_data["path"], working_dir)
        content: str = input_data["content"]

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            line_count = content.count("\n") + (
                1 if content and not content.endswith("\n") else 0
            )
            return ToolResult(f"Wrote {line_count} lines to {path}")
        except OSError as exc:
            return ToolResult(f"Write failed: {exc}", is_error=True)
