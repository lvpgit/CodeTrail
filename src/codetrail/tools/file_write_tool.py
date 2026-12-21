"""Write：创建或覆盖整个文件，并自动创建父目录。

适用于新文件或整体替换；局部修改已有文件应使用 Edit。
"""

from __future__ import annotations

import os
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
        """写入整个文件，返回行数，并区分内容变化和原样覆盖。

        返回包含写入行数的确认文本；文件操作失败时返回错误结果。
        """
        path = safe_resolve(input_data["path"], working_dir)
        content: str = input_data["content"]

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # 与 write_text 默认的换行转换保持一致，避免 Windows 上反复写入同一文本被算作修复。
            payload = content.replace("\n", os.linesep).encode("utf-8")
            try:
                changed = path.stat().st_size != len(payload) or path.read_bytes() != payload
            except FileNotFoundError:
                changed = True
            except OSError:
                # 只有写权限时仍允许覆盖文件，但无法证明内容变过。
                changed = None
            path.write_bytes(payload)
            line_count = content.count("\n") + (
                1 if content and not content.endswith("\n") else 0
            )
            return ToolResult(f"Wrote {line_count} lines to {path}", changed=changed)
        except OSError as exc:
            return ToolResult(f"Write failed: {exc}", is_error=True)
