"""Edit：在已有文件中进行精确字符串替换。

模型提供 old_str 和 new_str；旧文本必须恰好匹配一处，成功后返回统一差异。应先读取文件确认内容；工具检查匹配唯一性，但不会强制验证此前是否读取过文件。
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import read_text_safe, safe_resolve


class FileEditTool(BaseTool):
    """精确替换文件中的一处字符串，包括空白必须一致。

    old_str 未出现或出现多次时返回错误，要求缩小匹配范围。这是写工具，交互模式通常需要用户确认。
    """

    name = "Edit"
    description = (
        "Replace an exact occurrence of `old_str` with `new_str` in a file. "
        "The `old_str` must match the file content EXACTLY (including "
        "whitespace and indentation). Read the file first if unsure. "
        "Only ONE occurrence of old_str must exist in the file. "
        "Returns a unified diff of the change."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute or relative path to the file.",
            },
            "old_str": {
                "type": "string",
                "description": "The exact string to find and replace.",
            },
            "new_str": {
                "type": "string",
                "description": "The replacement string.",
            },
        },
        "required": ["path", "old_str", "new_str"],
    }

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """替换唯一匹配的文本，返回差异，并告诉验证流程内容是否改变。

        working_dir 用于解析相对路径；匹配数不是一时返回错误 ToolResult。
        """
        path = safe_resolve(input_data["path"], working_dir)
        old_str: str = input_data["old_str"]
        new_str: str = input_data["new_str"]

        if not path.is_file():
            return ToolResult(f"File not found: {path}", is_error=True)

        content = read_text_safe(path)
        count = content.count(old_str)

        # ---- 校验匹配唯一性 ----
        if count == 0:
            return ToolResult(
                "old_str not found in file. Read the file first to verify "
                "the exact content (including whitespace).",
                is_error=True,
            )
        if count > 1:
            return ToolResult(
                f"old_str matches {count} locations — must be unique. "
                "Add more surrounding context to make it unique.",
                is_error=True,
            )

        # ---- 应用替换 ----
        new_content = content.replace(old_str, new_str, 1)

        # ---- 生成用于展示的统一差异 ----
        diff_lines = list(difflib.unified_diff(
            content.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=str(path),
            tofile=str(path),
            lineterm="",
        ))
        diff_text = "\n".join(diff_lines[:60])  # 限制差异输出长度

        path.write_text(new_content, encoding="utf-8")
        return ToolResult(f"Applied edit to {path}\n{diff_text}", changed=new_content != content)
