"""ListDir：生成有深度限制的目录树，不依赖外部命令。

跳过名称以点开头的隐藏项，使输出聚焦于项目文件。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import safe_resolve


class ListDirTool(BaseTool):
    """只读地列出有限深度的目录内容。"""

    name = "ListDir"
    description = (
        "List the contents of a directory up to 2 levels deep. "
        "Shows files and subdirectories with type indicators. "
        "Hidden files (starting with '.') are excluded."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory path to list (default: working directory).",
            },
        },
        "required": [],
    }
    is_read_only = True

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """生成目录树文本。

        input_data.path 可指定目录，否则使用 working_dir；返回带缩进的列表，目录名后附 /。
        """
        dir_path = working_dir
        if input_data.get("path"):
            dir_path = safe_resolve(input_data["path"], working_dir)

        if not dir_path.is_dir():
            return ToolResult(f"Not a directory: {dir_path}", is_error=True)

        lines: list[str] = []
        self._list_recursive(dir_path, lines, depth=0, max_depth=2)
        if not lines:
            return ToolResult("(empty directory)")
        return ToolResult("\n".join(lines[:500]))

    # ------------------------------------------------------------------
    # 递归辅助函数
    # ------------------------------------------------------------------

    def _list_recursive(
        self,
        current: Path,
        lines: list[str],
        depth: int,
        max_depth: int,
    ) -> None:
        """递归列出 current，深度由 max_depth 限制，结果追加到共享 lines。

        达到行数上限后提前停止。目录读取出现 OSError（如权限、竞争删除、Windows 联接点或 UNC 路径问题）时跳过该子树，保留其他结果。
        """
        if depth > max_depth or len(lines) > 500:
            return
        try:
            items = sorted(current.iterdir())
        except OSError:
            return
        for item in items:
            if item.name.startswith("."):
                continue  # 跳过隐藏项
            indent = "  " * depth
            try:
                is_dir = item.is_dir()
            except OSError:
                is_dir = False
            if is_dir:
                lines.append(f"{indent}{item.name}/")
                self._list_recursive(item, lines, depth + 1, max_depth)
            else:
                lines.append(f"{indent}{item.name}")
