"""让模型通过已有的工具调用流程读取选中的 Skill。"""

from pathlib import Path
from typing import ClassVar

from codetrail.core.skills import SkillCatalog, SkillError
from codetrail.tools.base import BaseTool, ToolResult


class LoadSkillTool(BaseTool):
    """只读取一份指南。指南里的命令或其他工具仍须经过正常调度和审核。"""

    name = "LoadSkill"
    description = (
        "Read the instructions for a matching skill from Available Skills. "
        "Pass its exact name, not a file path. This does not execute any steps."
    )
    input_schema: ClassVar[dict] = {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Exact skill name"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    is_read_only = True

    def __init__(self, catalog: SkillCatalog):
        self.catalog = catalog

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        if not isinstance(input_data, dict) or set(input_data) != {"name"}:
            return ToolResult("LoadSkill requires only the name parameter.", is_error=True)
        try:
            return ToolResult(self.catalog.load(input_data["name"]))
        except SkillError as exc:
            return ToolResult(str(exc), is_error=True)
