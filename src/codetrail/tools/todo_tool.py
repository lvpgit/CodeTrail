"""用模型提交的完整清单更新当前会话的任务进度。"""

from pathlib import Path
from typing import ClassVar

from codetrail.planning import MAX_CONTENT, MAX_TODOS, STATUSES, Plan, validate_todos
from codetrail.tools.base import BaseTool, ToolResult
from codetrail.tracing import annotate


class TodoWriteTool(BaseTool):
    """每次替换整份清单。具体工作仍由其他工具执行。"""

    name = "TodoWrite"
    description = (
        "Replace the full session checklist. Include completed and remaining steps. "
        "Use short single-line tasks in the user's language. At most one in_progress. "
        "This records progress only and does not execute tasks."
    )
    input_schema: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_TODOS,
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "minLength": 1, "maxLength": MAX_CONTENT},
                        "status": {"type": "string", "enum": list(STATUSES)},
                    },
                    "required": ["content", "status"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["todos"],
        "additionalProperties": False,
    }

    def __init__(self, plan: Plan):
        self.plan = plan

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        if not isinstance(input_data, dict) or set(input_data) != {"todos"}:
            return ToolResult("TodoWrite requires only the todos parameter.", is_error=True)
        try:
            items = validate_todos(input_data["todos"])
        except ValueError as exc:
            return ToolResult(str(exc), is_error=True)
        if not items:
            return ToolResult("Provide at least one todo.", is_error=True)

        self.plan.todos = items
        completed = self.plan.completed
        running = sum(item["status"] == "in_progress" for item in items)
        # 轨迹只记录数量。模型从下一次请求的计划段读取最新清单。
        annotate(
            total=len(items), completed=completed, in_progress=running,
            pending=len(items) - completed - running,
        )
        return ToolResult(f"Plan updated. {completed}/{len(items)} completed.")
