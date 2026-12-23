"""用模型提交的完整清单更新当前会话的任务进度。"""

from pathlib import Path
from typing import ClassVar

from codetrail.core.planning import MAX_CONTENT, MAX_TODOS, STATUSES, Plan, validate_todos
from codetrail.core.verification import Verification
from codetrail.session.tracing import annotate
from codetrail.tools.base import BaseTool, ToolResult


class TodoWriteTool(BaseTool):
    """记录模型制定的计划和后续进度。读文件、修改代码和运行测试由其他工具完成。"""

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

    def __init__(self, plan: Plan, verification: Verification | None = None):
        """保存主 Agent 传来的计划和验证记录，后续更新直接作用于同一份计划。"""
        self.plan = plan
        self.verification = verification

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        """用模型提交的 todos 替换整份清单，返回已完成数和总数。

        清单格式有误，或本次要求测试通过却提前把所有任务标为完成时，
        保留原来的计划，并把拒绝原因返回给模型。
        """
        if not isinstance(input_data, dict) or set(input_data) != {"todos"}:
            return ToolResult("TodoWrite requires only the todos parameter.", is_error=True)
        try:
            items = validate_todos(input_data["todos"])
        except ValueError as exc:
            return ToolResult(str(exc), is_error=True)
        if not items:
            return ToolResult("Provide at least one todo.", is_error=True)

        if self.verification and self.verification.pending and all(
            item["status"] == "completed" for item in items
        ):
            annotate(verification="plan_blocked")
            return ToolResult(
                "Verification pending. Leave the test step open until all required checks pass.",
                is_error=True,
            )

        self.plan.todos = items
        completed = self.plan.completed
        running = sum(item["status"] == "in_progress" for item in items)
        # /trace 只记录各状态的数量。还有未完成项时，下一次请求会带上整份清单。
        annotate(
            total=len(items), completed=completed, in_progress=running,
            pending=len(items) - completed - running,
        )
        return ToolResult(f"Plan updated. {completed}/{len(items)} completed.")
