"""AskUser：在 Agent 循环内向用户提问并等待回答。

界面在运行前注入 ask_callback 协程；非交互模式没有回调时返回不可用提示。默认子 Agent 工具集中不包含本工具。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Awaitable, Callable

from codetrail.tools.base import BaseTool, ToolResult


class AskUserTool(BaseTool):
    """只读的提问工具，不修改文件等外部状态。

    ask_callback 由界面注入，签名为 async (question: str) -> str。
    """

    name = "AskUser"
    description = (
        "Ask the user a question and wait for their response. "
        "Use this when you need clarification, confirmation, or a decision "
        "from the user. Provide clear, specific questions."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to ask the user.",
            },
        },
        "required": ["question"],
    }
    is_read_only = True

    # 在 Agent 循环开始前由界面注入。
    ask_callback: Callable[[str], Awaitable[str]] | None = None

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """显示 input_data 中的 question 并返回用户回答。

        working_dir 仅为满足工具接口而保留；没有回调时返回不可用提示，空回答使用占位文本。
        """
        question: str = input_data["question"]
        if self.ask_callback is not None:
            answer = await self.ask_callback(question)
            return ToolResult(answer or "(no answer)")
        return ToolResult("(AskUser not available in non-interactive mode)")
