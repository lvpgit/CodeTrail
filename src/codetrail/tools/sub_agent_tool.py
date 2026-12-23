"""Task：将独立任务委托给有自己历史和工具集合的 SubAgent。

支持 explore、task 和默认的 general-purpose。轮数耗尽时返回 [max_turns_reached] 及可恢复部分结果；不向子 Agent 提供 Task，避免递归；通过回调报告进度。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from codetrail.session.tracing import span
from codetrail.tools.base import BaseTool, ToolResult

if TYPE_CHECKING:
    from codetrail.llm.api_client import APIClient
    from codetrail.tools.base import ToolRegistry

logger = logging.getLogger("codetrail")


class SubAgentTool(BaseTool):
    """启动指定类型的子 Agent，自主完成聚焦任务。

    共享父客户端，但具有独立历史、按类型筛选的工具和轮数上限。api_client、parent_registry、working_dir 和回调初始为 None，由 Agent._wire_sub_agent_tool 注入。
    """

    # ---- 工具身份与描述 ----
    name = "Task"
    description = (
        "Spawn a specialised sub-agent to complete a focused task autonomously.\n\n"
        "Choose the agent_type that matches your task:\n"
        "  • 'explore'         — Read-only: code analysis, file search, summarisation.\n"
        "  • 'task'            — Full access: write code, edit files, run tests.\n"
        "  • 'general-purpose' — Full access: mixed research + implementation.\n\n"
        "The sub-agent has its own conversation history and runs up to 30 turns "
        "independently.  It cannot ask the user questions or spawn further sub-agents.\n"
        "Provide a clear, self-contained prompt with all necessary context."
    )

    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "A clear, self-contained description of the task for the sub-agent. "
                    "Include all context the sub-agent will need to complete the work "
                    "without asking questions."
                ),
            },
            "description": {
                "type": "string",
                "description": (
                    "A short (3-5 word) summary of the task for display purposes "
                    "(e.g. 'Explore auth module', 'Fix failing tests')."
                ),
            },
            "agent_type": {
                "type": "string",
                "enum": ["explore", "task", "general-purpose"],
                "description": (
                    "Specialisation of the sub-agent.  "
                    "'explore' uses only read tools; "
                    "'task' uses the full tool set for implementation; "
                    "'general-purpose' (default) uses the full tool set with "
                    "a balanced system prompt."
                ),
            },
            "name": {
                "type": "string",
                "description": (
                    "A short kebab-case name for the sub-agent used in log messages "
                    "and progress display (e.g. 'auth-explorer', 'test-fixer'). "
                    "Defaults to the agent_type string."
                ),
            },
        },
        "required": ["prompt"],
    }

    # ---- 运行依赖，首次使用前由 Agent 注入 ----

    #: 共享父 Agent 的客户端，用于认证和 Token 统计。
    api_client: "APIClient | None" = None

    #: 父 Agent 的完整工具注册表，子 Agent 从中选择子集。
    parent_registry: "ToolRegistry | None" = None

    #: 子 Agent 工具执行的工作目录。
    working_dir: Path | None = None

    #: 可选的每轮进度界面回调。
    on_sub_agent_progress: "Callable[[int, int, str], Awaitable[None]] | None" = None

    #: 子 Agent 每次工具执行前调用的可选界面回调。
    #: 由 Agent._wire_sub_agent_tool 从 AgentCallbacks 注入。
    on_sub_agent_tool_start: "Callable[[str, dict], None] | None" = None

    #: 子 Agent 每次工具执行后调用的可选界面回调。
    #: 由 Agent._wire_sub_agent_tool 从 AgentCallbacks 注入。
    on_sub_agent_tool_end: "Callable[[str, ToolResult], None] | None" = None

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """根据输入构造并运行 SubAgent，返回其结果文本。

        input_data 必须有 prompt，可选 description、agent_type 和 name。若工具已注入 working_dir，则优先使用；否则使用本次调用目录。依赖未注入或子 Agent 抛出异常时返回错误 ToolResult；达到轮数上限的部分结果作为普通结果交回父 Agent。
        """
        # ---- 提取输入参数 ----
        prompt: str = input_data["prompt"]
        description: str = input_data.get("description", "sub-task")
        agent_type: str = input_data.get("agent_type", "general-purpose")
        agent_name: str = input_data.get("name", agent_type)

        # ---- 确保 Agent 已注入依赖 ----
        if self.api_client is None or self.parent_registry is None:
            return ToolResult(
                output=(
                    "SubAgentTool is not initialised.  "
                    "Ensure Agent._wire_sub_agent_tool() has been called."
                ),
                is_error=True,
            )

        # 优先使用显式注入的 working_dir。
        effective_dir = self.working_dir or working_dir

        logger.info(
            "Spawning sub-agent '%s' (type=%s): %s",
            agent_name, agent_type, description,
        )

        # ---- 延迟导入，避免模块加载时产生循环依赖 ----
        from codetrail.core.sub_agent import SubAgent

        sub = SubAgent(
            client=self.api_client,
            parent_registry=self.parent_registry,
            working_dir=effective_dir,
            agent_type=agent_type,       # type: ignore[arg-type]
            name=agent_name,
            on_progress=self.on_sub_agent_progress,
            on_tool_start=self.on_sub_agent_tool_start,
            on_tool_end=self.on_sub_agent_tool_end,
        )

        # ---- 运行子 Agent 并获取输出 ----
        try:
            kinds = self.input_schema["properties"]["agent_type"]["enum"]
            with span("subagent", agent_type=agent_type if agent_type in kinds else "other"):
                result_text = await sub.run(prompt)
        except Exception as exc:
            logger.exception(
                "Sub-agent '%s' (type=%s) raised an exception",
                agent_name, agent_type,
            )
            return ToolResult(
                output=f"Sub-agent '{agent_name}' failed with error: {exc}",
                is_error=True,
            )

        if not result_text:
            result_text = f"(sub-agent '{agent_name}' produced no output)"
        elif result_text.startswith("[max_turns_reached]"):
            # 子 Agent 在任务中途耗尽轮数，记录警告，
            # 便于调整 SUB_AGENT_MAX_TURNS 或拆分任务。
            # 该结果仍对父模型有用，因为其中包含
            # 可恢复的部分输出和停止说明，
            # 因此将其作为普通结果返回，不标为工具错误。
            logger.warning(
                "Sub-agent '%s' (type=%s) exhausted its turn limit (%d turns); "
                "returning partial result to parent agent",
                agent_name, agent_type, sub.turns_completed,
            )

        logger.info(
            "Sub-agent '%s' finished in %d turns",
            agent_name, sub.turns_completed,
        )
        return ToolResult(output=result_text)
