"""CodeTrail 的 Agent 主循环。

实现用户消息、API 请求、工具执行和结果回传的循环。Agent 通过 APIClient 访问模型，通过回调连接界面，便于替换前端。面向单个 asyncio 事件循环设计，不保证线程安全。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from codetrail.api_client import (
    APIClient,
    AssistantResponse,
    StreamEvent,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
)
from codetrail.config import Settings
from codetrail.history import compact_messages
from codetrail.prompts import build_system_prompt, tools_to_api_schema
from codetrail.session_state import SessionState, USAGE_KEYS
from codetrail.tools import (
    SubAgentTool,
    ToolRegistry,
    ToolResult,
)

logger = logging.getLogger("codetrail")


# ============================================================================
# 消息辅助函数
# ============================================================================

def make_user_message(text: str) -> dict[str, Any]:
    """将用户输入 text 包装为 Anthropic 格式消息。

    返回包含 role="user" 和 content=text 的字典。
    """
    return {"role": "user", "content": text}


def make_tool_result_message(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """将 results 中的工具结果块包装成 user 消息。

    Anthropic 协议将工具结果放在 user 消息的 content 列表中。每个结果包含 type="tool_result"、tool_use_id、content 和 is_error。
    """
    return {"role": "user", "content": results}


def assistant_message_from_response(resp: AssistantResponse) -> dict[str, Any]:
    """将完整的 AssistantResponse 转成消息历史中的 assistant 字典。

    保留文本和工具调用；本项目将扩展思考块仅用于显示，不回传到历史。
    """
    content: list[dict[str, Any]] = []
    for block in resp.content_blocks:
        if isinstance(block, TextBlock):
            content.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolUseBlock):
            content.append({
                "type": "tool_use",
                "id": block.id,
                "name": block.name,
                "input": block.input,
            })
        # 有意省略 ThinkingBlock，仅用于展示
    return {"role": "assistant", "content": content}


# ============================================================================
# 权限常量
# ============================================================================

# 即使 auto_approve=False，此集合中的工具也自动批准。
# 这些工具按约定不修改外部状态；该声明并非沙箱保证。
SAFE_TOOLS: frozenset[str] = frozenset({
    "Read", "Glob", "Grep", "AskUser", "ListDir",
})


# ============================================================================
# Agent 回调
# ============================================================================

@dataclass
class AgentCallbacks:
    """界面层与 Agent 交互的回调集合，所有回调均可为 None。

    on_text/on_thinking 接收流式文本；on_tool_start(name, input_data) 和 on_tool_end(name, result) 通知工具开始与完成。
    ask_permission(name, summary, data) 异步返回批准结果；ask_user(question) 异步返回用户回答。
    on_turn_complete(input_tokens, output_tokens) 通知累计用量。
    on_sub_agent_progress(turn, max_turns, name) 异步报告子任务进度；on_sub_agent_tool_start/on_sub_agent_tool_end 报告子任务内部工具活动。
    """

    on_text: Callable[[str], None] | None = None
    on_thinking: Callable[[str], None] | None = None
    on_tool_start: Callable[[str, dict], None] | None = None
    on_tool_end: Callable[[str, ToolResult], None] | None = None
    ask_permission: Callable[[str, str, dict], Awaitable[bool]] | None = None
    ask_user: Callable[[str], Awaitable[str]] | None = None
    on_turn_complete: Callable[[int, int], None] | None = None
    on_sub_agent_progress: Callable[[int, int, str], Awaitable[None]] | None = None
    # 子 Agent 开始执行内部工具时调用。
    # 签名：(tool_name: str, input_data: dict) -> None。
    on_sub_agent_tool_start: Callable[[str, dict], None] | None = None
    # 子 Agent 完成内部工具执行时调用。
    # 签名：(tool_name: str, result: ToolResult) -> None。
    on_sub_agent_tool_end: Callable[[str, ToolResult], None] | None = None


# ============================================================================
# Agent 主体
# ============================================================================

class Agent:
    """协调模型调用与工具执行的 Agent。

    使用 Settings、ToolRegistry 和可选 AgentCallbacks 构造，每次用户输入调用 await agent.run(user_input)。循环执行 API 请求和工具，直到模型结束、输出截断或达到轮数上限，并返回最终文本。构造时会向注册表中的 SubAgentTool 注入运行依赖。
    """

    def __init__(
        self,
        settings: Settings,
        registry: ToolRegistry,
        callbacks: AgentCallbacks | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.callbacks = callbacks or AgentCallbacks()
        self.client = APIClient(settings)
        self.messages: list[dict[str, Any]] = []
        self._turn_count: int = 0

        # ---- 向子 Agent 工具注入父上下文 ----
        self._wire_sub_agent_tool()

    def _wire_sub_agent_tool(self) -> None:
        """向 SubAgentTool 注入父 Agent 的客户端、注册表、工作目录和界面回调，使其能够运行子 Agent。"""
        sub_agent_tool = self.registry.get("Task")
        if isinstance(sub_agent_tool, SubAgentTool):
            sub_agent_tool.api_client = self.client
            sub_agent_tool.parent_registry = self.registry
            sub_agent_tool.working_dir = self.settings.working_dir
            # 若提供进度回调，则从 AgentCallbacks 注入。
            if self.callbacks.on_sub_agent_progress:
                sub_agent_tool.on_sub_agent_progress = (
                    self.callbacks.on_sub_agent_progress
                )
            # 连接子 Agent 内部工具回调，让界面可以
            # 在子任务运行期间显示带缩进的工具活动。
            if self.callbacks.on_sub_agent_tool_start:
                sub_agent_tool.on_sub_agent_tool_start = (
                    self.callbacks.on_sub_agent_tool_start
                )
            if self.callbacks.on_sub_agent_tool_end:
                sub_agent_tool.on_sub_agent_tool_end = (
                    self.callbacks.on_sub_agent_tool_end
                )

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    async def run(self, user_input: str) -> str:
        """处理一次用户输入，返回最终回答或停止标记。

        模型请求工具时可能产生多次 API 往返。非 tool_use 响应（如 end_turn 或 max_tokens）结束循环；达到 settings.max_turns 时返回带 [max_turns_reached] 前缀的可恢复部分文本。若流没有产生完整响应，返回 [Error: no response from API]；实际抛出的 API 异常向调用方传播。

        参数 user_input 为用户输入字符串。
        """
        self.messages.append(make_user_message(user_input))

        system_prompt = build_system_prompt(
            self.settings,
            tool_names=self.registry.tool_names,
        )
        tool_schemas = tools_to_api_schema(self.registry.all_tools)

        final_text = ""
        turns = 0

        while turns < self.settings.max_turns:
            turns += 1
            self._turn_count += 1

            # ---- 消费 API 流式响应 ----
            response: AssistantResponse | None = None

            async for event in self.client.stream_message(
                messages=self.messages,
                system=system_prompt,
                tools=tool_schemas if tool_schemas else None,
            ):
                self._relay_stream_event(event)  # 将流事件转发给界面回调(agent执行过程中流式文本的展示)
                if event.type == "done":
                    response = event.data

            if response is None:
                final_text = "[Error: no response from API]"
                break

            # ---- 将 assistant 消息记入历史 ----
            self.messages.append(assistant_message_from_response(response))
            final_text = response.text

            # ---- 检查停止条件 ----（没有工具调用，则停止）
            if not response.has_tool_use:
                break

            # ---- 执行模型请求的工具 ----
            tool_results = await self._execute_tools(response.tool_uses)
            self.messages.append(make_tool_result_message(tool_results))

        else:
            # ----------------------------------------------------------------
            # 轮数耗尽：循环因 while 条件变为假而结束，
            # 即 turns == max_turns，而非通过 break 正常结束。
            # 最后一轮可能只有 tool_use 块，没有最终文本，
            # 因此 final_text 可能为空。尝试恢复历史中的
            # 部分结果，沿用 extractPartialResult 的思路。
            # ----------------------------------------------------------------
            logger.warning(
                "Agent hit the %d-turn limit without a final end_turn response",
                self.settings.max_turns,
            )
            # 延迟导入以避免 agent 与 sub_agent 之间的循环依赖。
            from codetrail.sub_agent import _last_assistant_text  # noqa: PLC0415
            recovered = _last_assistant_text(self.messages) or final_text
            if recovered:
                final_text = (
                    f"[max_turns_reached] Stopped after {self.settings.max_turns} turns.\n\n"
                    f"Last partial output:\n{recovered}"
                )
            else:
                final_text = (
                    f"[max_turns_reached] Stopped after {self.settings.max_turns} turns "
                    f"with no recoverable output."
                )

        # ---- 通知界面本次任务结束 ----
        if self.callbacks.on_turn_complete:
            self.callbacks.on_turn_complete(
                self.client.usage.input_tokens,
                self.client.usage.output_tokens,
            )

        return final_text

    # ------------------------------------------------------------------
    # 流式事件转发
    # ------------------------------------------------------------------

    def _relay_stream_event(self, event: StreamEvent) -> None:
        """把流事件转发给界面回调。（就是调用ui这边的函数，显示在终端）

        Task 在流式阶段没有完整参数，也尚未获得批准，因此暂不触发 on_tool_start；批准后由 _run_single_tool 显示。
        """
        if event.type == "text" and self.callbacks.on_text:
            self.callbacks.on_text(event.data)
        elif event.type == "thinking" and self.callbacks.on_thinking:
            self.callbacks.on_thinking(event.data)
        elif event.type == "tool_use_start" and self.callbacks.on_tool_start:
            # Task 的展示推迟到 _run_single_tool 完成权限判断后。
            if event.data != "Task":
                self.callbacks.on_tool_start(event.data, {})

    # ------------------------------------------------------------------
    # 工具执行
    # ------------------------------------------------------------------

    async def _execute_tools(
        self, tool_uses: list[ToolUseBlock]
    ) -> list[dict[str, Any]]:
        """批量执行 tool_uses，返回按原始调用顺序排列的 tool_result 字典。

        先用 asyncio.gather 调度只读工具，再依次执行其余工具。结果顺序保持不变，但执行顺序可能因分组而改变。
        """
        # 分为只读并发组和其他顺序执行组。
        read_only: list[ToolUseBlock] = []
        write_ops: list[ToolUseBlock] = []

        for tu in tool_uses:
            tool = self.registry.get(tu.name)
            if tool and tool.is_read_only:
                read_only.append(tu)
            else:
                write_ops.append(tu)

        results: dict[str, dict[str, Any]] = {}

        # 并发调度只读工具
        if read_only:
            parallel_results = await asyncio.gather(
                *[self._run_single_tool(tu) for tu in read_only],
                return_exceptions=True,
            )
            for tu, res in zip(read_only, parallel_results):
                if isinstance(res, Exception):
                    results[tu.id] = {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": f"Error: {res}",
                        "is_error": True,
                    }
                else:
                    results[tu.id] = res

        # 顺序执行写工具
        for tu in write_ops:
            results[tu.id] = await self._run_single_tool(tu)

        # 结果列表保持模型请求的原始顺序。
        return [results[tu.id] for tu in tool_uses]

    async def _run_single_tool(
        self, tu: ToolUseBlock
    ) -> dict[str, Any]:
        """检查权限并执行一次工具调用 tu，返回 API 历史所需的 tool_result 字典。

        auto_approve=True 时不询问；只读工具和 SAFE_TOOLS 自动批准；其他工具在 ask_permission 回调存在时询问。
        """
        tool = self.registry.get(tu.name)
        if not tool:
            return {
                "type": "tool_result",
                "tool_use_id": tu.id,
                "content": f"Unknown tool: {tu.name}",
                "is_error": True,
            }

        # ---- 权限检查 ----
        # is_read_only=True 或位于 SAFE_TOOLS 的工具自动批准。
        # 其余工具在非自动批准模式下，通过可用的权限回调询问用户。
        needs_permission = (
            not self.settings.auto_approve
            and tu.name not in SAFE_TOOLS
            and not tool.is_read_only
        )
        # 人工审核工具调用
        if needs_permission:
            if self.callbacks.ask_permission:
                allowed = await self.callbacks.ask_permission(
                    tu.name, _tool_use_summary(tu), tu.input
                )
                if not allowed:
                    return {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": "Tool use denied by user.",
                        "is_error": True,
                    }

        # ---- 通知界面工具开始 ----
        if self.callbacks.on_tool_start:
            self.callbacks.on_tool_start(tu.name, tu.input)

        # ---- 执行工具 ----
        result = await tool.execute(tu.input, self.settings.working_dir)

        # ---- 通知界面工具完成 ----
        if self.callbacks.on_tool_end:
            self.callbacks.on_tool_end(tu.name, result)

        # 保证回传的 tool_result content 为非空字符串，
        # 为工具返回空字符串的边界情况提供占位内容。
        content = result.output if result.output else "(no output)"
        return {
            "type": "tool_result",
            "tool_use_id": tu.id,
            "content": content,
            "is_error": result.is_error,
        }

    # ------------------------------------------------------------------
    # 历史管理
    # ------------------------------------------------------------------

    def clear_history(self) -> None:
        """清空消息历史并重置轮数计数器。"""
        self.messages.clear()
        self._turn_count = 0

    def export_state(self) -> SessionState:
        """导出经过校验的独立快照，不包含客户端、配置和工具实例。"""
        return SessionState.from_dict({
            "messages": self.messages,
            "turn_count": self._turn_count,
            "usage": {key: getattr(self.client.usage, key) for key in USAGE_KEYS},
        })

    def restore_state(self, state: SessionState) -> None:
        """先完整校验再替换数据；不调用模型或重放历史工具。"""
        checked = SessionState.from_dict(state.to_dict())
        usage = TokenUsage(**checked.usage)
        self.messages = checked.messages
        self._turn_count = checked.turn_count
        self.client.usage = usage

    def compact_history(self, keep_recent: int = 6) -> None:
        """保留最近完整用户交互，并检查工具调用与结果配对。

        keep_recent 是消息条数软目标；最新交互超出目标时仍完整保留。
        非法目标或已有工具配对错误会抛出 ValueError，原历史保持不变。
        不生成摘要，不重置累计轮数，也不修复未完成的工具执行。
        """
        retained = compact_messages(self.messages, keep_recent)
        removed = len(self.messages) - len(retained)
        self.messages = retained
        logger.info("Compacted history: removed %d messages", removed)

    @property
    def turn_count(self) -> int:
        """跨所有用户输入累计的 API 请求轮数。"""
        return self._turn_count


# ============================================================================
# 内部辅助函数
# ============================================================================

def _tool_use_summary(tu: ToolUseBlock) -> str:
    """为模型的工具调用 tu 生成供权限提示使用的单行摘要，通常不超过约 120 个字符。"""
    if tu.name == "Bash":
        return f'Bash: {tu.input.get("command", "")[:120]}'
    if tu.name == "Write":
        return f'Write: {tu.input.get("path", "")}'
    if tu.name == "Edit":
        return f'Edit: {tu.input.get("path", "")}'
    if tu.name == "Task":
        return f'Task: {tu.input.get("description", tu.input.get("prompt", "")[:80])}'
    return f"{tu.name}: {str(tu.input)[:120]}"
