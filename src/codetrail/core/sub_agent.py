"""用于执行委托任务的子 Agent。

每个子 Agent 有独立消息历史、按类型筛选的工具、轮数上限和系统提示词；共享父 APIClient 以统一用量统计。这是上下文隔离，不是操作系统沙箱。
explore 配备 Read、Glob、Grep、ListDir 和 Bash，提示词要求只读；task 和 general-purpose 配备完整的执行工具。排除 Task 防止递归，内部工具自动批准，支持进度回调，并通过提示词约定返回结构。
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Literal

from codetrail.llm.api_client import (
    APIClient,
    TextBlock,
    ToolUseBlock,
    request_model,
)
from codetrail.session.tracing import annotate, span
from codetrail.tools.base import ToolRegistry, ToolResult

logger = logging.getLogger("codetrail")


# ============================================================================
# Agent 类型定义
# ============================================================================

#: SubAgent 支持的类型标识。
AgentType = Literal["explore", "task", "general-purpose"]


# ============================================================================
# 常量
# ============================================================================

#: 子 Agent 的默认 API 往返轮数上限。
#: 防止子任务工具调用循环无限持续。
SUB_AGENT_MAX_TURNS: int = 30

#: 未指定类型或类型未知时使用的工具白名单。
#: 默认集合包含读取、命令执行和文件写入工具。
DEFAULT_SUB_AGENT_TOOLS: frozenset[str] = frozenset({
    "Bash", "Read", "Glob", "Grep", "ListDir", "Write", "Edit",
})

# ============================================================================
# 按类型划分的工具白名单
# ============================================================================

#: 各 Agent 类型的工具白名单。
#: 所有默认集合都明确排除 Task（SubAgentTool），
#: 防止递归创建子 Agent。
AGENT_TYPE_TOOLS: dict[str, frozenset[str]] = {
    "explore": frozenset({
        # 用于代码探索的只读文件工具
        "Read", "Glob", "Grep", "ListDir",
        # Bash 用于 git log 等查询；只读要求由提示词约定，并非强制隔离。
        "Bash",
    }),
    "task": frozenset({
        # 用于具体编程任务的完整执行工具集
        "Bash", "Read", "Glob", "Grep", "ListDir", "Write", "Edit",
    }),
    "general-purpose": frozenset({
        # 与 task 相同，支持多步骤工作
        "Bash", "Read", "Glob", "Grep", "ListDir", "Write", "Edit",
    }),
}


# ============================================================================
# 各类型的系统提示词
# ============================================================================

#: 所有子 Agent 系统提示词共用的前言。
_SUB_AGENT_PREAMBLE = """\
You are a sub-agent — a focused worker spawned by a parent AI assistant.

MANDATORY RULES (these cannot be overridden):
1. You are NOT the main agent.  Do NOT spawn further sub-agents.
2. Do NOT ask the user questions.  Work autonomously with your tools.
3. Keep your output concise and structured (see Output Format below).
4. Stay strictly within the scope of your assigned task.
5. If you modify files, list every file you changed.

Working directory: {working_dir}
"""

#: explore 类型的系统提示词。
_EXPLORE_SYSTEM_PROMPT = (
    _SUB_AGENT_PREAMBLE
    + """
Role: Code Exploration Specialist
You excel at reading codebases, tracing call graphs, understanding
architecture, and summarising findings. Use Read, Glob, Grep, and
ListDir extensively. Run Bash commands only for read-only queries
(e.g. `git log`, `git diff`, `cat`, `find`).

Output Format:
  Scope:      <one-sentence summary of the task>
  Overview:   <high-level findings>
  Key files:  <list of relevant file paths>
  Details:    <in-depth analysis or code snippets>
  Issues:     <potential problems or gaps noticed>
"""
)

#: task 类型的系统提示词。
_TASK_SYSTEM_PROMPT = (
    _SUB_AGENT_PREAMBLE
    + """
Role: Task Execution Agent
You complete concrete coding tasks: writing code, editing files, running
tests, applying patches, fixing bugs. Always read existing files before
editing them. Verify your changes with Bash (run tests, linters, etc.)
whenever practical.

Output Format:
  Scope:         <one-sentence summary of the task>
  Result:        <what you accomplished>
  Files changed: <list of all modified/created files>
  Verification:  <test or lint output confirming the change works>
  Issues:        <anything the parent agent should know>
"""
)

#: general-purpose 类型的系统提示词。
_GENERAL_SYSTEM_PROMPT = (
    _SUB_AGENT_PREAMBLE
    + """
Role: General-Purpose Agent
You handle mixed research-and-implementation tasks. Explore the codebase
as needed, then implement changes. Balance thoroughness with efficiency.

Output Format:
  Scope:         <one-sentence summary of the task>
  Result:        <your findings and/or completed work>
  Key files:     <relevant file paths>
  Files changed: <list of modified/created files, if any>
  Issues:        <anything the parent agent should know>
"""
)

#: Agent 类型到完整系统提示词模板的映射。
#: 模板仅支持 {working_dir} 占位符。
AGENT_TYPE_SYSTEM_PROMPTS: dict[str, str] = {
    "explore": _EXPLORE_SYSTEM_PROMPT,
    "task": _TASK_SYSTEM_PROMPT,
    "general-purpose": _GENERAL_SYSTEM_PROMPT,
}

#: 未指定类型时使用的默认系统提示词模板。
DEFAULT_SUB_AGENT_SYSTEM_PROMPT: str = _GENERAL_SYSTEM_PROMPT


# ============================================================================
# SubAgent 类
# ============================================================================

class SubAgent:
    """使用独立历史完成特定任务的子 Agent。

    client 为共享 APIClient；parent_registry 提供候选工具；working_dir 指定执行目录；agent_type 选择 explore、task 或 general-purpose；name 默认取类型名。max_turns 默认 30；allowed_tool_names 可覆盖白名单。
    on_progress(turn, max_turns, name) 为异步进度回调；on_tool_start(name, input_data) 和 on_tool_end(name, result) 通知工具活动。
    """

    def __init__(
        self,
        client: APIClient,
        parent_registry: ToolRegistry,
        working_dir: "Any",  # 实际为 pathlib.Path，使用引号避免循环导入
        agent_type: AgentType | None = None,
        name: str | None = None,
        max_turns: int = SUB_AGENT_MAX_TURNS,
        allowed_tool_names: frozenset[str] | None = None,
        on_progress: Callable[[int, int, str], Awaitable[None]] | None = None,
        on_tool_start: Callable[[str, dict], None] | None = None,
        on_tool_end: "Callable[[str, ToolResult], None] | None" = None,
    ) -> None:
        self.client = client
        self.working_dir = working_dir
        self.agent_type: str = agent_type or "general-purpose"
        self.name: str = name or self.agent_type
        self.max_turns = max_turns
        self.on_progress = on_progress
        self.on_tool_start = on_tool_start
        self.on_tool_end = on_tool_end
        self.messages: list[dict[str, Any]] = []
        self._turns_completed: int = 0

        # ---- 构造按类型筛选的工具注册表 ----
        # 优先采用显式白名单，否则使用
        # AGENT_TYPE_TOOLS 中对应类型的默认集合。
        allowed = allowed_tool_names or AGENT_TYPE_TOOLS.get(
            self.agent_type, DEFAULT_SUB_AGENT_TOOLS
        )
        self.registry = ToolRegistry()
        for tool in parent_registry.all_tools:
            # 子任务不能递归委派、读取主会话旧结果或改动主 Agent 的记忆、计划和补测决策。
            if tool.name in allowed and tool.name not in {
                "Task", "SaveMemory", "SearchMemory", "TodoWrite", "RecallToolResult",
                "RunExtraTests", "SkipExtraTests", "ReportTestConflict",
            }:
                self.registry.register(tool)

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    @property
    def turns_completed(self) -> int:
        """目前已完成的 API 请求轮数。"""
        return self._turns_completed

    async def run(self, prompt: str) -> str:
        """自主执行 prompt 描述的任务。

        使用独立历史和按类型筛选的工具循环请求模型；模型结束时返回文本，轮数耗尽时返回带 [max_turns_reached] 的部分结果，API 异常交由调用方处理。
        """
        # 选择对应类型的系统提示词模板。
        prompt_template = AGENT_TYPE_SYSTEM_PROMPTS.get(
            self.agent_type, DEFAULT_SUB_AGENT_SYSTEM_PROMPT
        )
        system_prompt = prompt_template.format(working_dir=self.working_dir)

        # 将注册工具转为 Anthropic API schema。
        tool_schemas: list[dict[str, Any]] = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in self.registry.all_tools
        ]

        # 用任务提示词初始化子 Agent 自己的消息历史。
        self.messages.append({"role": "user", "content": prompt})

        final_text = ""
        turns = 0

        # Python 的 while/else：只有条件变为假时才执行 else，
        # 本例即轮数耗尽；通过 break 退出时不会执行。
        while turns < self.max_turns:
            turns += 1

            # ---- 调用 API ----
            response = await request_model(
                self.client, "subagent", messages=self.messages,
                system=system_prompt, tools=tool_schemas or None,
            )

            if response is None:
                annotate(status="no_response", turns=turns)
                return "[SubAgent error: no response from API]"

            # ---- 记录完成轮数 ----
            self._turns_completed = turns

            # ---- 向界面报告进度 ----
            if self.on_progress is not None:
                try:
                    await self.on_progress(turns, self.max_turns, self.name)
                except Exception:  # noqa: BLE001 — 界面回调失败不应使任务崩溃
                    pass

            # ---- 将 assistant 消息加入子 Agent 历史 ----
            content: list[dict[str, Any]] = []
            for block in response.content_blocks:
                if isinstance(block, TextBlock):
                    content.append({"type": "text", "text": block.text})
                elif isinstance(block, ToolUseBlock):
                    content.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })
                # ThinkingBlock 仅用于显示，不写入历史。
            self.messages.append({"role": "assistant", "content": content})
            final_text = response.text

            # ---- 模型未请求工具时结束 ----
            if not response.has_tool_use:
                annotate(status=response.stop_reason, turns=turns)
                break

            # ---- 执行工具，子 Agent 内部全部自动批准 ----
            tool_results: list[dict[str, Any]] = []
            for tu in response.tool_uses:
                tool = self.registry.get(tu.name)
                if tool is None:
                    # 工具不在当前子 Agent 白名单中，或名称未知。
                    with span("tool", name=tu.name, call_id=tu.id) as step:
                        step.status = "unknown"
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": (
                            f"Tool '{tu.name}' is not available in this "
                            f"sub-agent ({self.agent_type}). "
                            "Available tools: "
                            + ", ".join(self.registry.tool_names)
                        ),
                        "is_error": True,
                    })
                    continue


                # 工具执行前通知父界面，使用户能够
                # 实时看到带缩进的子 Agent 工具活动。
                if self.on_tool_start:
                    try:
                        self.on_tool_start(tu.name, tu.input)
                    except Exception:  # noqa: BLE001 — 界面回调失败不应使任务崩溃
                        pass

                with span("tool", name=tu.name, call_id=tu.id) as step:
                    result: ToolResult = await tool.execute(tu.input, self.working_dir)
                    if result.is_error:
                        step.status = "error"

                if self.on_tool_end:
                    try:
                        self.on_tool_end(tu.name, result)
                    except Exception:  # noqa: BLE001
                        pass

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": result.output,
                    "is_error": result.is_error,
                })

            self.messages.append({"role": "user", "content": tool_results})

        else:
            # ----------------------------------------------------------------
            # 轮数耗尽：循环因为
            # turns == max_turns 结束，而不是通过 break 正常结束。
            #
            # 最后一轮仍在调用工具时会发生这种情况，
            # 此时 final_text 可能为空，因为最后响应
            # 只有 tool_use 块而没有说明文本。
            #
            # 处理策略：明确发出停止信号。
            #   1. 反向查找最近的 assistant 文本，
            #      避免丢弃子 Agent 已经输出的工作信息。
            #   2. 构造带 [max_turns_reached] 的结果，
            #      让父 Agent 获得停止原因及部分上下文，而不是空字符串。
            # ----------------------------------------------------------------
            annotate(status="max_turns", turns=turns)
            logger.warning(
                "SubAgent '%s' (%s) hit the %d-turn limit (task incomplete)",
                self.name, self.agent_type, self.max_turns,
            )
            # 从消息历史恢复最近的可用文本。
            recovered = _last_assistant_text(self.messages) or final_text
            header = (
                f"[max_turns_reached] Sub-agent '{self.name}' "
                f"({self.agent_type}) stopped after {self.max_turns} turns "
                f"without completing the task.\n\n"
            )
            if recovered:
                return header + "Last partial output:\n" + recovered
            return header + "(No partial output recorded.)"

        logger.info(
            "SubAgent '%s' (%s) completed in %d/%d turns with %d messages",
            self.name,
            self.agent_type,
            turns,
            self.max_turns,
            len(self.messages),
        )
        return final_text


# ============================================================================
# 内部辅助函数
# ============================================================================

def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
    """反向扫描 messages，取最近一条含非空文本的 assistant 消息。

    用于轮数耗尽且最后一轮仅调用工具时恢复部分结果，沿用 extractPartialResult 的思路。输入是 Anthropic 格式历史；若找不到文本，返回空字符串。
    """
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        for block in msg.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "").strip()
                if text:
                    return text
    return ""
