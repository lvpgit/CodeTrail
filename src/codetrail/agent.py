"""CodeTrail 的 Agent 主循环。

实现用户消息、API 请求、工具执行和结果回传的循环。Agent 通过 APIClient 访问模型，通过回调连接界面，便于替换前端。面向单个 asyncio 事件循环设计，不保证线程安全。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from uuid import uuid4

from codetrail.api_client import (
    APIClient,
    AssistantResponse,
    StreamEvent,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
    request_model,
)
from codetrail.compaction import (
    SUMMARY_PROMPT,
    ContextBudgetError,
    estimate_context,
    fit_tool_results,
    summary_messages,
    with_summary,
)
from codetrail.config import Settings
from codetrail.history import compact_messages, retention_starts
from codetrail.memory_requests import name_proposal, requests_memory_write, unsaved_reply
from codetrail.memory_retrieval import format_memories, retrieve
from codetrail.memory_store import MemoryStore, MemoryStoreError
from codetrail.planning import Plan
from codetrail.prompts import MEMORY_PREFIX, build_system_prompt, tools_to_api_schema
from codetrail.session_state import USAGE_KEYS, SessionState
from codetrail.session_store import workspace_key
from codetrail.skills import SkillCatalog
from codetrail.tools import (
    SubAgentTool,
    ToolRegistry,
    ToolResult,
)
from codetrail.tools.memory_tool import ConfirmMemory, SaveMemoryTool, SearchMemoryTool
from codetrail.tools.skill_tool import LoadSkillTool
from codetrail.tools.todo_tool import TodoWriteTool
from codetrail.tracing import annotate, span, wait_for_approval
from codetrail.verification import Verification, requires_pytest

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
    "Read", "Glob", "Grep", "AskUser", "ListDir", "TodoWrite",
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
    on_compaction: Callable[[str], None] | None = None
    on_sub_agent_progress: Callable[[int, int, str], Awaitable[None]] | None = None
    # 子 Agent 开始执行内部工具时调用。
    # 签名：(tool_name: str, input_data: dict) -> None。
    on_sub_agent_tool_start: Callable[[str, dict], None] | None = None
    # 子 Agent 完成内部工具执行时调用。
    # 签名：(tool_name: str, result: ToolResult) -> None。
    on_sub_agent_tool_end: Callable[[str, ToolResult], None] | None = None
    confirm_memory: ConfirmMemory | None = None
    on_memory_warning: Callable[[str], None] | None = None
    # 在终端提示用户测试失败或模型遗漏了验证。给模型的反馈由 Verification.context() 生成。
    on_verification: Callable[[str], None] | None = None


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
        *,
        memory_store: MemoryStore | None = None,
    ) -> None:
        """为一次会话准备模型客户端、工具和消息历史，并绑定终端回调。"""
        self.settings = settings
        self.registry = registry
        self.skills = SkillCatalog(settings.working_dir)
        self.callbacks = callbacks or AgentCallbacks()
        # 把同一份计划和验证记录交给 TodoWrite。工具能看到刚才的测试结果，
        # 主循环也能立即看到工具写入的最新进度。
        self.plan = Plan()
        self.verification = Verification()
        self.registry.register(TodoWriteTool(self.plan, self.verification))
        self.memory_store = memory_store
        if memory_store is not None:
            if memory_store.workspace != workspace_key(settings.working_dir):
                raise ValueError("Memory store belongs to a different working directory.")
            self.registry.register(SearchMemoryTool(memory_store, settings))
            if self.callbacks.confirm_memory:
                self.registry.register(SaveMemoryTool(memory_store, self.callbacks.confirm_memory))
        self.client = APIClient(settings)
        self.messages: list[dict[str, Any]] = []
        self.context_summary = ""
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

    def reload_skills(self) -> None:
        """启动或用户刷新时更新目录。没有可用技能时不占用模型的工具列表。"""
        self.skills.reload()
        if self.skills.entries:
            self.registry.register(LoadSkillTool(self.skills))
        elif isinstance(self.registry.get("LoadSkill"), LoadSkillTool):
            self.registry.unregister("LoadSkill")

    def _system_prompt(self) -> str:
        """主请求和手动摘要的预算估算都需要计入同一份技能目录。"""
        return build_system_prompt(
            self.settings,
            tool_names=self.registry.tool_names,
            skills=list(self.skills.entries.values()),
        )

    async def _recall_memories(self, query: str, system: str, tools: list[dict]) -> str:
        """每次用户输入只查一次，读取失败时仍可继续普通对话。"""
        if self.memory_store is None:
            return system
        try:
            records = await asyncio.to_thread(self.memory_store.list_all)
        except MemoryStoreError as exc:
            annotate(status="error", error=type(exc).__name__)
            if self.callbacks.on_memory_warning:
                self.callbacks.on_memory_warning(f"Skipping project memories: {exc}")
            return system
        matches = retrieve(records, query, automatic=True)
        annotate(matched=len(matches), selected=0)
        if not matches:
            return system
        # 首次主请求能放下时只使用余量，避免仅因召回记忆而额外调用摘要模型。
        combined = with_summary(
            system + self.verification.context() + self.plan.context(), self.context_summary,
        )
        used = estimate_context(self.messages, combined, tools, self.settings.max_tokens)
        if used > self.settings.context_budget and self.settings.auto_compact:
            # 历史本来就需压缩，先确保当前输入能放下，再由 _prepare_context 校验全部内容。
            used = estimate_context(self.messages[-1:], combined, tools, self.settings.max_tokens)
        remaining = self.settings.context_budget - used
        return system + format_memories(
            matches, limit=self.settings.memory_top_k,
            budget=min(self.settings.memory_max_tokens, remaining), prefix=MEMORY_PREFIX,
        )

    async def run(self, user_input: str, *, memory_query: str | None = None) -> str:
        """处理一条用户输入。反复请求模型、执行工具并回传结果，最后返回给用户的答复。

        user_input 是发给模型的任务。使用 Skill 时，memory_query 保留用户原话，
        用来检索记忆和判断用户是否要求测试通过，避免技能指南里的示例触发验证。

        若本次任务必须通过测试，模型提前给出答案时，程序最多提醒它补验一次。
        停止时仍未通过验证，就返回程序根据实际结果生成的说明。
        会话保存由调用方负责。API 或预算异常会向外抛出，已写入的文件会保留。
        """
        self.messages.append(make_user_message(user_input))

        with span("prepare") as preparation:
            base_system = self._system_prompt()
            tool_schemas = tools_to_api_schema(self.registry.all_tools)
            preparation.data["tools"] = len(tool_schemas)
        query = user_input if memory_query is None else memory_query
        # 一次 run() 对应一条用户输入。把重置放在循环外，才能跨多次模型请求累计失败次数。
        check = self.verification
        check.start(query, requires_pytest(query, self.settings.working_dir))
        if self.memory_store is not None:
            with span("memory"):
                base_system = await self._recall_memories(query, base_system, tool_schemas)
        verify_memory = self.memory_store is not None and requests_memory_write(query)
        # 只认这次用户输入之后的真实写入结果，旧会话里的成功记录不能用作凭据。
        memory_writes: list[bool] = []

        final_text = ""
        stop_notice = ""
        turns = 0

        def relay(event: StreamEvent) -> None:
            """把可以立即显示的片段交给终端，避免核实前就打印“已经记住”或“测试通过”。"""
            if event.type == "text" and (verify_memory or check.pending):
                return
            if event.type == "tool_use_start" and check.required:
                return  # 等审批和本批次停止条件判断完毕后再显示实际执行的工具。
            self._relay_stream_event(event)

        while turns < self.settings.max_turns:
            # 每次都读取最新状态。上次 pytest 失败时，报错在 messages 里，
            # check.context() 会提醒模型根据报错修复，并按原范围复测。
            system_prompt, request_messages = await self._prepare_context(
                base_system + check.context(), tool_schemas,
            )
            turns += 1
            self._turn_count += 1

            # ---- 消费 API 流式响应 ----
            response = await request_model(
                self.client, "main", messages=request_messages, system=system_prompt,
                tools=tool_schemas or None, on_event=relay,
            )
            if response is None:
                annotate(status="no_response")
                final_text = "[Error: no response from API]"
                stop_notice = "模型未返回完整响应。"
                break

            if check.pending and not response.has_tool_use:
                # 模型想结束任务，但测试还没通过。若还能提醒一次，跳过下面写历史的代码。
                # 下一次请求复用原来的消息，check.context() 会根据 reminded 加上补验提示。
                if (
                    not check.reminded and response.stop_reason == "end_turn"
                    and turns < self.settings.max_turns
                ):
                    check.reminded = True
                    self._verification_notice("缺少有效的测试结果，已提醒模型补充验证。")
                    continue
                if response.stop_reason == "max_tokens":
                    stop_notice = "模型输出达到上限。"
                elif turns == self.settings.max_turns:
                    stop_notice = "本轮已达到模型调用次数上限。"
                annotate(status="unverified")
                break

            if verify_memory and not response.has_tool_use and not response.tool_uses:
                final_text = await self._verified_memory_reply(query, response, memory_writes)
                response.content_blocks = [TextBlock(text=final_text)]
                if self.callbacks.on_text:
                    self.callbacks.on_text(final_text)

            # ---- 将 assistant 消息记入历史 ----
            self.messages.append(assistant_message_from_response(response))
            final_text = response.text

            # ---- 检查停止条件 ----（没有工具调用，则停止）
            if not response.has_tool_use:
                annotate(status=response.stop_reason)
                break

            # 只在这批工具产生新的测试失败时提示用户，避免模型每读一次文件就重复提示。
            previous_failures = check.failures
            tool_results = await self._execute_tools(response.tool_uses)
            self.messages.append(make_tool_result_message(tool_results))
            if check.stopped:
                annotate(status="denied" if check.status == "denied" else "verification_limit")
                break
            if (
                check.pending and check.failures > previous_failures
                and turns < self.settings.max_turns
            ):
                self._verification_notice("测试未通过，已将失败信息交给模型分析。")
            for call, result in zip(response.tool_uses, tool_results, strict=True):
                if call.name == "SaveMemory":
                    memory_writes.append(not result["is_error"])
                    verify_memory = True

        else:
            # ----------------------------------------------------------------
            # 轮数耗尽：循环因 while 条件变为假而结束，
            # 即 turns == max_turns，而非通过 break 正常结束。
            # 最后一轮可能只有 tool_use 块，没有最终文本，
            # 因此 final_text 可能为空。尝试恢复历史中的
            # 部分结果，沿用 extractPartialResult 的思路。
            # ----------------------------------------------------------------
            annotate(status="max_turns")
            stop_notice = "本轮已达到模型调用次数上限。"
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

        if check.required:
            annotate(verification=check.status, attempts=check.attempts, failures=check.failures)
        if check.pending:
            # 终端、会话历史和 run() 的调用方都应得到同一份未通过说明。
            final_text = stop_notice + check.report()
            self.messages.append({
                "role": "assistant", "content": [{"type": "text", "text": final_text}],
            })
            if self.callbacks.on_text:
                self.callbacks.on_text(final_text)

        # ---- 通知界面本次任务结束 ----
        if self.callbacks.on_turn_complete:
            self.callbacks.on_turn_complete(
                self.client.usage.input_tokens,
                self.client.usage.output_tokens,
            )

        return final_text

    def _verification_notice(self, message: str) -> None:
        """在 /trace 中记下触发纠错的原因，并通知终端显示提示。

        真正发给模型的测试输出和纠错要求，会在主循环准备下一次请求时一起送出。
        """
        with span("correction", reason=self.verification.status):
            if self.callbacks.on_verification:
                self.callbacks.on_verification(message)

    async def _verified_memory_reply(
        self, query: str, response: AssistantResponse, writes: list[bool],
    ) -> str:
        """已有工具结果时绝不补写。模型漏调时，仅用明确的姓名陈述发起一次本地确认。"""
        if writes:
            if all(writes):
                return response.text or "已保存到当前项目的长期记忆。"
            if any(writes):
                return f"本轮成功保存 {sum(writes)} 条记忆，部分未写入。可用 /memory 查看。"
            return unsaved_reply(response.text, "本轮未写入长期记忆。写入被拒绝或执行失败。")

        if not isinstance(self.registry.get("SaveMemory"), SaveMemoryTool):
            return unsaved_reply(
                response.text, "本轮未写入长期记忆。当前模式只读，请在交互模式下确认保存。",
            )

        proposal = name_proposal(query)
        if proposal is None or response.stop_reason != "end_turn":
            return unsaved_reply(
                response.text,
                "本轮未写入长期记忆，模型没有调用 SaveMemory。"
                "请明确要保存的内容，或使用 /memory add <key> --pin <内容>。",
            )

        # 记录真正执行的本地调用并标注来源，保留工具 ID 配对，不再额外请求模型。
        call = ToolUseBlock(id=f"local_{uuid4().hex}", name="SaveMemory", input=proposal)
        origin = "模型未调用 SaveMemory，CodeTrail 根据本轮姓名请求发起本地确认。"
        if self.callbacks.on_memory_warning:
            self.callbacks.on_memory_warning(origin)
        result = await self._run_single_tool(call)
        self.messages.append({
            "role": "assistant",
            "content": [
                {"type": "text", "text": origin},
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input},
            ],
        })
        self.messages.append(make_tool_result_message([result]))
        if result["is_error"]:
            return "本轮未写入长期记忆。写入被拒绝或执行失败，原有记忆不变。"
        return "已将姓名保存到当前项目的长期记忆。可用 /memory 查看。"

    # ------------------------------------------------------------------
    # 流式事件转发
    # ------------------------------------------------------------------

    def _relay_stream_event(self, event: StreamEvent) -> None:
        """根据流事件类型调用对应的界面函数，让文本和工具状态及时显示出来。

        这里只负责通知界面，不执行工具。Task 的开始提示推迟到权限判断之后，
        因为流式阶段还没有完整参数，也不能确定用户会不会批准。
        """
        if event.type == "text" and self.callbacks.on_text:
            self.callbacks.on_text(event.data)
        elif event.type == "thinking" and self.callbacks.on_thinking:
            self.callbacks.on_thinking(event.data)
        elif event.type == "tool_use_start" and self.callbacks.on_tool_start:
            # 这些工具等参数收齐后再展示，避免重复显示或缺少参数。
            if event.data not in ("Task", "LoadSkill", "SaveMemory", "SearchMemory", "TodoWrite"):
                self.callbacks.on_tool_start(event.data, {})

    # ------------------------------------------------------------------
    # 工具执行
    # ------------------------------------------------------------------

    async def _execute_tools(
        self, tool_uses: list[ToolUseBlock]
    ) -> list[dict[str, Any]]:
        """执行模型在一次响应中请求的多个工具，返回可发回模型的结果列表。

        先并发运行只读工具，等它们结束后再逐个运行其他工具。
        实际执行顺序可能改变，但返回结果仍按模型最初的调用顺序排列，并带对应调用 ID。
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
        """为一次工具调用记录耗时和执行状态，再把工具结果交回调度循环。

        如果 _dispatch_tool() 已标明用户拒绝、工具不存在或跳过执行，就保留具体原因。
        其他执行失败统一记为 error。
        """
        # 工具和刚结束的模型调用是同级节点。调度期间的审批挂在工具下。
        with span("tool", name=tu.name, call_id=tu.id) as step:
            result = await self._dispatch_tool(tu)
            if result["is_error"] and step.status == "ok":
                step.status = "error"
            return result

    async def _dispatch_tool(self, tu: ToolUseBlock) -> dict[str, Any]:
        """按模型提供的名称查找工具，处理审批，执行工具并返回配对的 tool_result。

        只读工具、SAFE_TOOLS 和自动批准模式可跳过常规审批。用户拒绝时返回错误结果。
        工具执行后先更新验证状态，再把结果交给终端和模型。
        """
        if self.verification.stopped:
            # 同一批次剩余的调用仍需按 ID 配对返回，但不再执行。
            annotate(status="skipped")
            return {
                "type": "tool_result", "tool_use_id": tu.id,
                "content": "Verification stopped. Tool not executed.", "is_error": True,
            }
        tool = self.registry.get(tu.name)
        if not tool:
            annotate(status="unknown")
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
            # 保存记忆在工具内部校验并展示新旧值后单独确认，不受自动批准影响。
            and not isinstance(tool, SaveMemoryTool)
        )
        # 人工审核工具调用
        if needs_permission:
            if self.callbacks.ask_permission:
                allowed = await wait_for_approval(
                    self.callbacks.ask_permission(tu.name, _tool_use_summary(tu), tu.input)
                )
                if not allowed:
                    # 强制验证任务遇到拒绝就停止。普通任务仍把拒绝结果交给模型决定下一步。
                    if self.verification.required:
                        self.verification.status = "denied"
                        annotate(verification="denied")
                    return {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": "Tool use denied by user.",
                        "is_error": True,
                    }
            elif getattr(tool, "requires_explicit_approval", False):
                annotate(status="denied", error="missing_permission_handler")
                return {
                    "type": "tool_result", "tool_use_id": tu.id,
                    "content": "MCP tool requires approval, but no permission handler is available.",
                    "is_error": True,
                }

        # ---- 通知界面工具开始 ----
        if self.callbacks.on_tool_start:
            self.callbacks.on_tool_start(tu.name, tu.input)

        # ---- 执行工具 ----
        result = await tool.execute(tu.input, self.settings.working_dir)
        # 每个工具执行完就更新，确保同一批次里排在 Bash 后面的 TodoWrite 能读到测试结果。
        self.verification.observe(tu.name, tu.input, result)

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
        """清空内存中的消息、摘要和计划。保留用量统计。"""
        self.messages.clear()
        self.context_summary = ""
        self.plan.todos.clear()
        self._turn_count = 0

    def export_state(self) -> SessionState:
        """把当前消息、摘要、计划、累计轮数和用量转换成 SessionState 快照。

        先校验数据，再返回独立副本；不修改当前 Agent，也不直接写数据库。
        UI 保存会话前调用它，再把返回值交给 SessionStore.save()。
        客户端、工具和 API 凭据不放入快照；状态不合法时抛出 ValueError。
        """
        return SessionState.from_dict({
            "messages": self.messages,
            "turn_count": self._turn_count,
            "usage": {key: getattr(self.client.usage, key) for key in USAGE_KEYS},
            "context_summary": self.context_summary,
            "todos": self.plan.todos,
        })

    def restore_state(self, state: SessionState) -> None:
        """用传入快照替换 Agent 的消息、摘要、计划、累计轮数和用量。

        先校验并复制 state，全部通过后才修改内存；校验失败时原状态不变。
        启动恢复、切换或清空会话时使用。客户端和工具继续使用现有实例，
        不读取数据库、不请求模型，也不会重新执行历史中记录的工具。
        """
        checked = SessionState.from_dict(state.to_dict())
        usage = TokenUsage(**checked.usage)
        self.messages = checked.messages
        self._turn_count = checked.turn_count
        self.client.usage = usage
        self.context_summary = checked.context_summary
        self.plan.todos = checked.todos

    async def _prepare_context(
        self, system: str, tools: list[dict],
    ) -> tuple[str, list[dict[str, Any]]]:
        """为下一次主请求准备系统提示词和消息，必要时摘要旧交互或预览工具输出。"""
        self.settings.validate_context_settings()
        # 同一次用户输入内计划也会改变。每轮从基础提示词重新拼接并计入预算。
        system += self.plan.context()
        combined = with_summary(system, self.context_summary)
        budget = self.settings.context_budget
        output = self.settings.max_tokens

        def size(messages: list[dict]) -> int:
            return estimate_context(messages, combined, tools, output)

        estimate = size(self.messages)
        if estimate <= budget:
            return combined, self.messages
        if not self.settings.auto_compact:
            raise ContextBudgetError(
                f"Estimated context {estimate} exceeds budget {budget}; "
                "use /compact or increase context_budget."
            )
        starts = retention_starts(self.messages, self.settings.compact_keep_recent)
        # 从第 0 条开始会保留全部消息，超预算时至少需要摘要一次旧交互。
        starts = [start for start in starts if start > 0]
        # 当前交互无法再按用户输入切分。若仅靠预览就够用，免去一次摘要请求。
        if not starts or size(self.messages[starts[-1]:]) > budget:
            preview = fit_tool_results(self.messages, budget, size)
            if preview is not None:
                self._report_preview("main", estimate, size(preview))
                return combined, preview
        if not starts:
            raise ContextBudgetError(
                f"Estimated context {estimate} exceeds context_budget={budget}. "
                f"System, summary, tools and output reserve use about {size([])}. "
                "Tool previews cannot free enough space. "
                "No older interaction to summarize. Reduce input or increase context_budget."
            )
        with span("summary", mode="auto"):
            request = await self._summarize_history(starts, system, tools, require_budget=True)
        return with_summary(system, self.context_summary), request

    def _report_preview(self, target: str, before: int, after: int) -> None:
        """告知用户哪些请求使用了节选，不打印工具正文。"""
        with span("preview", target=target, before=before, after=after):
            if self.callbacks.on_compaction:
                self.callbacks.on_compaction(
                    f"Long tool output shortened for the {target} request "
                    f"(head and tail only, estimated {before} → {after})."
                )

    async def summarize_history(
        self, keep_recent: int | None = None, *, system: str | None = None,
        tools: list[dict] | None = None, require_budget: bool = False,
    ) -> bool:
        """用一次模型请求总结旧消息，成功后用新摘要和近期消息替换原上下文。

        keep_recent 指定近期消息保留目标，省略时读取 compact_keep_recent 配置。
        先按完整交互选出近期消息，再把其余旧消息与已有摘要一起交给当前模型总结。
        摘要请求不提供工具；响应完整、正文非空且上下文变小后，才替换内存状态。
        require_budget=True 时还要求压缩结果满足总预算，自动摘要使用这个选项。

        成功替换返回 True，没有旧消息可摘要返回 False；校验失败或请求异常向外抛出，
        原消息和摘要保持不变，但已产生的模型用量不会回滚。摘要不占主循环 max_turns。
        本函数不写数据库；由 UI 在手动摘要成功后或用户任务正常返回后保存。
        """
        self.settings.validate_context_settings()
        if keep_recent is None:
            keep_recent = self.settings.compact_keep_recent
        starts = retention_starts(self.messages, keep_recent)
        if not starts or starts[0] == 0:
            return False
        if system is None:
            system = self._system_prompt()
        system += self.plan.context()
        if tools is None:
            tools = tools_to_api_schema(self.registry.all_tools)
        with span("summary", mode="manual"):
            await self._summarize_history(starts, system, tools, require_budget=require_budget)
        return True

    async def _summarize_history(
        self, starts: list[int], system: str, tools: list[dict], *, require_budget: bool,
    ) -> list[dict[str, Any]]:
        """对旧交互做一次摘要。校验通过后更新历史，返回可发送的近期消息。"""
        budget = self.settings.context_budget
        output = self.settings.max_tokens
        removed = starts[0]
        if require_budget:
            # 先用已有摘要估算新摘要的占用量，生成后再按实际长度校验。
            combined = with_summary(system, self.context_summary)
            for removed in starts:
                if estimate_context(self.messages[removed:], combined, tools, output) <= budget:
                    break
            else:
                # 连当前交互都过大时，先确认去掉历史后有机会放下，避免无效摘要请求。
                if fit_tool_results(
                    self.messages[removed:], budget,
                    lambda items: estimate_context(items, system, tools, output),
                ) is None:
                    raise ContextBudgetError(
                        f"Current interaction exceeds context_budget={budget} even with tool "
                        "previews and no history. Reduce input or increase context_budget."
                    )
        retained = self.messages[removed:]

        def source_size(items: list[dict]) -> int:
            return estimate_context(
                summary_messages(self.context_summary, items), SUMMARY_PROMPT, None,
                self.settings.summary_max_tokens,
            )

        older = self.messages[:removed]
        material = fit_tool_results(older, budget, source_size)
        if material is None:
            raise ContextBudgetError(
                f"Summary source exceeds context_budget={budget} even with tool previews; "
                "increase the budget before summarizing."
            )
        if material is not older:
            self._report_preview("summary", source_size(older), source_size(material))
        if require_budget and self.callbacks.on_compaction:
            self.callbacks.on_compaction(f"Automatically summarizing {removed} older messages…")
        source = summary_messages(self.context_summary, material)
        response = await request_model(
            self.client, "summary", messages=source, system=SUMMARY_PROMPT, tools=None,
            max_tokens=self.settings.summary_max_tokens,
        )
        if response is None:
            raise ContextBudgetError(
                "Summary stream ended without a completed response. "
                "Check the connection and the provider's streaming response, then retry /compact."
            )
        # 仅展示响应元数据，不打印摘要正文、思考内容或工具参数。
        details = (
            f"stop_reason={response.stop_reason!r}, "
            f"output_tokens={response.usage.get('output_tokens', 'unknown')}, "
            f"text_chars={len(response.text.strip())}, "
            f"blocks={[type(block).__name__ for block in response.content_blocks]}"
        )
        if response.stop_reason == "max_tokens":
            raise ContextBudgetError(
                f"Summary reached its output limit summary_max_tokens="
                f"{self.settings.summary_max_tokens} ({details}). "
                "The response may be truncated; no partial summary was saved. "
                f"Try /config set summary_max_tokens {self.settings.summary_max_tokens * 2} "
                "and retry /compact. This increases the allowed output and may increase cost."
            )
        if response.tool_uses or response.stop_reason == "tool_use":
            raise ContextBudgetError(
                f"Summary requested tools even though none were provided ({details}). "
                "No tools were executed. Check that the model supports text-only summaries."
            )
        if response.stop_reason != "end_turn":
            raise ContextBudgetError(
                f"Summary did not report a normal completion ({details}). "
                "Expected Anthropic stop_reason='end_turn'; check the provider response."
            )
        if not response.text.strip():
            raise ContextBudgetError(
                f"Summary completed without final text ({details}). "
                "Thinking blocks do not count as a summary. Check the provider response."
            )
        summary = response.text.strip()
        before = estimate_context(
            self.messages, with_summary(system, self.context_summary),
            tools, self.settings.max_tokens,
        )
        after = estimate_context(
            retained, with_summary(system, summary), tools, self.settings.max_tokens,
        )
        if after >= before:
            raise ContextBudgetError("Summary did not reduce estimated context; context unchanged.")
        request = retained
        if require_budget and after > budget:
            combined = with_summary(system, summary)
            request = fit_tool_results(
                retained, budget, lambda items: estimate_context(items, combined, tools, output),
            )
            if request is None:
                raise ContextBudgetError(
                    f"Summarized context still exceeds budget ({after} > {budget}). "
                    "Context unchanged. Reduce input or increase context_budget."
                )
            self._report_preview("main", after, estimate_context(request, combined, tools, output))
        self.context_summary = summary
        self.messages = retained
        annotate(removed=removed, before=before, after=after)
        if self.callbacks.on_compaction:
            self.callbacks.on_compaction(
                f"Context summarized: {removed} older messages, "
                f"estimated budget {before} → {after}."
            )
        return request

    def compact_history(self, keep_recent: int = 6) -> None:
        """直接移除较早消息，只保留近期完整交互，不为被移除内容生成摘要。

        keep_recent 是消息条数软目标，最新交互超过目标时仍完整保留。
        先检查工具配对，错误时抛出 ValueError 并保持原历史。
        这是保留的纯裁剪接口；现在 /compact 使用 summarize_history()。
        不改变已有摘要、累计轮数或用量，也不保存数据库。
        """
        retained = compact_messages(self.messages, keep_recent)
        removed = len(self.messages) - len(retained)
        self.messages = retained
        logger.info("Compacted history: removed %d messages", removed)

    @property
    def turn_count(self) -> int:
        """跨所有用户输入累计的主循环请求轮数，不含摘要和子 Agent 请求。"""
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
