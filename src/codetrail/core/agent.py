"""CodeTrail 的 Agent 主循环。

实现用户消息、API 请求、工具执行和结果回传的循环。Agent 通过 APIClient 访问模型，通过回调连接界面，便于替换前端。面向单个 asyncio 事件循环设计，不保证线程安全。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from uuid import uuid4

from codetrail.config.settings import Settings
from codetrail.context.compaction import (
    MIN_OUTPUT_RESERVE,
    SHORT_HISTORY_TOKENS,
    SUMMARY_PROMPT,
    ContextBudgetError,
    deduplicate_reads,
    estimate_context,
    estimate_message_tokens,
    fit_request,
    older_user_inputs,
    quote_message,
    select_user_quotes,
    summary_messages,
    token_retention_starts,
    with_summary,
)
from codetrail.context.history import compact_messages, retention_starts
from codetrail.context.search_pruning import prune_search_results
from codetrail.context.tool_pruning import prune_tool_results
from codetrail.core.planning import Plan
from codetrail.core.skills import SkillCatalog
from codetrail.core.verification import Verification, requires_pytest
from codetrail.core.verifier import VERIFIER_TOOLS, Verifier
from codetrail.llm.api_client import (
    APIClient,
    AssistantResponse,
    StreamEvent,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
    request_model,
)
from codetrail.llm.prompts import MEMORY_PREFIX, build_system_prompt, tools_to_api_schema
from codetrail.memory.requests import name_proposal, requests_memory_write, unsaved_reply
from codetrail.memory.retrieval import format_memories, retrieve
from codetrail.memory.store import MemoryStore, MemoryStoreError
from codetrail.session.state import USAGE_KEYS, SessionState
from codetrail.session.store import workspace_key
from codetrail.session.tracing import annotate, span, wait_for_approval
from codetrail.tools import (
    BaseTool,
    SubAgentTool,
    ToolRegistry,
    ToolResult,
)
from codetrail.tools.extra_tests_tool import ReportTestConflictTool, SkipExtraTestsTool
from codetrail.tools.memory_tool import ConfirmMemory, SaveMemoryTool, SearchMemoryTool
from codetrail.tools.recall_tool import RecallToolResultTool
from codetrail.tools.skill_tool import LoadSkillTool
from codetrail.tools.todo_tool import TodoWriteTool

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
    "SkipExtraTests", "ReportTestConflict",
})

# 只有省略旧结果时才发送恢复工具定义。清理门槛与轨迹都扣除这笔固定开销。
RECALL_TOOL_TOKENS = estimate_context(
    [], "", tools_to_api_schema([RecallToolResultTool({})]), 0,
) - estimate_context([], "", [], 0)


# ============================================================================
# 主请求消息与 Agent 回调
# ============================================================================

@dataclass
class _MainViews:
    """保留主请求精简前后的消息，供预算试算、超限预览和逐步统计使用。"""

    original: list[dict]
    listed: list[dict]  # 先判断文件列表是否已用完。
    baseline: list[dict]  # 只做专项清理，用于比较通用清理额外省下的输入量。
    pruned: list[dict]  # 通用清理后，可安全生成首尾预览。
    deduplicated: list[dict]  # 最后去重，确保引用的文件正文仍在这份请求里。
    recall: RecallToolResultTool | None = None  # 只绑定本次实际省略的结果。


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
        client: APIClient | None = None,
        enforce_verification: bool = True,
        require_extra_tests: bool = False,
        verification_files: tuple[str, ...] = (),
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
        self.verification_files = verification_files
        self.verifier = Verifier("")
        # 关闭强制验收时仍保留命令结果，模型可以自主决定是否复测。
        self.enforce_verification = enforce_verification
        self.require_extra_tests = require_extra_tests
        self.registry.register(TodoWriteTool(self.plan, self.verification))
        self.memory_store = memory_store
        if memory_store is not None:
            if memory_store.workspace != workspace_key(settings.working_dir):
                raise ValueError("Memory store belongs to a different working directory.")
            self.registry.register(SearchMemoryTool(memory_store, settings))
            if self.callbacks.confirm_memory:
                self.registry.register(SaveMemoryTool(memory_store, self.callbacks.confirm_memory))
        self.client = client if client is not None else APIClient(settings)
        self.messages: list[dict[str, Any]] = []
        self.context_summary = ""
        self.user_quotes: list[str] = []
        self._original_inputs: dict[str, str] = {}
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

    @property
    def main_tools(self) -> list[BaseTool]:
        """只向主模型提供执行任务的工具，发生补测失败后再开放争议报告入口。"""
        return [
            tool for tool in self.registry.all_tools
            if tool.name not in VERIFIER_TOOLS
            and (tool.name != "ReportTestConflict" or self.verification.failed_code)
        ]

    def _request_tools(self, views: _MainViews) -> list[BaseTool]:
        """只在需要读回省略正文的请求里提供恢复工具，普通请求不额外发送工具定义。"""
        tools = self.main_tools
        if views.recall:
            tools.append(views.recall)
        return tools

    def _system_prompt(self) -> str:
        """生成本轮共用的基础提示词，临时恢复工具只随具体请求的工具定义发送。"""
        return build_system_prompt(
            self.settings,
            tool_names=[tool.name for tool in self.main_tools],
            skills=list(self.skills.entries.values()),
        )

    async def _recall_memories(
        self, query: str, system: str, tools: list[dict], messages: list[dict],
    ) -> str:
        """按本次主请求剩余空间加入相关记忆，每次用户输入只查一次。"""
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
        used = estimate_context(messages, combined, tools, self.settings.max_tokens)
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
        用来检索记忆、判断验证要求和保留原话，避免把指南里的示例当成用户要求。

        若本次任务必须通过测试，模型提前给出答案时，程序最多提醒它补验一次。
        停止时仍未通过验证，就返回程序根据实际结果生成的说明。
        会话保存由调用方负责。API 或预算异常会向外抛出，已写入的文件会保留。
        """
        query = user_input if memory_query is None else memory_query
        if query != user_input:
            self._original_inputs[str(len(self.messages))] = query
        self.messages.append(make_user_message(user_input))

        # 第 1 步，先确定本轮的验证模式，再生成模型可见的工具清单。
        check = self.verification
        required = self.enforce_verification and (
            self.require_extra_tests or requires_pytest(query, self.settings.working_dir)
        )
        # 工具表决定能否补测。用户的 --extra 或评测组配置决定是否必须补测。
        force_extra = self.require_extra_tests or query.lower().split(maxsplit=2)[:2] == [
            "/verify", "--extra",
        ]
        check.start(
            query, required, extra=force_extra, allow_extra="RunExtraTests" in self.registry,
        )
        self.verifier = Verifier(query, self.verification_files)
        # 两种补测模式都能报告断言冲突，只有自主补测能在执行前选择跳过。
        if check.extra_available:
            self.registry.register(ReportTestConflictTool(check))
        elif isinstance(self.registry.get("ReportTestConflict"), ReportTestConflictTool):
            self.registry.unregister("ReportTestConflict")
        if check.extra_available and not check.extra_required:
            self.registry.register(SkipExtraTestsTool(check))
        elif isinstance(self.registry.get("SkipExtraTests"), SkipExtraTestsTool):
            self.registry.unregister("SkipExtraTests")
        with span("prepare") as preparation:
            views = self._main_views(self.messages)
            base_system = self._system_prompt()
            tool_schemas = tools_to_api_schema(self._request_tools(views))
            preparation.data["tools"] = len(tool_schemas)
        if self.memory_store is not None:
            with span("memory"):
                base_system = await self._recall_memories(
                    query, base_system, tool_schemas, views.deduplicated,
                )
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
            # 第 2 步，每次都读取最新状态。上次 pytest 失败时，报错在 messages 里，
            # check.context() 会提醒模型根据报错修复，并按原范围复测。
            if turns:
                views = self._main_views(self.messages)
                tool_schemas = tools_to_api_schema(self._request_tools(views))
            system_prompt, request_messages, output_limit = await self._prepare_context(
                base_system + check.context(), tool_schemas, views=views,
            )
            # 自动摘要可能移除了部分原文，只把剩余历史中的引用交给本次工具调用。
            if self.messages is not views.original:
                views = self._main_views(self.messages)
                tool_schemas = tools_to_api_schema(self._request_tools(views))
            turns += 1
            self._turn_count += 1

            # ---- 消费 API 流式响应 ----
            response = await request_model(
                self.client, "main", messages=request_messages, system=system_prompt,
                tools=tool_schemas or None, on_event=relay, max_tokens=output_limit,
            )
            if response is None:
                annotate(status="no_response")
                final_text = "[Error: no response from API]"
                stop_notice = "模型未返回完整响应。"
                break

            # 第 3 步，两项检查都通过后才接受增强验证任务的最终答复。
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
                if (
                    response.stop_reason == "max_tokens"
                    and output_limit < self.settings.max_tokens
                    and self.callbacks.on_compaction
                ):
                    self.callbacks.on_compaction(
                        f"Reply reached the temporary limit of {output_limit} tokens "
                        "and may be incomplete."
                    )
                annotate(status=response.stop_reason)
                break

            # 只在这批工具产生新的测试失败时提示用户，避免模型每读一次文件就重复提示。
            previous_failures = check.failures
            # 恢复工具仅在当前批次可读，异常或取消时也要释放原文引用。
            if views.recall:
                self.registry.register(views.recall)
            try:
                tool_results = await self._execute_tools(response.tool_uses)
            finally:
                if views.recall:
                    self.registry.unregister(views.recall.name)
            self.messages.append(make_tool_result_message(tool_results))
            if check.stop_reason:
                annotate(status=check.stop_reason)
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
            from codetrail.core.sub_agent import _last_assistant_text  # noqa: PLC0415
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

    def _verification_notice(self, message: str, *, reason: str = "") -> None:
        """在 /trace 中记下触发纠错的原因，并通知终端显示提示。

        真正发给模型的测试输出和纠错要求，会在主循环准备下一次请求时一起送出。
        """
        with span("correction", reason=reason or self.verification.status):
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
            if event.data not in (
                "Task", "LoadSkill", "SaveMemory", "SearchMemory", "TodoWrite", "RunExtraTests",
                "SkipExtraTests", "ReportTestConflict",
            ):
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

        # 已有测试通过后先复测锁定的失败用例。新版本首次通过时才请验证器设计用例。
        check = self.verification
        for tu in write_ops:
            result = await self._run_single_tool(tu)
            if tu.name == "Bash" and not result["is_error"]:
                if check.retry_extra:
                    await self._retry_extra_tests(result)
                elif check.review_due and (check.required or self.verifier.changed):
                    await self._review_tests(result)
            results[tu.id] = result

        # 结果列表保持模型请求的原始顺序。
        return [results[tu.id] for tu in tool_uses]

    async def _review_tests(self, original: dict[str, Any]) -> None:
        """把验证器的有效决策送交审批和执行，再将结论并入原 pytest 回复。

        仅强制补测遇到输出截断时额外请求一次。两次生成都不执行残缺的用例。
        """
        check = self.verification
        if self.callbacks.on_verification:
            self.callbacks.on_verification("已有测试通过，独立验证器正在核对需求与测试覆盖。")
        for concise in (False, True):
            call = await self.verifier.review(
                self.client, self.settings, self.registry, check.targets or (), original["content"],
                mandatory=check.extra_required, concise=concise,
            )
            if concise or not check.extra_required or not self.verifier.truncated:
                break
            self._verification_notice(
                "验证器输出达到上限，正在重新请求一个最小补测用例。",
                reason="verifier_truncated",
            )
        if call is None:
            # 缺少有效决策不能当作主动跳过。按需模式只保留已有结果，强制模式禁止交付。
            if check.extra_required:
                check.status = "review_failed"
                check.review_truncated = self.verifier.truncated
                original["is_error"] = True
            else:
                check.record_decision("unreported", "invalid_review")
            original["content"] += "\n独立验证器未给出有效决策，未执行补测。"
            return

        # 主模型只请求了 Bash，不把验证器的调用 ID、推理或独立消息写进主历史。
        result = await self._run_single_tool(call, origin="verifier")
        original["content"] += f"\n\n独立验证器 · {call.name}\n{result['content']}"
        original["is_error"] = result["is_error"]
        if check.failed_code:
            # 只有真正失败的断言需要主模型结合需求审查。
            original["content"] += f"\n失败的补测源码\n{check.failed_code}"
        elif result["is_error"] and check.extra_required and not check.stopped:
            check.status = "review_failed"

    async def _retry_extra_tests(self, original: dict[str, Any]) -> None:
        """按原审批流程复测保存的源码，把结果并入触发复测的 Bash 回复。"""
        call = ToolUseBlock(
            f"local_{uuid4().hex}", "RunExtraTests", {"code": self.verification.failed_code},
        )
        retry = await self._run_single_tool(call, origin="retry")
        # 模型只发起了 Bash 调用。复测单独记轨迹，但消息中只回复原调用 ID。
        original["content"] += f"\n\n自动复测原补充用例\n{retry['content']}"
        original["is_error"] = retry["is_error"]

    async def _run_single_tool(
        self, tu: ToolUseBlock, *, origin: str = "main",
    ) -> dict[str, Any]:
        """为一次工具调用记录耗时和执行状态，再把工具结果交回调度循环。

        如果 _dispatch_tool() 已标明用户拒绝、工具不存在或跳过执行，就保留具体原因。
        其他执行失败统一记为 error。
        """
        # 工具和刚结束的模型调用是同级节点。调度期间的审批挂在工具下。
        with span("tool", name=tu.name, call_id=tu.id) as step:
            if origin == "retry":
                annotate(auto_retry=True)
            result = await self._dispatch_tool(tu, origin=origin)
            if result["is_error"] and step.status == "ok":
                step.status = "error"
            return result

    async def _dispatch_tool(self, tu: ToolUseBlock, *, origin: str = "main") -> dict[str, Any]:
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

        # 记录被拦截的原因，区分没有执行的请求和真正的 pytest 失败。
        if tu.name == "RunExtraTests":
            if not self.verification.ready_for_extra:
                annotate(status="skipped", reason="suite_not_passed")
                return {
                    "type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                    "content": "Run the existing pytest suite successfully after edits first.",
                }
            failed = self.verification.failed_code
            if failed and tu.input.get("code") != failed:
                annotate(status="skipped", reason="saved_case_required")
                return {
                    "type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                    "content": "Cannot replace the failed case. Check its expected result.",
                }
            if failed and not self.verification.changed_since_failure:
                annotate(status="skipped", reason="unchanged_after_failure")
                return {
                    "type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                    "content": "No content change. Check the assertion against the spec.",
                }
        if origin == "main" and tu.name in VERIFIER_TOOLS:
            annotate(status="skipped", reason="verifier_only")
            return {
                "type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                "content": "Only the independent verifier can select extra tests. Run pytest.",
            }
        if (
            origin == "verifier" and tu.name == "RunExtraTests"
            and not self.verification.extra_required
        ):
            # 验证器提出补测和用户批准执行是两件事。只记录约定的原因类别。
            self.verification.record_decision("run", tu.input.get("reason", ""))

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
                    "content": f"{tu.name} requires approval, but no handler is available.",
                    "is_error": True,
                }

        # ---- 通知界面工具开始 ----
        if self.callbacks.on_tool_start:
            self.callbacks.on_tool_start(tu.name, tu.input)

        # ---- 执行工具 ----
        result = await tool.execute(tu.input, self.settings.working_dir)
        if tu.name in {"Read", "Edit", "Write"} and not result.is_error and tu.input.get("path"):
            self.verifier.observe(tu.name, tu.input["path"], result.changed)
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
        """清空内存中的消息、摘要、原话和计划，保留用量统计。"""
        self.messages.clear()
        self.context_summary = ""
        self.user_quotes.clear()
        self._original_inputs.clear()
        self.plan.todos.clear()
        self._turn_count = 0

    def export_state(self) -> SessionState:
        """把当前消息、摘要、原话、计划、累计轮数和用量转换成会话快照。

        先校验数据，再返回独立副本；不修改当前 Agent，也不直接写数据库。
        UI 保存会话前调用它，再把返回值交给 SessionStore.save()。
        客户端、工具和 API 凭据不放入快照；状态不合法时抛出 ValueError。
        """
        return SessionState.from_dict({
            "messages": self.messages,
            "turn_count": self._turn_count,
            "usage": {key: getattr(self.client.usage, key) for key in USAGE_KEYS},
            "context_summary": self.context_summary,
            "user_quotes": self.user_quotes,
            "original_inputs": self._original_inputs,
            "todos": self.plan.todos,
        })

    def restore_state(self, state: SessionState) -> None:
        """用快照恢复消息、摘要、原话、计划、累计轮数和用量。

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
        self.user_quotes = checked.user_quotes
        self._original_inputs = checked.original_inputs
        self.plan.todos = checked.todos

    def _retain_messages(self, retained: list[dict]) -> None:
        """移除历史前缀后，把仍保留的 Skill 等原始输入移到对应的新下标。"""
        removed = len(self.messages) - len(retained)
        self._original_inputs = {
            str(int(index) - removed): text for index, text in self._original_inputs.items()
            if int(index) >= removed
        }
        self.messages = retained

    def _with_user_quotes(self, messages: list[dict], remaining: int) -> list[dict]:
        """按本次请求的剩余空间附上历史原话，不把参考消息写回对话。"""
        quotes, _ = select_user_quotes(
            self.user_quotes, min(self.settings.compact_user_tokens, remaining),
        )
        return [quote_message(quotes), *messages] if quotes else messages

    def _read_view(self, messages: list[dict]) -> list[dict]:
        """为单次请求省略重复的读取内容，原始历史仍用于会话保存和重新切分。"""
        if not self.settings.deduplicate_reads:
            return messages
        return deduplicate_reads(messages, self.settings.working_dir)

    def _main_views(self, messages: list[dict]) -> _MainViews:
        """准备主请求的消息副本，通用清理额外省下足够的 Token 才整批采用。"""
        listed = messages
        if self.settings.prune_search_results:
            listed = prune_search_results(messages, self.settings.working_dir)
        baseline = self._read_view(listed)
        if self.settings.prune_tool_results and RecallToolResultTool.name not in self.registry:
            candidate, outputs = prune_tool_results(listed, self.settings.tool_prune_protect_tokens)
            if candidate is not listed:
                # 两边都做读取去重，避免把本来就能省下的重复行计入批量清理的收益。
                reduced = self._read_view(candidate)
                saved = (
                    estimate_message_tokens(baseline) - estimate_message_tokens(reduced)
                    - RECALL_TOOL_TOKENS
                )
                if saved >= self.settings.tool_prune_min_tokens:
                    # 未达标的候选不会向模型提供引用或恢复工具。
                    recall = RecallToolResultTool(outputs)
                    return _MainViews(messages, listed, baseline, candidate, reduced, recall)
        return _MainViews(messages, listed, baseline, listed, baseline)

    def _retention_starts(self, view: list[dict], keep_recent: int | None = None) -> list[int]:
        """按本次要发送的消息大小选择摘要切分点，显式传入条数时沿用按条数保留的规则。"""
        if keep_recent is not None:
            return retention_starts(view, keep_recent)
        if self.settings.compact_recent_tokens:
            return token_retention_starts(view, self.settings.compact_recent_tokens)
        return retention_starts(view, self.settings.compact_keep_recent)

    async def _prepare_context(
        self, system: str, tools: list[dict], *, views: _MainViews | None = None,
    ) -> tuple[str, list[dict[str, Any]], int]:
        """为本次主请求选好提示词、消息和输出上限，优先保留本轮完整输入。"""
        self.settings.validate_context_settings()
        # 同一次用户输入内计划也会改变。每轮从基础提示词重新拼接并计入预算。
        system += self.plan.context()
        combined = with_summary(system, self.context_summary)
        budget = self.settings.context_budget
        output = self.settings.max_tokens

        def input_size(messages: list[dict]) -> int:
            """只计算主请求的输入，剩下的预算才可分给本轮输出。"""
            return estimate_context(messages, combined, tools, 0)

        def keep_history() -> tuple[str, list[dict], int] | None:
            """在不改写历史的前提下，尝试通过工具预览和临时调整输出上限放下请求。"""
            fit = fit_request(views.pruned, budget, output, input_size, deduplicated=view)
            if fit is None:
                return None
            request, limit = fit
            used = input_size(request)
            self._report_main_reductions(views, request, input_size)
            if request is not view and request is not views.pruned:
                self._report_preview("main", input_size(views.pruned) + output, used + output)
            self._report_output_limit("main", output, limit)
            return combined, self._with_user_quotes(request, budget - used - limit), limit

        # 先在本地精简工具结果，再决定是否需要摘要。
        views = views or self._main_views(self.messages)
        view = views.deduplicated
        estimate = input_size(view) + output
        if estimate <= budget:
            self._report_main_reductions(views, view, input_size)
            return combined, self._with_user_quotes(view, budget - estimate), output
        if not self.settings.auto_compact:
            raise ContextBudgetError(
                f"Estimated context {estimate} exceeds budget {budget}; "
                "use /compact or increase context_budget."
            )
        starts = [start for start in self._retention_starts(view) if start > 0]
        # 旧内容很少，或只剩当前任务也会超限时，先试本地调整，避免白做一次摘要。
        try_local_first = (
            not starts
            or input_size(view[starts[-1]:]) + output > budget
            or (
                not self.context_summary
                and estimate_message_tokens(self._read_view(self.messages[:starts[0]]))
                <= SHORT_HISTORY_TOKENS
            )
        )
        if try_local_first:
            local = keep_history()
            if local is not None:
                return local
        if not starts:
            raise ContextBudgetError(
                f"Full current interaction cannot fit context_budget={budget} even with "
                f"tool previews and {min(output, MIN_OUTPUT_RESERVE)} output tokens. "
                f"System, summary and tools use about {input_size([])} tokens. "
                "Input kept intact. Increase context_budget if the model allows it."
            )
        with span("summary", mode="auto"):
            request = await self._summarize_history(
                view, starts, system, tools, require_budget=True,
            )
            if request is None:
                # 本地调整已试过时不重复计算。未采用的摘要不参与后续请求。
                local = None if try_local_first else keep_history()
                if local is None:
                    raise ContextBudgetError(
                        "Summary did not reduce estimated context and the original history "
                        f"cannot fit context_budget={budget} after local adjustments."
                    )
                annotate(fallback="output_limit" if local[2] < output else "preview")
                return local
        messages, limit = request
        return with_summary(system, self.context_summary), messages, limit

    def _report_main_reductions(
        self, views: _MainViews, sent: list[dict],
        size: Callable[[list[dict]], int] = estimate_message_tokens,
    ) -> None:
        """只统计最终主请求实际采用的精简步骤，预览替代去重时不重复记账。"""
        self._report_reduction("search_prune", "main", views.original, views.listed, size)
        if sent is views.deduplicated:
            self._report_reduction("read_dedup", "main", views.listed, views.baseline, size)
            self._report_reduction("tool_prune", "main", views.baseline, sent, size)
        else:
            self._report_reduction("tool_prune", "main", views.listed, views.pruned, size)

    @staticmethod
    def _report_reduction(
        kind: str, target: str, original: list[dict], view: list[dict],
        size: Callable[[list[dict]], int] = estimate_message_tokens,
    ) -> None:
        """只记录本次请求实际省略了几条工具结果、少发了多少估算 Token，不记录正文。"""
        if original is view:
            return
        count = sum(
            a != b
            for old, new in zip(original, view, strict=True) if old is not new
            for a, b in zip(old["content"], new["content"], strict=True)
        )
        if count:
            with span(kind, target=target, count=count) as event:
                overhead = RECALL_TOOL_TOKENS if kind == "tool_prune" else 0
                event.data["saved_tokens"] = size(original) - size(view) - overhead

    def _report_output_limit(self, target: str, configured: int, limit: int) -> None:
        """记录本次临时让给输入的输出空间，提示用户设置本身没有改变。"""
        if limit < configured:
            with span("output_budget", target=target, before=configured, after=limit):
                if self.callbacks.on_compaction:
                    self.callbacks.on_compaction(
                        f"User input kept. Output limit for this {target} request only: "
                        f"{configured} → {limit} tokens."
                    )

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
        """用一次模型请求总结旧消息，成功后保留新摘要、少量原话和近期消息。

        默认按 compact_recent_tokens 保留原文，设为 0 时用 compact_keep_recent 条消息。
        显式传入 keep_recent 可临时指定本次按条数保留。
        先按完整交互选出近期消息，再把其余旧消息与已有摘要一起交给当前模型总结。
        摘要请求不提供工具；响应完整、正文非空且上下文变小后，才替换内存状态。
        require_budget=True 时还要求压缩结果满足总预算，自动摘要使用这个选项。

        成功替换返回 True，没有旧消息或新摘要没省空间时返回 False。其他错误向外抛出，
        原消息和摘要保持不变，但已产生的模型用量不会回滚。摘要不占主循环 max_turns。
        本函数不写数据库；由 UI 在手动摘要成功后或用户任务正常返回后保存。
        """
        self.settings.validate_context_settings()
        views = self._main_views(self.messages)
        view = views.deduplicated
        starts = self._retention_starts(view, keep_recent)
        with span("summary", mode="manual"):
            if not starts or starts[0] == 0:
                annotate(status="skipped", reason="no_older_messages")
                if self.callbacks.on_compaction:
                    self.callbacks.on_compaction(
                        "No older complete interactions to summarize. "
                        "All messages fit the retention target or belong to the latest interaction."
                    )
                return False
            if system is None:
                system = self._system_prompt()
            system += self.plan.context()
            if tools is None:
                tools = tools_to_api_schema(self._request_tools(views))
            request = await self._summarize_history(
                view, starts, system, tools, require_budget=require_budget,
            )
            return request is not None

    async def _summarize_history(
        self, view: list[dict], starts: list[int], system: str,
        tools: list[dict], *, require_budget: bool,
    ) -> tuple[list[dict[str, Any]], int] | None:
        """用有效摘要替换旧交互，返回主请求消息和输出上限。没省空间时不替换并返回 None。"""
        budget = self.settings.context_budget
        output = self.settings.max_tokens
        combined = with_summary(system, self.context_summary)
        before = estimate_context(view, combined, tools, output)
        annotate(before=before)
        # 切分后部分候选已进入摘要。按剩下的真实历史重新判断清理收益与去重引用。
        for removed in starts:
            kept_views = self._main_views(self.messages[removed:])
            if not require_budget:
                break
            # 先用已有摘要估算新摘要的占用量，生成后再按实际长度校验。
            if estimate_context(kept_views.deduplicated, combined, tools, output) <= budget:
                break
        else:
            # 连当前交互都过大时，先确认去掉历史后有机会放下，避免无效摘要请求。
            if fit_request(
                kept_views.pruned, budget, output,
                lambda items: estimate_context(items, system, tools, 0),
                deduplicated=kept_views.deduplicated,
            ) is None:
                annotate(reason="current_too_large")
                raise ContextBudgetError(
                    f"Current interaction exceeds context_budget={budget} even with tool "
                    "previews, reduced output reserve and no history. Input kept intact."
                )
        retained = kept_views.original
        kept = kept_views.pruned
        request = kept_views.deduplicated

        def source_size(items: list[dict]) -> int:
            """估算摘要请求的输入，计入旧摘要和消息序列化后的包装。"""
            return estimate_context(
                summary_messages(self.context_summary, items), SUMMARY_PROMPT, None, 0,
            )

        older = self.messages[:removed]
        # 摘要模型看不到近期消息，必须在前缀内重新找重复项，不能照搬主请求的说明。
        source_view = self._read_view(older)
        annotate(older_tokens=estimate_message_tokens(source_view))
        # 上轮长输入在这一轮可能已成为历史，摘要请求也要能为原文腾出空间。
        configured = self.settings.summary_max_tokens
        source_fit = fit_request(older, budget, configured, source_size, deduplicated=source_view)
        if source_fit is None:
            annotate(reason="source_too_large")
            raise ContextBudgetError(
                f"Summary source exceeds context_budget={budget} even with tool previews; "
                "increase the budget before summarizing."
            )
        material, summary_limit = source_fit
        if material is source_view:
            self._report_reduction("read_dedup", "summary", older, material, source_size)
        elif material is not older:
            self._report_preview(
                "summary", source_size(older) + configured, source_size(material) + configured,
            )
        self._report_output_limit("summary", configured, summary_limit)
        if require_budget and self.callbacks.on_compaction:
            self.callbacks.on_compaction(f"Automatically summarizing {removed} older messages…")
        source = summary_messages(self.context_summary, material)
        try:
            response = await request_model(
                self.client, "summary", messages=source, system=SUMMARY_PROMPT, tools=None,
                max_tokens=summary_limit,
            )
        except Exception:
            annotate(reason="request_error")
            raise
        if response is None:
            annotate(reason="no_response")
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
            annotate(reason="output_limit")
            if summary_limit < configured:
                raise ContextBudgetError(
                    f"Summary reached its temporary output limit of {summary_limit} tokens "
                    f"({details}). Input kept intact. No partial summary was saved."
                )
            raise ContextBudgetError(
                f"Summary reached its output limit summary_max_tokens="
                f"{self.settings.summary_max_tokens} ({details}). "
                "The response may be truncated; no partial summary was saved. "
                f"Try /config set summary_max_tokens {self.settings.summary_max_tokens * 2} "
                "and retry /compact. This increases the allowed output and may increase cost."
            )
        if response.tool_uses or response.stop_reason == "tool_use":
            annotate(reason="tool_requested")
            raise ContextBudgetError(
                f"Summary requested tools even though none were provided ({details}). "
                "No tools were executed. Check that the model supports text-only summaries."
            )
        if response.stop_reason != "end_turn":
            annotate(reason="abnormal_stop")
            raise ContextBudgetError(
                f"Summary did not report a normal completion ({details}). "
                "Expected Anthropic stop_reason='end_turn'; check the provider response."
            )
        if not response.text.strip():
            annotate(reason="empty_summary")
            raise ContextBudgetError(
                f"Summary completed without final text ({details}). "
                "Thinking blocks do not count as a summary. Check the provider response."
            )
        summary = response.text.strip()
        # 比较同一主请求替换前后的估算值。此时尚未添加可选原话，也未改动历史。
        combined = with_summary(system, summary)
        after = estimate_context(request, combined, tools, output)
        annotate(candidate_tokens=after)
        if after >= before:
            annotate(status="skipped", reason="no_reduction")
            if self.callbacks.on_compaction:
                self.callbacks.on_compaction(
                    f"Summary skipped: estimated context did not shrink ({before} → {after}). "
                    "Original history kept."
                )
            return None
        main_limit = output
        if require_budget and after > budget:
            fit = fit_request(
                kept, budget, output, lambda items: estimate_context(items, combined, tools, 0),
                deduplicated=request,
            )
            if fit is None:
                annotate(reason="still_over_budget")
                raise ContextBudgetError(
                    f"Summarized context still exceeds budget ({after} > {budget}). "
                    "Context unchanged after tool previews and output adjustment."
                )
            fitted, main_limit = fit
            if fitted is not request and fitted is not kept:
                before_preview = estimate_context(kept, combined, tools, output)
                preview_size = estimate_context(fitted, combined, tools, output)
                self._report_preview("main", before_preview, preview_size)
            self._report_output_limit("main", output, main_limit)
        else:
            fitted = request
        if require_budget:
            self._report_main_reductions(kept_views, fitted)
        request = fitted
        # 只从本次移除的交互补充原话。不能为保留原话挤掉近期消息或抵消压缩收益。
        limit = min(self.settings.compact_user_tokens, budget - after, before - after - 1)
        candidates = self.user_quotes + older_user_inputs(older, self._original_inputs)
        quotes, cost = select_user_quotes(candidates, limit)
        # 校验全部通过后才一起替换，失败时旧摘要、原话和完整消息都保留。
        self.context_summary = summary
        self.user_quotes = quotes
        self._retain_messages(retained)
        # 试替换用相同的输出预留比较摘要收益，最终用量按这次真正发出的请求记录。
        if quotes:
            request = [quote_message(quotes), *request]
        after = estimate_context(request, combined, tools, main_limit)
        annotate(
            removed=removed, after=after,
            kept_messages=len(retained), kept_tokens=estimate_message_tokens(retained),
            quote_count=len(quotes), quote_tokens=cost,
        )
        if self.callbacks.on_compaction:
            self.callbacks.on_compaction(
                f"Context summarized: {removed} older messages, "
                f"estimated budget {before} → {after}."
            )
        return request, main_limit

    def compact_history(self, keep_recent: int = 6) -> None:
        """直接移除较早消息，只保留近期完整交互，不为被移除内容生成摘要。

        keep_recent 是消息条数软目标，最新交互超过目标时仍完整保留。
        先检查工具配对，错误时抛出 ValueError 并保持原历史。
        这是保留的纯裁剪接口；现在 /compact 使用 summarize_history()。
        不改变已有摘要、累计轮数或用量，也不保存数据库。
        """
        retained = compact_messages(self.messages, keep_recent)
        removed = len(self.messages) - len(retained)
        self._retain_messages(retained)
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
