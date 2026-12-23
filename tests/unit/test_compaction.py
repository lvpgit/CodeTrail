"""摘要的事务性、预算检查与工具循环测试；全部使用模拟模型。"""

import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from codetrail.context.compaction import (
    MIN_OUTPUT_RESERVE,
    SUMMARY_PROMPT,
    ContextBudgetError,
    estimate_context,
    older_user_inputs,
    quote_message,
    select_user_quotes,
    summary_messages,
    with_summary,
)
from codetrail.context.history import compact_messages, validate_history
from codetrail.core.agent import Agent, AgentCallbacks, make_user_message
from codetrail.llm.api_client import ThinkingBlock
from codetrail.llm.prompts import tools_to_api_schema
from codetrail.session.store import SessionStore
from codetrail.session.tracing import span
from codetrail.tools import ToolResult
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response
from tests.unit.test_history_compaction import text_reply, tool_call, tool_results


@pytest.fixture
def agent(settings, mock_registry, monkeypatch):
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **k: "system")
    settings.summary_max_tokens = 128
    settings.compact_recent_tokens = 0  # 本组按消息条数验证旧切分边界。
    settings.compact_keep_recent = 6
    instance = Agent(settings, mock_registry)
    instance.messages = [
        item for index in range(5)
        for item in (make_user_message(f"task-{index}:" + "x" * 1500), text_reply())
    ]
    instance.client = MockAPIClient([make_text_response("Tasks completed; tests not run.")])
    return instance


def test_quotes_keep_complete_recent_inputs_within_budget():
    """确认原话按最新一次出现去重，长输入整条跳过，消息包装也计入预算。"""
    first, last = 'A"\n甲', "B\\乙"
    selected, cost = select_user_quotes([first, last], 512)
    assert selected == [first, last]
    candidates = [last, "很早" * 50, first, "太长" * 800, last]
    assert select_user_quotes(candidates, cost) == (selected, cost)
    assert select_user_quotes(candidates, cost - 1)[0] == [last]
    assert select_user_quotes(candidates, 0) == ([], 0)
    base = [make_user_message("继续")]
    actual = estimate_context([quote_message(selected), *base], "", [], 0)
    assert actual - estimate_context(base, "", [], 0) <= cost
    assert older_user_inputs([make_user_message("/skill old\n\n旧版附加指南")], {}) == []


async def test_quotes_survive_repeated_summary_and_skill_restart(agent, tmp_path):
    """跨两次摘要和一次重启，验证只有用户输入进入原话，旧指令不会反复写回历史。"""
    agent.messages = [
        make_user_message("保持大小写"), tool_call("a"), tool_results("a"), text_reply("x" * 1800),
    ]
    raw = "/skill review 检查命名"
    agent.client = MockAPIClient([make_text_response(value) for value in (
        "已读", "简短摘要", "记下了", "继续", "新摘要",
    )])
    await agent.run(raw + "\n\n指南" + "x" * 1600, memory_query=raw)
    assert await agent.summarize_history(2)
    assert agent.user_quotes == ["保持大小写"]
    store = SessionStore(tmp_path / "sessions.db")
    store.save("test", agent.export_state(), tmp_path, "mock")
    agent.clear_history()
    assert not agent.user_quotes and not agent.export_state().original_inputs
    agent.restore_state(store.load("test", tmp_path).state)
    assert agent.export_state().original_inputs == {"0": raw}
    await agent.run("保持大小写")
    await agent.run("改用下划线")
    assert await agent.summarize_history(2)
    assert agent.user_quotes == [raw, "保持大小写"]
    assert not agent.export_state().original_inputs
    assert agent.messages[0]["content"] == "改用下划线"
    assert len(agent.messages) == 2
    assert agent.client.call_count == 5


async def test_quote_budget_yields_to_current_input_without_resummarizing(agent):
    """总预算收紧或关闭原话时，保留完整当前请求，不再调用模型或改写快照。"""
    agent.messages = [make_user_message("现在改用下划线")]
    agent.context_summary = "旧任务"
    agent.user_quotes = ["用短横线"]
    system, request, limit = await agent._prepare_context("system", [])
    assert limit == agent.settings.max_tokens
    assert request == [quote_message(agent.user_quotes), *agent.messages]
    agent.settings.context_budget = estimate_context(agent.messages, system, [], 1024)
    assert (await agent._prepare_context("system", []))[1] == agent.messages
    agent.settings.context_budget = 32000
    agent.settings.compact_user_tokens = 0
    assert (await agent._prepare_context("system", []))[1] == agent.messages
    assert agent.user_quotes == ["用短横线"] and agent.client.call_count == 0


async def test_quote_overhead_cannot_cancel_summary_savings(agent):
    """若加回原话会比压缩前更大，只保留摘要和近期消息。"""
    agent.messages = [
        make_user_message("保留签名"), text_reply("x" * 240), make_user_message("继续"),
    ]
    assert await agent.summarize_history(1, system="system", tools=[])
    assert agent.context_summary and agent.messages == [make_user_message("继续")]
    assert not agent.user_quotes


async def test_manual_merges_previous_summary_and_preserves_recent_tool_chain(agent):
    agent.context_summary = "Earlier constraint: do not install dependencies."
    agent.messages.extend([
        make_user_message("latest"), tool_call("a"), tool_results("a"), text_reply(),
    ])
    original = deepcopy(agent.messages)
    displayed = []
    agent.callbacks = AgentCallbacks(on_text=displayed.append)
    agent._execute_tools = AsyncMock()

    assert await agent.summarize_history()

    request = agent.client.requests[0]
    assert request["tools"] is None
    assert request["max_tokens"] == 128
    assert request["system"] == SUMMARY_PROMPT
    source = json.loads(request["messages"][0]["content"])
    assert source["previous_summary"] == "Earlier constraint: do not install dependencies."
    assert source["older_messages"] == original[:-6]
    assert agent.messages == original[-6:]
    validate_history(agent.messages)
    assert agent.context_summary == "Tasks completed; tests not run."
    assert agent.turn_count == 0
    assert agent.client.usage.input_tokens == 10
    assert displayed == []
    agent._execute_tools.assert_not_called()


async def test_repeated_summary_uses_existing_summary(agent):
    await agent.summarize_history()
    previous = agent.context_summary
    agent.messages.extend([make_user_message("new"), text_reply()] * 3)
    agent.client = MockAPIClient([make_text_response("Merged notes.")])
    await agent.summarize_history()
    source = json.loads(agent.client.requests[0]["messages"][0]["content"])
    assert source["previous_summary"] == previous
    assert "task-0" not in json.dumps(source["older_messages"])


@pytest.mark.parametrize("keep_recent", [12, 18])
@pytest.mark.parametrize("automatic", [False, True])
async def test_manual_and_auto_use_configured_retention(agent, keep_recent, automatic):
    agent.settings.compact_keep_recent = keep_recent
    agent.messages *= 3
    original = deepcopy(agent.messages)
    if automatic:
        agent.settings.context_budget = estimate_context(original, "system", [], 1024) - 1
        await agent._prepare_context("system", [])
    else:
        await agent.summarize_history()
    assert agent.messages == original[-keep_recent:]
    source = json.loads(agent.client.requests[0]["messages"][0]["content"])
    assert source["older_messages"] == original[:-keep_recent]


async def test_explicit_retention_overrides_config(agent):
    agent.settings.compact_keep_recent = 12
    original = deepcopy(agent.messages)
    await agent.summarize_history(keep_recent=4)
    assert agent.messages == original[-4:]


@pytest.mark.parametrize("kind,cause", [
    ("empty", "empty_summary"), ("truncated", "output_limit"), ("tool", "tool_requested"),
    ("exception", "request_error"), ("cancel", None), ("no_done", "no_response"),
    ("abnormal", "abnormal_stop"),
])
async def test_failed_summary_does_not_mutate_context(agent, kind, cause):
    """区分摘要中断的原因，并保留上次的原话、摘要和待处理消息。"""
    agent.context_summary = "old notes"
    agent.user_quotes = ["keep this"]
    original = deepcopy(agent.messages)
    if kind in ("exception", "cancel", "no_done"):
        async def broken(**kwargs):
            if kind == "exception":
                raise RuntimeError("network unavailable")
            if kind == "cancel":
                raise asyncio.CancelledError()
            return
            yield  # 保留异步生成器接口，但不产生完整响应。
        agent.client.stream_message = broken
    else:
        response = make_text_response(" " if kind == "empty" else "summary")
        if kind == "truncated":
            response.stop_reason = "max_tokens"
        elif kind == "tool":
            response = make_tool_use_response("Echo", "bad", {"message": "do not execute"})
        elif kind == "abnormal":
            response.stop_reason = "stop"
        agent.client = MockAPIClient([response])
    agent._execute_tools = AsyncMock()
    error = asyncio.CancelledError if kind == "cancel" else (
        RuntimeError if kind == "exception" else ContextBudgetError
    )
    with span("test") as root, pytest.raises(error):
        await agent.summarize_history()
    step, = root.children
    assert step.status == ("cancelled" if kind == "cancel" else "error")
    assert step.data.get("reason") == cause
    assert agent.messages == original
    assert agent.context_summary == "old notes"
    assert agent.user_quotes == ["keep this"]
    agent._execute_tools.assert_not_called()


async def test_manual_skips_larger_summary_without_losing_history_or_usage(agent):
    """完整摘要更长时保留原文，记录比较结果和已产生的模型用量。"""
    agent.context_summary = "old notes"
    agent.user_quotes = ["keep this"]
    original = deepcopy(agent.messages)
    agent.client = MockAPIClient([make_text_response("x" * 30000)])
    with span("test") as root:
        assert not await agent.summarize_history()
    step, = root.children
    assert step.status == "skipped" and step.data["reason"] == "no_reduction"
    assert step.data["candidate_tokens"] > step.data["before"] > step.data["older_tokens"]
    assert "removed" not in step.data and "after" not in step.data
    assert agent.messages == original and agent.context_summary == "old notes"
    assert agent.user_quotes == ["keep this"]
    assert agent.client.call_count == 1 and agent.client.usage.input_tokens == 10


@pytest.mark.parametrize("has_tool", [True, False])
async def test_auto_skips_larger_summary_only_if_original_preview_fits(agent, has_tool):
    """自动摘要未省空间时，只允许用满足总预算的原文预览继续。"""
    agent.context_summary = "旧摘要"
    agent.user_quotes = ["旧要求"]
    agent.messages = [make_user_message("确认"), text_reply(), make_user_message("继续")]
    if has_tool:
        agent.messages.extend([tool_call("a"), tool_results("a")])
        agent.messages[-1]["content"][0]["content"] = "BEGIN" + "x" * 6000 + "END"
    else:
        agent.messages[-1]["content"] = "x" * 6000
    original = deepcopy(agent.messages)
    system = with_summary("system", agent.context_summary)
    agent.settings.context_budget = estimate_context(original, system, [], 1024) - 1
    agent.client = MockAPIClient([make_text_response("摘要" * 50)])
    with span("test") as root:
        if has_tool:
            actual_system, request, limit = await agent._prepare_context("system", [])
            assert limit == agent.settings.max_tokens
            assert actual_system == system and request[:2] == original[:2]
            assert "tool output omitted" in request[-1]["content"][0]["content"]
            assert estimate_context(request, system, [], 1024) <= agent.settings.context_budget
            validate_history(request)
        else:
            with pytest.raises(ContextBudgetError, match="did not reduce"):
                await agent._prepare_context("system", [])
    step, = root.children
    assert step.status == ("skipped" if has_tool else "error")
    assert step.data["reason"] == "no_reduction"
    assert agent.messages == original and agent.context_summary == "旧摘要"
    assert agent.user_quotes == ["旧要求"] and agent.client.call_count == 1


@pytest.mark.parametrize("reason,blocks,expected", [
    ("max_tokens", "text", "Summary reached its output limit"),
    ("max_tokens", "thinking", "Summary reached its output limit"),
    ("end_turn", "empty", "Summary completed without final text"),
    ("end_turn", "thinking", "Summary completed without final text"),
    (None, "text", "Summary did not report a normal completion"),
    ("stop", "text", "Summary did not report a normal completion"),
    ("tool_use", "text", "Summary requested tools"),
    ("end_turn", "tool", "Summary requested tools"),
])
async def test_summary_errors_report_cause_without_exposing_content(
    agent, reason, blocks, expected,
):
    response = make_text_response("PRIVATE_SUMMARY_TEXT")
    if blocks == "empty":
        response.content_blocks = []
    elif blocks == "thinking":
        response.content_blocks = [ThinkingBlock(thinking="PRIVATE_THINKING_TEXT")]
    elif blocks == "tool":
        response = make_tool_use_response("Echo", "a", {"message": "PRIVATE_TOOL_ARGUMENT"})
    response.stop_reason = reason
    response.usage["output_tokens"] = 128
    agent.client = MockAPIClient([response])
    original = deepcopy(agent.messages)
    with pytest.raises(ContextBudgetError, match=expected) as exc:
        await agent.summarize_history()
    message = str(exc.value)
    assert f"stop_reason={reason!r}" in message
    assert "output_tokens=128" in message
    assert "text_chars=" in message
    assert "PRIVATE_" not in message
    if reason == "max_tokens":
        assert "summary_max_tokens=128" in message
        assert "/config set summary_max_tokens 256" in message
    assert agent.messages == original
    assert agent.context_summary == ""
    assert agent.client.call_count == 1


async def test_no_older_interactions_or_invalid_pair_never_calls_model(agent):
    """没有旧消息时说明跳过原因，工具链不完整时仍拒绝摘要。"""
    agent.messages = [make_user_message("latest"), text_reply()]
    with span("test") as root:
        assert not await agent.summarize_history()
    step, = root.children
    assert step.status == "skipped" and step.data["reason"] == "no_older_messages"
    agent.messages.append(tool_call("pending"))
    with pytest.raises(ValueError, match="no results"):
        await agent.summarize_history()
    assert agent.client.call_count == 0


async def test_auto_runs_before_main_request_and_does_not_consume_turn_limit(agent):
    tools = tools_to_api_schema(agent.registry.all_tools)
    pending = [*agent.messages, make_user_message("continue")]
    agent.settings.context_budget = estimate_context(pending, "system", tools, 1024) - 1
    agent.settings.max_turns = 1
    agent.client = MockAPIClient([
        make_text_response("Saved constraints."), make_text_response("done"),
    ])
    assert await agent.run("continue") == "done"
    assert agent.client.call_count == 2
    assert agent.turn_count == 1
    assert agent.client.requests[0]["tools"] is None
    assert agent.client.requests[1]["tools"] == tools
    assert "Saved constraints." in agent.client.requests[1]["system"]
    assert agent.client.requests[1]["messages"][-1] == make_user_message("continue")


async def test_auto_rechecks_after_tool_result_without_splitting_current_task(agent):
    tools = tools_to_api_schema(agent.registry.all_tools)
    pending = [*agent.messages, make_user_message("use tool")]
    agent.settings.context_budget = estimate_context(pending, "system", tools, 1024) + 10
    execute = AsyncMock(wraps=agent.registry.get("Echo").execute)
    agent.registry.get("Echo").execute = execute
    agent.client = MockAPIClient([
        make_tool_use_response("Echo", "call", {"message": "result" * 100}),
        make_text_response("Earlier work summarized."),
        make_text_response("done"),
    ])
    assert await agent.run("use tool") == "done"
    assert agent.client.call_count == 3
    assert agent.turn_count == 2
    assert agent.client.requests[1]["tools"] is None
    final_messages = agent.client.requests[2]["messages"]
    assert final_messages[-2]["content"][0]["id"] == "call"
    assert final_messages[-1]["content"][0]["tool_use_id"] == "call"
    validate_history(final_messages)
    execute.assert_awaited_once()


@pytest.mark.parametrize("keep", [4, 12])
async def test_auto_moves_whole_interactions_into_summary_when_retention_is_too_large(agent, keep):
    """确认自动摘要移走完整交互，仅在主请求前附上被移走的用户原话。"""
    # 4 条的保留目标会留下一个很长的旧问答，12 条则原本没有可压缩的消息。
    agent.settings.compact_keep_recent = keep
    agent.settings.context_budget = 2000
    agent.messages = [
        make_user_message("first"), text_reply(),
        make_user_message("older"), text_reply("x" * 3500),
        make_user_message("continue"),
    ]
    original = deepcopy(agent.messages)
    system, request, limit = await agent._prepare_context("system", [])
    assert limit == agent.settings.max_tokens
    assert agent.messages == original[-1:]
    assert request == [quote_message(["first", "older"]), *agent.messages]
    source = json.loads(agent.client.requests[0]["messages"][0]["content"])
    assert source["older_messages"] == original[:-1]
    assert estimate_context(request, system, [], 1024) <= 2000
    assert agent.client.call_count == 1


async def test_long_tool_output_across_turns_preserves_snapshot_and_fits_both_requests(agent):
    agent.settings.compact_keep_recent = 4
    agent.settings.context_budget = 2100
    agent.messages = []
    notices = []
    agent.callbacks = AgentCallbacks(on_compaction=notices.append)
    output = "BEGIN" + '中文"\\\n' * 4000 + "END"
    execute = AsyncMock(return_value=ToolResult(output=output))
    agent.registry.get("Echo").execute = execute
    agent.client = MockAPIClient([
        make_tool_use_response("Echo", "call", {"message": "short query"}),
        make_text_response("done"),
        make_text_response("Summary of earlier output."),
        make_text_response("continued"),
    ])
    assert await agent.run("search") == "done"
    snapshot = agent.export_state()
    assert snapshot.messages[2]["content"][0]["content"] == output
    assert agent.client.call_count == 2
    assert "main request" in notices[0]

    # 重启后，刚才的工具输出成为旧交互。摘要请求要按嵌套 JSON 的真实大小检查。
    agent.restore_state(snapshot)
    assert await agent.run("continue") == "continued"
    assert snapshot.messages[2]["content"][0]["content"] == output
    main, summary = agent.client.requests[1:3]
    assert summary["tools"] is None
    assert any("summary request" in message for message in notices)
    older = json.loads(summary["messages"][0]["content"])["older_messages"]
    for messages in (main["messages"], older):
        validate_history(messages)
        assert messages[:2] == snapshot.messages[:2]
        result = messages[2]["content"][0]
        assert result["tool_use_id"] == "call"
        assert result["content"].startswith("BEGIN")
        assert result["content"].endswith("END")
        assert "tool output omitted" in result["content"]
    for req in agent.client.requests:
        assert estimate_context(
            req["messages"], req["system"], req["tools"], req["max_tokens"] or 1024,
        ) <= 2100
    assert agent.context_summary == "Summary of earlier output."
    execute.assert_awaited_once()


async def test_preview_after_summary_preserves_parallel_calls_and_error_flags(agent):
    agent.settings.context_budget = 2000
    results = tool_results("a", "b", "c")
    for block in results["content"][:2]:
        block.update(content="log" * 4000, is_error=True)
    agent.messages = [
        make_user_message("old" * 1200), text_reply(),
        make_user_message("current"), tool_call("a", "b", "c"), results,
    ]
    original = deepcopy(agent.messages)
    system, request, limit = await agent._prepare_context("system", [])
    assert limit == agent.settings.max_tokens
    assert agent.client.call_count == 1
    assert agent.messages == original[2:]
    assert estimate_context(request, system, [], 1024) <= 2000
    validate_history(request)
    blocks = request[-1]["content"]
    assert blocks[-1] == results["content"][-1]
    assert all(b["is_error"] and "tool output omitted" in b["content"] for b in blocks[:2])


async def test_multiple_tool_rounds_with_four_message_target_and_previous_history(agent):
    agent.settings.compact_keep_recent = 4
    agent.settings.context_budget = 32000
    agent.settings.max_tokens = agent.settings.summary_max_tokens = 8192
    agent.context_summary = "previous notes"
    agent.messages = [make_user_message("old"), text_reply(), make_user_message("search")]
    tools = [{"name": "Search", "description": "schema" * 1000}]
    for tool_id in ("first", "second", "third"):
        result = tool_results(tool_id)
        result["content"][0]["content"] = "多轮工具返回" * 4500
        agent.messages.extend([tool_call(tool_id), result])
        original = deepcopy(agent.messages)
        system, request, limit = await agent._prepare_context("system", tools)
        assert limit == agent.settings.max_tokens
        assert estimate_context(original[2:], system, tools, 8192) > 32000
        assert estimate_context(request, system, tools, 8192) <= 32000
        assert validate_history(request) == [0, 2]
        assert request[-1]["content"][0]["tool_use_id"] == tool_id
        assert agent.messages == original
        assert agent.context_summary == "previous notes"
    assert agent.client.call_count == 0


@pytest.mark.parametrize("name", ["AskUser", "LoadSkill"])
async def test_preview_never_shortens_human_answers_or_instructions(agent, name):
    agent.settings.context_budget = 1800
    call, result = tool_call("a"), tool_results("a")
    call["content"][0]["name"] = name
    result["content"][0]["content"] = "important" * 3000
    agent.messages = [make_user_message("current"), call, result]
    original = deepcopy(agent.messages)
    with pytest.raises(ContextBudgetError, match="context_budget=1800"):
        await agent._prepare_context("system", [])
    assert agent.client.call_count == 0
    assert agent.messages == original


async def test_long_input_borrows_output_space_then_next_turn_restores_it(agent):
    """第一轮为完整原话借用输出空间，下一轮摘要旧原文后恢复配置的主请求上限。"""
    agent.messages = []
    agent.settings.max_tokens = agent.settings.summary_max_tokens = 4096
    text = '开始"\n' + "请核对交付内容" * 850 + "最后保留这个约束"
    tools = tools_to_api_schema(agent.main_tools)
    budget = estimate_context([make_user_message(text)], "system", tools, 1800)
    agent.settings.context_budget = budget
    notices = []
    agent.callbacks = AgentCallbacks(on_compaction=notices.append)
    agent.client = MockAPIClient([make_text_response(value) for value in (
        "OK", "已核对，保留最后的要求。", "完成",
    )])
    with span("test") as root:
        assert await agent.run(text) == "OK"
    assert agent.export_state().messages[0] == make_user_message(text)
    first, = agent.client.requests
    assert first["max_tokens"] == 1800 and first["messages"] == [make_user_message(text)]
    event, = [s for s in root.children if s.kind == "output_budget"]
    assert event.data == {"target": "main", "before": 4096, "after": 1800}
    assert "4096 → 1800" in notices[0] and text not in str(event.data)

    # 旧输入现在还要装进摘要请求。摘要和主请求的输出上限应分别计算。
    assert await agent.run("继续") == "完成"
    _, summary, final = agent.client.requests
    assert summary["system"] == SUMMARY_PROMPT
    assert json.loads(summary["messages"][0]["content"])["older_messages"][0]["content"] == text
    assert MIN_OUTPUT_RESERVE <= summary["max_tokens"] < 4096
    assert final["max_tokens"] == agent.settings.max_tokens == 4096
    assert agent.settings.summary_max_tokens == 4096
    for request in agent.client.requests:
        assert estimate_context(
            request["messages"], request["system"], request["tools"], request["max_tokens"],
        ) <= budget


@pytest.mark.parametrize("with_tool", [True, False])
async def test_small_history_prefers_local_fit_over_summary(agent, with_tool):
    """前几轮只有短问答时先预览工具结果，没有可预览内容才减少输出预留。"""
    agent.settings.max_tokens = 4096
    agent.messages = [make_user_message("初始要求"), text_reply(), make_user_message("继续" * 2400)]
    if with_tool:
        agent.messages.extend([tool_call("a"), tool_results("a")])
        agent.messages[-1]["content"][0]["content"] = "log" * 2500
    original = deepcopy(agent.messages)
    agent.settings.context_budget = estimate_context(original, "system", [], 3096)
    system, view, limit = await agent._prepare_context("system", [])
    assert limit == (4096 if with_tool else 3096)
    assert estimate_context(view, system, [], limit) <= agent.settings.context_budget
    assert view[:3] == original[:3] and agent.messages == original
    assert agent.client.call_count == 0 and not agent.context_summary
    if with_tool:
        assert "tool output omitted" in view[-1]["content"][0]["content"]
        validate_history(view)


async def test_long_input_survives_a_tool_call_and_output_recheck(agent):
    """工具返回后重新计算输出空间，保留原话和调用配对，回答被截断时展示提示。"""
    agent.messages = []
    text = "请检索完整材料" * 650
    tools = tools_to_api_schema(agent.main_tools)
    agent.settings.max_tokens = 4096
    budget = estimate_context([make_user_message(text)], "system", tools, 2600)
    agent.settings.context_budget = budget
    result = "很多结果" * 4000
    notices = []
    agent.callbacks = AgentCallbacks(on_compaction=notices.append)
    agent.registry.get("Echo").execute = AsyncMock(return_value=ToolResult(output=result))
    partial = make_text_response("partial")
    partial.stop_reason = "max_tokens"
    agent.client = MockAPIClient([
        make_tool_use_response("Echo", "a", {"message": "short"}), partial,
    ])
    with span("test") as root:
        assert await agent.run(text) == "partial"
    first, second = agent.client.requests
    assert root.status == "max_tokens" and "may be incomplete" in notices[-1]
    assert first["max_tokens"] == 2600
    assert MIN_OUTPUT_RESERVE <= second["max_tokens"] < first["max_tokens"]
    assert second["messages"][0] == make_user_message(text)
    assert "tool output omitted" in second["messages"][-1]["content"][0]["content"]
    assert agent.messages[-2]["content"][0]["content"] == result
    validate_history(second["messages"])
    assert estimate_context(
        second["messages"], second["system"], second["tools"], second["max_tokens"],
    ) <= budget


async def test_reduced_output_after_summary_uses_real_remaining_budget(agent):
    """旧对话占用较大时先摘要，再为保留完整当前输入按需减少本次输出空间。"""
    agent.settings.max_tokens = 4096
    current = make_user_message("请核对" * 1700)
    agent.messages = [make_user_message("旧" * 3300), text_reply(), current]
    agent.settings.context_budget = estimate_context([current], "system", [], 1800)
    with span("test") as root:
        system, view, limit = await agent._prepare_context("system", [])
    assert agent.client.call_count == 1 and view == [current]
    assert agent.context_summary and MIN_OUTPUT_RESERVE <= limit < 1800
    used = estimate_context(view, system, [], limit)
    step, = root.children
    assert step.data["after"] == used == agent.settings.context_budget
    assert step.data["candidate_tokens"] > used


@pytest.mark.parametrize("remaining", [MIN_OUTPUT_RESERVE, MIN_OUTPUT_RESERVE - 1])
async def test_complete_input_boundary_does_not_silently_truncate(agent, remaining):
    """刚好能保留最低输出空间时整条发送，再少一个 Token 就保留原文并停止。"""
    agent.settings.max_tokens = 4096
    agent.messages = [make_user_message("开头" + "x" * 9000 + "最后的要求")]
    original = deepcopy(agent.messages)
    agent.settings.context_budget = estimate_context(original, "system", [], remaining)
    if remaining == MIN_OUTPUT_RESERVE:
        _, view, limit = await agent._prepare_context("system", [])
        assert view == original and limit == remaining
    else:
        with pytest.raises(ContextBudgetError, match="Input kept intact"):
            await agent._prepare_context("system", [])
    assert agent.messages == original and agent.client.call_count == 0
    assert agent.settings.max_tokens == 4096


async def test_reduced_summary_limit_cannot_commit_partial_text(agent):
    """长输入进入旧历史后，即便临时调整了摘要上限，也不能保存截断的回复。"""
    agent.settings.summary_max_tokens = 4096
    original = deepcopy(agent.messages)
    source = summary_messages("", original[:4])
    agent.settings.context_budget = estimate_context(source, SUMMARY_PROMPT, None, 1500)
    response = make_text_response("partial")
    response.stop_reason = "max_tokens"
    agent.client = MockAPIClient([response])
    with pytest.raises(ContextBudgetError, match="temporary output limit of 1500"):
        await agent.summarize_history()
    assert agent.messages == original and not agent.context_summary
    assert agent.client.call_count == 1 and agent.client.requests[0]["max_tokens"] == 1500


async def test_under_budget_makes_only_main_request(agent):
    agent.context_summary = "Restored context."
    await agent.run("continue")
    assert agent.client.call_count == 1
    assert "Restored context." in agent.client.last_system
    assert len(agent.messages) == 12


async def test_disabled_auto_stops_over_budget_but_manual_still_works(agent):
    agent.settings.auto_compact = False
    agent.settings.context_budget = estimate_context(agent.messages, "system", [], 1024) - 1
    with pytest.raises(ContextBudgetError, match="use /compact"):
        await agent._prepare_context("system", [])
    assert agent.client.call_count == 0
    assert await agent.summarize_history()


@pytest.mark.parametrize("case", ["recent", "source", "only_interaction"])
async def test_unsummarizable_budget_stops_without_model_call(agent, case):
    """区分当前交互过长和旧消息过长，两种情况都不发送已知超限的请求。"""
    agent.settings.context_budget = 1500
    if case == "recent":
        agent.messages[-1] = text_reply("x" * 9000)
    elif case == "source":
        agent.messages[0] = make_user_message("x" * 30000)
        for message in agent.messages[-6:]:
            if message["role"] == "user":
                message["content"] = "short"
    else:
        agent.messages = [make_user_message("x" * 9000)]
    original = deepcopy(agent.messages)
    with span("test") as root, pytest.raises(ContextBudgetError):
        await agent._prepare_context("system", [])
    if case != "only_interaction":
        step, = root.children
        cause = "current_too_large" if case == "recent" else "source_too_large"
        assert step.data["reason"] == cause
    assert agent.messages == original
    assert agent.client.call_count == 0


async def test_summary_that_still_exceeds_budget_is_rejected_after_one_attempt(agent):
    """摘要虽然变短但仍放不下时，明确记录超限原因并停止，不重复请求模型。"""
    retained = compact_messages(agent.messages)
    source = summary_messages("", agent.messages[:-len(retained)])
    agent.settings.context_budget = max(
        estimate_context(retained, "system", [], 1024),
        estimate_context(source, SUMMARY_PROMPT, None, 128),
    )
    original = deepcopy(agent.messages)
    agent.client = MockAPIClient([make_text_response("x" * 300)])
    with span("test") as root, pytest.raises(ContextBudgetError, match="still exceeds"):
        await agent._prepare_context("system", [])
    step, = root.children
    assert step.data["reason"] == "still_over_budget"
    assert step.data["before"] > step.data["candidate_tokens"] > agent.settings.context_budget
    assert agent.messages == original
    assert not agent.context_summary
    assert agent.client.call_count == 1


def test_estimate_includes_system_tools_output_and_unicode():
    basic = estimate_context([], "", [], 0)
    assert estimate_context([], "s" * 300, [], 0) > basic
    assert estimate_context([], "", [{"name": "Echo"}], 0) > basic
    assert estimate_context([], "", [], 100) == basic + 100
    assert estimate_context([make_user_message("中文")], "", [], 0) > basic
    assert "reference data" in with_summary("system", "historical notes")


def test_clear_resets_summary(agent):
    agent.context_summary = "old"
    agent.clear_history()
    assert agent.messages == []
    assert agent.context_summary == ""
