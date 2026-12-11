"""摘要的事务性、预算检查与工具循环测试；全部使用模拟模型。"""

import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from codetrail.agent import Agent, AgentCallbacks, make_user_message
from codetrail.api_client import ThinkingBlock
from codetrail.compaction import (
    SUMMARY_PROMPT,
    ContextBudgetError,
    estimate_context,
    summary_messages,
    with_summary,
)
from codetrail.history import compact_messages, validate_history
from codetrail.prompts import tools_to_api_schema
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response
from tests.unit.test_history_compaction import text_reply, tool_call, tool_results


@pytest.fixture
def agent(settings, mock_registry, monkeypatch):
    monkeypatch.setattr("codetrail.agent.build_system_prompt", lambda *a, **k: "system")
    settings.summary_max_tokens = 128
    settings.compact_keep_recent = 6  # 固定旧边界场景；默认 12 的行为另有用例。
    instance = Agent(settings, mock_registry)
    instance.messages = [
        item for index in range(5)
        for item in (make_user_message(f"task-{index}:" + "x" * 1500), text_reply())
    ]
    instance.client = MockAPIClient([make_text_response("Tasks completed; tests not run.")])
    return instance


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


@pytest.mark.parametrize("kind", [
    "empty", "truncated", "tool", "long", "exception", "cancel", "no_done",
])
async def test_failed_summary_does_not_mutate_context(agent, kind):
    agent.context_summary = "old notes"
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
        elif kind == "long":
            response = make_text_response("x" * 30000)
        agent.client = MockAPIClient([response])
    agent._execute_tools = AsyncMock()
    error = asyncio.CancelledError if kind == "cancel" else (
        RuntimeError if kind == "exception" else ContextBudgetError
    )
    with pytest.raises(error):
        await agent.summarize_history()
    assert agent.messages == original
    assert agent.context_summary == "old notes"
    agent._execute_tools.assert_not_called()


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
    agent.messages = [make_user_message("latest"), text_reply()]
    assert not await agent.summarize_history()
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
    with pytest.raises(ContextBudgetError):
        await agent._prepare_context("system", [])
    assert agent.messages == original
    assert agent.client.call_count == 0


async def test_summary_that_still_exceeds_budget_is_rejected_after_one_attempt(agent):
    retained = compact_messages(agent.messages)
    source = summary_messages("", agent.messages[:-len(retained)])
    agent.settings.context_budget = max(
        estimate_context(retained, "system", [], 1024),
        estimate_context(source, SUMMARY_PROMPT, None, 128),
    )
    original = deepcopy(agent.messages)
    agent.client = MockAPIClient([make_text_response("x" * 300)])
    with pytest.raises(ContextBudgetError, match="still exceeds"):
        await agent._prepare_context("system", [])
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
