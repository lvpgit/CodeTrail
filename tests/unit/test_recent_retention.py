"""检查近期原文的 Token 边界，以及它和整次请求预算、按条数保留之间的关系。"""

import json
from copy import deepcopy

import pytest

from codetrail.context.compaction import (
    estimate_context,
    estimate_message_tokens,
    token_retention_starts,
)
from codetrail.context.history import validate_history
from codetrail.core.agent import Agent, make_user_message
from tests.conftest import MockAPIClient, make_text_response
from tests.unit.test_history_compaction import text_reply, tool_call, tool_results


def test_exact_budget_counts_escaped_tool_results_and_keeps_parallel_calls_together():
    """正好放得下时保留整轮，少一个 Token 就连同并发工具调用一起移入摘要。"""
    results = tool_results("a", "b")
    results["content"][0]["content"] = '中"\n\\' * 100
    turn = [make_user_message("读文件"), tool_call("a", "b"), results, text_reply()]
    messages = [make_user_message("旧任务"), text_reply(), *turn, make_user_message("继续")]
    encoded = json.dumps(messages[2:], ensure_ascii=False, separators=(",", ":"))[1:-1]
    budget = (len(encoded.encode("utf-8")) + 2) // 3 + 16 * 5
    assert estimate_message_tokens(messages[2:]) == budget
    assert token_retention_starts(messages, budget) == [2, 6]
    assert token_retention_starts(messages, budget - 1) == [6]
    assert token_retention_starts(turn, 1) == [0]
    assert token_retention_starts([], 1) == []
    with pytest.raises(ValueError, match="no results"):
        token_retention_starts([*messages, tool_call("pending")], 1)


@pytest.mark.parametrize("auto", [False, True])
async def test_keep_short_turns_after_long_tool_result(settings, mock_registry, auto):
    """短问答可超过条数目标，遇到一大段日志后停止，不能跳过日志去拼更早的对话。"""
    results = tool_results("log")
    results["content"][0]["content"] = "日志" * 2000
    older = [
        make_user_message("项目要求"), text_reply(),
        make_user_message("查询日志"), tool_call("log"), results, text_reply(),
    ]
    recent = [m for i in range(7) for m in (make_user_message(f"更正 {i}"), text_reply())]
    settings.compact_recent_tokens = estimate_message_tokens(recent)
    settings.compact_keep_recent = 2
    settings.summary_max_tokens = 128
    client = MockAPIClient([make_text_response("日志检查完成")])
    agent = Agent(settings, mock_registry, client=client)
    agent.messages = deepcopy(older + recent)
    if auto:
        before = estimate_context(agent.messages, "sys", [], settings.max_tokens)
        settings.context_budget = before - 1
        system, request, limit = await agent._prepare_context("sys", [])
        assert limit == agent.settings.max_tokens
        assert estimate_context(request, system, [], settings.max_tokens) <= settings.context_budget
    else:
        assert await agent.summarize_history(system="sys", tools=[])

    material = json.loads(client.requests[0]["messages"][0]["content"])
    assert material["older_messages"] == older
    assert agent.messages == recent
    assert agent.user_quotes == ["项目要求", "查询日志"]
    validate_history(agent.messages)
    assert client.call_count == 1


async def test_total_budget_can_require_fewer_turns(settings, mock_registry):
    """近期目标宽松时，自动摘要仍需为系统提示词、工具定义和主模型输出留足空间。"""
    settings.context_budget = 2000
    settings.summary_max_tokens = 128
    client = MockAPIClient([make_text_response("旧任务已结束")])
    agent = Agent(settings, mock_registry, client=client)
    agent.messages = [
        make_user_message("第一轮"), text_reply(),
        make_user_message("第二轮"), text_reply("x" * 3200),
        make_user_message("继续"),
    ]
    assert estimate_message_tokens(agent.messages) < settings.compact_recent_tokens
    system, request, limit = await agent._prepare_context("sys", [])
    assert limit == agent.settings.max_tokens
    assert agent.messages == [make_user_message("继续")]
    assert estimate_context(request, system, [], settings.max_tokens) <= settings.context_budget
    assert client.call_count == 1


async def test_manual_override_and_trigger_are_independent(settings, mock_registry):
    """近期目标只决定切分位置，不提前触发摘要；手动指定条数只覆盖本次操作。"""
    client = MockAPIClient([make_text_response("完成")])
    agent = Agent(settings, mock_registry, client=client)
    agent.messages = [make_user_message("x" * 1800), text_reply(), make_user_message("继续")]
    settings.compact_recent_tokens = 10
    assert (await agent._prepare_context("sys", []))[1] == agent.messages
    settings.compact_recent_tokens = 6000
    assert not await agent.summarize_history()
    assert client.call_count == 0
    assert await agent.summarize_history(keep_recent=1, system="sys", tools=[])
    assert agent.messages == [make_user_message("继续")]
    assert settings.compact_recent_tokens == 6000
