"""验证裁剪保留完整用户交互，且不会产生孤立或错配的工具消息。"""

from copy import deepcopy
from io import StringIO
from unittest.mock import AsyncMock

import pytest
from rich.console import Console

from codetrail.agent import Agent, make_tool_result_message, make_user_message
from codetrail.ui import REPL, THEME
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


def text_reply(text="done"):
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def tool_call(*ids):
    return {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": tool_id, "name": "Echo", "input": {}}
            for tool_id in ids
        ],
    }


def tool_results(*ids):
    return make_tool_result_message([
        {"type": "tool_result", "tool_use_id": tool_id, "content": "ok"}
        for tool_id in ids
    ])


@pytest.fixture
def agent():
    # 历史管理不需要客户端，避免初始化凭据、网络连接和终端。
    instance = Agent.__new__(Agent)
    instance.messages = []
    instance._turn_count = 7
    return instance


def test_window_starting_at_tool_result_keeps_whole_interaction(agent):
    latest = [make_user_message("edit"), tool_call("a"), tool_results("a"), text_reply()]
    agent.messages = [make_user_message("old"), text_reply(), *latest]

    agent.compact_history(keep_recent=2)

    assert agent.messages == latest
    assert agent.turn_count == 7


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 5, 6, 7, 8, 20])
def test_parallel_and_chained_tools_are_kept_together(agent, budget):
    latest = [
        make_user_message("check and edit"),
        tool_call("a", "b"),
        tool_results("b", "a"),
        tool_call("c"),
        tool_results("c"),
        text_reply(),
    ]
    original = [make_user_message("old"), text_reply(), *latest]
    snapshot = deepcopy(original)
    agent.messages = original

    agent.compact_history(keep_recent=budget)

    assert agent.messages == (original if budget >= 8 else latest)
    assert original == snapshot
    first_result = agent.messages.copy()
    agent.compact_history(keep_recent=budget)
    assert agent.messages == first_result


@pytest.mark.parametrize("budget, start", [(1, 4), (2, 4), (3, 4), (4, 2), (5, 2), (6, 0)])
def test_text_turns_use_newest_complete_suffix(agent, budget, start):
    original = [
        make_user_message("one"), text_reply(),
        make_user_message("two"), text_reply(),
        make_user_message("three"), text_reply(),
    ]
    agent.messages = original
    agent.compact_history(keep_recent=budget)
    assert agent.messages == original[start:]


def test_content_block_user_input_is_a_boundary(agent):
    latest = [
        {"role": "user", "content": [{"type": "text", "text": "new question"}]},
        text_reply(),
    ]
    agent.messages = [make_user_message("old"), text_reply(), *latest]
    agent.compact_history(keep_recent=2)
    assert agent.messages == latest


def test_mixed_text_and_tool_result_is_not_a_new_user_input(agent):
    result = tool_results("a")
    result["content"].append({"type": "text", "text": "extra context"})
    original = [make_user_message("edit"), tool_call("a"), result, text_reply()]
    agent.messages = original
    agent.compact_history(keep_recent=2)
    assert agent.messages == original


@pytest.mark.parametrize("messages", [[], [make_user_message("awaiting a reply")]])
def test_empty_history_and_user_input_without_reply(agent, messages):
    agent.messages = messages
    agent.compact_history(keep_recent=1)
    assert agent.messages == messages


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, "6"])
def test_invalid_budget_does_not_change_history(agent, budget):
    original = [make_user_message("hello"), text_reply()]
    agent.messages = original
    with pytest.raises(ValueError, match="positive integer"):
        agent.compact_history(keep_recent=budget)
    assert agent.messages is original


@pytest.mark.parametrize("exchange", [
    [tool_results("orphan")],
    [tool_call("a")],
    [tool_call("a"), text_reply(), tool_results("a")],
    [tool_call("a"), tool_results("b")],
    [tool_call("a", "b"), tool_results("a")],
    [tool_call("a"), tool_results("a", "a")],
    [tool_call("a", "a"), tool_results("a")],
    [tool_call(""), tool_results("")],
    [{"role": "user", "content": tool_call("a")["content"]}],
    [{"role": "assistant", "content": tool_results("a")["content"]}],
])
@pytest.mark.parametrize("budget", [1, 100])
def test_invalid_exchange_is_rejected_without_mutation(agent, exchange, budget):
    original = [make_user_message("broken task"), *exchange]
    snapshot = deepcopy(original)
    agent.messages = original
    with pytest.raises(ValueError):
        agent.compact_history(keep_recent=budget)
    assert agent.messages is original
    assert original == snapshot


def test_invalid_old_exchange_is_not_silently_discarded(agent):
    original = [
        make_user_message("old"), tool_results("orphan"),
        make_user_message("new"), text_reply(),
    ]
    agent.messages = original
    with pytest.raises(ValueError):
        agent.compact_history(keep_recent=2)
    assert agent.messages is original


def test_history_without_user_input_is_rejected(agent):
    agent.messages = [text_reply()]
    with pytest.raises(ValueError, match="no user input"):
        agent.compact_history()


def test_denied_tool_result_stays_paired(agent):
    result = tool_results("a")
    result["content"][0].update(content="Tool use denied by user.", is_error=True)
    latest = [make_user_message("edit"), tool_call("a"), result, text_reply()]
    agent.messages = [make_user_message("old"), text_reply(), *latest]
    agent.compact_history(keep_recent=2)
    assert agent.messages == latest


async def test_next_request_uses_compacted_history_without_reexecuting_tools(
    settings, mock_registry, monkeypatch,
):
    agent = Agent(settings, mock_registry)
    client = MockAPIClient([
        make_text_response("old answer"),
        make_tool_use_response("Echo", "a", {"message": "hello"}),
        make_text_response("tool finished"),
        make_text_response("continued"),
    ])
    agent.client = client
    tool = mock_registry.get("Echo")
    execute = AsyncMock(wraps=tool.execute)
    monkeypatch.setattr(tool, "execute", execute)
    await agent.run("old question")
    await agent.run("use tool")
    retained = deepcopy(agent.messages[2:])

    agent.compact_history(keep_recent=2)
    assert await agent.run("continue") == "continued"

    assert client.last_messages == [*retained, make_user_message("continue")]
    assert execute.await_count == 1
    assert client.call_count == 4


@pytest.mark.parametrize("case", ["trimmed", "oversized", "invalid", "empty"])
def test_compact_command_reports_actual_outcome(agent, case):
    if case == "trimmed":
        agent.messages = [make_user_message("q"), text_reply()] * 5
    elif case == "oversized":
        agent.messages = [
            make_user_message("long task"),
            tool_call("a"), tool_results("a"),
            tool_call("b"), tool_results("b"),
            tool_call("c"), tool_results("c"), text_reply(),
        ]
    elif case == "invalid":
        agent.messages = [make_user_message("interrupted"), tool_call("a")]
    original = deepcopy(agent.messages)
    output = StringIO()
    repl = REPL.__new__(REPL)
    repl.agent = agent
    repl._save_session = lambda: True  # 本用例只验证裁剪提示；持久化另有集成测试。
    repl.console = Console(file=output, theme=THEME, width=160, color_system=None)

    assert repl._handle_command("/compact") is False

    display = output.getvalue()
    if case == "trimmed":
        assert "10 → 6 messages" in display
        assert agent.messages == original[-6:]
    elif case == "oversized":
        assert "8 → 8 messages" in display
        assert "exceeds the 6-message target" in display
        assert agent.messages == original
    elif case == "invalid":
        assert "History unchanged" in display
        assert "no results" in display
        assert agent.messages == original
    else:
        assert "0 → 0 messages" in display
