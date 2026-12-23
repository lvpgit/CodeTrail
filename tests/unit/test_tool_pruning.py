"""用可复现的工具历史验证通用清理的保护范围、批量收益和主请求内容。"""

import json
from copy import deepcopy

import pytest

from codetrail.context.compaction import (
    estimate_context,
    estimate_message_tokens,
    estimate_tool_tokens,
)
from codetrail.context.history import validate_history
from codetrail.context.tool_pruning import OMITTED_OUTPUT, prune_tool_results
from codetrail.core.agent import RECALL_TOOL_TOKENS, Agent, make_user_message
from codetrail.session.tracing import span
from tests.conftest import MockAPIClient, make_text_response
from tests.unit.test_history_compaction import text_reply, tool_call, tool_results
from tests.unit.test_read_dedup import read_turn


def tool_turn(name, text, **args):
    """构造一次结束的工具交互，特意在不同轮次复用调用 ID。"""
    call, result = tool_call("id"), tool_results("id")
    call["content"][0].update(name=name, input=args)
    result["content"][0]["content"] = text
    return [make_user_message("执行查询"), call, result, text_reply()]


def recent():
    """让上一轮和当前尚未回复的这一轮都带有大结果。"""
    return [
        *tool_turn("Grep", "上" * 900),
        *tool_turn("Grep", "今" * 900)[:-1],
    ]


def test_recent_turns_and_token_boundary():
    """两轮之外从新往旧累计可清理正文，跨过保护线的整份结果都保留。"""
    messages = [
        *tool_turn("mcp_sales_query", "最早" * 500),
        *tool_turn("Bash", "旧" * 300, command="git log"),
        *tool_turn("Grep", "新" * 700),
        *recent(),
    ]
    original = deepcopy(messages)
    assert estimate_tool_tokens("新" * 700) == 700
    assert estimate_tool_tokens('a"\n') == 2  # JSON 转义后为 5 字节。
    view, outputs = prune_tool_results(messages, 701)
    assert view[2]["content"][0]["content"].startswith(OMITTED_OUTPUT)
    assert list(outputs.values()) == ["最早" * 500]
    assert view[3:] == original[3:]
    view, _ = prune_tool_results(messages, 700)
    assert view[6]["content"][0]["content"].startswith(OMITTED_OUTPUT)
    assert view[7:] == original[7:]
    assert messages == original
    assert validate_history(view) == validate_history(messages)


@pytest.mark.parametrize("name", [
    "LoadSkill", "AskUser", "Task", "TodoWrite", "SearchMemory", "SaveMemory", "Write", "Edit",
    "RunExtraTests", "SkipExtraTests", "ReportTestConflict", "Glob", "ListDir", "Bash",
])
def test_protected_tool_and_error_survive_reordered_batch(name):
    """同批并发工具结果顺序与调用相反，重要信息、错误、短结果不受批量清理影响。"""
    call, result = tool_call("a", "b", "c", "d", "e"), tool_results("e", "d", "c", "b", "a")
    call["content"][0].update(name=name, input={"command": "python -m pytest -q"})
    for block in result["content"]:
        block["content"] = "detail" * 300
    result["content"][2]["is_error"] = True
    result["content"][1]["content"] = "ok"
    history = [
        make_user_message("查资料"), call, result, text_reply(),
        *tool_turn("Grep", "x" * 300), *recent(),
    ]
    view, _ = prune_tool_results(history, 100)
    blocks = view[2]["content"]
    omitted = [b["tool_use_id"] for b in blocks if b["content"].startswith(OMITTED_OUTPUT)]
    assert omitted == ["e", "b"]
    assert blocks[-1] == result["content"][-1]
    validate_history(view)


def test_protected_and_interrupted_turns_do_not_consume_protection():
    """受保护的结果不占普通工具的额度，缺少最终答复的旧轮次也不能清理。"""
    history = [
        *tool_turn("Grep", "x" * 3000)[:-1],
        *tool_turn("Grep", "y" * 3000),
        *tool_turn("LoadSkill", "z" * 3000), *recent(),
    ]
    view, outputs = prune_tool_results(history, 1000)
    assert view is history and not outputs


async def test_minimum_is_net_savings_for_the_entire_batch(settings, mock_registry):
    """两条旧结果合计正好达标才省略，差一个 Token 时整批保留。"""
    agent = Agent(settings, mock_registry, client=MockAPIClient([]))
    agent.messages = [
        *tool_turn("Grep", "甲" * 500),
        *tool_turn("mcp_sales_query", "乙" * 650),
        *tool_turn("CustomTool", "丙" * settings.tool_prune_protect_tokens), *recent(),
    ]
    assert settings.tool_prune_protect_tokens == 20_000 and settings.tool_prune_min_tokens == 5000
    candidate, _ = prune_tool_results(agent.messages, settings.tool_prune_protect_tokens)
    saved = (
        estimate_message_tokens(agent.messages) - estimate_message_tokens(candidate)
        - RECALL_TOOL_TOKENS
    )
    assert 650 < saved < 1150
    settings.tool_prune_min_tokens = saved + 1
    with span("task") as root:
        _, sent, _ = await agent._prepare_context("sys", [])
    assert sent == agent.messages and not root.children
    settings.tool_prune_min_tokens = saved
    with span("task") as root:
        _, sent, _ = await agent._prepare_context("sys", [])
    assert sent == candidate
    event, = root.children
    assert event.kind == "tool_prune"
    # 轨迹按完整请求取整，清理门槛只按消息取整，两者最多相差一个 Token。
    delta = (
        estimate_context(agent.messages, "sys", [], 0) - estimate_context(sent, "sys", [], 0)
        - RECALL_TOOL_TOKENS
    )
    assert abs(delta - saved) <= 1
    assert event.data == {"target": "main", "count": 2, "saved_tokens": delta}


async def test_pruning_fits_without_summary_and_can_be_disabled(
    settings, mock_registry, monkeypatch,
):
    """检查实际主请求和会话快照，关闭清理后可以重新发送旧工具原文。"""
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "sys")
    client = MockAPIClient([make_text_response("继续")])
    agent = Agent(settings, mock_registry, client=client)
    history = [
        *tool_turn("mcp_sales_query", "甲" * 3500),
        *tool_turn("Grep", "乙" * 3000),
        *tool_turn("CustomTool", "丙" * 20_000),
        make_user_message("稍等"), text_reply(),
    ]
    agent.messages = deepcopy(history)
    query = "接下来呢"
    settings.context_budget = estimate_context(
        [*history, make_user_message(query)], "sys", [], settings.max_tokens,
    ) - 1
    with span("task") as root:
        await agent.run(query)
    assert len(client.requests) == 1
    sent = str(client.requests[0]["messages"])
    assert sent.count(OMITTED_OUTPUT) == 2 and "丙" * 20_000 in sent
    assert sum(s.kind == "tool_prune" for s in root.children) == 1
    snapshot = agent.export_state()
    assert snapshot.messages[:len(history)] == history
    agent.restore_state(snapshot)
    settings.prune_tool_results = False
    settings.context_budget = 32000
    _, restored, _ = await agent._prepare_context("sys", [])
    assert restored[:len(history)] == history


async def test_do_not_credit_read_duplicates_twice(settings, mock_registry):
    """旧读取与受保护的新版完全相同，不能把已有去重省下的部分再算成通用清理收益。"""
    settings.tool_prune_protect_tokens = 100
    settings.tool_prune_min_tokens = 300
    agent = Agent(settings, mock_registry, client=MockAPIClient([]))
    agent.messages = [
        *read_turn("old", lines=["行" * 1000]),
        *tool_turn("Grep", "x" * 300),
        *read_turn("new", lines=["行" * 1000]),
        make_user_message("继续"),
    ]
    with span("task") as root:
        _, sent, _ = await agent._prepare_context("sys", [])
    assert "later Read new" in str(sent) and OMITTED_OUTPUT not in str(sent)
    assert [e.kind for e in root.children] == ["read_dedup"]


async def test_summary_uses_original_and_rechecks_remaining_savings(settings, mock_registry):
    """摘要读到旧结果原文，切分后剩余结果单独不达标时，主请求也保留它。"""
    settings.compact_recent_tokens = 0
    settings.tool_prune_protect_tokens = 100
    settings.tool_prune_min_tokens = 500
    settings.summary_max_tokens = 128
    client = MockAPIClient([make_text_response("早期工作已完成")])
    agent = Agent(settings, mock_registry, client=client)
    older = tool_turn("Grep", "甲" * 400)
    older[-1] = text_reply("原任务" * 700)
    keep = [*tool_turn("Grep", "乙" * 400), *tool_turn("Grep", "丙" * 100), *recent()]
    agent.messages = deepcopy(older + keep)
    settings.compact_keep_recent = len(keep)
    settings.context_budget = 5000
    assert agent._main_views(agent.messages).pruned is not agent.messages
    with span("task") as root:
        _, sent, _ = await agent._prepare_context("sys", [])
    assert json.loads(client.requests[0]["messages"][0]["content"])["older_messages"] == older
    assert "Earlier user messages" in sent[0]["content"]
    assert sent[1:] == agent.messages == keep
    assert not any(s.kind == "tool_prune" for s in root.children[0].children)
