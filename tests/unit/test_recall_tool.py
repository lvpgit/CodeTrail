"""检查模型能否凭本次省略说明分段取回历史结果，并验证会话和子任务隔离。"""

import asyncio

import pytest

from codetrail.context.history import validate_history
from codetrail.core.agent import Agent, make_user_message
from codetrail.core.sub_agent import SubAgent
from codetrail.session.tracing import span
from codetrail.tools import ToolRegistry
from codetrail.tools.recall_tool import PAGE_SIZE, RecallToolResultTool
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response
from tests.unit.test_history_compaction import text_reply
from tests.unit.test_tool_pruning import tool_turn


def history():
    """构造两份复用同一调用 ID 的外部查询结果，后续的搜索结果单独占满保护额度。"""
    return [
        *tool_turn("mcp_orders_query", "甲" * PAGE_SIZE + "历史订单已关闭"),
        *tool_turn("mcp_orders_query", "乙" * 4200),
        *tool_turn("Grep", "丙" * 20_000),
        make_user_message("稍等"), text_reply(),
    ]


async def test_recall_in_agent_loop_after_session_restore(settings, monkeypatch):
    """从恢复的会话里找到正确的旧订单，两页拼回原文，全程无需重新连接 MCP。"""
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "sys")
    client = MockAPIClient([])
    agent = Agent(settings, ToolRegistry(), client=client)
    agent.messages = history()
    snapshot = agent.export_state()
    query = "之前查到的订单是什么状态？"
    views = agent._main_views([*agent.messages, make_user_message(query)])
    assert len(views.recall.outputs) == 2
    ref = next(k for k, v in views.recall.outputs.items() if "历史订单" in v)
    agent.clear_history()
    agent.restore_state(snapshot)
    client._responses = [
        make_tool_use_response("RecallToolResult", "page1", {"ref": ref}),
        make_tool_use_response("RecallToolResult", "page2", {"ref": ref, "offset": PAGE_SIZE}),
        make_text_response("已关闭"),
    ]
    with span("task") as root:
        assert await agent.run(query) == "已关闭"
    first, second, third = client.requests
    assert f"ref={ref}" in first["messages"][2]["content"][0]["content"]
    assert "历史订单" not in str(first["messages"])
    assert sum(t["name"] == "RecallToolResult" for t in first["tools"]) == 1
    page1 = second["messages"][-1]["content"][0]
    page2 = third["messages"][-1]["content"][0]
    assert page1["tool_use_id"] == "page1" and page2["tool_use_id"] == "page2"
    assert f"next_offset={PAGE_SIZE}" in page1["content"] and " end]" in page2["content"]
    body = "".join(page["content"].split("\n", 1)[1] for page in [page1, page2])
    assert body == snapshot.messages[2]["content"][0]["content"]
    assert agent.messages[:len(snapshot.messages)] == snapshot.messages
    assert "RecallToolResult" not in agent.registry
    assert [s.data["name"] for s in root.children if s.kind == "tool"] == ["RecallToolResult"] * 2
    validate_history(agent.messages)


@pytest.mark.parametrize("args", [
    {}, {"ref": "expired"}, {"ref": ["a"]}, {"ref": "a", "offset": -1},
    {"ref": "a", "offset": 3}, {"ref": "a", "offset": True}, {"ref": "a", "limit": 0},
    {"ref": "a", "limit": PAGE_SIZE + 1}, {"ref": "a", "limit": False},
    {"ref": "a", "path": "private.txt"},
])
async def test_invalid_reference_or_range_returns_no_original(args, tmp_path):
    """错误的引用和分页参数只返回错误信息，不返回原文或其他可用引用。"""
    tool = RecallToolResultTool({"a": "正文甲", "private": "正文乙"})
    result = await tool.run(args, tmp_path)
    assert result.is_error and "正文" not in result.output and "private" not in result.output


async def test_page_uses_character_offsets_and_limit(tmp_path):
    """分页按字符计算，中文、换行和表情符号都能在指定位置取回。"""
    tool = RecallToolResultTool({"a": "甲🙂\n乙"})
    result = await tool.run({"ref": "a", "offset": 1, "limit": 2}, tmp_path)
    assert "next_offset=3" in result.output and result.output.split("\n", 1)[1] == "🙂\n"


async def test_cleared_or_disabled_history_has_no_recall_schema(settings, monkeypatch):
    """没有采用清理时不发送恢复工具定义，清空历史后也不能再用旧引用。"""
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "sys")
    client = MockAPIClient([make_text_response("a"), make_text_response("b")])
    agent = Agent(settings, ToolRegistry(), client=client)
    agent.messages = history()
    settings.prune_tool_results = False
    await agent.run("继续")
    agent.clear_history()
    settings.prune_tool_results = True
    await agent.run("新会话")
    for request in client.requests:
        assert "RecallToolResult" not in str(request["tools"])
        assert "RecallToolResult" not in request["system"]


async def test_summary_expires_removed_outputs_before_request(settings, monkeypatch):
    """自动摘要取走旧查询后，紧接着的请求不再带过期引用或恢复工具。"""
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "sys")
    # 保留最近的搜索结果时能放下请求，再带上旧回复时需要摘要。
    settings.context_budget = 24_500
    settings.compact_recent_tokens = 0
    settings.compact_keep_recent = 7
    settings.summary_max_tokens = 256
    client = MockAPIClient([make_text_response("查询已结束"), make_text_response("好的")])
    agent = Agent(settings, ToolRegistry(), client=client)
    agent.messages = history()
    agent.messages[3] = text_reply("复核" * 2000)
    assert agent._main_views([*agent.messages, make_user_message("继续")]).recall
    await agent.run("继续")
    source, main = client.requests
    assert "历史订单已关闭" in str(source["messages"]) and not source["tools"]
    assert "RecallToolResult" not in str(main)
    assert "历史订单已关闭" not in str(agent.messages)


async def test_cancel_does_not_leave_main_outputs_registered(settings, monkeypatch):
    """父 Agent 临时注册恢复工具后，子 Agent 不可继承，执行中断也要移除注册。"""
    client = MockAPIClient([make_tool_use_response("RecallToolResult", "call", {"ref": "a"})])
    agent = Agent(settings, ToolRegistry(), client=client)
    agent.messages = history()

    async def interrupt(calls):
        """在实际工具调度入口检查两个注册表，再模拟中途取消。"""
        assert "RecallToolResult" in agent.registry
        child = SubAgent(
            client=client, parent_registry=agent.registry, working_dir=settings.working_dir,
            allowed_tool_names=frozenset({"RecallToolResult"}),
        )
        assert "RecallToolResult" not in child.registry
        raise asyncio.CancelledError

    monkeypatch.setattr(agent, "_execute_tools", interrupt)
    with pytest.raises(asyncio.CancelledError):
        await agent.run("继续")
    assert "RecallToolResult" not in agent.registry
