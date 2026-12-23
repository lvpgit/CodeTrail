"""离线验证计划更新、预算、快照和主 Agent 的工具权限。"""

import json
from unittest.mock import AsyncMock

import pytest

from codetrail.context.compaction import ContextBudgetError, estimate_context
from codetrail.core.agent import Agent, AgentCallbacks, make_user_message
from codetrail.core.planning import MAX_CONTENT, MAX_TODOS, Plan
from codetrail.core.sub_agent import SubAgent
from codetrail.llm.prompts import tools_to_api_schema
from codetrail.terminal.ui import run_single_prompt
from codetrail.tools import create_tool_registry
from codetrail.tools.todo_tool import TodoWriteTool
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response

READ = {"content": "检查函数", "status": "in_progress"}
TEST = {"content": "运行回归测试", "status": "pending"}


def update(call_id, items):
    return make_tool_use_response("TodoWrite", call_id, {"todos": items})


@pytest.mark.parametrize("bad", [
    {}, {"todos": None}, {"todos": []}, {"todos": [TEST] * (MAX_TODOS + 1)},
    {"todos": [READ, {**READ, "content": "同时测试"}]},
    {"todos": [TEST, {**TEST, "status": "done"}]},
    {"todos": [None]}, {"todos": [dict(TEST, extra=1)]},
    *[{"todos": [{**TEST, "content": value}]} for value in (
        "  ", "line\nbreak", "\x1b[31mred", None, "x" * (MAX_CONTENT + 1),
    )],
])
async def test_invalid_plan_keeps_previous_items(bad, tmp_path):
    plan = Plan([READ])
    tool = TodoWriteTool(plan)
    assert not tool.is_read_only
    result = await tool.execute(bad, tmp_path)
    assert result.is_error and plan.todos == [READ]


async def test_plan_replaced_between_requests_and_finished_without_extra_call(settings):
    settings.auto_approve = False
    permission = AsyncMock(return_value=False)
    agent = Agent(settings, create_tool_registry(), AgentCallbacks(ask_permission=permission))
    revised = [{**READ, "status": "completed"}, {**TEST, "status": "in_progress"}]
    done = [{**item, "status": "completed"} for item in revised]
    agent.client = MockAPIClient([
        update("a", [READ]), update("b", revised),
        update("bad", [READ, READ]), update("c", done), make_text_response("done"),
    ])

    assert await agent.run("分步处理") == "done"
    first, second, third, retry, last = agent.client.requests
    schema = next(t for t in first["tools"] if t["name"] == "TodoWrite")
    assert schema["input_schema"]["required"] == ["todos"]
    assert "## Current plan" not in first["system"]
    assert "检查函数" in second["system"] and "运行回归测试" not in second["system"]
    assert third["system"].count("检查函数") == 1 and "运行回归测试" in third["system"]
    assert retry["system"] == third["system"]
    assert retry["messages"][-1]["content"][0]["is_error"]
    assert "## Current plan" not in last["system"]
    assert last["messages"][-1]["content"][0]["tool_use_id"] == "c"
    assert agent.plan.todos == done and not agent.plan.active
    permission.assert_not_awaited()


def test_restore_validates_before_replacing_and_isolates_subagents(settings):
    agent = Agent(settings, create_tool_registry())
    agent.plan.todos = [READ]
    snapshot = agent.export_state()
    snapshot.todos[0]["status"] = "unknown"
    with pytest.raises(ValueError):
        agent.restore_state(snapshot)
    assert agent.plan.todos == [READ]
    sub = SubAgent(
        agent.client, agent.registry, settings.working_dir,
        allowed_tool_names=frozenset({"Read", "TodoWrite"}),
    )
    assert sub.registry.tool_names == ["Read"]
    agent.clear_history()
    assert not agent.plan.todos


@pytest.mark.parametrize("manual", [False, True])
async def test_plan_survives_compaction_without_replaying_old_tool(settings, monkeypatch, manual):
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **k: "system")
    settings.compact_recent_tokens = 0
    settings.compact_keep_recent = 2
    settings.summary_max_tokens = 128
    agent = Agent(settings, create_tool_registry())
    agent.client = MockAPIClient([
        update("old", [READ, TEST]), make_text_response("later"),
        make_text_response("ok"), make_text_response("brief"), make_text_response("continued"),
    ])
    await agent.run("initial task " + "x" * 3500)
    await agent.run("wait")
    if manual:
        assert await agent.summarize_history()
    else:
        tools = tools_to_api_schema(agent.main_tools)
        pending = [*agent.messages, make_user_message("continue")]
        # 不含计划时恰好装得下。附加计划后应触发摘要。
        settings.context_budget = estimate_context(pending, "system", tools, settings.max_tokens)
    assert await agent.run("continue") == "continued"
    summary, final = agent.client.requests[-2:]
    assert summary["tools"] is None and "## Current plan" not in summary["system"]
    assert "TodoWrite" not in json.dumps(final["messages"])
    assert "运行回归测试" in final["system"] and "brief" in final["system"]
    assert agent.plan.todos == [READ, TEST]
    assert estimate_context(
        final["messages"], final["system"], final["tools"], settings.max_tokens,
    ) <= settings.context_budget


async def test_disabled_compaction_checks_plan_before_call(settings, mock_registry):
    settings.auto_compact = False
    settings.context_budget = estimate_context([], "system", [], settings.max_tokens)
    agent = Agent(settings, mock_registry)
    agent.plan.todos = [READ]
    with pytest.raises(ContextBudgetError):
        await agent._prepare_context("system", [])


async def test_single_prompt_shows_progress_but_does_not_save(settings, monkeypatch, capsys):
    monkeypatch.setattr("codetrail.terminal.ui.Path.home", lambda: settings.working_dir)
    client = MockAPIClient([update("a", [READ, TEST]), make_text_response("done")])
    monkeypatch.setattr("codetrail.core.agent.APIClient", lambda settings: client)
    await run_single_prompt(settings, "work")
    out = capsys.readouterr().out
    assert "已完成 0/2" in out and "检查函数" in out and "运行回归测试" in out
    assert not (settings.working_dir / ".codetrail" / "sessions.db").exists()
