"""验证证据、提前结束、审批和重试上限。全程使用模拟模型和模拟命令。"""

from unittest.mock import AsyncMock, patch

import pytest

from codetrail.agent import Agent, AgentCallbacks
from codetrail.api_client import ToolUseBlock
from codetrail.history import validate_history
from codetrail.tools import ToolResult, create_tool_registry
from codetrail.tracing import span
from codetrail.ui import run_single_prompt
from codetrail.verification import MAX_FAILURES, pytest_targets, requires_pytest
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


@pytest.fixture
def agent(settings, monkeypatch):
    """创建离线 Agent，让每个用例自行指定模型回复和 Bash 执行结果。"""
    monkeypatch.setattr("codetrail.agent.build_system_prompt", lambda *a, **k: "system")
    with patch("codetrail.agent.APIClient"):
        app = Agent(settings, create_tool_registry(), AgentCallbacks())
    app.registry.get("Bash").execute = AsyncMock()
    return app


def run_tests(call_id, command="pytest -q"):
    """构造一条让 Agent 调用 Bash 的模拟模型回复。这里只生成请求，命令尚未执行。"""
    return make_tool_use_response("Bash", call_id, {"command": command})


@pytest.mark.parametrize(("command", "targets"), [
    ("pytest -q", ()),
    ("python -m pytest tests/test_calc.py -q", ("tests/test_calc.py",)),
    (r".\.venv\Scripts\python.exe -m pytest -q", ()),
    (".venv/bin/pytest tests/unit --tb=short", ("tests/unit",)),
    ("pytest --version", None),
    ("pytest --collect-only", None),
    ("pytest -k one", None),
    ("pytest || echo OK", None),
    ("pytest\nexit 0", None),
    ("echo pytest", None),
    ("git status", None),
])
def test_only_standalone_test_commands_count(command, targets):
    """检查能否提取测试路径，并排除查看版本、收集用例和组合命令。"""
    assert pytest_targets(command) == targets


def test_required_only_for_explicit_goals(tmp_path):
    """区分要求测试通过的任务、普通问答和只想查看测试结果的请求。"""
    assert requires_pytest("/verify 修复函数", tmp_path)
    assert requires_pytest("确保 pytest 通过", tmp_path)
    assert not requires_pytest("确保所有测试通过", tmp_path)
    (tmp_path / "pyproject.toml").touch()
    assert requires_pytest("修复代码，并确保现有测试全部通过", tmp_path)
    assert requires_pytest("修改一个 Python 函数，并运行已有测试验证修改", tmp_path)
    assert requires_pytest("Fix the function and ensure all tests pass", tmp_path)
    assert not requires_pytest("如何确保所有测试通过？", tmp_path)
    assert not requires_pytest("只分析失败原因，不要修改代码", tmp_path)
    assert not requires_pytest("运行测试，告诉我结果", tmp_path)


async def test_missing_result_gets_one_reminder_without_leaking_draft_or_faking_messages(agent):
    """模型连续两次提前报喜时只提醒一次，终端和历史都保留程序核实后的答复。"""
    texts, notices = [], []
    agent.callbacks.on_text = texts.append
    agent.callbacks.on_verification = notices.append
    agent.client = MockAPIClient([
        make_text_response("虚假的成功"), make_text_response("另一次误报"),
        make_text_response("普通回答"),
    ])
    with span("chat") as trace:
        reply = await agent.run("/verify 修复函数")
    assert "未获得" in reply and texts == [reply] and len(notices) == 1
    assert [s.kind for s in trace.children].count("correction") == 1
    first, second = agent.client.requests
    assert first["messages"] == second["messages"] == agent.messages[:1]
    assert "previous answer" in second["system"]
    assert len(agent.messages) == 2 and agent.messages[-1]["content"][0]["text"] == reply
    assert await agent.run("新问题") == "普通回答"
    assert "Required pytest" not in agent.client.last_system


async def test_success_needs_exit_code_and_matching_scope(agent):
    """要求全部测试通过时，只有成功文案或只跑通单个文件都不够。"""
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("All tests passed!"), ToolResult("ok", exit_code=0),
        ToolResult("ok", exit_code=0),
    ]
    agent.client = MockAPIClient([
        run_tests("no-code"), run_tests("narrow", "pytest tests/test_one.py"),
        run_tests("full"), make_text_response("完成"),
    ])
    assert await agent.run("/verify 确保所有测试通过") == "完成"
    assert "Status: failed" in agent.client.requests[1]["system"]
    assert "Status: partial" in agent.client.requests[2]["system"]
    assert "Status: passed" in agent.client.last_system
    assert agent.verification.attempts == 3 and agent.verification.failures == 1


async def test_edit_invalidates_pass_and_new_input_cannot_reuse_it(agent):
    """先测试再改文件必须复测，下一条用户输入也不能沿用这次的通过结果。"""
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("ok", exit_code=0), ToolResult("ok", exit_code=0),
    ]
    agent.client = MockAPIClient([
        run_tests("before"),
        make_tool_use_response("Write", "change", {"path": "calc.py", "content": "x = 2"}),
        make_text_response("过期的成功"),
        run_tests("after"), make_text_response("复测通过"),
        make_text_response("上一轮通过"), make_text_response("通过"),
    ])
    assert await agent.run("/verify 修改函数") == "复测通过"
    assert "Status: stale" in agent.client.requests[2]["system"]
    assert "过期的成功" not in str(agent.messages)
    assert "未获得" in await agent.run("/verify 再测一次")
    assert agent.verification.attempts == 0


async def test_denial_stops_batch_without_reapproval_or_unpaired_tools(agent):
    """用户拒绝后跳过同批剩余命令，仍为每个调用返回对应的工具结果。"""
    agent.settings.auto_approve = False
    agent.callbacks.ask_permission = AsyncMock(return_value=False)
    batch = run_tests("denied")
    batch.content_blocks.append(ToolUseBlock("later", "Bash", {"command": "pytest"}))
    agent.client = MockAPIClient([batch])
    assert "未获批准" in await agent.run("/verify 修复函数")
    agent.callbacks.ask_permission.assert_awaited_once()
    agent.registry.get("Bash").execute.assert_not_awaited()
    assert len(agent.messages[-2]["content"]) == 2
    assert all(item["is_error"] for item in agent.messages[-2]["content"])
    validate_history(agent.messages)


async def test_failure_limit_stops_in_same_batch_and_keeps_evidence(agent):
    """失败次数达到上限后，确认同批下一条命令没有执行，用户能看到失败原因。"""
    bash = agent.registry.get("Bash")
    bash.execute.side_effect = [
        ToolResult("failed", is_error=True, exit_code=1) for _ in range(MAX_FAILURES)
    ]
    calls = [run_tests(str(i)) for i in range(MAX_FAILURES)]
    calls[-1].content_blocks.append(ToolUseBlock("extra", "Bash", {"command": "pytest"}))
    agent.client = MockAPIClient(calls)
    with span("chat") as trace:
        result = await agent.run("/verify 修复函数")
    assert "达到失败次数上限" in result and "退出码 1" in result
    assert bash.execute.await_count == MAX_FAILURES
    assert trace.status == "verification_limit"
    assert trace.children[-1].status == "skipped"
    validate_history(agent.messages)


async def test_read_only_test_report_allows_failure_without_forcing_fixes(agent):
    """用户只要求查看测试结果时，允许模型直接报告失败。"""
    agent.registry.get("Bash").execute.return_value = ToolResult("failed", True, exit_code=1)
    agent.client = MockAPIClient([run_tests("check"), make_text_response("有失败项")])
    assert await agent.run("只运行测试并报告结果") == "有失败项"
    assert agent.client.call_count == 2


async def test_single_prompt_respects_turn_limit_and_never_prints_false_claim(
    settings, tmp_path, monkeypatch, capsys,
):
    """单次命令耗尽轮数后直接报告缺少验证结果，不再调用模型。"""
    monkeypatch.setattr("codetrail.ui.Path.home", lambda: tmp_path)
    settings.max_turns = 1
    client = MockAPIClient([make_text_response("虚假的成功")])
    with patch("codetrail.agent.APIClient", return_value=client):
        reply = await run_single_prompt(settings, "/verify 修复函数")
    assert client.call_count == 1
    assert "调用次数上限" in reply
    assert "未获得" in reply and capsys.readouterr().out.strip() == reply
