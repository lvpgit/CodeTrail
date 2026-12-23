"""用模拟模型和命令检查验证证据、断言争议、审批与重试上限。文件操作在临时目录执行。"""

from unittest.mock import AsyncMock, patch

import pytest

from codetrail.context.history import validate_history
from codetrail.core.agent import Agent, AgentCallbacks
from codetrail.core.verification import MAX_FAILURES, Verification, pytest_targets, requires_pytest
from codetrail.llm.api_client import ToolUseBlock
from codetrail.session.tracing import span
from codetrail.terminal.ui import run_single_prompt
from codetrail.tools import ToolResult, create_tool_registry
from codetrail.tools.extra_tests_tool import RunExtraTestsTool
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


@pytest.fixture
def agent(settings, monkeypatch):
    """创建离线 Agent，让每个用例自行指定模型回复和 Bash 执行结果。"""
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **k: "system")
    with patch("codetrail.core.agent.APIClient"):
        app = Agent(settings, create_tool_registry(), AgentCallbacks())
    app.registry.get("Bash").execute = AsyncMock()
    return app


def run_tests(call_id, command="pytest -q"):
    """构造一条让 Agent 调用 Bash 的模拟模型回复。这里只生成请求，命令尚未执行。"""
    return make_tool_use_response("Bash", call_id, {"command": command})


def covered():
    """让独立验证器明确报告已有断言覆盖需求，主模型继续处理原任务。"""
    return make_tool_use_response("SkipExtraTests", "skip", {"reason": "covered"})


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
        run_tests("full"), covered(), make_text_response("完成"),
    ])
    assert await agent.run("/verify 确保所有测试通过") == "完成"
    assert "Status: failed" in agent.client.requests[1]["system"]
    assert "Status: partial" in agent.client.requests[2]["system"]
    assert "Status: passed" in agent.client.last_system
    assert agent.verification.attempts == 3 and agent.verification.failures == 1


def test_unconfirmed_write_invalidates_pass_without_proving_a_fix():
    """无法比较旧内容时，旧结论失效，但这次写入也不能解锁失败用例的复测。"""
    check = Verification()
    check.start("/verify 检查函数", required=True, allow_extra=True)
    check.observe("Bash", {"command": "pytest"}, ToolResult("ok", exit_code=0))
    check.observe("Write", {}, ToolResult("written", changed=None))
    assert check.status == "stale"
    check.observe("Bash", {"command": "pytest"}, ToolResult("ok", exit_code=0))
    check.observe("RunExtraTests", {"code": "case"}, ToolResult("failed", True, exit_code=1))
    check.observe("Write", {}, ToolResult("written", changed=None))
    check.observe("Bash", {"command": "pytest"}, ToolResult("ok", exit_code=0))
    assert check.status == "extra_blocked" and not check.retry_extra


async def test_edit_invalidates_pass_and_new_input_cannot_reuse_it(agent):
    """先测试再改文件必须复测，下一条用户输入也不能沿用这次的通过结果。"""
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("ok", exit_code=0), ToolResult("ok", exit_code=0),
    ]
    agent.client = MockAPIClient([
        run_tests("before"), covered(),
        make_tool_use_response("Write", "change", {"path": "calc.py", "content": "x = 2"}),
        make_text_response("过期的成功"),
        run_tests("after"), covered(), make_text_response("复测通过"),
        make_text_response("上一轮通过"), make_text_response("通过"),
    ])
    assert await agent.run("/verify 修改函数") == "复测通过"
    assert "Status: stale" in agent.client.requests[3]["system"]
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


async def test_extra_requires_both_checks_and_resets_on_next_input(agent):
    """强制验证器未给出有效决策时阻止交付并跳过同批计划，下一轮可重新按需验证。"""
    agent.settings.max_turns = 8
    agent.registry.get("Bash").execute.return_value = ToolResult("ok", exit_code=0)
    done = {"todos": [{"content": "验收", "status": "completed"}]}
    suite = run_tests("original")
    suite.content_blocks.append(ToolUseBlock("plan", "TodoWrite", done))
    agent.client = MockAPIClient([
        make_tool_use_response("RunExtraTests", "early", {"code": "not yet"}),
        suite, make_text_response("验证器误报"),
        run_tests("ordinary"), covered(), make_text_response("已有测试已通过"),
    ])
    with patch.object(RunExtraTestsTool, "run_tests") as execute:
        reply = await agent.run("/verify --extra 验证函数")
    execute.assert_not_called()
    assert "尚未通过补充测试" in reply and "误报" not in str(agent.messages)
    requests = agent.client.requests
    assert agent.messages[-2]["content"][-1]["is_error"]
    assert agent.verification.status == "review_failed"
    assert all("RunExtraTests" not in str(r["tools"]) for r in requests[:2])
    assert "counterexample" in requests[2]["system"]
    assert {t["name"] for t in requests[2]["tools"]} == {"RunExtraTests"}
    validate_history(agent.messages)
    assert await agent.run("/verify 再验证") == "已有测试已通过"
    assert "RunExtraTests" not in {t["name"] for t in agent.client.last_tools}
    assert not agent.verification.extra_required


@pytest.mark.parametrize("query", ["修复计算逻辑", "/verify 修复计算逻辑"])
async def test_review_after_pass_can_skip_without_changing_result(agent, query):
    """文件修改后由验证器明确跳过补测，确认不重复运行且不改变最终答复格式。"""
    agent.registry.get("Bash").execute.return_value = ToolResult("ok", exit_code=0)
    agent.client = MockAPIClient([
        make_tool_use_response("Write", "fix", {"path": "calc.py", "content": "x = 1"}),
        run_tests("suite"),
        make_tool_use_response("SkipExtraTests", "covered", {"reason": "covered"}),
        make_text_response("DONE"),
    ])
    with span("chat") as trace:
        assert await agent.run(query) == "DONE"
    first, _, review, final = agent.client.requests
    assert "RunExtraTests" not in str(first["tools"])
    assert "actual assertions" in review["system"]
    assert "counterexample" in review["system"] and "state transitions" in review["system"]
    assert "unspecified behavior" in review["system"]
    assert "SkipExtraTests" in {tool["name"] for tool in review["tools"]}
    assert "counterexample" not in final["system"]
    assert "SkipExtraTests" not in str(final["tools"])
    skip = next(step for step in trace.children if step.data.get("name") == "SkipExtraTests")
    assert skip.children[0].data == {"decision": "skip", "reason": "covered"}
    assert agent.verification.status == "passed" and agent.verification.attempts == 1
    validate_history(agent.messages)


async def test_review_rejects_premature_skip_and_invalid_reason(agent):
    """缺少通过证据或原因格式非法时不采纳，直接结束时只能记录为未说明。"""
    agent.registry.get("Bash").execute.return_value = ToolResult("ok", exit_code=0)
    agent.client = MockAPIClient([
        make_tool_use_response("SkipExtraTests", "early", {"reason": "covered"}),
        run_tests("suite"),
        make_tool_use_response("SkipExtraTests", "unsafe", {"reason": "PRIVATE"}),
        make_text_response("DONE"),
    ])
    with span("chat") as trace:
        assert await agent.run("/verify 检查函数") == "DONE"
    assert agent.client.requests[1]["messages"][-1]["content"][0]["is_error"]
    assert "未执行补测" in str(agent.client.requests[3]["messages"])
    event, = [s for s in trace.children if s.kind == "extra_decision"]
    assert event.data == {"decision": "unreported", "reason": "invalid_review"}
    assert "PRIVATE" not in str(trace)


async def test_skip_expires_after_edit_and_does_not_waive_forced_check(agent):
    """重新修改文件会恢复覆盖检查，下一轮开启强制补测后不能沿用跳过工具。"""
    agent.settings.max_turns = 7
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("ok", exit_code=0) for _ in range(3)
    ]
    agent.client = MockAPIClient([
        run_tests("old"), make_tool_use_response("SkipExtraTests", "ok", {"reason": "covered"}),
        make_tool_use_response("Write", "edit", {"path": "calc.py", "content": "x = 2"}),
        run_tests("new"), covered(), make_text_response("DONE"),
        run_tests("forced"), make_tool_use_response("SkipExtraTests", "no", {"reason": "covered"}),
        make_text_response("DONE"), make_text_response("DONE"),
    ])
    assert await agent.run("/verify 修改函数") == "DONE"
    assert "counterexample" not in agent.client.requests[3]["system"]
    assert "counterexample" in agent.client.requests[4]["system"]
    assert "尚未通过补充测试" in await agent.run("/verify --extra 验证函数")
    assert "SkipExtraTests" not in {t["name"] for t in agent.client.last_tools}


async def test_denied_optional_request_is_not_a_skip_or_execution(agent):
    """模型提出补测后被用户拒绝时，明确保留模型的选择与审批结果。"""
    agent.settings.auto_approve = False
    agent.callbacks.ask_permission = AsyncMock(side_effect=[True, False])
    agent.registry.get("Bash").execute.return_value = ToolResult("ok", exit_code=0)
    data = {"code": "def test_secret(): assert abs(-1) == 1", "reason": "edge_case"}
    agent.client = MockAPIClient([
        run_tests("suite"), make_tool_use_response("RunExtraTests", "edge", data),
    ])
    with span("chat") as trace, patch.object(RunExtraTestsTool, "run_tests") as execute:
        assert "未获批准" in await agent.run("/verify 检查负数")
    execute.assert_not_called()
    request = trace.children[-1]
    assert request.status == "denied" and agent.verification.attempts == 1
    assert request.children[0].data == {"decision": "run", "reason": "edge_case"}
    assert "test_secret" not in str(trace)


async def test_interrupted_answer_is_not_counted_as_a_choice(agent):
    """验证器输出被截断时，明确标为无有效决策，不能解释为主动跳过。"""
    agent.registry.get("Bash").execute.return_value = ToolResult("ok", exit_code=0)
    partial = make_text_response("未写完")
    partial.stop_reason = "max_tokens"
    agent.client = MockAPIClient([run_tests("suite"), partial, make_text_response("已有测试通过")])
    with span("chat") as trace:
        await agent.run("/verify 检查函数")
    assert trace.status == "end_turn"
    assert any(s.kind == "verifier" and s.status == "incomplete" for s in trace.children)
    assert not any(s.data.get("decision") == "skip" for s in trace.children)
    assert "未写完" not in str(agent.messages)


async def test_plain_chat_can_skip_tests(agent):
    """普通对话不会收到补测工具定义，也不产生额外请求。"""
    agent.client = MockAPIClient([make_text_response("解释函数")])
    assert await agent.run("解释这个函数") == "解释函数"
    assert not agent.verification.required
    assert "RunExtraTests" not in {t["name"] for t in agent.client.last_tools}
    assert agent.client.call_count == 1
    agent.registry.get("Bash").execute.assert_not_called()


@pytest.mark.parametrize(("code", "kind"), [
    (1, "public_failure"), (2, "interrupted"), (3, "internal_error"),
    (4, "usage_error"), (5, "no_tests"), (None, "no_result"), (127, "execution_error"),
])
def test_failure_diagnosis_uses_exit_code(code, kind):
    """确保模型与轨迹看到同一失败类别，不能把收集失败或未执行当成实现错误。"""
    check = Verification()
    check.start("run", required=True)
    with span("tool") as trace:
        check.observe("Bash", {"command": "pytest"}, ToolResult("err", True, exit_code=code))
    assert trace.data["failure_kind"] == kind and kind in check.context()
    assert check.pending and not check.failed_code


async def test_unchanged_case_cannot_be_repeated_or_counted_as_passed(agent):
    """复现原样覆盖、空编辑、编辑失败和重复执行已有测试，确认它们都不能解锁失败的补测。"""
    agent.settings.max_turns = 8
    path = agent.settings.working_dir / "calc.py"
    path.write_text("x = 1\n", encoding="utf-8")
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("ok", exit_code=0) for _ in range(3)
    ]
    data = {"code": "def test_case(): assert abs(-1) == 0"}
    agent.client = MockAPIClient([
        run_tests("suite"), make_tool_use_response("RunExtraTests", "edge", data),
        make_tool_use_response("RunExtraTests", "same", data),
        make_tool_use_response("Write", "rewrite", {"path": "calc.py", "content": "x = 1\n"}),
        make_tool_use_response("Edit", "noop", {"path": "calc.py", "old_str": "1", "new_str": "1"}),
        make_tool_use_response("Edit", "err", {"path": "calc.py", "old_str": "2", "new_str": "3"}),
        run_tests("again"), run_tests("again2"), make_text_response("虚假的成功"),
    ])
    failure = ToolResult("original assertion failed", is_error=True, exit_code=1)
    with (
        span("chat") as trace,
        patch.object(RunExtraTestsTool, "run_tests", return_value=failure) as run,
    ):
        reply = await agent.run("/verify --extra 负数")
    run.assert_awaited_once()
    assert "original assertion failed" in reply and "虚假的成功" not in reply
    assert "extra_failure" in agent.client.requests[2]["system"]
    assert "ReportTestConflict" in agent.client.requests[2]["system"]
    assert any(s.data.get("reason") == "unchanged_after_failure" for s in trace.children)
    assert agent.verification.status == "extra_blocked" and agent.verification.pending
    assert agent.verification.attempts == 4 and agent.verification.failures == 1
    validate_history(agent.messages)


async def test_dispute_keeps_original_case_and_stops_batch(agent):
    """只有真实补测失败后才能报告具体冲突。程序保留证据、跳过后续写入，不接受虚假的通过。"""
    agent.registry.get("Bash").execute.return_value = ToolResult("ok", exit_code=0)
    data = {"code": "def test_case(): assert abs(-1) == 0"}
    reason = {"rule": "需求要求返回绝对值", "mismatch": "测试期望为零，按定义应为一"}
    dispute = make_tool_use_response("ReportTestConflict", "report", reason)
    dispute.content_blocks.append(ToolUseBlock("late", "Write", {"path": "wrong", "content": "x"}))
    agent.client = MockAPIClient([
        make_tool_use_response("ReportTestConflict", "early", reason),
        run_tests("suite"), make_tool_use_response("RunExtraTests", "edge", data),
        make_tool_use_response("ReportTestConflict", "empty", {"rule": "", "mismatch": "?"}),
        dispute, make_text_response("普通回答"),
    ])
    failure = ToolResult(
        "E   assert 1 == 0\n\nFAILED test_extra.py::test_case\n1 failed",
        is_error=True, exit_code=1,
    )
    with span("chat") as trace, patch.object(RunExtraTestsTool, "run_tests", return_value=failure):
        reply = await agent.run("/verify 检查负数")
    assert "未完成验证" in reply and all(field in reply for field in reason.values())
    assert "test_extra.py::test_case" in reply and "assert 1 == 0" in reply
    assert "assert 1 == 0" not in str(trace)
    assert trace.status == "test_conflict" and reason["rule"] not in str(trace)
    assert agent.verification.pending and agent.verification.failed_code == data["code"]
    assert not (agent.settings.working_dir / "wrong").exists()
    assert agent.messages[-2]["content"][1]["is_error"]
    validate_history(agent.messages)
    assert await agent.run("新问题") == "普通回答"
    assert not agent.verification.conflict and not agent.verification.failed_code


async def test_auto_retry_requires_original_suite_and_approval(agent):
    """缩小范围或已有测试失败时不复测，恢复原范围通过后拒绝审批也不能执行。"""
    agent.settings.max_turns = 8
    agent.settings.auto_approve = False
    agent.callbacks.ask_permission = AsyncMock(side_effect=[True] * 6 + [False])
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("ok", exit_code=0), ToolResult("ok", exit_code=0),
        ToolResult("failed", is_error=True, exit_code=1), ToolResult("ok", exit_code=0),
    ]
    data = {"code": "def test_edge(): assert abs(-1) == 1"}
    agent.client = MockAPIClient([
        run_tests("existing"), make_tool_use_response("RunExtraTests", "edge", data),
        make_tool_use_response("Write", "fix", {"path": "calc.py", "content": "x = 1"}),
        run_tests("partial", "pytest test_one.py"), run_tests("failure"), run_tests("full"),
    ])
    failure = ToolResult("assertion failed", is_error=True, exit_code=1)
    with patch.object(RunExtraTestsTool, "run_tests", return_value=failure) as execute:
        assert "未获批准" in await agent.run("/verify 检查负数")
    execute.assert_awaited_once()
    assert agent.callbacks.ask_permission.await_args.args[2] == data
    assert agent.verification.status == "denied"
    result, = agent.messages[-2]["content"]
    assert result["tool_use_id"] == "full" and result["is_error"]
    validate_history(agent.messages)


async def test_automatic_failure_reaches_model_and_counts_toward_limit(agent):
    """确认两次不同修改仍未解决问题时，模型看到原断言错误，累计三次失败后停止。"""
    agent.settings.max_turns = 6
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("ok", exit_code=0) for _ in range(3)
    ]
    data = {"code": "def test_edge(): assert abs(-1) == 1"}
    agent.client = MockAPIClient([
        run_tests("existing"), make_tool_use_response("RunExtraTests", "edge", data),
        make_tool_use_response("Write", "fix1", {"path": "calc.py", "content": "x = 1"}),
        run_tests("first_retry"),
        make_tool_use_response("Write", "fix2", {"path": "calc.py", "content": "x = 2"}),
        run_tests("last_retry"),
    ])
    failures = [ToolResult(f"case {i}", is_error=True, exit_code=1) for i in range(3)]
    with patch.object(RunExtraTestsTool, "run_tests", side_effect=failures) as execute:
        assert "失败次数上限" in await agent.run("/verify 检查负数")
    result, = agent.client.requests[-2]["messages"][-1]["content"]
    assert result["is_error"] and "case 1" in result["content"]
    assert result["tool_use_id"] == "first_retry"
    assert [call.args[0] for call in execute.await_args_list] == [data["code"]] * 3
    validate_history(agent.messages)


async def test_repeated_public_success_preserves_extra_pass(agent):
    """同一版本的补测已通过，重复执行原测试不会再要求提交补充用例。"""
    agent.settings.max_turns = 6
    agent.registry.get("Bash").execute.side_effect = [
        ToolResult("ok", exit_code=0) for _ in range(2)
    ]
    data = {"code": "def test_edge(): assert abs(-1) == 1"}
    agent.client = MockAPIClient([
        run_tests("suite"), make_tool_use_response("RunExtraTests", "edge", data),
        run_tests("again"), make_text_response("已验证"),
    ])
    with patch.object(RunExtraTestsTool, "run_tests", return_value=ToolResult("ok", exit_code=0)):
        assert await agent.run("/verify --extra 检查负数") == "已验证"


async def test_extra_needs_approval_before_running_python(agent):
    """拒绝补测时停止任务，不执行待审批的源代码。"""
    agent.settings.auto_approve = False
    agent.callbacks.ask_permission = AsyncMock(side_effect=[True, False])
    agent.registry.get("Bash").execute.return_value = ToolResult("ok", exit_code=0)
    data = {"code": "def test_edge(): assert abs(-1) == 1"}
    agent.client = MockAPIClient([
        run_tests("existing"), make_tool_use_response("RunExtraTests", "denied", data),
    ])
    with patch.object(RunExtraTestsTool, "run_tests") as execute:
        assert "未获批准" in await agent.run("/verify --extra 检查负数")
    execute.assert_not_called()
    assert agent.callbacks.ask_permission.await_args.args[2] == data
    validate_history(agent.messages)


@pytest.mark.parametrize("code", ["", "def test_empty(): pass", "def test_skip(): assert True",
                                  "def test_invalid(:", "assert abs(-1) == 1"])
async def test_invalid_extra_source_does_not_run_python(code, tmp_path):
    """没有可执行断言或语法错误时，直接退回用例，避免把空测试当作验收结果。"""
    with patch.object(RunExtraTestsTool, "run_tests") as execute:
        result = await RunExtraTestsTool().run({"code": code}, tmp_path)
    assert result.is_error and result.exit_code is None
    execute.assert_not_called()


async def test_single_prompt_respects_turn_limit_and_never_prints_false_claim(
    settings, tmp_path, monkeypatch, capsys,
):
    """单次命令耗尽轮数后直接报告缺少验证结果，不再调用模型。"""
    monkeypatch.setattr("codetrail.terminal.ui.Path.home", lambda: tmp_path)
    settings.max_turns = 1
    client = MockAPIClient([make_text_response("虚假的成功")])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        reply = await run_single_prompt(settings, "/verify 修复函数")
    assert client.call_count == 1
    assert "调用次数上限" in reply
    assert "未获得" in reply and capsys.readouterr().out.strip() == reply
