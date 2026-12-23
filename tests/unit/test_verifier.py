"""用离线响应检查主请求与独立验证器之间的消息、工具和预算边界。"""

import json
from unittest.mock import AsyncMock

import pytest

from codetrail.context.compaction import estimate_context
from codetrail.context.history import validate_history
from codetrail.core.agent import Agent
from codetrail.core.verifier import Verifier
from codetrail.llm.api_client import ToolUseBlock
from codetrail.session.tracing import span
from codetrail.tools import ToolResult, create_tool_registry
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


def passing_suite(call_id="suite"):
    """让主模型请求运行已有测试，命令执行由模拟的 Bash 工具接管。"""
    return make_tool_use_response("Bash", call_id, {"command": "pytest -q"})


def offline_agent(settings, responses, **options):
    """构造不联网、不运行外部命令的 Agent，保留实际的提示词和工具过滤逻辑。"""
    registry = create_tool_registry()
    registry.get("Bash").execute = AsyncMock(return_value=ToolResult("1 passed", exit_code=0))
    return Agent(settings, registry, client=MockAPIClient(responses), **options)


async def test_first_request_is_identical_across_groups(settings):
    """三组在已有测试通过前使用相同的主模型输入，不提前提示补测策略。"""
    requests = []
    for group in ("full", "auto", "enhanced"):
        agent = offline_agent(
            settings, [make_text_response("wait"), make_text_response("stop")],
            require_extra_tests=group == "enhanced",
        )
        if group == "full":
            agent.registry.unregister("RunExtraTests")
        await agent.run("/verify 修复函数")
        requests.append(agent.client.requests[0])
    assert requests[0] == requests[1] == requests[2]
    names = {tool["name"] for tool in requests[0]["tools"]}
    assert not names.intersection({"RunExtraTests", "SkipExtraTests", "ReportTestConflict"})


async def test_review_uses_current_public_files_and_original_query_only(settings):
    """独立请求只收到本题公开材料，不继承会话、摘要、技能内容或隐藏测试。"""
    root = settings.working_dir
    public = {"calc.py": "x = 2", "test_calc.py": "def test_x(): assert x > 0"}
    for name, source in {**public, "hidden.py": "SECRET_ORACLE"}.items():
        (root / name).write_text(source, encoding="utf-8")
    agent = offline_agent(settings, [
        make_tool_use_response("Read", "read", {"path": "hidden.py"}),
        passing_suite(),
        make_tool_use_response("SkipExtraTests", "private_call", {"reason": "covered"}),
        make_text_response("done"),
    ], verification_files=tuple(public))
    agent.messages = [
        {"role": "user", "content": "PRIVATE_HISTORY"},
        {"role": "assistant", "content": "prior answer"},
    ]
    agent.context_summary = "PRIVATE_SUMMARY"
    with span("chat") as trace:
        assert await agent.run("PRIVATE_SKILL", memory_query="/verify 检查函数") == "done"
    review = agent.client.requests[2]
    message, = review["messages"]
    evidence = json.loads(message["content"])
    assert evidence["task"] == "/verify 检查函数" and evidence["files"] == public
    assert "SECRET_ORACLE" not in str(review) and "PRIVATE_" not in str(review)
    assert {t["name"] for t in review["tools"]} == {"RunExtraTests", "SkipExtraTests"}
    assert "private_call" not in str(agent.messages)
    assert "test_calc.py" not in str(trace) and "PRIVATE_" not in str(trace)
    validate_history(agent.messages)


@pytest.mark.parametrize("invalid", ["write", "multiple", "arguments"])
async def test_invalid_review_never_reaches_approval_or_execution(settings, invalid):
    """强制补测遇到越权、多个调用或参数错误时直接停止，不执行候选代码。"""
    settings.auto_approve = False
    request = make_tool_use_response("RunExtraTests", "case", {"code": "def test_x(): assert x"})
    if invalid == "write":
        request = make_tool_use_response("Write", "write", {"path": "bad.py", "content": "x"})
    elif invalid == "multiple":
        request.content_blocks.append(ToolUseBlock("other", "Bash", {"command": "pytest"}))
    else:
        request.tool_uses[0].input["reason"] = "invalid"
    agent = offline_agent(settings, [passing_suite(), request])
    agent.callbacks.ask_permission = AsyncMock(return_value=True)
    agent.registry.get("RunExtraTests").execute = AsyncMock()
    assert "尚未通过补充测试" in await agent.run("/verify --extra 检查函数")
    assert agent.verification.status == "review_failed"
    assert [t["name"] for t in agent.client.last_tools] == ["RunExtraTests"]
    agent.callbacks.ask_permission.assert_awaited_once()
    agent.registry.get("RunExtraTests").execute.assert_not_called()
    assert not (settings.working_dir / "bad.py").exists()


def truncated_review():
    """模拟输出达到上限的验证器，即使已有完整参数也不能提交这份用例。"""
    partial = make_tool_use_response("RunExtraTests", "partial", {"code": "DISCARDED_CASE"})
    partial.stop_reason = "max_tokens"
    return partial


@pytest.mark.parametrize("approve", [True, False])
async def test_mandatory_retry_discards_partial_output_and_keeps_approval(settings, approve):
    """截断后只审批精简请求返回的新用例，拒绝时不能执行或声称验证通过。"""
    settings.auto_approve = False
    data = {"code": "def test_zero(): assert abs(0) == 0"}
    agent = offline_agent(settings, [
        passing_suite(), truncated_review(),
        make_tool_use_response("RunExtraTests", "fresh", data), make_text_response("OK"),
    ])
    agent.callbacks.ask_permission = AsyncMock(side_effect=[True, approve])
    execute = AsyncMock(return_value=ToolResult("1 passed", exit_code=0))
    agent.registry.get("RunExtraTests").execute = execute
    with span("chat") as trace:
        answer = await agent.run("/verify --extra 检查函数")
    first, retry = agent.client.requests[1:3]
    assert first["max_tokens"] == settings.verifier_max_tokens
    assert retry["max_tokens"] == settings.verifier_retry_max_tokens
    assert agent.client.requests[0]["max_tokens"] == settings.max_tokens == 1024
    assert first["messages"] == retry["messages"] and first["tools"] == retry["tools"]
    assert "only one" in retry["system"] and "highest-risk gap" in retry["system"]
    assert "DISCARDED_CASE" not in str([retry, agent.messages, trace])
    assert [s.status for s in trace.children if s.kind == "verifier"] == ["incomplete", "ok"]
    assert agent.callbacks.ask_permission.await_count == 2
    assert agent.callbacks.ask_permission.await_args.args[-1] == data
    if approve:
        execute.assert_awaited_once_with(data, settings.working_dir)
        assert agent.client.requests[-1]["max_tokens"] == 1024
        assert answer == "OK" and agent.verification.status == "passed"
        assert agent.verification.attempts == 2 and agent.verification.failures == 0
    else:
        execute.assert_not_called()
        assert "未获批准" in answer and agent.verification.status == "denied"
    validate_history(agent.messages)


async def test_retry_limit_uses_remaining_budget_without_shortening_evidence(settings):
    """在输入能放下、重试上限放不下时，只分配剩余空间，不裁掉原始需求和证据。"""
    settings.verifier_max_tokens = 1000
    settings.verifier_retry_max_tokens = 6000
    settings.context_budget = 4000
    rules = "requirement " * 200
    (settings.working_dir / "rules.md").write_text(rules, encoding="utf-8")
    verifier = Verifier("check all rules", ("rules.md",))
    client = MockAPIClient([make_tool_use_response("RunExtraTests", "call", {"code": "ok"})])
    await verifier.review(
        client, settings, create_tool_registry(), (), "passed", mandatory=True, concise=True,
    )
    request, = client.requests
    evidence = json.loads(request["messages"][0]["content"])
    assert evidence["files"]["rules.md"] == rules and evidence["task"] == verifier.query
    assert settings.verifier_max_tokens < request["max_tokens"] < settings.verifier_retry_max_tokens
    assert estimate_context(
        request["messages"], request["system"], request["tools"], request["max_tokens"],
    ) == settings.context_budget


async def test_second_truncation_stops_without_running_partial_code(settings):
    """两次截断后停止强制验证，不能把生成失败计为 pytest 失败或沿用到下一轮。"""
    agent = offline_agent(settings, [
        passing_suite(), truncated_review(), truncated_review(), make_text_response("新回答"),
    ])
    execute = agent.registry.get("RunExtraTests").execute = AsyncMock()
    with span("chat") as trace:
        answer = await agent.run("/verify --extra 检查函数")
    assert trace.status == "review_failed" and "精简重试后仍达到输出上限" in answer
    assert agent.client.call_count == 3 and agent.verification.failures == 0
    assert agent.verification.attempts == 1 and agent.verification.pending
    execute.assert_not_called()
    assert await agent.run("普通问答") == "新回答"
    assert not agent.verification.review_truncated


async def test_passed_suite_keeps_users_reply_format_and_model_answer(settings):
    """确认成功后撤下重复执行提示，模型多写的内容原样保留，仍由调用方验收。"""
    answer = "OK，测试通过"
    agent = offline_agent(settings, [passing_suite(), make_text_response(answer)])
    agent.registry.unregister("RunExtraTests")
    assert await agent.run("/verify 修复函数，完成后只回复 OK") == answer
    first, final = (r["system"] for r in agent.client.requests)
    assert "If the user requests a fixed response" in first
    assert "Use the main Bash tool" in first and "Use the main Bash tool" not in final
    assert "Status: passed" in final and "requested final reply format" in final
    assert "DONE" not in final


async def test_oversized_task_cannot_be_silently_truncated(settings):
    """当用户需求本身已超预算时放弃独立请求，避免用截断的需求设计断言。"""
    settings.context_budget = settings.verifier_max_tokens + 1000
    client = MockAPIClient([])
    verifier = Verifier("x" * 20000)
    with span("chat") as trace:
        assert await verifier.review(
            client, settings, create_tool_registry(), (), "passed", mandatory=True,
        ) is None
    assert client.call_count == 0 and trace.children[0].status == "over_budget"


@pytest.mark.parametrize("mandatory", [False, True])
async def test_timeout_does_not_count_as_passing_extra_tests(settings, monkeypatch, mandatory):
    """验证器超时时按需模式保留已有测试结果，强制模式明确返回未验证。"""
    agent = offline_agent(
        settings, [passing_suite(), make_text_response("done")], require_extra_tests=mandatory,
    )
    monkeypatch.setattr("codetrail.core.verifier.request_model", AsyncMock(side_effect=TimeoutError))
    with span("chat") as trace:
        answer = await agent.run("/verify 检查函数")
    assert any(s.kind == "verifier" and s.status == "error" for s in trace.children)
    assert agent.verification.attempts == 1
    if mandatory:
        assert "尚未通过补充测试" in answer and agent.verification.pending
    else:
        assert answer == "done" and "未执行补测" in str(agent.messages)


async def test_observation_only_and_unchanged_file_do_not_add_reviews(settings):
    """只查看测试结果不启动验证器，同一内容重复写回也不重新生成测试。"""
    agent = offline_agent(settings, [passing_suite(), make_text_response("done")])
    assert await agent.run("运行测试，告诉我结果") == "done"
    assert agent.client.call_count == 2
    data = {"path": "calc.py", "content": "x = 1"}
    agent.client = MockAPIClient([
        make_tool_use_response("Write", "fix", data), passing_suite("first"),
        make_tool_use_response("SkipExtraTests", "skip", {"reason": "covered"}),
        make_tool_use_response("Write", "same", data), passing_suite("again"),
        make_text_response("done"),
    ])
    with span("chat") as trace:
        assert await agent.run("修改函数") == "done"
    assert sum(s.kind == "verifier" for s in trace.children) == 1
