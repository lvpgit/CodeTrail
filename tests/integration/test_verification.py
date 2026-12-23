"""模型响应按脚本回放。读写、pytest 子进程和会话数据库使用临时目录。"""

import json
import os
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from rich.console import Console

from codetrail.context.history import validate_history
from codetrail.core.agent import Agent, AgentCallbacks
from codetrail.session.tracing import span
from codetrail.terminal.ui import REPL, THEME
from codetrail.tools import create_tool_registry
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


@pytest.mark.parametrize("query", ["/verify --extra 只允许正数", "修复正数判断"])
async def test_extra_failure_reuses_same_case_after_edit(settings, tmp_path, monkeypatch, query):
    """真实运行两轮 pytest，确认补测能暴露缺陷，修复后必须重跑已有和原补充测试。"""
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-p no:cacheprovider")
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "system")
    (tmp_path / "calc.py").write_text("def positive(n): return False\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "from calc import positive\ndef test_one(): assert positive(1)\n", encoding="utf-8",
    )
    source = "from calc import positive\ndef test_zero(): assert not positive(0)\n"
    settings.max_turns = 12
    settings.auto_approve = False
    approve = AsyncMock(return_value=True)
    cmd = {"command": "python -m pytest -q"}
    client = MockAPIClient([
        make_tool_use_response("Write", "initial", {
            "path": "calc.py", "content": "def positive(n): return n >= 0\n",
        }),
        make_tool_use_response("Bash", "suite", cmd),
        make_tool_use_response("RunExtraTests", "boundary", {
            "code": source, "reason": "negative_case",
        }),
        make_tool_use_response("RunExtraTests", "swap", {"code": source.replace("0", "-1")}),
        make_tool_use_response("Edit", "fix", {
            "path": "calc.py", "old_str": "n >= 0", "new_str": "n > 0",
        }),
        make_tool_use_response("RunExtraTests", "stale", {}),
        make_tool_use_response("Bash", "retest", cmd),
        make_text_response("全部通过"),
    ])
    agent = Agent(settings, create_tool_registry(), AgentCallbacks(ask_permission=approve),
                  client=client)
    with span("chat") as trace:
        assert await agent.run(query) == "全部通过"
    review, = client.requests[2]["messages"]
    evidence = json.loads(review["content"])
    assert evidence["task"] == query and "1 passed" in evidence["pytest"]
    assert "n >= 0" in evidence["files"]["calc.py"]
    assert "test_one" in evidence["files"]["test_calc.py"]
    assert "extra_failed" in client.requests[3]["system"]
    assert "counterexample" not in client.requests[3]["system"]
    assert "test_zero" in client.requests[3]["messages"][-1]["content"][0]["content"]
    assert "stale" in client.requests[5]["system"]
    assert sum(step.kind == "verifier" for step in trace.children) == 1
    result, = client.requests[-1]["messages"][-1]["content"]
    assert result["tool_use_id"] == "retest" and "自动复测" in result["content"]
    assert not result["is_error"]
    validate_history(agent.messages)
    assert sum(bool(step.data.get("auto_retry")) for step in trace.children) == 1
    assert [step.data["reason"] for step in trace.children if step.status == "skipped"] == [
        "saved_case_required", "suite_not_passed",
    ]
    assert agent.verification.status == "passed"
    assert agent.verification.attempts == 4 and agent.verification.failures == 1
    supplied = [c.args[2]["code"] for c in approve.await_args_list if c.args[0] == "RunExtraTests"]
    assert supplied == [source, source]
    choices = [
        child.data for step in trace.children for child in step.children
        if child.kind == "extra_decision"
    ]
    assert choices == ([] if query.startswith("/verify") else [
        {"decision": "run", "reason": "negative_case"},
    ])
    assert "test_zero" not in str(trace)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["calc.py", "test_calc.py"]


async def test_real_pytest_failure_edit_and_recheck(settings, tmp_path, monkeypatch):
    """在临时项目中实际跑两次 pytest，确认首次失败时不能完成计划，修复后复测通过才可以。"""
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "system")
    (tmp_path / "calc.py").write_text("def add(a, b): return a - b\n")
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add(): assert add(3, 2) == 5\n"
    )
    settings.max_turns = 10
    test = {"command": "python -m pytest -q"}
    todo = {"content": "修复加法并通过测试", "status": "in_progress"}
    done = {"todos": [{**todo, "status": "completed"}]}
    client = MockAPIClient([
        make_tool_use_response("TodoWrite", "start", {"todos": [todo]}),
        make_tool_use_response("Bash", "first", test),
        make_tool_use_response("TodoWrite", "premature", done),
        make_tool_use_response("Edit", "fix", {
            "path": "calc.py", "old_str": "a - b", "new_str": "a + b",
        }),
        make_tool_use_response("Bash", "second", test),
        make_tool_use_response("SkipExtraTests", "skip", {"reason": "covered"}),
        make_tool_use_response("TodoWrite", "finish", done),
        make_text_response("修复完成。"),
    ])
    with (
        patch("codetrail.terminal.ui.PromptSession"),
        patch("codetrail.core.agent.APIClient", return_value=client),
    ):
        repl = REPL(settings)
    repl.console = Console(file=StringIO(), theme=THEME, width=150, color_system=None)
    repl._print_welcome = repl._check_api_key = lambda: None
    repl._run_config_wizard = AsyncMock()
    repl._get_input = AsyncMock(side_effect=["/verify 修复加法", "/trace", None])
    await repl.run()

    output = repl.console.file.getvalue()
    assert "pytest 验证未通过" in output and "pytest 验证通过" in output
    assert "纠错反馈" in output and "测试验证" in output and "修复完成。" in output
    assert "补测决策" in output and "明确跳过" in output and "独立验证器" in output
    failed = client.requests[2]
    assert "1 failed" in failed["messages"][-1]["content"][0]["content"]
    assert "Diagnose" in failed["system"]
    assert client.requests[3]["messages"][-1]["content"][0]["is_error"]
    assert "in_progress" in client.requests[3]["system"]
    assert "1 passed" in client.requests[6]["messages"][-1]["content"][0]["content"]
    assert repl.session_store.latest(tmp_path).state.todos == done["todos"]

    payload = repl.trace_store.recent()[0]["payload"]
    assert "test_calc.py" not in payload and "python -m pytest" not in payload
    root = json.loads(payload)
    assert root["data"]["verification"] == "passed"
    checks = [s["data"] for s in root["children"] if "attempt" in s["data"]]
    assert [(c["exit_code"], c["verification"]) for c in checks] == [(1, "failed"), (0, "passed")]
