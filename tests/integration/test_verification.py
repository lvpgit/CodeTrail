"""模型响应按脚本回放。读写、pytest 子进程和会话数据库使用临时目录。"""

import json
import os
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, patch

from rich.console import Console

from codetrail.ui import REPL, THEME
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


async def test_real_pytest_failure_edit_and_recheck(settings, tmp_path, monkeypatch):
    """在临时项目中实际跑两次 pytest，确认首次失败时不能完成计划，修复后复测通过才可以。"""
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setattr("codetrail.agent.build_system_prompt", lambda *a, **kw: "system")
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
        make_tool_use_response("TodoWrite", "finish", done),
        make_text_response("修复完成。"),
    ])
    with (
        patch("codetrail.ui.PromptSession"),
        patch("codetrail.agent.APIClient", return_value=client),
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
    failed = client.requests[2]
    assert "1 failed" in failed["messages"][-1]["content"][0]["content"]
    assert "Diagnose" in failed["system"]
    assert client.requests[3]["messages"][-1]["content"][0]["is_error"]
    assert "in_progress" in client.requests[3]["system"]
    assert "1 passed" in client.requests[5]["messages"][-1]["content"][0]["content"]
    assert repl.session_store.latest(tmp_path).state.todos == done["todos"]

    payload = repl.trace_store.recent()[0]["payload"]
    assert "test_calc.py" not in payload and "python -m pytest" not in payload
    root = json.loads(payload)
    assert root["data"]["verification"] == "passed"
    checks = [s["data"] for s in root["children"] if "attempt" in s["data"]]
    assert [(c["exit_code"], c["verification"]) for c in checks] == [(1, "failed"), (0, "passed")]
