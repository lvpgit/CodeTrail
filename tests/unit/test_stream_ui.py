"""用模拟事件检查交互终端的分段、换行和单次命令输出。"""

from io import StringIO
from unittest.mock import AsyncMock, patch

import pytest
from rich.console import Console

from codetrail.llm.api_client import StreamEvent, ThinkingBlock
from codetrail.terminal.ui import REPL, THEME, run_single_prompt
from tests.conftest import MockAPIClient, make_text_response


@pytest.fixture
def model(tmp_path, monkeypatch):
    async def stream(**kwargs):
        response = make_text_response("示例回答")
        yield StreamEvent("thinking_start")
        if len(kwargs["messages"]) == 1:
            response.content_blocks.insert(0, ThinkingBlock("示例片段"))
            yield StreamEvent("thinking", "示例片段")
        yield StreamEvent("text", "示例回答")
        yield StreamEvent("done", response)

    client = MockAPIClient([])
    client.stream_message = stream
    monkeypatch.setattr("codetrail.terminal.ui.Path.home", lambda: tmp_path)
    monkeypatch.setattr("codetrail.core.agent.APIClient", lambda settings: client)
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *args, **kwargs: "system")


@pytest.fixture
def repl(settings, model):
    with patch("codetrail.terminal.ui.PromptSession"):
        app = REPL(settings)
    app.console = Console(file=StringIO(), theme=THEME, width=56, color_system=None)
    return app


@pytest.mark.parametrize("ending", ["", "\n"])
def test_stream_chunks_keep_lines_and_literal_text(repl, ending):
    for chunk in ["第一", "行\n第", "二行 [red]" + ending]:
        repl._on_thinking(chunk)
    for chunk in ["def f():\n", "    return 1" + ending]:
        repl._on_text(chunk)
    repl._on_turn_complete(0, 0)

    output = repl.console.file.getvalue()
    assert output.count("思考 ┄") == output.count("回答 ─") == 1
    assert "│ 第一行\n│ 第二行 [red]\n回答 ─" in output
    assert "\ndef f():\n    return 1\n─" in output
    assert "in 0" in output and "out 0" in output


def test_tool_separates_sections_and_empty_chunks_do_not(repl):
    repl._on_thinking("片段一")
    repl._on_text("")
    repl._on_tool_start("Read", {"path": "a.py"})
    repl._on_thinking("片段二")
    repl._on_text("结果")
    repl._on_thinking("")

    output = repl.console.file.getvalue()
    before, after = output.split("Read")
    assert before.count("思考 ┄") == after.count("思考 ┄") == 1
    assert "│ 片段一\n" in before and "│ 片段二\n回答 ─" in after
    assert output.count("回答 ─") == 1 and output.endswith("\n结果")


async def test_sections_reset_each_turn_and_stay_out_of_history(repl, settings):
    repl._print_welcome = lambda: None
    repl._check_api_key = lambda: None
    repl._run_config_wizard = AsyncMock()
    repl._get_input = AsyncMock(side_effect=["first", "next", None])
    await repl.run()

    output = repl.console.file.getvalue()
    assert output.count("思考 ┄") == output.count("│ 示例片段") == 1
    assert output.count("回答 ─") == output.count("示例回答") == 2
    saved = repl.session_store.latest(settings.working_dir).state
    assert "示例回答" in str(saved.messages)
    assert "示例片段" not in str(saved.messages) and "回答 ─" not in str(saved.messages)


async def test_single_prompt_keeps_plain_output(settings, model, capsys):
    await run_single_prompt(settings, "first")
    assert capsys.readouterr().out.strip() == "示例回答"
