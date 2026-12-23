"""用模拟模型和临时 SQLite 检查轨迹，不访问真实服务。"""

import asyncio
import json
import sqlite3
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
from rich.console import Console

from codetrail.context.compaction import estimate_context
from codetrail.core.agent import make_user_message
from codetrail.llm.api_client import StreamEvent, ToolUseBlock
from codetrail.llm.prompts import tools_to_api_schema
from codetrail.memory.store import Memory
from codetrail.session.tracing import TraceStore, span
from codetrail.terminal.ui import REPL, THEME, run_single_prompt
from tests.conftest import (
    MockAPIClient,
    make_mixed_response,
    make_text_response,
    make_tool_use_response,
)


@pytest.fixture
def repl(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **k: "system")
    with patch("codetrail.terminal.ui.PromptSession"):
        app = REPL(settings)
    app.console = Console(file=StringIO(), theme=THEME, width=140, color_system=None)
    app._print_welcome = app._check_api_key = lambda: None
    app._run_config_wizard = AsyncMock()
    return app


def latest(app):
    return json.loads(app.trace_store.recent()[0]["payload"])


def test_config_displays_and_updates_verifier_limits(repl, monkeypatch, tmp_path):
    """在临时项目修改验证器预算，检查当前会话立即生效且配置表能看到两项上限。"""
    monkeypatch.setattr("codetrail.config.files.GLOBAL_CONFIG_PATH", tmp_path / "global.json")
    repl._handle_command("/config set verifier_max_tokens 2048")
    repl._handle_command("/config set verifier_retry_max_tokens 4096")
    repl.console.file.seek(0)
    repl.console.file.truncate()
    repl._handle_command("/config")
    output = repl.console.file.getvalue()
    assert "verifier_max_tokens" in output and "verifier_retry_max_tokens" in output
    assert repl.settings.verifier_max_tokens == 2048
    assert repl.settings.verifier_retry_max_tokens == 4096
    assert repl.settings.max_tokens == 1024


async def test_chat_trace_counts_calls_once_and_does_not_save_content(repl, settings):
    settings.memory_top_k = 1
    for key in ("one", "two"):
        repl.memory_store.save(Memory(key, "PRIVATE memory", pinned=True))
    (settings.working_dir / "example.txt").write_text("PRIVATE output")
    repl.agent.client = MockAPIClient([
        make_text_response("previous"),
        make_tool_use_response("Read", "read-1", {"path": "example.txt"}),
        make_text_response("PRIVATE reply"),
    ])
    repl._get_input = AsyncMock(side_effect=["first", "PRIVATE question", "/trace", None])
    await repl.run()
    rows = repl.trace_store.recent(limit=10)
    assert len(rows) == 2 and rows[0]["session_id"] == repl.session_id
    assert "PRIVATE" not in rows[0]["payload"] and "example.txt" not in rows[0]["payload"]
    root = latest(repl)
    assert root["status"] == "end_turn"
    prepare, memory, first, tool, last = root["children"]
    assert prepare["data"]["tools"] == len(repl.agent.main_tools)
    assert memory["data"] == {"matched": 2, "selected": 1}
    assert first["data"]["stop"] == "tool_use" and last["data"]["stop"] == "end_turn"
    assert first["data"]["max_tokens"] == last["data"]["max_tokens"] == settings.max_tokens
    assert first["data"]["tools"] == ["Read"] and last["data"]["has_text"]
    assert tool["data"] == {"name": "Read", "call_id": "read-1"}
    assert 0 <= first["start_ms"] <= tool["start_ms"] <= last["start_ms"] <= root["duration_ms"]
    output = repl.console.file.getvalue().split("Trace #")[-1]
    assert "2 model calls · in 30 / out 13" in output
    assert f"输出上限 {settings.max_tokens}" in output
    assert "model/main" not in output and "PRIVATE" not in output
    events = [
        "模型请求 #1", "模型回复 #1", "请求调用 Read", "工具执行",
        "模型请求 #2", "模型回复 #2", "最终答复",
    ]
    positions = [output.index(event) for event in events]
    assert positions == sorted(positions)
    assert repl.agent.client.usage.input_tokens == 40
    assert TraceStore(repl.trace_store.path, settings.working_dir / "other").recent(1) == []


def test_older_trace_without_reply_metadata(repl):
    with repl.trace_store.capture("chat", "test"):
        with span("model", role="main", stop="tool_use"):
            pass
        with span("model", role="main", stop="end_turn"):
            pass
    repl._handle_command("/trace")
    output = repl.console.file.getvalue()
    assert "模型回复 #1" in output and "请求调用工具" in output
    assert "模型回复 #2" in output and "最终答复" in output


async def test_mixed_and_truncated_replies(repl):
    clipped = make_text_response("PRIVATE partial")
    clipped.stop_reason = "max_tokens"
    repl.agent.client = MockAPIClient([
        make_mixed_response("PRIVATE plan", "ListDir", "list", {"path": "."}), clipped,
    ])
    repl._get_input = AsyncMock(side_effect=["test", "/trace", None])
    await repl.run()
    output = repl.console.file.getvalue().split("Trace #")[-1]
    assert "附带说明并请求调用 ListDir" in output
    assert "达到输出上限" in output and "最终答复" not in output
    assert "PRIVATE" not in repl.trace_store.recent()[0]["payload"]


async def test_parallel_tools_denials_unknown_and_error(repl, settings):
    settings.auto_approve = False
    repl.callbacks.ask_permission = AsyncMock(return_value=False)
    repl.session.prompt.return_value = "n"
    batch = make_tool_use_response("Edit", "edit", {})
    batch.content_blocks += [
        ToolUseBlock("read", "Read", {"path": "missing.txt"}),
        ToolUseBlock("list", "ListDir", {"path": "."}),
        ToolUseBlock("unknown", "Missing", {}),
        ToolUseBlock("save", "SaveMemory", {"key": "test", "content": "PRIVATE"}),
    ]
    repl.agent.client = MockAPIClient([batch, make_text_response("done")])
    repl._get_input = AsyncMock(side_effect=["test", None])
    await repl.run()
    tools = [s for s in latest(repl)["children"] if s["kind"] == "tool"]
    assert [(t["data"]["call_id"], t["status"]) for t in tools] == [
        ("read", "error"), ("list", "ok"), ("edit", "denied"),
        ("unknown", "unknown"), ("save", "denied"),
    ]
    assert tools[2]["children"][0]["status"] == tools[4]["children"][0]["status"] == "denied"
    assert [r["tool_use_id"] for r in repl.agent.messages[-2]["content"]] == [
        "edit", "read", "list", "unknown", "save",
    ]
    repl._handle_command("/trace")
    output = repl.console.file.getvalue()
    assert "请求调用 Edit、Read、ListDir、Missing、SaveMemory" in output
    skipped = [line.split()[-1] for line in output.splitlines() if "工具未执行" in line]
    assert skipped == ["Edit", "Missing", "SaveMemory"]


async def test_subagent_steps_belong_to_task(repl):
    model = MockAPIClient([
        make_tool_use_response("Task", "parent", {"prompt": "PRIVATE", "agent_type": "explore"}),
        make_tool_use_response("ListDir", "child", {"path": "."}),
        make_text_response("subtask done"), make_text_response("done"),
    ])
    repl.agent.client = model
    repl.agent._wire_sub_agent_tool()
    repl._get_input = AsyncMock(side_effect=["delegate", "/trace", None])
    await repl.run()
    task, = [s for s in latest(repl)["children"] if s["kind"] == "tool"]
    child, = task["children"]
    assert child["kind"] == "subagent" and child["data"]["turns"] == 2
    assert [s["kind"] for s in child["children"]] == ["model", "tool", "model"]
    output = repl.console.file.getvalue()
    assert "4 model calls · in 60 / out 26" in output
    assert "子 Agent" in output and "子任务答复" in output
    assert "主 Agent" in output and "最终答复" in output


@pytest.mark.parametrize("manual", [False, True])
async def test_summary_and_budget(repl, settings, manual):
    settings.compact_recent_tokens = 600
    settings.summary_max_tokens = 128
    repl.agent.messages = [
        item for _ in range(4)
        for item in (make_user_message("x" * 1200), {"role": "assistant", "content": "ok"})
    ]
    tools = tools_to_api_schema(repl.agent.main_tools)
    settings.context_budget = estimate_context(repl.agent.messages, "system", tools, 1024)
    repl.agent.client = MockAPIClient([make_text_response("brief"), make_text_response("ok")])
    repl._get_input = AsyncMock(side_effect=["/compact" if manual else "continue", None])
    await repl.run()
    root = latest(repl)
    assert root["kind"] == ("compact" if manual else "chat")
    summary, = [s for s in root["children"] if s["kind"] == "summary"]
    assert summary["data"]["mode"] == ("manual" if manual else "auto")
    assert summary["data"]["before"] > summary["data"]["after"]
    assert 0 < summary["data"]["kept_tokens"] <= settings.compact_recent_tokens
    assert summary["data"]["kept_messages"] == (2 if manual else 3)
    assert summary["children"][0]["data"]["role"] == "summary"
    repl._handle_command("/trace")
    output = repl.console.file.getvalue()
    assert "上下文摘要" in output and "返回摘要" in output


async def test_error_and_cancellation_are_recorded_without_overwriting_snapshot(repl):
    repl.agent.client = MockAPIClient([make_text_response("first")])
    repl._get_input = AsyncMock(side_effect=["first", "second", None])
    await repl.run()
    root = latest(repl)
    assert root["status"] == "error" and root["data"]["error"] == "IndexError"
    assert root["children"][-1]["status"] == "error"
    repl._handle_command("/trace")
    output = repl.console.file.getvalue().split("Trace #")[-1]
    assert "模型请求 #1" in output and "IndexError" in output and "模型回复" not in output
    saved = repl.session_store.latest(repl.settings.working_dir)
    assert len(saved.state.messages) == 2

    async def cancelled(**kwargs):
        yield StreamEvent("text", "partial")
        raise asyncio.CancelledError

    repl.agent.client.stream_message = cancelled
    with pytest.raises(asyncio.CancelledError), repl.trace_store.capture("chat", "test"):
        await repl.agent.run("cancel")
    assert latest(repl)["status"] == latest(repl)["children"][-1]["status"] == "cancelled"


async def test_single_prompt_and_local_lookup(repl, settings, monkeypatch, capsys):
    client = MockAPIClient([make_text_response("ok")])
    monkeypatch.setattr("codetrail.core.agent.APIClient", lambda settings: client)
    await run_single_prompt(settings, "work")
    row, = repl.trace_store.recent()
    assert not row["session_id"] and not repl.session_store.path.exists()
    settings.api_key = ""
    settings.mcp_servers = {"bad": {}}
    for cmd in ("/trace list", "/trace 1", "/trace 999", "/trace bad"):
        await run_single_prompt(settings, cmd)
    output = capsys.readouterr().out
    assert "Trace #1" in output and "prompt" in output
    assert "No matching trace" in output and "Usage: /trace" in output
    assert client.call_count == 1 and len(repl.trace_store.recent(limit=10)) == 1


async def test_trace_storage_failure_does_not_change_task(repl, monkeypatch, caplog):
    failed = Mock(side_effect=sqlite3.OperationalError("locked"))
    monkeypatch.setattr(repl.trace_store, "_save", failed)
    repl.agent.client = MockAPIClient([make_text_response("done")])
    repl._get_input = AsyncMock(side_effect=["first", None])
    await repl.run()
    assert "Trace not saved" in caplog.text
    saved = repl.session_store.latest(repl.settings.working_dir)
    assert saved.state.messages == repl.agent.messages


async def test_preview_and_turn_limit(repl, settings):
    settings.max_turns = 2
    tools = tools_to_api_schema(repl.agent.main_tools)
    settings.context_budget = estimate_context([], "system", tools, settings.max_tokens) + 800
    (settings.working_dir / "large.txt").write_text("large line\n" * 1200)
    repl.agent.client = MockAPIClient([
        make_tool_use_response("Read", "a", {"path": "large.txt"}),
        make_tool_use_response("ListDir", "b", {"path": "."}),
    ])
    repl._get_input = AsyncMock(side_effect=["read", None])
    await repl.run()
    root = latest(repl)
    assert root["status"] == "max_turns"
    preview, = [s["data"] for s in root["children"] if s["kind"] == "preview"]
    assert preview["before"] > settings.context_budget >= preview["after"]
    assert "large line" not in repl.trace_store.recent()[0]["payload"]
    assert repl.agent.client.call_count == 2
