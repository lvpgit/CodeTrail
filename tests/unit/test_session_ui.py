"""会话命令、自动恢复和保存时机测试，全部使用临时数据库和模拟模型。"""

import json
import sqlite3
from io import StringIO
from unittest.mock import AsyncMock, patch

import anthropic
import pytest
from rich.console import Console

from codetrail.session.state import SessionState
from codetrail.session.store import SessionStoreError
from codetrail.terminal.ui import REPL, THEME
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response
from tests.unit.test_session_store import state_for


@pytest.fixture
def make_repl(settings, tmp_path):
    def create():
        with (
            patch("codetrail.terminal.ui.Path.home", return_value=tmp_path),
            patch("codetrail.terminal.ui.PromptSession"),
        ):
            repl = REPL(settings)
        repl.console = Console(file=StringIO(), theme=THEME, width=180, color_system=None)
        repl._print_welcome = lambda: None
        repl._check_api_key = lambda: None
        repl._run_config_wizard = AsyncMock()
        repl._on_text = lambda text: None
        repl.agent.callbacks.on_text = None
        return repl
    return create


async def test_plan_progress_trace_resume_and_clear(make_repl, settings):
    settings.auto_approve = False
    todo = {"content": "检查 [red] 逻辑", "status": "in_progress"}
    todo_input = {"todos": [todo, {"content": "运行测试", "status": "pending"}]}
    repl = make_repl()
    permission = AsyncMock(return_value=False)
    repl.callbacks.ask_permission = permission
    repl.agent.client = MockAPIClient([
        make_tool_use_response("TodoWrite", "first", todo_input),
        make_tool_use_response("Edit", "edit", {"path": "sample.txt"}),
        make_text_response("Edit denied"),
    ])
    repl._get_input = AsyncMock(side_effect=["fix", "/plan", "/trace", None])
    await repl.run()
    permission.assert_awaited_once()
    assert permission.await_args.args[0] == "Edit"
    output = repl.console.file.getvalue()
    assert output.count("任务计划 · 已完成 0/2") == 2
    assert "→  检查 [red] 逻辑" in output and "○  运行测试" in output
    assert "计划更新" in output and "进行中 1" in output
    row, = repl.trace_store.recent(limit=10)
    assert todo["content"] not in row["payload"] and "运行测试" not in row["payload"]
    step = next(s for s in json.loads(row["payload"])["children"] if s["kind"] == "tool")
    assert step["data"] == {
        "name": "TodoWrite", "call_id": "first", "total": 2,
        "completed": 0, "in_progress": 1, "pending": 1,
    }

    restarted = make_repl()
    restarted.agent.client = MockAPIClient([])
    restarted._initialize_session()
    assert "任务计划 · 已完成 0/2" in restarted.console.file.getvalue()
    assert restarted.agent.plan.todos == todo_input["todos"]
    restarted._handle_command("/new")
    assert not restarted.agent.plan.todos
    restarted._handle_command(f"/resume {repl.session_id}")
    assert restarted.agent.plan.todos == todo_input["todos"]
    restarted._handle_command("/plan clear")
    saved = restarted.session_store.load(repl.session_id, settings.working_dir).state
    assert not restarted.agent.plan.todos and not saved.todos
    assert saved.messages == repl.agent.messages and restarted.agent.client.call_count == 0


async def test_interrupted_plan_keeps_last_saved_version(make_repl, settings):
    first = {"todos": [{"content": "保留这条计划", "status": "in_progress"}]}
    second = {"todos": [{"content": "未保存的新计划", "status": "pending"}]}
    repl = make_repl()
    repl.agent.client = MockAPIClient([
        make_tool_use_response("TodoWrite", "original", first),
        make_text_response("paused"),
        make_tool_use_response("TodoWrite", "modified", second),
        # 下一次请求没有预设响应。模拟模型中断。
    ])
    repl._get_input = AsyncMock(side_effect=["first", "next", "/plan clear", None])
    await repl.run()
    assert repl._session_incomplete and repl.agent.plan.todos == second["todos"]
    restored = make_repl()
    restored.agent.client = MockAPIClient([make_text_response("continued")])
    restored._get_input = AsyncMock(side_effect=["继续", "/clear", None])
    await restored.run()
    assert "保留这条计划" in restored.agent.client.last_system
    assert "未保存的新计划" not in restored.agent.client.last_system
    assert not restored.agent.plan.todos
    assert not restored.session_store.latest(settings.working_dir).state.todos


def test_default_restore_chooses_latest_successful_save_in_directory(make_repl, settings):
    first = make_repl()
    store = first.session_store
    store.save("old", state_for("old"), settings.working_dir, settings.model)
    newest = store.save("latest", state_for("latest"), settings.working_dir, settings.model)
    store.save("other", state_for(), settings.working_dir / "other", settings.model)
    restarted = make_repl()
    restarted.agent.client = MockAPIClient([])
    restarted._initialize_session()
    assert restarted.session_id == "latest"
    assert restarted.agent.export_state() == newest.state
    assert restarted.agent.client.call_count == 0
    assert "latest" in restarted.console.file.getvalue()
    assert newest.updated_at in restarted.console.file.getvalue()
    assert "Conversation history" in restarted.console.file.getvalue()
    assert "You" in restarted.console.file.getvalue()
    assert "reply" in restarted.console.file.getvalue()


async def test_autosave_restart_and_continue_include_previous_history(make_repl):
    first = make_repl()
    first.agent.client = MockAPIClient([make_text_response("first answer")])
    first._get_input = AsyncMock(side_effect=["first question", None])
    await first.run()
    first_state = first.agent.export_state()
    restarted = make_repl()
    client = MockAPIClient([make_text_response("second answer")])
    restarted.agent.client = client
    restarted._get_input = AsyncMock(side_effect=["continue", None])
    await restarted.run()
    assert restarted.session_id == first.session_id
    assert client.last_messages == [*first_state.messages, {"role": "user", "content": "continue"}]
    assert restarted.agent.turn_count == first_state.turn_count + 1
    assert client.usage.input_tokens == first_state.usage["input_tokens"] + 10


def test_new_preserves_previous_session_and_becomes_default(make_repl, settings):
    repl = make_repl()
    repl.agent.restore_state(state_for())
    assert repl._save_session()
    previous = repl.session_id
    repl._handle_command("/new")
    assert repl.session_id != previous
    assert repl.agent.export_state() == SessionState()
    assert repl.session_store.load(previous, settings.working_dir).state == state_for()
    restarted = make_repl()
    restarted._initialize_session()
    assert restarted.session_id == repl.session_id


def test_explicit_resume_becomes_next_default_without_model_call(make_repl, settings):
    repl = make_repl()
    repl.session_store.save("chosen", state_for("chosen"), settings.working_dir, "older-model")
    repl.session_store.save("latest", state_for("latest"), settings.working_dir, settings.model)
    repl._initialize_session()
    repl.agent.client = MockAPIClient([])
    repl._handle_command("/resume chosen")
    assert repl.session_id == "chosen"
    assert repl.agent.client.call_count == 0
    assert settings.model == "test-model"
    assert "older-model" in repl.console.file.getvalue()
    assert "End of history" in repl.console.file.getvalue()
    assert repl.session_store.latest(settings.working_dir).id == "chosen"


def test_clear_is_persisted_and_resets_usage(make_repl, settings):
    repl = make_repl()
    repl.agent.restore_state(state_for())
    assert repl._save_session()
    session_id = repl.session_id
    repl._handle_command("/clear")
    assert repl.session_id == session_id
    assert repl.agent.export_state() == SessionState()
    assert repl.session_store.load(session_id, settings.working_dir).state == SessionState()


async def test_compact_is_persisted_without_resurrecting_removed_messages(make_repl, settings):
    settings.compact_recent_tokens = 0  # 固定按 12 条保留，重启后仍应得到同一份原文。
    repl = make_repl()
    state = state_for("old task " * 200)
    state.messages *= 8
    repl.agent.restore_state(state)
    assert repl._save_session()
    repl.agent.client = MockAPIClient([make_text_response("Earlier tasks completed.")])
    await repl._dispatch_command("/compact")
    assert len(repl.agent.messages) == 12
    restarted = make_repl()
    restarted._initialize_session()
    assert restarted.agent.messages == state.messages[-12:]
    assert restarted.agent.context_summary == "Earlier tasks completed."
    assert "Earlier context summary" in restarted.console.file.getvalue()
    restarted.agent.client = MockAPIClient([make_text_response("continued")])
    await restarted.agent.run("continue")
    assert "Earlier tasks completed." in restarted.agent.client.last_system


@pytest.mark.parametrize("command", ["/new", "/resume target", "/clear"])
def test_write_failure_blocks_switch_or_clear_and_preserves_current_state(
    make_repl, settings, monkeypatch, command,
):
    repl = make_repl()
    repl.session_store.save("target", state_for("target"), settings.working_dir, settings.model)
    repl.agent.restore_state(state_for("current"))
    repl._session_dirty = True
    original_id = repl.session_id
    original = repl.agent.export_state()
    monkeypatch.setattr(repl.session_store, "save", lambda *args: (_ for _ in ()).throw(
        SessionStoreError("disk full")
    ))
    repl._handle_command(command)
    assert repl.session_id == original_id
    assert repl.agent.export_state() == original
    assert "disk full" in repl.console.file.getvalue()


@pytest.mark.parametrize("failure", ["wrong-directory", "missing", "corrupt", "version"])
def test_resume_failure_preserves_current_state(make_repl, settings, failure):
    repl = make_repl()
    directory = (
        settings.working_dir / "other" if failure == "wrong-directory" else settings.working_dir
    )
    repl.session_store.save("target", state_for(), directory, settings.model)
    if failure in ("corrupt", "version"):
        with sqlite3.connect(repl.session_store.path) as db:
            if failure == "corrupt":
                db.execute("UPDATE sessions SET state_json = '{}' WHERE id = 'target'")
            else:
                db.execute("UPDATE sessions SET schema_version = 99 WHERE id = 'target'")
    repl.agent.restore_state(state_for("current"))
    original_id = repl.session_id
    repl._handle_command("/resume " + ("missing" if failure == "missing" else "target"))
    assert repl.session_id == original_id
    assert repl.agent.export_state() == state_for("current")


async def test_interrupted_tool_turn_does_not_overwrite_last_snapshot(make_repl, settings):
    repl = make_repl()
    saved = repl.session_store.save("existing", state_for(), settings.working_dir, settings.model)
    repl.agent.client = MockAPIClient([
        make_tool_use_response("Read", "tool-a", {"path": "unused"})
    ])
    repl.agent._execute_tools = AsyncMock(side_effect=RuntimeError("interrupted tool"))
    repl._get_input = AsyncMock(side_effect=["run tool", None])
    await repl.run()
    assert repl._session_incomplete
    assert repl.session_store.load("existing", settings.working_dir) == saved
    warning = " ".join(repl.console.file.getvalue().split())
    assert "/exit and restart" in warning
    assert "/clear also erases" in warning


def test_corrupt_latest_is_reported_without_silent_fallback(make_repl, settings):
    repl = make_repl()
    repl.session_store.save("older", state_for(), settings.working_dir, settings.model)
    repl.session_store.save("broken", state_for(), settings.working_dir, settings.model)
    with sqlite3.connect(repl.session_store.path) as db:
        db.execute("UPDATE sessions SET state_json = '{}' WHERE id = 'broken'")
    repl._initialize_session()
    assert repl.agent.messages == []
    assert repl.session_id not in ("older", "broken")
    assert "Could not restore" in repl.console.file.getvalue()


def test_sessions_list_is_scoped_and_current_is_marked(make_repl, settings):
    repl = make_repl()
    repl.agent.restore_state(state_for("visible"))
    assert repl._save_session()
    repl.session_store.save("foreign", state_for("hidden"), settings.working_dir / "elsewhere", "m")
    repl._handle_command("/sessions")
    display = repl.console.file.getvalue()
    assert repl.session_id in display
    assert "visible" in display
    assert "hidden" not in display
    assert "*" in display


async def test_restored_tool_history_is_context_and_is_not_replayed(make_repl, settings):
    repl = make_repl()
    state = state_for()
    state.messages[1:1] = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "Edit", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": "edited"}]},
    ]
    repl.session_store.save("tools", state, settings.working_dir, settings.model)
    client = MockAPIClient([make_text_response("continuing")])
    repl.agent.client = client
    repl.agent._execute_tools = AsyncMock(side_effect=AssertionError("Must not replay tools"))
    repl._get_input = AsyncMock(side_effect=["next question", None])
    await repl.run()
    assert client.last_messages[:-1] == state.messages
    repl.agent._execute_tools.assert_not_called()


async def test_single_prompt_does_not_use_session_storage(settings, monkeypatch):
    from codetrail.terminal.ui import run_single_prompt

    monkeypatch.setattr("codetrail.terminal.ui.Path.home", lambda: settings.working_dir)

    with (
        patch("codetrail.terminal.ui.Agent.run", return_value="single response"),
        patch("codetrail.llm.api_client.APIClient.close") as close,
        patch("codetrail.terminal.ui.SessionStore", side_effect=AssertionError("Unexpected storage")),
    ):
        assert await run_single_prompt(settings, "one question") == "single response"
        close.assert_awaited_once()


async def test_restored_history_reaches_real_sdk_http_payload(make_repl, settings):
    """运行真实 APIClient 和 SDK 序列化，以离线 HTTP transport 截获请求。"""
    # 使用当前 SDK 自身采用的 HTTP 库，兼容旧版 httpx 与新版 httpx2。
    from anthropic import _base_client

    httpx = getattr(_base_client, "httpx2", None) or _base_client.httpx
    repl = make_repl()
    state = state_for("Please inspect greeting.txt")
    state.context_summary = "Previous task: keep public function names unchanged."
    state.user_quotes = ["保留原函数名"]
    state.messages[1]["content"][0]["text"] = "The file contains a greeting."
    repl.session_store.save("saved", state, settings.working_dir, settings.model)
    captured = []
    events = [
        {"type": "message_start", "message": {
            "id": "msg_offline", "type": "message", "role": "assistant",
            "model": "test-model", "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 0},
        }},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "offline test response"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    ]
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    # 使用虚拟凭据和纯内存 transport，任何请求都不会访问网络。
    await repl.agent.client._client.close()
    async with anthropic.AsyncAnthropic(
        api_key="offline-test-key", base_url="https://offline.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    ) as sdk:
        repl.agent.client._client = sdk

        async def inputs():
            yield "What did I ask before?"
            # 让历史超过近期原文预算，确认退出前同一客户端还会发出摘要请求。
            repl.agent.messages = state_for("older context " * 650).messages * 8
            assert await repl.agent.summarize_history()
            yield None

        repl._get_input = inputs().__anext__
        await repl.run()
        assert sdk.is_closed()

    assert len(captured) == 2
    assert "保留原函数名" in captured[0]["messages"][0]["content"]
    assert "保留原函数名" not in captured[0]["system"]
    assert "保留原函数名" not in str(captured[1])
    assert captured[0]["messages"][1:] == [
        *state.messages, {"role": "user", "content": "What did I ask before?"},
    ]
    assert "## Conversation history" in captured[0]["system"]
    assert state.context_summary in captured[0]["system"]
    assert "tools" not in captured[1]
    assert captured[1]["max_tokens"] == settings.summary_max_tokens
    assert captured[0]["max_tokens"] == settings.max_tokens
    assert captured[1]["model"] == captured[0]["model"]
    assert repl.agent.turn_count == state.turn_count + 1
    assert repl.agent.client.usage.input_tokens == state.usage["input_tokens"] + 20
    assert repl.agent.client.usage.cache_read_tokens == state.usage["cache_read_tokens"]
    assert "Error:" not in repl.console.file.getvalue()


@pytest.mark.parametrize("summary,notice", [
    ("", "Context unchanged"), ("新摘要" * 2000, "Summary skipped"),
])
async def test_unused_manual_summary_preserves_database_and_context(
    make_repl, settings, summary, notice,
):
    """摘要无效或没省空间时，终端说明原因，不覆盖已保存的会话。"""
    settings.compact_recent_tokens = 0
    repl = make_repl()
    state = state_for("old task " * 200)
    state.messages *= 8
    state.context_summary = "previous notes"
    repl.agent.restore_state(state)
    assert repl._save_session()
    repl.agent.client = MockAPIClient([make_text_response(summary)])
    await repl._dispatch_command("/compact")
    assert repl.agent.messages == state.messages
    assert repl.agent.context_summary == state.context_summary
    assert repl.session_store.load(repl.session_id, settings.working_dir).state == state
    output = repl.console.file.getvalue()
    assert notice in output and "No older complete interactions" not in output


def test_summary_config_can_be_changed_live(make_repl, monkeypatch, tmp_path):
    """确认终端调整预算后，下一轮直接使用新值。"""
    monkeypatch.setattr("codetrail.config.files.GLOBAL_CONFIG_PATH", tmp_path / "global.json")
    repl = make_repl()
    repl._handle_command("/config set auto_compact false")
    repl._handle_command("/config set deduplicate_reads false")
    repl._handle_command("/config set prune_search_results false")
    repl._handle_command("/config set prune_tool_results false")
    repl._handle_command("/config set tool_prune_protect_tokens 4000")
    repl._handle_command("/config set tool_prune_min_tokens 900")
    repl._handle_command("/config set context_budget 16000")
    repl._handle_command("/config set summary_max_tokens 512")
    repl._handle_command("/config set compact_keep_recent 18")
    repl._handle_command("/config set compact_recent_tokens 2400")
    repl._handle_command("/config set compact_user_tokens 0")
    assert repl.settings.auto_compact is False
    assert repl.settings.deduplicate_reads is False
    assert repl.settings.prune_search_results is False
    assert repl.settings.prune_tool_results is False
    assert repl.settings.tool_prune_protect_tokens == 4000
    assert repl.settings.tool_prune_min_tokens == 900
    assert repl.settings.context_budget == 16000
    assert repl.settings.summary_max_tokens == 512
    assert repl.settings.compact_keep_recent == 18
    assert repl.settings.compact_recent_tokens == 2400
    assert repl.settings.compact_user_tokens == 0
    repl._handle_command("/config")
    assert "context_budget" in repl.console.file.getvalue()
    assert "compact_keep_recent" in repl.console.file.getvalue()
    assert "compact_recent_tokens" in repl.console.file.getvalue()


def test_history_preview_is_bounded_and_full_view_is_read_only(make_repl):
    """默认只显示保留的原话条数，查看完整历史时也不执行历史里的工具。"""
    repl = make_repl()
    repl.agent.client = MockAPIClient([])
    repl.agent._execute_tools = AsyncMock(side_effect=AssertionError("Must not execute history"))
    state = SessionState()
    for index in range(5):
        state.messages.extend(state_for(f"question-{index}").messages)
    state.user_quotes = ["[blue]earlier rule[/]"]
    state.messages[-1]["content"][0]["text"] = "x" * 4100 + "ANSWER_TAIL"
    state.messages[-1:-1] = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call-1", "name": "Read", "input": {"path": "a.py"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call-1",
             "content": "[red]literal[/]" + "x" * 510 + "RESULT_TAIL", "is_error": True}]},
    ]
    repl.agent.restore_state(state)
    assert not repl.session_store.path.exists()

    assert repl._handle_command("/history") is False
    preview = repl.console.file.getvalue()
    assert "question-0" not in preview
    assert "earlier rule" not in preview and "Earlier user messages retained: 1" in preview
    assert "question-1" not in preview
    for index in (2, 3, 4):
        assert f"question-{index}" in preview
    assert "Recorded tool call: Read (call-1)" in preview
    assert "Recorded tool result: call-1 (error)" in preview
    assert "[red]literal[/]" in preview
    assert "ANSWER_TAIL" not in preview
    assert "RESULT_TAIL" not in preview
    assert "/history all" in preview

    repl.console.file.seek(0)
    repl.console.file.truncate()
    assert repl._handle_command("/history all") is False
    full = repl.console.file.getvalue()
    assert "question-0" in full
    assert "[blue]earlier rule[/]" in full
    assert "ANSWER_TAIL" in full
    assert "RESULT_TAIL" in full
    assert repl.agent.export_state() == state
    assert not repl.session_store.path.exists()
    assert repl.agent.client.call_count == 0
    repl.agent._execute_tools.assert_not_called()


def test_history_empty_and_invalid_arguments(make_repl):
    repl = make_repl()
    assert repl._handle_command("/history") is False
    assert "No conversation history yet" in repl.console.file.getvalue()
    assert repl._handle_command("/history unexpected") is False
    assert "Usage: /history [all]" in repl.console.file.getvalue()


async def test_repl_mcp_tools_are_available_then_closed(make_repl, monkeypatch):
    from codetrail.mcp.client import exposed_tool_name
    from tests.unit.test_mcp import FakeClient, config

    client = FakeClient()
    monkeypatch.setattr("codetrail.mcp.client.Client", lambda *a, **k: client)
    repl = make_repl()
    repl.settings.mcp_servers = {"demo": config()}
    name = exposed_tool_name("demo", "lookup")
    repl.agent.client = MockAPIClient([
        make_tool_use_response(name, "external-1", {}), make_text_response("done"),
    ])
    repl._get_input = AsyncMock(side_effect=["/mcp", "look it up", None])
    await repl.run()
    assert "demo [stdio]: connected" in repl.console.file.getvalue()
    assert client.calls == [("lookup", {})]
    assert client.closed
    assert repl.registry.get(name) is None
    saved = repl.session_store.load(repl.session_id, repl.settings.working_dir)
    assert saved.state.messages[2]["content"][0]["tool_use_id"] == "external-1"


async def test_single_prompt_connects_and_closes_mcp(settings, monkeypatch):
    from codetrail.mcp.client import exposed_tool_name
    from codetrail.terminal.ui import run_single_prompt
    from tests.unit.test_mcp import FakeClient, config

    monkeypatch.setattr("codetrail.terminal.ui.Path.home", lambda: settings.working_dir)
    client = FakeClient()
    monkeypatch.setattr("codetrail.mcp.client.Client", lambda *a, **k: client)
    settings.mcp_servers = {"demo": config()}
    model = MockAPIClient([
        make_tool_use_response(exposed_tool_name("demo", "lookup"), "external-1", {}),
        make_text_response("done"),
    ])
    monkeypatch.setattr("codetrail.core.agent.APIClient", lambda settings: model)
    assert await run_single_prompt(settings, "look it up") == "done"
    assert client.closed and client.calls == [("lookup", {})]


async def test_skill_commands_and_reload_do_not_start_a_conversation(make_repl, settings):
    repl = make_repl()
    client = MockAPIClient([])
    repl.agent.client = client
    assert "LoadSkill" not in repl.registry
    path = settings.working_dir / ".codetrail/skills/review/SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: review\ndescription: Inspect code\n---\nSteps", encoding="utf-8")
    repl._get_input = AsyncMock(side_effect=[
        "/skills", "/skills reload", "/skills", "/skill", "/skill missing", None,
    ])
    await repl.run()
    output = repl.console.file.getvalue()
    assert "No skills found" in output and "review [project]" in output
    assert "Usage: /skill" in output and "Unknown skill" in output
    assert "LoadSkill" in repl.registry and client.call_count == 0
    assert not repl.agent.messages and repl.session_store.latest(settings.working_dir) is None
    path.unlink()
    repl._handle_command("/skills reload")
    assert "LoadSkill" not in repl.registry


@pytest.mark.parametrize("mode", ["auto", "manual", "manual_with_task"])
async def test_skill_history_survives_restart_without_reloading_files(make_repl, settings, mode):
    path = settings.working_dir / ".codetrail/skills/review/SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "---\nname: review\ndescription: Inspect code\n---\nOriginal guide", encoding="utf-8",
    )
    repl = make_repl()
    responses = [make_text_response("Reviewed")]
    prompt = "/skill review"
    if mode == "auto":
        prompt = "Please review the changes"
        responses.insert(0, make_tool_use_response("LoadSkill", "skill-id", {"name": "review"}))
    elif mode == "manual_with_task":
        prompt += " inspect this specific file"
    client = MockAPIClient(responses)
    repl.agent.client = client
    repl._get_input = AsyncMock(side_effect=[prompt, None])
    await repl.run()
    assert client.call_count == (2 if mode == "auto" else 1)
    assert prompt in client.requests[0]["messages"][0]["content"]
    assert "Original guide" in str(client.last_messages)
    original = repl.agent.export_state()
    path.unlink()
    restarted = make_repl()
    restarted.agent.client = MockAPIClient([])
    restarted._initialize_session()
    assert restarted.agent.export_state() == original
    assert restarted.agent.client.call_count == 0 and "LoadSkill" not in restarted.registry
