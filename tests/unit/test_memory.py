"""项目记忆的离线验证。使用临时工作目录、模拟工具请求和本地 SQLite。"""

import json
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from rich.console import Console

from codetrail.config.files import CodeTrailConfig, set_config_value
from codetrail.config.settings import Settings
from codetrail.context.compaction import estimate_context
from codetrail.context.history import validate_history
from codetrail.core.agent import Agent, AgentCallbacks, make_user_message
from codetrail.core.sub_agent import SubAgent
from codetrail.llm.prompts import MEMORY_PREFIX, tools_to_api_schema
from codetrail.memory.requests import name_proposal, requests_memory_write
from codetrail.memory.retrieval import format_memories, retrieve
from codetrail.memory.store import Memory, MemoryStore, MemoryStoreError
from codetrail.session.store import SessionStore
from codetrail.terminal.ui import REPL, THEME, run_single_prompt
from codetrail.tools import ToolRegistry
from codetrail.tools.memory_tool import SaveMemoryTool, SearchMemoryTool
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr("codetrail.llm.prompts.collect_git_context", lambda *a, **k: "")


@pytest.fixture
def store(settings):
    return MemoryStore(Path.home() / ".codetrail" / "sessions.db", settings.working_dir)


def make_repl(settings):
    with patch("codetrail.terminal.ui.PromptSession"):
        repl = REPL(settings)
    repl.console = Console(file=StringIO(), theme=THEME, width=140, color_system=None)
    repl.agent.client = MockAPIClient([])
    return repl


def test_store_lifecycle_and_isolation(store, settings):
    assert store.list_all() == [] and not store.path.exists()
    other = MemoryStore(store.path, settings.working_dir / "other")
    sessions = SessionStore(store.path)
    assert sessions.list_sessions(settings.working_dir) == []
    assert store.list_all() == []
    a = store.save(Memory("Unit_Test", "use pytest", "project", ("测试", "PyTest", "pytest")))
    b = other.save(Memory("unit_test", "use unittest"))
    assert store.get("UNIT_test") == store.get(a.id) == a
    assert a.keywords == ("测试", "pytest")
    assert other.list_all() == [b]
    assert store.get(b.id) is None
    with pytest.raises(MemoryStoreError):
        store.delete(b)
    with pytest.raises(MemoryStoreError):
        store.save(replace(b, content="wrong workspace"))
    with pytest.raises(MemoryStoreError):
        store.save(Memory("unit_test", "duplicate"))
    changed = store.save(replace(a, content="new value"))
    assert changed.id == a.id and changed.created_at == a.created_at
    with pytest.raises(MemoryStoreError):
        store.save(replace(a, content="stale"))
    with pytest.raises(MemoryStoreError):
        store.delete(a)
    store.delete(changed)
    assert other.get(b.id) == b and store.list_all() == []


def test_ranking_pinned_and_explicit_search():
    pinned = Memory("comments", "use Chinese", pinned=True)
    rare = Memory("language", "use Go", keywords=("go",))
    single = Memory("one", "one term", keywords=("pytest",))
    double = Memory("framework", "two terms", keywords=("pytest", "测试"))
    rows = [rare, single, double, pinned]
    matches = retrieve(rows, "请用PyTest测试 google API", automatic=True)
    assert matches == [pinned, double, single]
    assert retrieve(rows, "Google", automatic=True) == [pinned]
    assert retrieve(rows, "TWO TERms") == [double]
    assert retrieve(rows, "go") == [rare]
    assert retrieve(rows, "unmatched") == []


def test_no_partial_records_and_budget_includes_json_escaping():
    rows = [
        Memory("large", "a" * 1800, pinned=True),
        Memory("small", '中文"\\' * 8), Memory("too_many", "small"),
    ]
    segment = format_memories(rows, limit=1, budget=230, prefix=MEMORY_PREFIX)
    assert json.loads(segment.removeprefix(MEMORY_PREFIX)) == [rows[1].reference()]
    assert estimate_context([], segment, [], 0) - estimate_context([], "", [], 0) <= 230
    assert format_memories(rows, limit=5, budget=2, prefix=MEMORY_PREFIX) == ""


@pytest.mark.parametrize("auto", [True, False])
async def test_model_proposal_requires_dedicated_approval_and_keeps_tool_pairs(
    store, settings, auto,
):
    settings.auto_approve = auto
    approve = AsyncMock(side_effect=[False, True, True])
    ordinary = AsyncMock(return_value=True)
    callbacks = AgentCallbacks(confirm_memory=approve, ask_permission=ordinary)
    agent = Agent(settings, ToolRegistry(), callbacks, memory_store=store)
    data = {"key": "testing", "content": "use pytest", "keywords": ["测试"], "pinned": True}
    agent.client = MockAPIClient([
        make_tool_use_response("SaveMemory", "a", data), make_text_response("denied"),
        make_tool_use_response("SaveMemory", "b", data), make_text_response("written"),
        make_tool_use_response("SaveMemory", "c", {"key": "testing", "content": "use unittest"}),
        make_text_response("updated"),
    ])
    await agent.run("remember test preference")
    assert store.list_all() == []
    assert agent.messages[2]["content"][0]["is_error"]
    assert agent.messages[2]["content"][0]["tool_use_id"] == "a"
    await agent.run("please remember it")
    original = store.get("testing")
    assert original.content == "use pytest"
    assert MEMORY_PREFIX not in agent.client.last_system
    await agent.run("change test preference")
    assert "use pytest" in agent.client.last_system
    assert store.list_all()[0] == replace(
        original, content="use unittest", updated_at=store.get("testing").updated_at,
    )
    assert approve.await_count == 3 and approve.await_args.args[0] == original
    ordinary.assert_not_awaited()
    validate_history(agent.messages)


@pytest.mark.parametrize("bad", [
    {"working_dir": "other"}, {"pinned": "false"}, {"content": ""}, {"keywords": "test"},
    {"key": 1}, {"key": "../x"}, {"keywords": [1]}, {"id": 42}, {"content": "a\nb"},
])
async def test_invalid_tool_input_cannot_change_storage(store, settings, bad):
    confirmation = AsyncMock(return_value=True)
    tool = SaveMemoryTool(store, confirmation)
    result = await tool.execute({"key": "demo", "content": "test", **bad}, settings.working_dir)
    assert result.is_error
    confirmation.assert_not_awaited()
    assert not store.path.exists()


async def test_recall_once_per_task_not_per_tool_round(store, settings, mock_registry):
    store.save(Memory("test_framework", "PYTEST_NOTE", keywords=("测试",)))
    store.save(Memory("database", "SQLITE_NOTE", keywords=("数据库",)))
    store.save(Memory("coding", "PINNED_NOTE", pinned=True))
    agent = Agent(settings, mock_registry, memory_store=store)
    agent.client = MockAPIClient([
        make_tool_use_response("Echo", "call", {"message": "数据库"}),
        make_text_response("ok"), make_text_response("next"),
    ])
    with patch.object(store, "list_all", wraps=store.list_all) as read:
        await agent.run("写单元测试")
        assert read.call_count == 1
        for req in agent.client.requests:
            assert "PYTEST_NOTE" in req["system"] and "PINNED_NOTE" in req["system"]
            assert "SQLITE_NOTE" not in req["system"]
        await agent.run("查数据库")
        assert read.call_count == 2
    assert "SQLITE_NOTE" in agent.client.last_system
    assert "PYTEST_NOTE" not in agent.client.last_system
    assert "_NOTE" not in json.dumps(agent.export_state().to_dict())


async def test_explicit_search_is_scoped_and_paired(store, settings):
    store.save(Memory("tests", "NEEDLE"))
    agent = Agent(settings, ToolRegistry(), memory_store=store)
    assert "SaveMemory" not in agent.registry
    agent.client = MockAPIClient([
        make_tool_use_response("SearchMemory", "q", {"query": "needle"}),
        make_text_response("ok"),
    ])
    await agent.run("lookup my preference")
    assert "NEEDLE" not in agent.client.last_system
    assert "NEEDLE" in agent.messages[2]["content"][0]["content"]
    validate_history(agent.messages)
    tool = SearchMemoryTool(store, settings)
    for args in [{"query": ""}, {"query": "test", "working_dir": "other"}]:
        assert (await tool.execute(args, settings.working_dir)).is_error
    assert (await tool.execute({"query": "tests"}, settings.working_dir / "other")).is_error


async def test_automatic_memory_never_crowds_out_current_input(store, settings):
    store.save(Memory("rules", "X" * 1000, pinned=True))
    agent = Agent(settings, ToolRegistry(), memory_store=store)
    agent.client = MockAPIClient([make_text_response("ok")])
    tools = tools_to_api_schema(agent.registry.all_tools)
    settings.context_budget = estimate_context(
        [make_user_message("now")], agent._system_prompt(), tools, settings.max_tokens,
    )
    assert await agent.run("now") == "ok"
    assert MEMORY_PREFIX not in agent.client.last_system


async def test_unavailable_store_warns_and_continues(store, settings):
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_bytes(b"not SQLite")
    warnings = []
    agent = Agent(
        settings, ToolRegistry(), AgentCallbacks(on_memory_warning=warnings.append),
        memory_store=store,
    )
    agent.client = MockAPIClient([make_text_response("ok")])
    assert await agent.run("test") == "ok"
    assert len(warnings) == 1 and MEMORY_PREFIX not in agent.client.last_system
    assert store.path.read_bytes() == b"not SQLite"


async def test_local_commands_and_restore_independent_of_sessions(settings):
    repl = make_repl(settings)
    repl.session.prompt.side_effect = ["y", "yes", "n", "y"]
    await repl._dispatch_command(
        "/memory add testing --tags=测试,pytest --category=project 使用 pytest",
    )
    item = repl.memory_store.get("testing")
    assert item.keywords == ("测试", "pytest") and item.category == "project"
    await repl._dispatch_command("/memory search 测试")
    await repl._dispatch_command(f"/memory update {item.id} --pin 使用 unittest [local]")
    await repl._dispatch_command("/memory")
    current = repl.memory_store.get(item.id)
    assert current.pinned and current.keywords == item.keywords
    assert "使用 unittest [local]" in repl.console.file.getvalue()
    await repl._dispatch_command("/new")
    await repl._dispatch_command("/clear")
    assert repl.agent.client.call_count == 0
    assert not repl.agent.messages
    restarted = make_repl(settings)
    restarted._initialize_session()
    restarted.agent.client = MockAPIClient([make_text_response("ok")])
    await restarted.agent.run("new task")
    assert current.content in restarted.agent.client.last_system
    assert restarted.agent.client.last_messages == [make_user_message("new task")]
    await repl._dispatch_command(f"/memory delete {item.id}")
    assert repl.memory_store.get(item.id) == current
    await repl._dispatch_command(f"/memory delete {item.id}")
    assert not restarted.memory_store.list_all()
    restarted.agent.client = MockAPIClient([make_text_response("ok")])
    await restarted.agent.run("next")
    assert current.content not in restarted.agent.client.last_system


@pytest.mark.parametrize("answer", ["", "a", "always", KeyboardInterrupt(), EOFError()])
async def test_memory_confirmation_defaults_to_no(settings, answer):
    repl = make_repl(settings)
    repl.session.prompt.side_effect = [answer]
    await repl._dispatch_command("/memory add key --pin value")
    assert not repl.memory_store.list_all()


async def test_one_shot_read_only_and_no_subagent_tools(store, settings, monkeypatch, capsys):
    store.save(Memory("general", "SAVED_NOTE", pinned=True))
    settings.api_key = ""
    assert await run_single_prompt(settings, "/memory search general") == ""
    assert "SAVED_NOTE" in capsys.readouterr().out
    with pytest.raises(MemoryStoreError, match="interactive"):
        await run_single_prompt(settings, "/memory delete 1")
    client = MockAPIClient([make_text_response("OK")])
    monkeypatch.setattr("codetrail.core.agent.APIClient", lambda settings: client)
    await run_single_prompt(settings, "task")
    names = {tool["name"] for tool in client.last_tools}
    assert "SAVED_NOTE" in client.last_system
    assert "SaveMemory" not in names and "SearchMemory" in names
    parent = Agent(
        settings, ToolRegistry(), AgentCallbacks(confirm_memory=AsyncMock()), memory_store=store,
    )
    sub = SubAgent(client, parent.registry, settings.working_dir,
                   allowed_tool_names=frozenset({"SearchMemory", "SaveMemory"}))
    assert not sub.registry.tool_names


def test_memory_settings_precedence_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("CODETRAIL_MEMORY_MAX_TOKENS", "450")
    monkeypatch.setenv("CODETRAIL_MEMORY_TOP_K", "3")
    global_path = tmp_path / "global.json"
    monkeypatch.setattr("codetrail.config.files.GLOBAL_CONFIG_PATH", global_path)
    CodeTrailConfig(memory_top_k=6).save(global_path)
    assert CodeTrailConfig.load(tmp_path).apply_to(Settings.from_env()).memory_top_k == 6
    set_config_value("memory_top_k", "2", working_dir=tmp_path)
    cfg = CodeTrailConfig.load(tmp_path).apply_to(Settings.from_env())
    assert (cfg.memory_top_k, cfg.memory_max_tokens) == (2, 450)
    for key in ("memory_max_tokens", "memory_top_k"):
        with pytest.raises(ValueError):
            set_config_value(key, "0", working_dir=tmp_path)
        with pytest.raises(ValueError):
            CodeTrailConfig.from_dict({key: True}).apply_to(Settings())


async def test_auto_summary_request_excludes_automatic_memories(store, settings):
    store.save(Memory("convention", "PERSISTENT_ONLY", pinned=True))
    agent = Agent(settings, ToolRegistry(), memory_store=store)
    settings.compact_keep_recent = 1
    settings.summary_max_tokens = 128
    agent.messages = [
        make_user_message("old" * 3000),
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    tools = tools_to_api_schema(agent.registry.all_tools)
    settings.context_budget = estimate_context(
        agent.messages, agent._system_prompt(), tools, settings.max_tokens,
    )
    agent.client = MockAPIClient([make_text_response("old task done"), make_text_response("ok")])
    await agent.run("new task")
    summary, main = agent.client.requests
    assert summary["tools"] is None and "PERSISTENT_ONLY" not in json.dumps(summary)
    assert "PERSISTENT_ONLY" in main["system"] and "old task done" in main["system"]
    assert main["messages"] == [make_user_message("new task")]
    assert store.get("convention").content == "PERSISTENT_ONLY"


async def test_manual_skill_body_is_not_a_memory_query(store, settings, monkeypatch):
    store.save(Memory("db", "DB_NOTE", keywords=("数据库",)))
    store.save(Memory("tests", "TEST_NOTE", keywords=("测试",)))
    path = settings.working_dir / ".codetrail/skills/review/SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "---\nname: review\ndescription: Review changes\n---\n检查数据库操作。",
        encoding="utf-8",
    )
    client = MockAPIClient([make_text_response("ok")])
    monkeypatch.setattr("codetrail.core.agent.APIClient", lambda settings: client)
    await run_single_prompt(settings, "/skill review 检查测试")
    assert "检查数据库操作" in client.last_messages[0]["content"]
    assert "TEST_NOTE" in client.last_system and "DB_NOTE" not in client.last_system


async def test_repl_approval_then_new_session_uses_memory_without_old_messages(settings):
    repl = make_repl(settings)
    repl._print_welcome = lambda: None
    repl._check_api_key = lambda: None
    repl._run_config_wizard = AsyncMock()
    repl._get_input = AsyncMock(side_effect=[
        "记住，以后用 pytest 编写测试", "/new", "写一个测试", None,
    ])
    repl.session.prompt.return_value = "y"
    data = {"key": "test_framework", "content": "use pytest", "keywords": ["测试"]}
    repl.agent.client = MockAPIClient([
        make_tool_use_response("SaveMemory", "save-test", data),
        make_text_response("saved"), make_text_response("ok"),
    ])
    await repl.run()
    assert "use pytest" in repl.agent.client.last_system
    assert repl.agent.client.last_messages == [make_user_message("写一个测试")]
    repl.session.prompt.assert_called_once()
    saved = repl.session_store.load(repl.session_id, settings.working_dir)
    assert "use pytest" not in json.dumps(saved.state.to_dict())
    assert repl.memory_store.get("test_framework").content == "use pytest"


async def test_name_text_only_receipt_runs_local_tool_and_survives_new_session(settings):
    """复现用户明确说出姓名，但模型只回复文字、没有发出工具调用的情况。"""
    repl = make_repl(settings)
    repl._print_welcome = lambda: None
    repl._check_api_key = lambda: None
    repl._run_config_wizard = AsyncMock()
    first_id = repl.session_id
    repl._get_input = AsyncMock(side_effect=[
        "请记住，我的名字是小明", "/new", "我叫什么名字？", None,
    ])
    output = []
    repl.agent.callbacks.on_text = output.append
    repl.session.prompt.return_value = "y"
    repl.agent.client = MockAPIClient([
        make_text_response("我已经记住了，你叫小红。"), make_text_response("小明"),
    ])
    await repl.run()

    assert repl.agent.client.call_count == 2
    repl.session.prompt.assert_called_once()
    assert "SaveMemory" in repl.console.file.getvalue()
    assert "小红" not in "".join(output)
    note = repl.memory_store.get("user_name")
    assert note.pinned and "小明" in note.content
    original = repl.session_store.load(first_id, settings.working_dir).state.messages
    assert validate_history(original) == [0]
    call = original[1]["content"][-1]
    assert call["name"] == "SaveMemory" and call["id"].startswith("local_")
    assert not original[2]["content"][0]["is_error"]
    assert "小红" not in str(original)
    assert note.content in repl.agent.client.last_system
    assert repl.agent.client.last_messages == [make_user_message("我叫什么名字？")]


@pytest.mark.parametrize("model_called_tool", [False, True])
async def test_name_denied_never_reprompts_or_reports_success(
    settings, store, model_called_tool,
):
    old = store.save(Memory("user_name", "原姓名", pinned=True))
    query = "我叫小明，请记住我的名字"
    confirm = AsyncMock(return_value=False)
    visible = []
    agent = Agent(
        settings, ToolRegistry(), AgentCallbacks(confirm_memory=confirm, on_text=visible.append),
        memory_store=store,
    )
    responses = [make_text_response("好的，我记住了。")]
    if model_called_tool:
        responses.insert(0, make_tool_use_response("SaveMemory", "save", name_proposal(query)))
    agent.client = MockAPIClient(responses)
    result = await agent.run(query)
    confirm.assert_awaited_once()
    assert confirm.await_args.args[0] == old
    assert store.list_all() == [old]
    assert "未写入" in result and visible == [result]
    assert "我记住了" not in str(agent.messages)
    assert agent.messages[-2]["content"][0]["is_error"]
    validate_history(agent.messages)


async def test_missing_tool_does_not_treat_past_success_as_this_turn(store, settings):
    confirm = AsyncMock(return_value=True)
    visible = []
    agent = Agent(
        settings, ToolRegistry(), AgentCallbacks(confirm_memory=confirm, on_text=visible.append),
        memory_store=store,
    )
    agent.client = MockAPIClient([
        make_text_response("已记住"), make_text_response("已永久保存"),
    ])
    await agent.run("请记住我的名字是小明")
    result = await agent.run("请记住，项目使用 pytest")
    assert "未写入" in result and "/memory add" in result
    assert visible[-1] == result and "已永久保存" not in str(agent.messages)
    assert len(store.list_all()) == 1
    confirm.assert_awaited_once()


async def test_name_save_failure_and_readonly_mode_do_not_report_success(store, settings):
    confirm = AsyncMock(return_value=True)
    agent = Agent(
        settings, ToolRegistry(), AgentCallbacks(confirm_memory=confirm), memory_store=store,
    )
    agent.client = MockAPIClient([make_text_response("我已经记住了")])
    with patch.object(store, "save", side_effect=MemoryStoreError("unavailable")):
        assert "未写入" in await agent.run("请记住，我的名字叫小王。")
    assert not store.path.exists()
    readonly = Agent(settings, ToolRegistry(), memory_store=store)
    readonly.client = MockAPIClient([make_text_response("已记住")])
    assert "只读" in await readonly.run("请记住，我的名字是小明")
    assert not store.path.exists()


async def test_model_name_call_is_not_duplicated_and_its_proposal_is_visible(store, settings):
    confirm = AsyncMock(return_value=True)
    agent = Agent(
        settings, ToolRegistry(), AgentCallbacks(confirm_memory=confirm), memory_store=store,
    )
    agent.client = MockAPIClient([
        make_tool_use_response("SaveMemory", "name-1", {"key": "user_name", "content": "小林"}),
        make_text_response("已保存。"),
    ])
    assert await agent.run("请记住，我的名字是小林") == "已保存。"
    confirm.assert_awaited_once()
    assert confirm.await_args.args[1].pinned
    assert store.get("user_name").pinned
    assert agent.messages[1]["content"][0]["id"] == "name-1"
    assert len(agent.messages) == 4


async def test_memory_warning_keeps_answer_to_unrelated_question(store, settings):
    confirm = AsyncMock()
    agent = Agent(
        settings, ToolRegistry(), AgentCallbacks(confirm_memory=confirm), memory_store=store,
    )
    agent.client = MockAPIClient([make_text_response("记住了。测试命令是 pytest。")])
    reply = await agent.run("请记住测试框架，并告诉我运行命令")
    assert "记住了" not in reply and "未写入" in reply and "测试命令是 pytest" in reply
    confirm.assert_not_awaited()


@pytest.mark.parametrize("query", [
    "你还记得我的名字吗？", "不要记住我的名字是小明", "请记住，仅限本轮，我叫小明",
    "我叫小明", "解释一下‘请记住，我的名字是小明’这句提示", "你记住我的名字了吗？",
    "记住了吗？",
])
def test_questions_and_temporary_context_do_not_trigger_capture(query):
    assert not requests_memory_write(query)
    assert name_proposal(query) is None


@pytest.mark.parametrize("query", [
    "请记住我的名字", "记住，我的名字是什么", "请记住，我的名字是小张，另外我有个问题。",
    "请记住，我的名字是小明\n再执行其他操作", "请记住测试使用 pytest",
])
def test_local_fallback_only_handles_a_standalone_name_statement(query):
    assert name_proposal(query) is None
