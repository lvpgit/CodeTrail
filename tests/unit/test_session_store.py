"""本地快照的隔离、校验、事务和并发覆盖保护，不使用模型。"""

import json
import sqlite3
import subprocess
import sys
from copy import deepcopy

import pytest

from codetrail.core.agent import Agent
from codetrail.session.state import SessionState
from codetrail.session.store import SessionStore, SessionStoreError


def state_for(text="hello"):
    return SessionState(
        messages=[
            {"role": "user", "content": text},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
        ],
        turn_count=2,
        usage={"input_tokens": 11, "output_tokens": 7,
               "cache_read_tokens": 3, "cache_creation_tokens": 2},
    )


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path / "data" / "sessions.db")


def test_reopen_restores_complete_snapshot_and_metadata(store, tmp_path):
    state = state_for("中文会话")
    saved = store.save("first", state, tmp_path, "model-a")
    loaded = SessionStore(store.path).load("first", tmp_path / ".")
    assert loaded == saved
    assert loaded.state == state
    state.messages.clear()
    assert len(loaded.state.messages) == 2


def test_latest_and_list_are_workspace_scoped(store, tmp_path):
    store.save("old", state_for("old"), tmp_path, "model")
    store.save("new", state_for("new"), tmp_path, "model")
    store.save("elsewhere", state_for(), tmp_path / "other", "model")
    assert store.latest(tmp_path).id == "new"
    assert [row["id"] for row in store.list_sessions(tmp_path)] == ["new", "old"]
    assert store.latest(tmp_path / "empty") is None
    with pytest.raises(SessionStoreError, match="different working directory"):
        store.load("elsewhere", tmp_path)


def test_updates_keep_title_and_creation_time(store, tmp_path):
    original = store.save("one", state_for("initial task"), tmp_path, "model")
    newer = store.save("one", state_for("after compact"), tmp_path, "other-model", 1)
    assert newer.title == original.title
    assert newer.created_at == original.created_at
    assert newer.updated_at >= original.updated_at
    assert newer.revision == 2
    assert newer.model == "other-model"
    empty = store.save("one", SessionState(), tmp_path, "model", 2)
    assert empty.title == "Empty conversation"


def test_stale_writer_cannot_overwrite_newer_snapshot(store, tmp_path):
    store.save("one", state_for("original"), tmp_path, "model")
    updated = store.save("one", state_for("newer"), tmp_path, "model", 1)
    with pytest.raises(SessionStoreError, match="another process"):
        store.save("one", state_for("stale"), tmp_path, "model", 1)
    assert store.load("one", tmp_path) == updated


def test_transaction_failure_preserves_previous_snapshot(store, tmp_path):
    original = store.save("one", state_for(), tmp_path, "model")
    with sqlite3.connect(store.path) as db:
        db.execute("CREATE TRIGGER reject_save BEFORE INSERT ON sessions "
                   "BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END")
    with pytest.raises(SessionStoreError, match="simulated write failure"):
        store.save("one", state_for("changed"), tmp_path, "model", 1)
    assert store.load("one", tmp_path) == original


@pytest.mark.parametrize("payload", ["{broken", "[]", '{"messages": []}'])
def test_invalid_json_or_state_is_rejected(store, tmp_path, payload):
    store.save("one", state_for(), tmp_path, "model")
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE sessions SET state_json = ?", (payload,))
    with pytest.raises(SessionStoreError, match="Invalid session snapshot"):
        store.load("one", tmp_path)


def test_unknown_version_is_rejected(store, tmp_path):
    store.save("one", state_for(), tmp_path, "model")
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE sessions SET schema_version = 99")
    with pytest.raises(SessionStoreError, match="version"):
        store.latest(tmp_path)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_old_snapshot_loads_and_next_save_upgrades_with_quotes(store, tmp_path, version):
    """确认前三版快照仍能加载，保存后可恢复新增的用户原话。"""
    state = state_for()
    store.save("old", state, tmp_path, "model")
    legacy = state.to_dict()
    del legacy["user_quotes"], legacy["original_inputs"]
    if version < 3:
        del legacy["todos"]
    if version == 1:
        del legacy["context_summary"]
    with sqlite3.connect(store.path) as db:
        db.execute(
            "UPDATE sessions SET schema_version = ?, state_json = ?", (version, json.dumps(legacy)),
        )
    loaded = store.load("old", tmp_path)
    assert loaded.state.context_summary == ""
    assert loaded.state.todos == []
    assert loaded.state.user_quotes == [] and loaded.state.original_inputs == {}
    loaded.state.user_quotes = ["保留函数名"]
    loaded.state.todos = [{"content": "Run tests", "status": "pending"}]
    loaded.state.context_summary = "Completed first task; tests not run."
    store.save("old", loaded.state, tmp_path, "model", loaded.revision)
    assert store.load("old", tmp_path).state == loaded.state
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT schema_version FROM sessions").fetchone()[0] == 4


@pytest.mark.parametrize("key,bad", [
    ("user_quotes", "一句话"), ("user_quotes", [12]), ("user_quotes", [" "]),
    ("original_inputs", {"1": "assistant"}), ("original_inputs", {"0": 1}),
])
def test_reject_invalid_user_inputs(key, bad):
    """拒绝格式错误的原话或指向非用户消息的原始输入。"""
    with pytest.raises(ValueError):
        SessionState.from_dict({**state_for().to_dict(), key: bad})


@pytest.mark.parametrize("summary", [None, [], {}, 1])
def test_invalid_summary_is_rejected(summary):
    payload = state_for().to_dict()
    payload["context_summary"] = summary
    with pytest.raises(ValueError, match="summary"):
        SessionState.from_dict(payload)


@pytest.mark.parametrize("mutation", [
    lambda state: state.update(messages="wrong"),
    lambda state: state.update(turn_count=True),
    lambda state: state["usage"].update(input_tokens=-1),
    lambda state: state["messages"].append({"role": "system", "content": "wrong"}),
    lambda state: state["messages"].append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "orphan", "content": "ok"}]}),
    lambda state: state["messages"].append({"role": "assistant", "content": [
        {"type": "tool_use", "id": "pending", "name": "Edit", "input": {}}]}),
])
def test_agent_restore_validates_before_mutating(settings, mock_registry, mutation):
    agent = Agent(settings, mock_registry)
    original = state_for()
    agent.restore_state(original)
    data = original.to_dict()
    mutation(data)
    # 构造未经校验的对象，模拟上层传入不可信数据。
    bad = SessionState(**data)
    with pytest.raises(ValueError):
        agent.restore_state(bad)
    assert agent.export_state() == original


def test_state_export_excludes_credentials_and_keeps_client(settings, mock_registry):
    agent = Agent(settings, mock_registry)
    client = agent.client
    agent.restore_state(state_for())
    snapshot = agent.export_state()
    assert set(snapshot.to_dict()) == {
        "messages", "turn_count", "usage", "context_summary", "todos",
        "user_quotes", "original_inputs",
    }
    assert settings.api_key not in json.dumps(snapshot.to_dict())
    snapshot.messages.clear()
    assert len(agent.messages) == 2
    assert agent.client is client


def test_invalid_save_does_not_replace_record(store, tmp_path):
    saved = store.save("one", state_for(), tmp_path, "model")
    invalid = deepcopy(saved.state)
    invalid.turn_count = -1
    with pytest.raises(SessionStoreError):
        store.save("one", invalid, tmp_path, "model", 1)
    assert store.load("one", tmp_path) == saved


def test_snapshot_can_be_loaded_in_a_separate_python_process(store, tmp_path):
    state = state_for("persist across processes")
    store.save("one", state, tmp_path, "model")
    script = (
        "import json, sys; from pathlib import Path; "
        "from codetrail.session.store import SessionStore; "
        "record = SessionStore(Path(sys.argv[1])).load('one', Path(sys.argv[2])); "
        "print(json.dumps(record.state.to_dict()))"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(store.path), str(tmp_path)],
        capture_output=True, text=True, check=True, timeout=15,
    )
    assert json.loads(result.stdout) == state.to_dict()
