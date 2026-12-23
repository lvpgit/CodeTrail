"""核对文件列表的使用证据、保护范围和模型实际收到的消息。"""

import json
from copy import deepcopy

import pytest

from codetrail.context.compaction import estimate_context
from codetrail.context.history import validate_history
from codetrail.context.read_preview import format_read
from codetrail.context.search_pruning import prune_search_results
from codetrail.core.agent import Agent, make_user_message
from codetrail.session.tracing import span
from tests.conftest import MockAPIClient, make_text_response
from tests.unit.test_history_compaction import text_reply, tool_call, tool_results

LIST = "\n".join(f"archive/notice-{i:03}.md" for i in range(50))
FILE = "archive/notice-016.md"
BODY = format_read(["落款：行政部"], FILE, 1, -1)


def batch(name, key, text, **args):
    """构造一次工具请求和对应结果，供测试按真实批次组合。"""
    call, result = tool_call(key), tool_results(key)
    call["content"][0].update(name=name, input=args)
    result["content"][0]["content"] = text
    return [call, result]


def lookup():
    """返回查找通知、读到正文并答复用户的一轮完整消息。"""
    return [
        make_user_message("查一下上次通知的落款"),
        *batch("Glob", "find", LIST, pattern="*.md", path="archive"),
        *batch("Read", "read", BODY, path="./" + FILE),
        text_reply("行政部"),
    ]


def test_only_completed_lookup_is_pruned(tmp_path):
    """最新交互仍要看到完整列表，下一轮只缩短列表，追问时可从未改变的历史恢复。"""
    history = lookup()
    assert prune_search_results(history, tmp_path) is history
    history.append(make_user_message("写通知"))
    original = deepcopy(history)
    view = prune_search_results(history, tmp_path)
    assert history == original and validate_history(view) == [0, 6]
    assert view[:2] == history[:2] and view[3:] == history[3:]
    result, = view[2]["content"]
    assert result["tool_use_id"] == "find" and FILE in result["content"]
    assert "notice-017" not in result["content"] and BODY in view[4]["content"][0]["content"]
    history += [text_reply(), make_user_message("最初有哪些 Markdown 文件？")]
    assert prune_search_results(history, tmp_path) is history


@pytest.mark.parametrize("reason", [
    "failed-search", "failed-read", "other-directory", "short", "multiple", "incomplete",
    "different-turn", "same-batch", "comparison", "not-text", "no-read",
])
def test_missing_or_ambiguous_evidence_keeps_original(tmp_path, reason):
    """只看到相同文件名、并发读取或选了多份文件时，不能推断目录列表已经用完。"""
    history = lookup()
    if reason == "failed-search":
        history[2]["content"][0]["is_error"] = True
    elif reason == "failed-read":
        history[4]["content"][0]["is_error"] = True
    elif reason == "other-directory":
        history[3]["content"][0]["input"]["path"] = "other/notice-016.md"
    elif reason == "short":
        history[2]["content"][0]["content"] = FILE
    elif reason == "multiple":
        history[-1:-1] = batch("Read", "another", BODY, path="archive/notice-017.md")
    elif reason == "incomplete":
        history.pop()
    elif reason == "different-turn":
        history[3:3] = [text_reply(), make_user_message("读正文")]
    elif reason == "same-batch":
        history[1]["content"] += history[3]["content"]
        history[2]["content"] += history[4]["content"]
        del history[3:5]
    elif reason == "comparison":
        history[0] = make_user_message("Compare all files before choosing one")
    elif reason == "not-text":
        history[4]["content"][0]["content"] = "Binary file (45 bytes)"
    elif reason == "no-read":
        del history[3:5]
    history.append(make_user_message("继续"))
    assert prune_search_results(history, tmp_path) is history


@pytest.mark.parametrize("name", ["Grep", "Bash", "AskUser", "LoadSkill", "Read", "mcp__list"])
def test_unrelated_tools_in_parallel_batch_are_protected(tmp_path, name):
    """同批结果乱序时只按调用 ID 找到 Glob，保留代码、验证证据、人工答复和指令。"""
    history = [*lookup(), make_user_message("继续")]
    call, result = batch(name, "evidence", LIST)
    history[1]["content"] += call["content"]
    history[2]["content"] = result["content"] + history[2]["content"]
    view = prune_search_results(history, tmp_path)
    validate_history(view)
    evidence, listing = view[2]["content"]
    assert evidence["content"] == LIST and "Listing omitted" in listing["content"]


def test_nested_listdir_respects_search_root(tmp_path):
    """依照 ListDir 的根路径和缩进区分不同子目录里的同名文件。"""
    history = [*lookup(), make_user_message("继续")]
    tree = "old/\n  notice-016.md\nnew/\n" + "\n".join(f"  notice-{i:03}.md" for i in range(50))
    history[1:3] = batch("ListDir", "dir", tree, path="archive")
    assert prune_search_results(history, tmp_path) is history
    history[3]["content"][0]["input"]["path"] = str(tmp_path / "archive/new/notice-016.md")
    view = prune_search_results(history, tmp_path)
    assert "Listing omitted" in view[2]["content"][0]["content"]


async def test_prune_before_budget_and_restore_original(settings, mock_registry):
    """列表省略后能直接发请求，重启和关闭开关后仍能从会话里拿到最初的列表。"""
    agent = Agent(settings, mock_registry, client=MockAPIClient([]))
    agent.messages = [*lookup(), make_user_message("写通知")]
    state = agent.export_state()
    before = estimate_context(agent.messages, "sys", [], settings.max_tokens)
    settings.context_budget = before - 1
    with span("task") as root:
        system, request, limit = await agent._prepare_context("sys", [])
    hit, = root.children
    assert hit.kind == "search_prune" and hit.data["count"] == 1
    assert hit.data["saved_tokens"] == before - estimate_context(request, system, [], limit)
    assert FILE not in str(hit.data) and agent.client.call_count == 0
    assert agent.export_state().messages == state.messages
    agent.restore_state(state)
    settings.context_budget = 32000
    settings.prune_search_results = False
    _, sent, _ = await agent._prepare_context("sys", [])
    assert sent == state.messages


async def test_summary_source_keeps_listing_and_recent_snapshot(settings, mock_registry):
    """自动摘要和主请求使用不同副本，摘要里有旧列表，保留的交互只在发送时省略列表。"""
    settings.compact_recent_tokens = 0
    settings.compact_keep_recent = 7
    settings.summary_max_tokens = 128
    settings.context_budget = 3000
    client = MockAPIClient([make_text_response("旧任务已结束")])
    agent = Agent(settings, mock_registry, client=client)
    older = lookup()
    older[-1] = text_reply("old" * 1500)
    recent = [*lookup(), make_user_message("写通知")]
    agent.messages = deepcopy(older + recent)
    settings.deduplicate_reads = False
    with span("task") as root:
        _, sent, _ = await agent._prepare_context("sys", [])
    assert json.loads(client.requests[0]["messages"][0]["content"])["older_messages"] == older
    assert "Listing omitted" in str(sent) and agent.messages == recent
    hits = [s for s in root.children[0].children if s.kind == "search_prune"]
    assert len(hits) == 1 and hits[0].data["count"] == 1
