"""检查 Read 去重对模型输入、摘要切分和原始历史的影响，模型一律使用预设回复。"""

import json
from copy import deepcopy

import pytest

from codetrail.context.compaction import (
    deduplicate_reads,
    estimate_context,
    estimate_message_tokens,
    fit_request,
)
from codetrail.context.history import validate_history
from codetrail.context.read_preview import format_read, preview_read
from codetrail.core.agent import Agent, make_user_message
from codetrail.session.tracing import span
from codetrail.tools import FileReadTool, ToolRegistry
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response
from tests.unit.test_history_compaction import text_reply, tool_call, tool_results

LINES = [f"line {i} " + "x" * 60 for i in range(1, 11)]


def read_turn(key, start=1, end=-1, *, path="a.txt", lines=LINES):
    """构造一轮带有真实行号、调用参数和配对 ID 的读取记录。"""
    call, result = tool_call(key), tool_results(key)
    call["content"][0].update(name="Read", input={"path": path, "start": start, "end": end})
    result["content"][0]["content"] = format_read(lines, path, start, end)
    return [make_user_message("读取文件"), call, result, text_reply()]


@pytest.mark.parametrize(("old", "new", "overlap"), [
    ((1, -1), (1, 100), (1, 10)),
    ((3, 5), (1, -1), (3, 5)),
    ((1, -1), (4, 6), (4, 6)),
    ((1, 6), (4, 9), (4, 6)),
    ((4, 9), (1, 6), (4, 6)),
])
def test_only_matching_lines_removed(tmp_path, old, new, overlap):
    """路径写法和行范围可以不同，较早结果里独有的行必须全部保留。"""
    messages = read_turn("a", *old, path="./a.txt")
    messages += read_turn("b", *new, path=str(tmp_path / "a.txt"))
    original = deepcopy(messages)
    view = deduplicate_reads(messages, tmp_path)
    assert validate_history(view) == [0, 4]
    assert view[6] == original[6] and messages == original
    body = view[2]["content"][0]["content"]
    assert f"Lines {overlap[0]}-{overlap[1]} identical to later Read b" in body
    for number, line in enumerate(LINES, 1):
        keep = old[0] <= number <= (10 if old[1] == -1 else old[1])
        assert (line in body) == (keep and not overlap[0] <= number <= overlap[1])


def test_preserve_versions_errors_previews_and_unrelated_tools(tmp_path):
    """改过又改回的文件、失败或截断的读取、其他工具和短结果均不应丢失。"""
    changed = LINES.copy()
    changed[3] += " "
    old = read_turn("first")
    versions = old + read_turn("changed", lines=changed) + read_turn("last")
    assert deduplicate_reads(versions, tmp_path) is versions
    for newer in (read_turn("b", path="other.txt"), read_turn("b", lines=[*LINES, "extra"])):
        assert deduplicate_reads(old + newer, tmp_path) == old + newer
    for read in ("error", "preview", "other"):
        newer = read_turn("b")
        block = newer[2]["content"][0]
        if read == "error":
            block["is_error"] = True
        elif read == "preview":
            block["content"] = preview_read(block["content"], "a.txt", 400)
        else:
            newer[1]["content"][0]["name"] = "Bash"
        messages = old + newer + read_turn("c", path="other.txt")
        assert deduplicate_reads(messages, tmp_path) is messages
    short = read_turn("a", lines=["ok"]) + read_turn("b", lines=["ok"])
    assert deduplicate_reads(short, tmp_path) is short


def test_parallel_results_are_matched_by_id(tmp_path):
    """同批结果顺序颠倒、下一批复用 ID 时，仍只替换同一个文件的结果。"""
    first, second = read_turn("x"), read_turn("y", path="b.txt")
    first[1]["content"] += second[1]["content"]
    first[2]["content"] = second[2]["content"] + first[2]["content"]
    messages = first + read_turn("y")
    view = deduplicate_reads(messages, tmp_path)
    assert validate_history(view) == [0, 4]
    b, a = view[2]["content"]
    assert b == second[2]["content"][0] and "identical" in a["content"]


def test_no_reference_to_missing_lines_when_over_budget(tmp_path):
    """预览会丢掉中间行时退回原始结果，减少输出预留就能放下时仍用去重副本。"""
    lines = LINES * 20
    messages = read_turn("a", 70, 90, lines=lines) + read_turn("b", lines=lines)
    view = deduplicate_reads(messages, tmp_path)
    assert "later Read b" in str(view)
    budget = estimate_message_tokens(view) + 1024
    sent, limit = fit_request(messages, budget, 8192, estimate_message_tokens, deduplicated=view)
    assert sent is view and limit == 1024
    sent, limit = fit_request(messages, 2400, 1024, estimate_message_tokens, deduplicated=view)
    assert "later Read" not in str(sent) and "omitted lines" in str(sent)
    assert estimate_message_tokens(sent) + limit <= 2400


async def test_read_again_before_budget_and_restore(settings, monkeypatch):
    """真实执行两次读取，只有发送副本去重。重启后能关闭去重，磁盘修改也不会污染旧历史。"""
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "sys")
    path = settings.working_dir / "a.txt"
    path.write_text("\n".join(LINES), encoding="utf8")
    registry = ToolRegistry()
    registry.register(FileReadTool())
    client = MockAPIClient([
        make_tool_use_response("Read", "a", {"path": "./a.txt"}),
        make_tool_use_response("Read", "b", {"path": "a.txt"}),
        make_text_response("done"),
    ])
    agent = Agent(settings, registry, client=client)
    with span("task") as root:
        assert await agent.run("读两次") == "done"
    sent = client.requests[-1]["messages"]
    assert str(sent).count(LINES[0]) == 1
    assert sum(s.kind == "tool" for s in root.children) == 2
    step, = [s for s in root.children if s.kind == "read_dedup"]
    assert step.data["count"] == 1 and step.data["saved_tokens"] > 0
    assert "a.txt" not in str(step.data)

    state = agent.export_state()
    assert str(state.messages).count(LINES[0]) == 2
    path.write_text("new version", encoding="utf8")
    agent.restore_state(state)
    settings.context_budget = estimate_context(state.messages, "sys", [], settings.max_tokens) - 1
    _, request, _ = await agent._prepare_context("sys", [])
    assert "identical" in str(request) and client.call_count == 3
    settings.deduplicate_reads = False
    settings.context_budget = 32000
    _, request, _ = await agent._prepare_context("sys", [])
    assert request == agent.messages == state.messages


async def test_summary_and_main_each_keep_evidence(settings, mock_registry):
    """跨摘要边界的相同读取在两侧各保留一份，保存的近期消息仍有两份原文。"""
    client = MockAPIClient([make_text_response("检查完成")])
    agent = Agent(settings, mock_registry, client=client)
    older = read_turn("a") + read_turn("b")
    recent = read_turn("c") + read_turn("d")
    agent.messages = deepcopy(older + recent)
    recent_view = deduplicate_reads(recent, settings.working_dir)
    settings.compact_recent_tokens = estimate_message_tokens(recent_view)
    settings.context_budget = estimate_context(older + recent, "sys", [], settings.max_tokens) - 1
    # 只需去重时，不能为了总预算多做一次摘要。
    _, view, _ = await agent._prepare_context("sys", [])
    assert str(view).count(LINES[0]) == 1 and client.call_count == 0
    with span("task") as root:
        assert await agent.summarize_history(system="sys", tools=[])
    source = json.loads(client.requests[0]["messages"][0]["content"])["older_messages"]
    assert source == deduplicate_reads(older, settings.working_dir)
    assert source[6] == older[6]
    assert agent.messages == recent
    assert any(s.kind == "read_dedup" for s in root.children[0].children)
    _, view, _ = await agent._prepare_context("sys", [])
    assert str(view).count(LINES[0]) == 1 and "later Read d" in str(view)


async def test_auto_summary_counts_only_dedup_sent_in_each_request(settings, mock_registry):
    """跨切分点各有一份文件时，摘要不能引用主请求，主请求仍可合并近期的重复读取。"""
    settings.summary_max_tokens = 128
    settings.compact_recent_tokens = 0
    settings.compact_keep_recent = 8
    client = MockAPIClient([make_text_response("旧任务结束")])
    agent = Agent(settings, mock_registry, client=client)
    older = [make_user_message("old"), text_reply("a" * 4000), *read_turn("a")]
    recent = read_turn("b") + read_turn("c")
    agent.messages = deepcopy(older + recent)
    settings.context_budget = 3000
    with span("task") as root:
        system, sent, limit = await agent._prepare_context("sys", [])
    source = json.loads(client.requests[0]["messages"][0]["content"])["older_messages"]
    assert source == older
    assert "later Read c" in str(sent) and agent.messages == recent
    assert estimate_context(sent, system, [], limit) <= settings.context_budget
    hit, = [s for s in root.children[0].children if s.kind == "read_dedup"]
    assert hit.data["target"] == "main" and hit.data["count"] == 1
