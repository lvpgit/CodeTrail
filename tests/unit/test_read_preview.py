"""用真实 Read 和模拟模型检查长文件预览、按行补读和历史消息。"""

import json
import re

import pytest

from codetrail.context.compaction import estimate_context, fit_tool_results
from codetrail.context.history import validate_history
from codetrail.context.read_preview import format_read, preview_read
from codetrail.core.agent import Agent
from codetrail.tools.base import ToolRegistry
from codetrail.tools.file_read_tool import FileReadTool
from codetrail.utils import MAX_RESULT_CHARS
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


def check_gap(text: str, first: int, last: int) -> tuple[int, int]:
    """逐行核对首尾编号与缺口是否正好覆盖原区间，返回实际省略的行号。"""
    gaps = re.findall(r"^\[\.\.\. omitted lines (\d+)-(\d+);", text, re.MULTILINE)
    assert len(gaps) == 1
    lo, hi = map(int, gaps[0])
    assert first < lo <= hi < last
    visible = [int(n) for n in re.findall(r"^ *(\d+)\. ", text, re.MULTILINE)]
    assert visible == [*range(first, lo), *range(hi + 1, last + 1)]
    return lo, hi


async def test_model_can_request_missing_line_after_two_previews(settings, monkeypatch):
    """模拟先看全文件再补读第 460 行，检查每次请求的内容和保存的工具结果。"""
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **kw: "system")
    settings.context_budget = 32_000
    settings.max_tokens = 8192
    markers = {1: "BEGIN_01", 460: "MIDDLE_460", 1200: "END_1200"}
    lines = [markers.get(i, "").ljust(100, "x") for i in range(1, 1201)]
    (settings.working_dir / "notice.txt").write_text("\n".join(lines), encoding="utf-8")
    registry = ToolRegistry()
    registry.register(FileReadTool())
    client = MockAPIClient([
        make_tool_use_response("Read", "all", {"path": "notice.txt"}),
        make_tool_use_response("Read", "one", {"path": "notice.txt", "start": 460, "end": 460}),
        make_text_response("done"),
        make_text_response("已找到三个标记。"),
        make_text_response("continued"),
    ])
    agent = Agent(settings, registry, client=client)
    assert await agent.run("找出三个标记") == "done"

    # 第一次只受工具字符上限影响，第二次还要挤进模型请求预算。
    stored = agent.messages[2]["content"][0]["content"]
    assert len(stored) <= MAX_RESULT_CHARS
    assert all(marker in stored for marker in markers.values())
    original_gap = check_gap(stored, 1, 1200)
    sent = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert "1200 lines" in sent and 'Read "notice.txt" with start/end' in sent
    assert "BEGIN_01" in sent and "END_1200" in sent and "MIDDLE_460" not in sent
    lo, hi = check_gap(sent, 1, 1200)
    assert lo <= 460 < original_gap[0] <= original_gap[1] < hi

    result = client.requests[2]["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "one"
    assert "460. MIDDLE_460" in result["content"]

    # 恢复会话后，即使磁盘文件已变，生成历史摘要时仍要预览当时读到的内容。
    agent.restore_state(agent.export_state())
    (settings.working_dir / "notice.txt").write_text("new text", encoding="utf-8")
    assert await agent.run("继续") == "continued"
    summary = client.requests[3]
    assert summary["tools"] is None
    older = json.loads(summary["messages"][0]["content"])["older_messages"]
    validate_history(older)
    history = older[2]["content"][0]["content"]
    assert "BEGIN_01" in history and "END_1200" in history
    check_gap(history, 1, 1200)
    for request in client.requests:
        validate_history(request["messages"])
        assert estimate_context(
            request["messages"], request["system"], request["tools"],
            request["max_tokens"] or settings.max_tokens,
        ) <= settings.context_budget


async def test_read_range_uses_current_file_and_absolute_lines(tmp_path):
    """只传 end 时从第一行开始，文件改动后补读能看到磁盘上的新内容。"""
    path = tmp_path / "note.txt"
    path.write_text("A\nB\nC\n", encoding="utf-8")
    tool = FileReadTool()
    full = await tool.run({"path": path.name}, tmp_path)
    assert full.output == "    1. A\n    2. B\n    3. C"
    prefix = await tool.run({"path": path.name, "end": 2}, tmp_path)
    assert prefix.output.endswith("    1. A\n    2. B")
    path.write_text("A\nD\nC\n", encoding="utf-8")
    latest = await tool.run({"path": path.name, "start": 2, "end": -1}, tmp_path)
    assert latest.output.endswith("    2. D\n    3. C")
    assert "    2. B" in full.output


@pytest.mark.parametrize("length", [500, 5000])
def test_range_keeps_file_line_numbers_when_clipped_again(length):
    """无论工具是否已缩短正文，局部读取都用文件绝对行号标注省略范围。"""
    lines = ["[... 这是文件正文 ...]" * 4] * length
    last = length - 10
    text = format_read(lines, "通知.txt", 101, last)
    preview = preview_read(text, "通知.txt", 2000)
    assert len(preview) <= 2000
    assert preview.startswith(f"[Read: {length} lines; range 101-{last}]")
    check_gap(preview, 101, last)


def test_single_huge_line_is_explicitly_incomplete():
    """单行也可能超过两层限制，提示要说明按行读取无法继续细分。"""
    text = format_read(["start" + "x" * MAX_RESULT_CHARS + "end"], "one.txt", 1, -1)
    assert len(text) <= MAX_RESULT_CHARS
    short = preview_read(text, "one.txt", 400)
    assert len(short) <= 400
    assert "1. start" in short and short.endswith("end")
    assert short.count("line 1 partially shown") == 1
    assert "cannot be split" in short


def test_only_successful_text_reads_get_line_hints():
    """同批调用中只有 Read 正文能推算行号，其他结果沿用通用提示。"""
    text = format_read(["abc"] * 300, "a.txt", 1, -1)
    calls = [
        {"type": "tool_use", "id": str(i), "name": name, "input": {"path": "a.txt"}}
        for i, name in enumerate(["Read", "Read", "Bash", "Read"])
    ]
    results = [
        {"type": "tool_result", "tool_use_id": str(i), "content": data, "is_error": i == 1}
        for i, data in enumerate([text, text, text, text + "\n... [truncated — 9999 chars total]"])
    ]
    messages = [{"role": "assistant", "content": calls}, {"role": "user", "content": results}]
    view = fit_tool_results(messages, 3000, lambda ms: len(str(ms)))
    read, *others = view[1]["content"]
    check_gap(read["content"], 1, 300)
    assert all("tool output omitted" in result["content"] for result in others)
    assert results[0]["content"] == text
