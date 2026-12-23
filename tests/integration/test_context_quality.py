"""对照实际发出的模型请求和最终判分，验证分项统计不会放宽严格要求。"""

from unittest.mock import patch

import pytest
from evals.experiments.context.metrics import answer_quality, delivered
from evals.experiments.context.report import context_pairs, context_tables
from evals.framework.runner import run_trial
from evals.framework.tasks import Exchange, Task

from codetrail.llm.api_client import ThinkingBlock
from tests.conftest import MockAPIClient, make_mixed_response, make_text_response


async def test_read_only_format_after_tool_call(settings):
    """确认没有 Bash 的主请求也包含格式要求，工具前的说明和独立思考块不会进入确认判分。"""
    task = Task(
        id="read", kind="answer", files={"build.log": "unit 12"},
        history=(Exchange("查构建编号", read_log=True),),
        prompt="只回复编号 JSON", expected={"unit": 12},
    )
    ack = make_text_response("OK")
    ack.content_blocks.insert(0, ThinkingBlock("只在思考块中出现"))
    client = MockAPIClient([
        make_mixed_response("准备读取", "Read", "log", {"path": "build.log"}),
        ack, make_text_response('{"unit": 12}'),
    ])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="automatic", live=True)
    assert row["status"] == "passed"
    assert len(client.requests) == 3
    for request in client.requests:
        assert "Bash" not in {t["name"] for t in request["tools"]}
        assert "If the user requests a fixed response" in request["system"]
        assert "JSON-only" in request["system"]
    assert "只在思考块中出现" not in str(row)


@pytest.mark.parametrize(("reply", "parsed", "correct", "content"), [
    ('{"n":1}', 1, 1, 1),
    ('说明 {"n":1}', 0, 0, 1),
    ('```json\n{"n":2}\n```', 0, 0, 0),
    ('{"n":true}', 1, 0, 0),
    ('{"n":1} {"n":2}', 0, 0, 0),
    ('[]', 0, 0, 0),
])
async def test_ack_does_not_hide_final_answer_quality(settings, reply, parsed, correct, content):
    """区分确认错误、格式错误和内容错误，只有整条正确的 JSON 才能计入交付对照。"""
    task = Task(
        id="quality", kind="answer", files={}, prompt="提交 JSON", expected={"n": 1},
        history=(Exchange("记录编号"), Exchange("等待交付")),
    )
    client = MockAPIClient([make_text_response(t) for t in ("OK", "OK，附加文字", reply)])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="automatic", live=True)
    assert row["status"] == "failed" and not row["checks"]["ack_2"]
    assert answer_quality([row]) == {
        "scored": 1, "errors": 0, "strict": 0, "delivered": correct,
        "ack_ok": 1, "ack_total": 2, "json_objects": parsed,
        "answer_correct": correct, "content_correct": content,
    }


def test_secondary_pairing_only_ignores_confirmation():
    """验证辅助用量表仍排除工具违规、正文错误、中断、快照不同和用量缺失的配对。"""
    checks = {"answer": True, "ack_1": False, "read_1": True, "end_turn": True}
    left = dict(
        code="test", kind="answer", task="test", variant="automatic", repeat=1,
        status="failed", checks=checks, trace=[], functional_passed=True, reason="ack_1",
        context=dict(total=100, json_issues={}, turns=[], summaries=0, trims=0,
                     previews=0, reads=0),
    )
    right = dict(left, variant="automatic-current", status="passed",
                 checks=dict(checks, ack_1=True), context=dict(left["context"], total=80))
    meta = dict(mode="live", context_budget=32000, max_tokens=8192, summary_max_tokens=8192,
                compact_keep_recent=12, compact_recent_tokens=6000, compact_user_tokens=512,
                tool_prune_protect_tokens=6000, tool_prune_min_tokens=2000)
    report = {}
    lines = context_tables(meta, [left, right], report)
    assert report["context"]["pairs"]["automatic-current"]["matched"] == 0
    assert report["context"]["delivery_pairs"]["automatic-current"]["saving"] == pytest.approx(.2)
    assert any("| 100 | 80 | 20.0% |" in line for line in lines)
    assert left["status"] == "failed" and not left["checks"]["ack_1"]
    for key in ("read_1", "history_only", "no_early_write", "answer", "end_turn"):
        assert not delivered(dict(left, checks={**checks, key: False}))
    for invalid in (dict(left, status="error"), dict(left, history_sha256="other"),
                    dict(left, context={"total": None})):
        pairs = context_pairs([invalid, right], delivery_only=True)
        assert pairs["automatic-current"]["matched"] == 0
        assert pairs["automatic-current"]["saving"] is None
