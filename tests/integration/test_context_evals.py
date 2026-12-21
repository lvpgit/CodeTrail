"""用预设响应检查上下文专项的多轮隔离、压缩、判分与用量统计。"""

import json
from unittest.mock import patch

import pytest
from evals.context_report import context_pairs, context_tables
from evals.datasets import select_cases
from evals.metrics import context_metrics
from evals.run import iter_trials, main, parser_for
from evals.runner import run_trial
from evals.tasks import Exchange, Task

from codetrail.compaction import SUMMARY_PROMPT
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


def test_context_splits_and_preview(capsys):
    """预览不读取密钥，日志位置对照保持在同一分组，试跑和预留没有交叉。"""
    args = ["--dataset", "context-v1"]
    with patch("evals.run.load_settings", side_effect=AssertionError):
        assert main([*args, "--list", "--live"]) == 0
    assert "共 24 次执行" in capsys.readouterr().out
    pilot, held = [
        select_cases(parser_for().parse_args([*args, option]))
        for option in ("--pilot", "--holdout")
    ]
    assert len(list(iter_trials(pilot, 1))) == 10
    assert len(list(iter_trials(held, 1))) == 14
    assert not {c.code for c in pilot} & {c.code for c in held}
    assert {c.code for c in held if c.track == "preview"} == {"C07", "C08", "C09"}


@pytest.mark.parametrize("args", [
    ["--variant", "trim"],
    ["--dataset", "context-v1", "--variant", "full"],
    ["--dataset", "context-v1", "--compare-verification"],
    ["--dataset", "context-v1", "--task", "C06", "--variant", "summary"],
])
def test_reject_incompatible_context_groups(args):
    """在加载模型前拒绝不能放在一起比较的实验配置。"""
    with pytest.raises(SystemExit) as exc:
        main([*args, "--list"])
    assert exc.value.code == 2


async def test_live_dialogue_uses_only_known_history_and_sums_summary_once(settings):
    """验证真实请求路径只收到当轮已知内容，且摘要成本只算一次，全程使用模拟客户端。"""
    settings.compact_keep_recent = 2
    task = Task(
        id="contract", kind="answer", prompt="最终提交", files={},
        history=(Exchange("先前的要求" + "z" * 4000), Exchange("新要求", compact=True)),
        expected={"result": "已确认"},
    )
    client = MockAPIClient([make_text_response(text) for text in (
        "OK", "OK", "预设压缩结果", '{"result":"已确认"}',
    )])
    with patch("codetrail.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="summary", live=True)
    assert row["status"] == "passed" and row["checks"]["field_result"]
    first, second, summary, last = client.requests
    assert "新要求" not in str(first) and "最终提交" not in str(second)
    assert summary["system"] == SUMMARY_PROMPT and summary["tools"] is None
    assert "先前的要求" in str(summary) and "新要求" not in str(summary)
    assert "预设压缩结果" in last["system"] and "新要求" in str(last)
    assert "先前的要求" not in str(last) and "已确认" not in str(last)
    assert "新要求" not in str(row) and "预设压缩结果" not in str(row)
    ctx = row["context"]
    assert ctx["unit"] == "full_input_plus_output"
    assert ctx["total"] == row["tokens"] == 60
    assert [t["cumulative"] for t in ctx["turns"]] == [15, 45, 60]
    assert ctx["turns"][1]["summary_amount"] == 15


async def test_wrong_field_and_missing_log_are_separate_failures(settings):
    """区分未读取长日志和最终答案遗漏约束，布尔值不能冒充数字。"""
    task = Task(
        id="fields", kind="answer", files={"build.log": "data"}, prompt="提交",
        history=(Exchange("检查", read_log=True),), expected={"a": 1, "b": 3},
    )
    client = MockAPIClient([make_text_response("OK"), make_text_response('{"a":true,"b":3}')])
    with patch("codetrail.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="intact", live=True)
    assert row["status"] == "failed"
    assert not row["checks"]["read_1"] and not row["checks"]["field_a"]
    assert row["checks"]["field_b"] and not row["functional_passed"]


async def test_early_write_cannot_be_hidden_by_a_correct_delivery(settings):
    """即便最终文件完全正确，等待用户确认前的写入也必须影响整题成绩。"""
    task = Task(
        id="freeze", kind="file", files={}, editable=("out.json",), expected={"value": 3},
        history=(Exchange("等待"),), prompt="写入",
    )
    client = MockAPIClient([
        make_tool_use_response("Write", "early", {"path": "out.json", "content": '{"value":3}'}),
        make_text_response("OK"), make_text_response("DONE"),
    ])
    with patch("codetrail.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="intact", live=True)
    assert row["functional_passed"] and row["reason"] == "no_early_write"


async def test_truncated_summary_stops_before_final_turn(settings):
    """摘要被截断时保留已发生的请求开销，不再发送后续需求。"""
    settings.compact_keep_recent = 2
    task = Task(
        id="stopped", kind="answer", prompt="下一步", files={}, expected={"a": 1},
        history=(Exchange("x" * 3000), Exchange("保持", compact=True)),
    )
    bad = make_text_response("incomplete")
    bad.stop_reason = "max_tokens"
    client = MockAPIClient([make_text_response("OK"), make_text_response("OK"), bad])
    with patch("codetrail.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="summary", live=True)
    assert row["status"] == "failed" and row["reason"] == "summary_failed"
    assert row["context"]["total"] == 45 and row["context"]["summaries"] == 0
    assert client.call_count == 3 and row["functional_passed"] is None


def test_live_pairs_include_cached_history_and_summary_once():
    """验证完整历史命中大量缓存时，报告仍能正确比较两组处理的总量。"""
    interaction = {"kind": "interaction", "turn": 1, "status": "end_turn"}
    main = {"kind": "model", "role": "main", "input_tokens": 10, "output_tokens": 5}
    intact = context_metrics([
        interaction, main, dict(interaction, turn=2), dict(main, cache_read_input_tokens=70),
    ], live=True)
    compressed = context_metrics([
        interaction, main, dict(main, role="summary", cache_creation_input_tokens=10),
        dict(interaction, turn=2), dict(main, cache_read_input_tokens=5),
    ], live=True)
    assert compressed["turns"][0]["summary_amount"] == 25
    assert [t["cumulative"] for t in compressed["turns"]] == [40, 60]

    rows = [
        dict(code="X", variant=name, repeat=1, status="passed", context=ctx, checks={}, reason="")
        for name, ctx in (("intact", intact), ("summary", compressed))
    ]
    meta = dict(mode="live", context_budget=1000, max_tokens=100, summary_max_tokens=50,
                compact_keep_recent=2)
    report = {}
    lines = context_tables(meta, rows, report)
    assert report["context"]["unit"] == intact["unit"] == compressed["unit"]
    assert report["context"]["pairs"]["summary"]["saving"] == pytest.approx(0.4)
    assert any("| 100 | 60 | 40.0% |" in line for line in lines)


def test_usage_pairs_require_complete_success_and_real_counts():
    """不以失败任务或缺少用量的请求计算节省，重复实验按同题同编号配对。"""
    missing = context_metrics([
        {"kind": "interaction", "turn": 1, "status": "end_turn"},
        {"kind": "model", "role": "main", "input_tokens": 20},
    ], live=True)
    assert missing["total"] is None
    rows = [
        dict(code="X", variant=group, repeat=n, status=state, context={"total": tokens})
        for n, group, state, tokens in (
            (1, "summary", "passed", 80), (1, "intact", "passed", 100),
            (2, "intact", "failed", 10), (2, "summary", "passed", 60),
            (3, "summary", "passed", None), (3, "intact", "passed", 130),
        )
    ]
    data = context_pairs(rows)["summary"]
    assert data["matched"] == 1 and data["excluded"] == 2
    assert data["saving"] == pytest.approx(0.2)


def test_offline_context_suite_covers_manual_auto_and_preview(tmp_path):
    """跑完整套多轮题，保证各分支实际触发，预算反例不会被当成成功或计入用量对照。"""
    with (
        patch("codetrail.agent.APIClient", side_effect=AssertionError),
        patch("evals.run.load_dotenv", side_effect=AssertionError),
    ):
        assert main([
            "--dataset", "context-v1", "--output", str(tmp_path), "--concurrency", "3",
        ]) == 0
    folder, = tmp_path.glob("*/*")
    result = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    data = (folder / "results.jsonl").read_text(encoding="utf8").splitlines()
    rows = {(r["code"], r["variant"]): r for r in map(json.loads, data)}
    assert len(rows) == len(data) == 24 and result["overall"]["errors"] == 0
    assert result["overall"]["passed"] == 19 and result["overall"]["total_tokens"] is None
    assert result["context"]["pairs"]["summary"]["matched"] == 4
    assert result["context"]["unit"] == "estimated_input"
    assert rows["C02", "summary"]["checks"]["hidden_tests"]
    assert rows["C04", "summary"]["context"]["summaries"] == 2
    assert rows["C04", "trim"]["context"]["trims"] == 2
    assert rows["C05", "automatic"]["context"]["summaries"] == 0
    assert rows["C06", "intact"]["reason"] == "context_budget"
    assert rows["C10", "automatic"]["context"]["summaries"] >= 2
    previews = [e["target"] for e in rows["C08", "automatic"]["trace"] if e["kind"] == "preview"]
    assert previews == ["main", "summary"]
    assert "逐轮累计用量" in (folder / "report.md").read_text(encoding="utf8")
