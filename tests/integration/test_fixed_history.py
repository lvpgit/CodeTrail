"""验证同题两组从相同的对话开始，只为检查点以后的模型决策计分和统计用量。"""

import json
from unittest.mock import patch

import pytest
from evals.experiments.context.report import context_pairs
from evals.experiments.selection import select_cases
from evals.framework.runner import run_trial
from evals.framework.tasks import Exchange, Task
from evals.pilots.fixed_history import prepare_history
from evals.run import main, parser_for

from codetrail.context.compaction import SUMMARY_PROMPT
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response

ARGS = ["--dataset", "context-recent", "--compare-recent", "--fixed-history"]


def test_fixed_selection_only_lists_cases_with_a_checkpoint(capsys):
    """预览显示真实评测的轮数，避免把自动压缩题混入固定起点的对照。"""
    with patch("evals.run.load_settings", side_effect=AssertionError):
        assert main([*ARGS, "--holdout", "--list", "--live"]) == 0
    text = capsys.readouterr().out
    assert "6 题" in text and "共 12 次执行" in text and "固定前 8 轮" in text
    assert "sync-cutover" not in text and "export-retry" not in text
    for args in (["--fixed-history"], [*ARGS, "--task", "sync-cutover"]):
        with pytest.raises(SystemExit) as exc:
            main([*args, "--list"])
        assert exc.value.code == 2


def test_concurrent_trials_share_one_snapshot_without_scoring_scripted_turns(tmp_path):
    """重复并发跑同道题时只准备一次历史，保留原轮次、摘要开销和检查点后的确认。"""
    with (
        patch("evals.framework.suite.prepare_history", wraps=prepare_history) as prepare,
        patch("codetrail.core.agent.APIClient", side_effect=AssertionError),
    ):
        assert main([
            *ARGS, "--task", "incident-850-3", "--repeat", "2", "--concurrency", "3",
            "--output", str(tmp_path),
        ]) == 0
    assert prepare.await_count == 1
    folder, = tmp_path.glob("*/*")
    raw = (folder / "results.jsonl").read_text(encoding="utf8")
    assert "proxy-pine" not in raw and "INC-731" not in raw
    rows = list(map(json.loads, raw.splitlines()))
    meta = json.loads((folder / "summary.json").read_text(encoding="utf8"))["run"]
    fixed = meta["fixed_history"]["incident-850-3"]
    assert fixed["turn"] == 8 and fixed["messages"] == 18
    assert len(rows) == 4 and {r["history_sha256"] for r in rows} == {fixed["sha256"]}
    for row in rows:
        assert row["status"] == "passed"
        ctx = row["context"]
        assert [t["turn"] for t in ctx["turns"]] == [8, 9, 10, 11]
        assert ctx["summary_total"] == ctx["turns"][0]["amount"] > 0
        assert ctx["reads"] == ctx["final_log_rereads"] == 0
        assert row["trace"][0]["fixed_history"] and "ack" not in row["trace"][0]
        assert {k for k in row["checks"] if k.startswith(("ack_", "read_"))} == {"ack_9", "ack_10"}
    report = (folder / "report.md").read_text(encoding="utf8")
    assert "固定历史对照" in report and "16/16" in report and "首项只计压缩检查" in report
    rows[0]["history_sha256"] = "different"
    assert context_pairs(rows)["summary-recent"]["matched"] == 1


async def test_fixed_history_isolated_and_final_read_counts(settings):
    """两组恢复同一份原文，真实调用路径只请求后续步骤，交卷时再读日志计入补读。"""
    case, = select_cases(parser_for().parse_args([*ARGS, "--task", "incident-180-1"]))
    task = case.task
    with patch("codetrail.core.agent.APIClient", side_effect=AssertionError):
        fixed = await prepare_history(task, settings)
    original = fixed.state.to_dict()
    assert fixed.read_log and "proxy-pine" in str(original["messages"])
    assert task.prompt not in str(original)
    assert fixed.state.original_inputs["0"] == task.history[0].prompt
    settings.compact_keep_recent = 12
    settings.compact_recent_tokens = 6000
    answer = json.dumps(task.expected)
    for variant in case.variants:
        summarize = variant == "summary-quotes"
        replies = [make_text_response("预设的摘要")] if summarize else []
        replies += [
            make_tool_use_response("Read", "read", {"path": "build.log", "start": 1, "end": 2}),
            make_text_response(answer),
        ]
        expected_usage = sum(sum(response.usage.values()) for response in replies)
        client = MockAPIClient(replies)
        with patch("codetrail.core.agent.APIClient", return_value=client):
            row = await run_trial(task, settings, variant=variant, fixed=fixed, live=True)
        assert row["status"] == "passed" and row["context"]["final_log_rereads"] == 1
        assert row["context"]["reads"] == 1
        assert row["context"]["total"] == row["tokens"] == expected_usage
        assert (client.requests[0]["system"] == SUMMARY_PROMPT) == summarize
        assert row["context"]["summaries"] == int(summarize)
        assert fixed.state.to_dict() == original
        if not summarize:
            assert client.requests[0]["messages"][:-1] == original["messages"]


async def test_future_input_and_answer_stay_out_of_summary(settings):
    """摘要只接触检查点之前的原文，摘要异常仍中断并计入已经产生的请求用量。"""
    task = Task(
        id="future", kind="answer", files={}, prompt="最后提交", expected={"key": "验收值"},
        history=(Exchange("x" * 3000), Exchange("等待", compact=True), Exchange("后续更正")),
    )
    settings.compact_keep_recent = 2
    fixed = await prepare_history(task, settings)
    bad = make_text_response("incomplete")
    bad.stop_reason = "max_tokens"
    client = MockAPIClient([bad])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="summary-quotes", fixed=fixed, live=True)
    assert row["status"] == "failed" and row["reason"] == "summary_failed"
    assert row["context"]["total"] == row["context"]["summary_total"] == 15
    assert client.call_count == 1 and row["functional_passed"] is None
    for text in ("后续更正", "最后提交", "验收值"):
        assert text not in str(fixed.state.messages) + str(client.requests)
