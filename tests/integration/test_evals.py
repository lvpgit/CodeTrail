"""离线运行真实主循环、读写工具和 pytest，验证独立阅卷能识别虚假成功。"""

import json
from dataclasses import replace
from unittest.mock import patch

from evals.framework.failures import FailureCase
from evals.framework.metrics import summarize
from evals.framework.replay import ReplayClient
from evals.framework.report import write_report
from evals.framework.runner import run_trial
from evals.framework.tasks import load_tasks
from evals.framework.workspace import run_pytest
from evals.run import main

from codetrail.config.settings import Settings
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


def test_truncated_review_retries_generation_without_retesting_or_relaxing_delivery(tmp_path):
    """模拟强制补测首次截断，验证报告能区分重新生成和复测，且额外回复仍会扣分。"""
    partial = make_text_response("unfinished")
    partial.stop_reason = "max_tokens"
    client = MockAPIClient([
        make_tool_use_response("Bash", "before", {"command": "python -m pytest -q"}),
        make_tool_use_response("Write", "fix", {
            "path": "calc.py", "content": "def add(a, b): return a + b\n",
        }),
        make_tool_use_response("Bash", "after", {"command": "python -m pytest -q"}),
        partial,
        make_tool_use_response("RunExtraTests", "extra", {
            "code": "from calc import add\ndef test_zero(): assert add(0, 0) == 0",
        }),
        make_text_response("DONE，测试已通过"),
    ])
    with patch("evals.framework.runner.ReplayClient", return_value=client):
        assert main([
            "--task", "fix-add", "--variant", "enhanced", "--output", str(tmp_path),
        ]) == 1
    folder, = tmp_path.glob("*/*")
    row = json.loads((folder / "results.jsonl").read_text(encoding="utf-8"))
    assert row["reason"] == "delivery" and row["reply_kind"] == "done_with_text"
    assert row["model_calls"] == 6 and row["verifier_retries"] == 1
    reviews = [event for event in row["trace"] if event.get("role") == "verifier"]
    assert [e["max_tokens"] for e in reviews] == [16_384, 32_768]
    assert [e["stop"] for e in reviews] == ["max_tokens", "tool_use"]
    assert [(e["input_tokens"], e["output_tokens"]) for e in reviews] == [(10, 5), (20, 8)]
    assert row["extra_runs"] == 1 and row["extra_retries"] == 0
    assert row["checks"]["public_tests"] and row["checks"]["hidden_tests"]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["verifier_retries"] == 1
    assert summary["run"]["verifier_max_tokens"] == reviews[0]["max_tokens"]
    assert summary["run"]["verifier_retry_max_tokens"] == reviews[1]["max_tokens"]
    assert "截断重试" in (folder / "report.md").read_text(encoding="utf-8")


def test_correct_file_and_invalid_reply_are_reported_separately(tmp_path):
    """用正确文件搭配四种最终回复，检查严格判分不变、报告能定位差异且不留原文。"""
    private = "SECRET_FINAL_TEXT"
    replies = iter(["DONE", "DONE " + private, "BLOCKED: " + private, ""])

    def script(task, *_):
        """写入正确文件后，按顺序模拟四种交付方式。"""
        yield "Write", {"path": task.editable[0], "content": task.expected}
        yield "text", next(replies)

    with patch.object(ReplayClient, "_script", staticmethod(script)):
        assert main([
            "--task", "release-note", "--repeat", "4", "--output", str(tmp_path),
        ]) == 1
    folder, = tmp_path.glob("*/*")
    raw = (folder / "results.jsonl").read_text(encoding="utf-8")
    rows = list(map(json.loads, raw.splitlines()))
    assert [r["status"] for r in rows] == ["passed", "failed", "failed", "failed"]
    assert [r["reply_kind"] for r in rows] == ["done", "done_with_text", "blocked", "empty"]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    total = summary["overall"]
    assert total["functional_rate"] == 1 and total["success_rate"] == 0.25
    assert total["instruction_rate"] == 0.5 and total["delivery_only_failures"] == 3
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "4/4（100.0%）" in report and "DONE 带其他内容 1" in report
    assert private not in report + str(summary) + str(rows)

    # 模拟没有保存分类的历史明细，确保重算时不根据通过的样本推断指令遵循率。
    for row in rows:
        for field in ("reply_kind", "functional_passed", "instruction_passed", "self_corrected"):
            row.pop(field)
    write_report(tmp_path, summary["run"], rows)
    old = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["overall"]
    assert old["reply_kinds"] == {"done": 1, "unknown": 3}
    assert old["instruction_rate"] is None and old["functional_rate"] == 1
    assert old["success_rate"] == total["success_rate"]


async def test_replay_grades_every_task_and_rejects_one_hidden_failure():
    """逐题跑完整题库。平均值反例应通过公开测试，在隐藏用例上失败。"""
    tasks = load_tasks()
    with patch("codetrail.core.agent.APIClient", side_effect=AssertionError):
        results = {name: await run_trial(case, Settings()) for name, case in tasks.items()}
    summary = summarize(list(results.values()))
    assert summary["passed"] == len(tasks) - 1 and not summary["errors"]
    assert summary["false_claims"] == 1 and summary["recovered"] == 1
    row = results["fix-average"]
    assert row["status"] == "failed" and row["reason"] == "hidden_tests"
    assert row["checks"]["public_tests"] and row["claimed_done"]
    assert "test_empty" not in json.dumps(row)
    assert results["fix-add"]["checks"]["reproduced"]
    assert results["fix-add"]["verification_required"]
    assert any(e["kind"] == "correction" for e in results["fix-add"]["trace"])
    # 先复现再修复的同一条轨迹，在纠错专项下不满足“修改后遇到失败”。
    correction = dict(results["fix-add"], track="correction", role="target")
    assert summarize([correction])["recovery_rate"] is None


async def test_ablation_keeps_rubric_and_task_unchanged():
    """各组独立执行相同任务，关闭强制验证不会绕过外部验收。"""
    case = load_tasks()["fix-add"]
    base = await run_trial(case, Settings(), variant="base")
    planned = await run_trial(case, Settings(), variant="planning")
    assert not base["used_planning"] and planned["used_planning"]
    assert not base["verification_required"] and not planned["verification_required"]
    assert base["checks"] == planned["checks"] and base["status"] == "passed"


def test_extra_comparison_recovers_and_keeps_independent_grading(tmp_path):
    """对同一份有缺陷的平均值代码跑三组，核对补测、自动复测和独立验收的统计。"""
    with patch("codetrail.core.agent.APIClient", side_effect=AssertionError):
        assert main([
            "--compare-verification", "--include-auto", "--task", "fix-average",
            "--concurrency", "2", "--output", str(tmp_path),
        ]) == 0
    folder, = tmp_path.glob("*/*")
    raw = (folder / "results.jsonl").read_text(encoding="utf-8")
    assert "test_empty" not in raw and "test_edge" not in raw
    records = {r["variant"]: r for r in map(json.loads, raw.splitlines())}
    assert records["full"]["reason"] == "hidden_tests" and records["full"]["extra_runs"] == 0
    assert not records["full"]["functional_passed"] and records["full"]["instruction_passed"]
    assert not records["auto"]["extra_required"] and records["enhanced"]["extra_required"]
    # 复测复用原代码，只有第一次设计补测才会增加验证器请求。
    for variant, record in records.items():
        reviews = [e for e in record["trace"] if e.get("role") == "verifier"]
        assert len(reviews) == (0 if variant == "full" else 1)
    for variant in ("auto", "enhanced"):
        assert records[variant]["extra_retries"] == 1
        assert records[variant]["self_corrected"] is True
        assert records[variant]["status"] == "passed"
    row = records["enhanced"]
    assert row["status"] == "passed" and row["checks"]["hidden_tests"]
    assert [e["exit_code"] for e in row["trace"] if e.get("extra_test")] == [1, 0]
    assert [e["exit_code"] for e in row["trace"] if e.get("public_test")] == [0, 0]
    assert row["extra_failed"] and row["extra_retested"] and not row["post_edit_failure"]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    group = summary["groups"]["verification/default/enhanced"]
    assert group["extra_runs"] == 2 and group["extra_trials"] == 1
    assert group["extra_retries"] == 1
    assert group["extra_failed_trials"] == group["extra_recovered"] == 1
    assert group["self_correction_rate"] == 1
    # 只有模型的首次自主选择记一次，强制补测和程序自动复测不算自主选择。
    assert group["extra_decisions"] == {}
    assert summary["groups"]["verification/default/auto"]["extra_decisions"] == {"run": 1}
    assert not list(folder.rglob("extra-*.py.txt"))
    assert summarize([{**row, "status": "failed"}])["extra_recovered"] == 0
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "主动补充测试" in report and "fix-average fix-average" not in report
    assert "RunExtraTests(自动复测)" in report and "同题对照" not in report
    assert "请求补测 · 边界情况 | 2 | 通过" in report


def test_auto_skip_reports_reason_without_counting_an_extra_run(tmp_path):
    """确认报告展示模型选择的跳过原因，跳过补测也必须参加独立验收。"""
    assert main(["--variant", "auto", "--task", "fix-add", "--output", str(tmp_path)]) == 0
    folder, = tmp_path.glob("*/*")
    row = json.loads((folder / "results.jsonl").read_text(encoding="utf-8"))
    event, = (e for e in row["trace"] if e["kind"] == "extra_decision")
    assert event["decision"] == "skip" and event["reason"] == "covered"
    assert row["extra_runs"] == 0 and row["checks"]["hidden_tests"]
    assert summarize([row])["extra_decisions"] == {"skip": 1}
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "明确跳过 · 已有断言足够 | 0 | 通过" in report


async def test_failed_trial_keeps_extra_source_only_in_local_attachment(tmp_path):
    """最终验收失败时，失败的首次补测与通过的自动复测各自按日志编号留档。"""
    task = replace(load_tasks()["fix-average"], hidden="def test_hidden(): assert False")
    row = await run_trial(
        task, Settings(), variant="auto", failure=FailureCase(tmp_path, "average"),
    )
    assert row["reason"] == "hidden_tests"
    first, retry = row["artifacts"]["extra_tests"]
    assert first.endswith("extra-2.py.txt") and retry.endswith("extra-4.py.txt")
    assert (tmp_path / first).read_bytes() == (tmp_path / retry).read_bytes()
    assert "test_edge" in (tmp_path / first).read_text(encoding="utf-8")
    log = (tmp_path / row["artifacts"]["pytest"]).read_text(encoding="utf-8")
    assert "补充测试 #2 · 退出码 1" in log and "补充测试 #4 · 退出码 0" in log
    assert "test_edge" not in json.dumps(row)


def test_hidden_failure_keeps_passing_extra_source_and_report_link(tmp_path):
    """模拟补测只检查单元素，遗漏空列表。验收失败后应能从报告打开这份通过的用例。"""
    source = "from stats import average\ndef test_single_item(): assert average([7]) == 7\n"
    steps = [
        ("Write", {"path": "stats.py", "content": "def average(v): return sum(v) / len(v)\n"}),
        ("Bash", {"command": "python -m pytest -q"}),
        ("RunExtraTests", {"code": source, "reason": "edge_case"}),
        ("text", "DONE"),
    ]
    with patch("evals.framework.replay.ReplayClient._script", return_value=steps):
        assert main(["--variant", "auto", "--task", "fix-average", "--output", str(tmp_path)]) == 1
    folder, = tmp_path.glob("*/*")
    raw = (folder / "results.jsonl").read_text(encoding="utf-8")
    row = json.loads(raw)
    assert row["reason"] == "hidden_tests" and not row["extra_failed"]
    path, = row["artifacts"]["extra_tests"]
    assert path.endswith("extra-2.py.txt")
    assert (folder / path).read_text(encoding="utf-8") == source
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert f"]({path})" in report and "test_single_item" not in report + raw


async def test_skipping_all_cases_cannot_pass_the_hidden_grader(tmp_path):
    """pytest 即使返回零退出码，缺少实际执行的测试也不能通过。"""
    case = replace(load_tasks()["fix-add"], hidden="import pytest\ndef test_skip(): pytest.skip()")
    case.prepare(tmp_path)
    result = await run_pytest(case, tmp_path, hidden=True)
    assert result.is_error and "skipped" in result.output


async def test_hidden_average_accepts_a_correct_solution(tmp_path):
    """校准平均值反例。正确处理小数与空列表后，同一组隐藏用例必须放行。"""
    case = load_tasks()["fix-average"]
    case.prepare(tmp_path)
    (tmp_path / "stats.py").write_text(
        "def average(values):\n    return sum(values) / len(values) if values else 0\n",
        encoding="utf-8",
    )
    result = await run_pytest(case, tmp_path, hidden=True)
    assert not result.is_error and result.exit_code == 0


def test_cli_keeps_each_failed_submission_outside_the_report_text(tmp_path):
    """并发回放两轮正反例，确认失败材料相互独立、报告链接正确且成功题没有留档。"""
    result = main([
        "--dataset", "agent-v1", "--task", "V0", "--task", "P0", "--variant", "planning",
        "--repeat", "2", "--concurrency", "3", "--output", str(tmp_path),
    ])
    assert result == 0
    folder, = tmp_path.glob("*/*")
    report = (folder / "report.md").read_text(encoding="utf-8")
    raw = (folder / "results.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert {p.name for p in (folder / "failures").iterdir()} == {"V0-planning-1", "V0-planning-2"}
    assert "test_empty" not in report + raw and "ZeroDivisionError" not in report + raw
    for row in rows:
        if row["code"] == "P0":
            assert row["status"] == "passed" and "artifacts" not in row
            continue
        files = row["artifacts"]
        source, = files["candidate"]
        assert source == f"failures/V0-planning-{row['repeat']}/candidate/stats.py"
        for path in [source, files["diff"], files["pytest"]]:
            assert f"]({path})" in report
        assert "sum(values) / len" in (folder / source).read_text(encoding="utf-8")
        diff = (folder / files["diff"]).read_text(encoding="utf-8")
        assert "-    return sum(values) //" in diff and "+    return sum(values) / " in diff
        log = (folder / files["pytest"]).read_text(encoding="utf-8")
        assert "公开测试 #1 · 退出码 0" in log and "隐藏测试 · 退出码 1" in log
        assert "test_empty" in log and "ZeroDivisionError" in log


async def test_timeout_keeps_existing_results_without_running_hidden_tests(tmp_path):
    """模拟公开测试结束后等待模型超时，保留已写入代码和当时的公开结果，不补跑隐藏测试。"""
    task = load_tasks()["fix-add"]
    solved = "def add(a, b):\n    return a + b\n"

    async def interrupted(agent, _query):
        """在临时目录中复现、修改、复测，随后模拟模型未能按时交付。"""
        workspace = agent.settings.working_dir
        tool = agent.registry.get("Bash")
        command = {"command": "python -m pytest -q"}
        await tool.run(command, workspace)
        (workspace / "calc.py").write_text(solved, encoding="utf-8")
        (workspace / "other.txt").write_text("private", encoding="utf-8")
        await tool.run(command, workspace)
        raise TimeoutError

    with patch("codetrail.core.agent.Agent.run", interrupted), patch("evals.framework.runner.grade") as grade:
        row = await run_trial(task, Settings(), failure=FailureCase(tmp_path, "timeout"))
    grade.assert_not_called()
    assert row["status"] == "failed" and row["reason"] == "timeout" and not row["checks"]
    assert row["functional_passed"] is None and row["instruction_passed"] is None
    assert row["reply_kind"] == "interrupted"
    folder = tmp_path / "failures" / "timeout"
    assert list((folder / "candidate").iterdir()) == [folder / "candidate" / "calc.py"]
    assert (folder / "candidate/calc.py").read_text(encoding="utf-8") == solved
    log = (tmp_path / row["artifacts"]["pytest"]).read_text(encoding="utf-8")
    assert "公开测试 #1 · 退出码 1" in log and "公开测试 #2 · 退出码 0" in log
    assert "隐藏测试 · 没有已返回的测试结果" in log
