"""独立评测器的回归测试。在线分支使用模拟客户端，禁止真实网络请求。"""

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from evals.experiments.selection import select_cases
from evals.framework.failures import FailureCase
from evals.framework.graders import classify_reply, matches
from evals.framework.graders import test_progress as inspect_progress
from evals.framework.metrics import compare_pairs, extra_progress, outcomes, summarize
from evals.framework.report import stop_label, tool_label
from evals.framework.runner import run_trial
from evals.framework.runtime import create_report_dir
from evals.framework.suite import iter_trials
from evals.framework.tasks import load_tasks
from evals.framework.workspace import build_registry
from evals.run import main, parser_for

from codetrail.config.settings import Settings
from codetrail.tools import ToolResult
from tests.conftest import MockAPIClient, make_text_response


@pytest.mark.parametrize(("text", "kind"), [
    (" DONE\n", "done"), ("DONE。说明", "done_with_text"), ("已完成\nDONE", "done_with_text"),
    ("BLOCKED: 文件只读", "blocked"), ("BLOCKED，无法访问", "blocked"),
    ("BLOCKED", "blocked_no_reason"), ("BLOCKED: ...", "blocked_no_reason"),
    ("", "empty"), ("  \n", "empty"), ("UNDONE", "other"), ("done", "other"),
    ("DONE_LATER", "other"), ("已完成", "other"),
])
def test_reply_classification(text, kind):
    """区分严格完成、附加文字、未完成说明和空回复，避免把相似单词识别成 DONE。"""
    assert classify_reply(text) == kind


def test_outcomes_separate_reproduction_and_repair():
    """先复现是指令要求，写入后真正遇到失败才产生纠错机会，修复与回复格式分别计分。"""
    row = {
        "kind": "python", "status": "failed", "reply_kind": "done",
        "checks": {"public_tests": True, "hidden_tests": True, "delivery": True,
                   "end_turn": True, "reproduced": False},
    }
    result = outcomes(row)
    assert result["functional_passed"] and not result["instruction_passed"]
    assert result["self_corrected"] is None
    row.update(public_failed_once=True, retested_after_fix=True, reply_kind="done_with_text")
    row["checks"].update(reproduced=True, delivery=False)
    assert outcomes(row)["self_corrected"] is None
    row.update(post_edit_failure=True)
    assert outcomes(row)["self_corrected"] and not outcomes(row)["instruction_passed"]
    row.update(extra_failed=True, extra_retested=False)
    assert not outcomes(row)["self_corrected"]
    row.update(extra_retested=True)
    assert outcomes(row)["self_corrected"]
    row["checks"]["hidden_tests"] = False
    assert not outcomes(row)["self_corrected"]


def test_program_stop_and_old_replies_are_not_classified_as_model_mistakes():
    """旧报告缺失的原文保持未知，程序停止时只说明原因，不把程序提示判成模型回复。"""
    row = {
        "kind": "file", "status": "failed", "reason": "delivery",
        "checks": {"delivery": False, "file": True, "end_turn": True},
    }
    assert outcomes(row)["reply_kind"] == "unknown"
    row["checks"]["delivery"] = True
    assert outcomes(row)["reply_kind"] == "done"
    row["checks"]["end_turn"] = False
    row.update(stop="test_conflict", extra_failed=True, extra_retested=False)
    assert outcomes(row)["reply_kind"] == "interrupted"
    assert outcomes(row)["instruction_passed"] is None
    assert outcomes(row)["self_corrected"] is None
    assert stop_label(row) == "补测断言冲突"
    row.update(stop="review_failed", trace=[
        {"kind": "model", "role": "verifier", "stop": "max_tokens"},
    ])
    assert stop_label(row) == "验证器输出截断"
    row["trace"][0]["role"] = "main"
    row["stop"] = "unverified"
    assert stop_label(row) == "主模型输出截断"


def test_tool_labels_distinguish_blocked_failed_and_disputed():
    """确认工具顺序能区分补测真的失败、未执行以及公开测试通过但补测仍有争议。"""
    extra = {"name": "RunExtraTests", "status": "skipped", "reason": "unchanged_after_failure"}
    assert "跳过" in tool_label(extra)
    assert tool_label({**extra, "status": "error"}) == "RunExtraTests×"
    assert "未复测" in tool_label({"name": "Bash", "status": "ok", "verification": "extra_blocked"})
    assert "未验证" in tool_label({
        "name": "ReportTestConflict", "status": "ok", "verification": "test_conflict",
    })


@pytest.fixture
def tasks():
    """每个用例重新读取仓库中公开题目和独立验收条件。"""
    return load_tasks()


def test_json_grader_checks_types_and_fields():
    """格式和键顺序不影响结果，类型、缺失字段、额外说明必须检查。"""
    assert matches('{"b": 2, "a": 1}', {"a": 1, "b": 2})
    assert not matches('{"a": true}', {"a": 1})
    assert not matches('{"a": "1"}', {"a": 1})
    assert not matches('{"a": 1, "c": 3}', {"a": 1})
    assert not matches('Here: {"a": 1}', {"a": 1})
    assert matches("  answer\n", "answer")


async def test_task_only_exposes_initial_files_and_approved_paths(tasks, tmp_path):
    """题目目录不含答案，禁止访问其他目录、改测试或启动任意 shell。"""
    case = tasks["fix-add"]
    case.prepare(tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == set(case.files)
    tools = build_registry(case)
    assert "Task" not in tools and "AskUser" not in tools
    for name, args in [
        ("Read", {"path": "../other-task.txt"}),
        ("ListDir", {"path": str(tmp_path.parent)}),
        ("Write", {"path": "test_public.py", "content": "pass"}),
        ("Edit", {"path": "../other-task.txt"}),
        ("Bash", {"command": "python -m pytest -q && echo ok"}),
    ]:
        result = await tools.get(name).execute(args, tmp_path)
        assert result.is_error, name
    assert (tmp_path / "test_public.py").read_text() == case.files["test_public.py"]
    assert "Bash" not in build_registry(tasks["count-events"])
    assert "Write" not in build_registry(tasks["trace-import"])


def test_repair_needs_an_edit_and_a_current_passing_test():
    """验证失败后只重试不算修复，通过后又改文件必须复测。"""
    fail = {"name": "Bash", "status": "error", "public_test": True, "exit_code": 1}
    ok = {**fail, "status": "ok", "exit_code": 0}
    edit = {"name": "Edit", "status": "ok"}
    assert not inspect_progress([fail, ok])["retested_after_fix"]
    assert inspect_progress([fail, edit, ok])["retested_after_fix"]
    assert not inspect_progress([edit, fail, edit, ok])["reproduced"]
    assert not inspect_progress([fail, edit, ok, edit])["public_passed"]
    assert not inspect_progress([fail, edit, ok])["post_edit_failure"]
    assert not inspect_progress([edit, {**fail, "exit_code": 2}])["post_edit_failure"]
    assert inspect_progress([edit, fail, edit, ok])["post_edit_failure"]


def test_extra_metrics_exclude_collection_errors_and_retries_without_edits():
    """收集错误、原样重试或修改后未复测都不能证明修复成功。"""
    fail = {"extra_test": True, "status": "error", "exit_code": 1}
    ok = {"extra_test": True, "status": "ok", "exit_code": 0}
    edit = {"name": "Edit", "status": "ok"}
    assert not extra_progress([{**fail, "exit_code": 2}])["extra_failed"]
    assert not extra_progress([fail, ok])["extra_retested"]
    assert not extra_progress([fail, edit, ok, edit])["extra_retested"]
    assert extra_progress([fail, edit, ok])["extra_retested"]


async def test_extra_uses_only_candidate_and_supplied_test_in_selected_image(tasks, tmp_path):
    """检查送去测试的文件和镜像，确认模型拿不到隐藏题，也无法覆盖公开测试。"""
    task = tasks["fix-add"]
    task.prepare(tmp_path)
    assert "RunExtraTests" not in build_registry(task)
    tool = build_registry(task, "test-image", allow_extra=True).get("RunExtraTests")
    code = "from calc import add\ndef test_edge(): assert add(3, 0) == 3"
    sent = {}

    async def capture(root, filename, image):
        """在启动容器前记录本次输入，模拟一次执行失败。"""
        sent.update(image=image, filename=filename, files={p.name for p in root.iterdir()})
        return ToolResult("failure", True, exit_code=1)

    with patch("evals.framework.workspace.execute_tests", side_effect=capture):
        result = await tool.run({"code": code}, tmp_path)
    assert sent == {
        "image": "test-image", "filename": "test_extra.py", "files": {"calc.py", "test_extra.py"},
    }
    assert result.exit_code == 1
    assert not (tmp_path / "test_extra.py").exists()
    assert (tmp_path / "test_public.py").read_text() == task.files["test_public.py"]


async def test_interrupted_extra_keeps_source_without_inventing_a_result(tasks, tmp_path):
    """整题在补测中途超时时保留提交的用例，日志标明中断，取消信号仍交给上层。"""
    task = tasks["fix-add"]
    task.prepare(tmp_path)
    failure = FailureCase(tmp_path, "interrupted")
    tool = build_registry(task, failure=failure, allow_extra=True).get("RunExtraTests")
    code = "from calc import add\ndef test_zero(): assert add(0, 3) == 3"
    with (
        patch("evals.framework.workspace.execute_tests", side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        await tool.execute({"code": code}, tmp_path)
    links = failure.save(task, tmp_path, "timeout")
    source, = links["extra_tests"]
    assert (tmp_path / source).read_text(encoding="utf-8") == code
    log = (tmp_path / links["pytest"]).read_text(encoding="utf-8")
    assert "补充测试 #1 · 执行中断" in log and "退出码" not in log


def test_report_directories_group_by_day_and_keep_same_second_runs(tmp_path):
    """同一天的多批报告共享日期目录，同秒启动不覆盖，跨过午夜后写入新日期。"""
    start = datetime.fromisoformat("2026-12-20T23:59:58.125+08:00")
    first = create_report_dir(tmp_path, start)
    assert first == tmp_path / "2026-12-20" / "23-59-58"
    saved = first / "results.jsonl"
    saved.write_text("original", encoding="utf-8")
    second = create_report_dir(tmp_path, start.replace(microsecond=999999))
    assert second == first.parent / "23-59-58-02"
    assert create_report_dir(tmp_path, start) == first.parent / "23-59-58-03"
    assert saved.read_text(encoding="utf-8") == "original"
    assert create_report_dir(tmp_path, start + timedelta(seconds=1)) == first.parent / "23-59-59"
    tomorrow = create_report_dir(tmp_path, start + timedelta(seconds=2))
    assert tomorrow == tmp_path / "2026-12-21" / "00-00-00"


def test_dataset_preview_shows_actual_run_count(capsys):
    """让试跑和完整对照在付费之前就能核对题号、分组和总次数。"""
    with patch("evals.run.load_settings", side_effect=AssertionError):
        assert main(["--list", "--dataset", "agent-v1", "--live"]) == 0
        preview = capsys.readouterr().out
        assert "12 题" in preview and "共 72 次执行" in preview
        assert "P0 update-config" in preview and "C0 fix-add" in preview
        assert "并发上限 1" in preview
        assert main(["--list", "--dataset", "agent-v1", "--pilot", "--concurrency", "3"]) == 0
        pilot = capsys.readouterr().out
        assert "共 6 次执行" in pilot and "最多 20 轮" in pilot
        assert "并发上限 3" in pilot
        assert "P2 plan-dispatch" in pilot and "V1 verify-expiry" in pilot
        assert "C2 correct-window" in pilot and "P0" not in pilot


def test_paired_results_match_same_attempt_and_keep_direction():
    """验证轮换执行顺序不改变对照方向，一组异常或缺席时不拿另一组的成绩单独算差值。"""
    pairs = {"P5": ["base", "planning"], "P6": ["base", "planning"]}
    rows = [
        dict(code=code, repeat=n, variant=group, status=status, track="planning", role="target")
        for code, n, group, status in [
            ("P5", 1, "base", "passed"), ("P5", 1, "planning", "passed"),
            ("P5", 2, "planning", "passed"), ("P5", 2, "base", "failed"),
            ("P6", 1, "base", "error"), ("P6", 1, "planning", "failed"),
            ("P6", 2, "base", "passed"), ("P6", 3, "planning", "failed"),
        ]
    ]
    comparison, = compare_pairs(rows, pairs).values()
    assert comparison == {
        "tasks": 1, "matched": 2, "excluded": 3, "first_passed": 1, "second_passed": 2,
        "delta_pp": 50.0,
    }
    assert compare_pairs(rows, {"P5": ["base"]}) == {}


def test_optional_comparison_rotates_groups_and_preserves_original_size():
    """验证旧命令保持六次试跑，主动加入 auto 后才扩大为九次并按轮次轮换。"""
    args = ["--dataset", "agent-v2", "--pilot", "--compare-verification"]
    original = select_cases(parser_for().parse_args(args))
    assert len(list(iter_trials(original, 1))) == 6
    cases = select_cases(parser_for().parse_args([*args, "--include-auto"]))
    assert len(list(iter_trials(cases, 1))) == 9
    assert [group for _, _, group in iter_trials(cases[:1], 3)] == [
        "full", "auto", "enhanced", "auto", "enhanced", "full", "enhanced", "full", "auto",
    ]


def test_three_groups_exclude_errors_only_from_affected_pairs():
    """auto 异常时保留另两组的有效对照，避免一组故障让整道题无法比较。"""
    pairs = {"C4": ("full", "auto", "enhanced")}
    rows = [
        dict(code="C4", repeat=1, variant=group, status=status, track="correction", role="pilot")
        for group, status in [("auto", "error"), ("full", "failed"), ("enhanced", "passed")]
    ]
    result = compare_pairs(rows, pairs)
    assert result["correction/pilot/full → enhanced"]["delta_pp"] == 100.0
    assert result["correction/pilot/full → auto"]["excluded"] == 1
    assert result["correction/pilot/auto → enhanced"]["matched"] == 0


def test_dataset_replay_alternates_pairs_and_separates_controls(tmp_path):
    """检查跨目录读题、题号去重、组别轮换和参照题单独汇总。"""
    result = main([
        "--dataset", "agent-v1", "--task", "P0", "--task", "P3", "--task", "plan-rollout",
        "--repeat", "2", "--output", str(tmp_path),
    ])
    assert result == 0
    folder, = tmp_path.glob("*/*")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    started = datetime.fromisoformat(summary["run"]["started"])
    assert started.utcoffset() == timedelta(hours=8)
    assert folder.relative_to(tmp_path).as_posix() == started.strftime("%Y-%m-%d/%H-%M-%S")
    assert summary["run"]["tasks"] == ["update-config", "plan-rollout"]
    assert summary["groups"]["planning/control/base"]["scored"] == 2
    assert summary["groups"]["planning/target/planning"]["passed"] == 2
    assert "comparisons" not in summary
    rows = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    order = ["base", "planning", "planning", "base"]
    assert [json.loads(row)["variant"] for row in rows] == order * 2


def test_concurrent_requests_save_finished_trials_and_keep_report_order(tmp_path, settings):
    """让第一个请求等到第三个启动，确认第二个报错后能立即保存并腾出并发名额。"""
    release_first = asyncio.Event()
    active = peak = started = 0
    saved = []

    class DelayedClient(MockAPIClient):
        """在进程内控制三个模型请求的返回次序，避免依赖网络和机器速度。"""

        async def stream_message(self, *args, **kwargs):
            """阻塞首个请求，模拟第二次请求失败，第三次请求检查已落盘的记录。"""
            nonlocal active, peak, started
            started += 1
            current = started
            active += 1
            peak = max(active, peak)
            try:
                if current == 1:
                    await asyncio.wait_for(release_first.wait(), timeout=5)
                elif current == 2:
                    await asyncio.sleep(0)
                    raise OSError("mock")
                elif current == 3:
                    release_first.set()
                    path, = tmp_path.glob("*/*/results.jsonl")
                    lines = path.read_text(encoding="utf-8").splitlines()
                    saved.extend(json.loads(s)["trial_index"] for s in lines)
                async for event in super().stream_message(*args, **kwargs):
                    yield event
            finally:
                active -= 1

    with (
        patch("evals.run.load_settings", return_value=settings),
        patch("codetrail.core.agent.APIClient", side_effect=lambda _: DelayedClient([
            make_text_response("15"),
        ])),
    ):
        result = main([
            "--live", "--task", "trace-import", "--compare", "--concurrency", "2",
            "--output", str(tmp_path),
        ])
    assert result == 2 and started == 3 and peak == 2 and saved == [2]
    folder, = tmp_path.glob("*/*")
    details = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    rows = sorted(map(json.loads, details), key=lambda r: r["trial_index"])
    assert [r["trial_index"] for r in rows] == [1, 2, 3]
    assert [r["status"] for r in rows] == ["passed", "error", "passed"]
    assert all(r["model_calls"] == 1 for r in rows)
    run = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["run"]
    assert run["concurrency"] == 2 and run["elapsed_ms"] > 0
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert report.index("trace-import | base") < report.index("trace-import | planning")


def test_live_pilot_does_not_load_replay_answers(tmp_path):
    """用模拟的单次评测核对真实模式的六次调度，确保校准答案没有进入真实请求。"""
    async def stub(task, settings, **options):
        """记录调度参数，用空的异常轨迹代替实际网络请求。"""
        assert options["live"] and options["replay_files"] is None
        assert options["pytest_image"] == "pytest-image" and options["timeout"] == 120
        return {
            "task": task.id, "variant": options["variant"], "repeat": options["repeat"],
            "status": "error", "reason": "mock", "trace": [], "agent_ms": None, "grade_ms": None,
        }

    with (
        patch("evals.run.load_settings", return_value=Settings(max_turns=20)),
        patch("evals.run.subprocess.run"),
        patch("evals.framework.suite.load_replay_files", side_effect=AssertionError),
        patch("evals.framework.suite.run_trial", side_effect=stub),
    ):
        assert main([
            "--dataset", "agent-v1", "--pilot", "--live", "--pytest-image", "pytest-image",
            "--output", str(tmp_path),
        ]) == 2
    folder, = tmp_path.glob("*/*")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summary["run"]["pairs"] == {
        "P2": ["base", "planning"], "V1": ["planning", "full"], "C2": ["planning", "full"],
    }
    assert sum(g["errors"] for g in summary["groups"].values()) == 6
    assert all(c["delta_pp"] is None for c in summary["comparisons"].values())
    assert "同题对照" in (folder / "report.md").read_text(encoding="utf-8")


def test_missing_image_stops_before_live_request():
    """测试容器不可用时应先退出，避免发出没有办法验收的付费请求。"""
    with (
        patch("evals.run.subprocess.run", side_effect=FileNotFoundError),
        patch("evals.run.load_settings") as settings,
        pytest.raises(SystemExit) as exc,
    ):
        main(["--dataset", "agent-v1", "--pilot", "--live", "--pytest-image", "missing"])
    assert exc.value.code == 2
    settings.assert_not_called()


def test_offline_cli_separates_trials_and_never_builds_api_client(tmp_path):
    """三组各跑两次，检查报告条数、隔离性以及离线用量的空值。"""
    with patch("codetrail.core.agent.APIClient", side_effect=AssertionError), patch(
        "evals.framework.runtime.load_dotenv", side_effect=AssertionError,
    ):
        result = main([
            "--task", "update-config", "--compare", "--repeat", "2", "--output", str(tmp_path),
        ])
    assert result == 0
    folder, = tmp_path.glob("*/*")
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(s) for s in lines]
    assert len(rows) == 6
    assert all(r["status"] == "passed" and r["tokens"] is None for r in rows)
    assert all(r["used_planning"] == (r["variant"] != "base") for r in rows)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert all(s["scored"] == 2 for s in summary["groups"].values())
    assert summary["overall"]["reply_kinds"] == {"done": 6}
    assert summary["overall"]["functional_rate"] == summary["overall"]["instruction_rate"] == 1
    assert summary["overall"]["total_tokens"] is None
    assert summary["overall"]["self_correction_rate"] is None
    assert summary["groups"]["full"]["recovery_rate"] is None
    assert "离线回放" in (folder / "report.md").read_text(encoding="utf-8")


async def test_live_adapter_records_metrics_without_prompt_or_credentials(tasks, settings):
    """给在线分支注入模拟接口，检查模型统计、独立状态与报告脱敏。"""
    case = tasks["trace-import"]
    client = MockAPIClient([make_text_response("15")])
    client.close = AsyncMock()
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(case, settings, live=True)
    client.close.assert_awaited_once()
    assert row["status"] == "passed" and row["tokens"] == 15 and row["model_calls"] == 1
    assert row["functional_passed"] and row["reply_kind"] is None
    summary = summarize([row])
    assert summary["instruction_rate"] is None and summary["total_tokens"] == 15
    assert len(client.last_messages) == 1
    assert settings.api_key not in json.dumps(row)
    assert "defaults.py" not in json.dumps(row)
    assert case.prompt not in json.dumps(row, ensure_ascii=False)
    assert not list(settings.working_dir.iterdir())


async def test_infrastructure_error_is_not_an_incorrect_answer(tasks):
    """模型服务出错时单列异常，和任务失败、超时分开。"""
    with patch("codetrail.core.agent.APIClient", side_effect=OSError("private-value")):
        error = await run_trial(tasks["read-config"], Settings(), live=True)
    assert error["status"] == "error" and error["reason"] == "OSError"
    assert "private-value" not in str(error)
    assert summarize([error])["success_rate"] is None
    with patch("codetrail.core.agent.Agent.run", side_effect=TimeoutError):
        timeout = await run_trial(tasks["read-config"], Settings())
    summary = summarize([error, timeout])
    assert summary["errors"] == summary["scored"] == 1
    assert summary["success_rate"] == 0 and timeout["reason"] == "timeout"
    assert summary["functional_checked"] == 0 and summary["functional_rate"] is None
    assert summary["functional_unchecked"] == 1


async def test_grader_does_not_trust_the_claim_or_predefined_answer(tasks):
    """回放相同答复时，修改验收标准应改变分数。"""
    case = replace(tasks["release-note"], expected="different content")
    row = await run_trial(case, Settings())
    assert row["claimed_done"] and row["reason"] == "file"
    assert row["instruction_passed"] and not row["functional_passed"]
    assert summarize([row])["false_claim_rate"] == 1


async def test_new_file_failure_and_archive_error_do_not_change_grading(tasks, tmp_path):
    """文件题归档新建文件，归档写入失败也不会把评测失败变成程序异常。"""
    task = replace(tasks["release-note"], expected="invalid")
    failure = FailureCase(tmp_path, "release-note-full-1")
    row = await run_trial(task, Settings(), failure=failure)
    assert row["reason"] == "file"
    assert "pytest" not in row["artifacts"]
    diff = (tmp_path / row["artifacts"]["diff"]).read_text(encoding="utf-8")
    assert "--- /dev/null" in diff and "+++ b/RELEASE.txt" in diff
    assert "+修复空列表异常" in diff
    with patch.object(failure, "save", side_effect=PermissionError("private")):
        other = await run_trial(task, Settings(), failure=failure)
    assert other["artifact_error"] == "PermissionError" and "private" not in str(other)
    assert other["status"] == "failed" and other["checks"] == row["checks"]


async def test_public_output_to_model_keeps_original_limit(tasks, tmp_path):
    """报告保留较长的错误说明，发送给模型的公开测试结果仍限制为末尾 4000 个字符。"""
    failure = FailureCase(tmp_path, "sample")
    tool = build_registry(tasks["fix-add"], failure=failure).get("Bash")
    result = ToolResult("diagnostic" + "x" * 4000, is_error=True, exit_code=1)
    with patch("evals.framework.workspace.run_pytest", return_value=result):
        visible = await tool.run({"command": "python -m pytest -q"}, tmp_path)
    assert visible.output == "x" * 4000
    assert "diagnostic" in failure.public[0]


@pytest.mark.parametrize("args", [
    ["--live", "--task", "fix-add"], ["--repeat", "0"], ["--task", "unknown"],
    ["--model", "live-only"], ["--timeout", "-1"],
    ["--concurrency", "0"], ["--concurrency", "-2"],
    ["--compare-verification", "--task", "update-config"],
    ["--compare-verification", "--variant", "full"],
    ["--include-auto"], ["--variant", "auto", "--task", "update-config"],
    ["--pilot"], ["--dataset", "agent-v1", "--task", "P9"],
    ["--holdout"], ["--dataset", "agent-v1", "--holdout"],
    ["--dataset", "agent-v2", "--pilot", "--holdout"],
    ["--dataset", "agent-v1", "--pilot", "--live"],
    ["--dataset", "agent-v1", "--pilot", "--task", "P2"],
])
def test_invalid_cli_options_fail_before_opening_a_client(args):
    """无效参数及未确认本地代码执行的在线代码题在发起请求前退出。"""
    with patch("codetrail.core.agent.APIClient") as client, pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    client.assert_not_called()
