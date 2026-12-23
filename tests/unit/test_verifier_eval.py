"""检查独立验证器评测的模型输入、计分方式和执行隔离，所有在线分支都用模拟客户端。"""

import json
from argparse import Namespace
from unittest.mock import AsyncMock, patch

import pytest
from evals.experiments.verifier.cases import load_pairs
from evals.experiments.verifier.grading import Evidence, read_evidence, verdict
from evals.experiments.verifier.report import summarize
from evals.experiments.verifier.run import main, run_trial

from codetrail.tools import ToolResult
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


@pytest.mark.parametrize(("good", "bad", "expected"), [
    ("passed", "failed", "detected"), ("passed", "passed", "missed"),
    ("failed", "passed", "false_positive"), ("failed", "failed", "false_positive"),
    ("passed", "invalid", "invalid"), ("invalid", "failed", "invalid"),
])
def test_pair_verdict(good, bad, expected):
    """正确版也失败时不能宣称发现了缺陷，两版执行不同用例时不能比较。"""
    left = Evidence(good, ["case"], "")
    assert verdict(left, Evidence(bad, ["case"], "")) == expected
    assert verdict(left, Evidence(bad, ["different"], "")) == "invalid"


@pytest.mark.parametrize(("exit_code", "detail"), [
    (0, "<skipped/>"), (1, "<error/>"), (1, ""), (0, "<failure/>"), (2, "<failure/>"),
])
def test_missing_or_inconsistent_evidence_is_invalid(tmp_path, exit_code, detail):
    """报告缺失、执行异常、退出码与实际用例不一致时，不能将其计入有效补测。"""
    result = ToolResult("log", exit_code=exit_code)
    report = tmp_path / "results.xml"
    assert read_evidence(result, report).status == "invalid"
    report.write_text(f"<testsuite><testcase>{detail}</testcase></testsuite>", encoding="utf-8")
    assert read_evidence(result, report).status == "invalid"


def test_rates_use_all_attempts_and_valid_pairs_separately():
    """无效响应与服务异常拉低有效率，不混入对有效补测的检出和误判统计。"""
    rows = [{"status": s, "tokens": 10, "review_ms": 100}
            for s in ("detected", "missed", "false_positive", "invalid", "error")]
    summary = summarize(rows)
    assert summary["valid_rate"] == 3 / 5 and summary["overall_detection_rate"] == 1 / 5
    assert summary["detection_rate"] == summary["false_positive_rate"] == 1 / 3
    assert summary["tokens"] == 50 and summary["avg_review_ms"] == 100
    assert summarize(rows[-2:])["detection_rate"] is None


def test_preview_and_missing_image_never_request_a_model(capsys):
    """预览只计算请求次数，缺少隔离镜像时拒绝启动在线评测。"""
    with patch("evals.experiments.verifier.run.load_settings", side_effect=AssertionError):
        assert main(["--live", "--list", "--task", "V5", "--task", "V5", "--repeat", "2"]) == 0
        assert "真实模型请求 2 次" in capsys.readouterr().out
        with pytest.raises(SystemExit):
            main(["--live"])


def test_calibration_failure_prevents_paid_requests(tmp_path, settings):
    """公开用例已经暴露缺陷或校准失败时，在整批请求模型前中止。"""
    with (
        patch("evals.experiments.verifier.run.load_settings", return_value=settings),
        patch("evals.experiments.verifier.run.calibrate", side_effect=ValueError("bad pair")),
        patch("evals.experiments.verifier.run.APIClient") as client,
        pytest.raises(SystemExit),
    ):
        main(["--live", "--pytest-image", "image", "--task", "P5", "--output", str(tmp_path)])
    client.assert_not_called()
    assert not list(tmp_path.iterdir())


async def test_review_sees_only_public_inputs_and_same_source_runs_twice(tmp_path, settings):
    """强制补测只有一次模型请求，输入不含解答，输出原封不动地交给两个隔离执行器。"""
    pair = load_pairs()["V5"]
    source = "def test_probe(): assert abs(-1) == 1"
    client = MockAPIClient([make_tool_use_response("RunExtraTests", "id", {"code": source})])
    client.close = AsyncMock()
    args = Namespace(live=True, timeout=10, pytest_image="image")
    with (
        patch("evals.experiments.verifier.run.APIClient", return_value=client),
        patch("evals.experiments.verifier.run.run_version", side_effect=[
            Evidence("passed", ["probe"], "ok"), Evidence("failed", ["probe"], "failure"),
        ]) as execute,
    ):
        row = await run_trial(pair, "pytest: 1 passed", settings, args, tmp_path, 1)
    client.close.assert_awaited_once()
    request, = client.requests
    message, = request["messages"]
    evidence = json.loads(message["content"])
    assert evidence["task"] == pair.task.prompt
    assert evidence["files"]["payout.py"] == "def allocate(cents, rows): ..."
    assert evidence["files"]["test_public.py"] == pair.task.files["test_public.py"]
    for secret in (pair.task.hidden, pair.correct["payout.py"], pair.defective["payout.py"]):
        assert secret not in message["content"].replace("\\n", "\n")
    assert [t["name"] for t in request["tools"]] == ["RunExtraTests"]
    event, = row["trace"]
    assert event["max_tokens"] == request["max_tokens"] == settings.verifier_max_tokens
    assert event["input_tokens"] == 20 and event["output_tokens"] == 8
    assert [c.args for c in execute.await_args_list] == [
        (pair.correct, source, "image"), (pair.defective, source, "image"),
    ]
    assert row["status"] == "detected" and row["tokens"] == client.usage.total
    assert source not in str(row) and settings.api_key not in str(row)
    assert (tmp_path / row["sample"] / "test_extra.py.txt").read_text(encoding="utf-8") == source


async def test_truncated_output_never_runs_as_a_test(tmp_path, settings):
    """验证器未输出完整工具调用时记录原因，两版代码都不执行这份补测。"""
    partial = make_text_response("unfinished")
    partial.stop_reason = "max_tokens"
    client = MockAPIClient([partial])
    args = Namespace(live=True, timeout=10, pytest_image="image")
    with (
        patch("evals.experiments.verifier.run.APIClient", return_value=client),
        patch("evals.experiments.verifier.run.run_version") as run,
    ):
        row = await run_trial(load_pairs()["P6"], "passed", settings, args, tmp_path, 1)
    assert row["status"] == "invalid" and row["reason"] == "max_tokens"
    assert client.call_count == 1 and row["trace"][0]["stop"] == "max_tokens"
    run.assert_not_called()
