"""使用预设回复与真实 pytest 子进程校准从选题、复核到独立评分的完整链路。"""

import json
from unittest.mock import patch

from evals.experiments.verifier.run import main


def test_six_pairs_have_expected_outcomes_without_network_or_main_agent(tmp_path):
    """六组固定样本都应通过校准，回放应稳定复现检出、漏检和误拒正确实现。"""
    with (
        patch("evals.experiments.verifier.run.APIClient", side_effect=AssertionError),
        patch("codetrail.core.agent.Agent.run", side_effect=AssertionError),
        patch("evals.framework.runtime.load_dotenv", side_effect=AssertionError),
    ):
        assert main(["--output", str(tmp_path), "--concurrency", "3"]) == 0
    folder, = tmp_path.glob("*/*")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summary["run"]["mode"] == "replay"
    assert summary["overall"]["tokens"] is None and summary["overall"]["valid"] == 6
    assert summary["overall"]["detection_rate"] == 4 / 6
    assert summary["overall"]["false_positive_rate"] == 1 / 6
    assert summary["tasks"]["P5"]["false_positive"] == summary["tasks"]["V6"]["missed"] == 1
    records = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 6
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "离线校准" in report and "误判正确版" in report
    for row in map(json.loads, records):
        for filename in ("test_extra.py.txt", "correct.txt", "defective.txt"):
            assert (folder / row["sample"] / filename).is_file()
            assert f"({row['sample']}/{filename})" in report
