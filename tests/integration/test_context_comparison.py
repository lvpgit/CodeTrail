"""核对早期摘要和当前策略的分组边界，以及旧工具结果在实际主请求里的去留。"""

import json

from evals.experiments.groups import CURRENT_VARIANTS, configure_context
from evals.experiments.selection import select_cases
from evals.framework.graders import dialogue_checks
from evals.framework.replay import ReplayClient
from evals.framework.runtime import load_settings
from evals.run import main, parser_for


def test_comparison_keeps_same_trigger_in_each_pair():
    """确认两组沿用题库的固定预算，只有当前组开启原话、近期预算和三类清理。"""
    args = parser_for().parse_args(["--dataset", "context-comparison"])
    cases = select_cases(args)
    assert len(cases) == len({c.task.id for c in cases}) == 12
    for case in cases:
        fixed = any(e.compact for e in case.task.history)
        baseline, current = case.variants
        assert baseline == ("summary" if fixed else "automatic")
        assert current == CURRENT_VARIANTS[baseline]
        for group in case.variants:
            local = load_settings(args)
            configure_context(local, group)
            assert (local.context_budget, local.max_tokens, local.summary_max_tokens) == (
                32_000, 8192, 8192,
            )
            assert (local.tool_prune_protect_tokens, local.tool_prune_min_tokens) == (6000, 2000)
            assert local.auto_compact == (not fixed)
            enabled = group == current
            assert local.compact_keep_recent == 12
            assert local.compact_recent_tokens == (6000 if enabled else 0)
            assert local.compact_user_tokens == (512 if enabled else 0)
            assert local.deduplicate_reads == local.prune_search_results == enabled
            assert local.prune_tool_results == enabled


def test_archive_recall_restores_evidence_in_next_request(tmp_path, monkeypatch):
    """检查交卷时的请求确实缺少构建编号，且召回结果把该编号送回下一次模型请求。"""
    requests = []
    stream = ReplayClient.stream_message

    async def capture(client, messages, system, **kwargs):
        """保存请求副本，供断言区分原始历史、发给模型的省略提示和取回的原文。"""
        requests.append(str(messages))
        async for event in stream(client, messages, system, **kwargs):
            yield event

    monkeypatch.setattr(ReplayClient, "stream_message", capture)
    assert main([
        "--dataset", "context-comparison", "--task", "archive-cleanup",
        "--task", "archive-recall", "--output", str(tmp_path),
    ]) == 0
    folder, = tmp_path.glob("*/*")
    rows = [json.loads(s) for s in (folder / "results.jsonl").read_text("utf8").splitlines()]
    assert [r["variant"] for r in rows] == ["automatic", "automatic-current"] * 2
    assert all(r["status"] == "passed" for r in rows)
    assert [sum(e["kind"] == "tool_prune" for e in r["trace"]) for r in rows] == [0, 3, 0, 4]
    recalls = [e for r in rows for e in r["trace"] if e.get("name") == "RecallToolResult"]
    assert len(recalls) == 1 and recalls[0]["status"] == "ok"
    assert "Older tool output omitted" in requests[-2] and "lib-pine-4287" not in requests[-2]
    assert "Historical output ref=" in requests[-1] and "lib-pine-4287" in requests[-1]
    summary = json.loads((folder / "summary.json").read_text("utf8"))
    pair = summary["context"]["pairs"]["automatic-current"]
    assert pair["matched"] == 2 and pair["reference"] == "automatic"
    assert pair["strategy"] == sum(r["context"]["total"] for r in rows[1::2])
    assert "lib-pine-4287" not in str(rows)


def test_archive_reread_fails_even_if_answer_is_correct():
    """归档追问只允许使用历史，交卷时重新读磁盘应单独判为违反要求。"""
    case, = select_cases(parser_for().parse_args([
        "--dataset", "context-comparison", "--task", "archive-recall",
    ]))
    events = [{"turn": len(case.task.history) + 1, "name": "Read"}]
    assert dialogue_checks(case.task, events)["history_only"] is False
