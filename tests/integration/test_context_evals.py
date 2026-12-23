"""用预设响应检查上下文专项的多轮隔离、压缩、判分与用量统计。"""

import json
from unittest.mock import patch

import pytest
from evals.experiments.context.metrics import context_metrics
from evals.experiments.context.report import context_pairs, context_tables, summary_diagnostics
from evals.experiments.selection import select_cases
from evals.framework.graders import classify_ack, dialogue_checks, json_issues
from evals.framework.replay import ReplayClient
from evals.framework.runner import run_trial
from evals.framework.suite import iter_trials
from evals.framework.tasks import Exchange, Task
from evals.run import main, parser_for

from codetrail.context.compaction import SUMMARY_PROMPT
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
    ["--compare-quotes"],
    ["--compare-recent"],
    ["--dataset", "context-v1", "--task", "name-format", "--variant", "automatic-recent"],
    ["--dataset", "context-v1", "--task", "name-format", "--variant", "automatic-quotes"],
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
    with patch("codetrail.core.agent.APIClient", return_value=client):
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
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="intact", live=True)
    assert row["status"] == "failed"
    assert not row["checks"]["read_1"] and not row["checks"]["field_a"]
    assert row["checks"]["field_b"] and not row["functional_passed"]
    assert row["context"]["json_issues"] == {"fields": {"a": "wrong_type"}}


@pytest.mark.parametrize(("reply", "kind"), [
    (" OK\n", "ok"), ("**OK**", "ok_with_text"), ("已收到 OK。", "ok_with_text"),
    ("  ", "empty"), ("ok", "other"), ("BOOK", "other"),
])
def test_ack_requires_exact_uppercase_ok(reply, kind):
    """只放行去掉首尾空白的 OK，保留其他回复的类别供排查。"""
    assert classify_ack(reply) == kind


@pytest.mark.parametrize(("reply", "issues", "score", "detail"), [
    ('示例 {"a": 1}', {"format": "invalid_json"}, "—", "JSON 无法解析"),
    ('[1]', {"format": "not_object"}, "—", "JSON 顶层不是对象"),
    ('{"a": true, "b": "私密值", "额外键": 2}', {
        "fields": {"a": "wrong_type", "b": "wrong_value", "c": "missing"}, "extra_count": 1,
    }, "0/3", "a 类型错误，b 值错误，c 缺失，多出 1 个字段"),
    ('{"a": 1, "b": "x", "c": 2, "额外键": 3}', {"extra_count": 1}, "3/3", "多出 1 个字段"),
    ('{"c": 2, "b": "x", "a": 1}', {}, "3/3", "通过"),
])
async def test_report_separates_ack_from_final_json(settings, reply, issues, score, detail):
    """让首轮确认失败，核对报告仍能独立判断最终 JSON，且不会记录模型原文。"""
    task = Task(
        id="release", kind="answer", files={}, history=(Exchange("等待"),),
        prompt="提交", expected={"a": 1, "b": "x", "c": 2},
    )
    client = MockAPIClient([make_text_response("OK，附加说明"), make_text_response(reply)])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="summary", live=True)
    assert row["context"]["json_issues"] == issues
    assert row["status"] == "failed" and not row["checks"]["ack_1"]
    assert row["functional_passed"] is (not issues)
    assert row["trace"][0]["ack_kind"] == "ok_with_text"
    if not issues:
        assert row["reason"] == "ack_1"

    meta = dict(mode="live", context_budget=1000, max_tokens=100, summary_max_tokens=50,
                compact_keep_recent=2)
    row["code"] = "X"
    lines = context_tables(meta, [row], {})
    result = "失败" if issues else "通过"
    assert any(f"第 1 轮 OK 附带其他内容 | {result} | {detail} |" in line for line in lines)
    assert any(f"| 未通过 | {score} |" in line for line in lines)
    stored = json.dumps([row, lines], ensure_ascii=False)
    assert all(text not in stored for text in ("附加说明", "私密值", "额外键", "示例"))


def test_legacy_rows_do_not_invent_json_or_ack_causes():
    """旧记录没有回复分类时，只根据已保留的布尔检查项说明哪些环节失败。"""
    row = dict(
        code="X", variant="trim", repeat=1, status="failed", reason="ack_1, field_a, answer",
        functional_passed=False, trace=[{"kind": "interaction", "turn": 1, "ack": False}],
        checks={"ack_1": False, "field_a": False, "answer": False, "end_turn": True},
        context=context_metrics([], live=False), track="retention",
    )
    meta = dict(mode="replay", context_budget=1000, max_tokens=100, summary_max_tokens=50,
                compact_keep_recent=2)
    lines = context_tables(meta, [row], {})
    assert any("第 1 轮 未精确匹配 | 失败 | 旧记录，无法确定原因" in line for line in lines)
    assert any("| 未通过 | — |" in line for line in lines)


@pytest.mark.parametrize("reply,expected,detail", [
    ('```json\n{"a":1}\n```', {}, "通过"),
    ('答案是 {"a":"私密值"}。', {"fields": {"a": "wrong_type"}}, "a 类型错误"),
    ('{"a":0} 或 {"a":1}', None, "—"),
    ('{"a":', None, "—"),
])
async def test_embedded_json_never_changes_strict_grade(settings, reply, expected, detail):
    """带围栏或说明的答案只诊断字段，不能获得严格分数，也不能在多份答案中挑对的。"""
    task = Task(
        id="format", kind="answer", files={}, history=(Exchange("等待"),),
        prompt="交卷", expected={"a": 1},
    )
    client = MockAPIClient([make_text_response("OK"), make_text_response(reply)])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="intact", live=True)
    assert row["status"] == "failed" and not row["functional_passed"]
    assert not row["checks"]["field_a"] and not row["checks"]["answer"]
    assert row["context"]["json_issues"] == {"format": "invalid_json"}
    assert row["context"].get("embedded_json_issues") == expected
    assert "私密值" not in str(row)
    row["code"] = "X"
    meta = dict(mode="live", context_budget=1000, max_tokens=100, summary_max_tokens=50,
                compact_keep_recent=2)
    lines = context_tables(meta, [row], {})
    assert any("JSON 无法解析" in line and line.endswith(f" | {detail} |") for line in lines)


async def test_missing_target_is_not_invalid_json(settings):
    """目标文件未生成时报告缺少文件，和创建空文件、写错值分开。"""
    task = Task(
        id="missing", kind="file", files={}, editable=("out.json",), expected={"a": 1},
        history=(Exchange("等待"),), prompt="写入",
    )
    client = MockAPIClient([make_text_response("OK"), make_text_response("DONE")])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="intact", live=True)
    assert row["context"]["json_issues"] == {"format": "missing_file"}
    assert row["checks"]["delivery"] and not row["checks"]["file"]
    assert json_issues("", task.expected) == {"format": "invalid_json"}
    assert json_issues('{"a": 1.0}', task.expected) == {"fields": {"a": "wrong_type"}}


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
    with patch("codetrail.core.agent.APIClient", return_value=client):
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
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="summary", live=True)
    assert row["status"] == "failed" and row["reason"] == "summary_failed"
    assert row["context"]["total"] == 45 and row["context"]["summaries"] == 0
    assert client.call_count == 3 and row["functional_passed"] is None
    assert row["context"]["final_log_rereads"] is None
    step, = [e for e in row["trace"] if e["kind"] == "summary"]
    assert step["reason"] == "output_limit" and "candidate_tokens" not in step
    assert "中断 | 摘要达到输出上限" in summary_diagnostics([row])[-1]
    # 老报告没有具体原因，不能根据停止位置猜测是截断还是摘要过长。
    del step["reason"]
    assert "未记录具体原因" in summary_diagnostics([row])[-1]


async def test_skipped_summary_continues_dialogue_and_counts_request(settings):
    """固定检查点跳过较长的摘要时，下一轮仍能看到原始要求，评测照常验收。"""
    settings.compact_keep_recent = 2
    task = Task(
        id="unchanged", kind="answer", prompt="交卷", files={}, expected={"a": 1},
        history=(Exchange("保留最初要求"), Exchange("保持", compact=True)),
    )
    client = MockAPIClient([make_text_response(text) for text in (
        "OK", "OK", "私密摘要" * 100, '{"a":1}',
    )])
    with patch("codetrail.core.agent.APIClient", return_value=client):
        row = await run_trial(task, settings, variant="summary", live=True)
    assert row["status"] == "passed" and row["functional_passed"]
    assert client.call_count == 4 and "保留最初要求" in str(client.requests[-1]["messages"])
    assert "私密摘要" not in str(client.requests[-1]) + str(row)
    context = row["context"]
    assert context["summaries"] == 0 and context["summary_total"] == 15
    assert context["total"] == 60 and context["final_log_rereads"] == 0
    step, = [e for e in row["trace"] if e["kind"] == "summary"]
    assert step["status"] == "skipped" and step["reason"] == "no_reduction"
    assert step["candidate_tokens"] > step["before"] > step["older_tokens"]
    assert "跳过 | 新摘要未缩小请求" in summary_diagnostics([row])[-1]


def test_final_rereads_require_an_earlier_log_read():
    """只统计交卷轮再次读取同一日志的次数，排除其他文件和首次读日志。"""
    turn = {"kind": "interaction", "turn": 1, "status": "end_turn"}
    read = {"kind": "tool", "name": "Read", "status": "ok"}
    final = [dict(turn, turn=2), read, dict(read, full_log=False), dict(read, full_log=True)]
    for earlier, expected in [(read, 0), (dict(read, full_log=True), 2)]:
        metrics = context_metrics([turn, earlier, *final], live=True, final_turn=2)
        assert metrics["reads"] == 4 and metrics["final_log_rereads"] == expected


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


def test_quote_comparison_preserves_missing_rule_in_request_only(tmp_path, monkeypatch):
    """让两组使用同一份漏掉 NFKC 的摘要，检查主模型能否看到原规则和后来的更正。"""
    requests = []
    stream = ReplayClient.stream_message

    async def capture(client, messages, system, **kwargs):
        """只截取下达最终编码任务时的请求，跳过模型后续工具调用。"""
        if "现在按最终约定实现 names.py" in str(messages[-1]["content"]):
            requests.append((system, messages.copy()))
        async for event in stream(client, messages, system, **kwargs):
            yield event

    monkeypatch.setattr(ReplayClient, "stream_message", capture)
    assert main([
        "--dataset", "context-v1", "--compare-quotes", "--task", "name-format",
        "--task", "short-policy", "--task", "build-recheck", "--output", str(tmp_path),
    ]) == 0
    (old_system, old), (new_system, new) = requests
    # 各组的临时工作目录不同，单独比较提供给模型的摘要。
    marker = "## Earlier conversation summary"
    assert marker in old_system and old_system.split(marker)[1] == new_system.split(marker)[1]
    assert "NFKC" not in old_system + new_system
    assert "NFKC" not in str(old) and "NFKC" in new[0]["content"]
    assert "只回复 OK" not in new[0]["content"] and "build.log" not in new[0]["content"]
    assert old == new[1:] and "改成下划线" in str(old)
    assert new[0]["role"] == "user" and "take precedence" in new[0]["content"]

    folder, = tmp_path.glob("*/*")
    raw = (folder / "results.jsonl").read_text(encoding="utf8")
    assert "NFKC" not in raw
    rows = {(r["task"], r["variant"]): r for r in map(json.loads, raw.splitlines())}
    assert len(rows) == 6
    for task, baseline, count in (("name-format", "summary", 2), ("build-recheck", "automatic", 1)):
        original = [e for e in rows[task, baseline]["trace"] if e["kind"] == "summary"]
        changed = [e for e in rows[task, baseline + "-quotes"]["trace"] if e["kind"] == "summary"]
        assert original[0]["quote_count"] == 0
        assert changed[0]["quote_count"] >= count and 0 < changed[0]["quote_tokens"] <= 512
    control = rows["short-policy", "automatic"]["context"]
    assert control == rows["short-policy", "automatic-quotes"]["context"]
    pairs = context_pairs(list(rows.values()))
    assert pairs["summary-quotes"]["matched"] == 1
    assert pairs["automatic-quotes"]["matched"] == 2
    assert "summary → summary-quotes" in (folder / "report.md").read_text(encoding="utf8")


def test_dedup_comparison_keeps_reads_and_avoids_repeated_summary(tmp_path):
    """同一道同步配置题仍要读两次日志，去重后无需自动摘要，历史对照组维持原行为。"""
    assert main([
        "--dataset", "context-recent", "--compare-dedup", "--task", "sync-cutover",
        "--output", str(tmp_path),
    ]) == 0
    folder, = tmp_path.glob("*/*")
    rows = [json.loads(s) for s in (folder / "results.jsonl").read_text("utf8").splitlines()]
    before, after = rows
    assert [r["variant"] for r in rows] == ["automatic-recent", "automatic-dedup"]
    assert before["context"]["reads"] == after["context"]["reads"] == 2
    assert before["context"]["summaries"] == 1 and not after["context"]["summaries"]
    assert not any(e["kind"] == "read_dedup" for e in before["trace"])
    hits = [e for e in after["trace"] if e["kind"] == "read_dedup"]
    assert hits and all(e["count"] == 1 and e["saved_tokens"] > 0 for e in hits)
    assert context_pairs(rows)["automatic-dedup"]["matched"] == 1
    assert "automatic-recent → automatic-dedup" in (folder / "report.md").read_text("utf8")


def test_pruning_preserves_original_listing_on_followup(tmp_path, monkeypatch):
    """核对实际发给模型的目录原文，确保追问时能看到先前被省略的 XML 文件名。"""
    requests = []
    stream = ReplayClient.stream_message

    async def capture(client, messages, system, **kwargs):
        """在离线模型返回预设答案前记录请求，避免只凭答对题判断列表已恢复。"""
        requests.append(str(messages))
        async for event in stream(client, messages, system, **kwargs):
            yield event

    monkeypatch.setattr(ReplayClient, "stream_message", capture)
    assert main(["--dataset", "context-prune", "--output", str(tmp_path)]) == 0
    folder, = tmp_path.glob("*/*")
    rows = [json.loads(s) for s in (folder / "results.jsonl").read_text("utf8").splitlines()]
    assert [r["variant"] for r in rows] == ["automatic-dedup", "automatic-prune"] * 2
    assert context_pairs(rows)["automatic-prune"]["matched"] == 2
    hits = [[e["turn"] for e in r["trace"] if e["kind"] == "search_prune"] for r in rows]
    assert hits == [[], [2, 3, 4, 5], [], [2]]
    # 最后一题先读日志，再登记工单，最后追问原目录下的 XML 文件。
    read, register, revisit = requests[-3:]
    assert "smoke-tests.xml" in read and "Listing omitted" not in read
    assert "smoke-tests.xml" not in register and "Listing omitted" in register
    assert "smoke-tests.xml" in revisit and "Listing omitted" not in revisit


@pytest.mark.parametrize("variant", ["automatic-dedup", "automatic-prune"])
def test_lookup_requires_a_model_decision_between_listing_and_reading(variant):
    """两组都要求先看目录再选文件，同批执行两个工具即使读对文件也不满足要求。"""
    args = parser_for().parse_args(["--dataset", "context-prune", "--variant", variant])
    cases = select_cases(args)
    assert len(cases) == 2 and all(c.variants == (variant,) for c in cases)
    task = cases[0].task
    events = [{"turn": 1, "root_listing": True}, {"turn": 1, "full_log": True}]
    assert not dialogue_checks(task, events)["lookup_1"]
    events.insert(1, {"turn": 1, "role": "main"})
    assert dialogue_checks(task, events)["lookup_1"]


def test_recent_comparison_changes_the_cut_without_changing_quote_policy(tmp_path):
    """同一批更正只移动读日志的时机，核对原文保留量和报告中的对照方向。"""
    assert main([
        "--dataset", "context-recent", "--pilot", "--compare-recent", "--output", str(tmp_path),
    ]) == 0
    folder, = tmp_path.glob("*/*")
    raw = (folder / "results.jsonl").read_text(encoding="utf8")
    assert "atlas" not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 4
    cuts = {}
    for row in rows:
        event, = [event for event in row["trace"] if event["kind"] == "summary"]
        assert event["turn"] == 8 and 0 < event["quote_tokens"] <= 512
        cuts[row["task"], row["variant"]] = event
    early = cuts["release-early-log", "summary-recent"]
    late = cuts["release-late-log", "summary-recent"]
    assert early["kept_messages"] == 14 and late["kept_messages"] == 2
    for task in ("release-early-log", "release-late-log"):
        assert cuts[task, "summary-quotes"]["kept_messages"] == 12
        assert cuts[task, "summary-recent"]["kept_tokens"] <= 6000
    assert cuts["release-late-log", "summary-quotes"]["kept_tokens"] > 6000
    assert context_pairs(rows)["summary-recent"]["matched"] == 2
    report = (folder / "report.md").read_text(encoding="utf8")
    assert "summary-quotes → summary-recent" in report and "保留消息数" in report
    assert "按条数和按 Token 保留的逐题对照" in report


def test_recent_holdout_changes_only_log_size_and_followup_count():
    """确认六份处置单共享同一任务，只改变日志长度和检查点后的轮数，答案线索只能来自日志。"""
    args = parser_for().parse_args([
        "--dataset", "context-recent", "--holdout", "--compare-recent",
    ])
    cases = select_cases(args)
    assert len(cases) == 8 and len(list(iter_trials(cases, args.repeat))) == 16
    fixed = [c for c in cases if c.track == "retention"]
    automatic = [c for c in cases if c.track == "overflow"]
    assert len(fixed) == 6 and len(automatic) == 2
    assert all(c.variants == ("automatic-quotes", "automatic-recent") for c in automatic)
    assert all(not e.compact for c in automatic for e in c.task.history)
    longest = max(fixed, key=lambda c: len(c.task.history)).task
    conditions = set()
    for case in fixed:
        task = case.task
        assert case.variants == ("summary-quotes", "summary-recent")
        assert task.expected == longest.expected and task.prompt == longest.prompt
        assert task.history == longest.history[:len(task.history)]
        checkpoint, = [i for i, item in enumerate(task.history, start=1) if item.compact]
        assert checkpoint == 8
        lines = task.files["build.log"].splitlines()
        conditions.add((len(lines), len(task.history) - checkpoint + 1))
        assert lines[136] == "ERROR code=E739 service=proxy-pine"
        instructions = task.prompt + "".join(item.request() for item in task.history)
        for field in ("code", "service"):
            assert task.expected[field] in lines[136] and task.expected[field] not in instructions
    assert conditions == {(size, n) for size in (180, 850) for n in (1, 3, 5)}


def test_recent_pairs_keep_skipped_summaries_and_exclude_failed_runs():
    """一组无需摘要时仍计算整段用量，但不把提前失败或缺少计数的会话当作节省。"""
    rows = []
    for number, (status, total) in enumerate([("passed", 120), ("failed", 3), ("passed", None)], 1):
        for group, state, amount, count in (
            ("summary-recent", status, total, 0), ("summary-quotes", "passed", 100, 1),
        ):
            rows.append({
                "code": "T", "task": "example", "repeat": number, "variant": group,
                "status": state, "context": {"total": amount, "summaries": count},
            })
    pair = context_pairs(rows)["summary-recent"]
    assert pair["matched"] == 1 and pair["excluded"] == 2
    trial, = pair["trials"]
    assert trial["repeat"] == 1 and trial["saving"] == pytest.approx(-0.2)
    assert trial["count_summaries"] == 1 and trial["token_summaries"] == 0


def test_failed_baseline_does_not_display_zero_usage():
    """条数组提前停止时，报告应说明没有有效配对，避免把失败解读成零消耗。"""
    meta = dict(mode="live", context_budget=32000, max_tokens=8192, summary_max_tokens=8192,
                compact_keep_recent=12, compact_recent_tokens=6000, compact_user_tokens=512)
    common = dict(
        code="U", task="test", repeat=1, checks={}, context=context_metrics([], live=True),
        trace=[], functional_passed=None,
    )
    rows = [
        dict(common, variant="summary-quotes", status="failed", reason="summary_failed"),
        dict(common, variant="summary-recent", status="passed", reason=""),
    ]
    lines = context_tables(meta, rows, {})
    assert "| summary-quotes → summary-recent | 0 | 1 | — | — | — |" in lines


def test_offline_context_suite_covers_manual_auto_and_preview(tmp_path):
    """跑完整套多轮题，保证各分支实际触发，预算反例不会被当成成功或计入用量对照。"""
    with (
        patch("codetrail.core.agent.APIClient", side_effect=AssertionError),
        patch("evals.framework.runtime.load_dotenv", side_effect=AssertionError),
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
    report = (folder / "report.md").read_text(encoding="utf8")
    assert "逐轮累计用量" in report
    assert "C06 | intact | 1 | — | 未验收 | — | context_budget" in report
