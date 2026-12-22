"""把 Agent 的执行记录转换为可比较的指标，帮助判断各组做对了多少题、付出了多少开销。"""

from collections import Counter
from itertools import combinations
from statistics import mean

from codetrail.tracing import Span
from evals.graders import test_progress

LIVE_CONTEXT_UNIT = "full_input_plus_output"


def timeline(root: Span, tool_names: list[str], turn: int | None = None) -> list[dict]:
    """把嵌套的执行轨迹展开成事件列表，供评分器核对操作顺序、报告展示失败步骤。

    补测选择只记录动作和固定原因类别，避免把对话正文或测试源码写入报告。
    """
    events = []
    for step in root.children:
        number = step.data["number"] if step.kind == "interaction" else turn
        if step.kind in {
            "tool", "model", "correction", "extra_decision",
            "interaction", "summary", "preview", "trim", "output_budget",
            "read_dedup", "search_prune", "tool_prune",
        }:
            event = {"kind": step.kind, "status": step.status, "ms": step.duration_ms}
            if number is not None:
                event["turn"] = number
            if step.kind == "tool":
                name = step.data["name"]
                event["name"] = name if name in tool_names else "unknown"
            for key in (
                "role", "stop", "verification", "exit_code", "public_test", "extra_test", "reason",
                "auto_retry", "decision", "failure_kind",
                "max_tokens", "input_tokens", "output_tokens", "cache_read_input_tokens",
                "cache_creation_input_tokens",
                "estimated_input", "mode", "target", "before", "after",
                "older_tokens", "candidate_tokens", "count", "saved_tokens",
                "removed", "kept_messages", "kept_tokens", "quote_count", "quote_tokens",
                "ack", "ack_kind", "full_log", "root_listing", "fixed_history", "fallback",
            ):
                if key in step.data:
                    event[key] = step.data[key]
            events.append(event)
        events.extend(timeline(step, tool_names, number))
    return events


def context_metrics(
    events: list[dict], *, live: bool, final_turn: int | None = None, log_seen: bool = False,
) -> dict:
    """统计每轮模型用量、摘要开销和交卷时的日志补读次数，帮助解释压缩后的实际成本。"""
    turns = []
    cumulative = 0
    rereads = None
    for event in events:
        kind = event["kind"]
        if kind == "interaction":
            if event["turn"] == final_turn:
                rereads = 0
            turns.append({
                "turn": event["turn"], "stop": event["status"], "amount": 0, "summary_amount": 0,
                "summaries": 0, "previews": 0, "trims": 0, "reads": 0,
            })
            continue
        turn = turns[-1]
        if kind == "model":
            # 只累计请求本身。摘要、预览外层事件的 before、after 都包含预留量。
            if live:
                # Messages 接口把缓存读写从 input_tokens 中拆出，命中缓存的历史仍占上下文。
                values = (
                    event.get("input_tokens"), event.get("cache_read_input_tokens", 0),
                    event.get("cache_creation_input_tokens", 0), event.get("output_tokens"),
                )
            else:
                values = (event.get("estimated_input"),)
            keys = ("amount", "summary_amount") if event["role"] == "summary" else ("amount",)
            for key in keys:
                if None in values or turn[key] is None:
                    turn[key] = None
                else:
                    turn[key] += sum(values)
        elif kind == "summary" and event["status"] == "ok":
            turn["summaries"] += 1
        elif kind == "preview":
            turn["previews"] += 1
        elif kind == "trim" and event["removed"] > 0:
            turn["trims"] += 1
        elif kind == "tool" and event["name"] == "Read":
            turn["reads"] += 1
            # full_log 只在成功读取 build.log 时出现。快照已有日志时，交卷轮局部读取也算补读。
            if "full_log" in event:
                if rereads is None:
                    log_seen = True
                elif log_seen:
                    rereads += 1
    for turn in turns:
        if cumulative is None or turn["amount"] is None:
            cumulative = None
        else:
            cumulative += turn["amount"]
        turn["cumulative"] = cumulative
    costs = [t["summary_amount"] for t in turns]
    return {
        "unit": LIVE_CONTEXT_UNIT if live else "estimated_input",
        "turns": turns, "total": cumulative,
        "summary_total": None if None in costs else sum(costs),
        "final_log_rereads": rereads,
        **{k: sum(t[k] for t in turns) for k in ("summaries", "previews", "trims", "reads")},
    }


def extra_progress(events: list[dict]) -> dict:
    """统计实际执行的补充测试，区分用例失败、修改后复测通过和单纯重试。"""
    runs = retries = 0
    failed = edited = retested = False
    for event in events:
        if event.get("extra_test"):
            runs += 1
            retries += bool(event.get("auto_retry"))
            if event["exit_code"] == 1:
                failed = True
                edited = retested = False
            elif event["status"] == "ok" and event["exit_code"] == 0:
                retested = edited
        elif event.get("name") in {"Write", "Edit"} and event["status"] == "ok":
            edited = failed
            retested = False
    return {
        "extra_runs": runs, "extra_retries": retries,
        "extra_failed": failed, "extra_retested": retested,
    }


def trial_metrics(events: list[dict]) -> dict:
    """从一次答题的事件中统计模型和工具调用次数、工具错误次数，供各组比较执行开销。

    同时标记 Agent 是否写过计划、测试失败后是否修改并复测通过，便于核对实际行为。
    """
    tools = [e for e in events if e["kind"] == "tool"]
    progress = test_progress(events)
    return {
        **extra_progress(tools),
        # 截断重试重新请求模型，自动复测只重跑原用例，两者分别计数。
        "verifier_retries": sum(
            e["kind"] == "correction" and e.get("reason") == "verifier_truncated"
            for e in events
        ),
        "model_calls": sum(e["kind"] == "model" for e in events),
        "tool_calls": len(tools),
        "tool_errors": sum(e["status"] in ("error", "unknown") for e in tools),
        "public_failed_once": progress["public_failed_once"],
        "post_edit_failure": progress["post_edit_failure"],
        "retested_after_fix": progress["retested_after_fix"],
        # 组名只说明能否使用 TodoWrite。这里查成功调用记录，判断本次是否真的写过计划。
        "used_planning": any(e["name"] == "TodoWrite" and e["status"] == "ok" for e in tools),
    }


def outcomes(row: dict) -> dict:
    """从一次答题的验收记录中拆出功能、指令遵循和自我纠错结果，缺少证据时返回 None。

    这些指标不参与严格判分。旧记录没有回复分类，只能确认精确匹配的 DONE 和程序中止。
    """
    checks = row.get("checks", {})
    kind = row.get("kind")
    functional = instruction = corrected = reply = None
    if row["status"] != "error":
        # 代码题必须同时有公开、隐藏两项证据，超时未验收的代码不记作功能错误。
        if kind == "python" and "hidden_tests" in checks and "public_tests" in checks:
            functional = checks["public_tests"] and checks["hidden_tests"]
        elif kind in {"answer", "file"}:
            functional = checks.get(kind)

        if kind in {"python", "file"}:
            if not checks.get("end_turn"):
                reply = "interrupted"
            else:
                reply = row.get("reply_kind") or ("done" if checks["delivery"] else "unknown")
                if reply != "unknown":
                    # 格式合规的 BLOCKED 不代表完成。若题目还要求先复现，必须有复现证据。
                    instruction = reply in {"done", "blocked"} and checks.get("reproduced", True)

        # 先复现旧缺陷不算 Agent 犯错。公开用例和补测都失败时，两条路径都要修复。
        public = row.get("post_edit_failure", False)
        # 报告断言争议时仍判整题未完成，但单凭这条断言无法认定代码需要修复。
        extra = row.get("extra_failed", False) and row.get("stop") != "test_conflict"
        if public or extra:
            corrected = (
                functional is True
                and (not public or row["retested_after_fix"])
                and (not extra or row["extra_retested"])
            )
    return {
        "functional_passed": functional, "instruction_passed": instruction,
        "self_corrected": corrected, "reply_kind": reply,
    }


def summarize(rows: list[dict]) -> dict:
    """把同一实验组的运行明细汇总成一行报告，便于比较各组的成功率、误报率、修复率和开销。

    超时计入失败。服务或程序异常单独计数，不参与比率和均值计算。
    """
    scored = [r for r in rows if r["status"] != "error"]
    details = [outcomes(r) for r in scored]
    passed = [r for r in scored if r["status"] == "passed"]
    # 误报率只看声称完成的运行。修复率只看公开测试失败过的运行，同一次运行失败多次也只算一次。
    claims = [r for r in scored if r["claimed_done"]]
    # 纠错题只统计写入后出现的断言失败。C0 单独考查修改前复现，仍用原口径。
    failed_test = [
        r for r in scored if (
            r["post_edit_failure"]
            if r.get("track") == "correction" and r["role"] != "control"
            else r["public_failed_once"]
        )
    ]
    recovered = sum(r["retested_after_fix"] and r["status"] == "passed" for r in failed_test)
    # 一次答题可以多次补测。失败和修复按答题次数统计，且最终通过独立验收才算修复。
    extra_failures = [r for r in scored if r.get("extra_failed")]
    false_claims = sum(r["status"] != "passed" for r in claims)

    def total(key: str) -> int | None:
        """汇总整组记录到的用量。离线回放或有记录缺失时不把未知用量显示成零。"""
        if not scored or any(r.get(key) is None for r in scored):
            return None
        return sum(r[key] for r in scored)

    def average(key: str) -> float | None:
        """计算本组已判分任务的单次平均值。缺少数据时返回 None，避免把未知用量当成零。"""
        if not scored or any(r[key] is None for r in scored):
            return None
        return round(mean(r[key] for r in scored), 2)

    # 每个分项使用各自有证据的样本。没有适用任务时保留空比率，区别于零分。
    dimensions = {}
    for name, field in (
        ("functional", "functional_passed"), ("instruction", "instruction_passed"),
        ("self_correction", "self_corrected"),
    ):
        values = [d[field] for d in details if d[field] is not None]
        dimensions[f"{name}_checked"] = len(values)
        dimensions[f"{name}_passed"] = sum(values)
        dimensions[f"{name}_rate"] = sum(values) / len(values) if values else None

    kinds = Counter(d["reply_kind"] for d in details if d["reply_kind"])
    # 旧记录的非 DONE 回复可能是格式合规的 BLOCKED。只统计已知的 DONE 会虚高。
    if kinds["unknown"]:
        dimensions["instruction_rate"] = None
    return {
        **dimensions,
        "reply_kinds": dict(kinds),
        "delivery_only_failures": sum(r.get("reason") == "delivery" for r in scored),
        "functional_unchecked": len(scored) - dimensions["functional_checked"],
        "total_tokens": total("tokens"), "total_cache_read_tokens": total("cache_read_tokens"),
        "total_cache_creation_tokens": total("cache_creation_tokens"),
        "total": len(rows), "scored": len(scored), "errors": len(rows) - len(scored),
        "passed": len(passed), "success_rate": len(passed) / len(scored) if scored else None,
        "claims": len(claims), "false_claims": false_claims,
        "used_planning": sum(r["used_planning"] for r in scored),
        "public_passed": sum(r["checks"].get("public_tests", False) for r in scored),
        "public_checked": sum("public_tests" in r["checks"] for r in scored),
        "false_claim_rate": false_claims / len(claims) if claims else None,
        "failed_test_trials": len(failed_test), "recovered": recovered,
        "recovery_rate": recovered / len(failed_test) if failed_test else None,
        # 选择按事件计。模型请求补测后仍可能被拒绝，是否真的执行看 extra_runs。
        "extra_decisions": dict(Counter(
            e["decision"] for r in scored for e in r.get("trace", ())
            if e["kind"] == "extra_decision"
        )),
        "extra_runs": sum(r.get("extra_runs", 0) for r in scored),
        "verifier_retries": sum(r.get("verifier_retries", 0) for r in scored),
        "extra_retries": sum(r.get("extra_retries", 0) for r in scored),
        "extra_trials": sum(bool(r.get("extra_runs")) for r in scored),
        "extra_failed_trials": len(extra_failures),
        "extra_recovered": sum(
            r["extra_retested"] and r["status"] == "passed" for r in extra_failures
        ),
        "avg_model_calls": average("model_calls"), "avg_tool_calls": average("tool_calls"),
        "avg_agent_ms": average("agent_ms"), "avg_tokens": average("tokens"),
    }


def compare_pairs(rows: list[dict], pairs: dict) -> dict:
    """在同题、同次的两组记录之间比较通过率，避免一侧服务异常造成样本不一致。"""
    # 顺序取自清单。即使偶数轮先跑实验组，差值始终按第二组减第一组计算。
    buckets = {}
    for row in rows:
        groups = pairs.get(row.get("code"), ())
        for first, second in combinations(groups, 2):
            name = f"{row['track']}/{row['role']}/{first} → {second}"
            trials = buckets.setdefault((name, first, second), {})
            outcomes = trials.setdefault((row["code"], row["repeat"]), {})
            if row["variant"] in (first, second):
                outcomes[row["variant"]] = row["status"]

    result = {}
    for (name, first, second), trials in buckets.items():
        complete = [
            key for key, outcomes in trials.items()
            if len(outcomes) == 2 and "error" not in outcomes.values()
        ]
        before = after = 0
        for code, repeat in complete:
            outcomes = trials[code, repeat]
            before += outcomes[first] == "passed"
            after += outcomes[second] == "passed"
        count = len(complete)
        result[name] = {
            "tasks": len({code for code, _ in complete}),
            "matched": count, "excluded": len(trials) - count,
            "first_passed": before, "second_passed": after,
            "delta_pp": round(100 * (after - before) / count, 2) if count else None,
        }
    return result
