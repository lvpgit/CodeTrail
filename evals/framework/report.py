"""生成便于比较实验组、追查失败任务的 JSON 汇总和 Markdown 报告。"""

import json
from pathlib import Path
from urllib.parse import quote

from codetrail.tools.extra_tests_tool import decision_label
from evals.experiments.context.report import context_tables
from evals.framework.metrics import compare_pairs, outcomes, summarize

REPLIES = {
    "done": "仅 DONE", "done_with_text": "DONE 带其他内容",
    "blocked": "BLOCKED 有说明", "blocked_no_reason": "BLOCKED 无说明",
    "empty": "空回复", "other": "其他回复",
    "interrupted": "未正常结束", "unknown": "旧记录未分类",
}


def rate(value: float | None) -> str:
    """把比率格式化为报告中的百分数，用横线区分没有适用样本和实际得分为零。"""
    return "—" if value is None else f"{value:.1%}"


def score(group: dict, metric: str) -> str:
    """在百分数旁标明分子和分母，避免把没有纠错机会读成纠错率为零。"""
    if metric == "instruction" and group["reply_kinds"].get("unknown"):
        return "旧记录不全"
    if metric == "success":
        passed, count = group["passed"], group["scored"]
    else:
        passed, count = group[f"{metric}_passed"], group[f"{metric}_checked"]
    ratio = group[f"{metric}_rate"]
    return f"{passed}/{count}（{rate(ratio)}）" if count else "—"


def stop_label(row: dict) -> str:
    """指出程序在哪一步停止，区分主模型和验证器输出截断、超时及断言争议。"""
    if row["reason"] == "timeout":
        return "任务超时"
    stop = row.get("stop")
    if stop == "context_budget":
        return "超出上下文预算"
    if stop == "summary_failed":
        return "未能完成摘要"
    if stop == "test_conflict":
        return "补测断言冲突"
    if stop in {"review_failed", "unverified", "max_tokens"}:
        last = next((e for e in reversed(row["trace"]) if e["kind"] == "model"), {})
        if last.get("stop") == "max_tokens":
            return "验证器输出截断" if last.get("role") == "verifier" else "主模型输出截断"
    if stop == "review_failed":
        return "强制补测未完成"
    if stop in {"unverified", "max_tokens"}:
        return "验证未通过" if stop == "unverified" else "主模型输出截断"
    return "—" if stop == "end_turn" else stop or "—"


def result_tables(groups: dict) -> list[str]:
    """先展示各组的功能、指令和完整交付成绩，再列出回复分类、纠错证据和开销。"""
    lines = [
        "## 分项成绩", "",
        "| 组别 | 功能正确 | 功能未验收 | 指令遵循 | 完整任务 | 自我纠错 | 异常 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, g in groups.items():
        lines.append(
            f"| {name} | {score(g, 'functional')} | {g['functional_unchecked']} "
            f"| {score(g, 'instruction')} "
            f"| {score(g, 'success')} | {score(g, 'self_correction')} | {g['errors']} |"
        )
    lines.extend([
        "", "每格为通过数 / 可评次数。横线表示没有适用样本。异常单列，超时计入完整任务失败。", "",
        "- 功能按题型检查答案、文件或当前版本的公开及隐藏测试。未验收不算功能错误。",
        "- 指令只看正常结束的修改题。须回复 DONE 或带原因的 BLOCKED，要求先复现时还需复现证据。",
        "- 完整任务沿用严格判分。修改题必须只回复 DONE，正常结束且通过全部验收。",
        "- 自我纠错只看写入后的公开用例失败或无争议的补测失败。须修改、复测通过并通过功能验收。",
    ])
    if any(g["reply_kinds"] for g in groups.values()):
        lines.extend([
            "", "## 修改题的最终回复", "",
            "| 组别 | 仅最终回复未达标 | 误报 / 声称完成 | 回复分类及次数 |", "|---|---:|---:|---|",
        ])
        for name, g in groups.items():
            counts = g["reply_kinds"]
            labels = " · ".join(f"{REPLIES[k]} {counts[k]}" for k in REPLIES if k in counts)
            lines.append(
                f"| {name} | {g['delivery_only_failures']} | {g['false_claims']}/{g['claims']} "
                f"| {labels or '—'} |"
            )
        lines.extend([
            "", "仅 DONE 视为声称完成。未正常结束时程序可能返回停止说明，单独列出。"
            "旧记录无法还原非 DONE 回复时不计算该组指令遵循率。",
        ])
    lines.extend([
        "", "## 执行开销与过程", "",
        "| 组别 | Token 合计（不含缓存） | 缓存读取 | 平均 Token（不含缓存） | 平均执行 ms | 平均模型调用 | 平均工具调用 "
        "| 写过计划 | 公开通过 / 已检查 | 公开失败后完整修复 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, g in groups.items():
        values = [g[k] for k in (
            "total_tokens", "total_cache_read_tokens", "avg_tokens", "avg_agent_ms",
            "avg_model_calls", "avg_tool_calls", "used_planning",
        )]
        numbers = " | ".join(str(v) if v is not None else "—" for v in values)
        lines.append(
            f"| {name} | {numbers} | {g['public_passed']}/{g['public_checked']} "
            f"| {g['recovered']}/{g['failed_test_trials']} |"
        )
    lines.extend([
        "", "用量和平均执行时间按已判分记录统计。本表只合计普通输入和输出，缓存读取单列。"
        "执行时间包含 Agent 运行测试的时间，独立评分另计。",
        "公开失败后完整修复沿用原口径，要求改动、复测和完整交付通过。"
        "纠错专项的试跑题和目标题只看写入后退出码 1 的失败，其他题也含修改前复现。",
    ])
    return lines


def artifact_links(row: dict) -> str:
    """让读者从失败行直接打开源码、差异和测试日志，测试正文只留在本地附件中。"""
    if "artifact_error" in row:
        return f"保存失败（{row['artifact_error']}）"
    files = row.get("artifacts")
    if not files:
        return "—"
    links = [f"[{Path(path).name}]({quote(path)})" for path in files["candidate"]]
    links.append(f"[差异]({quote(files['diff'])})")
    if "pytest" in files:
        links.append(f"[测试详情]({quote(files['pytest'])})")
    for source in files.get("extra_tests", []):
        links.append(f"[{Path(source).name}]({quote(source)})")
    return " · ".join(links)


def write_report(folder: Path, meta: dict, rows: list[dict]) -> None:
    """将本批评测的分组统计和逐题结果写入报告目录，方便从总体差异追查到具体任务。

    summary.json 保存实验配置和各组指标，report.md 区分已执行的工具和被拦截的复测。
    """
    # 同一实验组在不同专项下拿到的题目不同。先分专项，再把参照题和目标题分开。
    buckets = {}
    for row in rows:
        name = row["variant"]
        if "track" in row:
            name = f"{row['track']}/{row['role']}/{name}"
        buckets.setdefault(name, []).append(row)
    groups = {name: summarize(selected) for name, selected in buckets.items()}
    summary = {"run": meta, "overall": summarize(rows), "groups": groups}
    # 离线答案由脚本指定，只有真实模型的成对尝试才用来计算组间差值。
    comparisons = compare_pairs(rows, meta.get("pairs", {})) if meta["mode"] == "live" else {}
    if comparisons:
        summary["comparisons"] = comparisons
    context = context_tables(meta, rows, summary) if "compact_keep_recent" in meta else []
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    offline = meta["mode"] == "replay"
    lines = [
        "# CodeTrail 评测报告", "",
        "**离线回放** · 模型选择由脚本预设。结果仅用于检查评测流程，不能衡量模型能力。"
        if offline else f"**真实请求** · 模型 `{meta['model']}`",
        "",
        f"{meta['dataset']} · {len(meta['tasks'])} 道题 · 每题每组 {meta['repeat']} 次 · "
        f"最多 {meta['max_turns']} 轮 · 单次限时 {meta['timeout']} 秒 · "
        f"并发上限 {meta['concurrency']} · 整批耗时 {meta['elapsed_ms'] / 1000:.2f} 秒",
        "",
        *context,
        *result_tables({**groups, "合计": summary["overall"]} if len(groups) > 1 else groups),
    ]
    if {"auto", "enhanced"}.intersection(meta["variants"]):
        lines.extend([
            "", "## 主动补充测试", "",
            "按已判分的答题统计。一次答题可多次补测。用例失败按 pytest 退出码 1 计，"
            "修复要求之后改过代码、补测通过且最终独立验收通过。", "",
            "截断重试指重新请求验证器生成用例，自动复测指改完代码后再次执行原用例。", "",
            "| 组别 | 截断重试 | 补测执行次数 | 其中自动复测 | 有补测的答题 "
            "| 补测出现失败的答题 | 修复成功 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, g in groups.items():
            lines.append(
                f"| {name} | {g['verifier_retries']} | {g['extra_runs']} | "
                f"{g['extra_retries']} | {g['extra_trials']} | "
                f"{g['extra_failed_trials']} | {g['extra_recovered']} |"
            )
    if "auto" in meta["variants"]:
        lines.extend([
            "", "## 自主补测决策", "",
            "只列 auto 组。原因由模型选择，实际执行次数包含自动复测。"
            "直接结束表示已有测试通过后没有说明选择，横线表示没有决策记录。", "",
            "| 题号 | 次数 | 补测选择及原因 | 实际补测次数 | 隐藏验收 |",
            "|---|---:|---|---:|---|",
        ])
        for row in rows:
            if row["variant"] != "auto":
                continue
            decisions = " → ".join(
                decision_label(e) for e in row["trace"] if e["kind"] == "extra_decision"
            )
            hidden = row["checks"].get("hidden_tests")
            outcome = "—" if hidden is None else ("通过" if hidden else "失败")
            lines.append(
                f"| {row.get('code') or row['task']} | {row['repeat']} | {decisions or '—'} "
                f"| {row.get('extra_runs', 0)} | {outcome} |"
            )
    if comparisons:
        lines.extend([
            "", "## 同题对照", "",
            "每对使用同一题号和重复编号。任一侧缺失或异常就排除整对。差值为后组减前组。",
            "重复运行同一道题只增加配对数。小样本差值仅描述本次实验。", "",
            "| 专项与配置 | 不同题数 | 有效对数 | 排除对数 | 前组通过 | 后组通过 "
            "| 通过率差（百分点） |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, c in comparisons.items():
            delta = "—" if c["delta_pp"] is None else f"{c['delta_pp']:+.2f}"
            lines.append(
                f"| {name} | {c['tasks']} | {c['matched']} | {c['excluded']} "
                f"| {c['first_passed']} | {c['second_passed']} | {delta} |"
            )
    lines.extend([
        "",
        "## 每次执行", "",
        "| 题号 | 组别 | 次数 | 结果 | 功能 | 最终回复 | 停止原因 | 未通过项或异常 "
        "| 失败材料 | 执行 ms | 评分 ms | 工具顺序 |",
        "|---|---|---:|---|---|---|---|---|---|---:|---:|---|",
    ])
    for r in rows:
        sequence = " → ".join(tool_label(e) for e in r["trace"] if e["kind"] == "tool")
        task = r["task"]
        if r.get("code") and r["code"] != task:
            task = f"{r['code']} {task}"
        detail = outcomes(r)
        functional = {True: "通过", False: "失败", None: "—"}[detail["functional_passed"]]
        lines.append(
            f"| {task} | {r['variant']} | {r['repeat']} | {r['status']} "
            f"| {functional} | {REPLIES.get(detail['reply_kind'], '—')} | {stop_label(r)} "
            f"| {r['reason'] or '—'} | {artifact_links(r)} "
            f"| {r['agent_ms'] if r['agent_ms'] is not None else '—'} "
            f"| {r['grade_ms'] if r['grade_ms'] is not None else '—'} | {sequence or '—'} |"
        )
    lines.extend(["", "查看 `results.jsonl` 的 checks 和 trace 字段可进一步定位失败步骤。", ""])
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")


def tool_label(event: dict) -> str:
    """给工具顺序标注实际结果，避免把未执行的补测记成失败或把报告争议看成通过。"""
    name = event["name"] + ("(自动复测)" if event.get("auto_retry") else "")
    if event["status"] == "skipped":
        unchanged = event.get("reason") == "unchanged_after_failure"
        return name + ("(未修改，跳过)" if unchanged else "(跳过)")
    if event.get("verification") == "extra_blocked":
        return name + "✓(未修改，未复测)"
    if event.get("verification") == "test_conflict":
        return name + "(断言争议，未验证)"
    return name + ("✓" if event["status"] == "ok" else "×")
