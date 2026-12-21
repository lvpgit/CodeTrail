"""用同题共同成功的会话比较压缩前后的 Token 用量，分别展示真实用量和离线估算。"""

from collections import defaultdict

from evals.metrics import LIVE_CONTEXT_UNIT


def context_pairs(rows: list[dict]) -> dict:
    """逐题配对完整历史和固定轮次压缩，排除未交付或用量不完整的尝试。"""
    by_trial = defaultdict(dict)
    for row in rows:
        by_trial[row["code"], row["repeat"]][row["variant"]] = row
    result = {}
    for variant in ("trim", "summary"):
        matched = excluded = baseline = other = 0
        for group in by_trial.values():
            if variant not in group or "intact" not in group:
                continue
            left, right = group["intact"], group[variant]
            if any(r["status"] != "passed" or r["context"]["total"] is None for r in (left, right)):
                excluded += 1
                continue
            baseline += left["context"]["total"]
            other += right["context"]["total"]
            matched += 1
        if matched + excluded:
            result[variant] = {
                "matched": matched, "excluded": excluded, "intact": baseline, "strategy": other,
                "saving": 1 - other / baseline if baseline else None,
            }
    return result


def context_tables(meta: dict, rows: list[dict], summary: dict) -> list[str]:
    """把预算、逐轮用量、关键字段和停止原因写入专项报告，避免用提前停止的低消耗算收益。"""
    live = meta["mode"] == "live"
    unit = "完整输入加输出 Token" if live else "估算输入 Token"
    pairs = context_pairs(rows)
    summary["context"] = {
        "unit": LIVE_CONTEXT_UNIT if live else "estimated_input", "pairs": pairs,
    }
    lines = [
        "## 上下文专项", "",
        f"总预算 {meta['context_budget']:,}，主请求输出预留 {meta['max_tokens']:,}，"
        f"摘要输出预留 {meta['summary_max_tokens']:,}，"
        f"近期目标 {meta['compact_keep_recent']} 条消息。"
        "轮数上限按每条用户输入计算，限时覆盖整道题。", "",
        "intact 保留全部历史，trim 在指定轮次裁剪，summary 在相同位置生成摘要。"
        "automatic 仅在超预算时由 Agent 处理。压力题只比较能否继续，超限计入失败。", "",
        "本节累计主模型和摘要的全部输入与输出，输入含缓存读取和写入。"
        "减少比例只衡量 Token 数量，费用需按各类用量分别计算。"
        if live else
        "**仅供离线校准。** 回复、摘要和交付物由脚本提供，估算只计请求输入。"
        "不能据此判断真实模型是否记住了要求或实际节省了多少费用。", "",
    ]
    if not live and any(r["variant"] == "intact" and r["track"] in ("overflow", "preview")
                        for r in rows):
        lines += ["压力题中 intact 触发 context_budget 是预设反例，仍按未交付显示。", ""]
    if pairs:
        lines += [
            "### 固定轮次的同题用量对照", "",
            f"按题号与重复编号匹配，仅统计两边均完整交付且用量已知的整段会话。单位为{unit}。", "",
            "| 对照 | 有效对数 | 排除对数 | 完整历史 | 策略组 | 合计减少比例 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, data in pairs.items():
            rate = "—" if data["saving"] is None else f"{data['saving']:.1%}"
            lines.append(
                f"| intact → {name} | {data['matched']} | {data['excluded']} | "
                f"{data['intact']:,} | {data['strategy']:,} | {rate} |"
            )
    lines += [
        "", "### 每次会话的压缩与验收", "",
        f"累计值从第一轮起算，每个数对应一次用户输入结束时的{unit}。"
        "摘要列为成功替换次数，预览包括主请求和摘要材料。字段只统计已交卷的 JSON 题。", "",
        "| 题号 | 组别 | 次数 | 结果 | 正确字段 | 裁剪 | 摘要 | 预览 | Read | 逐轮累计用量 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ctx = r.get("context")
        if not ctx:
            continue
        fields = [v for k, v in r["checks"].items() if k.startswith("field_")]
        score = f"{sum(fields)}/{len(fields)}" if fields else "—"
        cumulative = " → ".join(
            str(t["cumulative"]) if t["cumulative"] is not None else "—" for t in ctx["turns"]
        )
        lines.append(
            f"| {r['code']} | {r['variant']} | {r['repeat']} | {r['reason'] or '通过'} | "
            f"{score} | {ctx['trims']} | {ctx['summaries']} | {ctx['previews']} | "
            f"{ctx['reads']} | {cumulative} |"
        )
    return [*lines, ""]
