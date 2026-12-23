"""汇总验证器测试设计能力，分开报告补测能否执行、能否检出缺陷、是否误拒正确实现。"""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from evals.framework.report import rate

LABELS = {
    "detected": "检出", "missed": "漏检", "false_positive": "误判正确版",
    "invalid": "无效", "error": "运行异常",
}


def summarize(rows: list[dict]) -> dict:
    """按每份补测计数。检出率和误判率只用有效对照，另算所有尝试中最终检出的占比。"""
    counts = Counter(r["status"] for r in rows)
    valid = counts["detected"] + counts["missed"] + counts["false_positive"]
    tokens = [r["tokens"] for r in rows if r["tokens"] is not None]
    times = [r["review_ms"] for r in rows if r["review_ms"] is not None]
    return {
        "total": len(rows), "valid": valid, **{key: counts[key] for key in LABELS},
        "valid_rate": valid / len(rows) if rows else None,
        "detection_rate": counts["detected"] / valid if valid else None,
        "false_positive_rate": counts["false_positive"] / valid if valid else None,
        "overall_detection_rate": counts["detected"] / len(rows) if rows else None,
        "tokens": sum(tokens) if tokens else None,
        "avg_review_ms": round(mean(times), 2) if times else None,
    }


def write_report(folder: Path, meta: dict, rows: list[dict]) -> None:
    """写入整批和逐题统计，附上每份测试源码和两次独立执行的日志链接。"""
    total = summarize(rows)
    groups = {k: summarize([r for r in rows if r["code"] == k]) for k in meta["tasks"]}
    summary = {"run": meta, "overall": total, "tasks": groups}
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    lines = [
        "# Verifier 独立评测", "",
        "**离线校准** · 补测由脚本预设，只验证评分流程，不能作为模型成绩。"
        if meta["mode"] == "replay" else f"**真实请求** · 模型 `{meta['model']}`",
        "", f"{len(groups)} 道开发题，每题 {meta['repeat']} 次。每次只生成一份补测，"
        "分别运行在正确版和缺陷版上。验证器仅看到公开需求、规则、函数签名和已有测试。", "",
        "| 指标 | 次数 | 比率 |", "|---|---:|---:|",
    ]
    for label, count, base, metric in (
        ("有效补测", "valid", "total", "valid_rate"),
        ("缺陷检出", "detected", "valid", "detection_rate"),
        ("正确实现误判", "false_positive", "valid", "false_positive_rate"),
        ("全部尝试中检出", "detected", "total", "overall_detection_rate"),
    ):
        lines.append(f"| {label} | {total[count]}/{total[base]} | {rate(total[metric])} |")
    lines.extend([
        "", "两版运行同一批用例且结果有效时才比较。正确版失败优先记误判，"
        "即使缺陷版也失败。正确版通过、缺陷版失败才算检出。两版都通过记漏检。",
        "", f"无效 {total['invalid']} 次，运行异常 {total['error']} 次。"
        f"平均复核耗时 {total['avg_review_ms'] if total['avg_review_ms'] is not None else '—'} ms，"
        f"已记录输入与输出 Token {total['tokens'] if total['tokens'] is not None else '—'}。", "",
        "| 题号 | 次数 | 正确版 | 缺陷版 | 判定 | 原因 | 本地材料 |",
        "|---|---:|---|---|---|---|---|",
    ])
    outcomes = {"passed": "通过", "failed": "失败", "invalid": "无效"}
    for r in rows:
        links = "—"
        if sample := r.get("sample"):
            links = " · ".join(
                f"[{label}]({sample}/{name})"
                for label, name in (("补测", "test_extra.py.txt"), ("正确版", "correct.txt"),
                                    ("缺陷版", "defective.txt"))
                if (folder / sample / name).is_file()
            )
        lines.append(
            f"| {r['code']} | {r['repeat']} | {outcomes.get(r.get('correct'), '—')} "
            f"| {outcomes.get(r.get('defective'), '—')} | {LABELS[r['status']]} "
            f"| {r['reason'] or '—'} | {links} |"
        )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
