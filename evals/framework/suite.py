"""按选定的题目和实验组分配并发任务，收集每次评分并输出整批报告。"""

import argparse
import asyncio
import hashlib
import json
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from time import perf_counter

from codetrail.config.settings import Settings
from evals.experiments.groups import CURRENT_VARIANTS, WITH_QUOTES, WITH_RECENT
from evals.experiments.selection import MANIFESTS
from evals.framework.failures import FailureCase
from evals.framework.replay import EXPECTED_FAILURES, load_replay_files
from evals.framework.report import write_report
from evals.framework.runner import run_trial
from evals.framework.runtime import create_report_dir
from evals.framework.tasks import Case
from evals.pilots.fixed_history import prepare_history


def iter_trials(cases: list[Case], repeats: int) -> Iterator[tuple[Case, int, str]]:
    """按原定顺序逐次给出题目、重复编号和实验组，供多个协程领取任务。"""
    for case in cases:
        for repeat in range(1, repeats + 1):
            # 同题对照按轮次轮换起始组，两组时交替，三组时各先启动一次。
            variants = case.variants
            if case.code:
                offset = (repeat - 1) % len(variants)
                variants = variants[offset:] + variants[:offset]
            for variant in variants:
                yield case, repeat, variant


async def run_suite(args: argparse.Namespace, settings: Settings, cases: list[Case]) -> int:
    """让各组按指定次数完成同一批题，保存每次的明细并生成分组对比报告。

    返回命令退出码。0 表示真实任务全通过或离线结果符合预设，1 表示有任务未达预期，
    2 表示至少一次运行出现异常。离线预设反例被正确判为失败也算符合预期。
    """
    # 第 2 步，记录本批实际选中的题目和配置。真实评测不读离线校准答案。
    replay = {} if args.live or not args.dataset else load_replay_files(MANIFESTS[args.dataset])
    # 每题只生成一份快照。先完成所有本地准备，再开始并发调用模型。
    histories = {}
    if args.fixed_history:
        print("固定历史对照 · 只选固定检查点题 · 从压缩检查开始计分和统计用量")
        for case in cases:
            histories[case.task.id] = await prepare_history(case.task, settings)
    now = datetime.now(timezone(timedelta(hours=8)))
    folder = create_report_dir(args.output, now)
    # 把题号和题目文件一起算进摘要，方便事后核对两份报告用的题目和验收条件是否一致。
    dataset = hashlib.sha256()
    for case in cases:
        dataset.update(case.task.id.encode())
        dataset.update(case.path.read_bytes())
        if case.task.history:
            dataset.update(case.task.files.get("build.log", "").encode())
            for path in sorted({e.read_file for e in case.task.history if e.read_file}):
                dataset.update(case.task.files[path].encode())
    meta = {
        "started": now.isoformat(), "mode": "live" if args.live else "replay",
        "model": settings.model, "tasks": [c.task.id for c in cases],
        "dataset": args.dataset or "default", "pilot": args.pilot, "holdout": args.holdout,
        "pytest_image": args.pytest_image,
        "dataset_sha256": dataset.hexdigest(),
        "variants": list(dict.fromkeys(v for c in cases for v in c.variants)),
        "repeat": args.repeat, "concurrency": args.concurrency, "max_turns": settings.max_turns,
        "timeout": args.timeout, "max_tokens": settings.max_tokens,
        "verifier_max_tokens": settings.verifier_max_tokens,
        "verifier_retry_max_tokens": settings.verifier_retry_max_tokens,
        "context_budget": settings.context_budget, "python": sys.version.split()[0],
    }
    if args.dataset:
        meta["manifest_sha256"] = hashlib.sha256(MANIFESTS[args.dataset].read_bytes()).hexdigest()
    if histories:
        meta["fixed_history"] = {
            task_id: {
                "turn": item.turn, "messages": len(item.state.messages), "sha256": item.digest,
            }
            for task_id, item in histories.items()
        }
    if cases[0].task.history:
        with_quotes = any(v in WITH_QUOTES for v in meta["variants"])
        with_recent = any(v in WITH_RECENT for v in meta["variants"])
        meta.update(
            compact_keep_recent=settings.compact_keep_recent,
            compact_recent_tokens=settings.compact_recent_tokens if with_recent else 0,
            summary_max_tokens=settings.summary_max_tokens,
            compact_user_tokens=settings.compact_user_tokens if with_quotes else 0,
        )
        if any(v in CURRENT_VARIANTS.values() for v in meta["variants"]):
            meta.update(
                tool_prune_protect_tokens=settings.tool_prune_protect_tokens,
                tool_prune_min_tokens=settings.tool_prune_min_tokens,
            )
    if args.dataset or args.compare_verification:
        meta["pairs"] = {c.code: c.variants for c in cases}
    total = sum(len(c.variants) for c in cases) * args.repeat
    print(f"模式 {meta['mode']} · 共 {total} 次执行 · 并发上限 {args.concurrency} · "
          f"报告目录 {folder}")
    if not args.live:
        print("离线回放仅检查流程，不能据此评价真实模型。")
        for case in cases:
            task = case.task
            if task.id in EXPECTED_FAILURES and set(case.variants) - {"auto", "enhanced"}:
                print(f"预设反例 {task.id} 在原有组应失败于 {EXPECTED_FAILURES[task.id]}")
    # 给任务预先编号。各协程共用一个迭代器，取到任务后才会在 run_trial 中让出执行权。
    jobs = enumerate(iter_trials(cases, args.repeat), start=1)
    rows = []
    start = perf_counter()
    with (folder / "results.jsonl").open("w", encoding="utf-8") as output:
        async def worker() -> None:
            """独立跑完一次答题和判分，保存结果后立即领取下一项。"""
            for index, (case, repeat, variant) in jobs:
                task = case.task
                name = f"{case.code or task.id}-{variant}-{repeat}"
                sample = replay.get(task.id, {})
                # 第 3～7 步在 runner.py 中执行。排队等待不占用单次 Agent 的限时。
                row = await run_trial(
                    task, settings, variant=variant, live=args.live,
                    repeat=repeat, timeout=args.timeout, pytest_image=args.pytest_image,
                    replay_files=sample.get("correct"), replay_extra=sample.get("extra", ""),
                    failure=FailureCase(folder, name), fixed=histories.get(task.id),
                )
                row["trial_index"] = index
                if case.code:
                    row.update(code=case.code, track=case.track, role=case.role)
                # 第 8 步，按完成顺序保存。以下操作没有 await，同一事件循环中不会交错写入。
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(
                    f"[{len(rows)}/{total}] {variant} {task.id} #{repeat} "
                    f"{row['status']} {row['reason']}"
                )

        async with asyncio.TaskGroup() as group:
            for _ in range(min(args.concurrency, total)):
                group.create_task(worker())

    # 第 9 步，按实际经过的时间统计整批耗时，再恢复原定顺序生成报告。
    meta["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
    rows.sort(key=lambda row: row["trial_index"])
    write_report(folder, meta, rows)
    print(f"整批耗时 {meta['elapsed_ms'] / 1000:.2f} 秒 · 报告已生成 {folder / 'report.md'}")
    if any(r["status"] == "error" for r in rows):
        return 2
    if args.live:
        return int(any(r["status"] == "failed" for r in rows))
    # 压力题的完整历史组应因超限而停止，不能把这种中止当成节省用量。
    return int(any(r["reason"] != replay_expectation(r) for r in rows))


def replay_expectation(row: dict) -> str:
    """给离线校准返回预期的失败原因，便于区分测试反例和程序回归。"""
    if row.get("track") in ("overflow", "preview") and row["variant"] == "intact":
        return "context_budget"
    if row["variant"] in ("auto", "enhanced"):
        return ""
    return EXPECTED_FAILURES.get(row["task"], "")
