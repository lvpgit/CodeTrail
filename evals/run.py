"""在仓库根目录执行 python -m evals.run。默认离线回放，只有 --live 会使用模型配置。"""

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from itertools import count
from pathlib import Path
from time import perf_counter

from codetrail.codetrail_config import CodeTrailConfig
from codetrail.config import Settings, load_dotenv
from evals.datasets import MANIFESTS, Case, select_cases
from evals.failures import FailureCase
from evals.fixed_history import prepare_history
from evals.replay import EXPECTED_FAILURES, load_replay_files
from evals.report import write_report
from evals.runner import CONTEXT_VARIANTS, VARIANTS, WITH_QUOTES, WITH_RECENT, run_trial

HERE = Path(__file__).parent


def positive(value: str) -> int:
    """将命令行中的次数、并发数和限时转成正整数，无效值在评测开始前报错。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return number


def parser_for() -> argparse.ArgumentParser:
    """创建命令行解析器，让用户从现有题库选题、指定实验组和设置运行限制。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="列出题目后退出")
    parser.add_argument("--dataset", choices=sorted(MANIFESTS), help="按专项清单选题和分配实验组")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", action="append", help="按题号或文件名去掉 .json 选择，可重复")
    selection.add_argument("--pilot", action="store_true", help="只跑清单的试跑题，默认每组一次")
    selection.add_argument("--holdout", action="store_true", help="只跑清单中留作正式对照的题")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--variant", choices=VARIANTS + CONTEXT_VARIANTS, help="只跑指定实验组")
    group.add_argument("--compare", action="store_true", help="默认题库跑三组，专项题库按清单配对")
    group.add_argument(
        "--compare-quotes", action="store_true", help="同题对照摘要后是否保留用户原话",
    )
    group.add_argument(
        "--compare-recent", action="store_true", help="保留用户原话，比较按条数和按 Token 留原文",
    )
    group.add_argument(
        "--compare-dedup", action="store_true", help="保持近期原文和原话预算一致，只切换 Read 去重",
    )
    parser.add_argument(
        "--fixed-history", action="store_true",
        help="近期原文对照只选固定检查点题，共用预设历史，从压缩开始计分和统计用量",
    )
    group.add_argument(
        "--compare-verification", action="store_true", help="只选 Python 题，对比 full 和 enhanced",
    )
    parser.add_argument(
        "--include-auto", action="store_true", help="在 --compare-verification 中加入按需补测组",
    )
    parser.add_argument("--repeat", type=positive, help="每题每组重复次数")
    parser.add_argument("--concurrency", type=positive, default=1, help="并发任务上限，默认 1")
    parser.add_argument("--max-turns", type=positive, help="每次运行的主循环轮数上限")
    parser.add_argument("--timeout", type=positive, help="每次 Agent 运行限时秒数")
    parser.add_argument("--output", type=Path, default=HERE / "reports", help="报告根目录")
    parser.add_argument("--live", action="store_true", help="调用配置的模型，可能产生费用")
    parser.add_argument("--model", help="覆盖真实请求的模型名")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--pytest-image", help="用本地 Docker 镜像隔离执行公开和隐藏测试")
    execution.add_argument(
        "--allow-local-code", action="store_true",
        help="允许在本机执行真实模型生成的 Python。请在隔离环境中使用",
    )
    return parser


def load_settings(args: argparse.Namespace) -> Settings:
    """为本批评测准备各组共用的模型和运行参数，避免组间比较时使用不同的预算。

    只有真实请求才读取本机配置并检查密钥。离线回放无需配置模型服务。
    """
    if args.live:
        load_dotenv()
        settings = CodeTrailConfig.load(working_dir=Path.cwd()).apply_to(Settings.from_env())
        if args.model:
            settings.model = args.model
        if not settings.effective_api_key:
            raise ValueError("未配置模型凭据。去掉 --live 可离线回放")
    else:
        settings = Settings(model="replay")
    settings.max_turns = args.max_turns
    # 只有多轮专项固定预算，独立验证器和原有题库沿用各自配置。
    config = getattr(args, "context_settings", {})
    for key in (
        "context_budget", "max_tokens", "summary_max_tokens",
        "compact_keep_recent", "compact_recent_tokens", "compact_user_tokens",
    ):
        if key in config:
            setattr(settings, key, config[key])
    settings.validate_context_settings()
    return settings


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


def create_report_dir(root: Path, started: datetime) -> Path:
    """按评测开始的日期和时间创建独立目录，同一秒启动多批时依次追加 -02、-03。"""
    day = root / started.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%H-%M-%S")
    for index in count(1):
        folder = day / (stamp if index == 1 else f"{stamp}-{index:02d}")
        # 直接创建目录，避免两个评测进程同时判断目录不存在后写到一起。
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder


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


def main(argv: list[str] | None = None) -> int:
    """根据命令行参数列出题目或启动一批评测，把执行结果作为退出码交给终端。"""
    # 第 1 步，先确定题库，再把选中的每一道题和要跑的实验组配好。
    parser = parser_for()
    args = parser.parse_args(argv)
    try:
        selected = select_cases(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.list:
        if args.fixed_history:
            print("固定历史对照 · 只选固定检查点题 · 跳过前段模型调用和评分")
        for case in selected:
            task = case.task
            groups = ",".join(case.variants)
            turns = f" · {len(task.history) + 1} 次输入" if task.history else ""
            if args.fixed_history:
                cut = next(i for i, exchange in enumerate(task.history, 1) if exchange.compact)
                turns = f" · 固定前 {cut} 轮 · 压缩检查后 {len(task.history) + 1 - cut} 次输入"
            print(f"{case.code:2} {task.id:18} {task.kind:8} {groups}{turns} {task.prompt}")
        total = sum(len(c.variants) for c in selected) * args.repeat
        print(f"{len(selected)} 题 · 每组 {args.repeat} 次 · 共 {total} 次执行 · "
              f"并发上限 {args.concurrency} · 最多 {args.max_turns} 轮 · "
              f"每次限时 {args.timeout} 秒")
        return 0
    if args.model and not args.live:
        parser.error("--model 只用于 --live，离线回放没有真实模型")
    needs_pytest = any(c.task.kind == "python" for c in selected)
    if needs_pytest and args.pytest_image:
        # 先确认本地能找到镜像，避免付费答题后才发现无法执行测试。
        try:
            subprocess.run(
                ["docker", "image", "inspect", "--", args.pytest_image], check=True, timeout=15,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            parser.error("无法访问测试镜像，请启动 Docker 并检查 --pytest-image 对应的本地镜像")
    elif needs_pytest:
        if args.live and not args.allow_local_code:
            parser.error("代码题请用 --pytest-image 指定镜像，或在隔离环境加 --allow-local-code")
        from importlib.util import find_spec

        if find_spec("pytest") is None:
            parser.error("代码题需要当前 Python 环境提供 pytest")
    try:
        settings = load_settings(args)
        variants = {v for case in selected for v in case.variants}
        if variants.intersection(WITH_QUOTES) and not settings.compact_user_tokens:
            raise ValueError("原话实验组需要 compact_user_tokens 大于 0")
        if variants.intersection(WITH_RECENT) and not settings.compact_recent_tokens:
            raise ValueError("近期原文实验组需要 compact_recent_tokens 大于 0")
    except ValueError as exc:
        parser.error(str(exc))
    return asyncio.run(run_suite(args, settings, selected))


if __name__ == "__main__":
    raise SystemExit(main())
