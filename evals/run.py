"""在仓库根目录执行 python -m evals.run。默认离线回放，只有 --live 会使用模型配置。"""

import argparse
import asyncio
import subprocess
from pathlib import Path

from evals import REPORTS_DIR
from evals.experiments.groups import CONTEXT_VARIANTS, VARIANTS, WITH_QUOTES, WITH_RECENT
from evals.experiments.selection import MANIFESTS, select_cases
from evals.framework.runtime import load_settings, positive
from evals.framework.suite import run_suite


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
    parser.add_argument("--output", type=Path, default=REPORTS_DIR, help="报告根目录")
    parser.add_argument("--live", action="store_true", help="调用配置的模型，可能产生费用")
    parser.add_argument("--model", help="覆盖真实请求的模型名")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--pytest-image", help="用本地 Docker 镜像隔离执行公开和隐藏测试")
    execution.add_argument(
        "--allow-local-code", action="store_true",
        help="允许在本机执行真实模型生成的 Python。请在隔离环境中使用",
    )
    return parser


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
