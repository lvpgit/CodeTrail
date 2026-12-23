"""单独评测 Verifier 设计补测的能力。默认离线回放，真实请求需显式指定 --live 和测试镜像。"""

import argparse
import asyncio
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from codetrail.config.settings import Settings
from codetrail.core.verifier import Verifier
from codetrail.llm.api_client import APIClient
from codetrail.session.tracing import span
from evals import REPORTS_DIR
from evals.experiments.verifier.cases import REPLAYS, Pair, load_pairs
from evals.experiments.verifier.grading import calibrate, run_version, verdict
from evals.experiments.verifier.report import LABELS, write_report
from evals.framework.metrics import timeline
from evals.framework.replay import ReplayClient
from evals.framework.runtime import create_report_dir, load_settings, positive
from evals.framework.workspace import build_registry


async def generate(
    pair: Pair, public: str, settings: Settings, args: argparse.Namespace, row: dict,
) -> str | None:
    """只请求验证器一次，返回它给出的补测源码，并记录耗时、用量或未能生成的原因。"""
    with TemporaryDirectory(prefix="codetrail-review-") as tmp:
        work = Path(tmp).resolve()
        pair.prepare_review(work)
        local = replace(settings, working_dir=work, mcp_servers={})
        registry = build_registry(pair.task, args.pytest_image, allow_extra=True)
        verifier = Verifier(pair.task.prompt, tuple(pair.task.files))
        if args.live:
            client = APIClient(local)
        else:
            # 离线也走同一套请求构建、响应解析和工具校验，只替换模型返回的这一步。
            client = ReplayClient(pair.task, False)
            client.steps = iter([("RunExtraTests", {"code": REPLAYS[pair.code][1]})])
        try:
            with span("evaluation") as root:
                async with asyncio.timeout(args.timeout):
                    call = await verifier.review(
                        client, local, registry, (), public, mandatory=True,
                    )
            if call is None:
                review = root.children[0]
                row["reason"] = review.data.get("error", review.status)
                if verifier.truncated:
                    row["reason"] = "max_tokens"
                row["status"] = "error" if review.status == "error" else "invalid"
                return None
            return call.input["code"]
        finally:
            row["review_ms"] = root.duration_ms
            row["trace"] = timeline(root, registry.tool_names)
            if args.live:
                row["tokens"] = client.usage.total
                row["cache_read_tokens"] = client.usage.cache_read_tokens
            await client.close()


async def run_trial(
    pair: Pair, public: str, settings: Settings, args: argparse.Namespace,
    folder: Path, repeat: int,
) -> dict:
    """让一份补测分别检查两版源码，返回这次是否检出缺陷、误判正确实现或没有有效结果。"""
    row = {
        "code": pair.code, "repeat": repeat, "status": "error", "reason": "",
        "review_ms": None, "tokens": None, "cache_read_tokens": None,
    }
    if args.live and not args.pytest_image:
        raise ValueError("真实模型的补测必须在测试镜像中执行")
    try:
        # 两次执行之间不再询问模型，也不把第一版的运行结果反馈给它。
        source = await generate(pair, public, settings, args, row)
        if source is None:
            return row
        sample = folder / "samples" / f"{pair.code}-{repeat}"
        sample.mkdir(parents=True)
        (sample / "test_extra.py.txt").write_text(source, encoding="utf-8")
        row["sample"] = sample.relative_to(folder).as_posix()
        good = await run_version(pair.correct, source, args.pytest_image, suite="extra")
        bad = await run_version(pair.defective, source, args.pytest_image, suite="extra")
        (sample / "correct.txt").write_text(good.log, encoding="utf-8")
        (sample / "defective.txt").write_text(bad.log, encoding="utf-8")
        row.update(correct=good.status, defective=bad.status, status=verdict(good, bad))
        if row["status"] == "invalid":
            invalid = "invalid" in (good.status, bad.status)
            row["reason"] = "invalid_tests" if invalid else "case_mismatch"
    except TimeoutError:
        row["reason"] = "timeout"
    except Exception as exc:
        # 服务异常可能带有凭据或请求内容，保留异常类型即可定位出错阶段。
        row["reason"] = type(exc).__name__
    return row


async def run_suite(args: argparse.Namespace, pairs: list[Pair]) -> int:
    """先校准本批全部样本，再按并发限制请求补测，逐次保存明细并输出分组统计。"""
    settings = load_settings(args)
    limit = asyncio.Semaphore(args.concurrency)

    async def validate(pair: Pair) -> tuple[str, str]:
        """返回题号和可公开的 pytest 结论，校准失败时整批不会发出模型请求。"""
        async with limit:
            return pair.code, await calibrate(pair, args.pytest_image)

    # 第 1 步，校准还会实际运行测试镜像，镜像不可用时在产生模型费用前停止。
    print(f"正在校准 {len(pairs)} 组实现，每组分别运行公开和隐藏测试。")
    public = dict(await asyncio.gather(*(validate(p) for p in pairs)))
    started = datetime.now(timezone(timedelta(hours=8)))
    folder = create_report_dir(args.output, started)
    # 记录题面、候选和验收的联合指纹。比较两批结果前可以确认是否使用相同的样本。
    evidence = [(p.code, p.task.prompt, p.task.files, p.task.hidden, p.correct, p.defective)
                for p in pairs]
    meta = {
        "mode": "live" if args.live else "replay", "model": settings.model,
        "started": started.isoformat(), "tasks": list(public), "repeat": args.repeat,
        "concurrency": args.concurrency, "timeout": args.timeout, "pytest_image": args.pytest_image,
        "max_tokens": settings.verifier_max_tokens, "context_budget": settings.context_budget,
        "dataset_sha256": hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest(),
    }
    size = len(pairs) * args.repeat
    print(f"校准通过 · {meta['mode']} · 共 {size} 次 · {folder}")
    start = perf_counter()
    with (folder / "results.jsonl").open("w", encoding="utf-8") as output:
        async def evaluate(pair: Pair, repeat: int) -> dict:
            """每份补测独立占用一个并发名额，完成后立即写盘，不等待整批结束。"""
            async with limit:
                row = await run_trial(pair, public[pair.code], settings, args, folder, repeat)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(f"{pair.code} #{repeat} {LABELS[row['status']]} {row['reason']}")
                return row

        # 第 2 步，每次重复各请求一份新补测。gather 按题目顺序返回，便于对照。
        rows = await asyncio.gather(*(
            evaluate(pair, n) for n in range(1, args.repeat + 1) for pair in pairs
        ))

    # 第 3 步，报告只依据实际运行记录。回放预期仅用于检查评分程序有没有退化。
    meta["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
    write_report(folder, meta, rows)
    print(f"报告已生成 {folder / 'report.md'}")
    if any(r["status"] == "error" for r in rows):
        return 2
    if args.live:
        return int(any(r["status"] != "detected" for r in rows))
    return int(any(r["status"] != REPLAYS[r["code"]][0] for r in rows))


def main(argv: list[str] | None = None) -> int:
    """解析独立评测参数。预览不运行测试，默认回放不读模型配置，也不调用主 Agent。"""
    available = load_pairs()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(max_turns=1)
    parser.add_argument("--list", action="store_true", help="只预览题号和调用次数")
    parser.add_argument("--task", choices=list(available), action="append", help="选题，可重复")
    parser.add_argument("--repeat", type=positive, default=1)
    parser.add_argument("--concurrency", type=positive, default=1)
    parser.add_argument("--timeout", type=positive, default=300, help="每次验证器请求限时秒数")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR)
    parser.add_argument("--live", action="store_true", help="请求实际模型，可能产生费用")
    parser.add_argument("--model", help="只覆盖本批验证器使用的模型")
    parser.add_argument("--pytest-image", help="在本地禁网 Docker 镜像中执行测试")
    args = parser.parse_args(argv)
    pairs = [available[k] for k in dict.fromkeys(args.task or available)]
    if args.list:
        for pair in pairs:
            print(pair.code, pair.task.id)
        total = len(pairs) * args.repeat
        print(f"共 {total} 次复核 · 预计真实模型请求 {total if args.live else 0} 次")
        return 0
    if args.live and not args.pytest_image:
        parser.error("--live 需要 --pytest-image，生成的测试只在禁网容器内运行")
    if args.model and not args.live:
        parser.error("--model 只用于 --live")
    try:
        return asyncio.run(run_suite(args, pairs))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
