"""从默认题库或专项清单选题，为每道题确定要运行的实验组。"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from evals.runner import CONTEXT_VARIANTS, DEDUP_VARIANTS, QUOTE_VARIANTS, RECENT_VARIANTS, VARIANTS
from evals.tasks import Task, load_task, load_tasks

ROOT = Path(__file__).parent
MANIFESTS = {p.parent.name: p for p in ROOT.glob("*/manifest.json")}


@dataclass(frozen=True)
class Case:
    """把答题所需的 Task 和调度、分组所需的信息放在一起，只有 Task 会交给单次评测。"""

    task: Task
    path: Path
    variants: tuple[str, ...]
    code: str = ""
    track: str = ""
    role: str = ""


def select_cases(args) -> list[Case]:
    """按题号或试跑清单选题，并为用户没有指定的次数、轮数和时限填入题库默认值。"""
    manifest = {}
    if args.dataset:
        path = MANIFESTS[args.dataset]
        manifest = json.loads(path.read_text(encoding="utf-8"))
        cases = []
        for item in manifest["cases"]:
            # 清单也能引用默认题库中的原题，避免同一道题维护两份验收条件。
            source = (path.parent / item["path"]).resolve()
            track = item["track"]
            variants = tuple(manifest["tracks"][track]["variants"])
            task = load_task(source)
            allowed = CONTEXT_VARIANTS if task.history else VARIANTS
            if not variants or not set(variants) <= set(allowed):
                raise ValueError(f"{track} 的实验组配置无效")
            cases.append(Case(
                task, source, variants, item["code"], track, item["role"],
            ))
    else:
        if args.pilot or args.holdout:
            raise ValueError("--pilot 和 --holdout 需要指定 --dataset")
        groups = ("base", "planning", "full") if args.compare else ("full",)
        cases = [
            Case(task, ROOT.parent / "tasks" / f"{task.id}.json", groups)
            for task in load_tasks().values()
        ]

    requested = args.task
    if args.pilot or args.holdout:
        split = "pilot" if args.pilot else "holdout"
        requested = manifest.get(split)
        if not requested:
            raise ValueError(f"当前题库未配置 --{split} 题目")
        if set(manifest.get("pilot", [])) & set(manifest.get("holdout", [])):
            raise ValueError("试跑题与正式对照题有重复，请先检查清单")
    if requested:
        by_id = {c.task.id: c for c in cases}
        by_id.update({c.code: c for c in cases if c.code})
        unknown = [key for key in requested if key not in by_id]
        if unknown:
            raise ValueError(f"当前题库没有题号 {', '.join(unknown)}，请用 --list 查看")
        # 同一题可能同时按 P2 和 plan-dispatch 选中。只安排一次，以免重复计费。
        cases = list({by_id[key].task.id: by_id[key] for key in requested}.values())
    if args.fixed_history:
        if args.dataset != "context-recent" or not (args.compare_recent or args.compare_dedup):
            raise ValueError(
                "--fixed-history 需要 context-recent 和 --compare-recent 或 --compare-dedup"
            )
        # 整批选择时只取固定检查点题。单独点名的自动压缩题不能悄悄略过。
        fixed = [case for case in cases if case.track == "retention"]
        if not fixed or (args.task and len(fixed) != len(cases)):
            raise ValueError("固定历史只支持有固定检查点的题目，自动压缩题请去掉 --fixed-history")
        for case in fixed:
            if case.task.kind != "answer" or sum(e.compact for e in case.task.history) != 1:
                raise ValueError(f"{case.code} 必须是只有一个压缩检查点的问答题")
        cases = fixed
    # 固定压缩点的对照和自动超限实验使用不同分组，不能与原有验证组混跑。
    if any(c.task.history for c in cases):
        if args.compare_verification or args.include_auto:
            raise ValueError("上下文题不参与补测对照")
        dedup = args.compare_dedup or args.variant in DEDUP_VARIANTS.values()
        recent = dedup or args.compare_recent or args.variant in RECENT_VARIANTS.values()
        # 专项清单可直接指定完整对照组。只选其中一组时，无需从摘要组重新推导。
        direct = args.variant and all(args.variant in c.variants for c in cases)
        quoted_group = args.compare_quotes or args.variant in QUOTE_VARIANTS.values()
        if not direct and (recent or quoted_group):
            paired = []
            for case in cases:
                # 固定轮次只和固定轮次比，自动触发只和自动触发比。
                baseline = next((v for v in case.variants if v in QUOTE_VARIANTS), None)
                if not baseline:
                    raise ValueError(f"{case.code} 未配置可对照的摘要组")
                quoted = QUOTE_VARIANTS[baseline]
                current = RECENT_VARIANTS[quoted]
                if dedup:
                    pair = (current, DEDUP_VARIANTS[current])
                else:
                    pair = (quoted, current) if recent else (baseline, quoted)
                paired.append(replace(case, variants=pair))
            cases = paired
        if args.variant:
            eligible = [c for c in cases if args.variant in c.variants]
            if not eligible or (requested and len(eligible) != len(cases)):
                raise ValueError("所选题目不支持该上下文实验组")
            cases = eligible
    elif (args.compare_quotes or args.compare_recent or args.compare_dedup
          or args.variant in CONTEXT_VARIANTS):
        raise ValueError("上下文实验组需要使用多轮题库")
    # 只有 Python 代码题支持补测。默认题库没有专项编号，使用任务名作为同题配对键。
    if args.include_auto and not args.compare_verification:
        raise ValueError("--include-auto 需要与 --compare-verification 一起使用")
    if args.compare_verification or args.variant in ("auto", "enhanced"):
        python_cases = [c for c in cases if c.task.kind == "python"]
        if not python_cases or (args.task and len(python_cases) != len(cases)):
            raise ValueError("增强验证只支持 Python 代码题")
        cases = python_cases
    if args.compare_verification:
        variants = ("full", "auto", "enhanced") if args.include_auto else ("full", "enhanced")
        cases = [
            replace(c, variants=variants, code=c.code or c.task.id,
                    track=c.track or "verification", role=c.role or "default")
            for c in cases
        ]
    elif args.variant:
        cases = [replace(c, variants=(args.variant,)) for c in cases]
    args.repeat = args.repeat or (1 if args.pilot else manifest.get("repeat", 1))
    args.max_turns = args.max_turns or manifest.get("max_turns", 12)
    args.timeout = args.timeout or manifest.get("timeout", 120)
    args.context_settings = manifest.get("context", {})
    return cases
