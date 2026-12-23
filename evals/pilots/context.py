"""按开发阶段给同一道上下文题配对，复现原话保留、近期预算和工具去重的单项对照。"""

from dataclasses import replace

from evals.framework.tasks import Case

QUOTE_VARIANTS = {"summary": "summary-quotes", "automatic": "automatic-quotes"}
# 第二次对照沿用原话组，只有 -recent 改用 Token 选择近期交互。
RECENT_VARIANTS = {"summary-quotes": "summary-recent", "automatic-quotes": "automatic-recent"}
DEDUP_VARIANTS = {"summary-recent": "summary-dedup", "automatic-recent": "automatic-dedup"}
PRUNE_VARIANTS = {"automatic-dedup": "automatic-prune"}


def pair_context_cases(cases: list[Case], args) -> list[Case]:
    """按对照参数给题目分组，清单已指定目标组时沿用原设置。"""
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
        return paired
    return cases
