"""把实验组名转换为本次答题使用的规划、验证和上下文设置。"""

from dataclasses import dataclass

from codetrail.config.settings import Settings
from evals.pilots.context import DEDUP_VARIANTS, PRUNE_VARIANTS, QUOTE_VARIANTS, RECENT_VARIANTS

# 普通题和多轮对话题各有一组可选配置，命令行和题库清单共用这份列表。
VARIANTS = ("base", "planning", "full", "auto", "enhanced")
# 固定检查点和自动超限分别配对，避免把触发时机的差异算成压缩收益。
CURRENT_VARIANTS = {"summary": "summary-current", "automatic": "automatic-current"}
WITH_DEDUP = (*DEDUP_VARIANTS.values(), *PRUNE_VARIANTS.values())
WITH_RECENT = (*RECENT_VARIANTS.values(), *WITH_DEDUP, *CURRENT_VARIANTS.values())
WITH_QUOTES = (*QUOTE_VARIANTS.values(), *WITH_RECENT)
CONTEXT_VARIANTS = ("intact", "trim", *QUOTE_VARIANTS, *WITH_QUOTES)


@dataclass(frozen=True)
class AgentOptions:
    """让工具注册、离线回放和 Agent 创建使用同一组规划与验证开关。"""

    planning: bool
    enforce_verification: bool
    allow_extra: bool
    require_extra_tests: bool


def configure_group(local: Settings, variant: str, *, multi_turn: bool) -> AgentOptions:
    """为本次答题配置上下文，返回创建 Agent 和工具所需的开关。"""
    if multi_turn:
        configure_context(local, variant)
    return AgentOptions(
        # 多轮对照关闭计划工具，避免已裁剪的用户约束从计划重新进入请求。
        planning=variant != "base" and not multi_turn,
        enforce_verification=variant in ("full", "auto", "enhanced") or multi_turn,
        allow_extra=variant in ("auto", "enhanced"),
        require_extra_tests=variant == "enhanced",
    )


def configure_context(local: Settings, variant: str) -> None:
    """按组启用上下文策略，早期摘要组保留消息条数策略并关闭三类工具清理。"""
    local.auto_compact = variant.startswith("automatic")
    current = variant in CURRENT_VARIANTS.values()
    local.deduplicate_reads = current or variant in WITH_DEDUP
    local.prune_search_results = current or variant in PRUNE_VARIANTS.values()
    local.prune_tool_results = current
    # 旧分组仍按清单里的消息条数切分，避免修改运行时默认值后改变历史基线。
    if variant not in WITH_RECENT:
        local.compact_recent_tokens = 0
    if variant not in WITH_QUOTES:
        local.compact_user_tokens = 0
