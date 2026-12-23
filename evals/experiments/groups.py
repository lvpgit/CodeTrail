"""把实验组名转换为本次答题使用的规划、验证和上下文设置。"""

from dataclasses import dataclass

from codetrail.config.settings import Settings
from evals.pilots.context import DEDUP_VARIANTS, PRUNE_VARIANTS, QUOTE_VARIANTS, RECENT_VARIANTS

# 普通题和多轮对话题各有一组可选配置，命令行和题库清单共用这份列表。
VARIANTS = ("base", "planning", "full", "auto", "enhanced")
WITH_DEDUP = (*DEDUP_VARIANTS.values(), *PRUNE_VARIANTS.values())
WITH_RECENT = (*RECENT_VARIANTS.values(), *WITH_DEDUP)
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
    """只修改本次答题的配置，让旧实验组继续使用各自的压缩策略。"""
    local.auto_compact = variant.startswith("automatic")
    local.deduplicate_reads = variant in WITH_DEDUP
    local.prune_search_results = variant in PRUNE_VARIANTS.values()
    # 旧对照组只测原有策略，避免新增的通用清理改变历史基线。
    local.prune_tool_results = False
    # 旧分组仍按清单里的消息条数切分，避免修改运行时默认值后改变历史基线。
    if variant not in WITH_RECENT:
        local.compact_recent_tokens = 0
    if variant not in WITH_QUOTES:
        local.compact_user_tokens = 0
