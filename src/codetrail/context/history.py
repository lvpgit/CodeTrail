"""按用户交互裁剪历史，同时检查工具调用与紧邻结果的配对关系。"""

from typing import Any


def compact_messages(
    messages: list[dict[str, Any]], keep_recent: int = 6
) -> list[dict[str, Any]]:
    """从历史中选出要保留的近期消息，并返回新的列表。

    一次交互从用户输入开始，到下一次用户输入之前结束，包含中间的工具调用和结果。
    keep_recent 是消息条数目标：先完整保留最新交互，再向前加入放得下的完整交互。
    因此返回条数可能少于目标；最新交互本身过长时，也可能超过目标。

    先检查全部历史中的工具配对，错误时抛出 ValueError；不会丢掉坏消息来绕过检查。
    不修改原列表或消息内容，也不生成摘要；返回列表中的消息对象仍与原列表共享。
    """
    starts = retention_starts(messages, keep_recent)
    return messages[starts[0]:] if starts else []


def retention_starts(messages: list[dict[str, Any]], keep_recent: int) -> list[int]:
    """返回满足保留条数目标的交互起点，按保留内容从多到少排列。

    第一个起点用于普通裁剪。自动摘要若仍超预算，可以依次尝试更晚的起点。
    最后一项始终保留整个最新交互，即使它超过条数目标。
    """
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int) or keep_recent <= 0:
        raise ValueError("keep_recent must be a positive integer")

    starts = validate_history(messages)
    return [start for start in starts if len(messages) - start <= keep_recent] or starts[-1:]


def validate_history(messages: list[dict[str, Any]]) -> list[int]:
    """检查工具调用是否都有紧接着的对应结果，并返回每次用户输入在列表中的位置。

    例如返回 [0, 4]，表示第 0、4 条消息分别开始一次新交互。
    tool_result 虽然也放在 user 消息中，但不算用户发起的新交互。
    调用与结果错配、ID 为空或同条消息内重复、结尾仍缺结果时抛出 ValueError。
    不修改历史；这里只检查工具配对，完整的快照格式由 SessionState 另外检查。
    """
    starts: list[int] = []
    pending: set[str] = set()
    for index, message in enumerate(messages):
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        if any(not isinstance(block, dict) for block in blocks):
            raise ValueError(f"Message {index}: content blocks must be objects")
        uses = [block for block in blocks if block.get("type") == "tool_use"]
        results = [block for block in blocks if block.get("type") == "tool_result"]
        role = message.get("role")
        if uses and role != "assistant":
            raise ValueError(f"Message {index}: tool_use must belong to an assistant")
        if results and role != "user":
            raise ValueError(f"Message {index}: tool_result must belong to a user message")

        use_ids = _tool_ids(uses, "id", index)
        result_ids = _tool_ids(results, "tool_use_id", index)
        if pending:
            # 上一条消息请求了工具，这一条必须返回全部对应 ID 的结果。
            if role != "user" or result_ids != pending:
                raise ValueError(
                    f"Message {index}: tool results must immediately follow "
                    "and match all preceding tool calls"
                )
        elif results:  # 没有相应的工具调用
            raise ValueError(f"Message {index}: tool results have no preceding tool calls")
        pending = use_ids

        if role == "user" and not results:
            starts.append(index)

    if pending:
        raise ValueError("History ends with tool calls that have no results")
    if messages and not starts:
        raise ValueError("History has no user input to retain")
    return starts


def _tool_ids(blocks: list[dict[str, Any]], key: str, index: int) -> set[str]:
    """提取并检查同一条消息中的工具 ID，避免集合比较掩盖重复结果。"""
    ids: set[str] = set()
    for block in blocks:
        tool_id = block.get(key)
        if not isinstance(tool_id, str) or not tool_id:
            raise ValueError(f"Message {index}: {key} must be a non-empty string")
        if tool_id in ids:
            raise ValueError(f"Message {index}: duplicate {key}")
        ids.add(tool_id)
    return ids
