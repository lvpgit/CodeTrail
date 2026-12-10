"""按用户交互裁剪历史，同时检查工具调用与紧邻结果的配对关系。"""

from typing import Any


def compact_messages(
    messages: list[dict[str, Any]], keep_recent: int = 6
) -> list[dict[str, Any]]:
    """返回最近完整交互组成的后缀，不修改输入列表或消息内容。

    keep_recent 是消息条数的软目标：尽量保留目标内的最近完整交互；
    若最新交互本身超出目标，仍完整保留。没有 tool_result 的 user 消息
    才是新交互的起点，工具结果中的附加文本不会形成新边界。

    裁剪前检查所有工具交换；错配、重复 ID 或未返回结果均抛出 ValueError。
    这是配对检查，不是完整的 API 消息格式校验，也不修复中断的工具执行。
    """
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int) or keep_recent <= 0:
        raise ValueError("keep_recent must be a positive integer")

    starts = validate_history(messages)
    if not messages:
        return []
    # 总是保留最新交互，再尝试向前纳入目标条数内的完整交互。
    start = starts[-1]
    for candidate in reversed(starts[:-1]):
        if len(messages) - candidate > keep_recent:
            break
        start = candidate
    return messages[start:]  # 保留最近完整用户交互，不破坏工具调用与结果的配对关系。


def validate_history(messages: list[dict[str, Any]]) -> list[int]:
    """检查工具交换并返回用户输入边界；不裁剪、不修改历史，可用于快照校验。"""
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
            # 工具调用id没有匹配到工具结果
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
