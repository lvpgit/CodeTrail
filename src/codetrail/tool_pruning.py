"""按工具输出占用的空间挑出较早的结果，只在主请求副本中省略正文。"""

from collections.abc import Iterator

from codetrail.compaction import estimate_tool_tokens
from codetrail.history import validate_history

# 保留人工决定、任务状态、写入回执及验证证据。文件列表交给专项规则，以便追问时恢复。
_PROTECTED = {
    "AskUser", "LoadSkill", "TodoWrite", "Task", "SaveMemory", "SearchMemory",
    "Edit", "Write", "RunExtraTests", "SkipExtraTests", "ReportTestConflict",
    "Glob", "ListDir",
}
OMITTED_OUTPUT = "[Older tool output omitted. Do not repeat side effects to recover it.]"


def _eligible(call: dict, result: dict) -> bool:
    """判断这份已配对的工具结果能否参与通用清理，失败和重要结果始终跳过。"""
    if result.get("is_error") or call["name"] in _PROTECTED:
        return False
    if call["name"] == "Bash" and "pytest" in str(call["input"].get("command", "")).lower():
        return False
    return isinstance(result.get("content"), str)


def _older_results(messages: list[dict]) -> Iterator[tuple[int, int]]:
    """从新到旧返回可清理结果的消息和块下标，跳过最近两轮及未结束的交互。"""
    starts = validate_history(messages)
    for n in range(len(starts) - 3, -1, -1):
        start, end = starts[n], starts[n + 1]
        if messages[end - 1]["role"] != "assistant":
            continue
        for i in range(end - 2, start, -1):
            message = messages[i]
            blocks = message["content"]
            if message["role"] != "user" or not isinstance(blocks, list):
                continue
            # 只在紧邻的调用批次内按 ID 配对，并发结果的排列顺序可能和调用不同。
            calls = {b["id"]: b for b in messages[i - 1]["content"] if b["type"] == "tool_use"}
            for j in range(len(blocks) - 1, -1, -1):
                block = blocks[j]
                if block["type"] == "tool_result" and _eligible(calls[block["tool_use_id"]], block):
                    yield i, j


def prune_tool_results(messages: list[dict], protect_tokens: int) -> list[dict]:
    """保留最近两轮和额外的近期工具输出，返回省略更早结果的候选副本。

    调用方还会比较读取去重后的净收益，决定是否采用这批省略。
    """
    view = messages
    protected = 0
    note_tokens = estimate_tool_tokens(OMITTED_OUTPUT)
    for i, j in _older_results(messages):
        message = messages[i]
        block = message["content"][j]
        # 让累计量达到保护线的那份结果也完整保留，不从中间切断正文。
        tokens = estimate_tool_tokens(block["content"])
        if protected < protect_tokens:
            protected += tokens
            continue
        if tokens <= note_tokens:
            continue
        # 只复制需要改写的消息和结果块，原始历史仍可供摘要、会话保存使用。
        if view is messages:
            view = messages.copy()
        if view[i] is message:
            view[i] = {**message, "content": message["content"].copy()}
        view[i]["content"][j] = {**block, "content": OMITTED_OUTPUT}
    return view
