"""可持久化的 Agent 状态，只含数据，不含客户端、工具或凭据配置。"""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

from codetrail.history import validate_history
from codetrail.planning import validate_todos

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")


@dataclass
class SessionState:
    """保存会话的消息、历史摘要、当前计划、累计轮数和 Token 用量。"""

    messages: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    usage: dict[str, int] = field(default_factory=lambda: dict.fromkeys(USAGE_KEYS, 0))
    context_summary: str = ""
    todos: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """把状态对象转成普通字典，并复制内部数据，供 JSON 序列化或再次校验。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "SessionState":
        """检查字典中的会话数据，并将它转换成新的 SessionState 对象。

        检查字段类型、非负轮数与用量、消息格式，以及工具调用和结果是否配对。
        缺少摘要或计划的旧数据按空值处理。其他不合法数据抛出 ValueError。
        返回值会复制消息和用量，修改原字典不会改变这个状态对象。
        本方法不读取数据库，也不会把数据装入 Agent。
        """
        required = {"messages", "turn_count", "usage"}
        if (
            not isinstance(data, dict) or not required.issubset(data)
            or set(data) - required - {"context_summary", "todos"}
        ):
            raise ValueError("Invalid session state fields")
        summary = data.get("context_summary", "")  # 兼容旧快照。
        if not isinstance(summary, str):
            raise ValueError("Invalid context summary")
        turns, usage, messages = data["turn_count"], data["usage"], data["messages"]
        if type(turns) is not int or turns < 0:
            raise ValueError("Invalid turn count")
        if not isinstance(usage, dict) or set(usage) != set(USAGE_KEYS):
            raise ValueError("Invalid usage fields")
        if any(type(value) is not int or value < 0 for value in usage.values()):
            raise ValueError("Invalid token counts")
        if not isinstance(messages, list):
            raise ValueError("Messages must be a list")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
                raise ValueError("Invalid message role")
            content = message.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or not content:
                raise ValueError("Invalid message content")
            for block in content:
                if not isinstance(block, dict):
                    raise ValueError("Invalid message block")
                kind = block.get("type")
                if kind == "text" and isinstance(block.get("text"), str):
                    continue
                if (
                    kind == "tool_use" and isinstance(block.get("name"), str)
                    and block["name"] and isinstance(block.get("input"), dict)
                ):
                    continue
                if (
                    kind == "tool_result" and isinstance(block.get("content"), str)
                    and ("is_error" not in block or isinstance(block["is_error"], bool))
                ):
                    continue
                raise ValueError("Unsupported or malformed message block")
        starts = validate_history(messages)
        if messages and starts[0] != 0:
            raise ValueError("Session must begin with user input")
        todos = validate_todos(data.get("todos", []))
        return cls(deepcopy(messages), turns, dict(usage), summary, todos)
