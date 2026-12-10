"""可持久化的 Agent 状态，只含数据，不含客户端、工具或凭据配置。"""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

from codetrail.history import validate_history

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")


@dataclass
class SessionState:
    messages: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    usage: dict[str, int] = field(default_factory=lambda: dict.fromkeys(USAGE_KEYS, 0))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "SessionState":
        """加载前校验项目当前支持的消息结构，返回独立副本。"""
        if not isinstance(data, dict) or set(data) != {"messages", "turn_count", "usage"}:
            raise ValueError("Invalid session state fields")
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
        return cls(deepcopy(messages), turns, dict(usage))
