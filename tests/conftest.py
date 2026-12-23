"""测试套件共享 fixture。

tmp_working_dir 提供临时目录；settings 使用测试凭据；辅助函数构造模拟响应；MockAPIClient 在进程内回放预设响应，不访问网络；mock_registry 提供可预测的回显工具。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncGenerator

import pytest

from codetrail.config.settings import Settings
from codetrail.llm.api_client import (
    AssistantResponse,
    StreamEvent,
    TextBlock,
    ToolUseBlock,
)
from codetrail.tools.base import BaseTool, ToolRegistry, ToolResult

# ---------------------------------------------------------------------------
# 基础 fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_working_dir(tmp_path: Path) -> Path:
    """为每个测试提供新的临时目录，由 pytest 管理其生命周期。"""
    return tmp_path


@pytest.fixture
def settings(tmp_working_dir: Path) -> Settings:
    """返回测试专用 Settings，使用虚拟凭据与模型名，并设较小限制以发现失控循环。真实网络调用仍需由 mock 隔离。"""
    return Settings(
        api_key="test-api-key",
        model="test-model",
        max_tokens=1024,
        max_turns=5,
        auto_approve=True,
        working_dir=tmp_working_dir,
    )


# ---------------------------------------------------------------------------
# 模拟工具辅助类
# ---------------------------------------------------------------------------

class _EchoTool(BaseTool):
    """回显 message 参数的最小测试工具，可替代需要文件或子进程的真实工具。"""

    name = "Echo"
    description = "Echo the input message back as output."
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "The text to echo.",
            },
        },
        "required": ["message"],
    }
    is_read_only = True

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """将输入的 message 字段作为工具输出返回。"""
        return ToolResult(output=input_data.get("message", ""))


@pytest.fixture
def echo_tool() -> _EchoTool:
    """返回回显测试工具实例。"""
    return _EchoTool()


@pytest.fixture
def mock_registry(echo_tool: _EchoTool) -> ToolRegistry:
    """返回仅包含回显工具的 ToolRegistry。"""
    registry = ToolRegistry()
    registry.register(echo_tool)
    return registry


# ---------------------------------------------------------------------------
# 模拟 API 客户端
# ---------------------------------------------------------------------------

def make_text_response(text: str) -> AssistantResponse:
    """根据 text 构造只有一个文本块且 stop_reason="end_turn" 的完整 AssistantResponse。"""
    return AssistantResponse(
        content_blocks=[TextBlock(text=text)],
        stop_reason="end_turn",
        usage={"input_tokens": 10, "output_tokens": 5},
    )


def make_tool_use_response(
    tool_name: str,
    tool_id: str,
    tool_input: dict[str, Any],
) -> AssistantResponse:
    """根据 tool_name、tool_id 和 tool_input 构造单工具调用响应，stop_reason="tool_use"。"""
    return AssistantResponse(
        content_blocks=[ToolUseBlock(id=tool_id, name=tool_name, input=tool_input)],
        stop_reason="tool_use",
        usage={"input_tokens": 20, "output_tokens": 8},
    )


def make_tool_use_only_response(
    tool_name: str,
    tool_id: str,
    tool_input: dict[str, Any],
) -> AssistantResponse:
    """构造只有工具调用、没有文本的 AssistantResponse。

    用于模拟模型没有解释文字就请求工具的情况，验证轮数耗尽时 final_text 为空的处理。参数为 tool_name、tool_id 和 tool_input。
    """
    return AssistantResponse(
        content_blocks=[ToolUseBlock(id=tool_id, name=tool_name, input=tool_input)],
        stop_reason="tool_use",
        usage={"input_tokens": 20, "output_tokens": 8},
    )


def make_mixed_response(
    text: str,
    tool_name: str,
    tool_id: str,
    tool_input: dict[str, Any],
) -> AssistantResponse:
    """根据 text、tool_name、tool_id 和 tool_input 构造同时含解释文本与工具调用的响应，模拟模型先说明行动再调用工具。"""
    return AssistantResponse(
        content_blocks=[
            TextBlock(text=text),
            ToolUseBlock(id=tool_id, name=tool_name, input=tool_input),
        ],
        stop_reason="tool_use",
        usage={"input_tokens": 25, "output_tokens": 12},
    )


async def _stream_response(
    response: AssistantResponse,
) -> AsyncGenerator[StreamEvent, None]:
    """按真实流式顺序回放 response：先产生 text/tool_use_start 事件，再产生携带完整响应的 done 事件。"""
    for block in response.content_blocks:
        if isinstance(block, TextBlock):
            yield StreamEvent("text", block.text)
        elif isinstance(block, ToolUseBlock):
            yield StreamEvent("tool_use_start", block.name)
    yield StreamEvent("done", response)


class MockAPIClient:
    """在进程内回放预设响应的 APIClient 替代品，不进行网络访问。

    responses 为有序 AssistantResponse 列表，每次 stream_message 取出一个。usage 累计模拟用量，call_count 记录调用次数，last_messages、last_system 和 last_tools 保存最近请求以供断言。
    """

    def __init__(self, responses: list[AssistantResponse]) -> None:
        from codetrail.llm.api_client import TokenUsage
        self._responses = list(responses)
        self.usage = TokenUsage()
        self.call_count: int = 0
        self.last_messages: list[dict[str, Any]] = []
        self.last_system: str = ""
        self.last_tools: list[dict[str, Any]] | None = None
        self.requests: list[dict[str, Any]] = []

    async def close(self) -> None:
        """模拟客户端没有实际连接需要释放。"""

    async def stream_message(  # type: ignore[override]
        self,
        messages: list[dict[str, Any]],
        system: Any,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """弹出下一条预设响应并以异步生成器回放。

        捕获 messages、system 和可选 tools 供断言，累计用量与调用次数；响应队列耗尽时抛出 IndexError。使用 yield 保持与真实 stream_message 的 async for 接口一致。
        """
        self.call_count += 1
        self.last_messages = list(messages)
        self.last_system = system if isinstance(system, str) else str(system)
        self.last_tools = tools
        from copy import deepcopy
        self.requests.append(deepcopy({
            "messages": messages, "system": system, "tools": tools, "max_tokens": max_tokens,
        }))

        if not self._responses:
            raise IndexError(
                f"MockAPIClient exhausted after {self.call_count - 1} calls.  "
                "Add more responses to the constructor."
            )
        response = self._responses.pop(0)
        # 累加模拟 Token 用量。
        self.usage.add(response.usage)
        # 在函数内直接 yield 各事件，使其成为异步生成器，
        # 而不是返回生成器对象的普通协程。
        async for event in _stream_response(response):
            yield event


# ---------------------------------------------------------------------------
# 异步辅助 fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def event_loop():
    """为测试创建新的 asyncio 事件循环，并在结束时关闭，隔离使用 asyncio.run 的测试。"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()
