"""codetrail.llm.api_client 相关数据对象与模拟客户端的单元测试。

使用 conftest.py 的 MockAPIClient 避免真实网络调用；这些测试不等于验证了 SDK 的 HTTP 层或实际服务端行为。
"""

from __future__ import annotations

import pytest

from codetrail.llm.api_client import (
    AssistantResponse,
    StreamEvent,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
)
from tests.conftest import make_text_response, make_tool_use_response

# ---------------------------------------------------------------------------
# TokenUsage 用量对象
# ---------------------------------------------------------------------------

class TestTokenUsage:
    """TokenUsage 应正确累加各类 Token 计数。"""

    def test_initial_counts_are_zero(self) -> None:
        u = TokenUsage()
        assert u.input_tokens == 0
        assert u.output_tokens == 0
        assert u.cache_read_tokens == 0
        assert u.cache_creation_tokens == 0

    def test_total_is_sum_of_input_and_output(self) -> None:
        u = TokenUsage(input_tokens=10, output_tokens=5)
        assert u.total == 15

    def test_add_accumulates_tokens(self) -> None:
        u = TokenUsage()
        u.add({"input_tokens": 100, "output_tokens": 50})
        u.add({"input_tokens": 200, "output_tokens": 100})
        assert u.input_tokens == 300
        assert u.output_tokens == 150

    def test_add_handles_cache_tokens(self) -> None:
        u = TokenUsage()
        u.add({
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 30,
        })
        assert u.cache_read_tokens == 20
        assert u.cache_creation_tokens == 30

    def test_add_ignores_missing_keys(self) -> None:
        """usage 缺少可选字段时，add 不应抛出异常。"""
        u = TokenUsage()
        u.add({})  # 没有任何字段也不应抛出异常
        assert u.total == 0

    def test_add_handles_null_optional_cache_counts(self) -> None:
        u = TokenUsage(cache_read_tokens=7, cache_creation_tokens=2)
        u.add({
            "input_tokens": 10, "output_tokens": 5,
            "cache_read_input_tokens": None, "cache_creation_input_tokens": None,
        })
        assert u.total == 15
        assert u.cache_read_tokens == 7
        assert u.cache_creation_tokens == 2

    def test_summary_format(self) -> None:
        u = TokenUsage(input_tokens=1000, output_tokens=500)
        summary = u.summary()
        assert "1,000" in summary
        assert "500" in summary

    def test_summary_includes_cache_read_when_nonzero(self) -> None:
        u = TokenUsage(input_tokens=10, output_tokens=5, cache_read_tokens=99)
        assert "cache_read" in u.summary()

    def test_summary_omits_cache_read_when_zero(self) -> None:
        u = TokenUsage(input_tokens=10, output_tokens=5, cache_read_tokens=0)
        assert "cache_read" not in u.summary()


# ---------------------------------------------------------------------------
# AssistantResponse 响应对象
# ---------------------------------------------------------------------------

class TestAssistantResponse:
    """AssistantResponse 应提供正确的派生属性。"""

    def test_text_concatenates_text_blocks(self) -> None:
        resp = AssistantResponse(
            content_blocks=[
                TextBlock(text="Hello "),
                TextBlock(text="world!"),
            ],
            stop_reason="end_turn",
            usage={},
        )
        assert resp.text == "Hello world!"

    def test_text_skips_tool_use_blocks(self) -> None:
        resp = AssistantResponse(
            content_blocks=[
                TextBlock(text="before"),
                ToolUseBlock(id="tu1", name="Bash", input={"command": "ls"}),
                TextBlock(text="after"),
            ],
            stop_reason="tool_use",
            usage={},
        )
        assert resp.text == "beforeafter"

    def test_text_is_empty_when_no_text_blocks(self) -> None:
        resp = AssistantResponse(
            content_blocks=[
                ToolUseBlock(id="tu1", name="Bash", input={}),
            ],
            stop_reason="tool_use",
            usage={},
        )
        assert resp.text == ""

    def test_tool_uses_extracts_tool_use_blocks(self) -> None:
        tu = ToolUseBlock(id="tu1", name="Read", input={"path": "file.py"})
        resp = AssistantResponse(
            content_blocks=[TextBlock(text="hi"), tu],
            stop_reason="tool_use",
            usage={},
        )
        assert resp.tool_uses == [tu]

    def test_has_tool_use_true_when_stop_reason_is_tool_use(self) -> None:
        resp = make_tool_use_response("Bash", "id1", {"command": "ls"})
        assert resp.has_tool_use is True

    def test_has_tool_use_false_when_end_turn(self) -> None:
        resp = make_text_response("done")
        assert resp.has_tool_use is False

    def test_tool_uses_is_empty_when_no_tool_blocks(self) -> None:
        resp = make_text_response("no tools")
        assert resp.tool_uses == []


# ---------------------------------------------------------------------------
# StreamEvent 流事件对象
# ---------------------------------------------------------------------------

class TestStreamEvent:
    """StreamEvent 应正确保存类型和数据。"""

    def test_text_event(self) -> None:
        ev = StreamEvent("text", "hello")
        assert ev.type == "text"
        assert ev.data == "hello"

    def test_done_event_carries_response(self) -> None:
        resp = make_text_response("result")
        ev = StreamEvent("done", resp)
        assert ev.type == "done"
        assert ev.data is resp

    def test_default_data_is_none(self) -> None:
        ev = StreamEvent("thinking_start")
        assert ev.data is None


# ---------------------------------------------------------------------------
# 来自 conftest 的 MockAPIClient
# ---------------------------------------------------------------------------

class TestMockAPIClient:
    """验证供其他测试复用的 MockAPIClient。"""

    @pytest.mark.asyncio
    async def test_streams_text_response(self) -> None:
        from tests.conftest import MockAPIClient
        client = MockAPIClient([make_text_response("hello")])

        events: list[StreamEvent] = []
        async for ev in client.stream_message(messages=[], system="sys"):
            events.append(ev)

        assert any(e.type == "text" for e in events)
        assert events[-1].type == "done"
        assert events[-1].data.text == "hello"

    @pytest.mark.asyncio
    async def test_streams_tool_use_response(self) -> None:
        from tests.conftest import MockAPIClient
        client = MockAPIClient([
            make_tool_use_response("Bash", "id-1", {"command": "ls"}),
        ])

        events = [ev async for ev in client.stream_message(messages=[], system="sys")]
        done = events[-1]
        assert done.type == "done"
        assert done.data.has_tool_use is True

    @pytest.mark.asyncio
    async def test_accumulates_usage(self) -> None:
        from tests.conftest import MockAPIClient
        client = MockAPIClient([
            make_text_response("first"),
            make_text_response("second"),
        ])
        async for _ in client.stream_message([], "s"):
            pass
        async for _ in client.stream_message([], "s"):
            pass
        # 两次调用后，用量应累加两次。
        assert client.usage.input_tokens > 0
        assert client.call_count == 2

    @pytest.mark.asyncio
    async def test_raises_when_exhausted(self) -> None:
        from tests.conftest import MockAPIClient
        client = MockAPIClient([make_text_response("only one")])
        async for _ in client.stream_message([], "s"):
            pass
        with pytest.raises(IndexError):
            async for _ in client.stream_message([], "s"):
                pass
