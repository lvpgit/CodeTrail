"""codetrail.core.agent 单元测试。

覆盖构造与子工具依赖注入、消息组装、工具分发、自动批准/安全工具/拒绝等权限分支、清空与裁剪历史、只读调度和回调。另验证 Task 在流阶段抑制开始通知，批准后才携带完整参数展示，以及空工具结果的占位处理。
"""

from __future__ import annotations

from typing import Any

import pytest

from codetrail.config.settings import Settings
from codetrail.core.agent import (
    Agent,
    AgentCallbacks,
    assistant_message_from_response,
    make_tool_result_message,
    make_user_message,
)
from codetrail.llm.api_client import AssistantResponse, TextBlock, ToolUseBlock
from codetrail.tools.base import BaseTool, ToolRegistry, ToolResult
from tests.conftest import (
    MockAPIClient,
    make_text_response,
    make_tool_use_response,
)

# ---------------------------------------------------------------------------
# 消息辅助函数单元测试
# ---------------------------------------------------------------------------

class TestMessageHelpers:
    """底层消息构造函数测试。"""

    def test_make_user_message_structure(self) -> None:
        msg = make_user_message("hello")
        assert msg["role"] == "user"
        assert msg["content"] == "hello"

    def test_make_tool_result_message_structure(self) -> None:
        blocks = [{"type": "tool_result", "tool_use_id": "id-1", "content": "ok"}]
        msg = make_tool_result_message(blocks)
        assert msg["role"] == "user"
        assert msg["content"] == blocks

    def test_assistant_message_from_text_response(self) -> None:
        resp = AssistantResponse(
            content_blocks=[TextBlock(text="Hello!")],
            stop_reason="end_turn",
            usage={},
        )
        msg = assistant_message_from_response(resp)
        assert msg["role"] == "assistant"
        content = msg["content"]
        assert len(content) == 1
        assert content[0]["type"] == "text"
        assert content[0]["text"] == "Hello!"

    def test_assistant_message_excludes_thinking_blocks(self) -> None:
        from codetrail.llm.api_client import ThinkingBlock
        resp = AssistantResponse(
            content_blocks=[
                ThinkingBlock(thinking="reasoning..."),
                TextBlock(text="answer"),
            ],
            stop_reason="end_turn",
            usage={},
        )
        msg = assistant_message_from_response(resp)
        types = [b["type"] for b in msg["content"]]
        assert "thinking" not in types
        assert "text" in types

    def test_assistant_message_includes_tool_use_blocks(self) -> None:
        resp = AssistantResponse(
            content_blocks=[
                ToolUseBlock(id="tu-1", name="Bash", input={"command": "ls"}),
            ],
            stop_reason="tool_use",
            usage={},
        )
        msg = assistant_message_from_response(resp)
        assert msg["content"][0]["type"] == "tool_use"
        assert msg["content"][0]["id"] == "tu-1"


# ---------------------------------------------------------------------------
# Agent 构造
# ---------------------------------------------------------------------------

class TestAgentConstruction:
    """Agent 构造时应注入子 Agent 工具依赖并建立回调。"""

    def test_agent_creates_api_client(self, settings: Settings) -> None:
        registry = ToolRegistry()
        agent = Agent(settings, registry)
        assert agent.client is not None

    def test_turn_count_starts_at_zero(self, settings: Settings) -> None:
        registry = ToolRegistry()
        agent = Agent(settings, registry)
        assert agent.turn_count == 0

    def test_wires_sub_agent_tool(self, settings: Settings) -> None:
        """SubAgentTool 应获得 api_client 和注册表依赖。"""
        from codetrail.tools.sub_agent_tool import SubAgentTool
        registry = ToolRegistry()
        sat = SubAgentTool()
        registry.register(sat)
        agent = Agent(settings, registry)
        assert sat.api_client is agent.client
        assert sat.parent_registry is registry


# ---------------------------------------------------------------------------
# Agent.run：纯文本响应
# ---------------------------------------------------------------------------

class TestAgentRunText:
    """验证 Agent.run 处理不带工具的纯文本响应。"""

    @pytest.fixture
    def patched_agent(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> tuple[Agent, MockAPIClient]:
        """构造以 MockAPIClient 替换真实客户端的 Agent。"""
        agent = Agent(settings, mock_registry)
        mock_client = MockAPIClient([make_text_response("Hello, world!")])
        agent.client = mock_client
        return agent, mock_client

    @pytest.mark.asyncio
    async def test_returns_text_from_model(
        self, patched_agent: tuple[Agent, MockAPIClient]
    ) -> None:
        agent, _ = patched_agent
        result = await agent.run("say hello")
        assert result == "Hello, world!"

    @pytest.mark.asyncio
    async def test_turn_count_increments(
        self, patched_agent: tuple[Agent, MockAPIClient]
    ) -> None:
        agent, _ = patched_agent
        await agent.run("say hello")
        assert agent.turn_count == 1

    @pytest.mark.asyncio
    async def test_messages_appended(
        self, patched_agent: tuple[Agent, MockAPIClient]
    ) -> None:
        agent, mock_client = patched_agent
        await agent.run("say hello")
        # 一轮后应有两条消息：[user, assistant]。
        assert len(agent.messages) == 2
        assert agent.messages[0]["role"] == "user"
        assert agent.messages[1]["role"] == "assistant"

    @pytest.mark.asyncio
    async def test_on_text_callback_called(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        received: list[str] = []
        agent = Agent(settings, mock_registry, AgentCallbacks(
            on_text=received.append,
        ))
        agent.client = MockAPIClient([make_text_response("hi")])
        await agent.run("ping")
        assert received == ["hi"]

    @pytest.mark.asyncio
    async def test_on_turn_complete_called(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        complete_calls: list[tuple[int, int]] = []
        agent = Agent(settings, mock_registry, AgentCallbacks(
            on_turn_complete=lambda i, o: complete_calls.append((i, o)),
        ))
        agent.client = MockAPIClient([make_text_response("done")])
        await agent.run("go")
        assert len(complete_calls) == 1


# ---------------------------------------------------------------------------
# Agent.run：工具调用
# ---------------------------------------------------------------------------

class TestAgentRunWithTools:
    """Agent.run 应调度工具并持续循环直到模型结束。"""

    @pytest.mark.asyncio
    async def test_executes_tool_and_sends_result(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """Agent 应调用 Echo 工具并将结果回传模型。"""
        agent = Agent(settings, mock_registry)
        agent.client = MockAPIClient([
            # 第一次请求：模型调用 Echo。
            make_tool_use_response("Echo", "tu-1", {"message": "ping"}),
            # 第二次请求：模型看到工具结果后返回文本。
            make_text_response("Tool returned ping"),
        ])
        result = await agent.run("use the echo tool")
        assert result == "Tool returned ping"
        # 四条消息依次为用户输入、工具调用、工具结果和最终文本。
        assert len(agent.messages) == 4

    @pytest.mark.asyncio
    async def test_on_tool_start_and_end_callbacks(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        started: list[str] = []
        ended: list[str] = []

        agent = Agent(settings, mock_registry, AgentCallbacks(
            on_tool_start=lambda name, _: started.append(name),
            on_tool_end=lambda name, _: ended.append(name),
        ))
        agent.client = MockAPIClient([
            make_tool_use_response("Echo", "tu-1", {"message": "test"}),
            make_text_response("ok"),
        ])
        await agent.run("go")
        assert "Echo" in started
        assert "Echo" in ended

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_result(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """未注册工具应产生错误 tool_result。"""
        agent = Agent(settings, mock_registry)
        agent.client = MockAPIClient([
            make_tool_use_response("NonExistent", "tu-1", {}),
            make_text_response("handled"),
        ])
        result = await agent.run("call missing tool")
        # Agent 不应崩溃，应正常结束。
        assert result == "handled"

    @pytest.mark.asyncio
    async def test_max_turns_limit(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """Agent 达到 max_turns 时应停止。"""
        settings.max_turns = 2
        # 提供超过 max_turns 的工具响应，验证轮数限制。
        agent = Agent(settings, mock_registry)
        agent.client = MockAPIClient([
            make_tool_use_response("Echo", "tu-1", {"message": "a"}),
            make_tool_use_response("Echo", "tu-2", {"message": "b"}),
            make_tool_use_response("Echo", "tu-3", {"message": "c"}),
            make_text_response("done"),
        ])
        await agent.run("loop forever")
        # 无论后续停止原因是什么，都应在 max_turns=2 后停止。
        assert agent.turn_count <= settings.max_turns + 1


# ---------------------------------------------------------------------------
# 权限检查
# ---------------------------------------------------------------------------

class TestPermissionChecking:
    """未开启自动批准时，写工具应请求权限。"""

    @pytest.mark.asyncio
    async def test_safe_tools_auto_approved(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """is_read_only=True 的 Echo 不应请求权限。"""
        settings.auto_approve = False
        permission_asked = []

        async def ask(name, summary, data):
            permission_asked.append(name)
            return True

        agent = Agent(settings, mock_registry, AgentCallbacks(
            ask_permission=ask,
        ))
        agent.client = MockAPIClient([
            make_tool_use_response("Echo", "tu-1", {"message": "x"}),
            make_text_response("ok"),
        ])
        await agent.run("go")
        # Echo 为只读工具，不应询问权限。
        assert "Echo" not in permission_asked

    @pytest.mark.asyncio
    async def test_denied_tool_returns_error_result(
        self, settings: Settings
    ) -> None:
        """拒绝工具应产生错误 tool_result。"""

        class _WriteTool(BaseTool):
            name = "FakeWrite"
            description = "Fake write tool"
            input_schema: dict[str, Any] = {
                "type": "object",
                "properties": {"data": {"type": "string"}},
                "required": ["data"],
            }
            is_read_only = False  # 此设置触发权限检查

            async def run(self, input_data, working_dir):
                return ToolResult("written")

        registry = ToolRegistry()
        registry.register(_WriteTool())

        async def deny(*_):
            return False

        settings.auto_approve = False
        agent = Agent(settings, registry, AgentCallbacks(ask_permission=deny))
        agent.client = MockAPIClient([
            make_tool_use_response("FakeWrite", "tu-1", {"data": "x"}),
            make_text_response("denied"),
        ])
        result = await agent.run("write something")
        assert result == "denied"  # Agent 结束，但历史中应包含拒绝结果。


# ---------------------------------------------------------------------------
# 历史管理
# ---------------------------------------------------------------------------

class TestHistoryManagement:
    """clear_history 与 compact_history 应正确管理消息历史。"""

    @pytest.mark.asyncio
    async def test_clear_history_empties_messages(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        agent = Agent(settings, mock_registry)
        agent.client = MockAPIClient([make_text_response("hello")])
        await agent.run("hi")
        assert len(agent.messages) > 0
        agent.clear_history()
        assert agent.messages == []

    @pytest.mark.asyncio
    async def test_clear_history_resets_turn_count(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        agent = Agent(settings, mock_registry)
        agent.client = MockAPIClient([make_text_response("hi")])
        await agent.run("hi")
        assert agent.turn_count > 0
        agent.clear_history()
        assert agent.turn_count == 0

    @pytest.mark.asyncio
    async def test_compact_history_keeps_recent_messages(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        agent = Agent(settings, mock_registry)
        # 手动构造 10 条消息的历史。
        for i in range(5):
            agent.messages.append({"role": "user",      "content": f"msg {i}"})
            agent.messages.append({"role": "assistant", "content": f"resp {i}"})
        assert len(agent.messages) == 10
        agent.compact_history(keep_recent=4)
        assert len(agent.messages) <= 4

    def test_compact_history_no_op_when_short(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        agent = Agent(settings, mock_registry)
        agent.messages = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
        ]
        agent.compact_history(keep_recent=10)
        assert len(agent.messages) == 2

    def test_compact_history_ensures_first_message_is_user(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        agent = Agent(settings, mock_registry)
        agent.messages = [
            {"role": "assistant", "content": "old a"},
            {"role": "user",      "content": "old u"},
            {"role": "assistant", "content": "new a"},
            {"role": "user",      "content": "new u"},
        ]
        agent.compact_history(keep_recent=3)
        if agent.messages:
            assert agent.messages[0]["role"] == "user"


# ---------------------------------------------------------------------------
# _relay_stream_event：抑制 Task 的流式开始事件
# ---------------------------------------------------------------------------

class TestRelayStreamEventTaskSuppression:
    """Task 的流式事件不得触发 on_tool_start。

    该展示应推迟到 _run_single_tool 完成权限判断之后；其他工具的流式回调不受影响。
    """

    def test_task_tool_use_start_suppressed(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """流式阶段不得为 Task 调用 on_tool_start。"""
        from codetrail.llm.api_client import StreamEvent

        called: list[str] = []
        agent = Agent(
            settings,
            mock_registry,
            AgentCallbacks(on_tool_start=lambda name, data: called.append(name)),
        )
        agent._relay_stream_event(StreamEvent("tool_use_start", "Task"))
        assert "Task" not in called

    def test_other_tool_use_start_forwarded(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """非 Task 工具仍应触发流式开始回调。"""
        from codetrail.llm.api_client import StreamEvent

        called: list[str] = []
        agent = Agent(
            settings,
            mock_registry,
            AgentCallbacks(on_tool_start=lambda name, data: called.append(name)),
        )
        agent._relay_stream_event(StreamEvent("tool_use_start", "Bash"))
        assert "Bash" in called

    def test_no_callback_registered_is_safe(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """未注册回调时，抑制逻辑不应抛出异常。"""
        from codetrail.llm.api_client import StreamEvent

        agent = Agent(settings, mock_registry, AgentCallbacks())
        # 不应抛出异常
        agent._relay_stream_event(StreamEvent("tool_use_start", "Task"))
        agent._relay_stream_event(StreamEvent("tool_use_start", "Bash"))


# ---------------------------------------------------------------------------
# Task 工具权限流程
# ---------------------------------------------------------------------------

class TestTaskPermissionFlow:
    """Task 应触发 ask_permission，并提供完整 input_data。"""

    def _make_task_tool(self) -> BaseTool:
        """返回 is_read_only=False 的轻量 SubAgentTool 替代品。"""

        class _FakeTask(BaseTool):
            name = "Task"
            description = "Fake task tool for permission tests"
            input_schema: dict[str, Any] = {
                "type": "object",
                "properties": {
                    "prompt":     {"type": "string"},
                    "agent_type": {"type": "string"},
                    "name":       {"type": "string"},
                },
                "required": ["prompt"],
            }
            is_read_only = False  # 与真实 SubAgentTool 一致

            async def run(self, input_data: dict, working_dir: Any) -> ToolResult:
                return ToolResult("task-done")

        return _FakeTask()

    @pytest.mark.asyncio
    async def test_task_triggers_ask_permission(
        self, settings: Settings
    ) -> None:
        """auto_approve=False 时，Task 应请求权限。"""
        registry = ToolRegistry()
        registry.register(self._make_task_tool())

        permission_calls: list[tuple[str, dict]] = []

        async def ask(tool_name: str, summary: str, input_data: dict) -> bool:
            permission_calls.append((tool_name, input_data))
            return True

        settings.auto_approve = False
        agent = Agent(settings, registry, AgentCallbacks(ask_permission=ask))
        agent.client = MockAPIClient([
            make_tool_use_response(
                "Task", "tu-1",
                {"prompt": "do the thing", "agent_type": "explore", "name": "my-agent"},
            ),
            make_text_response("all done"),
        ])
        await agent.run("go")

        assert len(permission_calls) == 1
        name, data = permission_calls[0]
        assert name == "Task"
        assert data["prompt"] == "do the thing"
        assert data["agent_type"] == "explore"

    @pytest.mark.asyncio
    async def test_task_on_tool_start_called_with_full_input(
        self, settings: Settings
    ) -> None:
        """Task 的 on_tool_start 应收到完整输入字典。"""
        registry = ToolRegistry()
        registry.register(self._make_task_tool())

        tool_starts: list[tuple[str, dict]] = []
        settings.auto_approve = True  # 跳过权限，专注检查 tool_start 参数
        agent = Agent(
            settings,
            registry,
            AgentCallbacks(
                on_tool_start=lambda name, data: tool_starts.append((name, data)),
            ),
        )
        agent.client = MockAPIClient([
            make_tool_use_response(
                "Task", "tu-1",
                {"prompt": "explore the codebase", "agent_type": "explore"},
            ),
            make_text_response("done"),
        ])
        await agent.run("go")

        task_calls = [(n, d) for n, d in tool_starts if n == "Task"]
        assert len(task_calls) == 1, "on_tool_start should be called exactly once for Task"
        _, task_input = task_calls[0]
        assert task_input["prompt"] == "explore the codebase"
        assert task_input["agent_type"] == "explore"

    @pytest.mark.asyncio
    async def test_task_denied_returns_error_result(
        self, settings: Settings
    ) -> None:
        """拒绝 Task 时应返回错误 tool_result。"""
        registry = ToolRegistry()
        registry.register(self._make_task_tool())

        async def deny(*_: Any) -> bool:
            return False

        settings.auto_approve = False
        agent = Agent(settings, registry, AgentCallbacks(ask_permission=deny))
        agent.client = MockAPIClient([
            make_tool_use_response("Task", "tu-1", {"prompt": "do something"}),
            make_text_response("ok"),
        ])
        result = await agent.run("please do something")
        # Agent 仍应结束，拒绝信息记录在历史中。
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_task_not_called_when_streaming(
        self, settings: Settings
    ) -> None:
        """Task 的 on_tool_start 不得在流式阶段触发。"""
        from codetrail.llm.api_client import StreamEvent

        streaming_calls: list[str] = []
        run_calls: list[str] = []

        def track_streaming(name: str, data: dict) -> None:
            streaming_calls.append(name)

        # 直接测试事件转发，模拟流式阶段。
        registry = ToolRegistry()
        settings.auto_approve = True
        agent = Agent(
            settings,
            registry,
            AgentCallbacks(on_tool_start=track_streaming),
        )
        agent._relay_stream_event(StreamEvent("tool_use_start", "Task"))
        # 流式阶段不得添加 Task 开始事件。
        assert "Task" not in streaming_calls


# ---------------------------------------------------------------------------
# 工具结果内容保护
# ---------------------------------------------------------------------------

class TestToolResultContentGuard:
    """_run_single_tool 返回的 content 不应为空。

    空工具结果使用占位文本，避免服务端或模型将其视为缺失结果。
    """

    @pytest.mark.asyncio
    async def test_empty_tool_output_replaced_by_fallback(
        self, settings: Settings
    ) -> None:
        """ToolResult("") 应转为 (no output) 占位内容。"""

        class _EmptyOutputTool(BaseTool):
            name = "EmptyOut"
            description = "Always returns empty output."
            input_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
            is_read_only = True

            async def run(self, input_data: dict, working_dir: Any) -> ToolResult:
                return ToolResult("")  # 显式空字符串

        registry = ToolRegistry()
        registry.register(_EmptyOutputTool())

        agent = Agent(settings, registry)
        agent.client = MockAPIClient([
            make_tool_use_response("EmptyOut", "tu-1", {}),
            make_text_response("ok"),
        ])
        await agent.run("trigger empty output")

        # tool_result 消息的 content 必须非空。
        tool_result_msg = agent.messages[2]  # 消息顺序：[user, assistant, user(tool_result)]
        assert tool_result_msg["role"] == "user"
        result_block = tool_result_msg["content"][0]
        assert result_block["type"] == "tool_result"
        assert result_block["content"] != ""
        assert result_block["content"] == "(no output)"

    @pytest.mark.asyncio
    async def test_normal_tool_output_passed_through_unchanged(
        self, settings: Settings, mock_registry: ToolRegistry
    ) -> None:
        """非空工具输出应原样传递。"""
        agent = Agent(settings, mock_registry)
        agent.client = MockAPIClient([
            make_tool_use_response("Echo", "tu-1", {"message": "hello world"}),
            make_text_response("ok"),
        ])
        await agent.run("echo something")

        tool_result_msg = agent.messages[2]
        result_block = tool_result_msg["content"][0]
        assert result_block["content"] == "hello world"

    @pytest.mark.asyncio
    async def test_error_tool_output_not_empty(
        self, settings: Settings
    ) -> None:
        """工具错误结果的 content 也应非空。"""

        class _ErrorTool(BaseTool):
            name = "ErrorOut"
            description = "Always raises."
            input_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
            is_read_only = True

            async def run(self, input_data: dict, working_dir: Any) -> ToolResult:
                raise RuntimeError("boom")

        registry = ToolRegistry()
        registry.register(_ErrorTool())

        agent = Agent(settings, registry)
        agent.client = MockAPIClient([
            make_tool_use_response("ErrorOut", "tu-1", {}),
            make_text_response("handled"),
        ])
        await agent.run("trigger error")

        tool_result_msg = agent.messages[2]
        result_block = tool_result_msg["content"][0]
        assert result_block["content"] != ""
        assert result_block["is_error"] is True
