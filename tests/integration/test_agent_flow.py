"""Agent 完整对话链路的集成测试。

使用模拟 APIClient，连接 Agent.run、ToolRegistry 和真实工具，不调用远端模型。覆盖普通问答、单工具、多轮工具、子 Agent、自动批准、轮数上限和错误回传。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from codetrail.config.settings import Settings
from codetrail.core.agent import Agent, AgentCallbacks
from codetrail.tools import create_tool_registry
from codetrail.tools.base import BaseTool, ToolRegistry, ToolResult
from tests.conftest import (
    MockAPIClient,
    make_text_response,
    make_tool_use_response,
)

# ---------------------------------------------------------------------------
# 测试 fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def full_settings(tmp_path: Path) -> Settings:
    """使用真实临时工作目录并开启自动批准的测试配置。"""
    return Settings(
        api_key="integration-test-key",
        model="test-model",
        max_tokens=1024,
        max_turns=10,
        auto_approve=True,
        working_dir=tmp_path,
    )


@pytest.fixture
def full_registry(tmp_path: Path) -> ToolRegistry:
    """包含全部 9 个内置工具的注册表。"""
    return create_tool_registry()


# ---------------------------------------------------------------------------
# 无工具的简单问答
# ---------------------------------------------------------------------------

class TestSimpleQA:
    """没有工具调用时，Agent 应返回模型文本。"""

    @pytest.mark.asyncio
    async def test_single_turn_text_response(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
    ) -> None:
        agent = Agent(full_settings, full_registry)
        agent.client = MockAPIClient([
            make_text_response("The answer is 42."),
        ])
        result = await agent.run("What is the answer?")
        assert result == "The answer is 42."

    @pytest.mark.asyncio
    async def test_streaming_callbacks_invoked(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
    ) -> None:
        received_chunks: list[str] = []
        callbacks = AgentCallbacks(on_text=received_chunks.append)
        agent = Agent(full_settings, full_registry, callbacks)
        agent.client = MockAPIClient([make_text_response("streamed")])
        await agent.run("hi")
        assert received_chunks == ["streamed"]


# ---------------------------------------------------------------------------
# 单次工具调用
# ---------------------------------------------------------------------------

class TestSingleToolCall:
    """Agent 应执行一次工具，并在两次 API 往返内完成。"""

    @pytest.mark.asyncio
    async def test_bash_tool_executed_via_agent(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        """创建真实临时文件，并通过 Agent 调用 Read 读取。"""
        target = tmp_path / "greeting.txt"
        target.write_text("hello from file")

        agent = Agent(full_settings, full_registry)
        agent.client = MockAPIClient([
            # 模型请求读取文件。
            make_tool_use_response(
                "Read", "tu-1",
                {"path": str(target)},
            ),
            # 看到工具结果后，模型给出回答。
            make_text_response("The file contains: hello from file"),
        ])
        result = await agent.run("Read the greeting.txt file")
        assert "hello from file" in result or result == "The file contains: hello from file"

    @pytest.mark.asyncio
    async def test_write_tool_creates_file(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        dest = tmp_path / "output.txt"
        agent = Agent(full_settings, full_registry)
        agent.client = MockAPIClient([
            make_tool_use_response(
                "Write", "tu-1",
                {"path": str(dest), "content": "created by agent"},
            ),
            make_text_response("File written."),
        ])
        await agent.run("Write a file")
        assert dest.exists()
        assert dest.read_text() == "created by agent"

    @pytest.mark.asyncio
    async def test_tool_callbacks_fired(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        tool_starts: list[str] = []
        tool_ends: list[str] = []
        callbacks = AgentCallbacks(
            on_tool_start=lambda n, _: tool_starts.append(n),
            on_tool_end=lambda n, _: tool_ends.append(n),
        )
        agent = Agent(full_settings, full_registry, callbacks)
        agent.client = MockAPIClient([
            make_tool_use_response("Glob", "tu-1", {"pattern": "*.py"}),
            make_text_response("done"),
        ])
        await agent.run("find python files")
        assert "Glob" in tool_starts
        assert "Glob" in tool_ends


# ---------------------------------------------------------------------------
# 多轮工具循环
# ---------------------------------------------------------------------------

class TestMultiTurnToolLoop:
    """模型连续请求多批工具时，Agent 应正确循环。"""

    @pytest.mark.asyncio
    async def test_two_sequential_tool_calls(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        file_a = tmp_path / "a.txt"
        file_b = tmp_path / "b.txt"
        file_a.write_text("A content")
        file_b.write_text("B content")

        agent = Agent(full_settings, full_registry)
        agent.client = MockAPIClient([
            make_tool_use_response("Read", "tu-1", {"path": str(file_a)}),
            make_tool_use_response("Read", "tu-2", {"path": str(file_b)}),
            make_text_response("Both files read."),
        ])
        result = await agent.run("Read both files")
        assert result == "Both files read."
        assert agent.turn_count == 3

    @pytest.mark.asyncio
    async def test_max_turns_stops_loop(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        full_settings.max_turns = 2
        agent = Agent(full_settings, full_registry)
        # 提供超过 max_turns 的响应以验证上限。
        agent.client = MockAPIClient([
            make_tool_use_response("Glob", "tu-1", {"pattern": "*.py"}),
            make_tool_use_response("Glob", "tu-2", {"pattern": "*.txt"}),
            make_tool_use_response("Glob", "tu-3", {"pattern": "*.md"}),
            make_text_response("done"),
        ])
        await agent.run("loop many times")
        assert agent.turn_count <= full_settings.max_turns


# ---------------------------------------------------------------------------
# 子 Agent 集成
# ---------------------------------------------------------------------------

class TestSubAgentIntegration:
    """Agent 与 SubAgentTool 应协作创建并运行子 Agent。"""

    @pytest.mark.asyncio
    async def test_task_tool_spawns_sub_agent(
        self,
        full_settings: Settings,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        """验证 Task 可被调用并运行子 Agent。"""
        progress_calls: list[tuple[int, int, str]] = []

        async def on_progress(turn: int, max_turns: int, name: str) -> None:
            progress_calls.append((turn, max_turns, name))

        callbacks = AgentCallbacks(on_sub_agent_progress=on_progress)
        agent = Agent(full_settings, full_registry, callbacks)

        # 父 Agent 调用 Task。
        parent_client = MockAPIClient([
            make_tool_use_response(
                "Task", "tu-1",
                {
                    "prompt":       "List all files in the working directory.",
                    "description":  "List files",
                    "agent_type":   "explore",
                    "name":         "file-lister",
                },
            ),
            make_text_response("Sub-agent completed."),
        ])
        agent.client = parent_client

        # 子 Agent 的 API 请求也必须模拟。
        # 注入依赖后，再替换 SubAgentTool 上的客户端。
        from codetrail.tools.sub_agent_tool import SubAgentTool
        sat = full_registry.get("Task")
        assert isinstance(sat, SubAgentTool)

        # 将共享客户端替换为能处理子任务请求的 mock。
        sub_client = MockAPIClient([
            make_text_response(
                "Scope: List files\nResult: Found 0 files\nKey files: none"
            ),
        ])
        # 重新建立依赖连接，使 SubAgentTool 使用模拟客户端。
        agent.client = parent_client
        sat.api_client = sub_client  # 子 Agent 使用单独的 mock。

        result = await agent.run("Use a sub-agent to list files")
        # 父 Agent 最终应输出完整回答。
        assert "Sub-agent" in result or "completed" in result.lower()


# ---------------------------------------------------------------------------
# 错误处理
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """验证工具失败及错误处理路径。"""

    @pytest.mark.asyncio
    async def test_tool_error_is_fed_back_to_model(
        self,
        full_settings: Settings,
        tmp_path: Path,
    ) -> None:
        """错误 tool_result 应加入历史，并继续下一轮模型请求。"""

        class _AlwaysErrorTool(BaseTool):
            name = "ErrTool"
            description = "Always errors."
            input_schema: dict[str, Any] = {
                "type": "object",
                "properties": {"x": {"type": "string"}},
            }
            is_read_only = True

            async def run(self, input_data, working_dir):
                return ToolResult("Something went wrong", is_error=True)

        registry = ToolRegistry()
        registry.register(_AlwaysErrorTool())

        agent = Agent(full_settings, registry)
        agent.client = MockAPIClient([
            make_tool_use_response("ErrTool", "tu-1", {"x": "y"}),
            make_text_response("I see the error, I'll handle it."),
        ])
        result = await agent.run("Try the error tool")
        # Agent 不应崩溃；模型应看到错误并继续回答。
        assert result == "I see the error, I'll handle it."

    @pytest.mark.asyncio
    async def test_unknown_tool_produces_error_result(
        self,
        full_settings: Settings,
        tmp_path: Path,
    ) -> None:
        registry = ToolRegistry()  # 空注册表
        agent = Agent(full_settings, registry)
        agent.client = MockAPIClient([
            make_tool_use_response("UnknownTool", "tu-1", {}),
            make_text_response("Handled unknown tool."),
        ])
        result = await agent.run("call an unknown tool")
        assert result == "Handled unknown tool."
