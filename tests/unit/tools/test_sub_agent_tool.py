"""SubAgentTool 单元测试。

覆盖名称与 schema、未注入依赖时的错误、成功委托、子 Agent 异常回传，以及进度回调注入。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codetrail.tools.base import ToolRegistry
from codetrail.tools.sub_agent_tool import SubAgentTool

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _make_wired_tool(
    tmp_path: Path,
    *,
    result_text: str = "Done. Key findings: xyz",
) -> tuple[SubAgentTool, MagicMock, ToolRegistry]:
    """返回已注入模拟依赖的 SubAgentTool。"""
    tool = SubAgentTool()
    mock_client = MagicMock()
    registry = ToolRegistry()

    tool.api_client = mock_client
    tool.parent_registry = registry
    tool.working_dir = tmp_path

    return tool, mock_client, registry


# ---------------------------------------------------------------------------
# 工具元数据
# ---------------------------------------------------------------------------

class TestSubAgentToolMetadata:
    """SubAgentTool 应提供正确的名称和 schema。"""

    def test_name_is_task(self) -> None:
        assert SubAgentTool.name == "Task"

    def test_description_is_non_empty(self) -> None:
        assert len(SubAgentTool.description) > 20

    def test_schema_has_prompt_required(self) -> None:
        schema = SubAgentTool.input_schema
        assert "prompt" in schema["required"]

    def test_schema_has_agent_type_enum(self) -> None:
        schema = SubAgentTool.input_schema
        agent_type_prop = schema["properties"]["agent_type"]
        assert "explore" in agent_type_prop["enum"]
        assert "task" in agent_type_prop["enum"]
        assert "general-purpose" in agent_type_prop["enum"]

    def test_is_not_read_only(self) -> None:
        tool = SubAgentTool()
        # Task 创建的子 Agent 可以写文件，因此不属于只读工具。
        assert tool.is_read_only is False


# ---------------------------------------------------------------------------
# 依赖未注入时的保护分支
# ---------------------------------------------------------------------------

class TestSubAgentToolGuard:
    """依赖未注入时，run 应返回错误 ToolResult。"""

    @pytest.mark.asyncio
    async def test_unwired_returns_error(self, tmp_path: Path) -> None:
        tool = SubAgentTool()
        # api_client 和 parent_registry 均为 None，尚未注入。
        result = await tool.run({"prompt": "do something"}, tmp_path)
        assert result.is_error is True
        assert "not initialised" in result.output.lower() or "SubAgentTool" in result.output

    @pytest.mark.asyncio
    async def test_only_registry_set_still_errors(self, tmp_path: Path) -> None:
        tool = SubAgentTool()
        tool.parent_registry = ToolRegistry()
        # api_client 仍为 None
        result = await tool.run({"prompt": "do something"}, tmp_path)
        assert result.is_error is True


# ---------------------------------------------------------------------------
# 成功委托
# ---------------------------------------------------------------------------

class TestSubAgentToolSuccess:
    """run 应创建 SubAgent、执行任务并返回结果。"""

    @pytest.mark.asyncio
    async def test_returns_sub_agent_result(self, tmp_path: Path) -> None:
        tool, mock_client, registry = _make_wired_tool(tmp_path)

        with patch("codetrail.core.sub_agent.SubAgent") as MockSubAgent:
            instance = MockSubAgent.return_value
            instance.run = AsyncMock(return_value="Result: success\nKey findings: abc")
            instance.turns_completed = 2

            result = await tool.run(
                {
                    "prompt": "Explore the codebase",
                    "description": "Explore codebase",
                    "agent_type": "explore",
                    "name": "code-explorer",
                },
                tmp_path,
            )

        assert result.is_error is False
        assert "success" in result.output

    @pytest.mark.asyncio
    async def test_sub_agent_receives_correct_args(self, tmp_path: Path) -> None:
        tool, mock_client, registry = _make_wired_tool(tmp_path)

        with patch("codetrail.core.sub_agent.SubAgent") as MockSubAgent:
            instance = MockSubAgent.return_value
            instance.run = AsyncMock(return_value="Result: done\nKey findings: x")
            instance.turns_completed = 1

            await tool.run(
                {
                    "prompt":      "Write tests",
                    "agent_type":  "task",
                    "name":        "test-writer",
                },
                tmp_path,
            )

        call_kwargs = MockSubAgent.call_args.kwargs
        assert call_kwargs["agent_type"] == "task"
        assert call_kwargs["name"] == "test-writer"
        assert call_kwargs["client"] is mock_client
        assert call_kwargs["parent_registry"] is registry

    @pytest.mark.asyncio
    async def test_defaults_agent_type_to_general_purpose(self, tmp_path: Path) -> None:
        tool, _, _ = _make_wired_tool(tmp_path)

        with patch("codetrail.core.sub_agent.SubAgent") as MockSubAgent:
            instance = MockSubAgent.return_value
            instance.run = AsyncMock(return_value="Result: done\nKey findings: none")
            instance.turns_completed = 1

            await tool.run({"prompt": "do task"}, tmp_path)

        call_kwargs = MockSubAgent.call_args.kwargs
        assert call_kwargs["agent_type"] == "general-purpose"

    @pytest.mark.asyncio
    async def test_empty_result_replaced_with_placeholder(self, tmp_path: Path) -> None:
        tool, _, _ = _make_wired_tool(tmp_path)

        with patch("codetrail.core.sub_agent.SubAgent") as MockSubAgent:
            instance = MockSubAgent.return_value
            instance.run = AsyncMock(return_value="")
            instance.turns_completed = 0

            result = await tool.run({"prompt": "do task"}, tmp_path)

        assert result.is_error is False
        assert result.output  # 非空占位文本

    @pytest.mark.asyncio
    async def test_progress_callback_injected(self, tmp_path: Path) -> None:
        tool, _, _ = _make_wired_tool(tmp_path)

        async def my_progress(turn: int, max_turns: int, name: str) -> None:
            pass

        tool.on_sub_agent_progress = my_progress  # type: ignore[assignment]

        with patch("codetrail.core.sub_agent.SubAgent") as MockSubAgent:
            instance = MockSubAgent.return_value
            instance.run = AsyncMock(return_value="Result: ok\nKey findings: none")
            instance.turns_completed = 1

            await tool.run({"prompt": "go"}, tmp_path)

        call_kwargs = MockSubAgent.call_args.kwargs
        assert call_kwargs["on_progress"] is my_progress


# ---------------------------------------------------------------------------
# 错误回传
# ---------------------------------------------------------------------------

class TestSubAgentToolErrors:
    """run 应捕获子 Agent 异常并返回错误 ToolResult。"""

    @pytest.mark.asyncio
    async def test_sub_agent_exception_returns_error(self, tmp_path: Path) -> None:
        tool, _, _ = _make_wired_tool(tmp_path)

        with patch("codetrail.core.sub_agent.SubAgent") as MockSubAgent:
            instance = MockSubAgent.return_value
            instance.run = AsyncMock(side_effect=RuntimeError("network failure"))
            instance.turns_completed = 0

            result = await tool.run({"prompt": "do it", "name": "failing-agent"}, tmp_path)

        assert result.is_error is True
        assert "failing-agent" in result.output
        assert "network failure" in result.output

    @pytest.mark.asyncio
    async def test_uses_effective_working_dir_from_tool(self, tmp_path: Path) -> None:
        """工具已注入的 working_dir 应优先于本次调用目录。"""
        alt_dir = tmp_path / "alt"
        alt_dir.mkdir()
        tool, _, _ = _make_wired_tool(tmp_path)
        tool.working_dir = alt_dir

        with patch("codetrail.core.sub_agent.SubAgent") as MockSubAgent:
            instance = MockSubAgent.return_value
            instance.run = AsyncMock(return_value="Result: ok\nKey findings: none")
            instance.turns_completed = 1

            await tool.run({"prompt": "task"}, tmp_path)

        call_kwargs = MockSubAgent.call_args.kwargs
        assert call_kwargs["working_dir"] == alt_dir

