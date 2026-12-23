"""子 Agent 单元测试。

覆盖类型构造、工具筛选、排除 Task 防递归、运行结果、进度与工具回调、轮数耗尽标记及部分结果恢复，并检查 _last_assistant_text 的反向历史查找。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from codetrail.core.sub_agent import (
    AGENT_TYPE_SYSTEM_PROMPTS,
    AGENT_TYPE_TOOLS,
    SUB_AGENT_MAX_TURNS,
    SubAgent,
    _last_assistant_text,
)
from codetrail.tools import create_tool_registry
from codetrail.tools.base import ToolRegistry
from tests.conftest import (
    MockAPIClient,
    make_mixed_response,
    make_text_response,
    make_tool_use_only_response,
    make_tool_use_response,
)

# ---------------------------------------------------------------------------
# 常量与配置
# ---------------------------------------------------------------------------

class TestAgentTypeConfig:
    """AGENT_TYPE_TOOLS 和 AGENT_TYPE_SYSTEM_PROMPTS 应包含完整类型映射。"""

    EXPECTED_TYPES = {"explore", "task", "general-purpose"}

    def test_all_types_have_tool_sets(self) -> None:
        assert self.EXPECTED_TYPES <= AGENT_TYPE_TOOLS.keys()

    def test_all_types_have_system_prompts(self) -> None:
        assert self.EXPECTED_TYPES <= AGENT_TYPE_SYSTEM_PROMPTS.keys()

    def test_task_not_in_any_type_tools(self) -> None:
        """所有默认子 Agent 白名单均须排除 Task。"""
        for atype, tools in AGENT_TYPE_TOOLS.items():
            assert "Task" not in tools, (
                f"'Task' must not be in AGENT_TYPE_TOOLS['{atype}']"
            )

    def test_explore_type_is_read_heavy(self) -> None:
        """explore 类型不应包含 Write 或 Edit 工具。"""
        explore_tools = AGENT_TYPE_TOOLS["explore"]
        assert "Write" not in explore_tools
        assert "Edit" not in explore_tools

    def test_task_type_includes_write_and_edit(self) -> None:
        task_tools = AGENT_TYPE_TOOLS["task"]
        assert "Write" in task_tools
        assert "Edit" in task_tools

    def test_system_prompts_contain_working_dir_placeholder(self) -> None:
        """每个系统提示词模板必须包含 {working_dir} 占位符。"""
        for atype, prompt in AGENT_TYPE_SYSTEM_PROMPTS.items():
            assert "{working_dir}" in prompt, (
                f"System prompt for '{atype}' is missing {{working_dir}}"
            )


# ---------------------------------------------------------------------------
# SubAgent 构造
# ---------------------------------------------------------------------------

class TestSubAgentConstruction:
    """SubAgent 构造时应正确筛选工具。"""

    @pytest.fixture
    def full_registry(self) -> ToolRegistry:
        """返回包含全部 9 个内置工具的注册表。"""
        return create_tool_registry()

    @pytest.fixture
    def mock_client(self) -> MockAPIClient:
        """返回无预设响应的 MockAPIClient，构造测试不调用它。"""
        return MockAPIClient([])

    def test_explore_agent_excludes_write_tools(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        sub = SubAgent(
            client=mock_client,
            parent_registry=full_registry,
            working_dir=tmp_path,
            agent_type="explore",
        )
        assert "Write" not in sub.registry.tool_names
        assert "Edit" not in sub.registry.tool_names

    def test_task_agent_includes_write_and_edit(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        sub = SubAgent(
            client=mock_client,
            parent_registry=full_registry,
            working_dir=tmp_path,
            agent_type="task",
        )
        assert "Write" in sub.registry.tool_names
        assert "Edit" in sub.registry.tool_names

    def test_task_tool_never_included_in_sub_agent(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        """任何子 Agent 注册表都不应包含 Task。"""
        for atype in ("explore", "task", "general-purpose"):
            sub = SubAgent(
                client=mock_client,
                parent_registry=full_registry,
                working_dir=tmp_path,
                agent_type=atype,  # type: ignore[arg-type]
            )
            assert "Task" not in sub.registry.tool_names, (
                f"Task tool found in '{atype}' sub-agent registry"
            )

    def test_custom_allowed_tools_override_defaults(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        sub = SubAgent(
            client=mock_client,
            parent_registry=full_registry,
            working_dir=tmp_path,
            allowed_tool_names=frozenset({"Read"}),
        )
        assert sub.registry.tool_names == ["Read"]

    def test_name_defaults_to_agent_type(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        sub = SubAgent(
            client=mock_client,
            parent_registry=full_registry,
            working_dir=tmp_path,
            agent_type="explore",
        )
        assert sub.name == "explore"

    def test_custom_name(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        sub = SubAgent(
            client=mock_client,
            parent_registry=full_registry,
            working_dir=tmp_path,
            name="my-explorer",
        )
        assert sub.name == "my-explorer"

    def test_max_turns_defaults_to_constant(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        sub = SubAgent(
            client=mock_client,
            parent_registry=full_registry,
            working_dir=tmp_path,
        )
        assert sub.max_turns == SUB_AGENT_MAX_TURNS

    def test_turns_completed_starts_at_zero(
        self,
        mock_client: MockAPIClient,
        full_registry: ToolRegistry,
        tmp_path: Path,
    ) -> None:
        sub = SubAgent(
            client=mock_client,
            parent_registry=full_registry,
            working_dir=tmp_path,
        )
        assert sub.turns_completed == 0


# ---------------------------------------------------------------------------
# SubAgent.run 执行
# ---------------------------------------------------------------------------

class TestSubAgentRun:
    """SubAgent.run 应执行任务并返回结果文本。"""

    @pytest.fixture
    def minimal_registry(self) -> ToolRegistry:
        """返回子 Agent 测试所需的最小注册表，不含 Task。"""
        registry = ToolRegistry()
        # 故意不提供工具以简化测试。
        return registry

    @pytest.mark.asyncio
    async def test_returns_text_from_model(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        client = MockAPIClient([make_text_response("Scope: done\nResult: ok")])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
        )
        result = await sub.run("Do something")
        assert "Scope" in result or "done" in result

    @pytest.mark.asyncio
    async def test_turns_completed_after_run(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        client = MockAPIClient([make_text_response("Result: done")])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
        )
        await sub.run("task")
        assert sub.turns_completed == 1

    @pytest.mark.asyncio
    async def test_handles_missing_tool_gracefully(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """模型请求不存在的工具时，子 Agent 不应崩溃。"""
        client = MockAPIClient([
            # 模型请求注册表中不存在的工具。
            make_tool_use_response("NonExistent", "tu-x", {}),
            # 模型接受错误结果并结束。
            make_text_response("I understand"),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
        )
        result = await sub.run("call a bad tool")
        # 不应抛异常，应返回最终文本。
        assert result == "I understand"

    @pytest.mark.asyncio
    async def test_progress_callback_called_per_turn(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        progress_calls: list[tuple[int, int, str]] = []

        async def on_progress(turn: int, max_turns: int, name: str) -> None:
            progress_calls.append((turn, max_turns, name))

        client = MockAPIClient([make_text_response("done")])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
            name="test-agent",
            on_progress=on_progress,
        )
        await sub.run("go")
        assert len(progress_calls) == 1
        assert progress_calls[0] == (1, SUB_AGENT_MAX_TURNS, "test-agent")

    @pytest.mark.asyncio
    async def test_progress_callback_failure_does_not_crash(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """进度回调失败不应导致子 Agent 崩溃。"""
        async def bad_callback(*_: Any) -> None:
            raise RuntimeError("callback exploded")

        client = MockAPIClient([make_text_response("ok")])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
            on_progress=bad_callback,
        )
        result = await sub.run("task")
        assert result == "ok"  # 仍应完成任务

    @pytest.mark.asyncio
    async def test_returns_error_message_when_api_returns_none(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """API 流没有产生完整响应时，子 Agent 应返回错误文本。"""

        class _NullClient:
            class usage:
                pass

            async def stream_message(self, *_: Any, **__: Any):
                # 不产生任何事件的生成器，模拟空响应。
                return
                yield  # 保持异步生成器形式

        sub = SubAgent(
            client=_NullClient(),  # type: ignore[arg-type]
            parent_registry=minimal_registry,
            working_dir=tmp_path,
        )
        result = await sub.run("task")
        assert "error" in result.lower() or "SubAgent" in result


# ---------------------------------------------------------------------------
# 轮数耗尽的回归测试
# ---------------------------------------------------------------------------

class TestSubAgentTurnExhaustion:
    """子 Agent 在工具循环中耗尽轮数时，应返回带标记的部分结果而非空字符串。

    验证 while/else 耗尽分支和 _last_assistant_text 历史恢复逻辑。
    """

    @pytest.fixture
    def minimal_registry(self) -> ToolRegistry:
        """空工具注册表，使测试专注于轮数耗尽逻辑。"""
        return ToolRegistry()

    @pytest.mark.asyncio
    async def test_exhaustion_result_starts_with_sentinel(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """未收到 end_turn 即达到 max_turns 时，结果应包含 [max_turns_reached]，让父模型理解停止原因。"""
        # 两条纯工具响应使 max_turns=2 的子 Agent 耗尽轮数。
        client = MockAPIClient([
            make_tool_use_only_response("NonExistent", "tu-1", {}),
            make_tool_use_only_response("NonExistent", "tu-2", {}),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
            max_turns=2,
        )
        result = await sub.run("keep calling tools forever")
        assert result.startswith("[max_turns_reached]"), (
            f"Expected '[max_turns_reached]' prefix, got: {result!r}"
        )

    @pytest.mark.asyncio
    async def test_exhaustion_with_no_prior_text_returns_no_partial(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """所有轮次都只有工具调用时，仍应返回耗尽标记并说明没有可恢复的文本。"""
        client = MockAPIClient([
            make_tool_use_only_response("NonExistent", "tu-1", {}),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
            max_turns=1,
        )
        result = await sub.run("tool-only task")
        assert "[max_turns_reached]" in result
        # 从未输出文本，不应编造部分结果。
        assert "partial" in result.lower() or "No partial" in result

    @pytest.mark.asyncio
    async def test_exhaustion_recovers_last_assistant_text(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """最后一轮仅有工具调用时，应在部分结果中保留更早轮次的文本，让父 Agent 了解已完成的工作。"""
        # 第一轮：文本加工具调用，模型先说明再行动。
        # 第二轮：仅工具调用，达到 max_turns=2。
        client = MockAPIClient([
            make_mixed_response(
                "I will now inspect the file.", "NonExistent", "tu-1", {}
            ),
            make_tool_use_only_response("NonExistent", "tu-2", {}),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
            max_turns=2,
        )
        result = await sub.run("inspect something")
        assert "[max_turns_reached]" in result
        # 必须恢复第一轮文本。
        assert "I will now inspect the file." in result, (
            f"Expected turn-1 text in partial result, got: {result!r}"
        )

    @pytest.mark.asyncio
    async def test_normal_completion_does_not_use_sentinel(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """正常结束时应返回最终文本，不附加 [max_turns_reached]。"""
        client = MockAPIClient([make_text_response("Task complete.")])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
            max_turns=10,
        )
        result = await sub.run("simple task")
        assert result == "Task complete."
        assert "[max_turns_reached]" not in result

    @pytest.mark.asyncio
    async def test_turns_completed_equals_max_turns_on_exhaustion(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """轮数耗尽时，turns_completed 应等于 max_turns。"""
        client = MockAPIClient([
            make_tool_use_only_response("NonExistent", "tu-1", {}),
            make_tool_use_only_response("NonExistent", "tu-2", {}),
            make_tool_use_only_response("NonExistent", "tu-3", {}),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
            max_turns=3,
        )
        await sub.run("run 3 turns")
        assert sub.turns_completed == 3


# ---------------------------------------------------------------------------
# _last_assistant_text 历史恢复辅助函数
# ---------------------------------------------------------------------------

class TestLastAssistantText:
    """_last_assistant_text 历史扫描辅助函数测试。"""

    def test_returns_empty_for_empty_history(self) -> None:
        assert _last_assistant_text([]) == ""

    def test_returns_empty_when_no_assistant_messages(self) -> None:
        history = [{"role": "user", "content": "hello"}]
        assert _last_assistant_text(history) == ""

    def test_returns_empty_when_assistant_has_only_tool_use(self) -> None:
        history = [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "x", "name": "Bash", "input": {}}],
            }
        ]
        assert _last_assistant_text(history) == ""

    def test_returns_text_from_assistant_with_text_block(self) -> None:
        history = [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello from agent"}],
            }
        ]
        assert _last_assistant_text(history) == "Hello from agent"

    def test_returns_most_recent_text_not_first(self) -> None:
        """必须反向扫描，以最近的 assistant 文本为准。"""
        history = [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "First message"}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "x", "content": "ok"}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Second message"}],
            },
        ]
        assert _last_assistant_text(history) == "Second message"

    def test_skips_tool_use_only_blocks_to_find_earlier_text(self) -> None:
        """最后一条 assistant 消息仅含工具调用时，应继续向前查找。"""
        history = [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Prior commentary"}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "x", "content": "done"}],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "y", "name": "Bash", "input": {}}
                ],
            },
        ]
        assert _last_assistant_text(history) == "Prior commentary"

    def test_strips_whitespace_from_recovered_text(self) -> None:
        history = [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "  padded  "}],
            }
        ]
        assert _last_assistant_text(history) == "padded"

    def test_ignores_empty_text_blocks(self) -> None:
        """应跳过只含空文本块的 assistant 消息。"""
        history = [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "real text"}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "   "}],  # 仅空白字符
            },
        ]
        assert _last_assistant_text(history) == "real text"


# ---------------------------------------------------------------------------
# on_tool_start/on_tool_end：子 Agent 活动展示回调
# ---------------------------------------------------------------------------

class TestSubAgentToolCallbacks:
    """SubAgent 应在每次工具执行前后触发 on_tool_start/on_tool_end，以便父界面展示嵌套活动。"""

    @pytest.fixture
    def minimal_registry(self) -> ToolRegistry:
        """不含 Task 的最小注册表，避免递归。"""
        return ToolRegistry()

    @pytest.mark.asyncio
    async def test_on_tool_start_and_end_not_required(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """未提供回调时，SubAgent 仍应正常工作。"""
        client = MockAPIClient([make_text_response("done")])
        sub = SubAgent(
            client=client,
            parent_registry=minimal_registry,
            working_dir=tmp_path,
        )
        result = await sub.run("task")
        assert result == "done"

    @pytest.mark.asyncio
    async def test_on_tool_start_called_before_tool_execute(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """每次工具调用前，on_tool_start 应恰好收到一次工具名和输入字典。"""
        from codetrail.tools.base import BaseTool, ToolResult

        execution_order: list[str] = []

        class TrackingTool(BaseTool):
            name = "Tracker"
            description = "Tracks execution order"

            @property
            def input_schema(self) -> dict[str, Any]:
                return {"type": "object", "properties": {}}

            async def run(self, input_data: dict[str, Any], working_dir: Path) -> ToolResult:
                execution_order.append("execute")
                return ToolResult(output="tracked")

        registry = ToolRegistry()
        registry.register(TrackingTool())

        tool_start_calls: list[tuple[str, dict]] = []

        def on_start(tool_name: str, input_data: dict) -> None:
            tool_start_calls.append((tool_name, input_data))
            execution_order.append("on_tool_start")

        client = MockAPIClient([
            make_tool_use_response("Tracker", "tu-1", {}),
            make_text_response("done"),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=registry,
            working_dir=tmp_path,
            allowed_tool_names=frozenset({"Tracker"}),
            on_tool_start=on_start,
        )
        await sub.run("track me")

        assert len(tool_start_calls) == 1
        assert tool_start_calls[0][0] == "Tracker"
        # on_tool_start 必须在 execute 前调用。
        assert execution_order.index("on_tool_start") < execution_order.index("execute")

    @pytest.mark.asyncio
    async def test_on_tool_end_called_after_tool_execute(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """每次工具执行完成后，on_tool_end 应恰好收到一次工具结果。"""
        from codetrail.tools.base import BaseTool, ToolResult

        execution_order: list[str] = []

        class TrackingTool(BaseTool):
            name = "Tracker"
            description = "Tracks execution order"

            @property
            def input_schema(self) -> dict[str, Any]:
                return {"type": "object", "properties": {}}

            async def run(self, input_data: dict[str, Any], working_dir: Path) -> ToolResult:
                execution_order.append("execute")
                return ToolResult(output="result-value")

        registry = ToolRegistry()
        registry.register(TrackingTool())

        tool_end_calls: list[tuple[str, Any]] = []

        def on_end(tool_name: str, result: Any) -> None:
            tool_end_calls.append((tool_name, result))
            execution_order.append("on_tool_end")

        client = MockAPIClient([
            make_tool_use_response("Tracker", "tu-1", {}),
            make_text_response("done"),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=registry,
            working_dir=tmp_path,
            allowed_tool_names=frozenset({"Tracker"}),
            on_tool_end=on_end,
        )
        await sub.run("track me")

        assert len(tool_end_calls) == 1
        assert tool_end_calls[0][0] == "Tracker"
        assert tool_end_calls[0][1].output == "result-value"
        # on_tool_end 必须在 execute 后调用。
        assert execution_order.index("execute") < execution_order.index("on_tool_end")

    @pytest.mark.asyncio
    async def test_broken_on_tool_start_does_not_crash_run(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """回调抛出的异常不应向外传播。"""
        from codetrail.tools.base import BaseTool, ToolResult

        class NopTool(BaseTool):
            name = "Nop"
            description = "No-op"

            @property
            def input_schema(self) -> dict[str, Any]:
                return {"type": "object", "properties": {}}

            async def run(self, input_data: dict[str, Any], working_dir: Path) -> ToolResult:
                return ToolResult(output="ok")

        registry = ToolRegistry()
        registry.register(NopTool())

        def bad_start(_name: str, _data: dict) -> None:
            raise RuntimeError("on_tool_start crashed")

        client = MockAPIClient([
            make_tool_use_response("Nop", "tu-1", {}),
            make_text_response("recovered"),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=registry,
            working_dir=tmp_path,
            allowed_tool_names=frozenset({"Nop"}),
            on_tool_start=bad_start,
        )
        result = await sub.run("should not crash")
        assert result == "recovered"

    @pytest.mark.asyncio
    async def test_broken_on_tool_end_does_not_crash_run(
        self, minimal_registry: ToolRegistry, tmp_path: Path
    ) -> None:
        """on_tool_end 失败不应阻止任务结束。"""
        from codetrail.tools.base import BaseTool, ToolResult

        class NopTool(BaseTool):
            name = "Nop"
            description = "No-op"

            @property
            def input_schema(self) -> dict[str, Any]:
                return {"type": "object", "properties": {}}

            async def run(self, input_data: dict[str, Any], working_dir: Path) -> ToolResult:
                return ToolResult(output="ok")

        registry = ToolRegistry()
        registry.register(NopTool())

        def bad_end(_name: str, _result: Any) -> None:
            raise RuntimeError("on_tool_end crashed")

        client = MockAPIClient([
            make_tool_use_response("Nop", "tu-1", {}),
            make_text_response("recovered"),
        ])
        sub = SubAgent(
            client=client,
            parent_registry=registry,
            working_dir=tmp_path,
            allowed_tool_names=frozenset({"Nop"}),
            on_tool_end=bad_end,
        )
        result = await sub.run("should not crash")
        assert result == "recovered"
