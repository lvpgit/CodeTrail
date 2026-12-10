"""工具基类单元测试。

覆盖 ToolResult 构造与表示、抽象接口约束、execute 异常转换，以及注册表的注册、移除、查询和枚举。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from codetrail.tools.base import BaseTool, ToolRegistry, ToolResult
from tests.conftest import _EchoTool


# ---------------------------------------------------------------------------
# 工具结果 ToolResult
# ---------------------------------------------------------------------------

class TestToolResult:
    """ToolResult 应正确保存输出及错误标记。"""

    def test_default_is_not_error(self) -> None:
        r = ToolResult("hello")
        assert r.is_error is False

    def test_output_stored(self) -> None:
        r = ToolResult(output="test output")
        assert r.output == "test output"

    def test_error_flag(self) -> None:
        r = ToolResult("oops", is_error=True)
        assert r.is_error is True

    def test_repr_contains_ok(self) -> None:
        r = ToolResult("some text")
        assert "OK" in repr(r)

    def test_repr_contains_err(self) -> None:
        r = ToolResult("fail", is_error=True)
        assert "ERR" in repr(r)

    def test_empty_output_allowed(self) -> None:
        r = ToolResult("")
        assert r.output == ""


# ---------------------------------------------------------------------------
# BaseTool 抽象接口约束
# ---------------------------------------------------------------------------

class TestBaseToolAbstract:
    """BaseTool 子类必须实现要求的抽象成员。"""

    def test_cannot_instantiate_base_tool(self) -> None:
        with pytest.raises(TypeError):
            BaseTool()  # type: ignore[abstract]

    def test_concrete_tool_instantiates(self) -> None:
        tool = _EchoTool()
        assert tool.name == "Echo"


# ---------------------------------------------------------------------------
# BaseTool.execute 异常转换
# ---------------------------------------------------------------------------

class TestBaseToolExecuteSafety:
    """execute 应将异常转换成错误 ToolResult。"""

    @pytest.mark.asyncio
    async def test_exception_in_run_becomes_error_result(
        self, tmp_path: Path
    ) -> None:
        class _BadTool(BaseTool):
            name = "Bad"
            description = "Always fails."
            input_schema: dict[str, Any] = {"type": "object", "properties": {}}

            async def run(self, input_data, working_dir):
                raise ValueError("Deliberate failure")

        tool = _BadTool()
        result = await tool.execute({}, tmp_path)
        assert result.is_error is True
        assert "Deliberate failure" in result.output

    @pytest.mark.asyncio
    async def test_successful_run_passes_through(
        self, echo_tool: _EchoTool, tmp_path: Path
    ) -> None:
        result = await echo_tool.execute({"message": "ok"}, tmp_path)
        assert result.is_error is False
        assert result.output == "ok"


# ---------------------------------------------------------------------------
# BaseTool.is_read_only 默认值
# ---------------------------------------------------------------------------

class TestBaseToolIsReadOnly:
    """is_read_only 默认应为 False。"""

    def test_default_is_not_read_only(self) -> None:
        class _MinimalTool(BaseTool):
            name = "Minimal"
            description = "Minimal."
            input_schema: dict[str, Any] = {"type": "object", "properties": {}}

            async def run(self, input_data, working_dir):
                return ToolResult("ok")

        assert _MinimalTool().is_read_only is False

    def test_echo_tool_is_read_only(self, echo_tool: _EchoTool) -> None:
        assert echo_tool.is_read_only is True


# ---------------------------------------------------------------------------
# 工具注册表 ToolRegistry
# ---------------------------------------------------------------------------

class TestToolRegistry:
    """ToolRegistry 应按名称管理工具。"""

    def test_register_and_get(self, echo_tool: _EchoTool) -> None:
        registry = ToolRegistry()
        registry.register(echo_tool)
        assert registry.get("Echo") is echo_tool

    def test_get_returns_none_for_unknown(self) -> None:
        registry = ToolRegistry()
        assert registry.get("Nonexistent") is None

    def test_unregister_removes_tool(self, echo_tool: _EchoTool) -> None:
        registry = ToolRegistry()
        registry.register(echo_tool)
        registry.unregister("Echo")
        assert registry.get("Echo") is None

    def test_unregister_nonexistent_is_noop(self) -> None:
        registry = ToolRegistry()
        registry.unregister("Ghost")  # 不应抛出异常

    def test_all_tools_returns_list(self, echo_tool: _EchoTool) -> None:
        registry = ToolRegistry()
        registry.register(echo_tool)
        assert echo_tool in registry.all_tools

    def test_tool_names_returns_list(self, echo_tool: _EchoTool) -> None:
        registry = ToolRegistry()
        registry.register(echo_tool)
        assert "Echo" in registry.tool_names

    def test_len(self, echo_tool: _EchoTool) -> None:
        registry = ToolRegistry()
        assert len(registry) == 0
        registry.register(echo_tool)
        assert len(registry) == 1

    def test_contains(self, echo_tool: _EchoTool) -> None:
        registry = ToolRegistry()
        registry.register(echo_tool)
        assert "Echo" in registry
        assert "Other" not in registry

    def test_registering_overwrites_same_name(self) -> None:
        class _Tool1(BaseTool):
            name = "Same"
            description = "first"
            input_schema: dict[str, Any] = {"type": "object", "properties": {}}

            async def run(self, i, w):
                return ToolResult("1")

        class _Tool2(BaseTool):
            name = "Same"
            description = "second"
            input_schema: dict[str, Any] = {"type": "object", "properties": {}}

            async def run(self, i, w):
                return ToolResult("2")

        registry = ToolRegistry()
        registry.register(_Tool1())
        registry.register(_Tool2())
        assert registry.get("Same").description == "second"
