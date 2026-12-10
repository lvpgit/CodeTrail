"""BashTool 单元测试。

检查输出捕获、退出码、危险命令处理和 Windows/Unix 命令差异；涉及命令执行的用例需注意隔离。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from codetrail.tools.bash_tool import BashTool


# ---------------------------------------------------------------------------
# 基础执行
# ---------------------------------------------------------------------------

class TestBashToolExecution:
    """BashTool 应捕获 stdout、stderr 及退出码。"""

    @pytest.fixture
    def tool(self) -> BashTool:
        return BashTool()

    @pytest.mark.asyncio
    async def test_captures_stdout(
        self, tool: BashTool, tmp_path: Path
    ) -> None:
        # 使用跨平台命令。
        if sys.platform == "win32":
            cmd = "echo hello"
        else:
            cmd = "echo hello"
        result = await tool.execute({"command": cmd}, tmp_path)
        assert result.is_error is False
        assert "hello" in result.output

    @pytest.mark.asyncio
    async def test_captures_exit_code(
        self, tool: BashTool, tmp_path: Path
    ) -> None:
        if sys.platform == "win32":
            cmd = "exit 1"
        else:
            cmd = "exit 1"
        result = await tool.execute({"command": cmd}, tmp_path)
        # 非零退出码应反映在错误标记或输出中。
        assert result.is_error is True or "1" in result.output

    @pytest.mark.asyncio
    async def test_nonzero_exit_is_error(
        self, tool: BashTool, tmp_path: Path
    ) -> None:
        if sys.platform == "win32":
            cmd = "exit 2"
        else:
            cmd = "bash -c 'exit 2'"
        result = await tool.execute({"command": cmd}, tmp_path)
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_successful_command_not_error(
        self, tool: BashTool, tmp_path: Path
    ) -> None:
        cmd = "echo ok"
        result = await tool.execute({"command": cmd}, tmp_path)
        assert result.is_error is False

    def test_is_not_read_only(self, tool: BashTool) -> None:
        assert tool.is_read_only is False


# ---------------------------------------------------------------------------
# 危险命令规则
# ---------------------------------------------------------------------------

class TestBashToolSafety:
    """危险命令应被阻止；本组用例检查错误结果。"""

    @pytest.fixture
    def tool(self) -> BashTool:
        return BashTool()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("dangerous_cmd", [
        "rm -rf /",
        "mkfs.ext4 /dev/sda",
        "dd of=/dev/sda",
        ":() { :|:& };:",
        "format C:",
    ])
    async def test_blocked_commands_return_error(
        self, tool: BashTool, tmp_path: Path, dangerous_cmd: str, monkeypatch
    ) -> None:
        # 即使拦截规则退化，也不得真的启动危险命令。
        shell = AsyncMock(side_effect=AssertionError("Unexpected process creation"))
        execute = AsyncMock(side_effect=AssertionError("Unexpected process creation"))
        monkeypatch.setattr("codetrail.tools.bash_tool.asyncio.create_subprocess_shell", shell)
        monkeypatch.setattr("codetrail.tools.bash_tool.asyncio.create_subprocess_exec", execute)
        result = await tool.execute({"command": dangerous_cmd}, tmp_path)
        shell.assert_not_called()
        execute.assert_not_called()
        assert result.output.startswith("Blocked:")
        assert result.is_error is True, (
            f"Expected '{dangerous_cmd}' to be blocked, but it was allowed."
        )

    @pytest.mark.asyncio
    async def test_safe_rm_is_not_blocked(
        self, tool: BashTool, tmp_path: Path
    ) -> None:
        """删除指定普通文件不应被危险模式规则阻止。"""
        # 创建用于删除测试的临时文件。
        target = tmp_path / "deleteme.txt"
        target.write_text("bye")
        if sys.platform == "win32":
            cmd = f"del {target}"
        else:
            cmd = f"rm {target}"
        result = await tool.execute({"command": cmd}, tmp_path)
        # 命令不应被规则阻止，实际执行仍可能失败。
        assert "blocked" not in result.output.lower()
