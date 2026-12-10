"""REPL 的 Ctrl+C/KeyboardInterrupt 处理测试。

在输入提示处中断应退出并告别；在 Agent 执行期间中断应结束当前任务并继续 REPL。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from codetrail.config import Settings
from codetrail.ui import REPL


# ---------------------------------------------------------------------------
# 测试 fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def repl_settings(tmp_path) -> Settings:
    """REPL 测试所需的最小配置。"""
    return Settings(
        api_key="test-key",
        model="test-model",
        max_tokens=1024,
        max_turns=5,
        auto_approve=True,
        working_dir=tmp_path,
    )


@pytest.fixture
def repl(repl_settings, tmp_path) -> REPL:
    """创建屏蔽部分启动步骤的 REPL。

    模拟 PromptSession，避免依赖真实终端；历史文件使用临时目录，不写入真实用户目录。
    """
    with (
        patch("codetrail.ui.PromptSession"),
        patch("codetrail.ui.Path.home", return_value=tmp_path),
    ):
        r = REPL(repl_settings)
    r._print_welcome = lambda: None
    r._check_api_key = lambda: None
    return r


# ---------------------------------------------------------------------------
# 输入提示处的 Ctrl+C
# ---------------------------------------------------------------------------


class TestCtrlCAtPrompt:
    """输入提示处按 Ctrl+C 应立即退出 REPL。"""

    async def test_ctrl_c_exits_repl(self, repl: REPL) -> None:
        """输入提示处一次 Ctrl+C 应结束循环。"""
        call_count = 0

        async def fake_get_input():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise KeyboardInterrupt
            return None  # pragma: no cover

        repl._get_input = fake_get_input
        repl._run_config_wizard = AsyncMock()

        await repl.run()

        assert call_count == 1, "REPL should exit after first Ctrl+C, not loop"

    async def test_ctrl_c_prints_exit_message(self, repl: REPL) -> None:
        """Ctrl+C 应显示退出和告别消息。"""
        output_lines: list[str] = []

        def capture_print(*args, **kwargs):
            output_lines.append(" ".join(str(a) for a in args))

        repl.console.print = capture_print
        repl._run_config_wizard = AsyncMock()

        async def raise_ctrl_c():
            raise KeyboardInterrupt

        repl._get_input = raise_ctrl_c

        await repl.run()

        combined = " ".join(output_lines)
        assert "Ctrl+C" in combined, f"Expected Ctrl+C message, got: {combined}"
        assert "Goodbye" in combined, f"Expected Goodbye message, got: {combined}"


# ---------------------------------------------------------------------------
# Agent 执行期间的 Ctrl+C
# ---------------------------------------------------------------------------


class TestCtrlCDuringAgent:
    """Agent 执行期间按 Ctrl+C 应中断当前任务，不退出 REPL。"""

    async def test_ctrl_c_during_agent_continues(self, repl: REPL) -> None:
        """agent.run 期间 Ctrl+C 应打印提示并继续 REPL。"""
        call_count = 0

        async def fake_get_input():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return "do something"
            elif call_count == 2:
                return "/exit"
            return None  # pragma: no cover

        repl._get_input = fake_get_input
        repl._run_config_wizard = AsyncMock()

        # 让 agent.run 抛出 KeyboardInterrupt，模拟执行期间的 Ctrl+C。
        repl.agent.run = AsyncMock(side_effect=KeyboardInterrupt)

        await repl.run()

        # REPL 中断后应继续运行，再通过 /exit 退出。
        assert call_count == 2, "REPL should continue after agent Ctrl+C"
