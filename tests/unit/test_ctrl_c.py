"""REPL 的 Ctrl+C/KeyboardInterrupt 处理测试。

在输入提示处中断应退出并告别；在 Agent 执行期间中断应结束当前任务并继续 REPL。
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from codetrail.config.settings import Settings
from codetrail.terminal.ui import REPL, _close_connections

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
        patch("codetrail.terminal.ui.PromptSession"),
        patch("codetrail.terminal.ui.Path.home", return_value=tmp_path),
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
        assert repl.agent.client._client.is_closed()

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
                assert not repl.agent.client._client.is_closed()
                return "/exit"
            return None  # pragma: no cover

        repl._get_input = fake_get_input
        repl._run_config_wizard = AsyncMock()

        # 让 agent.run 抛出 KeyboardInterrupt，模拟执行期间的 Ctrl+C。
        repl.agent.run = AsyncMock(side_effect=KeyboardInterrupt)

        await repl.run()

        # REPL 中断后应继续运行，再通过 /exit 退出。
        assert call_count == 2, "REPL should continue after agent Ctrl+C"
        assert repl.agent.client._client.is_closed()


async def test_cancelled_session_closes_model_client(repl):
    repl._run_conversation = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await repl.run()
    assert repl.agent.client._client.is_closed()


async def test_windows_reset_is_ignored_only_during_socket_shutdown():
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    reported = []

    def record(loop, context):
        reported.append(context)

    reset = ConnectionResetError("reset")
    reset.winerror = 10054
    sock = Mock()
    callback = SimpleNamespace(
        __qualname__="_ProactorBasePipeTransport._call_connection_lost",
        __self__=SimpleNamespace(_sock=sock),
    )
    handle = SimpleNamespace(_callback=callback)
    closing = {"handle": handle, "exception": reset}
    other_callback = {"message": "Exception in callback read()", "exception": reset}
    other_error = {"handle": handle, "exception": RuntimeError("failed")}
    connections = AsyncExitStack()
    for event in (other_error, other_callback, closing):
        connections.callback(loop.call_soon, loop.call_exception_handler, event)

    loop.set_exception_handler(record)
    try:
        loop.call_exception_handler(closing)
        sock.close.assert_not_called()
        with patch("codetrail.terminal.ui.sys", platform="win32"):
            await _close_connections(connections)
        sock.close.assert_called_once_with()
        assert callback.__self__._sock is None
        assert loop.get_exception_handler() is record
        assert reported == [closing, other_callback, other_error]
    finally:
        loop.set_exception_handler(previous)


async def test_close_failure_propagates_and_restores_handler():
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    connections = AsyncExitStack()
    connections.push_async_callback(AsyncMock(side_effect=ConnectionResetError("close failed")))
    with patch("codetrail.terminal.ui.sys", platform="win32"), pytest.raises(ConnectionResetError):
        await _close_connections(connections)
    assert loop.get_exception_handler() is previous
