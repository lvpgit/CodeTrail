"""验证超时、取消和进程启动竞态下的清理，模拟测试不启动真实命令。"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from codetrail.tools import bash_tool
from codetrail.tools.bash_tool import BashTool


class FakeProcess:
    def __init__(self):
        self.pid = 12345
        self.returncode = None
        self.reading = asyncio.Event()
        self.exited = asyncio.Event()
        self.drained = False
        self.kill_count = 0

    async def communicate(self):
        self.reading.set()
        await self.exited.wait()
        self.drained = True
        return b"output", b""

    def kill(self):
        self.kill_count += 1
        self.returncode = -9
        self.exited.set()

    async def wait(self):
        if self.returncode is None:
            await self.exited.wait()
        return self.returncode


@pytest.fixture
def process(monkeypatch):
    proc = FakeProcess()
    monkeypatch.setattr(bash_tool, "_start_process", AsyncMock(return_value=proc))
    monkeypatch.setattr(
        bash_tool, "_terminate_process_tree", AsyncMock(side_effect=lambda _: proc.kill())
    )
    return proc


async def test_timeout_cleans_up_before_returning(process, tmp_path):
    result = await BashTool().execute({"command": "fake", "timeout": 0.01}, tmp_path)
    assert result.is_error
    assert "timed out" in result.output
    assert process.drained
    assert process.returncode is not None
    bash_tool._terminate_process_tree.assert_awaited_once_with(process)


async def test_cancellation_propagates_after_cleanup(process, tmp_path):
    task = asyncio.create_task(BashTool().execute({"command": "fake"}, tmp_path))
    await process.reading.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.drained
    assert process.returncode is not None


async def test_repeated_cancellation_waits_for_cleanup(process, tmp_path, monkeypatch):
    cleaning = asyncio.Event()
    release = asyncio.Event()

    async def terminate(_):
        cleaning.set()
        await release.wait()
        process.kill()

    monkeypatch.setattr(bash_tool, "_terminate_process_tree", terminate)
    task = asyncio.create_task(BashTool().execute({"command": "fake"}, tmp_path))
    await process.reading.wait()
    task.cancel()
    await cleaning.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.drained


async def test_cancel_during_creation_still_cleans_created_process(process, tmp_path, monkeypatch):
    creating = asyncio.Event()
    release = asyncio.Event()

    async def start(*_):
        creating.set()
        await release.wait()
        return process

    monkeypatch.setattr(bash_tool, "_start_process", start)
    task = asyncio.create_task(BashTool().execute({"command": "fake"}, tmp_path))
    await creating.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.drained
    assert process.returncode is not None


async def test_tree_cleanup_failure_falls_back_to_direct_process(process, tmp_path, monkeypatch):
    monkeypatch.setattr(
        bash_tool, "_terminate_process_tree", AsyncMock(side_effect=PermissionError("denied"))
    )
    result = await BashTool().execute({"command": "fake", "timeout": 0.01}, tmp_path)
    assert "timed out" in result.output
    assert process.kill_count == 1
    assert process.drained


async def test_normal_exit_does_not_trigger_cleanup(process, tmp_path):
    process.returncode = 0
    process.exited.set()
    result = await BashTool().execute({"command": "fake"}, tmp_path)
    assert result.output == "output"
    assert not result.is_error
    bash_tool._terminate_process_tree.assert_not_called()


async def test_spawn_failure_is_returned_as_tool_error(process, tmp_path, monkeypatch):
    monkeypatch.setattr(bash_tool, "_start_process", AsyncMock(side_effect=OSError("no shell")))
    result = await BashTool().execute({"command": "fake"}, tmp_path)
    assert result.is_error
    assert "no shell" in result.output
    bash_tool._terminate_process_tree.assert_not_called()


async def test_output_cleanup_has_a_deadline(process, tmp_path, monkeypatch, caplog):
    # 模拟 shell 已退出，但后台后代仍持有输出管道。
    process.returncode = 0
    monkeypatch.setattr(bash_tool, "_CLEANUP_TIMEOUT", 0.01)
    monkeypatch.setattr(bash_tool, "_terminate_process_tree", AsyncMock())
    result = await asyncio.wait_for(
        BashTool().execute({"command": "fake", "timeout": 0.01}, tmp_path), timeout=1
    )
    assert "timed out" in result.output
    assert "cleanup incomplete" in caplog.text


async def test_posix_starts_separate_session(tmp_path, monkeypatch):
    create = AsyncMock()
    monkeypatch.setattr(bash_tool, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(bash_tool.asyncio, "create_subprocess_exec", create)
    await bash_tool._start_process("echo ok", tmp_path)
    assert create.call_args.kwargs["start_new_session"] is True


async def test_posix_cleanup_targets_command_group_even_after_shell_exit(monkeypatch):
    killpg = Mock()
    monkeypatch.setattr(bash_tool, "os", SimpleNamespace(name="posix", killpg=killpg))
    monkeypatch.setattr(bash_tool, "signal", SimpleNamespace(SIGKILL=9))
    await bash_tool._terminate_process_tree(SimpleNamespace(pid=12345, returncode=0))
    killpg.assert_called_once_with(12345, 9)


async def test_posix_already_exited_group_is_harmless(monkeypatch):
    killpg = Mock(side_effect=ProcessLookupError)
    monkeypatch.setattr(bash_tool, "os", SimpleNamespace(name="posix", killpg=killpg))
    monkeypatch.setattr(bash_tool, "signal", SimpleNamespace(SIGKILL=9))
    await bash_tool._terminate_process_tree(SimpleNamespace(pid=12345, returncode=0))


async def test_windows_cleanup_targets_tree(monkeypatch):
    killer = SimpleNamespace(returncode=0, wait=AsyncMock(return_value=0))
    create = AsyncMock(return_value=killer)
    monkeypatch.setattr(bash_tool, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(bash_tool, "subprocess", SimpleNamespace(CREATE_NO_WINDOW=0x08000000))
    monkeypatch.setattr(bash_tool.asyncio, "create_subprocess_exec", create)
    await bash_tool._terminate_process_tree(SimpleNamespace(pid=12345, returncode=None))
    assert create.call_args.args == ("taskkill", "/PID", "12345", "/T", "/F")
    assert create.call_args.kwargs["creationflags"] == 0x08000000


async def test_windows_already_exited_shell_is_not_killed_again(monkeypatch):
    create = AsyncMock()
    monkeypatch.setattr(bash_tool, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(bash_tool.asyncio, "create_subprocess_exec", create)
    await bash_tool._terminate_process_tree(SimpleNamespace(pid=12345, returncode=0))
    create.assert_not_called()
