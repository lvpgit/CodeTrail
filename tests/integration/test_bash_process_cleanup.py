"""Windows 上以受控等待脚本验证进程树退出，不使用模型或危险命令。"""

import asyncio
import ctypes
import json
import os
import subprocess
import sys
from ctypes import wintypes

import pytest

from codetrail.tools import bash_tool
from codetrail.tools.bash_tool import BashTool

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows process-tree verification")


def _is_running(pid):
    """查询测试进程状态；Windows 的 os.kill(pid, 0) 不适合用作存活探测。"""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        if ctypes.get_last_error() == 87:  # PID 已不存在。
            return False
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        status = kernel32.WaitForSingleObject(handle, 0)
        if status == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())
        return status == 258  # WAIT_TIMEOUT 表示尚未退出。
    finally:
        kernel32.CloseHandle(handle)


@pytest.mark.parametrize("mode", ["timeout", "cancel"])
async def test_command_and_descendant_exit_after_timeout_or_cancel(tmp_path, monkeypatch, mode):
    # 两个脚本最多自行等待 15 秒，失败时另有 finally 清理，避免测试遗留后台任务。
    script = tmp_path / "waiting parent.py"
    script.write_text(
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'])\n"
        "Path('pids.json').write_text(json.dumps([os.getpid(), child.pid]))\n"
        "time.sleep(15)\n",
        encoding="utf-8",
    )
    processes = []
    start = bash_tool._start_process

    async def capture(*args):
        proc = await start(*args)
        processes.append(proc)
        return proc

    monkeypatch.setattr(bash_tool, "_start_process", capture)
    command = subprocess.list2cmdline([sys.executable, str(script)])
    task = asyncio.create_task(BashTool().execute(
        {"command": command, "timeout": 3 if mode == "timeout" else 20}, tmp_path
    ))
    pids = []
    try:
        async def ready():
            while True:
                try:
                    return json.loads((tmp_path / "pids.json").read_text())
                except (FileNotFoundError, json.JSONDecodeError):
                    await asyncio.sleep(0.01)

        pids = await asyncio.wait_for(ready(), timeout=5)
        assert all(_is_running(pid) for pid in pids)
        if mode == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=12)
        else:
            result = await asyncio.wait_for(task, timeout=12)
            assert result.is_error
            assert "timed out" in result.output

        assert processes[0].returncode is not None
        # Windows 强制终止是异步的；shell 已回收后，后代的退出信号可能稍后才置位。
        async def descendants_exited():
            while any(_is_running(pid) for pid in pids):
                await asyncio.sleep(0.01)

        await asyncio.wait_for(descendants_exited(), timeout=2)
        result = await BashTool().execute({"command": "echo next-command-ok"}, tmp_path)
        assert not result.is_error
        assert "next-command-ok" in result.output
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        # 测试失败时也只清理本用例捕获的进程，不能依赖被测清理逻辑正确。
        for pid in [*(proc.pid for proc in processes), *pids]:
            if _is_running(pid):
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/PID", str(pid), "/T", "/F",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                await asyncio.wait_for(killer.wait(), timeout=5)
