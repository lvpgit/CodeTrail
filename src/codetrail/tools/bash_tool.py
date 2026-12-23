"""Bash：在工作目录执行 shell 命令。

Windows 使用 asyncio.create_subprocess_shell，Unix 使用 bash -c。
返回标准输出、标准错误和非零退出码；超时或取消时尝试清理进程树并回收直接进程。
内置少量危险命令正则规则，交互模式还由 Agent 请求批准；这些检查不等于系统沙箱或完整安全保证。
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import signal
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

from codetrail.session.tracing import annotate
from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import truncate_output

logger = logging.getLogger("codetrail")
_CLEANUP_TIMEOUT = 5

# ============================================================================
# 危险命令模式，使用正则表达式匹配
# ============================================================================

_BLOCKED_PATTERNS: list[str] = [
    r"\brm\s+-rf\s+/(?=\s|$)",  # 根路径后是空白或结尾，不能用单词边界判断
    r"\bmkfs\b",                  # 创建文件系统，可能擦除磁盘
    r"\bdd\s+.*of=/dev/",        # 直接写入磁盘设备
    r":\s*\(\s*\)\s*\{.*:\s*\|.*:\s*&",  # 典型 fork 炸弹，允许不同空白
    r"\bformat\s+[a-zA-Z]:",     # Windows 驱动器格式化
]


class BashTool(BaseTool):
    """异步执行 shell 命令并汇总输出，默认超时 120 秒。

    Windows 使用系统命令解释器，Unix 使用 bash -c。
    结果包含 stdout、带 STDERR 标记的 stderr 和非零 Exit code。
    超过 MAX_RESULT_CHARS（100000）的文本会截断并附提示。
    """

    name = "Bash"
    description = (
        "Execute a shell command. Use for builds, tests, git operations, "
        "package installation, and general system tasks. "
        "The command runs in the working directory. "
        "Prefer quiet/non-interactive flags (--quiet, --no-pager). "
        "Do NOT use interactive programs (vim, nano, less) or commands "
        "requiring user input. Avoid very long-running processes."
    )
    input_schema: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default 120).",
                "default": 120,
            },
        },
        "required": ["command"],
    }

    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """在工作目录中执行命令，返回标准输出、错误输出和进程退出码。

        命令被拦截、启动失败或超时时，返回错误说明，退出码为空。
        命令执行结束后直接读取进程退出码，验证逻辑无需从日志中猜测测试是否通过。
        """
        command: str = input_data["command"]
        timeout: int = input_data.get("timeout", 120)

        # ---- 检查已知危险命令模式 ----
        for pattern in _BLOCKED_PATTERNS:
            if re.search(pattern, command):
                annotate(error="blocked")
                return ToolResult(
                    f"Blocked: command matches dangerous pattern '{pattern}'",
                    is_error=True,
                )

        return await self.run_process(command, working_dir, timeout)

    @staticmethod
    async def run_process(command: str | list[str], working_dir: Path, timeout: int) -> ToolResult:
        """运行已审核的命令，统一收集输出，并在超时或取消时清理进程树。"""
        # 屏蔽对启动操作的直接取消，以便启动完成后仍能取得进程句柄并清理。
        started = asyncio.create_task(_start_process(command, working_dir))
        output = None
        completed = False
        try:
            proc = await asyncio.shield(started)
            output = asyncio.create_task(proc.communicate())
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                asyncio.shield(output), timeout=timeout
            )
            completed = True

            stdout_str = stdout_bytes.decode("utf-8", errors="replace")
            stderr_str = stderr_bytes.decode("utf-8", errors="replace")

            # ---- 汇总输出 ----
            annotate(exit_code=proc.returncode)
            parts: list[str] = []
            if stdout_str.strip():
                parts.append(stdout_str.strip())
            if stderr_str.strip():
                parts.append(f"STDERR:\n{stderr_str.strip()}")
            if proc.returncode != 0:
                parts.append(f"Exit code: {proc.returncode}")

            output = "\n".join(parts) if parts else "(no output)"
            return ToolResult(
                truncate_output(output),
                is_error=(proc.returncode != 0),
                exit_code=proc.returncode,
            )

        except TimeoutError:
            annotate(error="timeout")
            return ToolResult(
                f"Command timed out after {timeout}s", is_error=True
            )
        except OSError as exc:
            annotate(error=type(exc).__name__)
            return ToolResult(f"Failed to run command: {exc}", is_error=True)
        finally:
            if not completed:
                # 超时和取消都清理；CancelledError 在 finally 完成后继续向上传播。
                await _finish_cleanup(started, output)


async def _start_process(command: str | list[str], working_dir: Path) -> asyncio.subprocess.Process:
    """启动命令。工具提供的参数列表直接传给进程，避免把临时文件路径交给 shell 解析。"""
    kwargs = {
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "cwd": working_dir,
    }
    if isinstance(command, list):
        options = (
            {"creationflags": subprocess.CREATE_NO_WINDOW}
            if os.name == "nt" else {"start_new_session": True}
        )
        return await asyncio.create_subprocess_exec(*command, **kwargs, **options)
    if os.name == "nt":
        return await asyncio.create_subprocess_shell(
            command, creationflags=subprocess.CREATE_NO_WINDOW, **kwargs
        )
    return await asyncio.create_subprocess_exec(
        "bash", "-c", command, start_new_session=True, **kwargs
    )


async def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    """尽力终止命令树。脱离进程组或已失去父进程关系的后台程序不在保证范围内。"""
    if os.name != "nt":
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        return

    if proc.returncode is not None:
        return  # shell 已退出，不能再可靠地通过它的 PID 定位子树。
    killer = None
    try:
        killer = await asyncio.create_subprocess_exec(
            "taskkill", "/PID", str(proc.pid), "/T", "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        code = await asyncio.wait_for(killer.wait(), _CLEANUP_TIMEOUT)
        if code != 0 and proc.returncode is None:
            logger.warning("Process tree cleanup failed for PID %s (exit %s)", proc.pid, code)
    finally:
        if killer is not None and killer.returncode is None:
            with suppress(ProcessLookupError):
                killer.kill()
            await asyncio.wait_for(killer.wait(), _CLEANUP_TIMEOUT)


async def _cleanup_process(started: asyncio.Task, output: asyncio.Task | None) -> None:
    """取得已启动进程，终止后继续收集管道直至 EOF，并限制清理等待时间。"""
    try:
        proc = await started
    except OSError:
        return  # 启动失败，无进程需要清理。
    if output is None:
        output = asyncio.create_task(proc.communicate())
    try:
        await _terminate_process_tree(proc)
    except OSError:
        logger.warning("Unable to terminate process tree for PID %s", proc.pid, exc_info=True)
    finally:
        # 树清理失败时至少终止直接子进程；这不代表所有后代均已退出。
        if proc.returncode is None:
            try:
                proc.kill()
            except OSError:
                logger.warning("Unable to kill PID %s", proc.pid, exc_info=True)
        try:
            await asyncio.wait_for(asyncio.shield(output), _CLEANUP_TIMEOUT)
        except OSError:
            logger.warning("Process output cleanup incomplete for PID %s", proc.pid)
        finally:
            # 即使后代仍持有管道，也不永久挂起工具；收回本地读取任务。
            output.cancel()
            await asyncio.gather(output, return_exceptions=True)
            try:
                await asyncio.wait_for(proc.wait(), _CLEANUP_TIMEOUT)
            except OSError:
                logger.warning("Process reap incomplete for PID %s", proc.pid)


async def _finish_cleanup(started: asyncio.Task, output: asyncio.Task | None) -> None:
    """清理期间再次取消也先等待清理完成，随后继续传播取消信号。"""
    cleanup = asyncio.create_task(_cleanup_process(started, output))
    cancelled = False
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            break  # 下方统一记录，不能用清理异常覆盖原始执行结果。
    try:
        cleanup.result()
    except Exception:
        logger.warning("Command cleanup failed", exc_info=True)
    if cancelled:
        raise asyncio.CancelledError
