"""Bash：在工作目录执行 shell 命令。

Windows 使用 asyncio.create_subprocess_shell，Unix 使用 bash -c，返回标准输出、标准错误和非零退出码。
内置少量危险命令正则规则，交互模式还由 Agent 请求批准；这些检查不等于系统沙箱或完整安全保证。
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import Any

from codetrail.tools.base import BaseTool, ToolResult
from codetrail.utils import truncate_output

# ============================================================================
# 危险命令模式，使用正则表达式匹配
# ============================================================================

_BLOCKED_PATTERNS: list[str] = [
    r"\brm\s+-rf\s+/\b",         # 从根目录递归删除的模式
    r"\bmkfs\b",                  # 创建文件系统，可能擦除磁盘
    r"\bdd\s+.*of=/dev/",        # 直接写入磁盘设备
    r":\s*\(\s*\)\s*\{.*:\s*\|.*:\s*&",  # 典型 fork 炸弹，允许不同空白
    r"\bformat\s+[a-zA-Z]:",     # Windows 驱动器格式化
]


class BashTool(BaseTool):
    """异步执行 shell 命令并汇总输出，默认超时 120 秒。

    Windows 使用系统命令解释器，Unix 使用 bash -c。结果包含非空 stdout、带 STDERR 标记的 stderr，以及非零 Exit code；超过 MAX_RESULT_CHARS（100000）的文本会截断并附提示。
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
    input_schema: dict[str, Any] = {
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
        """检查危险模式后执行 input_data 中的 command。

        timeout 为可选秒数，working_dir 为执行目录。返回包含输出和错误标记的 ToolResult；非零退出码标记为错误。
        """
        command: str = input_data["command"]
        timeout: int = input_data.get("timeout", 120)

        # ---- 检查已知危险命令模式 ----
        for pattern in _BLOCKED_PATTERNS:
            if re.search(pattern, command):
                return ToolResult(
                    f"Blocked: command matches dangerous pattern '{pattern}'",
                    is_error=True,
                )

        try:
            # 根据平台创建子进程。
            if os.name == "nt":
                proc = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=working_dir,
                )
            else:
                proc = await asyncio.create_subprocess_exec(
                    "bash", "-c", command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=working_dir,
                )

            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )

            stdout_str = stdout_bytes.decode("utf-8", errors="replace")
            stderr_str = stderr_bytes.decode("utf-8", errors="replace")

            # ---- 汇总输出 ----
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
            )

        except asyncio.TimeoutError:
            return ToolResult(
                f"Command timed out after {timeout}s", is_error=True
            )
        except OSError as exc:
            return ToolResult(f"Failed to run command: {exc}", is_error=True)
