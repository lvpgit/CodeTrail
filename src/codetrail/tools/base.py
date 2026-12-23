"""工具系统的基础接口、结果对象和注册表。

所有工具继承 BaseTool。Agent 通过 ToolRegistry 查找工具，用 tools_to_api_schema 转换描述，再按 tool_use 中的名称分发。
工具声明 is_read_only=True 后进入 asyncio.gather 调度的只读组，其余工具顺序执行；这一声明本身不提供沙箱隔离。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from codetrail.session.tracing import annotate

logger = logging.getLogger("codetrail")


# ============================================================================
# 工具结果 ToolResult
# ============================================================================

class ToolResult:
    """把工具输出和验证所需的执行证据交回 Agent。"""

    __slots__ = ("changed", "exit_code", "is_error", "output")

    def __init__(
        self, output: str = "", is_error: bool = False, *, exit_code: int | None = None,
        changed: bool | None = None,
    ) -> None:
        """保存工具输出和错误标记。文件工具用 changed 区分内容已变、相同和无法判断（None）。"""
        self.output = output
        self.is_error = is_error
        self.changed = changed
        self.exit_code = exit_code  # None 表示没有拿到退出码。只有 0 表示命令执行成功。

    def __repr__(self) -> str:  # pragma: no cover
        status = "ERR" if self.is_error else "OK"
        preview = self.output[:80].replace("\n", "\\n")
        return f"<ToolResult {status} {preview!r}>"


# ============================================================================
# 工具基类 BaseTool
# ============================================================================

class BaseTool(ABC):
    """工具抽象基类。

    子类提供 name、description、input_schema 和异步 run 方法。execute 捕获 run 中的普通异常，将其转换为错误 ToolResult。
    """

    # ------------------------------------------------------------------
    # 工具身份与描述，子类必须提供
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """展示给模型的简短 PascalCase 工具名，例如 Bash。"""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """API schema 中的自然语言说明，帮助模型判断何时以及如何调用工具，应具体且准确。"""
        ...

    @property
    @abstractmethod
    def input_schema(self) -> dict[str, Any]:
        """描述输入对象的 JSON Schema（draft-07）。

        例如对象要求 path 字段，properties 中将 path 定义为 string，required 中列出 path。
        """
        ...

    # ------------------------------------------------------------------
    # 行为开关
    # ------------------------------------------------------------------

    @property
    def is_read_only(self) -> bool:
        """只读工具返回 True。

        Agent 将其放入并发调度组，其余工具逐个执行以减少写入竞争。
        """
        return False

    # ------------------------------------------------------------------
    # 执行接口
    # ------------------------------------------------------------------

    async def execute(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """执行工具，并将普通异常转成模型能读到的错误结果。

        input_data 是模型提供的参数，working_dir 是执行所用的工作目录。
        具体操作由子类 run() 完成；成功时直接返回 ToolResult，普通异常时记录日志，
        返回 is_error=True 的 ToolResult。任务取消不作为普通错误吞掉。
        这里不询问权限，也不做完整 JSON Schema 校验；权限判断在 Agent 中进行。
        """
        try:
            return await self.run(input_data, working_dir)
        except Exception as exc:
            annotate(error=type(exc).__name__)
            logger.exception("Tool %s raised an unhandled exception", self.name)
            return ToolResult(output=f"Error: {exc}", is_error=True)

    @abstractmethod
    async def run(
        self, input_data: dict[str, Any], working_dir: Path
    ) -> ToolResult:
        """由具体工具实现读文件、写文件或执行命令等操作，并返回 ToolResult。

        Agent 通过 execute() 调用本方法，以统一处理普通异常。
        """
        ...


# ============================================================================
# 工具注册表 ToolRegistry
# ============================================================================

class ToolRegistry:
    """按工具名查找已注册实例的表。

    Agent 和提示词构建器都从这里枚举当前可用工具。示例：registry = ToolRegistry(); registry.register(BashTool()); tool = registry.get("Bash")。
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    # ------------------------------------------------------------------
    # 注册表变更
    # ------------------------------------------------------------------

    def register(self, tool: BaseTool) -> None:
        """按 tool.name 保存工具实例，供 Agent 按名称查找；同名工具会替换旧实例。"""
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """按名称移除工具；不存在时不做任何操作。"""
        self._tools.pop(name, None)

    # ------------------------------------------------------------------
    # 注册表查询
    # ------------------------------------------------------------------

    def get(self, name: str) -> BaseTool | None:
        """返回指定 name 的工具，不存在时返回 None。"""
        return self._tools.get(name)

    @property
    def all_tools(self) -> list[BaseTool]:
        """返回全部已注册工具实例的列表。"""
        return list(self._tools.values())

    @property
    def tool_names(self) -> list[str]:
        """返回全部已注册工具名称。"""
        return list(self._tools.keys())

    def __len__(self) -> int:
        """返回已注册工具数量。"""
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        """若指定 name 已注册则返回 True。"""
        return name in self._tools
