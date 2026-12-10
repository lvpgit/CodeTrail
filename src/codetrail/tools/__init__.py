"""工具系统的公共导出接口。

统一导出 BaseTool、ToolResult、ToolRegistry、各内置工具及 create_tool_registry 工厂；每个具体工具位于独立模块。
"""

from __future__ import annotations

# --- 基础类，优先导入 ---
from codetrail.tools.base import BaseTool, ToolRegistry, ToolResult

# --- 具体工具实现 ---
from codetrail.tools.ask_user_tool import AskUserTool
from codetrail.tools.bash_tool import BashTool
from codetrail.tools.file_edit_tool import FileEditTool
from codetrail.tools.file_read_tool import FileReadTool
from codetrail.tools.file_write_tool import FileWriteTool
from codetrail.tools.glob_tool import GlobTool
from codetrail.tools.grep_tool import GrepTool
from codetrail.tools.list_dir_tool import ListDirTool
from codetrail.tools.sub_agent_tool import SubAgentTool


def create_tool_registry() -> ToolRegistry:
    """创建包含全部 9 个内置工具的 ToolRegistry。

    注册顺序决定工具 schema 在请求中的顺序，读取类工具排在前面。
    """
    registry = ToolRegistry()

    # 先注册只读工具
    registry.register(FileReadTool())
    registry.register(GlobTool())
    registry.register(GrepTool())
    registry.register(ListDirTool())

    # 写入或改变状态的工具
    registry.register(BashTool())
    registry.register(FileWriteTool())
    registry.register(FileEditTool())

    # 用户交互工具
    registry.register(AskUserTool())

    # 执行委托任务的子 Agent 工具
    registry.register(SubAgentTool())

    return registry


# --- 公共导出接口 ---
__all__ = [
    # 基础类
    "BaseTool",
    "ToolRegistry",
    "ToolResult",
    # 工具类
    "AskUserTool",
    "BashTool",
    "FileEditTool",
    "FileReadTool",
    "FileWriteTool",
    "GlobTool",
    "GrepTool",
    "ListDirTool",
    "SubAgentTool",
    # 工厂方法
    "create_tool_registry",
]
