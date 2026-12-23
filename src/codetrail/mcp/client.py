"""连接 MCP 服务，并把远程工具转换成 Agent 已有的 BaseTool。

每个连接由一个独立 asyncio 任务持有：SDK 的连接上下文在同一个任务中进入和退出，
避免跨任务清理 AnyIO 取消作用域。模型仍通过现有 Agent 流程选择、批准和调用工具。
"""

import asyncio
import hashlib
import json
import re
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import ClassVar

import httpx2
from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent, Tool

from codetrail.mcp.config import MCPServerConfig, resolve_environment, server_cwd
from codetrail.session.tracing import annotate
from codetrail.tools.base import BaseTool, ToolRegistry, ToolResult
from codetrail.utils import truncate_output


def exposed_tool_name(server: str, remote: str) -> str:
    """生成模型可接受的短工具名，保留服务前缀，用摘要避免清洗或截断后的重名。"""
    digest = hashlib.sha256(remote.encode("utf-8")).hexdigest()[:10]
    label = re.sub(r"[^A-Za-z0-9_-]", "_", remote)[:20] or "tool"
    return f"mcp_{server}_{label}_{digest}"


def result_to_tool_result(result: CallToolResult) -> ToolResult:
    """保留文本和结构化结果；暂不支持的内容块明确标注，不把二进制数据发给模型。"""
    parts = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        else:
            parts.append(f"[Unsupported MCP content: {block.type}]")
    if result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    return ToolResult(truncate_output("\n".join(parts) or "(no output)"), result.is_error)


def error_kind(exc: BaseException) -> str:
    """只返回异常类型和 HTTP 状态码，不把可能含令牌或 URL 的异常正文显示出来。"""
    if isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        return error_kind(exc.exceptions[0])
    if isinstance(exc, httpx2.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


class MCPTool(BaseTool):
    """转发一次 MCP 工具调用；始终要求走 Agent 的非只读工具权限流程。"""

    is_read_only = False
    requires_explicit_approval = True
    name = ""
    description = ""
    input_schema: ClassVar[dict] = {}

    def __init__(self, connection: "MCPConnection", definition: Tool):
        self.connection = connection
        self.remote_name = definition.name
        self.name = exposed_tool_name(connection.config.name, definition.name)
        self.description = (
            f"External MCP tool from {connection.config.name}: {definition.name}. "
            + (definition.description or "")
        )
        self.input_schema = definition.input_schema

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        """将参数原样发往对应服务；失败返回错误结果，取消继续向调用方传播。"""
        client = self.connection.client
        if client is None:
            return ToolResult("MCP service is unavailable; use /mcp to check status.", True)
        try:
            async with asyncio.timeout(self.connection.config.timeout):
                result = await client.call_tool(self.remote_name, input_data)
            return result_to_tool_result(result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            kind = error_kind(exc)
            self.connection.last_error = kind
            annotate(error=kind)
            return ToolResult(
                f"MCP call failed ({kind}). Remote execution may have started; "
                "no automatic retry was performed.", True,
            )


class MCPConnection:
    """管理一个服务的连接、工具发现和关闭，不负责模型请求。"""

    def __init__(self, config: MCPServerConfig, registry: ToolRegistry, working_dir: Path):
        self.config = config
        self.registry = registry
        self.working_dir = working_dir
        self.client: Client | None = None
        self.status = "disabled" if not config.enabled else "not connected"
        self.last_error = ""
        self.tools: list[MCPTool] = []
        self._stop = asyncio.Event()
        self._ready = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        """启动连接任务并等待发现工具；失败只记录此服务状态，不中断其他服务。"""
        if not self.config.enabled:
            return
        self.status = "connecting"
        self._task = asyncio.create_task(self._serve(), name=f"mcp:{self.config.name}")
        try:
            await asyncio.wait_for(self._ready.wait(), self.config.timeout)
        except TimeoutError:
            self.status, self.last_error = "failed", "ConnectionTimeout"
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _serve(self) -> None:
        """在同一个任务内打开、持有并关闭 SDK 连接，注册mcp工具到registry，退出时移除本服务注册的工具。"""
        try:
            async with AsyncExitStack() as stack:
                if self.config.transport == "stdio":
                    server = StdioServerParameters(
                        command=sys.executable if self.config.command == "{python}"
                        else self.config.command,
                        args=self.config.args,
                        cwd=server_cwd(self.config, self.working_dir),
                        env=resolve_environment(self.config.env_from_env),
                    )
                else:
                    http = await stack.enter_async_context(httpx2.AsyncClient(
                        headers=resolve_environment(self.config.headers_from_env),
                        timeout=httpx2.Timeout(self.config.timeout),
                    ))
                    server = streamable_http_client(self.config.url, http_client=http)
                client = await stack.enter_async_context(Client(
                    server, read_timeout_seconds=self.config.timeout,
                ))
                definitions = []
                cursor = None
                seen = set()
                # 完整处理分页，同时阻止错误服务重复游标或无限提供分页。
                for _ in range(100):
                    page = await client.list_tools(cursor=cursor)
                    definitions.extend(page.tools)
                    cursor = page.next_cursor
                    if cursor is None:
                        break
                    if cursor in seen:
                        raise ValueError("Repeated MCP pagination cursor")
                    seen.add(cursor)
                else:
                    raise ValueError("Too many MCP tool pages")
                adapters = [MCPTool(self, item) for item in definitions]
                names = [tool.name for tool in adapters]
                if len(set(names)) != len(names) or any(name in self.registry for name in names):
                    raise ValueError("MCP tool name collision")
                # 全部检查通过后才注册，避免只注册了一半的工具。
                for tool in adapters:
                    self.registry.register(tool)
                self.tools = adapters
                self.client = client
                self.status = "connected"
                self._ready.set()
                await self._stop.wait()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.status, self.last_error = "failed", error_kind(exc)
        finally:
            self.client = None
            for tool in self.tools:
                if self.registry.get(tool.name) is tool:
                    self.registry.unregister(tool.name)
            if self.status == "connected":
                self.status = "closed"
            self._ready.set()

    async def close(self) -> None:
        """通知连接任务退出；清理等待超时后取消任务，让 SDK 释放传输资源。"""
        if self._task is None:
            return
        if self._task.done():
            await asyncio.gather(self._task, return_exceptions=True)
            return
        self._stop.set()
        try:
            await asyncio.wait_for(asyncio.shield(self._task), self.config.timeout)
        except TimeoutError:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


class MCPManager:
    """在 REPL 或单次任务的整个运行期间持有多条 MCP 连接。（因为可能有多个mcp服务）"""

    def __init__(self, configs: list[MCPServerConfig], registry: ToolRegistry, working_dir: Path):
        self.connections = [MCPConnection(config, registry, working_dir) for config in configs]

    async def __aenter__(self) -> "MCPManager":
        """进入 async with 时自动调用：逐个建立 MCP 连接。"""
        try:
            for connection in self.connections:
                await connection.start()
        except BaseException:
            # __aenter__ 中途失败时，Python 不会再调用 __aexit__，这里手动关闭已启动的连接。
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, *args) -> None:
        """离开 async with 时自动调用：并发关闭全部 MCP 连接。"""
        await asyncio.gather(*(connection.close() for connection in self.connections))

    def status_lines(self) -> list[str]:
        """返回可展示的连接和工具信息，不包含启动参数、URL 或认证头。"""
        lines = []
        for connection in self.connections:
            lines.append(
                f"{connection.config.name} [{connection.config.transport}]: {connection.status}"
                + (f"; last error: {connection.last_error}" if connection.last_error else "")
            )
            if connection.client:
                lines.extend(f"  {tool.name}" for tool in connection.tools)
        return lines or ["No MCP servers configured."]
