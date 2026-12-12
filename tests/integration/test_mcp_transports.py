"""使用真实 SDK 验证本地 stdio 和 HTTP，不访问外部服务或模型。"""

import asyncio
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import uvicorn
from starlette.responses import JSONResponse

from codetrail.mcp_client import MCPManager, exposed_tool_name
from codetrail.mcp_config import parse_mcp_servers
from codetrail.mcp_demo import server
from codetrail.tools.base import ToolRegistry


@asynccontextmanager
async def http_server(json_response=True, stateless_http=True):
    """在随机本机端口运行示例服务，退出时等待 HTTP 服务完全关闭。"""
    app = server.streamable_http_app(
        json_response=json_response, stateless_http=stateless_http,
    )
    async def authenticated(scope, receive, send):
        if (
            scope["type"] == "http"
            and dict(scope["headers"]).get(b"authorization") != b"Bearer test"
        ):
            await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
            return
        await app(scope, receive, send)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    service = uvicorn.Server(uvicorn.Config(authenticated, log_level="critical"))
    task = asyncio.create_task(service.serve(sockets=[listener]))
    try:
        async with asyncio.timeout(10):
            while not service.started:
                if task.done():
                    await task
                    raise RuntimeError("HTTP server stopped before startup")
                await asyncio.sleep(0.01)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        service.should_exit = True
        try:
            await asyncio.wait_for(task, 10)
        finally:
            listener.close()


async def exercise(raw):
    registry = ToolRegistry()
    async with MCPManager(parse_mcp_servers(raw), registry, Path.cwd()) as manager:
        assert manager.connections[0].status == "connected", manager.status_lines()
        tool = registry.get(exposed_tool_name("demo", "add_numbers"))
        result = await tool.execute({"a": 12, "b": 30}, Path.cwd())
        assert not result.is_error and "42" in result.output
        lookup = registry.get(exposed_tool_name("demo", "lookup_topic"))
        result = await lookup.execute({"topic": "sessions"}, Path.cwd())
        assert not result.is_error and "SQLite" in result.output
        result = await lookup.execute({"topic": "missing"}, Path.cwd())
        assert result.is_error
    assert registry.all_tools == []
    assert manager.connections[0]._task.done()
    assert manager.connections[0].status == "closed"


async def test_real_stdio():
    await exercise({"demo": {
        "transport": "stdio", "command": "{python}",
        "args": ["-B", "-m", "codetrail.mcp_demo"], "timeout": 10,
    }})


@pytest.mark.parametrize("json_response,stateless_http", [
    (True, True), (False, True), (False, False),
])
async def test_real_http_with_auth_header(monkeypatch, json_response, stateless_http):
    monkeypatch.setenv("MCP_DEMO_AUTH", "Bearer test")
    async with http_server(json_response, stateless_http) as url:
        await exercise({"demo": {
            "transport": "streamable-http", "url": url,
            "headers_from_env": {"Authorization": "MCP_DEMO_AUTH"}, "timeout": 10,
        }})


async def test_http_auth_failure_is_visible_and_does_not_leak_token(monkeypatch):
    monkeypatch.setenv("MCP_BAD_AUTH", "Bearer do-not-print")
    async with http_server() as url:
        registry = ToolRegistry()
        configs = parse_mcp_servers({"demo": {
            "transport": "streamable-http", "url": url, "timeout": 5,
            "headers_from_env": {"Authorization": "MCP_BAD_AUTH"},
        }})
        async with MCPManager(configs, registry, Path.cwd()) as manager:
            status = "\n".join(manager.status_lines())
            assert "failed" in status
            assert "do-not-print" not in status
            assert not registry.all_tools
