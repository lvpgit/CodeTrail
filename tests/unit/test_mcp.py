"""MCP 配置、注册、权限、失败与生命周期测试，不请求真实模型。"""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from codetrail.config.files import CodeTrailConfig, set_config_value
from codetrail.config.settings import Settings
from codetrail.core.agent import Agent, AgentCallbacks
from codetrail.llm.api_client import ToolUseBlock
from codetrail.mcp.client import MCPManager, exposed_tool_name, result_to_tool_result
from codetrail.mcp.config import parse_mcp_servers, resolve_environment
from codetrail.tools.base import ToolRegistry
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


def config(**updates):
    return {"transport": "stdio", "command": "{python}", **updates}


@pytest.mark.parametrize("raw", [
    [], {"bad.name": config()}, {"a": config(timeout=True)}, {"a": config(timeout=0)},
    {"a": config(timeout=float("inf"))}, {"a": config(args="not-list")},
    {"a": config(command="")}, {"a": config(enabled="yes")}, {"a": config(typo=1)},
    {"a": {"transport": "sse", "url": "http://localhost"}},
    {"a": {"transport": "streamable-http", "url": "https://user:secret@example.com"}},
    {"a": config(env_from_env={"KEY": 123})},
])
def test_invalid_config_is_rejected(raw):
    with pytest.raises(ValueError):
        parse_mcp_servers(raw)


def test_config_roundtrip_and_local_empty_disables_global(tmp_path, monkeypatch):
    path = tmp_path / "global.json"
    monkeypatch.setattr("codetrail.config.files.GLOBAL_CONFIG_PATH", path)
    CodeTrailConfig(mcp_servers={"global": config()}).save(path)
    assert CodeTrailConfig.load(tmp_path).apply_to(Settings()).mcp_servers == {"global": config()}
    set_config_value("mcp_servers", "{}", working_dir=tmp_path)
    assert CodeTrailConfig.load(tmp_path).apply_to(Settings()).mcp_servers == {}
    cfg = CodeTrailConfig.from_dict({"mcp_servers": {"demo": config()}})
    settings = cfg.apply_to(Settings())
    settings.mcp_servers.clear()
    assert cfg.mcp_servers


def test_environment_is_explicit(monkeypatch):
    monkeypatch.setenv("MCP_TEST_TOKEN", "secret-value")
    assert resolve_environment({"Authorization": "MCP_TEST_TOKEN"}) == {
        "Authorization": "secret-value",
    }
    with pytest.raises(ValueError, match="Missing MCP environment variable"):
        resolve_environment({"Authorization": "MCP_TEST_MISSING_9382"})


def test_names_are_bounded_and_distinct():
    assert exposed_tool_name("one", "a.b") != exposed_tool_name("one", "a_b")
    assert exposed_tool_name("one", "read") != exposed_tool_name("two", "read")
    assert len(exposed_tool_name("a" * 24, "long" * 30)) <= 64


class FakeClient:
    def __init__(self):
        self.owner = None
        self.closed = False
        self.calls = []
        self.pages = [ListToolsResult(tools=[Tool(
            name="lookup", description="Look up a record", input_schema={"type": "object"},
        )])]

    async def __aenter__(self):
        self.owner = asyncio.current_task()
        return self

    async def __aexit__(self, *args):
        assert self.owner is asyncio.current_task()
        self.closed = True

    async def list_tools(self, **kwargs):
        return self.pages.pop(0)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return CallToolResult(content=[TextContent(type="text", text="found")])


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr("codetrail.mcp.client.Client", lambda *a, **k: client)
    return client


async def test_discovery_agent_roundtrip_and_cleanup(fake, settings):
    registry = ToolRegistry()
    name = exposed_tool_name("demo", "lookup")
    settings.auto_approve = False
    permission = AsyncMock(return_value=True)
    async with MCPManager(parse_mcp_servers({"demo": config()}), registry, settings.working_dir):
        tool = registry.get(name)
        assert tool is not None and tool.is_read_only is False
        agent = Agent(settings, registry, AgentCallbacks(ask_permission=permission))
        agent.client = MockAPIClient([
            make_tool_use_response(name, "call-1", {"id": 7}), make_text_response("done"),
        ])
        assert await agent.run("look it up") == "done"
        assert fake.calls == [("lookup", {"id": 7})]
        assert agent.messages[2]["content"][0]["tool_use_id"] == "call-1"
        assert agent.messages[2]["content"][0]["content"] == "found"
        assert any(item["name"] == name for item in agent.client.requests[0]["tools"])
        permission.assert_awaited_once()
    assert fake.closed
    assert registry.get(name) is None


@pytest.mark.parametrize("handler", ["denied", "missing"])
async def test_external_tools_require_permission(fake, settings, handler):
    settings.auto_approve = False
    registry = ToolRegistry()
    async with MCPManager(parse_mcp_servers({"demo": config()}), registry, settings.working_dir):
        callback = AsyncMock(return_value=False) if handler == "denied" else None
        agent = Agent(settings, registry, AgentCallbacks(ask_permission=callback))
        result = await agent._run_single_tool(ToolUseBlock(
            id="call", name=registry.tool_names[0], input={},
        ))
        assert result["is_error"]
        assert fake.calls == []


async def test_paginated_discovery(fake, tmp_path):
    fake.pages = [
        ListToolsResult(tools=[Tool(name="one", input_schema={})], next_cursor="next"),
        ListToolsResult(tools=[Tool(name="two", input_schema={})]),
    ]
    registry = ToolRegistry()
    async with MCPManager(parse_mcp_servers({"demo": config()}), registry, tmp_path):
        assert len(registry) == 2


async def test_duplicate_tools_register_nothing(fake, tmp_path):
    fake.pages = [ListToolsResult(tools=[Tool(name="same", input_schema={})] * 2)]
    registry = ToolRegistry()
    async with MCPManager(parse_mcp_servers({"demo": config()}), registry, tmp_path) as manager:
        assert len(registry) == 0
        assert "failed" in manager.status_lines()[0]
    assert fake.closed


async def test_timeout_and_cancel_do_not_retry(fake, tmp_path):
    registry = ToolRegistry()
    async with MCPManager(
        parse_mcp_servers({"demo": config(timeout=0.1)}), registry, tmp_path,
    ):
        async def slow(*args):
            await asyncio.sleep(60)
        fake.call_tool = AsyncMock(side_effect=slow)
        tool = registry.all_tools[0]
        result = await tool.execute({}, tmp_path)
        assert result.is_error and "TimeoutError" in result.output
        assert fake.call_tool.await_count == 1
        task = asyncio.create_task(tool.execute({}, tmp_path))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert fake.closed


async def test_start_failure_and_disabled_server_do_not_block_other_tools(monkeypatch, tmp_path):
    @asynccontextmanager
    async def broken(*args, **kwargs):
        raise RuntimeError("secret-token-must-not-leak")
        yield
    monkeypatch.setattr("codetrail.mcp.client.Client", broken)
    registry = ToolRegistry()
    configs = parse_mcp_servers({"broken": config(), "disabled": config(enabled=False)})
    async with MCPManager(configs, registry, tmp_path) as manager:
        text = "\n".join(manager.status_lines())
        assert "failed" in text and "disabled" in text
        assert "secret-token" not in text


async def test_cancelled_start_closes_owner_context(monkeypatch, tmp_path):
    closed = asyncio.Event()
    @asynccontextmanager
    async def hanging(*args, **kwargs):
        try:
            await asyncio.sleep(60)
            yield
        finally:
            closed.set()
    monkeypatch.setattr("codetrail.mcp.client.Client", hanging)
    async with MCPManager(
        parse_mcp_servers({"slow": config(timeout=0.05)}), ToolRegistry(), tmp_path,
    ) as manager:
        assert "ConnectionTimeout" in manager.status_lines()[0]
    assert closed.is_set()


def test_structured_and_error_result():
    result = result_to_tool_result(CallToolResult(
        content=[TextContent(type="text", text="error")],
        structured_content={"reason": "missing"}, is_error=True,
    ))
    assert result.is_error and '"reason": "missing"' in result.output
