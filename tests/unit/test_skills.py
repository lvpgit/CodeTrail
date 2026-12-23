"""用临时技能目录和模拟模型验证发现、加载、权限和上下文边界。"""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from codetrail.context.compaction import ContextBudgetError, estimate_context
from codetrail.context.history import validate_history
from codetrail.core.agent import Agent, AgentCallbacks
from codetrail.core.skills import SkillCatalog, SkillError
from codetrail.terminal.ui import run_single_prompt
from codetrail.tools import create_tool_registry
from codetrail.tools.skill_tool import LoadSkillTool
from tests.conftest import MockAPIClient, make_text_response, make_tool_use_response


@pytest.fixture(autouse=True)
def isolated_home(tmp_path):
    with patch.object(Path, "home", return_value=tmp_path / "home"):
        yield


def write_skill(root: Path, name="review", body="Check regressions.", desc="Review changes"):
    path = root / ".codetrail" / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nname: {name}\ndescription: {desc}\n---\n{body}", encoding="utf-8",
    )
    return path


def test_project_overrides_global_and_reload_removes_stale_names(tmp_path):
    write_skill(Path.home(), body="global instructions")
    write_skill(Path.home(), name="other")
    local = write_skill(tmp_path, body="project instructions")
    catalog = SkillCatalog(tmp_path)
    catalog.reload()
    assert catalog.entries["review"].source == "project"
    assert catalog.entries["other"].source == "global"
    assert "project instructions" in catalog.load("review")
    local.unlink()
    with pytest.raises(SkillError, match="reload"):
        catalog.load("review")
    catalog.reload()
    assert "global instructions" in catalog.load("review")


def test_scan_only_reads_metadata_and_load_checks_for_changes(tmp_path):
    path = write_skill(tmp_path)
    header = (
        b"\xef\xbb\xbf---\r\nname: review\r\ndescription: >-\r\n"
        b"  review\r\n  changes\r\n---\r\n"
    )
    path.write_bytes(header + b"\xff")
    catalog = SkillCatalog(tmp_path)
    catalog.reload()
    assert catalog.entries["review"].description == "review changes"
    with pytest.raises(SkillError, match="UTF-8"):
        catalog.load("review")
    path.write_bytes(header + b"new guide")
    assert catalog.load("review").endswith("new guide")
    write_skill(tmp_path, desc="changed")
    with pytest.raises(SkillError, match="reload"):
        catalog.load("review")


@pytest.mark.parametrize("metadata", [
    "name: different\ndescription: mismatch",
    "name: invalid",
    "name: invalid\ndescription: []",
    "name: invalid\ndescription: [",
    "name: invalid\ndescription: " + "a" * 1025,
    "name: invalid\ndescription: !!python/object:builtins.object {}",
    "#" * 9000,
])
def test_bad_metadata_is_isolated(tmp_path, metadata):
    write_skill(tmp_path)
    path = write_skill(tmp_path, name="invalid")
    path.write_text(f"---\n{metadata}\n---\ntext", encoding="utf-8")
    catalog = SkillCatalog(tmp_path)
    catalog.reload()
    assert list(catalog.entries) == ["review"]
    assert len(catalog.warnings) == 1 and "invalid" in catalog.warnings[0]


@pytest.mark.parametrize("body", ["  ", "x" * 32769])
async def test_invalid_body_is_reported_without_partial_guide(tmp_path, body):
    write_skill(tmp_path, body=body)
    catalog = SkillCatalog(tmp_path)
    catalog.reload()
    result = await LoadSkillTool(catalog).execute({"name": "review"}, tmp_path)
    assert result.is_error and len(result.output) < 150


@pytest.mark.parametrize("args", [
    {}, {"name": []}, {"name": "../private"}, {"name": "review", "path": "other"},
])
async def test_only_indexed_names_are_accepted(tmp_path, args):
    write_skill(tmp_path)
    catalog = SkillCatalog(tmp_path)
    catalog.reload()
    result = await LoadSkillTool(catalog).execute(args, tmp_path)
    assert result.is_error


async def test_model_reads_only_selected_guide_and_write_still_needs_permission(settings):
    write_skill(settings.working_dir, body="GUIDE-A", desc="Review code")
    write_skill(settings.working_dir, "write-test", body="GUIDE-B", desc="Write unit tests")
    settings.auto_approve = False
    permission = AsyncMock(return_value=False)
    agent = Agent(settings, create_tool_registry(), AgentCallbacks(ask_permission=permission))
    agent.reload_skills()
    agent.client = MockAPIClient([
        make_tool_use_response("LoadSkill", "load-1", {"name": "review"}),
        make_tool_use_response("Write", "write-1", {"path": "x.txt", "content": "changed"}),
        make_text_response("Denied"),
    ])
    assert await agent.run("Review code") == "Denied"
    first, second, third = agent.client.requests
    assert "Review code" in first["system"] and "Write unit tests" in first["system"]
    assert "GUIDE-A" not in str(first)
    assert "GUIDE-B" not in str(agent.client.requests)
    assert sum(t["name"] == "LoadSkill" for t in first["tools"]) == 1
    result = second["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "load-1" and "GUIDE-A" in result["content"]
    permission.assert_awaited_once()
    assert permission.await_args.args[0] == "Write"
    assert third["messages"][-1]["content"][0]["is_error"]
    assert not (settings.working_dir / "x.txt").exists()
    assert validate_history(agent.export_state().messages) == [0]


async def test_load_failure_returns_paired_error_and_agent_can_continue(settings):
    write_skill(settings.working_dir)
    agent = Agent(settings, create_tool_registry())
    agent.reload_skills()
    agent.client = MockAPIClient([
        make_tool_use_response("LoadSkill", "bad", {"name": "missing"}),
        make_text_response("No such skill"),
    ])
    assert await agent.run("review") == "No such skill"
    result = agent.client.last_messages[-1]["content"][0]
    assert result["tool_use_id"] == "bad" and result["is_error"]


async def test_context_budget_rechecked_before_sending_loaded_body(settings, monkeypatch):
    write_skill(settings.working_dir, body="large-guide " * 1500)
    agent = Agent(settings, create_tool_registry())
    agent.reload_skills()
    agent.client = MockAPIClient([
        make_tool_use_response("LoadSkill", "load", {"name": "review"}),
    ])
    settings.auto_compact = False
    settings.context_budget = 6000
    monkeypatch.setattr("codetrail.core.agent.build_system_prompt", lambda *a, **k: "system")
    with pytest.raises(ContextBudgetError):
        await agent.run("review")
    assert agent.client.call_count == 1
    first = agent.client.requests[0]
    assert estimate_context(
        first["messages"], first["system"], first["tools"], settings.max_tokens,
    ) < settings.context_budget
    assert "large-guide" in agent.messages[-1]["content"][0]["content"]


async def test_single_prompt_listing_needs_no_api_key_or_mcp(settings, capsys):
    settings.api_key = ""
    settings.mcp_servers = {"unreachable": {"transport": "bad"}}
    write_skill(settings.working_dir)
    assert await run_single_prompt(settings, "/skills") == ""
    assert "review [project]" in capsys.readouterr().out


async def test_single_prompt_manual_guide_available_on_first_call(settings, monkeypatch):
    monkeypatch.setattr("codetrail.terminal.ui.Path.home", lambda: settings.working_dir)
    write_skill(settings.working_dir, body="Check all tests")
    client = MockAPIClient([make_text_response("Reviewed")])
    monkeypatch.setattr("codetrail.core.agent.APIClient", lambda settings: client)
    result = await run_single_prompt(settings, "/skill review check this module")
    assert result == "Reviewed" and client.call_count == 1
    message = client.last_messages[0]["content"]
    assert "check this module" in message and "Check all tests" in message
    assert "Check all tests" not in client.last_system
