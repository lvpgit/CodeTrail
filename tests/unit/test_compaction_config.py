"""检查上下文与验证器预算的默认值、配置优先级和非法值处理。"""

import pytest

from codetrail.config.files import CodeTrailConfig, set_config_value
from codetrail.config.settings import Settings


def test_default_request_budgets():
    """确认长任务预留主模型的输出空间，摘要与记忆各自使用独立上限。"""
    settings = Settings()
    assert settings.context_budget == 524_288
    assert settings.max_tokens == 32_768
    assert settings.summary_max_tokens == 8192
    assert settings.memory_max_tokens == 2000


def test_verifier_limits_are_independent_and_follow_config_priority(monkeypatch, tmp_path):
    """分别覆盖首次和重试上限，确认项目配置优先且不影响主模型或摘要。"""
    default = Settings(max_tokens=500)
    assert (default.verifier_max_tokens, default.verifier_retry_max_tokens) == (16_384, 32_768)
    monkeypatch.setenv("CODETRAIL_MAX_TOKENS", "500")
    monkeypatch.setenv("CODETRAIL_SUMMARY_MAX_TOKENS", "600")
    monkeypatch.setenv("CODETRAIL_VERIFIER_MAX_TOKENS", "700")
    monkeypatch.setenv("CODETRAIL_VERIFIER_RETRY_MAX_TOKENS", "800")
    settings = Settings.from_env()
    assert (settings.verifier_max_tokens, settings.verifier_retry_max_tokens) == (700, 800)
    global_path = tmp_path / "global.json"
    monkeypatch.setattr("codetrail.config.files.GLOBAL_CONFIG_PATH", global_path)
    CodeTrailConfig(verifier_max_tokens=900, verifier_retry_max_tokens=1000).save(global_path)
    set_config_value("verifier_retry_max_tokens", "1200", working_dir=tmp_path)
    CodeTrailConfig.load(tmp_path).apply_to(settings)
    assert (settings.verifier_max_tokens, settings.verifier_retry_max_tokens) == (900, 1200)
    assert (settings.max_tokens, settings.summary_max_tokens) == (500, 600)


def test_quote_budget_default_env_and_command(monkeypatch, tmp_path):
    """确认环境变量能调整原话预算，项目设置的 0 能覆盖环境变量。"""
    assert Settings().compact_user_tokens == 4096
    monkeypatch.setenv("CODETRAIL_COMPACT_USER_TOKENS", "320")
    settings = Settings.from_env()
    assert settings.compact_user_tokens == 320
    set_config_value("compact_user_tokens", "0", working_dir=tmp_path)
    assert CodeTrailConfig.load(tmp_path).apply_to(settings).compact_user_tokens == 0


@pytest.mark.parametrize("key", ["deduplicate_reads", "prune_search_results", "prune_tool_results"])
def test_context_filter_config(monkeypatch, tmp_path, key):
    """精简规则默认开启，允许在环境变量关闭后用项目配置重新启用。"""
    assert getattr(Settings(), key)
    monkeypatch.setenv(f"CODETRAIL_{key.upper()}", "false")
    settings = Settings.from_env()
    assert not getattr(settings, key)
    monkeypatch.setattr("codetrail.config.files.GLOBAL_CONFIG_PATH", tmp_path / "global.json")
    set_config_value(key, "true", working_dir=tmp_path)
    assert getattr(CodeTrailConfig.load(tmp_path).apply_to(settings), key)


def test_retention_default_and_env(monkeypatch):
    """检查近期原文的默认目标和旧条数配置可以分别调整。"""
    monkeypatch.delenv("CODETRAIL_COMPACT_KEEP_RECENT", raising=False)
    monkeypatch.delenv("CODETRAIL_COMPACT_RECENT_TOKENS", raising=False)
    assert Settings.from_env().compact_recent_tokens == 20_000
    assert Settings().compact_keep_recent == 12
    assert Settings.from_env().compact_keep_recent == 12
    monkeypatch.setenv("CODETRAIL_COMPACT_KEEP_RECENT", "20")
    monkeypatch.setenv("CODETRAIL_COMPACT_RECENT_TOKENS", "2048")
    assert Settings.from_env().compact_recent_tokens == 2048
    assert Settings.from_env().compact_keep_recent == 20


def test_env_and_json_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("CODETRAIL_AUTO_COMPACT", "false")
    monkeypatch.setenv("CODETRAIL_CONTEXT_BUDGET", "20000")
    monkeypatch.setenv("CODETRAIL_SUMMARY_MAX_TOKENS", "1000")
    monkeypatch.setenv("CODETRAIL_COMPACT_KEEP_RECENT", "10")
    settings = Settings.from_env()
    assert (settings.auto_compact, settings.context_budget, settings.summary_max_tokens) == (
        False, 20000, 1000,
    )
    global_path = tmp_path / "global.json"
    monkeypatch.setattr("codetrail.config.files.GLOBAL_CONFIG_PATH", global_path)
    CodeTrailConfig(
        auto_compact=True, context_budget=40000, compact_keep_recent=14,
    ).save(global_path)
    assert CodeTrailConfig.load(tmp_path).apply_to(Settings.from_env()).compact_keep_recent == 14
    set_config_value("context_budget", "30000", working_dir=tmp_path)
    set_config_value("auto_compact", "false", working_dir=tmp_path)
    set_config_value("compact_keep_recent", "18", working_dir=tmp_path)
    set_config_value("compact_recent_tokens", "0", working_dir=tmp_path)
    cfg = CodeTrailConfig.load(tmp_path)
    cfg.apply_to(settings)
    assert settings.compact_keep_recent == 18
    assert settings.compact_recent_tokens == 0
    assert (settings.auto_compact, settings.context_budget, settings.summary_max_tokens) == (
        False, 30000, 1000,
    )


@pytest.mark.parametrize("key,value", [
    ("deduplicate_reads", "maybe"),
    ("prune_search_results", "maybe"),
    ("prune_tool_results", "maybe"),
    ("tool_prune_protect_tokens", "0"), ("tool_prune_min_tokens", "-1"),
    ("auto_compact", "maybe"), ("context_budget", "0"), ("summary_max_tokens", "-1"),
    ("compact_keep_recent", "0"), ("compact_keep_recent", "1.5"),
    ("compact_user_tokens", "-1"), ("compact_recent_tokens", "-1"),
    ("verifier_max_tokens", "0"), ("verifier_retry_max_tokens", "-1"),
])
def test_invalid_env_fails(monkeypatch, key, value):
    monkeypatch.setenv("CODETRAIL_" + key.upper(), value)
    with pytest.raises(ValueError):
        Settings.from_env()


@pytest.mark.parametrize("key,value", [
    ("deduplicate_reads", 1),
    ("prune_search_results", 1),
    ("prune_tool_results", 1),
    ("tool_prune_protect_tokens", True), ("tool_prune_min_tokens", 0),
    ("auto_compact", "maybe"), ("auto_compact", 1), ("context_budget", 0),
    ("context_budget", True), ("summary_max_tokens", -1), ("summary_max_tokens", 1.5),
    ("compact_keep_recent", 0), ("compact_keep_recent", True), ("compact_keep_recent", 1.5),
    ("compact_user_tokens", -1), ("compact_user_tokens", False), ("compact_user_tokens", 1.5),
    ("compact_recent_tokens", -1), ("compact_recent_tokens", True), ("compact_recent_tokens", 1.2),
    ("verifier_max_tokens", False), ("verifier_retry_max_tokens", 0),
])
def test_invalid_json_and_command_values_fail_without_writing(tmp_path, key, value):
    with pytest.raises(ValueError):
        CodeTrailConfig.from_dict({key: value}).apply_to(Settings())
    with pytest.raises(ValueError):
        set_config_value(key, value, working_dir=tmp_path)
    assert not (tmp_path / "codetrail.json").exists()
