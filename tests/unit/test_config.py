"""codetrail.config.settings 单元测试。

覆盖默认配置、环境变量加载、服务商标签、有效凭据优先级和 .env 解析，包括注释及已有环境变量的保留。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codetrail.config.settings import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TURNS,
    DEFAULT_MODEL,
    Settings,
    load_dotenv,
)

# ---------------------------------------------------------------------------
# Settings 默认值
# ---------------------------------------------------------------------------

class TestSettingsDefaults:
    """未传参数时，Settings 应使用预期默认值。"""

    def test_default_model(self) -> None:
        s = Settings()
        assert s.model == DEFAULT_MODEL

    def test_default_max_tokens(self) -> None:
        s = Settings()
        assert s.max_tokens == DEFAULT_MAX_TOKENS

    def test_default_max_turns(self) -> None:
        s = Settings()
        assert s.max_turns == DEFAULT_MAX_TURNS

    def test_default_auto_approve_false(self) -> None:
        s = Settings()
        assert s.auto_approve is False

    def test_default_verbose_false(self) -> None:
        s = Settings()
        assert s.verbose is False

    def test_default_working_dir_is_cwd(self) -> None:
        s = Settings()
        assert s.working_dir == Path.cwd()

    def test_default_api_key_empty(self) -> None:
        s = Settings()
        assert s.api_key == ""

    def test_default_auth_token_empty(self) -> None:
        s = Settings()
        assert s.auth_token == ""

    def test_default_base_url_none(self) -> None:
        s = Settings()
        assert s.base_url is None


# ---------------------------------------------------------------------------
# provider_label 服务商标签
# ---------------------------------------------------------------------------

class TestProviderLabel:
    """provider_label 应根据 base_url 推断可读名称。"""

    def test_no_base_url_returns_anthropic(self) -> None:
        s = Settings(base_url=None)
        assert s.provider_label == "Anthropic"

    def test_dashscope_detected(self) -> None:
        s = Settings(base_url="https://coding.dashscope.aliyuncs.com/apps/anthropic")
        assert s.provider_label == "Qwen/DashScope"

    def test_moonshot_detected(self) -> None:
        s = Settings(base_url="https://api.moonshot.cn/anthropic")
        assert s.provider_label == "KIMI/Moonshot"

    def test_openai_detected(self) -> None:
        s = Settings(base_url="https://openai.example.com/v1")
        assert s.provider_label == "OpenAI-compat"

    def test_unknown_url_returns_custom(self) -> None:
        s = Settings(base_url="https://my-proxy.example.com")
        assert s.provider_label == "Custom"

    def test_case_insensitive(self) -> None:
        s = Settings(base_url="https://API.MOONSHOT.CN/anthropic")
        assert s.provider_label == "KIMI/Moonshot"


# ---------------------------------------------------------------------------
# effective_api_key 有效凭据
# ---------------------------------------------------------------------------

class TestEffectiveApiKey:
    """effective_api_key 应返回正确的凭据。"""

    def test_api_key_takes_precedence(self) -> None:
        s = Settings(api_key="key-1", auth_token="token-1")
        assert s.effective_api_key == "key-1"

    def test_auth_token_used_when_no_api_key(self) -> None:
        s = Settings(api_key="", auth_token="token-1")
        assert s.effective_api_key == "token-1"

    def test_empty_when_neither_set(self) -> None:
        s = Settings(api_key="", auth_token="")
        assert s.effective_api_key == ""


# ---------------------------------------------------------------------------
# Settings.from_env 环境加载
# ---------------------------------------------------------------------------

class TestSettingsFromEnv:
    """Settings.from_env 应读取对应环境变量。"""

    def _clean_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """清除相关环境变量，使每次测试从干净环境开始。"""
        for key in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_MODEL",
            "CODETRAIL_MODEL",
            "CODETRAIL_MAX_TOKENS",
            "CODETRAIL_MAX_TURNS",
        ):
            monkeypatch.delenv(key, raising=False)

    def test_reads_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
        s = Settings.from_env()
        assert s.api_key == "sk-test-123"

    def test_reads_auth_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "bearer-xyz")
        s = Settings.from_env()
        assert s.auth_token == "bearer-xyz"

    def test_reads_base_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.com")
        s = Settings.from_env()
        assert s.base_url == "https://proxy.example.com"

    def test_CODETRAIL_MODEL_has_higher_priority(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_MODEL", "model-v3")
        monkeypatch.setenv("CODETRAIL_MODEL", "model-v4")
        s = Settings.from_env()
        assert s.model == "model-v4"

    def test_falls_back_to_anthropic_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_MODEL", "model-v3")
        s = Settings.from_env()
        assert s.model == "model-v3"

    def test_falls_back_to_default_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clean_env(monkeypatch)
        s = Settings.from_env()
        assert s.model == DEFAULT_MODEL

    def test_reads_max_tokens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("CODETRAIL_MAX_TOKENS", "4096")
        s = Settings.from_env()
        assert s.max_tokens == 4096

    def test_reads_max_turns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("CODETRAIL_MAX_TURNS", "10")
        s = Settings.from_env()
        assert s.max_turns == 10

    def test_empty_base_url_becomes_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._clean_env(monkeypatch)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "")
        s = Settings.from_env()
        assert s.base_url is None


# ---------------------------------------------------------------------------
# load_dotenv 文件加载
# ---------------------------------------------------------------------------

class TestLoadDotenv:
    """load_dotenv 应解析 .env，且不覆盖已有环境变量。"""

    def test_loads_simple_key_value(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("SOME_TEST_VAR=hello\n")
        monkeypatch.delenv("SOME_TEST_VAR", raising=False)
        load_dotenv(env_file)
        assert os.environ.get("SOME_TEST_VAR") == "hello"

    def test_strips_double_quotes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text('QUOTED_VAR="quoted value"\n')
        monkeypatch.delenv("QUOTED_VAR", raising=False)
        load_dotenv(env_file)
        assert os.environ.get("QUOTED_VAR") == "quoted value"

    def test_strips_single_quotes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("SINGLE_QUOTED='single'\n")
        monkeypatch.delenv("SINGLE_QUOTED", raising=False)
        load_dotenv(env_file)
        assert os.environ.get("SINGLE_QUOTED") == "single"

    def test_ignores_comments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("# This is a comment\nCOMMENT_TEST=val\n")
        monkeypatch.delenv("COMMENT_TEST", raising=False)
        load_dotenv(env_file)
        assert os.environ.get("COMMENT_TEST") == "val"

    def test_ignores_blank_lines(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("\n\nBLANK_TEST=ok\n\n")
        monkeypatch.delenv("BLANK_TEST", raising=False)
        load_dotenv(env_file)
        assert os.environ.get("BLANK_TEST") == "ok"

    def test_does_not_overwrite_existing_vars(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("EXISTING_VAR=new_value\n")
        monkeypatch.setenv("EXISTING_VAR", "original")
        load_dotenv(env_file)
        assert os.environ["EXISTING_VAR"] == "original"

    def test_missing_file_is_silent(self, tmp_path: Path) -> None:
        """.env 不存在时，load_dotenv 不应抛出异常。"""
        load_dotenv(tmp_path / "nonexistent.env")  # 不应抛出异常

    def test_ignores_lines_without_equals(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("MISSING_EQUALS\nGOOD_VAR=yes\n")
        monkeypatch.delenv("GOOD_VAR", raising=False)
        load_dotenv(env_file)
        assert os.environ.get("GOOD_VAR") == "yes"
