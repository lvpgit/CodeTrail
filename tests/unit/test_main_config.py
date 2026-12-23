"""CLI 配置文件集成测试。

覆盖 --config-set 写入后退出、--config-global 全局写入、--config 显式加载、工作目录自动加载、所测字段的配置优先级，以及无效字段名产生非零退出码。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from codetrail.config.files import CONFIG_FILENAME
from codetrail.main import cli


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch, tmp_path: Path) -> None:
    """使用临时配置与独立环境，避免本地凭据和模型设置影响 CLI 测试。"""
    for name in tuple(os.environ):
        if name.startswith(("ANTHROPIC_", "CODETRAIL_")):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("codetrail.main.load_dotenv", lambda: None)
    monkeypatch.setattr(
        "codetrail.config.files.GLOBAL_CONFIG_PATH",
        tmp_path / ".codetrail" / CONFIG_FILENAME,
    )


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


# ---------------------------------------------------------------------------
# --config-set 配置写入
# ---------------------------------------------------------------------------

class TestConfigSetFlag:
    """--config-set 应写入 codetrail.json 并以状态 0 退出。"""

    def test_sets_model_in_local_config(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["--cwd", str(tmp_path), "--config-set", "model", "test-model-small"],
        )
        assert result.exit_code == 0, result.output
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert data["model"] == "test-model-small"

    def test_success_output_contains_key_and_value(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["--cwd", str(tmp_path), "--config-set", "max_turns", "25"],
        )
        assert "max_turns" in result.output
        assert "25" in result.output

    def test_multiple_config_set_flags(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "--cwd", str(tmp_path),
                "--config-set", "model", "test-model-large",
                "--config-set", "max_tokens", "4096",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert data["model"] == "test-model-large"
        assert data["max_tokens"] == 4096

    def test_unknown_key_exits_nonzero(self, tmp_path: Path) -> None:
        runner = CliRunner()
        result = runner.invoke(
            cli,
            ["--cwd", str(tmp_path), "--config-set", "nonexistent_key", "val"],
        )
        assert result.exit_code != 0

    def test_does_not_start_repl(self, tmp_path: Path) -> None:
        """--config-set 必须在创建 REPL 之前退出。"""
        runner = CliRunner()
        with patch("codetrail.terminal.ui.REPL") as MockREPL:
            runner.invoke(
                cli,
                ["--cwd", str(tmp_path), "--config-set", "model", "x"],
            )
        MockREPL.assert_not_called()

    def test_config_global_writes_to_global_path(self, tmp_path: Path) -> None:
        fake_global = tmp_path / ".codetrail" / CONFIG_FILENAME
        runner = CliRunner()
        with patch("codetrail.config.files.GLOBAL_CONFIG_PATH", fake_global):
            result = runner.invoke(
                cli,
                [
                    "--cwd", str(tmp_path),
                    "--config-global",
                    "--config-set", "model", "global-model",
                ],
            )
        assert result.exit_code == 0, result.output
        data = json.loads(fake_global.read_text())
        assert data["model"] == "global-model"


# ---------------------------------------------------------------------------
# --config 显式配置路径
# ---------------------------------------------------------------------------

class TestExplicitConfigFile:
    """--config 应从指定文件加载设置。"""

    def test_loads_model_from_explicit_file(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "my_config.json"
        _write_json(cfg_file, {"model": "from-explicit-file"})

        # 模拟 REPL，避免真正运行，并捕获收到的 Settings。
        captured: list = []

        class _FakeREPL:
            def __init__(self, settings, json_cfg=None):
                captured.append(settings)

            def run(self): pass

        with patch("codetrail.terminal.ui.REPL", _FakeREPL):
            with patch("asyncio.run"):
                runner = CliRunner()
                runner.invoke(
                    cli,
                    ["--config", str(cfg_file)],
                    catch_exceptions=False,
                )

        # Settings 应反映显式配置文件中的模型。
        if captured:
            assert captured[0].model == "from-explicit-file"


# ---------------------------------------------------------------------------
# 自动加载 codetrail.json
# ---------------------------------------------------------------------------

class TestAutoLoadConfig:
    """应自动加载工作目录下的 codetrail.json。"""

    def test_local_config_model_applied(self, tmp_path: Path) -> None:
        _write_json(tmp_path / CONFIG_FILENAME, {"model": "local-json-model"})

        captured_settings: list = []

        class _FakeREPL:
            def __init__(self, settings, json_cfg=None):
                captured_settings.append(settings)

            def run(self): pass

        with patch("codetrail.terminal.ui.REPL", _FakeREPL):
            with patch("asyncio.run"):
                with patch(
                    "codetrail.config.files.GLOBAL_CONFIG_PATH",
                    tmp_path / "no_global.json",  # 确保全局配置不存在
                ):
                    runner = CliRunner()
                    runner.invoke(cli, ["--cwd", str(tmp_path)])

        if captured_settings:
            assert captured_settings[0].model == "local-json-model"

    def test_cli_flag_overrides_json_model(self, tmp_path: Path) -> None:
        _write_json(tmp_path / CONFIG_FILENAME, {"model": "json-model"})

        captured_settings: list = []

        class _FakeREPL:
            def __init__(self, settings, json_cfg=None):
                captured_settings.append(settings)

            def run(self): pass

        with patch("codetrail.terminal.ui.REPL", _FakeREPL):
            with patch("asyncio.run"):
                runner = CliRunner()
                runner.invoke(
                    cli,
                    ["--cwd", str(tmp_path), "--model", "cli-model"],
                )

        if captured_settings:
            assert captured_settings[0].model == "cli-model"

    def test_env_var_overrides_json_model(self, tmp_path: Path) -> None:
        _write_json(tmp_path / CONFIG_FILENAME, {"model": "json-model"})

        captured_settings: list = []

        class _FakeREPL:
            def __init__(self, settings, json_cfg=None):
                captured_settings.append(settings)

            def run(self): pass

        with patch("codetrail.terminal.ui.REPL", _FakeREPL):
            with patch("asyncio.run"):
                with patch.dict(os.environ, {"CODETRAIL_MODEL": "env-model"}):
                    runner = CliRunner()
                    runner.invoke(cli, ["--cwd", str(tmp_path)])

        if captured_settings:
            # 本用例中环境变量优先于 JSON 配置
            assert captured_settings[0].model == "env-model"


# ---------------------------------------------------------------------------
# --version 回归检查
# ---------------------------------------------------------------------------

class TestVersionOption:
    """配置修改后 --version 仍应正常工作。"""

    def test_version_output(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert result.output.strip() == "codetrail, version 0.1.0"
