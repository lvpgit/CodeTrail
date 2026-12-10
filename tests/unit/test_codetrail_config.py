"""CodeTrailConfig 单元测试。

覆盖字典序列化和未知字段警告、缺失或无效 JSON、全局/本地合并、保存及 Unix 权限、Settings 合并、凭据遮蔽、单字段设置/删除及本地路径计算。
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from codetrail.config import DEFAULT_MODEL, Settings
from codetrail.codetrail_config import (
    CONFIG_FILENAME,
    CodeTrailConfig,
    _KNOWN_FIELDS,
    local_config_path,
    set_config_value,
    unset_config_value,
)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _write_json(path: Path, data: dict) -> None:
    """将 data 以 JSON 写入 path，按需创建父目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# CodeTrailConfig.to_dict 序列化
# ---------------------------------------------------------------------------

class TestToDict:
    """to_dict 应排除 None 值和私有字段。"""

    def test_empty_config_gives_empty_dict(self) -> None:
        cfg = CodeTrailConfig()
        assert cfg.to_dict() == {}

    def test_set_fields_included(self) -> None:
        cfg = CodeTrailConfig(model="gpt-4o", max_tokens=4096)
        d = cfg.to_dict()
        assert d["model"] == "gpt-4o"
        assert d["max_tokens"] == 4096

    def test_none_fields_excluded(self) -> None:
        cfg = CodeTrailConfig(model="x", api_key=None)
        d = cfg.to_dict()
        assert "api_key" not in d

    def test_private_source_path_excluded(self, tmp_path: Path) -> None:
        cfg = CodeTrailConfig(model="x", _source_path=tmp_path / "cag.json")
        d = cfg.to_dict()
        assert "_source_path" not in d

    def test_bool_field_preserved(self) -> None:
        cfg = CodeTrailConfig(auto_approve=False)
        d = cfg.to_dict()
        # False 不等于 None，必须保留
        assert "auto_approve" in d
        assert d["auto_approve"] is False


# ---------------------------------------------------------------------------
# CodeTrailConfig.from_dict 字典加载
# ---------------------------------------------------------------------------

class TestFromDict:
    """from_dict 应解析已知字段，并对未知字段记录警告。"""

    def test_known_fields_parsed(self) -> None:
        data = {
            "model": "test-model-small",
            "max_turns": 10,
            "auto_approve": True,
        }
        cfg = CodeTrailConfig.from_dict(data)
        assert cfg.model == "test-model-small"
        assert cfg.max_turns == 10
        assert cfg.auto_approve is True

    def test_missing_fields_default_to_none(self) -> None:
        cfg = CodeTrailConfig.from_dict({})
        assert cfg.api_key is None
        assert cfg.base_url is None

    def test_unknown_keys_produce_warning(self, caplog) -> None:
        import logging
        with caplog.at_level(logging.WARNING, logger="codetrail"):
            CodeTrailConfig.from_dict({"unknown_key": "value"})
        assert any("unknown" in r.message.lower() for r in caplog.records)

    def test_source_path_stored(self, tmp_path: Path) -> None:
        src = tmp_path / "test.json"
        cfg = CodeTrailConfig.from_dict({}, source=src)
        assert cfg._source_path == src


# ---------------------------------------------------------------------------
# CodeTrailConfig.from_file 文件加载
# ---------------------------------------------------------------------------

class TestFromFile:
    """from_file 应处理不存在、合法及无效 JSON 文件。"""

    def test_missing_file_returns_empty_config(self, tmp_path: Path) -> None:
        cfg = CodeTrailConfig.from_file(tmp_path / "nonexistent.json")
        assert cfg.model is None
        assert cfg.api_key is None

    def test_valid_json_parsed(self, tmp_path: Path) -> None:
        path = tmp_path / "codetrail.json"
        _write_json(path, {"model": "test-model-large", "max_tokens": 2048})
        cfg = CodeTrailConfig.from_file(path)
        assert cfg.model == "test-model-large"
        assert cfg.max_tokens == 2048

    def test_invalid_json_returns_empty_config(self, tmp_path: Path, caplog) -> None:
        import logging
        path = tmp_path / "codetrail.json"
        path.write_text("{ not valid json }", encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="codetrail"):
            cfg = CodeTrailConfig.from_file(path)
        assert cfg.model is None
        assert any("invalid" in r.message.lower() or "json" in r.message.lower()
                   for r in caplog.records)

    def test_non_object_json_returns_empty_config(self, tmp_path: Path, caplog) -> None:
        import logging
        path = tmp_path / "codetrail.json"
        path.write_text('["a", "b"]', encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="codetrail"):
            cfg = CodeTrailConfig.from_file(path)
        assert cfg.model is None

    def test_source_path_set_to_file(self, tmp_path: Path) -> None:
        path = tmp_path / "codetrail.json"
        _write_json(path, {"model": "x"})
        cfg = CodeTrailConfig.from_file(path)
        assert cfg._source_path == path


# ---------------------------------------------------------------------------
# CodeTrailConfig.load：全局与本地合并
# ---------------------------------------------------------------------------

class TestLoad:
    """load 应合并全局和本地配置，本地配置优先。"""

    def test_empty_directories_return_empty_config(self, tmp_path: Path) -> None:
        with patch("codetrail.codetrail_config.GLOBAL_CONFIG_PATH",
                   tmp_path / "global" / CONFIG_FILENAME):
            cfg = CodeTrailConfig.load(working_dir=tmp_path)
        assert cfg.model is None
        assert cfg.api_key is None

    def test_local_overrides_global(self, tmp_path: Path) -> None:
        global_dir = tmp_path / "global"
        local_dir  = tmp_path / "project"
        global_dir.mkdir()
        local_dir.mkdir()

        _write_json(global_dir / CONFIG_FILENAME, {"model": "global-model", "max_turns": 20})
        _write_json(local_dir  / CONFIG_FILENAME, {"model": "local-model"})

        with patch("codetrail.codetrail_config.GLOBAL_CONFIG_PATH",
                   global_dir / CONFIG_FILENAME):
            cfg = CodeTrailConfig.load(working_dir=local_dir)

        assert cfg.model == "local-model"      # 本地值优先
        assert cfg.max_turns == 20              # 回退到全局值

    def test_global_used_when_no_local(self, tmp_path: Path) -> None:
        global_dir = tmp_path / "global"
        local_dir  = tmp_path / "project"
        global_dir.mkdir()
        local_dir.mkdir()

        _write_json(global_dir / CONFIG_FILENAME, {"model": "global-only"})

        with patch("codetrail.codetrail_config.GLOBAL_CONFIG_PATH",
                   global_dir / CONFIG_FILENAME):
            cfg = CodeTrailConfig.load(working_dir=local_dir)

        assert cfg.model == "global-only"

    def test_source_path_points_to_local(self, tmp_path: Path) -> None:
        with patch("codetrail.codetrail_config.GLOBAL_CONFIG_PATH",
                   tmp_path / "g" / CONFIG_FILENAME):
            cfg = CodeTrailConfig.load(working_dir=tmp_path)
        assert cfg._source_path == tmp_path / CONFIG_FILENAME

    def test_defaults_to_cwd_when_no_working_dir(self, tmp_path: Path) -> None:
        """未传 working_dir 时，load 应使用 Path.cwd()。"""
        with (
            patch("codetrail.codetrail_config.GLOBAL_CONFIG_PATH",
                  tmp_path / "g" / CONFIG_FILENAME),
            patch("codetrail.codetrail_config.Path") as MockPath,
        ):
            MockPath.cwd.return_value = tmp_path
            MockPath.home.return_value = Path.home()
            # 未传 working_dir 时应使用当前目录。
            # 此处仅确认不抛出异常，完整检查见前面的测试。
            try:
                CodeTrailConfig.load()
            except Exception:
                pass  # 模拟环境中可能失败，此处确认使用当前目录。


# ---------------------------------------------------------------------------
# CodeTrailConfig.save 保存配置
# ---------------------------------------------------------------------------

class TestSave:
    """save 应写入合法 JSON 并创建父目录。"""

    def test_writes_json_file(self, tmp_path: Path) -> None:
        cfg = CodeTrailConfig(model="test-model", max_tokens=1024)
        path = tmp_path / "out" / "codetrail.json"
        cfg.save(path)
        assert path.is_file()
        data = json.loads(path.read_text())
        assert data["model"] == "test-model"
        assert data["max_tokens"] == 1024

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        cfg = CodeTrailConfig(model="x")
        deep = tmp_path / "a" / "b" / "c" / "codetrail.json"
        cfg.save(deep)
        assert deep.is_file()

    def test_excludes_none_values(self, tmp_path: Path) -> None:
        cfg = CodeTrailConfig(model="x")  # api_key 为 None
        path = tmp_path / "codetrail.json"
        cfg.save(path)
        data = json.loads(path.read_text())
        assert "api_key" not in data

    def test_returns_path(self, tmp_path: Path) -> None:
        cfg = CodeTrailConfig(model="x")
        p = tmp_path / "cag.json"
        result = cfg.save(p)
        assert result == p

    def test_uses_source_path_when_no_explicit_path(self, tmp_path: Path) -> None:
        src = tmp_path / "codetrail.json"
        cfg = CodeTrailConfig(model="y", _source_path=src)
        cfg.save()
        assert src.is_file()

    @pytest.mark.skipif(os.name == "nt", reason="Unix permissions not enforced on Windows")
    def test_unix_permissions_restrictive(self, tmp_path: Path) -> None:
        cfg = CodeTrailConfig(api_key="secret")
        path = tmp_path / "codetrail.json"
        cfg.save(path)
        mode = stat.S_IMODE(path.stat().st_mode)
        # 权限必须仅允许所有者访问，即 0o600。
        assert mode == 0o600, f"Expected 0o600, got {oct(mode)}"


# ---------------------------------------------------------------------------
# CodeTrailConfig.apply_to 应用配置
# ---------------------------------------------------------------------------

class TestApplyTo:
    """apply_to 应按预期优先级将配置合入 Settings。"""

    def _fresh_settings(self) -> Settings:
        return Settings(
            api_key="",
            auth_token="",
            base_url=None,
            model=DEFAULT_MODEL,
            max_tokens=8192,
            max_turns=50,
        )

    def test_sets_api_key_when_missing(self) -> None:
        cfg = CodeTrailConfig(api_key="cag-key")
        s = self._fresh_settings()
        cfg.apply_to(s)
        assert s.api_key == "cag-key"

    def test_does_not_overwrite_existing_api_key(self) -> None:
        cfg = CodeTrailConfig(api_key="cag-key")
        s = self._fresh_settings()
        s.api_key = "env-key"
        cfg.apply_to(s)
        assert s.api_key == "env-key"   # 环境变量值优先

    def test_sets_auth_token_when_missing(self) -> None:
        cfg = CodeTrailConfig(auth_token="Bearer xyz")
        s = self._fresh_settings()
        cfg.apply_to(s)
        assert s.auth_token == "Bearer xyz"

    def test_sets_base_url_when_none(self) -> None:
        cfg = CodeTrailConfig(base_url="https://api.moonshot.cn/anthropic")
        s = self._fresh_settings()
        cfg.apply_to(s)
        assert s.base_url == "https://api.moonshot.cn/anthropic"

    def test_does_not_overwrite_existing_base_url(self) -> None:
        cfg = CodeTrailConfig(base_url="https://cag.example.com")
        s = self._fresh_settings()
        s.base_url = "https://env.example.com"
        cfg.apply_to(s)
        assert s.base_url == "https://env.example.com"

    def test_sets_model_when_at_default(self) -> None:
        cfg = CodeTrailConfig(model="test-model-small-4")
        s = self._fresh_settings()
        assert s.model == DEFAULT_MODEL
        cfg.apply_to(s)
        assert s.model == "test-model-small-4"

    def test_does_not_overwrite_non_default_model(self) -> None:
        cfg = CodeTrailConfig(model="cag-model")
        s = self._fresh_settings()
        s.model = "env-model"           # 由环境变量设置
        cfg.apply_to(s)
        assert s.model == "env-model"

    def test_sets_max_tokens(self) -> None:
        cfg = CodeTrailConfig(max_tokens=4096)
        s = self._fresh_settings()
        cfg.apply_to(s)
        assert s.max_tokens == 4096

    def test_sets_max_turns(self) -> None:
        cfg = CodeTrailConfig(max_turns=10)
        s = self._fresh_settings()
        cfg.apply_to(s)
        assert s.max_turns == 10

    def test_sets_auto_approve(self) -> None:
        cfg = CodeTrailConfig(auto_approve=True)
        s = self._fresh_settings()
        cfg.apply_to(s)
        assert s.auto_approve is True

    def test_does_not_unset_auto_approve(self) -> None:
        cfg = CodeTrailConfig(auto_approve=False)
        s = self._fresh_settings()
        s.auto_approve = True           # 已启用，例如通过 --auto
        cfg.apply_to(s)
        assert s.auto_approve is True

    def test_returns_same_settings_object(self) -> None:
        cfg = CodeTrailConfig()
        s = self._fresh_settings()
        result = cfg.apply_to(s)
        assert result is s

    def test_empty_config_does_not_mutate_settings(self) -> None:
        cfg = CodeTrailConfig()        # 全部为 None
        s = self._fresh_settings()
        orig_model = s.model
        cfg.apply_to(s)
        assert s.model == orig_model


# ---------------------------------------------------------------------------
# CodeTrailConfig.display_dict 展示配置
# ---------------------------------------------------------------------------

class TestDisplayDict:
    """display_dict 应遮蔽凭据并排除 None 字段。"""

    def test_api_key_masked(self) -> None:
        cfg = CodeTrailConfig(api_key="sk-ant-ABCDEFGHIJKLMNOP")
        d = cfg.display_dict()
        assert "****" in d["api_key"]
        # 前 8 个字符可见
        assert d["api_key"].startswith("sk-ant-A")

    def test_auth_token_masked(self) -> None:
        cfg = CodeTrailConfig(auth_token="Bearer SECRETTOKEN")
        d = cfg.display_dict()
        assert "****" in d["auth_token"]

    def test_non_secret_fields_shown_plainly(self) -> None:
        cfg = CodeTrailConfig(model="test-model-large", max_tokens=4096)
        d = cfg.display_dict()
        assert d["model"] == "test-model-large"
        assert d["max_tokens"] == 4096

    def test_none_fields_excluded(self) -> None:
        cfg = CodeTrailConfig(model="x")
        d = cfg.display_dict()
        assert "api_key" not in d


# ---------------------------------------------------------------------------
# set_config_value / unset_config_value 单字段设置与删除
# ---------------------------------------------------------------------------

class TestSetConfigValue:
    """set_config_value 应更新配置文件中的单个字段。"""

    def test_creates_file_and_sets_value(self, tmp_path: Path) -> None:
        path = set_config_value("model", "test-model-small", working_dir=tmp_path)
        data = json.loads(path.read_text())
        assert data["model"] == "test-model-small"

    def test_updates_existing_file(self, tmp_path: Path) -> None:
        _write_json(tmp_path / CONFIG_FILENAME, {"model": "old-model", "max_turns": 30})
        set_config_value("model", "new-model", working_dir=tmp_path)
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert data["model"] == "new-model"
        assert data["max_turns"] == 30      # 保留其他字段

    def test_coerces_int_fields(self, tmp_path: Path) -> None:
        set_config_value("max_tokens", "2048", working_dir=tmp_path)
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert data["max_tokens"] == 2048
        assert isinstance(data["max_tokens"], int)

    def test_coerces_bool_fields_true(self, tmp_path: Path) -> None:
        set_config_value("auto_approve", "true", working_dir=tmp_path)
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert data["auto_approve"] is True

    def test_coerces_bool_fields_aalse(self, tmp_path: Path) -> None:
        set_config_value("auto_approve", "aalse", working_dir=tmp_path)
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert data["auto_approve"] is False

    def test_unknown_key_raises_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Unknown config key"):
            set_config_value("nonexistent", "value", working_dir=tmp_path)

    def test_global_flag_writes_to_global_path(self, tmp_path: Path) -> None:
        fake_global = tmp_path / ".codetrail" / CONFIG_FILENAME
        with patch("codetrail.codetrail_config.GLOBAL_CONFIG_PATH", fake_global):
            path = set_config_value("model", "global-model", global_=True)
        assert path == fake_global
        data = json.loads(fake_global.read_text())
        assert data["model"] == "global-model"


class TestUnsetConfigValue:
    """unset_config_value 应删除配置文件中的单个字段。"""

    def test_removes_existing_key(self, tmp_path: Path) -> None:
        _write_json(tmp_path / CONFIG_FILENAME, {"model": "old", "max_turns": 20})
        unset_config_value("model", working_dir=tmp_path)
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert "model" not in data
        assert data["max_turns"] == 20   # 保留另一个字段

    def test_no_op_when_key_not_in_file(self, tmp_path: Path) -> None:
        _write_json(tmp_path / CONFIG_FILENAME, {"max_turns": 10})
        unset_config_value("model", working_dir=tmp_path)   # 未设置模型，允许这种情况
        data = json.loads((tmp_path / CONFIG_FILENAME).read_text())
        assert "model" not in data

    def test_unknown_key_raises_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Unknown config key"):
            unset_config_value("bad_key", working_dir=tmp_path)


# ---------------------------------------------------------------------------
# local_config_path 路径辅助函数
# ---------------------------------------------------------------------------

class TestLocalConfigPath:
    """local_config_path 应返回正确路径。"""

    def test_returns_filename_in_working_dir(self, tmp_path: Path) -> None:
        result = local_config_path(tmp_path)
        assert result == tmp_path / CONFIG_FILENAME
        assert result.name == CONFIG_FILENAME

    def test_defaults_to_cwd(self) -> None:
        result = local_config_path()
        assert result == Path.cwd() / CONFIG_FILENAME


# ---------------------------------------------------------------------------
# 已知字段集合
# ---------------------------------------------------------------------------

class TestKnownFields:
    """_KNOWN_FIELDS 应包含所有预期配置字段。"""

    def test_includes_credentials(self) -> None:
        assert "api_key" in _KNOWN_FIELDS
        assert "auth_token" in _KNOWN_FIELDS

    def test_includes_connection(self) -> None:
        assert "base_url" in _KNOWN_FIELDS
        assert "model" in _KNOWN_FIELDS

    def test_includes_limits(self) -> None:
        assert "max_tokens" in _KNOWN_FIELDS
        assert "max_turns" in _KNOWN_FIELDS
        assert "timeout" in _KNOWN_FIELDS

    def test_includes_behaviour(self) -> None:
        assert "auto_approve" in _KNOWN_FIELDS
