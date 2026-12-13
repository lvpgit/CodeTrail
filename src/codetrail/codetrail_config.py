"""codetrail.json 持久化配置支持。

提供全局 ~/.codetrail/codetrail.json 和工作目录本地配置的读写。字段均可省略；本地配置优先于全局，之后按 apply_to 的字段规则合入 Settings，最后由 CLI 覆盖。
支持 api_key、auth_token、base_url、model、max_tokens、max_turns、auto_approve 和 timeout。文件可能包含凭据：Unix 写入后设置为 0o600；Windows 应放在用户私有目录。
"""

from __future__ import annotations

import json
import logging
import os
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("codetrail")

# ============================================================================
# 路径
# ============================================================================

#: 全局与本地配置共用的文件名。
CONFIG_FILENAME: str = "codetrail.json"

#: 全局配置目录：~/.codetrail/
GLOBAL_CONFIG_DIR: Path = Path.home() / ".codetrail"

#: 全局配置文件：~/.codetrail/codetrail.json
GLOBAL_CONFIG_PATH: Path = GLOBAL_CONFIG_DIR / CONFIG_FILENAME

#: 已知字段名，用于校验和未知字段警告。
_KNOWN_FIELDS: frozenset[str] = frozenset({
    "api_key",
    "auth_token",
    "base_url",
    "model",
    "max_tokens",
    "max_turns",
    "auto_approve",
    "timeout",
    "auto_compact",
    "context_budget",
    "summary_max_tokens",
    "compact_keep_recent",
    "memory_top_k",
    "memory_max_tokens",
    "mcp_servers",
})


# ============================================================================
# 配置数据类
# ============================================================================

@dataclass
class CodeTrailConfig:
    """可修改的 codetrail.json 配置快照。

    所有字段默认 None，表示本层未设置；序列化时省略 None 和私有字段。
    api_key/auth_token 为凭据；base_url 为接口地址；model 为模型；max_tokens 为单次输出限制；max_turns 为任务轮数；auto_approve 控制自动批准；timeout 为 HTTP 超时秒数；_source_path 记录读取来源。
    """

    api_key:      str | None  = None
    auth_token:   str | None  = None
    base_url:     str | None  = None
    model:        str | None  = None
    max_tokens:   int | None  = None
    max_turns:    int | None  = None
    auto_approve: bool | None = None
    timeout:      int | None  = None
    auto_compact: bool | None = None
    context_budget: int | None = None
    summary_max_tokens: int | None = None
    compact_keep_recent: int | None = None
    memory_top_k: int | None = None
    memory_max_tokens: int | None = None
    mcp_servers: dict | None = None

    # 内部字段：记录配置的保存或读取来源。
    _source_path: Path | None = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------
    # 序列化
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """序列化为普通字典，仅保留显式设置的非 None 值，排除私有字段。"""
        return {
            k: v
            for k, v in asdict(self).items()
            if not k.startswith("_") and v is not None
        }

    # ------------------------------------------------------------------
    # 加载与保存
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: Path | None = None) -> "CodeTrailConfig":
        """根据 data 字典构造 CodeTrailConfig，source 记录来源路径。

        未知字段会记录警告并被忽略。
        """
        unknown = set(data) - _KNOWN_FIELDS
        if unknown:
            logger.warning(
                "codetrail.json: unknown keys %s — ignored", sorted(unknown)
            )

        return cls(
            api_key      = data.get("api_key"),
            auth_token   = data.get("auth_token"),
            base_url     = data.get("base_url"),
            model        = data.get("model"),
            max_tokens   = data.get("max_tokens"),
            max_turns    = data.get("max_turns"),
            auto_approve = data.get("auto_approve"),
            timeout      = data.get("timeout"),
            auto_compact = data.get("auto_compact"),
            context_budget = data.get("context_budget"),
            summary_max_tokens = data.get("summary_max_tokens"),
            compact_keep_recent = data.get("compact_keep_recent"),
            memory_top_k = data.get("memory_top_k"),
            memory_max_tokens = data.get("memory_max_tokens"),
            mcp_servers = data.get("mcp_servers"),
            _source_path = source,
        )

    @classmethod
    def from_file(cls, path: Path) -> "CodeTrailConfig":
        """从 path 指定的 JSON 文件读取配置。

        文件不存在、JSON 解析失败或顶层不是对象时返回空配置；解析失败时记录警告。
        """
        if not path.is_file():
            return cls(_source_path=path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                logger.warning(
                    "codetrail.json at %s is not a JSON object — ignored", path
                )
                return cls(_source_path=path)
            return cls.from_dict(raw, source=path)
        except json.JSONDecodeError as exc:
            logger.warning("codetrail.json at %s has invalid JSON: %s", path, exc)
            return cls(_source_path=path)

    @classmethod
    def load(cls, working_dir: Path | None = None) -> "CodeTrailConfig":
        """合并全局和本地配置，本地显式值优先。

        working_dir 默认 Path.cwd()。返回的 _source_path 指向本地配置路径，即使该文件不存在。
        """
        if working_dir is None:
            working_dir = Path.cwd()

        global_cfg = cls.from_file(GLOBAL_CONFIG_PATH)
        local_cfg  = cls.from_file(working_dir / CONFIG_FILENAME)

        # 合并：本地显式值覆盖全局值，None 表示使用全局值。
        merged = cls(
            api_key      = local_cfg.api_key      or global_cfg.api_key,
            auth_token   = local_cfg.auth_token   or global_cfg.auth_token,
            base_url     = local_cfg.base_url     or global_cfg.base_url,
            model        = local_cfg.model        or global_cfg.model,
            max_tokens   = local_cfg.max_tokens   if local_cfg.max_tokens is not None
                           else global_cfg.max_tokens,
            max_turns    = local_cfg.max_turns    if local_cfg.max_turns is not None
                           else global_cfg.max_turns,
            auto_approve = local_cfg.auto_approve if local_cfg.auto_approve is not None
                           else global_cfg.auto_approve,
            timeout      = local_cfg.timeout      if local_cfg.timeout is not None
                           else global_cfg.timeout,
            _source_path = working_dir / CONFIG_FILENAME,
        )
        for key in (
            "auto_compact", "context_budget", "summary_max_tokens", "compact_keep_recent",
            "memory_top_k", "memory_max_tokens", "mcp_servers",
        ):
            local_value = getattr(local_cfg, key)
            setattr(merged, key, local_value if local_value is not None else getattr(global_cfg, key))
        return merged

    def save(self, path: Path | None = None) -> Path:
        """将配置写入 JSON，按需创建父目录，并返回目标路径。

        path 优先，其次 self._source_path，最后全局路径；Unix 写入后设置权限 0o600，使文件仅允许所有者读写。
        """
        target = path or self._source_path or GLOBAL_CONFIG_PATH
        target.parent.mkdir(parents=True, exist_ok=True)

        content = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        target.write_text(content, encoding="utf-8")

        # Unix 设置严格文件权限，Windows 不执行此操作。
        if os.name == "posix":
            os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)

        logger.info("Config saved to %s", target)
        return target

    # ------------------------------------------------------------------
    # 与 Settings 合并
    # ------------------------------------------------------------------

    def apply_to(self, settings: "Any") -> "Any":
        """把非 None 配置按字段规则合入 settings，并原地返回同一对象。

        应在读取环境变量之后、应用 CLI 参数之前调用；具体覆盖条件见各字段分支。
        """
        if self.mcp_servers is not None:
            from copy import deepcopy

            from codetrail.mcp_config import parse_mcp_servers
            parse_mcp_servers(self.mcp_servers)
            settings.mcp_servers = deepcopy(self.mcp_servers)
        if self.api_key is not None and not settings.api_key:
            settings.api_key = self.api_key
        if self.auth_token is not None and not settings.auth_token:
            settings.auth_token = self.auth_token
        if self.base_url is not None and settings.base_url is None:
            settings.base_url = self.base_url
        if self.model is not None:
            # 当前模型等于默认值时，才应用 JSON 中的模型。
            from codetrail.config import DEFAULT_MODEL
            if settings.model == DEFAULT_MODEL:
                settings.model = self.model
        if self.max_tokens is not None:
            settings.max_tokens = self.max_tokens
        if self.max_turns is not None:
            settings.max_turns = self.max_turns
        if self.auto_approve is not None and not settings.auto_approve:
            settings.auto_approve = self.auto_approve
        if self.timeout is not None:
            settings.timeout = self.timeout
        for key in (
            "auto_compact", "context_budget", "summary_max_tokens", "compact_keep_recent",
            "memory_top_k", "memory_max_tokens",
        ):
            value = getattr(self, key)
            if value is not None:
                if key == "auto_compact" and not isinstance(value, bool):
                    raise ValueError("auto_compact must be true or false")
                if key != "auto_compact" and (type(value) is not int or value <= 0):
                    raise ValueError(f"{key} must be a positive integer")
                setattr(settings, key, value)
        return settings

    # ------------------------------------------------------------------
    # 展示辅助函数
    # ------------------------------------------------------------------

    def display_dict(self) -> dict[str, str]:
        """返回供展示的已设置字段字典，将 API 密钥与认证令牌替换为 ***。"""
        d = self.to_dict()
        for secret_key in ("api_key", "auth_token"):
            if secret_key in d and d[secret_key]:
                val = str(d[secret_key])
                # 只显示前 8 个字符，其余部分遮蔽。
                visible = val[:8] if len(val) > 8 else val[:4]
                d[secret_key] = f"{visible}{'*' * (len(val) - len(visible))}"
        return d


# ============================================================================
# 便捷辅助函数
# ============================================================================

def local_config_path(working_dir: Path | None = None) -> Path:
    """返回 working_dir 下的 codetrail.json 路径；未提供目录时使用 Path.cwd()。"""
    return (working_dir or Path.cwd()) / CONFIG_FILENAME


def set_config_value(key: str, value: Any, global_: bool = False,
                     working_dir: Path | None = None) -> Path:
    """更新全局或本地配置中的单个字段，并返回写入路径。

    key 为字段名，value 会转换为对应类型。global_=True 时写入全局配置，否则写入 working_dir 下的本地配置。不支持的字段名抛出 ValueError。
    """
    if key not in _KNOWN_FIELDS:
        raise ValueError(
            f"Unknown config key {key!r}. "
            f"Valid keys: {sorted(_KNOWN_FIELDS)}"
        )

    if global_:
        cfg = CodeTrailConfig.from_file(GLOBAL_CONFIG_PATH)
        cfg._source_path = GLOBAL_CONFIG_PATH
    else:
        path = local_config_path(working_dir)
        cfg = CodeTrailConfig.from_file(path)
        cfg._source_path = path

    # 类型转换
    if key == "mcp_servers":
        from codetrail.mcp_config import parse_mcp_servers
        value = json.loads(value) if isinstance(value, str) else value
        parse_mcp_servers(value)
    elif key in (
        "context_budget", "summary_max_tokens", "compact_keep_recent",
        "memory_top_k", "memory_max_tokens",
    ):
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(f"{key} must be a positive integer")
        value = int(value)
        if value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    elif key == "auto_compact":
        if isinstance(value, str) and value.lower() in ("true", "1", "yes", "false", "0", "no"):
            value = value.lower() in ("true", "1", "yes")
        if not isinstance(value, bool):
            raise ValueError("auto_compact must be true or false")
    elif key in ("max_tokens", "max_turns", "timeout"):
        value = int(value)
    elif key == "auto_approve":
        if isinstance(value, str):
            value = value.lower() in ("true", "1", "yes")

    setattr(cfg, key, value)
    return cfg.save()


def unset_config_value(key: str, global_: bool = False,
                       working_dir: Path | None = None) -> Path:
    """删除全局或本地配置中的 key 字段，返回写入路径。

    global_=True 时修改全局配置，否则按 working_dir 查找本地配置。不支持的字段名抛出 ValueError。
    """
    if key not in _KNOWN_FIELDS:
        raise ValueError(
            f"Unknown config key {key!r}. "
            f"Valid keys: {sorted(_KNOWN_FIELDS)}"
        )

    if global_:
        cfg = CodeTrailConfig.from_file(GLOBAL_CONFIG_PATH)
        cfg._source_path = GLOBAL_CONFIG_PATH
    else:
        path = local_config_path(working_dir)
        cfg = CodeTrailConfig.from_file(path)
        cfg._source_path = path

    setattr(cfg, key, None)
    return cfg.save()
