"""检查 MCP 服务配置；这里只解析数据，不启动进程或建立网络连接。"""

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    transport: str
    enabled: bool = True
    command: str = ""
    args: list[str] = field(default_factory=list)
    cwd: str | None = None
    url: str = ""
    env_from_env: dict[str, str] = field(default_factory=dict)
    headers_from_env: dict[str, str] = field(default_factory=dict)
    timeout: float = 30


def parse_mcp_servers(raw: object) -> list[MCPServerConfig]:
    """把服务名到配置的字典转成配置对象，字段有误时抛出 ValueError。

    服务名用于工具名前缀；严格限制名称和配置字段，避免拼写错误被悄悄忽略。
    凭据只引用环境变量名，不要求把令牌明文写进配置文件。
    """
    if not isinstance(raw, dict):
        raise ValueError("mcp_servers must be an object")
    result = []
    common = {"transport", "enabled", "timeout"}
    for name, value in raw.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", name):
            raise ValueError("MCP server names must contain 1-24 letters, digits, '_' or '-'")
        if not isinstance(value, dict):
            raise ValueError(f"MCP {name}: config must be an object")
        transport = value.get("transport")
        allowed = common | (
            {"command", "args", "cwd", "env_from_env"} if transport == "stdio"
            else {"url", "headers_from_env"}
        )
        if transport not in ("stdio", "streamable-http") or set(value) - allowed:
            raise ValueError(f"MCP {name}: invalid transport or unsupported fields")
        enabled = value.get("enabled", True)
        timeout = value.get("timeout", 30)
        if not isinstance(enabled, bool):
            raise ValueError(f"MCP {name}: enabled must be true or false")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"MCP {name}: timeout must be a positive number")
        for key in ("env_from_env", "headers_from_env"):
            mapping = value.get(key, {})
            if not isinstance(mapping, dict) or any(
                not isinstance(k, str) or not k or not isinstance(v, str) or not v
                for k, v in mapping.items()
            ):
                raise ValueError(f"MCP {name}: {key} must map names to environment variable names")
        if transport == "stdio":
            if not isinstance(value.get("command"), str) or not value["command"].strip():
                raise ValueError(f"MCP {name}: command is required")
            args = value.get("args", [])
            if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
                raise ValueError(f"MCP {name}: args must be a list of strings")
            if "cwd" in value and (not isinstance(value["cwd"], str) or not value["cwd"]):
                raise ValueError(f"MCP {name}: cwd must be a non-empty path")
        else:
            url = value.get("url")
            if not isinstance(url, str):
                raise ValueError(f"MCP {name}: url is required")
            try:
                parsed = urlsplit(url)
                valid = parsed.scheme in ("http", "https") and parsed.hostname and parsed.port != 0
                valid = valid and not (parsed.username or parsed.password or parsed.fragment)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"MCP {name}: use an HTTP(S) URL without embedded credentials")
        result.append(MCPServerConfig(name=name, **value))
    return result


def resolve_environment(mapping: dict[str, str]) -> dict[str, str]:
    """按配置读取环境变量；缺少变量时报错，不返回或打印其他环境变量。"""
    result = {}
    for target, source in mapping.items():
        if source not in os.environ:
            raise ValueError(f"Missing MCP environment variable: {source}")
        result[target] = os.environ[source]
    return result


def server_cwd(config: MCPServerConfig, working_dir: Path) -> Path:
    """把服务相对工作目录按 CodeTrail 的工作目录解析，而非按配置文件目录解析。"""
    return (working_dir / config.cwd).resolve() if config.cwd else working_dir
