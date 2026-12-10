"""运行配置、环境变量加载和服务商名称识别。

Settings 从环境变量及 .env 读取设置，main.py 再应用 JSON 配置和 CLI 参数。
ANTHROPIC_API_KEY 为密钥；ANTHROPIC_AUTH_TOKEN 为备用认证凭据；ANTHROPIC_BASE_URL 为兼容接口地址；ANTHROPIC_MODEL/CODETRAIL_MODEL 指定模型；CODETRAIL_MAX_TOKENS 限制单次输出；CODETRAIL_MAX_TURNS 限制循环轮数。
可连接 Anthropic 及提供兼容接口的 Qwen/DashScope、KIMI/Moonshot 和代理服务。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# ============================================================================
# 默认值
# ============================================================================

DEFAULT_MODEL: str = "qwen-plus"
"""未指定其他模型时使用的默认模型。"""

DEFAULT_MAX_TOKENS: int = 8192
"""每次 API 响应允许的最大输出 Token 数。"""

DEFAULT_MAX_TURNS: int = 50
"""每次用户输入允许的最大 Agent 循环轮数。"""

DEFAULT_TIMEOUT: int = 600
"""HTTP 请求超时时间，单位为秒，默认 10 分钟。"""


# ============================================================================
# Settings 数据类
# ============================================================================

@dataclass
class Settings:
    """运行时配置，由环境变量、配置文件和 CLI 参数共同确定。

    构造阶段可修改；运行期间界面也可能更新自动批准等设置。
    """

    # API 连接配置
    api_key: str = ""
    auth_token: str = ""
    base_url: str | None = None
    model: str = DEFAULT_MODEL

    # 生成与轮数限制
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_turns: int = DEFAULT_MAX_TURNS
    timeout: int = DEFAULT_TIMEOUT

    # 行为开关
    auto_approve: bool = False
    verbose: bool = False

    # 工作目录，在启动时解析
    working_dir: Path = field(default_factory=Path.cwd)

    # ------------------------------------------------------------------
    # 派生属性
    # ------------------------------------------------------------------

    @property
    def provider_label(self) -> str:
        """根据接口地址推断便于阅读的服务商名称，仅用于欢迎画面等信息展示。"""
        if not self.base_url:
            return "Anthropic"
        url = self.base_url.lower()
        if "dashscope" in url:
            return "Qwen/DashScope"
        if "moonshot" in url:
            return "KIMI/Moonshot"
        if "openai" in url:
            return "OpenAI-compat"
        return "Custom"

    @property
    def effective_api_key(self) -> str:
        """返回可用凭据，api_key 优先于 auth_token。

        两者都没有时返回空字符串，APIClient 构造时会抛出异常。
        """
        return self.api_key or self.auth_token

    # ------------------------------------------------------------------
    # 工厂方法
    # ------------------------------------------------------------------

    @classmethod
    def from_env(cls) -> Settings:
        """仅根据 os.environ 构造新的 Settings。

        CLI 参数在本方法调用后应用，详见 main.py。
        """
        return cls(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            auth_token=os.environ.get("ANTHROPIC_AUTH_TOKEN", ""),
            base_url=os.environ.get("ANTHROPIC_BASE_URL") or None,
            model=(
                os.environ.get("CODETRAIL_MODEL")
                or os.environ.get("ANTHROPIC_MODEL")
                or DEFAULT_MODEL
            ),
            max_tokens=int(
                os.environ.get("CODETRAIL_MAX_TOKENS", str(DEFAULT_MAX_TOKENS))
            ),
            max_turns=int(
                os.environ.get("CODETRAIL_MAX_TURNS", str(DEFAULT_MAX_TURNS))
            ),
        )


# ============================================================================
# .env 加载器
# ============================================================================

def load_dotenv(path: Path | None = None) -> None:
    """从 .env 读取 KEY=VALUE，作为环境变量的缺省值。

    支持无引号、单引号或双引号值、# 注释和空行；绝不覆盖已存在的环境变量。path 默认是当前进程工作目录下的 .env。
    """
    if path is None:
        path = Path.cwd() / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("\"'")
        # 不覆盖已经存在的环境变量。
        if key not in os.environ:
            os.environ[key] = value
