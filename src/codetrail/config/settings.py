"""运行配置、环境变量加载和服务商名称识别。

Settings 从环境变量及 .env 读取设置，main.py 再应用 JSON 配置和 CLI 参数。
ANTHROPIC_API_KEY 为密钥，ANTHROPIC_AUTH_TOKEN 为备用认证凭据，ANTHROPIC_BASE_URL 为兼容接口地址。
主模型、验证器和摘要分别配置输出上限。CODETRAIL_MAX_TURNS 限制主循环轮数。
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

DEFAULT_MAX_TOKENS: int = 32_768
"""主模型和子 Agent 未指定其他上限时允许的最大输出 Token 数。"""

DEFAULT_VERIFIER_MAX_TOKENS = 16_384
DEFAULT_VERIFIER_RETRY_MAX_TOKENS = 32_768

DEFAULT_SUMMARY_MAX_TOKENS: int = 8192
"""摘要请求的最大输出 Token 数，独立于正常回答上限配置。"""

DEFAULT_MAX_TURNS: int = 50
"""每次用户输入允许的最大 Agent 循环轮数。"""

DEFAULT_TIMEOUT: int = 600
"""HTTP 请求超时时间，单位为秒，默认 10 分钟。"""

# 同类配置共用环境变量、JSON、终端命令的校验和覆盖规则。
CONTEXT_BOOL_FIELDS = (
    "auto_compact", "deduplicate_reads", "prune_search_results", "prune_tool_results",
)
CONTEXT_INT_FIELDS = (
    "context_budget", "summary_max_tokens", "verifier_max_tokens", "verifier_retry_max_tokens",
    "compact_keep_recent", "compact_recent_tokens", "compact_user_tokens",
    "tool_prune_protect_tokens", "tool_prune_min_tokens",
    "memory_top_k", "memory_max_tokens",
)


def validate_context_int(key: str, value: int) -> None:
    """校验整数配置，近期原文和用户原话的 Token 预算都可以用 0 关闭。"""
    minimum = 0 if key in {"compact_recent_tokens", "compact_user_tokens"} else 1
    if type(value) is not int or value < minimum:
        requirement = "a positive integer" if minimum else "a non-negative integer"
        raise ValueError(f"{key} must be {requirement}")


# ============================================================================
# Settings 数据类
# ============================================================================

@dataclass
class Settings:
    """保存本次运行使用的模型、请求预算、工具和权限设置。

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
    # 估算预算包括输入上下文和主请求的输出预留，并非模型真实窗口大小。
    auto_compact: bool = True
    # 发送前省略重复读取的相同行，原始工具结果仍保留在会话中。
    deduplicate_reads: bool = True
    # 仅在主请求里省略已经用于定位文件的旧目录或路径列表。
    prune_search_results: bool = True
    # 通用清理独立于历史摘要。最近两轮之外再保护一段工具输出，收益足够才批量省略。
    prune_tool_results: bool = True
    tool_prune_protect_tokens: int = 20_000
    tool_prune_min_tokens: int = 5_000
    context_budget: int = 524_288
    summary_max_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS
    verifier_max_tokens: int = DEFAULT_VERIFIER_MAX_TOKENS
    verifier_retry_max_tokens: int = DEFAULT_VERIFIER_RETRY_MAX_TOKENS
    # 摘要时从最新交互往前保留原文。设为 0 时改用下面的消息条数目标。
    compact_recent_tokens: int = 20_000
    compact_keep_recent: int = 12
    # 从已摘要的交互中保留少量原话，含发送时的说明文字和消息开销。
    compact_user_tokens: int = 4_096
    # 常驻和关键词命中的记忆共享数量、估算 Token 两个上限。
    memory_top_k: int = 5
    memory_max_tokens: int = 2_000
    # MCP 只从 JSON 配置加载，连接在运行入口创建，不写入会话快照。
    mcp_servers: dict = field(default_factory=dict)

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
        """从环境变量读取运行配置，未设置的字段保留 Settings 默认值。

        CLI 参数在本方法调用后应用，详见 main.py。
        """
        settings = cls(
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
        for key in CONTEXT_BOOL_FIELDS:
            name = "CODETRAIL_" + key.upper()
            if name in os.environ:
                value = os.environ[name].strip().lower()
                if value not in ("true", "1", "yes", "false", "0", "no"):
                    raise ValueError(f"{name} must be true or false")
                setattr(settings, key, value in ("true", "1", "yes"))
        for key in CONTEXT_INT_FIELDS:
            value = os.environ.get("CODETRAIL_" + key.upper())
            if value is not None:
                setattr(settings, key, int(value))
        settings.validate_context_settings()
        return settings

    def validate_context_settings(self) -> None:
        """检查上下文管理开关、预算和保留条数，避免用无效配置发出请求。

        不合法时抛出 ValueError，不修改配置。这里只检查值的类型与范围，
        不判断预算是否适合当前模型，也不计算实际消息大小。
        """
        for key in CONTEXT_BOOL_FIELDS:
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be true or false")
        for key in CONTEXT_INT_FIELDS:
            validate_context_int(key, getattr(self, key))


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
