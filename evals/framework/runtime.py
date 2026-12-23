"""为批量评测和独立验证器准备运行参数及互不覆盖的报告目录。"""

import argparse
from datetime import datetime
from itertools import count
from pathlib import Path

from codetrail.config.files import CodeTrailConfig
from codetrail.config.settings import Settings, load_dotenv


def positive(value: str) -> int:
    """将命令行中的次数、并发数和限时转成正整数，无效值在评测开始前报错。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return number


def load_settings(args: argparse.Namespace) -> Settings:
    """为本批评测准备各组共用的模型和运行参数，避免组间比较时使用不同的预算。

    只有真实请求才读取本机配置并检查密钥。离线回放无需配置模型服务。
    """
    if args.live:
        load_dotenv()
        settings = CodeTrailConfig.load(working_dir=Path.cwd()).apply_to(Settings.from_env())
        if args.model:
            settings.model = args.model
        if not settings.effective_api_key:
            raise ValueError("未配置模型凭据。去掉 --live 可离线回放")
    else:
        settings = Settings(model="replay")
    settings.max_turns = args.max_turns
    # 只有多轮专项固定预算，独立验证器和原有题库沿用各自配置。
    config = getattr(args, "context_settings", {})
    for key in (
        "context_budget", "max_tokens", "summary_max_tokens",
        "compact_keep_recent", "compact_recent_tokens", "compact_user_tokens",
        "tool_prune_protect_tokens", "tool_prune_min_tokens",
    ):
        if key in config:
            setattr(settings, key, config[key])
    settings.validate_context_settings()
    return settings


def create_report_dir(root: Path, started: datetime) -> Path:
    """按评测开始的日期和时间创建独立目录，同一秒启动多批时依次追加 -02、-03。"""
    day = root / started.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%H-%M-%S")
    for index in count(1):
        folder = day / (stamp if index == 1 else f"{stamp}-{index:02d}")
        # 直接创建目录，避免两个评测进程同时判断目录不存在后写到一起。
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
