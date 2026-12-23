"""基于 Click 的 CLI 入口。

默认启动持续对话的交互 REPL；-p 模式只执行一次输入并自动批准工具。配置依次读取环境变量及 JSON，再应用 CLI 覆盖；
字段级合并规则见 CodeTrailConfig.apply_to。可使用 /config 或 --config-set 修改 codetrail.json。
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import click

from codetrail import __version__
from codetrail.config.settings import DEFAULT_MAX_TOKENS, Settings, load_dotenv

# ============================================================================
# CLI 定义
# ============================================================================

@click.command("codetrail")
@click.version_option(__version__, prog_name="codetrail")
@click.option(
    "--model", "-m",
    default=None,
    help="Model name (overrides ANTHROPIC_MODEL / CODETRAIL_MODEL / codetrail.json).",
)
@click.option(
    "--max-tokens",
    default=None,
    type=int,
    help=f"Max output tokens per main or sub-agent response (default {DEFAULT_MAX_TOKENS}).",
)
@click.option(
    "--max-turns",
    default=None,
    type=int,
    help="Max agentic loop turns per interaction (default: 50).",
)
@click.option(
    "--auto", "auto_approve",
    is_flag=True,
    default=False,
    help="Auto-approve all tool executions (no permission prompts).",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable verbose/debug logging.",
)
@click.option(
    "--prompt", "-p",
    default=None,
    help="Run a single prompt and exit (non-interactive mode).",
)
@click.option(
    "--cwd", "-C",
    default=None,
    type=click.Path(exists=True, file_okay=False),
    help="Set the working directory for tool execution.",
)
@click.option(
    "--config",
    "config_file",
    default=None,
    type=click.Path(dir_okay=False),
    help="Path to a codetrail.json config file (overrides the default search).",
)
@click.option(
    "--config-set",
    "config_set",
    nargs=2,
    multiple=True,
    metavar="KEY VALUE",
    help=(
        "Set a config value in codetrail.json and exit.  "
        "Can be specified multiple times.  "
        "Example: --config-set model qwen-plus"
    ),
)
@click.option(
    "--config-global",
    "config_global",
    is_flag=True,
    default=False,
    help="When combined with --config-set, write to the global (~/.codetrail/) config.",
)
def cli(
    model: str | None,
    max_tokens: int | None,
    max_turns: int | None,
    auto_approve: bool,
    verbose: bool,
    prompt: str | None,
    cwd: str | None,
    config_file: str | None,
    config_set: tuple[tuple[str, str], ...],
    config_global: bool,
) -> None:
    """CodeTrail — lightweight terminal agent for coding and local automation.

    Speaks the Anthropic messages API.  Compatible with Anthropic models,
    Qwen/DashScope, KIMI/Moonshot, and OpenAI-compat providers.

    Configuration is loaded from environment variables, codetrail.json,
    and CLI flags.  Use '/config' inside the REPL to view or edit settings.
    """
    # ---- 先解析工作目录，供配置查找使用 ----
    working_dir = Path(cwd).resolve() if cwd else Path.cwd()

    # ---- 提前处理 --config-set，不启动 REPL ----
    if config_set:
        from codetrail.config.files import set_config_value
        for key, value in config_set:
            try:
                saved_path = set_config_value(
                    key, value,
                    global_=config_global,
                    working_dir=working_dir,
                )
                click.echo(f"✓  Set {key!r} → {value!r}  [{saved_path}]")
            except ValueError as exc:
                click.echo(f"✗  {exc}", err=True)
                sys.exit(1)
        sys.exit(0)

    # ---- 加载 .env，不覆盖已有环境变量 ----
    load_dotenv()

    # ---- 配置日志 ----
    log_level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # ---- 从环境变量构造配置 ----
    settings = Settings.from_env()
    settings.working_dir = working_dir

    # ---- 在环境变量之后、CLI 参数之前应用 codetrail.json ----
    from codetrail.config.files import CodeTrailConfig
    if config_file:
        json_cfg = CodeTrailConfig.from_file(Path(config_file))
    else:
        json_cfg = CodeTrailConfig.load(working_dir=working_dir)
    json_cfg.apply_to(settings)

    # ---- 最后应用 CLI 覆盖值 ----
    if model:
        settings.model = model
    if max_tokens:
        settings.max_tokens = max_tokens
    if max_turns:
        settings.max_turns = max_turns
    if auto_approve:
        settings.auto_approve = True
    settings.verbose = verbose

    # ---- 按模式启动 ----
    if prompt:
        # 单次输入模式：执行后退出
        from codetrail.core.skills import SkillError
        from codetrail.memory.store import MemoryStoreError
        from codetrail.terminal.ui import run_single_prompt
        try:
            asyncio.run(run_single_prompt(settings, prompt))
        except (MemoryStoreError, SkillError) as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        # 交互 REPL 模式
        from codetrail.terminal.ui import REPL
        repl = REPL(settings, json_cfg=json_cfg)
        try:
            asyncio.run(repl.run())
        except KeyboardInterrupt:
            print("\nGoodbye!")
            sys.exit(0)


if __name__ == "__main__":
    cli()
