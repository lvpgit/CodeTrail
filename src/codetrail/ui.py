"""终端界面：交互 REPL、流式展示和权限确认。

REPL 使用 prompt-toolkit 的输入历史和 Rich 展示对话、工具状态及子任务进度；run_single_prompt 执行单次输入。依赖 Rich >=13.0 和 prompt-toolkit >=3.0。
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import sqlite3
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from codetrail import __version__
from codetrail.agent import Agent, AgentCallbacks
from codetrail.config import CONTEXT_INT_FIELDS, Settings
from codetrail.memory_commands import describe, handle_memory_command
from codetrail.memory_store import Memory, MemoryStore, MemoryStoreError
from codetrail.planning import Plan
from codetrail.session_state import SessionState
from codetrail.session_store import SessionRecord, SessionStore, SessionStoreError
from codetrail.skills import SkillCatalog, SkillError
from codetrail.tools import AskUserTool, ToolResult, create_tool_registry
from codetrail.tools.extra_tests_tool import decision_label
from codetrail.tracing import TraceStore

if TYPE_CHECKING:
    from codetrail.codetrail_config import CodeTrailConfig
    from codetrail.mcp_client import MCPManager


# ============================================================================
# 终端主题
# ============================================================================

THEME = Theme({
    # 基础信息与结构样式
    "info":          "bold cyan",
    "warning":       "bold yellow",
    "error":         "bold red",
    "success":       "bold green",
    "dim":           "dim white",
    "muted":         "grey50",

    # 工具分类颜色
    "tool.name":     "bold magenta",
    "tool.read":     "bold cyan",
    "tool.write":    "bold yellow",
    "tool.system":   "bold blue",
    "tool.agent":    "bold bright_magenta",
    "tool.ok":       "green",
    "tool.err":      "red",

    # 子 Agent 展示
    "agent.border":  "bright_magenta",
    "agent.label":   "bold bright_magenta",
    "agent.type":    "magenta",
    "agent.turn":    "dim magenta",

    # 配置展示
    "cfg.key":       "bold cyan",
    "cfg.value":     "bright_white",
    "cfg.source":    "dim cyan",
    "cfg.missing":   "dim red",

    # 输入与交互
    "prompt":        "bold blue",
    "perm.allow":    "bold green",
    "perm.deny":     "bold red",
    "perm.always":   "bold bright_green",
})
"""终端界面的 Rich 主题。

包括信息/警告/错误/成功等基础样式，tool.* 工具分类样式，agent.* 子任务样式，以及 prompt、perm.allow、perm.deny、perm.always 等交互样式。
"""


# ============================================================================
# 工具分类辅助函数
# ============================================================================

#: 工具名称到展示类别样式的映射。
_TOOL_STYLES: dict[str, str] = {
    "Read":    "tool.read",
    "Glob":    "tool.read",
    "Grep":    "tool.read",
    "ListDir": "tool.read",
    "LoadSkill": "tool.read",
    "SearchMemory": "tool.read",
    "SaveMemory": "tool.write",
    "TodoWrite": "tool.name",
    "Bash":    "tool.system",
    "Write":   "tool.write",
    "Edit":    "tool.write",
    "AskUser": "tool.name",
    "Task":    "tool.agent",
}

#: 工具名称到前置图标的映射。
_TOOL_ICONS: dict[str, str] = {
    "Read":    "📄",
    "Glob":    "🔍",
    "Grep":    "🔎",
    "ListDir": "📂",
    "LoadSkill": "📖",
    "SearchMemory": "🔎",
    "SaveMemory": "📝",
    "TodoWrite": "📋",
    "Bash":    "⚡",
    "Write":   "✏️ ",
    "Edit":    "🔧",
    "AskUser": "❓",
    "Task":    "🤖",
}


def _tool_style(name: str) -> str:
    """返回指定工具名对应的 Rich 样式标签。"""
    return _TOOL_STYLES.get(name, "tool.name")


def _tool_icon(name: str) -> str:
    """返回指定工具名对应的展示图标。"""
    return _TOOL_ICONS.get(name, "🔩")


def _format_tool_summary(tool_name: str, input_data: dict[str, Any]) -> str:
    """根据 tool_name 和 input_data 生成便于阅读的单行调用摘要，通常不超过约 100 个字符。"""
    if tool_name == "TodoWrite":
        return ""  # 等校验成功后再展示清单
    if tool_name in ("SaveMemory", "SearchMemory"):
        return "project memory"
    if tool_name == "LoadSkill":
        return escape(str(input_data.get("name", ""))[:64])
    if tool_name == "Bash":
        return input_data.get("command", "")[:100]
    if tool_name == "RunExtraTests":
        return "运行临时 pytest 补充用例"
    if tool_name == "SkipExtraTests":
        return "记录跳过补测的原因"
    if tool_name == "ReportTestConflict":
        return "报告补测断言与需求的冲突"
    if tool_name in ("Read", "Write", "Edit"):
        return input_data.get("path", "")[:100]
    if tool_name in ("Grep",):
        pattern = input_data.get("pattern", "")[:50]
        path    = input_data.get("path", "")[:30]
        return f"{pattern!r}  in {path}" if path else f"{pattern!r}"
    if tool_name == "Glob":
        return input_data.get("pattern", "")[:80]
    if tool_name == "Task":
        return input_data.get("description", input_data.get("prompt", ""))[:80]
    return str(input_data)[:100]


def _show_plan(console: Console, plan: Plan) -> None:
    """展示当前会话的计划。每行任务都按普通文本输出。"""
    if not plan.todos:
        console.print("当前会话暂无任务计划。", style="muted")
        return
    markers = {
        "completed": ("✓", "success"),
        "in_progress": ("→", "bold cyan"),
        "pending": ("○", "muted"),
    }
    console.print(f"任务计划 · 已完成 {plan.completed}/{len(plan.todos)}", style="info")
    for item in plan.todos:
        marker, style = markers[item["status"]]
        console.print(Text(f"  {marker}  {item['content']}", style=style))


def _show_skills(console: Console, skills: SkillCatalog) -> None:
    """列出当前生效的技能和来源，不读取正文，也不请求模型。"""
    for info in skills.entries.values():
        console.print(
            f"{info.name} [{info.source}]  {info.description}", markup=False, highlight=False,
        )
    if not skills.entries:
        console.print("No skills found. Add .codetrail/skills/<name>/SKILL.md.", style="info")
    for warning in skills.warnings:
        console.print(warning, style="warning", markup=False)


def _trace_steps(root: dict, depth: int = 0):
    """按开始顺序展开轨迹，保留审批和子任务的层级。"""
    for step in root["children"]:
        yield depth, step
        yield from _trace_steps(step, depth + 1)


def _trace_reply(data: dict) -> str:
    """说明模型的回复类型。工具是否执行由后续调度决定。"""
    stop = data.get("stop")
    if stop == "tool_use":
        names = "、".join(data.get("tools", []))
        prefix = "附带说明并" if data.get("has_text") else ""
        return f"{prefix}请求调用 {names}" if names else "请求调用工具"
    if stop == "max_tokens":
        return "达到输出上限"
    if stop == "end_turn":
        if data.get("has_text") is False:
            return "未返回文本"
        replies = {
            "main": "最终答复", "subagent": "子任务答复", "summary": "返回摘要",
            "verifier": "未给出补测决策",
        }
        return replies[data["role"]]
    return "结束生成"


def _trace_timeline(steps: list[tuple[int, dict]]) -> Table:
    """把执行轨迹排成表格，让用户按时间查看模型请求、工具执行和验证结果。

    一次模型调用拆成请求和回复两行，耗时只显示一次。运行 pytest 的工具行
    会列出退出码和累计失败次数，方便对照纠错前后的结果。
    """
    table = Table("+ms", "步骤", "状态", "耗时 ms", "详情", box=None)
    labels = {
        "prepare": "准备上下文", "memory": "记忆检索", "approval": "人工审批",
        "summary": "生成摘要", "preview": "输出预览", "subagent": "子任务",
        "correction": "纠错反馈", "extra_decision": "补测决策",
        "verifier": "独立验证",
    }
    roles = {
        "main": "主 Agent", "subagent": "子 Agent", "summary": "上下文摘要",
        "verifier": "独立验证器",
    }
    number = 0
    for depth, step in steps:
        kind, data, status = step["kind"], step["data"], step["status"]
        start, duration = step["start_ms"], step["duration_ms"]
        indent = "  " * depth
        if kind == "model":
            number += 1
            source = roles[data["role"]]
            detail = f"in {data.get('input_tokens', '?')}"
            if status != "ok":
                detail = data.get("error", "未收到完整回复")
            if "max_tokens" in data:
                detail += f" · 输出上限 {data['max_tokens']}"
            table.add_row(
                str(start), Text(f"{indent}模型请求 #{number}", style="bold cyan"),
                Text(status), str(duration), Text(f"{source} · {detail}"),
            )
            if status != "ok":
                continue
            table.add_row(
                str(round(start + duration, 2)),
                Text(f"{indent}模型回复 #{number}", style="green"),
                Text(data.get("stop") or "-"), "",
                Text(f"{_trace_reply(data)} · out {data.get('output_tokens', '?')}"),
            )
            continue

        label = labels.get(kind, kind)
        details = " ".join(f"{k}={v}" for k, v in data.items() if k not in ("name", "call_id"))
        if kind == "extra_decision":
            details = decision_label(data)
        elif kind == "tool":
            label = "工具未执行" if status in ("denied", "unknown", "skipped") else "工具执行"
            details = f"{data['name']}  {details}".rstrip()
            if "attempt" in data and "verification" in data:
                label = "补充测试" if data["name"] == "RunExtraTests" else "测试验证"
                if data.get("auto_retry"):
                    label = "自动复测"
                details = (
                    f"pytest 第 {data['attempt']} 次 · {data['verification']} · "
                    f"退出码 {data.get('exit_code', '-')} · 累计失败 {data['failures']}"
                )
                if "failure_kind" in data:
                    details += f" · {data['failure_kind']}"
            if data["name"] == "TodoWrite" and status == "ok":
                label = "计划更新"
                details = (
                    f"TodoWrite  已完成 {data['completed']}/{data['total']}  "
                    f"进行中 {data['in_progress']}  待办 {data['pending']}"
                )
        table.add_row(
            str(start), Text(indent + label, style="bold magenta" if kind == "tool" else ""),
            Text(status), str(duration), Text(details),
        )
    return table


def _show_trace(console: Console, store: TraceStore, arg: str) -> None:
    """查看当前目录的执行记录，不加载会话或请求模型。"""
    listing = arg.lower() == "list"
    if arg and not listing and not arg.isdecimal():
        console.print("Usage: /trace [list|ID]", markup=False)
        return
    try:
        rows = store.recent(int(arg) if arg and not listing else None, 10 if listing else 1)
        records = [(row, json.loads(row["payload"])) for row in rows]
    except (sqlite3.Error, ValueError, OverflowError) as exc:
        console.print(f"Could not read traces: {exc}", style="warning", markup=False)
        return
    if not records:
        console.print("No matching trace in this working directory.", style="muted")
        return
    if listing:
        table = Table("ID", "Started (UTC)", "Mode", "Session", "Status", "ms")
        for row, root in records:
            table.add_row(
                str(row["id"]), row["started_at"][:19].replace("T", " "), root["kind"],
                (row["session_id"] or "-")[:8], root["status"], str(root["duration_ms"]),
            )
        console.print(table)
        return

    row, root = records[0]
    steps = list(_trace_steps(root))
    models = [s["data"] for _, s in steps if s["kind"] == "model"]
    tools = [s["status"] for _, s in steps if s["kind"] == "tool"]
    executed = sum(status not in ("unknown", "denied", "skipped") for status in tools)
    summaries = sum(s["kind"] == "summary" and s["status"] == "ok" for _, s in steps)
    previews = sum(s["kind"] == "preview" for _, s in steps)
    reason = root["data"].get("error", root["status"])
    console.print(
        f"Trace #{row['id']} · {root['kind']} · {row['started_at']} · {root['data']['model']}\n"
        f"{reason} · {root['duration_ms']} ms · {len(models)} model calls · "
        f"in {sum(m.get('input_tokens', 0) for m in models)} / "
        f"out {sum(m.get('output_tokens', 0) for m in models)} tokens\n"
        f"Tools {tools.count('ok')}/{executed} OK · "
        f"{tools.count('denied')} denied · {tools.count('unknown')} unknown · "
        f"{summaries} summaries · {previews} previews",
        markup=False,
    )
    if "verification" in root["data"]:
        data = root["data"]
        console.print(
            f"pytest 验证 · {data['verification']} · 执行 {data['attempts']} 次 · "
            f"失败 {data['failures']} 次", markup=False,
        )
    if steps:
        console.print(_trace_timeline(steps))


def _show_memory_result(console: Console, name: str, result: ToolResult) -> None:
    """模型搜索只在终端显示状态，完整正文可通过本地命令查看。"""
    if result.is_error:
        console.print(f"  ✗  {result.output}", style="tool.err", markup=False)
    else:
        message = result.output if name == "SaveMemory" else "Project memory search complete."
        console.print(f"  ✓  {message}", style="tool.ok", markup=False)


def _show_skill_result(console: Console, result: ToolResult) -> None:
    """终端只报告加载状态，避免把指南正文或其中的 Markdown 当作界面标记。"""
    if result.is_error:
        console.print(f"  ✗  {result.output}", style="tool.err", markup=False)
    else:
        console.print("  ✓  Skill instructions loaded.", style="tool.ok")


def _expand_skill_command(command: str, skills: SkillCatalog) -> str:
    """将用户指定的指南附在本次任务后，直接进入普通对话流程。"""
    parts = command.split(maxsplit=2)
    if len(parts) < 2:
        raise SkillError("Usage: /skill <name> [task]")
    guide = skills.load(parts[1])
    return (
        f"{command}\n\nUse the following skill for this task. "
        "If the task is unclear, ask for the missing details.\n" + guide
    )


async def _close_connections(connections: AsyncExitStack) -> None:
    """关闭连接时处理 Windows 对端先断开引起的套接字清理错误。"""
    if sys.platform != "win32":
        await connections.aclose()
        return

    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def on_error(loop: asyncio.AbstractEventLoop, context: dict) -> None:
        exc = context.get("exception")
        callback = getattr(context.get("handle"), "_callback", None)
        name = getattr(callback, "__qualname__", "")
        if (
            isinstance(exc, ConnectionResetError)
            and getattr(exc, "winerror", None) == 10054
            and name == "_ProactorBasePipeTransport._call_connection_lost"
        ):
            # CPython 的 shutdown() 失败会跳过紧接着的 close()。
            # 按原回调的顺序关闭套接字并释放引用。其他异常交回原处理器。
            transport = callback.__self__
            sock = getattr(transport, "_sock", None)
            if sock is not None:
                sock.close()
                transport._sock = None
                logging.getLogger("codetrail").debug("Peer reset during Windows socket shutdown")
                return
        if previous is not None:
            previous(loop, context)
        else:
            loop.default_exception_handler(context)

    loop.set_exception_handler(on_error)
    try:
        await connections.aclose()
        # Proactor 用 call_soon 安排关闭回调。让已排队的回调先执行一轮。
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)


@asynccontextmanager
async def _agent_connections(agent: Agent) -> AsyncIterator[MCPManager]:
    """交互和单次任务共用同一套清理流程。退出时先关闭 MCP 再释放模型连接。"""
    from codetrail.mcp_client import MCPManager
    from codetrail.mcp_config import parse_mcp_servers

    settings = agent.settings
    connections = AsyncExitStack()
    connections.push_async_callback(agent.client.close)
    try:
        manager = MCPManager(
            parse_mcp_servers(settings.mcp_servers), agent.registry, settings.working_dir,
        )
        yield await connections.enter_async_context(manager)
    finally:
        await _close_connections(connections)


# ============================================================================
# 交互式 REPL
# ============================================================================

class REPL:
    """CodeTrail 的交互式读取、执行和显示循环。

    管理 ToolRegistry、Agent、带文件历史的 PromptSession 和 Rich Console。支持 /help、/clear、/compact、/usage、/config、/exit 等命令。settings 为运行配置，json_cfg 为可选的已加载 JSON 配置。
    """

    def __init__(self, settings: Settings, json_cfg: "CodeTrailConfig | None" = None) -> None:
        self.settings = settings
        self._json_cfg = json_cfg          # 已加载的 CodeTrailConfig，可能为 None
        self.console = Console(theme=THEME, highlight=True)
        self._reset_stream()

        # ---- 创建工具注册表 ----
        self.registry = create_tool_registry()
        history_path = Path.home() / ".codetrail" / "history"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_store = SessionStore(history_path.parent / "sessions.db")
        self.trace_store = TraceStore(history_path.parent / "traces.db", settings.working_dir)
        self.memory_store = MemoryStore(self.session_store.path, settings.working_dir)

        # ---- 注入 AskUser 回调 ----
        # AskUser 允许 Agent 在循环中向用户提问。
        # 在创建 Agent 前注入异步回调。
        for tool in self.registry.all_tools:
            if isinstance(tool, AskUserTool):
                tool.ask_callback = self._ask_user_callback

        # ---- 创建带界面回调的 Agent ----
        self.callbacks = AgentCallbacks(
            on_text=self._on_text,
            on_thinking=self._on_thinking,
            on_tool_start=self._on_tool_start,
            on_tool_end=self._on_tool_end,
            ask_permission=self._ask_permission,
            ask_user=self._ask_user_callback,
            confirm_memory=self._confirm_memory,
            on_memory_warning=lambda text: self.console.print(text, style="warning", markup=False),
            on_verification=self._on_verification,
            on_turn_complete=self._on_turn_complete,
            on_compaction=lambda message: self.console.print(
                f"\n{message}", style="info", markup=False,
            ),
            on_sub_agent_progress=self._on_sub_agent_progress,
            on_sub_agent_tool_start=self._on_sub_agent_tool_start,
            on_sub_agent_tool_end=self._on_sub_agent_tool_end,
        )
        self.agent = Agent(
            settings, self.registry, self.callbacks, memory_store=self.memory_store,
        )
        self.agent.reload_skills()

        self.session_id = uuid.uuid4().hex
        self._session_revision = 0       # 上次成功保存的版本；下次写入时比对，版本不符则拒绝覆盖
        self._session_dirty = False      # 内存中的对话与上次快照不一致
        self._session_incomplete = False # 本轮未正常结束；为真时不把中断状态写入快照
        # ---- 输入历史：把终端敲过的内容写入文件，供上下键回看和补全 ----
        self.session: PromptSession = PromptSession(
            history=FileHistory(str(history_path)),
            auto_suggest=AutoSuggestFromHistory(),
        )

    # ------------------------------------------------------------------
    # 主事件循环
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """在交互期间复用模型和 MCP 连接。"""
        async with _agent_connections(self.agent) as manager:
            self.mcp_manager = manager
            if manager.connections:
                self._show_mcp_status()
            await self._run_conversation()

    def _show_mcp_status(self) -> None:
        """展示 MCP 连接状态和模型可调用的工具名，不显示认证信息。"""
        manager = getattr(self, "mcp_manager", None)
        lines = manager.status_lines() if manager else ["MCP connections have not started."]
        self.console.print("\n".join(lines), style="info", markup=False)

    async def _run_conversation(self) -> None:
        """运行 REPL 直到用户退出。

        通过线程池等待输入，分发斜杠命令，调用 Agent 并显示流文本和工具状态，同时处理 Ctrl+C 中断与 Ctrl+D/EOF。
        """
        self._print_welcome()
        if self.agent.skills.warnings:
            self.console.print(
                "Some skills were skipped. See /skills for details.", style="warning",
            )
        self._check_api_key()
        await self._run_config_wizard()
        self._initialize_session()

        while True:
            try:
                user_input = await self._get_input()
                if user_input is None:
                    break  # EOF：用户按下 Ctrl+D

                user_input = user_input.strip()
                if not user_input:
                    continue  # 空行：不执行操作

                # ---- 分发斜杠命令 ----
                # /skill 是一条带任务的输入，先加载指南，再复用普通输入的保存和中断处理。
                memory_query = user_input  # 只用用户输入检索，避免指南正文误触发召回。
                command = user_input.split(maxsplit=1)[0].lower()
                if command == "/verify":
                    # 带任务的 /verify 继续交给 Agent.run() 判断验证要求，单独输入时只显示用法。
                    if user_input.lower().split() in (["/verify"], ["/verify", "--extra"]):
                        self.console.print(Text("用法 /verify [--extra] <任务>"), style="info")
                        continue
                elif command == "/skill":
                    try:
                        user_input = _expand_skill_command(user_input, self.agent.skills)
                    except SkillError as exc:
                        self.console.print(str(exc), style="warning", markup=False)
                        continue
                elif user_input.startswith("/"):
                    should_exit = await self._dispatch_command(user_input)
                    if should_exit:
                        break
                    continue

                # ---- 运行 Agent ----
                self._reset_stream()
                self._session_dirty = True
                self._session_incomplete = True
                try:
                    # capture 为本次输入创建 chat 根节点。离开 with 时保存整棵树。
                    with self.trace_store.capture("chat", self.settings.model, self.session_id):
                        # Agent 通过 UI 回调实时显示流式文本。
                        result = await self.agent.run(user_input, memory_query=memory_query)
                except KeyboardInterrupt:
                    self.console.print("\n[warning]⚠  Interrupted.[/]")
                    self._report_unsaved_turn()
                    continue
                except Exception as exc:
                    self.console.print(f"\n[error]✗  Error: {exc}[/]")
                    self._report_unsaved_turn()
                    continue

                self._session_incomplete = False
                self._save_session()

                # 没有流式文本时，将最终结果作为 Markdown 渲染。
                if not self._has_streamed_text and result:
                    self._render_markdown(result)
                elif self._has_streamed_text:
                    # 流式文本后补充换行。
                    self.console.print()

            except KeyboardInterrupt:
                self.console.print("\n[dim]Ctrl+C — exiting.[/]")
                break
            except EOFError:
                break

        if self._session_dirty and not self._session_incomplete:
            self._save_session()
        self.console.print("\n[dim]👋  Goodbye![/]")

    def _report_unsaved_turn(self) -> None:
        """提醒用户本轮未保存，磁盘仍保留上次快照；这里只显示提示，不改变状态。"""
        self.console.print(
            "This turn was not saved. The last saved snapshot is unchanged. "
            "Use /exit and restart in this directory to load the last saved session. "
            "/clear also erases the current session's saved history.", style="warning",
        )

    def _show_session(self, record: SessionRecord) -> None:
        """显示会话 ID、标题和保存时间；历史模型与当前模型不同时也显示差异。"""
        self.console.print(
            f"Session {record.id}: {record.title}\nSaved: {record.updated_at}\n"
            f"Loaded {len(record.state.messages)} messages. /new starts a fresh conversation.",
            style="info", markup=False,
        )
        if record.model != self.settings.model:
            self.console.print(
                f"Saved model: {record.model}; continuing with current model: {self.settings.model}",
                style="warning", markup=False,
            )

    def _adopt_session(self, record: SessionRecord) -> None:
        """将 record 设为当前会话，恢复 Agent 数据并展示历史。

        同步会话 ID 和写入版本，清除未保存、中断及流式展示标记。
        这里只采用已读到或已保存的记录，不自行查询数据库或执行历史工具。
        """
        # restore_state 在修改 Agent 前完成所有校验。
        self.agent.restore_state(record.state)
        self.session_id = record.id
        self._session_revision = record.revision
        self._session_dirty = False
        self._session_incomplete = False
        self._reset_stream()
        self._show_session(record)
        self._show_history()
        if self.agent.plan.active:
            _show_plan(self.console, self.agent.plan)

    def _show_history(self, show_all: bool = False) -> None:
        """仅展示内存中的历史记录，不调用模型、工具或存储层。

        默认按真正的用户输入取最近三次交互，工具结果不作为新交互。
        默认缩短长文本和工具输出；完整模式展示当前仍保留的全部内容。
        """
        messages = self.agent.messages
        summary = self.agent.context_summary
        if not messages and not summary:
            self.console.print("No conversation history yet.", style="muted")
            return
        starts = []
        for index, message in enumerate(messages):
            content = message.get("content", "")
            has_results = isinstance(content, list) and any(
                block.get("type") == "tool_result" for block in content
            )
            if message["role"] == "user" and not has_results:
                starts.append(index)
        start = starts[-3] if not show_all and len(starts) > 3 else 0
        shortened = False

        def preview(text: str, limit: int) -> str:
            nonlocal shortened
            if not show_all and len(text) > limit:
                shortened = True
                return text[:limit] + "\n… [history preview shortened]"
            return text

        self.console.print(Rule("Conversation history — display only", style="muted"))
        if summary:
            self.console.print("Earlier context summary (not the original transcript)", style="info")
            self._render_markdown(preview(summary, 4000))
        if self.agent.user_quotes:
            self.console.print(
                f"Earlier user messages retained: {len(self.agent.user_quotes)}", style="info",
            )
            if show_all:
                for quote in self.agent.user_quotes:
                    self.console.print(Text(quote))
        if start:
            self.console.print(
                f"Showing the last 3 user interactions; {len(starts) - 3} earlier hidden. "
                "Use /history all to view all retained messages.", style="muted",
            )
        for message in messages[start:]:
            role = message["role"]
            content = message.get("content", "")
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for block in blocks:
                kind = block.get("type")
                if kind == "text" and block.get("text"):
                    self.console.print("\nYou" if role == "user" else "\nAssistant", style="info")
                    text = preview(block["text"], 4000)
                    if role == "assistant":
                        self._render_markdown(text)
                    else:
                        self.console.print(text, markup=False, highlight=False)
                elif kind == "tool_use":
                    self.console.print(
                        f"\nRecorded tool call: {block['name']} ({block['id']})",
                        style="muted", markup=False,
                    )
                    if block["name"] == "TodoWrite" and not show_all:
                        continue  # 默认回顾时跳过旧版本的计划正文
                    arguments = json.dumps(block["input"], ensure_ascii=False)
                    self.console.print(preview(arguments, 500), markup=False, highlight=False)
                elif kind == "tool_result":
                    status = "error" if block.get("is_error") else "ok"
                    self.console.print(
                        f"Recorded tool result: {block['tool_use_id']} ({status})",
                        style="muted", markup=False,
                    )
                    self.console.print(
                        preview(block.get("content", ""), 500), markup=False, highlight=False,
                    )
        if shortened:
            self.console.print(
                "Some entries were shortened for display. Use /history all for full content.",
                style="muted",
            )
        self.console.print(Rule("End of history", style="muted"))

    def _initialize_session(self) -> None:
        """启动时查找当前工作目录最近保存的会话，找到后恢复并展示。

        没有记录时保持新会话；记录损坏时显示原因，不自动换用更早的记录。
        不请求模型，首次正常完成用户任务后才保存新会话。
        """
        try:
            # 最近会话的历史内容
            record = self.session_store.latest(self.settings.working_dir)
            if record is not None:
                self._adopt_session(record)
                return
        except (SessionStoreError, ValueError) as exc:
            self.console.print(f"Could not restore session: {exc}", style="warning", markup=False)
        self.console.print(
            f"New session: {self.session_id}. It will be saved after a completed turn.",
            style="info",
        )

    def _save_session(self, state: SessionState | None = None) -> bool:
        """将当前会话写入数据库，成功返回 True，无法保存时提示并返回 False。

        不传 state 时，导出 Agent 当前状态；本轮仍处于中断状态则拒绝保存。
        显式传入 state 时保存指定状态，成功后再装入 Agent，/clear 用它保存空会话。
        保存成功后更新 revision，并清除未保存和中断标记；失败不替换内存或旧快照。
        """
        if state is None and self._session_incomplete:
            self._report_unsaved_turn()
            return False
        try:
            record = self.session_store.save(
                self.session_id, state if state is not None else self.agent.export_state(),
                self.settings.working_dir, self.settings.model, self._session_revision,
            )
        except (SessionStoreError, ValueError) as exc:
            self.console.print(f"Session not saved: {exc}", style="warning", markup=False)
            return False
        if state is not None:
            self.agent.restore_state(record.state)
        self._session_revision = record.revision
        self._session_dirty = False
        self._session_incomplete = False
        return True

    def _switch_session(self, session_id: str | None) -> None:
        """切换到指定 ID 的会话；session_id 为 None 时新建空会话。

        当前会话有未保存内容时先尝试保存，失败就停止切换。
        目标会话也保存一次以更新时间，使它成为该目录下次启动时默认恢复的会话，
        然后用 _adopt_session() 替换内存状态并展示历史。
        """
        try:
            target = (
                self.session_store.load(session_id, self.settings.working_dir)
                if session_id else None
            )
            if self._session_dirty and not self._save_session():
                return
            # 切换到自身时不采用切换前读到的旧 revision。
            if session_id == self.session_id:
                target = self.session_store.load(session_id, self.settings.working_dir)
            record = self.session_store.save(
                target.id if target else uuid.uuid4().hex,
                target.state if target else SessionState(),
                self.settings.working_dir,
                target.model if target else self.settings.model,
                target.revision if target else 0,
            )
            self._adopt_session(record)
        except (SessionStoreError, ValueError) as exc:
            self.console.print(f"Session switch failed: {exc}", style="warning", markup=False)

    def _list_sessions(self) -> None:
        """查询并显示当前工作目录的会话列表，用星号标出正在使用的会话。"""
        try:
            rows = self.session_store.list_sessions(self.settings.working_dir)
        except SessionStoreError as exc:
            self.console.print(str(exc), style="warning", markup=False)
            return
        if not rows:
            self.console.print("No saved sessions in this working directory.", style="muted")
            return
        table = Table(title="Sessions in current working directory")
        for heading in ("", "ID", "Title", "Saved (UTC)"):
            table.add_column(heading)
        for row in rows:
            table.add_row(
                "*" if row["id"] == self.session_id else "",
                Text(row["id"]), Text(row["title"]), Text(row["updated_at"]),
            )
        self.console.print(table)

    # ------------------------------------------------------------------
    # 用户输入
    # ------------------------------------------------------------------

    async def _get_input(self) -> str | None:
        """在线程池内调用同步 PromptSession.prompt，避免等待输入时阻塞事件循环。

        返回用户文本；EOF/Ctrl+D 时返回 None。
        """
        try:
            loop = asyncio.get_running_loop()
            text = await loop.run_in_executor(
                None,
                lambda: self.session.prompt("\n❯ ", multiline=False),
            )
            return text
        except EOFError:
            return None
        except KeyboardInterrupt:
            raise  # 由调用方处理 Ctrl+C 退出

    # ------------------------------------------------------------------
    # 斜杠命令分发
    # ------------------------------------------------------------------

    async def _dispatch_command(self, cmd: str) -> bool:
        """执行用户输入的斜杠命令，返回是否退出程序。

        /compact 需要等待模型摘要：成功后保存，失败则显示原因并保留上下文。
        /memory 可能需要等待用户批准，其他命令交给同步的 _handle_command()。
        """
        command = cmd.strip().split(maxsplit=1)[0].lower()
        if command == "/memory":
            try:
                await handle_memory_command(
                    cmd, self.memory_store, self.console, self._confirm_memory,
                )
            except MemoryStoreError as exc:
                self.console.print(str(exc), style="warning", markup=False)
            return False
        if command != "/compact":
            return self._handle_command(cmd)
        self.console.print("Summarizing older context with the current model…", style="info")
        try:
            with self.trace_store.capture("compact", self.settings.model, self.session_id) as trace:
                changed = await self.agent.summarize_history()
                if not changed:
                    trace.status = "skipped"
        except Exception as exc:
            self.console.print(f"Context unchanged: {exc}", style="warning", markup=False)
            return False
        if not changed:
            self.console.print(
                "No older complete interactions to summarize. "
                "All messages fit the retention target or belong to the latest interaction.",
                style="muted",
            )
            return False
        self._session_dirty = True
        # 摘要核心已验证消息完整配对，允许显式保存这个可继续对话的状态。
        self._session_incomplete = False
        self._save_session()
        return False

    def _handle_command(self, cmd: str) -> bool:
        """分发以 / 开头的完整命令 cmd；返回 True 表示退出 REPL，False 表示继续。"""
        parts = cmd.strip().split(maxsplit=1)
        command = parts[0].lower()

        if command == "/skills":
            if len(parts) > 1:
                if parts[1].lower() != "reload":
                    self.console.print("Usage: /skills [reload]", style="warning", markup=False)
                    return False
                self.agent.reload_skills()
                self.console.print("Skills reloaded.", style="info")
            _show_skills(self.console, self.agent.skills)
            return False

        if command == "/mcp":
            self._show_mcp_status()
            return False

        if command in ("/exit", "/quit", "/q"):
            return True

        if command == "/sessions":
            self._list_sessions()
            return False

        if command == "/plan":
            if len(parts) == 1:
                _show_plan(self.console, self.agent.plan)
            elif parts[1].lower() != "clear":
                self.console.print("Usage: /plan [clear]", style="warning", markup=False)
            elif self._session_incomplete:
                self._report_unsaved_turn()
            elif self.agent.plan.todos:
                # 先保存副本。版本冲突时保留当前计划和消息。
                state = self.agent.export_state()
                state.todos.clear()
                if self._save_session(state):
                    self.console.print("已清空任务计划，保留会话历史。", style="success")
            else:
                _show_plan(self.console, self.agent.plan)
            return False

        if command == "/history":
            arg = parts[1].strip().lower() if len(parts) > 1 else ""
            if arg not in ("", "all"):
                self.console.print("Usage: /history [all]", style="warning", markup=False)
            else:
                self._show_history(show_all=arg == "all")
            return False

        if command == "/new":
            self._switch_session(None)
            return False

        if command == "/resume":
            if len(parts) < 2 or not parts[1].strip():
                self.console.print("Usage: /resume <session ID>", style="warning")
            else:
                self._switch_session(parts[1].strip())
            return False

        if command == "/clear":
            if self._save_session(SessionState()):
                self.console.print("[success]✓  Current conversation cleared and saved.[/]")
            return False

        if command == "/trace":
            _show_trace(self.console, self.trace_store, parts[1].strip() if len(parts) > 1 else "")
            return False

        if command == "/usage":
            self._print_usage_table()
            return False

        if command == "/help":
            self._print_help_table()
            return False

        if command == "/config":
            arg = parts[1].strip() if len(parts) > 1 else ""
            self._handle_config_command(arg)
            return False

        self.console.print(f"[warning]⚠  Unknown command: [bold]{command}[/][/]")
        self._print_help_table()
        return False

    def _print_help_table(self) -> None:
        """以表格显示可用的斜杠命令。"""
        table = Table(
            show_header=True,
            header_style="bold cyan",
            border_style="cyan",
            title="Available Commands",
            title_style="bold cyan",
            padding=(0, 1),
        )
        table.add_column("Command",     style="bold", no_wrap=True)
        table.add_column("Description", style="white")

        commands = [
            ("/help",           "Show this command reference"),
            ("/sessions",       "List saved sessions in this working directory"),
            ("/history [all]",  "Show recent history, or all retained messages"),
            ("/resume <ID>",    "Load a saved session without replaying tools"),
            ("/new",            "Start a new session and keep the previous one"),
            ("/clear",          "Clear and save the current session (including usage)"),
            ("/compact",        "Summarize older context using the current model (API call)"),
            ("/usage",          "Display cumulative token usage statistics"),
            ("/plan [clear]",   "Show or clear the current session's task plan"),
            ("/verify [--extra] <任务>", "要求 pytest 通过，默认按需补测，--extra 强制补测"),
            ("/trace [list|ID]", "Show the latest task, recent traces or one trace by ID"),
            ("/mcp",            "Show MCP connection status and tool names"),
            ("/memory [help]",  "List project memories or show search/add/update/delete syntax"),
            ("/skills [reload]", "List skills and sources, or rescan skill directories"),
            ("/skill <name> [task]", "Run a task with a specific skill (API call)"),
            ("/config",         "View effective config  (from codetrail.json + env)"),
            ("/exit",           "Exit the application  (Ctrl+D also works)"),
        ]
        for cmd, desc in commands:
            table.add_row(Text(cmd), desc)

        self.console.print(table)

    def _handle_config_command(self, arg: str) -> None:
        """处理 /config 后的 arg。

        空参数显示合并后配置；set KEY VALUE 修改本地配置；global KEY VALUE 修改全局配置；unset KEY 删除本地字段；path 显示配置路径。
        """
        from codetrail.codetrail_config import (
            _KNOWN_FIELDS,
            GLOBAL_CONFIG_PATH,
            CodeTrailConfig,
            local_config_path,
            set_config_value,
            unset_config_value,
        )

        tokens = arg.split() if arg else []

        # /config：显示生效配置
        if not tokens:
            self._print_config_table()
            return

        sub = tokens[0].lower()

        # /config path：显示配置路径
        if sub == "path":
            local = local_config_path(self.settings.working_dir)
            self.console.print(
                f"[cfg.key]Global config:[/]  [cfg.value]{GLOBAL_CONFIG_PATH}[/]  "
                f"[cfg.source]({'exists' if GLOBAL_CONFIG_PATH.is_file() else 'not found'})[/]"
            )
            self.console.print(
                f"[cfg.key]Local config: [/]  [cfg.value]{local}[/]  "
                f"[cfg.source]({'exists' if local.is_file() else 'not found'})[/]"
            )
            return

        # /config set KEY VALUE：设置本地字段
        if sub == "set" and len(tokens) >= 3:
            key, value = tokens[1], " ".join(tokens[2:])
            try:
                path = set_config_value(
                    key, value, global_=False,
                    working_dir=self.settings.working_dir,
                )
                self.console.print(
                    f"[success]✓[/]  Set [cfg.key]{key}[/] = [cfg.value]{value!r}[/]  "
                    f"[cfg.source]→ {path}[/]"
                )
                # 热更新：应用到运行中的配置。
                cfg = CodeTrailConfig.from_file(path)
                cfg.apply_to(self.settings)
                if key == "mcp_servers":
                    self.console.print(
                        "Restart CodeTrail to apply MCP connection changes.", style="info",
                    )
            except ValueError as exc:
                self.console.print(f"[error]✗  {exc}[/]")
            return

        # /config global KEY VALUE：设置全局字段
        if sub == "global" and len(tokens) >= 3:
            key, value = tokens[1], " ".join(tokens[2:])
            try:
                path = set_config_value(key, value, global_=True)
                self.console.print(
                    f"[success]✓[/]  Set (global) [cfg.key]{key}[/] = [cfg.value]{value!r}[/]  "
                    f"[cfg.source]→ {path}[/]"
                )
            except ValueError as exc:
                self.console.print(f"[error]✗  {exc}[/]")
            return

        # /config unset KEY：删除本地字段
        if sub == "unset" and len(tokens) >= 2:
            key = tokens[1]
            try:
                path = unset_config_value(
                    key, global_=False,
                    working_dir=self.settings.working_dir,
                )
                self.console.print(
                    f"[success]✓[/]  Removed [cfg.key]{key}[/] from local config  "
                    f"[cfg.source]→ {path}[/]"
                )
            except ValueError as exc:
                self.console.print(f"[error]✗  {exc}[/]")
            return

        # 未知子命令
        self.console.print(
            "[warning]Usage:[/]  "
            "[bold]/config[/]  "
            "[bold]/config set KEY VALUE[/]  "
            "[bold]/config global KEY VALUE[/]  "
            "[bold]/config unset KEY[/]  "
            "[bold]/config path[/]"
        )
        self.console.print(
            f"[muted]Valid keys: {', '.join(sorted(_KNOWN_FIELDS))}[/]"
        )

    def _print_config_table(self) -> None:
        """以表格显示当前生效配置及环境变量、JSON 或默认值等来源，并对凭据进行遮蔽。"""
        from codetrail.codetrail_config import (
            GLOBAL_CONFIG_PATH,
            CodeTrailConfig,
            local_config_path,
        )

        s = self.settings
        local_path = local_config_path(s.working_dir)

        # 判断各字段是否来自 JSON 配置。
        local_cfg  = CodeTrailConfig.from_file(local_path)
        global_cfg = CodeTrailConfig.from_file(GLOBAL_CONFIG_PATH)

        def _source(field: str, local_val: Any, global_val: Any) -> str:
            """返回给定字段的简短来源标签。"""
            import os
            env_map = {
                "api_key":    "ANTHROPIC_API_KEY",
                "auth_token": "ANTHROPIC_AUTH_TOKEN",
                "base_url":   "ANTHROPIC_BASE_URL",
                "model":      ("CODETRAIL_MODEL", "ANTHROPIC_MODEL"),
                "max_tokens": "CODETRAIL_MAX_TOKENS",
                "max_turns":  "CODETRAIL_MAX_TURNS",
                "auto_compact": "CODETRAIL_AUTO_COMPACT",
                **{key: "CODETRAIL_" + key.upper() for key in CONTEXT_INT_FIELDS},
            }
            # 摘要配置沿用数值配置的合并规则：本地 JSON > 全局 JSON > 环境变量。
            if field in ("auto_compact", *CONTEXT_INT_FIELDS):
                if local_val is not None:
                    return f"local:{local_path.name}"
                if global_val is not None:
                    return "global:~/.codetrail"
            env_keys = env_map.get(field, "")
            if isinstance(env_keys, str):
                env_keys = (env_keys,)
            for ek in env_keys:
                if os.environ.get(ek):
                    return f"env:{ek}"
            if local_val is not None:
                return f"local:{local_path.name}"
            if global_val is not None:
                return "global:~/.codetrail"
            return "default"

        table = Table(
            show_header=True,
            header_style="bold cyan",
            border_style="cyan",
            title="Effective Configuration",
            title_style="bold cyan",
            padding=(0, 1),
        )
        table.add_column("Key",    style="cfg.key",   no_wrap=True)
        table.add_column("Value",  style="cfg.value")
        table.add_column("Source", style="cfg.source", no_wrap=True)

        def _mask(val: str | None, field: str) -> str:
            if not val:
                return "[cfg.missing](not set)[/]"
            if field in ("api_key", "auth_token") and len(val) > 8:
                return val[:8] + "****"
            return val

        rows: list[tuple[str, Any, str, str]] = [
            ("api_key",      s.effective_api_key, local_cfg.api_key,      "api_key"),
            ("auth_token",   s.auth_token,         local_cfg.auth_token,   "auth_token"),
            ("base_url",     s.base_url or "",      local_cfg.base_url,     "base_url"),
            ("model",        s.model,               local_cfg.model,        "model"),
            ("max_tokens",   str(s.max_tokens),     local_cfg.max_tokens,   "max_tokens"),
            ("max_turns",    str(s.max_turns),       local_cfg.max_turns,    "max_turns"),
            ("auto_approve", str(s.auto_approve),   local_cfg.auto_approve, "auto_approve"),
            ("timeout",      str(s.timeout),         local_cfg.timeout,      "timeout"),
            ("auto_compact", str(s.auto_compact), local_cfg.auto_compact, "auto_compact"),
        ]
        for key in CONTEXT_INT_FIELDS:
            rows.append((key, str(getattr(s, key)), getattr(local_cfg, key), key))
        for field_name, value, local_val, field_key in rows:
            global_val = getattr(global_cfg, field_key, None)
            src = _source(field_key, local_val, global_val)
            display = _mask(str(value) if value is not None else None, field_key)
            table.add_row(field_name, display, src)

        table.add_section()
        table.add_row(
            "local config",
            str(local_path),
            "exists" if local_path.is_file() else "not found",
        )
        table.add_row(
            "global config",
            str(GLOBAL_CONFIG_PATH),
            "exists" if GLOBAL_CONFIG_PATH.is_file() else "not found",
        )

        self.console.print(table)
        self.console.print(
            "[muted]Edit with:[/]  "
            "[bold]/config set KEY VALUE[/]   "
            "[bold]/config global KEY VALUE[/]"
        )


    def _print_usage_table(self) -> None:
        """以表格显示累计 Token 用量。"""
        usage = self.agent.client.usage
        table = Table(
            show_header=True,
            header_style="bold cyan",
            border_style="cyan",
            title="Token Usage",
            title_style="bold cyan",
            padding=(0, 1),
        )
        table.add_column("Metric",  style="bold", no_wrap=True)
        table.add_column("Count",   style="bold bright_white", justify="right")

        rows: list[tuple[str, int]] = [
            ("Input tokens",           usage.input_tokens),
            ("Output tokens",          usage.output_tokens),
            ("Cache read tokens",      usage.cache_read_tokens),
            ("Cache creation tokens",  usage.cache_creation_tokens),
            ("Total tokens",           usage.total),
        ]
        for label, count in rows:
            table.add_row(label, f"{count:,}")

        table.add_section()
        table.add_row("Agent turns", str(self.agent.turn_count))

        self.console.print(table)

    # ------------------------------------------------------------------
    # 流式展示回调
    # ------------------------------------------------------------------

    def _reset_stream(self) -> None:
        """新一轮对话或切换会话时，清除上一段的标题、换行和正文显示标记。"""
        self._stream_section: str | None = None
        self._line_start = True
        self._has_streamed_text = False

    def _end_stream_section(self) -> None:
        """切换到下一段、工具或统计行前补齐缺失的换行。"""
        if not self._line_start:
            self.console.print()
        self._line_start = True
        self._stream_section = None

    def _on_text(self, text: str) -> None:
        """正式回答保留原文和缩进。只在首个非空片段到达时显示标题。"""
        if not text:
            return
        if self._stream_section != "answer":
            self._end_stream_section()
            self.console.print(Rule(Text("回答", style="bold cyan"), style="cyan", align="left"))
            self._stream_section = "answer"
        self._has_streamed_text = True
        self.console.file.write(text)
        self.console.file.flush()
        self._line_start = text.endswith("\n")

    def _on_thinking(self, text: str) -> None:
        """按行给思考内容加竖线。流式片段可能从一行中间开始。"""
        if not text:
            return
        if self._stream_section != "thinking":
            self._end_stream_section()
            self.console.print(Rule(
                Text("思考", style="bold grey70"), style="muted", characters="┄", align="left",
            ))
            self._stream_section = "thinking"
        prefix = "│ " if self._line_start else ""
        body = prefix + "│ ".join(text.splitlines(keepends=True))
        self.console.print(Text(body, style="muted"), end="", soft_wrap=True)
        self._line_start = text.endswith("\n")

    def _on_verification(self, message: str) -> None:
        """结束当前输出段，在新行显示测试失败或需要补验的提示，避免和模型答复混在一起。"""
        self._end_stream_section()
        self.console.print(message, style="warning", markup=False)

    def _on_tool_start(self, tool_name: str, input_data: dict[str, Any]) -> None:
        """显示工具开始执行的图标、名称和输入摘要，写工具使用提示色。

        Task 的流式开始事件被抑制，进入此回调时已完成权限判断，input_data 为完整参数。
        """
        self._end_stream_section()
        icon    = _tool_icon(tool_name)
        style   = _tool_style(tool_name)
        summary = _format_tool_summary(tool_name, input_data)

        # 子 Agent 使用专门的两行展示。
        if tool_name == "Task":
            agent_type = input_data.get("agent_type", "general-purpose")
            agent_name = input_data.get("name", agent_type)
            self.console.print(
                f"\n[{style}]{icon} Task[/]  "
                f"[agent.label]{agent_name}[/] "
                f"[agent.type]({agent_type})[/]  "
                f"[dim]{summary}[/]"
            )
            self.console.print(
                "  [agent.turn]Starting sub-agent …[/]"
            )
        else:
            self.console.print(
                f"\n[{style}]{icon} {tool_name}[/]  [dim]{summary}[/]"
            )

    def _on_tool_end(self, tool_name: str, result: ToolResult) -> None:
        """显示 tool_name 的执行结果：成功时显示勾号和单行预览，失败时显示错误标记及消息。result 为 ToolResult。"""
        if tool_name in ("SaveMemory", "SearchMemory"):
            _show_memory_result(self.console, tool_name, result)
        elif tool_name == "LoadSkill":
            _show_skill_result(self.console, result)
        elif tool_name == "TodoWrite" and not result.is_error:
            _show_plan(self.console, self.agent.plan)
        elif result.is_error:
            # 显示错误的完整第一行。
            first_line = result.output.split("\n")[0][:200]
            self.console.print(f"  [tool.err]✗  {first_line}[/]")
        else:
            if tool_name == "Task":
                # 子 Agent 结果：显示带输出摘要的成功面板。
                lines    = result.output.strip().splitlines()
                preview  = "\n".join(lines[:5])
                if len(lines) > 5:
                    preview += f"\n[muted]  … ({len(lines) - 5} more lines)[/]"
                self.console.print(Panel(
                    f"[tool.ok]{preview}[/]",
                    title="[agent.label]Sub-agent result[/]",
                    border_style="agent.border",
                    padding=(0, 1),
                ))
            else:
                # 普通工具：单行成功预览。
                preview = result.output[:150].replace("\n", " ")
                self.console.print(
                    f"  [tool.ok]✓[/]  [dim]{preview}[/]"
                )

    async def _on_sub_agent_progress(
        self, turn: int, max_turns: int, name: str
    ) -> None:
        """显示子 Agent 的轮数进度；turn 为刚完成轮数，max_turns 为上限，name 为显示名称。"""
        self.console.print(
            f"    [agent.turn]↳ [{name}] turn {turn}/{max_turns}[/]"
        )

    def _on_sub_agent_tool_start(self, tool_name: str, input_data: dict[str, Any]) -> None:
        """在子 Agent 执行工具前显示缩进状态。

        由 SubAgent.run 的回调触发，以 6 个空格缩进和较淡样式区分父子活动；参数为 tool_name 和 input_data。
        """
        icon    = _tool_icon(tool_name)
        style   = _tool_style(tool_name)
        summary = _format_tool_summary(tool_name, input_data)
        self.console.print(
            f"      [{style}]{icon} {tool_name}[/]  [dim]{summary}[/]"
        )

    def _on_sub_agent_tool_end(self, tool_name: str, result: ToolResult) -> None:
        """显示子 Agent 工具完成后的缩进结果；tool_name 为名称，result 为 ToolResult。"""
        if result.is_error:
            first_line = result.output.split("\n")[0][:150]
            self.console.print(f"        [tool.err]✗  {first_line}[/]")
        else:
            preview = result.output[:100].replace("\n", " ")
            self.console.print(f"        [tool.ok]✓  [dim]{preview}[/]")

    # ------------------------------------------------------------------
    # 差异渲染
    # ------------------------------------------------------------------

    def _print_edit_diff(self, path: str, old_str: str, new_str: str) -> None:
        """为 Edit 权限确认渲染差异：old_str 删除行标红，new_str 新增行标绿，path 作为标题。"""
        old_lines = old_str.splitlines(keepends=True)
        new_lines = new_str.splitlines(keepends=True)

        diff_lines = list(difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        ))

        diff_text = Text()
        for line in diff_lines:
            if line.startswith("---") or line.startswith("+++"):
                diff_text.append(line + "\n", style="dim")
            elif line.startswith("@@"):
                diff_text.append(line + "\n", style="cyan")
            elif line.startswith("+"):
                diff_text.append(line + "\n", style="bold green")
            elif line.startswith("-"):
                diff_text.append(line + "\n", style="bold red")
            else:
                diff_text.append(line + "\n", style="dim")

        if not diff_lines:
            diff_text.append("(no changes)", style="muted")

        self.console.print(Panel(
            diff_text,
            title=f"[warning]✏️  Allow Edit?[/]  [dim]{path}[/]",
            border_style="warning",
            padding=(0, 1),
        ))

    def _print_write_diff(self, path: str, new_content: str) -> None:
        """为 Write 权限确认渲染差异。

        path 已存在时与原内容比较；新文件将 new_content 全部显示为新增行。
        """
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = self.settings.working_dir / file_path

        try:
            old_content = file_path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            old_content = ""
        except OSError:
            old_content = ""

        old_lines = old_content.splitlines(keepends=True)
        new_lines = new_content.splitlines(keepends=True)

        if old_content:
            diff_lines = list(difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                lineterm="",
            ))
        else:
            # 新文件：所有行均作为新增显示。
            diff_lines = [f"+{line.rstrip()}" for line in new_lines]

        diff_text = Text()
        shown = 0
        max_diff_lines = 40  # 限制展示长度，避免界面过长。
        for line in diff_lines:
            if shown >= max_diff_lines:
                diff_text.append(
                    f"… ({len(diff_lines) - shown} more lines)\n", style="muted"
                )
                break
            if line.startswith("---") or line.startswith("+++"):
                diff_text.append(line + "\n", style="dim")
            elif line.startswith("@@"):
                diff_text.append(line + "\n", style="cyan")
            elif line.startswith("+"):
                diff_text.append(line + "\n", style="bold green")
            elif line.startswith("-"):
                diff_text.append(line + "\n", style="bold red")
            else:
                diff_text.append(line + "\n", style="dim")
            shown += 1

        if not diff_lines:
            diff_text.append("(no changes)", style="muted")

        action = "New file" if not old_content else "Overwrite"
        self.console.print(Panel(
            diff_text,
            title=f"[warning]✏️  Allow Write? ({action})[/]  [dim]{path}[/]",
            border_style="warning",
            padding=(0, 1),
        ))

    # ------------------------------------------------------------------
    # 配置向导
    # ------------------------------------------------------------------

    async def _run_config_wizard(self) -> None:
        """进入 REPL 前显示配置表并询问是否修改。

        第一次提示按回车或 n 即跳过。修改项保存到全局 ~/.codetrail/codetrail.json，跨项目生效；项目专属设置仍可通过 /config set KEY VALUE 修改。
        """
        self._print_config_table()

        loop = asyncio.get_running_loop()
        try:
            answer = await loop.run_in_executor(
                None,
                lambda: self.session.prompt(
                    "\n  Configure settings before starting? [y/N] > "
                ),
            )
        except (EOFError, KeyboardInterrupt):
            return

        if answer.strip().lower() not in ("y", "yes"):
            return

        self.console.print(
            "\n[info]Configure settings — press Enter to keep the current value.[/]"
        )

        from codetrail.codetrail_config import (
            GLOBAL_CONFIG_PATH,
            CodeTrailConfig,
        )

        # 加载当前全局配置，不存在时从空配置开始。
        cfg = CodeTrailConfig.from_file(GLOBAL_CONFIG_PATH)

        fields: list[tuple[str, str, Any]] = [
            ("api_key",      "API key (ANTHROPIC_API_KEY)",         cfg.api_key),
            ("auth_token",   "Auth token (ANTHROPIC_AUTH_TOKEN)",   cfg.auth_token),
            ("base_url",     "Base URL (e.g. Qwen / Moonshot proxy)", cfg.base_url),
            ("model",        "Model name",                           cfg.model),
            ("max_tokens",   "Max output tokens for main and sub-agents", cfg.max_tokens),
            ("max_turns",    "Max agentic turns",                    cfg.max_turns),
            ("auto_approve", "Auto-approve all tools? (true/false)", cfg.auto_approve),
        ]

        changed = False
        for key, label, current in fields:
            current_str = str(current) if current is not None else ""
            prompt_str = (
                f"  [cfg.key]{label}[/]"
                f"  [[cfg.value]{current_str or '(not set)'}[/]] > "
            )
            try:
                raw = await loop.run_in_executor(
                    None,
                    lambda p=prompt_str: self.session.prompt(p),
                )
            except (EOFError, KeyboardInterrupt):
                break

            raw = raw.strip()
            if not raw:
                continue  # 保留当前值

            # 转换类型并应用。
            try:
                if key in ("max_tokens", "max_turns"):
                    setattr(cfg, key, int(raw))
                elif key == "auto_approve":
                    setattr(cfg, key, raw.lower() in ("true", "1", "yes", "y"))
                else:
                    setattr(cfg, key, raw)
                changed = True
                self.console.print(
                    f"  [success]✓[/]  [cfg.key]{key}[/] = [cfg.value]{raw!r}[/]"
                )
            except ValueError:
                self.console.print(
                    f"  [error]✗  Invalid value for {key}: {raw!r}[/]"
                )

        if changed:
            saved = cfg.save(GLOBAL_CONFIG_PATH)
            self.console.print(
                f"\n[success]✓  Config saved to {saved}[/]"
            )
            # 热更新：将修改后的全局配置应用到运行设置。
            cfg.apply_to(self.settings)
            await self.agent.client.reload()
        else:
            self.console.print("\n[muted]  No changes made.[/]")

        self.console.print(Rule(style="muted"))

    # ------------------------------------------------------------------
    # 权限与交互
    # ------------------------------------------------------------------

    async def _confirm_memory(self, old: Memory | None, new: Memory | None) -> bool:
        """记忆会跨会话使用，每次只接受明确的 y/yes，不复用工具自动批准。"""
        action = "Delete" if new is None else ("Update" if old else "Add")
        self.console.print(
            f"\n{action} project memory in {self.memory_store.workspace}?",
            style="warning", markup=False,
        )
        if old:
            self.console.print("Before: " + describe(old), markup=False, highlight=False)
        if new:
            self.console.print("After:  " + describe(new), markup=False, highlight=False)
            self.console.print(
                "This note can be sent to the model in future sessions. Do not save secrets.",
                style="muted",
            )
        try:
            answer = await asyncio.to_thread(self.session.prompt, "  Confirm [y/N] > ")
            return answer.strip().lower() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            return False

    async def _ask_permission(
        self, tool_name: str, summary: str, input_data: dict[str, Any]
    ) -> bool:
        """显示即将执行的操作，等待用户选择，返回是否允许执行。

        根据 tool_name 和 input_data 展示文件差异或子任务内容，其他工具显示 summary。
        同步输入函数在线程池中等待键盘；当前协程在 await 处暂停，不阻塞事件循环。
        输入返回后继续判断：y/yes/回车返回 True，a/always 还会开启后续自动批准，
        其他输入、EOF 或键盘中断返回 False。本函数只确认权限，不执行工具。
        """
        self._end_stream_section()
        if tool_name == "Task":
            # 为创建子 Agent 显示专门的权限面板。
            agent_type  = input_data.get("agent_type", "general-purpose")
            agent_name  = input_data.get("name", agent_type)
            prompt_text = input_data.get("prompt", input_data.get("description", ""))
            description = input_data.get("description", "")

            content_parts: list[str] = []
            if description:
                content_parts.append(f"[bold]{description}[/]")
            if prompt_text:
                preview = prompt_text[:300]
                if len(prompt_text) > 300:
                    preview += " …"
                content_parts.append(f"[dim]{preview}[/]")

            self.console.print(Panel(
                "\n".join(content_parts) if content_parts else "(no description)",
                title=(
                    f"[warning]🤖 Allow Task?[/]  "
                    f"[agent.label]{agent_name}[/] "
                    f"[agent.type]({agent_type})[/]"
                ),
                border_style="warning",
                padding=(0, 1),
            ))

        elif tool_name == "RunExtraTests":
            self.console.print(Panel(
                Text(str(input_data.get("code", ""))),
                title="允许在本机执行以下临时 pytest 测试吗？",
                border_style="warning",
            ))
        elif tool_name == "Edit":
            self._print_edit_diff(
                path=input_data.get("path", ""),
                old_str=input_data.get("old_str", ""),
                new_str=input_data.get("new_str", ""),
            )

        elif tool_name == "Write":
            self._print_write_diff(
                path=input_data.get("path", ""),
                new_content=input_data.get("content", ""),
            )

        else:
            self.console.print(
                f"\n[warning]🔒 Allow [bold]{tool_name}[/]?[/]  "
                f"[dim]{summary}[/]"
            )

        loop = asyncio.get_running_loop()
        try:
            answer = await loop.run_in_executor(
                None,
                lambda: self.session.prompt(
                    HTML(
                        "  <ansigreen><b>(y) Allow</b></ansigreen>"
                        " / <ansired><b>(n) Deny</b></ansired>"
                        " / <ansibrightgreen>(a) Always</ansibrightgreen>"
                        " &gt; "
                    )
                ),
            )
        except (EOFError, KeyboardInterrupt):
            self.console.print("  [perm.deny]✗  Deny[/]")
            return False

        answer = answer.strip().lower()
        if answer in ("a", "always"):
            self.settings.auto_approve = True
            self.console.print(
                "  [perm.always]✓  Always — auto-approve enabled for this session.[/]"
            )
            return True
        if answer in ("y", "yes", ""):
            self.console.print("  [perm.allow]✓  Allow[/]")
            return True
        self.console.print("  [perm.deny]✗  Deny[/]")
        return False

    async def _ask_user_callback(self, question: str) -> str:
        """处理 AskUser：展示 question 并返回用户回答；EOF 或中断时返回空字符串。"""
        self.console.print(f"\n[info]❓  {question}[/]")
        loop = asyncio.get_running_loop()
        try:
            answer = await loop.run_in_executor(
                None,
                lambda: self.session.prompt("  ❯ "),
            )
            return answer.strip()
        except (EOFError, KeyboardInterrupt):
            return ""

    def _on_turn_complete(self, input_tokens: int, output_tokens: int) -> None:
        """每次任务结束后显示带累计 Token 信息的分隔线。

        从共享客户端读取会话统计，因此包含子 Agent 的用量；有缓存计数时一并显示。input_tokens/output_tokens 是主循环传入的累计值，展示时重新读取客户端以保持一致。
        """
        usage = self.agent.client.usage
        turns = self.agent.turn_count

        parts = [
            f"in {usage.input_tokens:,}",
            f"out {usage.output_tokens:,}",
        ]
        if usage.cache_read_tokens:
            parts.append(f"↑cache {usage.cache_read_tokens:,}")
        if self.agent.plan.active:
            plan = self.agent.plan
            parts.append(f"计划 {plan.completed}/{len(plan.todos)}")
        parts.append(f"turn {turns}")

        self._end_stream_section()
        self.console.print(
            Rule(f" {' │ '.join(parts)} ", style="muted", align="right")
        )

    # ------------------------------------------------------------------
    # 展示辅助函数
    # ------------------------------------------------------------------

    def _render_markdown(self, text: str) -> None:
        """使用 Rich 将 text 渲染为 Markdown；解析失败时回退为普通文本。"""
        try:
            self.console.print(Markdown(text))
        except Exception:
            self.console.print(text)

    def _print_welcome(self) -> None:
        """显示欢迎面板，包括项目名称、版本、服务商、模型、工作目录、配置文件来源和可用斜杠命令。"""
        from codetrail.codetrail_config import (
            GLOBAL_CONFIG_PATH,
            local_config_path,
        )

        # ---- 项目名称与版本 ----
        logo_text = Text("Code", style="bold bright_cyan")
        logo_text.append("Trail", style="bold bright_green")
        logo_text.append(f"  v{__version__}\n", style="dim")
        logo_text.append("Terminal agent for coding and local automation", style="muted")

        # ---- 会话信息区 ----
        provider = self.settings.provider_label
        model    = self.settings.model

        # 配置文件状态
        local_path = local_config_path(self.settings.working_dir)
        cfg_parts: list[str] = []
        if local_path.is_file():
            cfg_parts.append(f"[cfg.source]local: {local_path.name}[/]")
        if GLOBAL_CONFIG_PATH.is_file():
            cfg_parts.append("[cfg.source]global: ~/.codetrail/[/]")
        cfg_status = "  ".join(cfg_parts) if cfg_parts else "[cfg.missing]no config file[/]"

        info_lines = [
            f"[muted]Provider:[/]  [info]{provider}[/]"
            f"   [muted]│[/]   "
            f"[muted]Model:[/]  [info]{model}[/]",
            "",
            f"[muted]Working dir:[/]  [dim]{self.settings.working_dir}[/]",
            f"[muted]Config:[/]       {cfg_status}",
            "",
            "[muted]Commands:[/]  "
            "[bold]/help[/]  [bold]/clear[/]  [bold]/compact[/]  "
            "[bold]/usage[/]  [bold]/config[/]  [bold]/exit[/]",
        ]
        body = Text.from_markup("\n".join(info_lines))

        # ---- 组装完整面板 ----
        content = logo_text
        content.append("\n")
        content.append_text(body)

        self.console.print(Panel(
            content,
            border_style="bright_blue",
            padding=(0, 2),
            expand=False,
        ))

    def _check_api_key(self) -> None:
        """检查有效凭据，为空时显示醒目的缺少 API 密钥提示。

        注意 REPL 构造阶段创建的 APIClient 也会校验凭据，可能在到达此提示前就抛出异常。
        """
        if not self.settings.effective_api_key:
            self.console.print(Panel(
                "[error]No API key found![/]\n\n"
                "Set your key using any of these methods:\n\n"
                "  1. [bold]REPL command:[/]  [bold cyan]/config set api_key sk-ant-…[/]\n"
                "  2. [bold]CLI flag:    [/]  "
                "[bold cyan]codetrail --config-set api_key sk-ant-…[/]\n"
                "  3. [bold]Environment:[/]   [bold cyan]export ANTHROPIC_API_KEY=sk-ant-…[/]\n"
                "  4. [bold].env file:  [/]   "
                "add [bold cyan]ANTHROPIC_API_KEY=sk-ant-…[/] to [dim]./.env[/]\n\n"
                "For providers like DashScope or Moonshot, also set [bold]base_url[/] and "
                "use [bold]auth_token[/] instead of [bold]api_key[/].\n"
                "Run [bold cyan]/config[/] to see the current configuration.",
                title="[error]⚠  Configuration Error[/]",
                border_style="red",
                padding=(0, 1),
            ))


# ============================================================================
# 非交互单次输入入口
# ============================================================================

async def run_single_prompt(settings: Settings, prompt: str) -> str:
    """非交互模式下执行一次 prompt，返回最终回答。

    作为 -p/--prompt 的后端，接收 settings，自动批准全部工具，将文本实时写到 stdout，并显示简短工具状态。
    """
    console = Console(theme=THEME)
    command = prompt.strip().split(maxsplit=1)
    if prompt.lower().split() in (["/verify"], ["/verify", "--extra"]):
        console.print("用法 /verify [--extra] <任务>", style="info", markup=False)
        return ""
    trace_store = TraceStore(Path.home() / ".codetrail" / "traces.db", settings.working_dir)
    if command and command[0].lower() == "/trace":
        _show_trace(console, trace_store, command[1] if len(command) > 1 else "")
        return ""
    if command and command[0].lower() == "/plan":
        console.print("单次任务不加载会话。请在交互模式中使用 /plan。", style="info")
        return ""
    memory_store = MemoryStore(Path.home() / ".codetrail" / "sessions.db", settings.working_dir)
    if command and command[0].lower() == "/memory":
        await handle_memory_command(prompt, memory_store, console)
        return ""
    if command and command[0].lower() == "/skills":
        # 单次查看只需本地文件，跳过模型客户端、会话和 MCP 的初始化。
        if len(command) > 1 and command[1].lower() != "reload":
            raise SkillError("Usage: /skills [reload]")
        skills = SkillCatalog(settings.working_dir)
        skills.reload()
        _show_skills(console, skills)
        return ""
    registry = create_tool_registry()

    # 单次输入或 CI 模式下全部工具自动批准。
    settings.auto_approve = True

    def on_text(text: str) -> None:
        """将流式文本片段直接写入 stdout。"""
        sys.stdout.write(text)
        sys.stdout.flush()

    def on_tool_start(name: str, data: dict[str, Any]) -> None:
        """打印单行工具开始状态。"""
        icon    = _tool_icon(name)
        style   = _tool_style(name)
        summary = _format_tool_summary(name, data)
        console.print(f"[{style}]{icon} {name}[/]  [dim]{summary}[/]")

    def on_tool_end(name: str, result: ToolResult) -> None:
        """打印单行工具完成状态。"""
        if name in ("SaveMemory", "SearchMemory"):
            _show_memory_result(console, name, result)
        elif name == "LoadSkill":
            _show_skill_result(console, result)
        elif name == "TodoWrite" and not result.is_error:
            _show_plan(console, agent.plan)
        elif result.is_error:
            console.print(f"  [tool.err]✗  {result.output[:120]}[/]")
        else:
            preview = result.output[:80].replace("\n", " ")
            console.print(f"  [tool.ok]✓[/]  [dim]{preview}[/]")

    async def on_sub_agent_progress(
        turn: int, max_turns: int, name: str
    ) -> None:
        """打印子 Agent 的轮数进度。"""
        console.print(f"  [agent.turn]↳ [{name}] turn {turn}/{max_turns}[/]")

    callbacks = AgentCallbacks(
        on_text=on_text,
        on_tool_start=on_tool_start,
        on_tool_end=on_tool_end,
        on_compaction=lambda message: console.print(
            f"\n{message}", style="info", markup=False,
        ),
        on_sub_agent_progress=on_sub_agent_progress,
        on_memory_warning=lambda text: console.print(text, style="warning", markup=False),
        on_verification=lambda text: console.print(text, style="warning", markup=False),
    )

    agent = Agent(settings, registry, callbacks, memory_store=memory_store)
    agent.reload_skills()
    for warning in agent.skills.warnings:
        console.print(warning, style="warning", markup=False)
    memory_query = prompt
    if command and command[0].lower() == "/skill":
        prompt = _expand_skill_command(prompt.strip(), agent.skills)
    async with _agent_connections(agent) as manager:
        if manager.connections:
            console.print("\n".join(manager.status_lines()), markup=False)
        with trace_store.capture("prompt", settings.model):
            result = await agent.run(prompt, memory_query=memory_query)
    print()  # 流式输出后的末尾换行
    return result
