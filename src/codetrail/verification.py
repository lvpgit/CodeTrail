"""判断这次任务是否需要通过 pytest 才能交付，并跟踪每次测试的实际结果。

Agent 收到用户输入时调用 start()。每个工具执行后，observe() 更新测试结果。
下次请求模型前，context() 告诉模型还要做什么。任务结束时若仍未通过，
report() 生成一段给用户的说明。
"""

from __future__ import annotations

import re
from pathlib import Path

from codetrail.tools.base import ToolResult
from codetrail.tracing import annotate
from codetrail.utils import detect_project_type

MAX_FAILURES = 3  # 同一次用户输入内累计允许的失败次数，包含首次测试失败。


def requires_pytest(query: str, cwd: Path) -> bool:
    """判断用户是否要求本次任务必须通过 pytest 才能算完成。

    /verify 直接开启检查。普通输入先看用户是否要求测试通过或用测试验证修改，
    再看输入是否提到 Python、pytest，或工作目录中是否有 Python 项目标志。
    返回 False 时模型仍可运行测试，例如用户只想查看失败报告。
    """
    text = query.strip().lower()
    if re.match(r"/verify(?:\s|$)", text):
        return True
    if re.search(
        r"[?？]|如何|怎么|不要|不用|无需|别跑|只解释|只分析|how to|do not|don't|without running",
        text,
    ):
        return False
    goal = re.search(
        r"(?:确保|保证|直到|让|使)(?:现有|已有|所有|全部|相关|的|单元|回归|\s)*"
        r"(?:测试|pytest)(?:全部|都|能|可以|\s)*通过"
        r"|(?:修复|修改|实现).{0,60}(?:运行|执行)(?:现有|已有|相关|单元|回归)*测试验证"
        r"|\b(?:ensure|make sure|until) (?:the |all |existing |unit )*"
        r"(?:tests|pytest) pass(?:es)?\b",
        text,
    )
    if not goal:
        return False
    return "pytest" in text or "python" in text or "Python" in detect_project_type(cwd)


def pytest_targets(command: str) -> tuple[str, ...] | None:
    """从 Bash 命令里提取 pytest 要跑的测试路径，供复测时比较范围。

    pytest -q 返回 ()，表示让 pytest 默认收集用例。
    pytest tests/test_add.py -q 返回 ("tests/test_add.py",)。
    复合命令或不支持的参数返回 None，程序不会把它们的退出码当作测试结果。
    """
    match = re.fullmatch(
        r"(?:\.[\\/])?(?:\.?venv[\\/](?:Scripts|bin)[\\/])?"
        r"(?:pytest(?:\.exe)?|(?:python(?:3(?:\.\d+)?)?|py)(?:\.exe)?[ \t]+-m[ \t]+pytest)"
        r"(?P<args>(?:[ \t]+[^\r\n]+)?)",
        command.strip(),
    )
    if not match:
        return None
    targets = []
    for arg in match["args"].split():
        # 忽略 -q 等选项，避免仅因输出格式变化就判定两次测试的范围不同。
        if re.fullmatch(r"-[qvsx]+|--(?:quiet|verbose|disable-warnings|tb=\w+)", arg):
            continue
        if not re.fullmatch(r"[\w.][\w./\\:-]*", arg):
            return None
        targets.append(arg)
    return tuple(targets)


class Verification:
    """记录本次任务需要跑哪些测试、最近的结果以及累计失败次数。

    主 Agent 用它决定能否接受最终回答，TodoWrite 用它判断能否把整份计划标为完成。
    """

    def __init__(self) -> None:
        """创建一份空记录，等待主 Agent 收到第一条用户输入。"""
        self.start("")

    def start(self, query: str, required: bool = False) -> None:
        """开始处理一条新输入，清空上次的测试结果、失败次数和提醒记录。

        required 决定是否强制验证。query 用来判断用户是否要求跑全部测试。
        同一条输入可能需要多次请求模型，期间只在开始时重置一次。
        """
        self.required = required
        self.status = "missing"
        self.attempts = 0
        self.failures = 0
        self.reminded = False
        self.command = ""
        self.exit_code: int | None = None
        self.failure_detail = ""
        # 要求全部测试时，指定单个文件跑通也不算完成。否则记住首次测试的路径供复测。
        full = re.search(
            r"(全部|所有|全量).{0,6}测试|测试全部|\ball (?:\w+ )*tests\b", query, re.I,
        )
        self.targets: tuple[str, ...] | None = () if full and required else None

    @property
    def pending(self) -> bool:
        """判断是否还需要通过验证才能完成计划或给出最终答复。

        尚未运行、测试失败、范围不符、通过后又改了代码等情况都返回 True。
        """
        return self.required and self.status != "passed"

    @property
    def stopped(self) -> bool:
        """判断是否必须停止后续工具调用。强制验证时，用户拒绝审批或失败次数达到上限就停止。"""
        return self.required and (self.status == "denied" or self.failures >= MAX_FAILURES)

    def context(self) -> str:
        """生成追加到下一次系统提示词的验证说明。普通任务返回空字符串。

        测试失败时提醒模型查看工具返回的报错，分析原因后再修复和复测。
        如果测试范围与要求不符，则提醒模型按原范围重跑。
        """
        if not self.required:
            return ""
        scope = "default discovery (no paths)" if self.targets == () else "the requested tests"
        prompt = (
            "\n\n## Required pytest verification\n"
            f"Status: {self.status}. Failed attempts: {self.failures}/{MAX_FAILURES}. "
            f"Use the main Bash tool to run {scope} after edits. Use standalone "
            "'python -m pytest -q' with optional paths only. Keep the same test selection. "
            "A /verify prefix requests this check. Do not finish the plan until passed. "
            "Respect user constraints and denials. "
            "When blocked, leave the step open. Never weaken tests to make them pass."
        )
        if self.status == "failed":
            prompt += (
                " Diagnose the actual failure from tool output. Correct its cause if allowed "
                "before retesting. Do not blindly retry."
            )
        elif self.status == "partial":
            prompt += " Scope mismatch. Retest the original selection, or omit paths for all tests."
        if self.reminded and self.pending:
            prompt += " Your previous answer lacked verification. Use tools before finishing."
        return prompt

    def observe(self, name: str, data: dict, result: ToolResult) -> None:
        """每个工具执行完后，根据工具名、调用参数和执行结果更新验证状态。

        识别到 pytest 命令时，检查退出码和测试范围，把结论加到 result.output 开头，
        让终端和模型都能看到。测试通过后又执行了可能改动文件的操作时，要求重新测试。
        """
        command = data.get("command") if name == "Bash" else None
        targets = pytest_targets(command) if isinstance(command, str) else None
        if targets is None:
            # 例如先跑通测试，再调用 Edit。旧结果只说明修改前的代码通过了测试。（测试通过后再次修改）
            if self.status == "passed" and (
                name in {"Write", "Edit", "Bash", "Task"} or name.startswith("mcp_")
            ):
                self.status = "stale"
                annotate(verification="stale")
            return

        self.attempts += 1
        self.command = command
        self.exit_code = result.exit_code
        if self.targets is None:
            self.targets = targets
        # 命令超时或启动失败时拿不到退出码，也不能认定测试通过。
        if result.is_error or self.exit_code != 0:
            self.status = "failed"
            self.failures += 1
            # 达到上限时不再请求模型。留几行报错供程序直接说明失败原因。
            lines = result.output.splitlines()
            if lines and lines[-1].startswith("Exit code:"):
                lines.pop()
            self.failure_detail = "\n".join(lines[-3:])[-500:]
            summary = f"pytest 验证未通过（第 {self.failures} 次失败）"
        elif self.required and targets != self.targets:
            # 命令本身执行成功，但跑的用例范围改变了。保留原范围，也不增加失败次数。
            self.status = "partial"
            summary = "本次 pytest 命令成功，但测试范围与验收要求不同。"
        else:
            self.status = "passed"
            summary = "pytest 验证通过"
        annotate(verification=self.status, attempt=self.attempts, failures=self.failures)
        result.output = f"{summary}\n{result.output}"

    def report(self) -> str:
        """任务结束时若仍未通过验证，生成主 Agent 直接返回给用户的说明。

        区分未执行、审批被拒、需要复测和范围不符。测试失败时附上最近的命令、
        退出码和末尾几行报错，方便用户继续排查。
        """
        if self.status == "denied":
            return "操作未获批准，已停止本轮验证，未确认测试通过。"
        if self.status == "missing":
            return "未获得可核实的 pytest 执行结果，无法确认测试通过。"
        if self.status == "stale":
            return "验证通过后又执行了可能修改项目的操作，需要重新运行测试。"
        if self.status == "partial":
            return "最近一次 pytest 命令成功，但测试范围不符，未完成验证。"
        reason = f"退出码 {self.exit_code}" if self.exit_code is not None else "未正常结束"
        limit = "已达到失败次数上限。" if self.stopped else ""
        return (
            f"pytest 验证未通过（{reason}）。{limit}\n"
            f"最近一次命令为 {self.command}\n{self.failure_detail}"
        ).rstrip()
