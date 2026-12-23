"""判断这次任务是否需要通过 pytest 才能交付，并跟踪每次测试的实际结果。

Agent 收到用户输入时调用 start()。每个工具执行后，observe() 更新测试结果。
下次请求模型前，context() 告诉模型还要做什么。任务结束时若仍未通过，
report() 生成一段给用户的说明。
"""

from __future__ import annotations

import re
from pathlib import Path

from codetrail.session.tracing import annotate, span
from codetrail.tools.base import ToolResult
from codetrail.utils import detect_project_type

MAX_FAILURES = 3  # 同一次用户输入内累计允许的失败次数，包含首次测试失败。

# 退出码只能说明测试运行到了哪一步，不能直接判定哪一行实现有错。
FAILURE_GUIDANCE = {
    "public_failure": "Inspect the failing public test and traceback against the requirements.",
    "extra_failure": "Check the failing assertion, fixture and expected result against the spec.",
    "interrupted": "Check for collection errors, import errors or interruption before retrying.",
    "internal_error": "Inspect the pytest internal error and test environment.",
    "usage_error": "Check the pytest command, options and paths.",
    "no_tests": "Check test discovery, file names and selected paths. No tests ran.",
    "no_result": "Check tool input, timeout, environment or missing test evidence.",
    "execution_error": "Inspect process output and environment before changing the implementation.",
}


def failure_kind(exit_code: int | None, *, extra: bool) -> str:
    """按测试来源和退出码给失败分类，供反馈提示与执行轨迹共用。"""
    if exit_code == 1:
        return "extra_failure" if extra else "public_failure"
    return {
        2: "interrupted", 3: "internal_error", 4: "usage_error", 5: "no_tests", None: "no_result",
    }.get(exit_code, "execution_error")


def extra_failure_detail(output: str) -> str:
    """摘出 pytest 的首个失败用例和断言差异，方便用户核对模型报告的争议。"""
    lines = output.splitlines()
    case = next((line for line in lines if line.startswith("FAILED ")), "")
    # pytest 最后几行通常只有汇总，实际值与预期值的差异在前面的 E 行里。
    errors = [line for line in lines if line.startswith("E ") and line[1:].strip()]
    if errors:
        return "\n".join(filter(None, [case[:160], *errors[:3]]))[:600]
    return "\n".join(lines[-3:])[-500:]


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

    def start(
        self, query: str, required: bool = False, *, extra: bool = False, allow_extra: bool = False,
    ) -> None:
        """开始处理一条新输入，清空上次的测试结果、失败次数和提醒记录。

        required 要求已有测试通过。allow_extra 允许模型自主补测，extra 还要求必须补测。
        同一条输入可能需要多次请求模型，期间只在开始时重置一次。
        """
        self.required = required
        self.extra_required = required and extra
        self.extra_available = allow_extra or self.extra_required
        self.reviewed = False
        self.failed_code = ""
        self.saved_detail = ""
        self.changed_since_failure = False
        self.conflict = ""
        self.review_truncated = False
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
    def ready_for_extra(self) -> bool:
        """确认当前版本通过了已有测试，允许继续运行补充用例。"""
        return self.extra_available and self.status in {
            "extra_pending", "extra_failed", "extra_blocked", "passed",
        }

    @property
    def retry_extra(self) -> bool:
        """仅在文件内容有变且原范围的已有测试通过后，自动复测保存的失败用例。"""
        return self.status == "extra_pending" and self.changed_since_failure

    @property
    def review_due(self) -> bool:
        """当前版本首次通过已有测试时交给独立验证器。锁定的失败用例只走原样复测。"""
        return (
            self.extra_available and not self.reviewed and not self.failed_code
            and self.status in {"passed", "extra_pending"}
        )

    def record_decision(self, decision: str, reason: str = "") -> None:
        """记下当前版本的补测选择，后续请求不再重复提示。实际执行结果由工具单独记录。"""
        with span("extra_decision", decision=decision, reason=reason):
            self.reviewed = True

    @property
    def pending(self) -> bool:
        """判断是否还需要通过验证才能完成计划或给出最终答复。

        尚未运行、测试失败、范围不符、通过后又改了代码等情况都返回 True。
        """
        return self.required and self.status != "passed"

    @property
    def stop_reason(self) -> str:
        """给主循环和轨迹返回停止原因，空字符串表示还能继续纠错。"""
        if not self.required:
            return ""
        if self.status in {"denied", "test_conflict", "review_failed"}:
            return self.status
        return "verification_limit" if self.failures >= MAX_FAILURES else ""

    def context(self) -> str:
        """将验收条件和失败后的修复要求交给主模型，补测设计由独立请求负责。

        区分测试未能执行和用例未通过。模型自己编写的断言也可能出错，先回到需求核对。
        """
        if not self.required:
            return ""
        if self.status == "passed":
            # 通过后撤下要求执行 pytest 的提示，避免模型重复跑测试或忽略用户的交付格式。
            return (
                "\n\n## Required pytest verification\n"
                "Status: passed. The current version passed the required tests. "
                "Verify any further edits again. Check the remaining user requirements. "
                "When finished, follow the requested final reply format exactly, without "
                "adding a test summary to a fixed response. Report blockers honestly."
            )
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
        if self.failed_code:
            prompt += (
                " The failed extra case is saved. Independently derive the expected behavior "
                "from the user's requirements and relevant project docs, not the current output. "
                "If an assertion contradicts a rule, use ReportTestConflict with that rule "
                "and the mismatch. This stops without claiming success. Do not change correct "
                "code to satisfy a wrong test. If the implementation is wrong, use Edit or Write "
                "to fix it, then run the original pytest suite. Only after a content change and "
                "a passing suite will the saved case rerun automatically. Do not replace it."
            )
        if self.status in {"failed", "extra_failed"}:
            kind = failure_kind(self.exit_code, extra=self.status == "extra_failed")
            prompt += f" Diagnose {kind} from tool output. {FAILURE_GUIDANCE[kind]}"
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
        extra = name == "RunExtraTests" and self.ready_for_extra
        command = data.get("command") if name == "Bash" else None
        targets = pytest_targets(command) if isinstance(command, str) else None
        if not extra and targets is None:
            # 让旧结果失效和证明发生了修复是两件事。普通命令可能改文件，也可能只是在查看日志。
            # 成功写回相同内容无需重复请求验证器。失败的写入仍可能留下部分改动。
            if name in {"Write", "Edit"} and not result.is_error and result.changed is False:
                return
            if (
                self.failed_code and name in {"Write", "Edit"}
                and result.changed and not result.is_error
            ):
                self.changed_since_failure = True
            if (self.status == "passed" or self.ready_for_extra) and (
                name in {"Write", "Edit", "Bash", "Task"} or name.startswith("mcp_")
            ):
                self.status = "stale"
                self.reviewed = False
                annotate(verification="stale")
            return

        self.attempts += 1
        self.command = "RunExtraTests" if extra else command
        self.exit_code = result.exit_code
        if not extra and self.targets is None:
            self.targets = targets
        label = "补充测试" if extra else "pytest 验证"
        # 命令超时或启动失败时拿不到退出码，也不能认定测试通过。
        if result.is_error or self.exit_code != 0:
            self.status = "extra_failed" if extra else "failed"
            kind = failure_kind(self.exit_code, extra=extra)
            annotate(failure_kind=kind)
            self.failures += 1
            # 达到上限时不再请求模型。留几行报错供程序直接说明失败原因。
            lines = result.output.splitlines()
            if lines and lines[-1].startswith("Exit code:"):
                lines.pop()
            self.failure_detail = "\n".join(lines[-3:])[-500:]
            # 补测出现失败用例后锁定原文与报错。单纯的收集或语法错误不锁定新用例。
            if kind == "extra_failure":
                self.failed_code = data["code"]
                self.saved_detail = extra_failure_detail(result.output)
                self.changed_since_failure = False
                self.required = True
            summary = f"{label}未通过（第 {self.failures} 次失败）"
        elif not extra and self.required and targets != self.targets:
            # 命令本身执行成功，但跑的用例范围改变了。保留原范围，也不增加失败次数。
            self.status = "partial"
            summary = "本次 pytest 命令成功，但测试范围与验收要求不同。"
        elif not extra and self.failed_code:
            if self.changed_since_failure:
                self.status = "extra_pending"
                summary = "已有测试通过，接下来自动复测上次失败的补充用例。"
            else:
                self.status = "extra_blocked"
                summary = "已有测试通过，未检测到文件变化，保留补测失败结果。请核对需求与断言。"
        elif not extra and self.extra_required and self.status != "passed":
            # 对同一版代码重复执行已有测试，不要求模型重复生成已通过的补充用例。
            self.status = "extra_pending"
            summary = "已有测试通过，等待独立验证器补测。"
        else:
            self.status = "passed"
            if extra:
                # 自动复测通过后也无需再次请求模型决定是否补测。
                self.reviewed = True
            self.failed_code = ""
            self.saved_detail = ""
            self.changed_since_failure = False
            summary = f"{label}通过"
        annotate(verification=self.status, attempt=self.attempts, failures=self.failures,
                 exit_code=self.exit_code)
        result.output = f"{summary}\n{result.output}"

    def report(self) -> str:
        """任务结束时若仍未通过验证，生成主 Agent 直接返回给用户的说明。

        报告补测争议时保留模型给出的需求依据和断言差异。执行失败时附上最近的报错。
        """
        if self.status == "denied":
            return "操作未获批准，已停止本轮验证，未确认测试通过。"
        if self.status == "review_failed":
            if self.review_truncated:
                return "已有测试通过，但独立验证器精简重试后仍达到输出上限，尚未通过补充测试。"
            return "已有测试通过，但独立验证器未能完成强制补测，尚未通过补充测试。"
        if self.status == "test_conflict":
            return (
                f"模型报告补测断言与需求可能冲突，已停止，未完成验证。\n{self.conflict}\n"
                f"原补测失败记录\n{self.saved_detail}"
            ).rstrip()
        if self.status == "extra_blocked":
            return (
                "已有测试通过，但未检测到文件内容变化，未重复执行失败的补测。"
                f"请核对需求与断言，验证尚未通过。\n{self.saved_detail}"
            ).rstrip()
        if self.status == "missing":
            return "未获得可核实的 pytest 执行结果，无法确认测试通过。"
        if self.status == "stale":
            return "执行了可能修改项目的操作，需要重新运行测试。"
        if self.status == "partial":
            return "最近一次 pytest 命令成功，但测试范围不符，未完成验证。"
        if self.status == "extra_pending":
            return "已有测试通过，但尚未通过补充测试，未完成验证。"
        label = "补充测试" if self.status == "extra_failed" else "pytest 验证"
        reason = f"退出码 {self.exit_code}" if self.exit_code is not None else "未正常结束"
        limit = "已达到失败次数上限。" if self.stop_reason == "verification_limit" else ""
        return (
            f"{label}未通过（{reason}）。{limit}\n"
            f"最近一次命令为 {self.command}\n{self.failure_detail}"
        ).rstrip()

    @property
    def stopped(self) -> bool:
        """判断本批剩余工具是否应当跳过，具体原因由 stop_reason 提供。"""
        return bool(self.stop_reason)
