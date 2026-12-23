"""让模型用临时 pytest 用例检查需求，或说明本次为何可以跳过补测。"""

import ast
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, ClassVar
from xml.etree import ElementTree

from codetrail.session.tracing import annotate
from codetrail.tools.base import BaseTool, ToolResult
from codetrail.tools.bash_tool import BashTool

if TYPE_CHECKING:
    from codetrail.core.verification import Verification


# 原因采用固定选项，轨迹和报告不需要保存模型原文、用例或用户需求。
RUN_REASONS = {
    "uncovered_requirement": "需求未覆盖",
    "edge_case": "边界情况",
    "negative_case": "反例验证",
    "state_transition": "状态转换",
    "regression": "回归风险",
}
SKIP_REASONS = {
    "covered": "已有断言足够",
    "user_scope": "用户限制了测试范围",
    "unclear_expected": "预期行为不明确",
}


def decision_label(event: dict) -> str:
    """把轨迹中的补测选择和原因翻译为终端与评测报告共用的说明。"""
    if event["decision"] == "run":
        return "请求补测 · " + RUN_REASONS.get(event["reason"], "未说明原因")
    if event["decision"] == "skip":
        return "明确跳过 · " + SKIP_REASONS[event["reason"]]
    if event.get("reason") == "invalid_review":
        return "验证器未给出有效决策"
    return "直接结束 · 未说明"


class SkipExtraTestsTool(BaseTool):
    """记录模型跳过可选补测的原因，不执行命令，也不改变已有测试的结论。"""

    name = "SkipExtraTests"
    description = (
        "After pytest passes, report why extra testing is unnecessary or inappropriate. "
        "This records a choice only. It cannot waive a required or failed test."
    )
    input_schema: ClassVar[dict] = {
        "type": "object",
        "properties": {"reason": {"type": "string", "enum": list(SKIP_REASONS)}},
        "required": ["reason"],
        "additionalProperties": False,
    }

    def __init__(self, verification: "Verification") -> None:
        """绑定本轮验证记录，确保只在当前版本通过已有测试后接受跳过原因。"""
        self.verification = verification

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        """校验跳过理由并记入轨迹，不接受强制补测、旧版本或重复的决定。"""
        if self.verification.extra_required or not self.verification.review_due:
            return ToolResult("No optional coverage review is pending.", is_error=True)
        reason = input_data.get("reason")
        if set(input_data) != {"reason"} or reason not in tuple(SKIP_REASONS):
            return ToolResult("Choose a listed skip reason.", is_error=True)
        self.verification.record_decision("skip", reason)
        return ToolResult("Skip recorded. No extra tests were run.")


class ReportTestConflictTool(BaseTool):
    """把模型发现的补测争议交给用户核对，保留失败用例并停止本轮验证。"""

    name = "ReportTestConflict"
    description = (
        "Only after an extra case fails, report a contradiction between its assertion and "
        "a specific requirement. This ends the turn as unverified. It cannot waive a test."
    )
    input_schema: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "rule": {"type": "string", "description": "Requirement and its source."},
            "mismatch": {"type": "string", "description": "How the assertion violates the rule."},
        },
        "required": ["rule", "mismatch"],
        "additionalProperties": False,
    }

    def __init__(self, verification: "Verification") -> None:
        """绑定当前任务的验证记录，防止用上一轮的争议中断本轮任务。"""
        self.verification = verification

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        """检查说明是否完整，把争议写入最终答复，轨迹只记录停止原因。"""
        check = self.verification
        if not check.failed_code:
            return ToolResult("No failed extra case to review.", is_error=True)
        rule, mismatch = input_data.get("rule"), input_data.get("mismatch")
        if not all(isinstance(field, str) and field.strip() for field in (rule, mismatch)):
            return ToolResult("Provide both the rule and the mismatch.", is_error=True)
        check.conflict = f"需求依据：{rule.strip()}\n断言冲突：{mismatch.strip()}"
        check.status = "test_conflict"
        annotate(verification=check.status)
        return ToolResult("Conflict reported. Verification remains incomplete.")


def check_pytest_report(result: ToolResult, report: Path) -> ToolResult:
    """核实 pytest 确实执行了用例，避免把缺失报告或跳过的测试当作通过。"""
    if result.exit_code != 0 or result.is_error:
        return result
    try:
        cases = ElementTree.parse(report).findall(".//testcase")
    except (OSError, ElementTree.ParseError):
        cases = []
    if not cases or any(
        case.find(tag) is not None for case in cases for tag in ("skipped", "failure", "error")
    ):
        return ToolResult("Missing test results, failed or skipped cases", is_error=True)
    return result


class RunExtraTestsTool(BaseTool):
    """收取模型编写的补充用例，执行一次 pytest 并返回真实退出码和断言结果。"""

    name = "RunExtraTests"
    requires_explicit_approval = True
    description = (
        "Propose a focused temporary pytest test for uncovered Python requirements. "
        "Import project code and assert behavior derived from the task. Include a reason. "
        "Do not write files or use the network in a test."
    )
    input_schema: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python source with a test_* function and assertions.",
            },
            "reason": {"type": "string", "enum": list(RUN_REASONS)},
        },
        "required": ["code"],
        "additionalProperties": False,
    }

    @staticmethod
    def valid_input(input_data: dict) -> bool:
        """在展示审批或执行补测前，确认源码非空、参数合法且原因属于预设类别。"""
        code = input_data.get("code")
        return (
            isinstance(code, str) and bool(code.strip()) and set(input_data) <= {"code", "reason"}
            and ("reason" not in input_data or input_data["reason"] in tuple(RUN_REASONS))
        )

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        """检查输入中有可执行的测试函数和断言，再交给当前环境的测试执行器。"""
        if not self.valid_input(input_data):
            return ToolResult("Provide pytest source and a valid optional reason.", is_error=True)
        code = input_data["code"]
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return ToolResult(f"Invalid test syntax at line {exc.lineno}: {exc.msg}", is_error=True)
        if not any(
            isinstance(node, ast.Assert) and not isinstance(node.test, ast.Constant)
            for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_")
            for node in ast.walk(fn)
        ):
            return ToolResult("Define a test_* function with a meaningful assert.", is_error=True)
        return await self.run_tests(code, working_dir)

    async def run_tests(self, code: str, working_dir: Path) -> ToolResult:
        """从项目目录启动 Python，仅运行临时用例。退出时删除测试文件和 XML 报告。"""
        with TemporaryDirectory(prefix="codetrail-extra-") as folder:
            source = Path(folder) / "test_extra.py"
            report = Path(folder) / "results.xml"
            source.write_text(code, encoding="utf-8")
            command = [
                shutil.which("python") or sys.executable, "-B", "-X", "utf8", "-m", "pytest",
                "-q", str(source), "--tb=short", "-p", "no:cacheprovider", f"--junitxml={report}",
            ]
            result = await BashTool.run_process(command, working_dir, timeout=30)
            return check_pytest_report(result, report)
