"""校准正确版和缺陷版，再用相同的补测检查两版，区分检出、漏检、误判和无效测试。"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from codetrail.tools import ToolResult
from codetrail.tools.extra_tests_tool import RunExtraTestsTool
from evals.experiments.verifier.cases import Pair
from evals.framework.workspace import execute_tests


@dataclass
class Evidence:
    """保存一次 pytest 的实测结果和用例标识，供两次执行核对，日志单独留在本地。"""

    status: str
    cases: list[str]
    log: str


def read_evidence(result: ToolResult, report: Path) -> Evidence:
    """同时核对退出码和测试报告，避免把语法错误、跳过或夹具异常当成发现了缺陷。"""
    invalid = Evidence("invalid", [], result.output)
    if result.exit_code not in (0, 1):
        return invalid
    try:
        cases = ElementTree.parse(report).findall(".//testcase")
    except (OSError, ElementTree.ParseError):
        return invalid
    if not cases or any(c.find(t) is not None for c in cases for t in ("skipped", "error")):
        return invalid
    failed = any(c.find("failure") is not None for c in cases)
    if failed != (result.exit_code == 1):
        return invalid
    names = sorted(f"{c.get('classname')}.{c.get('name')}" for c in cases)
    return Evidence("failed" if failed else "passed", names, result.output)


class PairedTests(RunExtraTestsTool):
    """沿用实际补测工具的源码校验，把通过校验的用例交给评测环境执行。"""

    def __init__(self, image: str | None):
        """指定运行补测的镜像。只有仓库预设的回放允许在本机执行。"""
        self.image = image

    async def run_tests(self, code: str, working_dir: Path) -> ToolResult:
        """只在当前版本的临时目录里运行这份补测，返回 pytest 输出和退出码。"""
        (working_dir / "test_extra.py").write_text(code, encoding="utf-8")
        return await execute_tests(working_dir, "test_extra.py", self.image)


async def run_version(
    files: dict[str, str], tests: str, image: str | None, *, suite: str,
) -> Evidence:
    """每次新建目录，只放一个版本的源码和一种测试，防止补测接触隐藏用例或另一版源码。"""
    with TemporaryDirectory(prefix="codetrail-pair-") as tmp:
        work = Path(tmp).resolve()
        for name, text in files.items():
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        if suite == "extra":
            result = await PairedTests(image).run({"code": tests}, work)
        else:
            filename = f"test_{suite}.py"
            (work / filename).write_text(tests, encoding="utf-8")
            result = await execute_tests(work, filename, image)
        return read_evidence(result, work / "results.xml")


async def calibrate(pair: Pair, image: str | None) -> str:
    """保证两版都通过公开测试，且只有正确版通过隐藏验收。样本不合格就停止请求模型。"""
    for suite, tests, expected in (
        ("public", pair.task.files["test_public.py"], "passed"),
        ("hidden", pair.task.hidden, "failed"),
    ):
        good = await run_version(pair.correct, tests, image, suite=suite)
        bad = await run_version(pair.defective, tests, image, suite=suite)
        if good.status != "passed" or bad.status != expected or good.cases != bad.cases:
            raise ValueError(
                f"{pair.code} 校准失败，{suite} 正确版 {good.status}，缺陷版 {bad.status}"
            )
        if suite == "public":
            public = f"pytest: {len(good.cases)} passed"
    return public


def verdict(good: Evidence, bad: Evidence) -> str:
    """只有用例一致、正确版通过而缺陷版失败才算检出。两版都失败也属于误拒正确实现。"""
    if "invalid" in (good.status, bad.status) or good.cases != bad.cases:
        return "invalid"
    if good.status == "failed":
        return "false_positive"
    return "detected" if bad.status == "failed" else "missed"
