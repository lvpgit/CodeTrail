"""限制答题时可用的文件和测试命令，分开运行公开测试与隐藏测试。临时目录不具备沙箱隔离能力。"""

import asyncio
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

from codetrail.session.tracing import annotate
from codetrail.tools import (
    BaseTool,
    FileEditTool,
    FileReadTool,
    FileWriteTool,
    ListDirTool,
    ToolRegistry,
    ToolResult,
)
from codetrail.tools.extra_tests_tool import RunExtraTestsTool, check_pytest_report
from evals.framework.failures import FailureCase
from evals.framework.tasks import Task

PYTEST_TIMEOUT = 15


class TaskFileTool(BaseTool):
    """限制文件工具的访问范围，防止 Agent 越出答题目录或改写题目指定范围外的文件。"""

    name = description = ""
    input_schema: ClassVar[dict] = {}

    def __init__(self, tool: BaseTool, task: Task):
        """保留原工具的名称和参数格式，记录本题允许修改的文件，供每次写入前检查。"""
        self.tool = tool
        self.name, self.description = tool.name, tool.description
        self.input_schema = tool.input_schema
        self.editable = set(task.editable)
        self.required_reads = {e.read_file for e in task.history if e.read_file}

    @property
    def is_read_only(self) -> bool:
        """告诉主循环原工具是否只读，让读取操作仍能并发执行、写入操作按顺序执行。"""
        return self.tool.is_read_only

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        """执行题目允许的文件操作。路径越界或目标不可修改时，直接向 Agent 返回错误原因。"""
        path = (working_dir / input_data.get("path", ".")).resolve()
        if not path.is_relative_to(working_dir):
            return ToolResult("Outside task directory", is_error=True)
        if not self.is_read_only and path.relative_to(working_dir).as_posix() not in self.editable:
            return ToolResult("This file cannot be modified", is_error=True)
        result = await self.tool.run(input_data, working_dir)
        if self.name == "ListDir" and not result.is_error and path == working_dir:
            annotate(root_listing=True)
        if self.name == "Read" and not result.is_error and path == working_dir / "build.log":
            # 只保留是否按要求整份读取，不记录文件正文或模型的参数。
            annotate(full_log="start" not in input_data and "end" not in input_data)
        elif self.name == "Read" and not result.is_error and self.required_reads:
            # 只记录题面已指定的文件名，评分时可区分读取多份日志和重复读取同一份。
            name = path.relative_to(working_dir).as_posix()
            if name in self.required_reads and {"start", "end"}.isdisjoint(input_data):
                annotate(read_file=name)
        return result


async def execute_tests(root: Path, test_file: str, image: str | None) -> ToolResult:
    """在用户选定的环境里执行 pytest，容器出错时中止本次验收，避免在宿主机重试。"""
    args = [
        "-I", "-B", "-X", "utf8", "-m", "pytest", "-q", test_file,
        "--tb=short", "--junitxml=results.xml", "-p", "no:cacheprovider",
    ]
    payload = None
    if image:
        # 容器只收到本次待测文件，不挂载项目目录，也不向容器传递模型凭据。
        helper = Path(__file__).with_name("docker_pytest.py").read_text(encoding="utf-8")
        command = [
            "docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
            "--pids-limit=64", "--memory=256m", "--cpus=1", "--workdir=/tmp",
            "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=32m,mode=1777",
            "--env=PYTEST_DISABLE_PLUGIN_AUTOLOAD=1", "--entrypoint=python",
            image, "-I", "-B", "-X", "utf8", "-c", helper,
        ]
        files = {
            p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
            for p in root.rglob("*") if p.is_file()
        }
        payload = json.dumps({"files": files, "args": args, "timeout": PYTEST_TIMEOUT}).encode()
        env = None
    else:
        command = [sys.executable, *args]
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP", "LANG") if k in os.environ}
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

    proc = await asyncio.create_subprocess_exec(
        *command, cwd=root, env=env,
        stdin=asyncio.subprocess.PIPE if image else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE if image else asyncio.subprocess.STDOUT,
    )
    try:
        timeout = PYTEST_TIMEOUT + (15 if image else 0)
        raw, _ = await asyncio.wait_for(proc.communicate(payload), timeout)
    except TimeoutError:
        return ToolResult("Test timeout", is_error=True)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if image:
        if proc.returncode != 0:
            raise RuntimeError("Docker 无法执行测试，请检查镜像和 Docker 服务")
        result = json.loads(raw)
        # 独立验证器评测还要区分断言失败和 pytest 环境错误，需要保留失败报告。
        if result["code"] in (0, 1) and result["xml"]:
            (root / "results.xml").write_text(result["xml"], encoding="utf-8")
        return ToolResult(result["output"], result["code"] != 0, exit_code=result["code"])
    output = raw.decode("utf-8", errors="replace").replace(str(root), ".")[-64000:]
    return ToolResult(output, proc.returncode != 0, exit_code=proc.returncode)


async def run_pytest(
    task: Task, workspace: Path, *, hidden: bool, pytest_image: str | None = None,
    extra_code: str | None = None,
) -> ToolResult:
    """把当前提交和本次指定的一份用例复制到新目录，返回 pytest 的执行结果。

    公开测试的结果交给 Agent 排查错误，隐藏测试的结果只交给评分器。每次都把代码
    复制到新目录，并从题库重新取用例，避免答题目录中的改动影响验收标准。
    """
    with TemporaryDirectory(prefix="codetrail-check-") as temp:
        root = Path(temp)
        for name in task.editable:
            source = workspace / name
            if not source.is_file() or not source.resolve().is_relative_to(workspace):
                return ToolResult("Missing candidate file", is_error=True)
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(source.read_bytes())
        # 每次只提供一份测试。补充用例既看不到隐藏用例，也无法替换公开用例。
        if extra_code is not None:
            test_file, tests = "test_extra.py", extra_code
        elif hidden:
            test_file, tests = "test_hidden.py", task.hidden
        else:
            test_file, tests = "test_public.py", task.files["test_public.py"]
        (root / test_file).write_text(tests, encoding="utf-8")
        result = await execute_tests(root, test_file, pytest_image)
        return check_pytest_report(result, root / "results.xml")


class ExtraTests(RunExtraTestsTool):
    """让补充用例使用与公开测试相同的受限环境，不调用普通终端的本机执行器。"""

    def __init__(self, task: Task, image: str | None, failure: FailureCase | None):
        """为本次答题绑定候选文件、测试环境和失败日志。"""
        self.task, self.image, self.failure = task, image, failure

    async def run_tests(self, code: str, working_dir: Path) -> ToolResult:
        """用候选代码运行补测，暂存完整用例和结果，再向模型返回截短的输出。"""
        result = None
        try:
            result = await run_pytest(
                self.task, working_dir, hidden=False, pytest_image=self.image, extra_code=code,
            )
        finally:
            # 整题可能在等待 pytest 时超时。保留当时提交的用例，让取消信号继续向外传递。
            if self.failure:
                self.failure.record(result, hidden=False, extra_code=code)
        result.output = result.output[-4000:]
        annotate(extra_test=True)
        return result


class PublicTests(BaseTool):
    """让 Agent 通过熟悉的 Bash 工具运行本题公开测试，同时限制它能提交的命令。"""

    name = "Bash"
    description = "Only run the public tests with python -m pytest -q. No shell commands."
    input_schema: ClassVar[dict] = {
        "type": "object",
        "properties": {"command": {"type": "string", "enum": ["python -m pytest -q"]}},
        "required": ["command"],
    }

    def __init__(
        self, task: Task, pytest_image: str | None = None, failure: FailureCase | None = None,
    ):
        """保存当前题目，确保 Agent 每次复测都使用这道题原有的公开用例。"""
        self.task = task
        self.pytest_image = pytest_image
        self.failure = failure

    async def run(self, input_data: dict, working_dir: Path) -> ToolResult:
        """向 Agent 返回公开测试结果，并记录退出码，供评分器核对复现和复测情况。"""
        if input_data.get("command") != "python -m pytest -q":
            return ToolResult("Only python -m pytest -q is allowed", is_error=True)
        result = await run_pytest(
            self.task, working_dir, hidden=False, pytest_image=self.pytest_image,
        )
        # 给报告保留较长的失败详情。模型仍只接收原有的末尾 4000 个字符。
        if self.failure:
            self.failure.record(result, hidden=False)
        result.output = result.output[-4000:]
        # 把这次测试标在工具轨迹上，评分时才能判断它发生在修改之前还是之后。
        annotate(public_test=True, exit_code=result.exit_code)
        return result


def build_registry(
    task: Task, pytest_image: str | None = None, failure: FailureCase | None = None,
    *, allow_extra: bool = False,
) -> ToolRegistry:
    """为当前题目创建工具表，决定可读写的文件和可执行的测试。

    所有题都允许读取文件和目录。修改类题增加写入工具，只有代码题提供受限的 Bash。
    """
    registry = ToolRegistry()
    tools = [FileReadTool(), ListDirTool()]
    if task.editable:
        tools.extend([FileEditTool(), FileWriteTool()])
    for tool in tools:
        registry.register(TaskFileTool(tool, task))
    if task.kind == "python":
        registry.register(PublicTests(task, pytest_image, failure))
        if allow_extra:
            registry.register(ExtraTests(task, pytest_image, failure))
    return registry
