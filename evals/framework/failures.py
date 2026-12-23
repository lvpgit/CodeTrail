"""在答题目录清理前保存失败现场，让读者能从报告回看提交、改动和测试详情。"""

from dataclasses import dataclass, field
from difflib import unified_diff
from pathlib import Path

from codetrail.tools import ToolResult
from evals.framework.tasks import Task


@dataclass
class FailureCase:
    """暂存一次答题的测试输出和补测源码，只在修改类任务最终失败时写入报告目录。"""

    report_dir: Path
    name: str
    public: list[str] = field(default_factory=list)
    hidden: str = ""
    extra_sources: dict[int, str] = field(default_factory=dict)

    def record(
        self, result: ToolResult | None, *, hidden: bool, extra_code: str | None = None,
    ) -> None:
        """按执行顺序暂存测试输出和补测源码。中途没有返回结果时只记录中断。"""
        if result is None:
            text = "执行中断，未收到测试结果\n"
        else:
            code = result.exit_code if result.exit_code is not None else "无"
            text = f"退出码 {code}\n{result.output.rstrip()}\n"
        if hidden:
            self.hidden = text
        else:
            index = len(self.public) + 1
            label = "补充测试" if extra_code is not None else "公开测试"
            # 补测通过也可能漏掉关键需求。保留原断言，最终验收失败时才能排查。
            if extra_code is not None:
                self.extra_sources[index] = extra_code
            self.public.append(f"{label} #{index} · {text}")

    def save(self, task: Task, workspace: Path, reason: str) -> dict:
        """保存失败提交、差异、测试日志及全部补测源码，返回相对报告的链接。"""
        if Path(self.name).name != self.name or self.name in {"", ".", ".."}:
            raise ValueError("失败案例名称必须是单个目录名")
        relative = Path("failures") / self.name
        folder = self.report_dir / relative
        folder.mkdir(parents=True, exist_ok=False)
        candidates = []
        changes = []
        for name in task.editable:
            source = workspace / name
            before = task.files.get(name)
            after = None
            # 只归档题目允许提交的文件。测试、说明文档和临时目录里的其他内容不复制。
            if source.is_file() and source.resolve().is_relative_to(workspace):
                path = Path("candidate") / name
                data = source.read_bytes()
                (folder / path).parent.mkdir(parents=True, exist_ok=True)
                (folder / path).write_bytes(data)
                candidates.append((relative / path).as_posix())
                after = data.decode("utf-8", errors="replace").replace("\r\n", "\n")

            # 新建或删除的文件用 /dev/null 标记。保留末尾换行信息，避免两行差异粘在一起。
            diff = unified_diff(
                (before or "").splitlines(keepends=True), (after or "").splitlines(keepends=True),
                fromfile=f"a/{name}" if before is not None else "/dev/null",
                tofile=f"b/{name}" if after is not None else "/dev/null",
            )
            for line in diff:
                if not line.endswith("\n"):
                    line += "\n\\ No newline at end of file\n"
                changes.append(line)

        (folder / "changes.diff").write_text("".join(changes), encoding="utf-8", newline="\n")
        links = {"candidate": candidates, "diff": (relative / "changes.diff").as_posix()}
        if task.kind == "python":
            public = "\n".join(self.public) or "公开测试 · 没有已返回的测试结果\n"
            hidden = self.hidden or "没有已返回的测试结果\n"
            log = f"未通过项 · {reason}\n\n{public}\n隐藏测试 · {hidden}"
            (folder / "pytest.txt").write_text(log, encoding="utf-8", newline="\n")
            links["pytest"] = (relative / "pytest.txt").as_posix()
            # 源码仅供本地排查，保存为文本，避免被项目的 pytest 自动收集。
            if self.extra_sources:
                links["extra_tests"] = []
                for index, code in self.extra_sources.items():
                    filename = f"extra-{index}.py.txt"
                    (folder / filename).write_text(code, encoding="utf-8", newline="\n")
                    links["extra_tests"].append((relative / filename).as_posix())
        return links
