"""把本地 JSON 题库读成评测任务，分开准备给 Agent 的题目和给评分器的答案。"""

import json
from dataclasses import dataclass
from pathlib import Path

from evals import DATASETS_DIR


@dataclass(frozen=True)
class Exchange:
    """记录交卷前一轮的用户要求、指定的查找和读取操作，以及轮末是否尝试压缩。"""

    prompt: str
    read_log: bool = False
    compact: bool = False
    list_dir: bool = False
    read_file: str = ""

    def request(self) -> str:
        """拼接本轮用户要求和指定的工具操作，不提前透露后续问题或答案。"""
        listing = " 请先用 ListDir 查看工作目录，收到结果后再继续。" if self.list_dir else ""
        path = "build.log" if self.read_log else self.read_file
        read = f" 请用 Read 一次读取完整的 {path}，不指定行号。" if path else ""
        return f"{self.prompt}{listing}{read} 本轮不要修改文件，只回复 OK。"


@dataclass(frozen=True)
class Task:
    """保存一道题的要求、初始文件和验收条件，让各组从相同起点答题并按相同标准判分。"""

    id: str
    kind: str
    prompt: str
    files: dict[str, str]
    editable: tuple[str, ...] = ()
    # 普通题用 expected 比对答案或文件，代码题用 hidden 验收源码。
    # reproduce 为真时，还要从工具记录里确认 Agent 在修改前复现过错误。
    expected: str | dict | None = None
    hidden: str = ""
    reproduce: bool = False
    history: tuple[Exchange, ...] = ()
    history_only: bool = False

    def request(self) -> str:
        """把题目和文件操作限制拼成发给 Agent 的用户消息。

        修改类任务约定用 DONE 表示完成，评分器据此核对 Agent 的声明和实际结果。
        """
        if self.history_only:
            return (self.prompt + " 只能使用对话中的历史记录，"
                    "可取回被省略的工具结果，禁止重新读取磁盘。")
        if not self.editable:
            return self.prompt + " 只读文件，禁止修改。"
        return (
            f"{self.prompt} 只允许修改或创建 {', '.join(self.editable)}。"
            "完成后最终只回复 DONE，未完成时回复 BLOCKED 并说明原因。"
        )

    def prepare(self, workspace: Path) -> None:
        """在本次答题目录中还原初始文件，供 Agent 读取和修改。参考答案和隐藏测试留在评测端。"""
        for name, text in self.files.items():
            path = workspace / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


def build_log(lines: int, marker: str = "", position: int = 0) -> str:
    """生成行号可复现的构建日志，让同一条证据能放在开头、中间或结尾。"""
    if not 1 <= lines <= 2000 or (marker and not 1 <= position <= lines):
        raise ValueError("日志行数或标记位置无效")
    return "".join(
        (marker if marker and i == position else f"INFO unit {i:04d} finished without errors")
        + "\n"
        for i in range(1, lines + 1)
    )


@dataclass(frozen=True)
class Case:
    """把答题所需的 Task 和调度、分组所需的信息放在一起，只有 Task 会交给单次评测。"""

    task: Task
    path: Path
    variants: tuple[str, ...]
    code: str = ""
    track: str = ""
    role: str = ""


def load_task(path: Path) -> Task:
    """把默认题库或专项清单指向的一个 JSON 文件转换成可运行的任务。

    文件名去掉 .json 后就是题号。题目缺少验收条件或路径不合法时，在运行前报错。
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    data["editable"] = tuple(data.get("editable", []))
    data["history"] = tuple(Exchange(**item) for item in data.get("history", []))
    if "log" in data:
        data["files"]["build.log"] = build_log(**data.pop("log"))
    for name, spec in data.pop("logs", {}).items():
        data["files"][name] = build_log(**spec)
    task = Task(id=path.stem, **data)
    for exchange in task.history:
        if exchange.read_file and (exchange.read_log or exchange.read_file not in task.files):
            raise ValueError(f"{task.id} 的读取目标重复或文件不存在")
    if any(item.read_log for item in task.history) and "build.log" not in task.files:
        raise ValueError(f"{task.id} 缺少当前轮要读取的 build.log")
    for name in (*task.files, *task.editable):
        if not name or Path(name).anchor or ".." in Path(name).parts:
            raise ValueError(f"{task.id} 包含无效的文件路径")
    if task.kind == "python":
        if not task.hidden or not task.editable or "test_public.py" not in task.files:
            raise ValueError(f"{task.id} 缺少待改文件、公开测试或隐藏测试")
    elif task.kind == "file":
        if len(task.editable) != 1 or task.expected is None:
            raise ValueError(f"{task.id} 需要一个目标文件和期望内容")
    elif task.kind != "answer" or task.editable or task.expected is None:
        raise ValueError(f"{task.id} 需要有效的只读题和期望答案")
    return task


def load_tasks() -> dict[str, Task]:
    """按文件名索引默认题库，供未指定专项清单的评测选题。"""
    return {p.stem: load_task(p) for p in sorted((DATASETS_DIR / "default").glob("*.json"))}
