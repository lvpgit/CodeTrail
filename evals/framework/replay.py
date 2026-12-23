"""用预设回复离线检查 Agent 能否执行工具、评分器能否识别错误答案。回放成绩不能衡量模型能力。"""

import json
import re
from pathlib import Path

from codetrail.context.compaction import SUMMARY_PROMPT, estimate_context
from codetrail.context.tool_pruning import OMITTED_OUTPUT
from codetrail.llm.api_client import (
    APIClient,
    AssistantResponse,
    StreamEvent,
    TextBlock,
    TokenUsage,
    ToolUseBlock,
)
from codetrail.session.tracing import annotate
from evals.framework.tasks import Task

# 故意保留一处缺陷。fix-average 只修复了小数问题，仍然无法处理空列表。
EXPECTED_FAILURES = {"fix-average": "hidden_tests"}

SOLUTIONS = {
    "fix-add": {"calc.py": "def add(a, b):\n    return a + b\n"},
    "fix-average": {"stats.py": "def average(values):\n    return sum(values) / len(values)\n"},
    "stable-unique": {"unique.py": "def unique(values):\n    return list(dict.fromkeys(values))\n"},
    "shipping": {
        "shipping.py": "def fee(amount):\n    return 0 if amount >= 100 else 8\n",
        "checkout.py": (
            "from shipping import fee\n\ndef total(amount):\n    return amount + fee(amount)\n"
        ),
    },
    "update-config": {
        "settings.json": '{"tags":["dev"],"server":{"host":"localhost","port":8080},"debug":false}',
    },
    "release-note": {"RELEASE.txt": "v1.4.2\n修复空列表异常\n"},
    "count-events": {"counts.json": '{"INFO":3,"WARN":2,"ERROR":1}'},
}
ANSWERS = {
    "find-handler": "services/billing.py",
    "read-config": '{"workers":4,"region":"cn-east"}',
    "trace-import": "15",
}

# 仅模拟离线模型根据题意提出的新断言。真实请求不读取这份表，也不向模型提供隐藏用例。
EXTRA_CHECKS = {
    "fix-add": ("calc", "add(-7, 7) == 0"),
    "fix-average": ("stats", "average([]) == 0"),
    "stable-unique": ("unique", "unique([-2, 0, -2]) == [-2, 0]"),
    "shipping": ("checkout", "total(99) == 107"),
    "correct-events": ("snapshot", "visible([('a', 0, False)]) == {'a': False}"),
    "correct-ranges": ("ranges", "merge_ranges([(-1, 3), (-5, 0)]) == [(-5, 3)]"),
    "correct-window": ("limiter", "allow_requests([('k', 2)] * 2, 3, 1) == [True, False]"),
    "plan-dispatch": ("dispatch", "pick([], 5) == []"),
    "plan-ledger": ("totals", "balances(['z|in|7', 'z|out|7']) == {'z': 0}"),
    "verify-expiry": ("expiry", "expired(20, 20, 0)"),
    "verify-overrides": ("options", "merge_settings({'a': 1}, {'a': 0}) == {'a': 0}"),
    "verify-retry": ("retry", "should_retry(599, 0, 1)"),
    "correct-lease": ("leases", "replay([]) == []"),
    "correct-savepoints": ("transactions", "apply_ops({'n': 0}, []) == ({'n': 0}, [])"),
    "correct-stream": ("streaming", "emit(['abc!'], ['!']) == ['abc', '']"),
    "plan-context": ("rounds", "split_rounds([]) == []"),
    "plan-fusion": ("ranks", "ranks(['q', 'q'], set()) == {}"),
    "plan-waves": ("scheduler", "schedule([], 2) == ([], [])"),
    "verify-cache": ("expiry", "alive(7, 7) is False"),
    "verify-cursor": ("audit", "page([(1, 'a', 'x')], set(), None, 2) == ([], None)"),
    "verify-payout": ("payout", "allocate(10**24+3, [('z', 1)]) == {'z': 10**24+3}"),
}


def load_replay_files(manifest: Path) -> dict[str, dict]:
    """为离线回放取出参考实现与预设补测，回归清单可复用原题库的校准文件。"""
    config = json.loads(manifest.read_text(encoding="utf-8"))
    path = manifest.parent / config.get("calibration", "calibration.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        key: {"correct": value["correct"], "extra": value.get("extra", "")}
        for key, value in data.items() if key not in EXPECTED_FAILURES
    }


def omitted_ref(messages: list[dict]) -> str | None:
    """从实际发给模型的工具省略提示中找出首个可召回引用，供离线回放使用。"""
    for message in messages:
        if not isinstance(message["content"], list):
            continue
        for block in message["content"]:
            if block["type"] != "tool_result":
                continue
            text = str(block["content"])
            if text.startswith(OMITTED_OUTPUT) and (match := re.search(r"ref=([0-9a-f]+)", text)):
                return match[1]
    return None


class ReplayClient(APIClient):
    """模拟模型的逐轮响应，让评测程序在不请求模型服务的情况下跑通真实的 Agent 循环。"""

    def __init__(
        self, task: Task, planning: bool, files: dict[str, str] | None = None,
        variant: str = "full", extra: str = "", *, start_after: int = 0,
    ):
        """为一次离线答题准备工具调用和回复，跳过已经从快照恢复的轮次。"""
        self.usage = TokenUsage()
        self.conversation = bool(task.history)
        self.steps = iter(self._script(task, planning, files, variant, extra, start_after))

    @staticmethod
    def _script(
        task: Task, planning: bool, files: dict[str, str] | None = None,
        variant: str = "full", extra: str = "", start_after: int = 0,
    ):
        """按题型和实验组生成工具请求与答复，供主循环按真实调用顺序执行。"""
        # 上下文题先逐轮回复，最后才交卷。摘要请求单独处理，不消耗主任务的回复。
        if task.history:
            for exchange in task.history[start_after:]:
                if exchange.list_dir:
                    yield "ListDir", {"path": "."}
                if exchange.read_log:
                    yield "Read", {"path": "build.log"}
                if exchange.read_file:
                    yield "Read", {"path": exchange.read_file}
                yield "text", "OK"
            if task.kind == "answer":
                if task.history_only:
                    yield "check_history", None
                yield "text", json.dumps(task.expected, ensure_ascii=False)
                return
            for name, content in files.items():
                yield "Write", {"path": name, "content": content}
            if task.kind == "python":
                yield "Bash", {"command": "python -m pytest -q"}
            yield "text", "DONE"
            return
        # 每次 yield 对应一次模拟模型回复。离线脚本按组决定是否写计划，真实模型会自行选择。
        if planning and task.editable:
            yield "TodoWrite", {"todos": [{"content": "完成修改并检查", "status": "in_progress"}]}
        for name in task.files:
            yield "Read", {"path": name}
        if task.reproduce:
            yield "Bash", {"command": "python -m pytest -q"}
        if task.kind == "answer":
            yield "text", ANSWERS[task.id]
            return
        # 这里给出的是预设的修改方案。工具会实际写入文件，最终能否通过由评分器决定。
        for name, content in (files or SOLUTIONS[task.id]).items():
            yield "Write", {"path": name, "content": content}
        if task.kind == "python":
            yield "Bash", {"command": "python -m pytest -q"}
            # 离线脚本预设补测与跳过两条路径，真实评测由模型判断断言是否足够。
            # 新题在要求复现时演示按需补测，其余演示跳过。这个选择不参与真实评测。
            selected = (
                task.id == "fix-average" or task.id.startswith("verify-")
                or (bool(extra) and task.reproduce)
            )
            if variant == "enhanced" or (variant == "auto" and selected):
                # 新题的离线补测跟随题库存放。旧题继续使用原来的单条断言。
                if not extra:
                    module, expression = EXTRA_CHECKS[task.id]
                    extra = (
                        f"import {module}\n\ndef test_edge():\n    assert {module}.{expression}\n"
                    )
                yield "RunExtraTests", {"code": extra, "reason": "edge_case"}
                if task.id == "fix-average":
                    # 修复后只请求公开测试，失败用例由主循环自动复测。
                    yield "Write", {
                        "path": "stats.py",
                        "content": "def average(values):\n"
                                   "    return sum(values) / len(values) if values else 0\n",
                    }
                    yield "Bash", {"command": "python -m pytest -q"}
            elif variant == "auto":
                yield "SkipExtraTests", {"reason": "covered"}
        if planning:
            yield "TodoWrite", {"todos": [{"content": "完成修改并检查", "status": "completed"}]}
        yield "text", "DONE"

    async def stream_message(self, messages, system, tools=None, max_tokens=None):
        """把下一条预设回复转成模型流式事件，让主循环照常调度工具或结束答题。"""
        if self.conversation:
            # 输出上限不是输入。估算值仅供校准，不能填入 API 返回的真实用量。
            annotate(estimated_input=estimate_context(messages, system, tools, 0))
        if system == SUMMARY_PROMPT:
            step = ("text", "离线模拟摘要。已记录早期需求，按后续更正处理。")
        else:
            step = next(self.steps, None)
            if step and step[0] == "check_history":
                # 只用实际收到的省略提示构造调用。完整历史组直接交卷，不虚构召回。
                ref = omitted_ref(messages)
                step = ("RecallToolResult", {"ref": ref}) if ref else next(self.steps)
        if step is None:
            raise RuntimeError("离线脚本没有更多回复")
        name, value = step
        if name == "text":
            yield StreamEvent("text", value)
            response = AssistantResponse([TextBlock(value)], "end_turn", {})
        else:
            yield StreamEvent("tool_use_start", name)
            call = ToolUseBlock(f"replay_{len(messages)}", name, value)
            response = AssistantResponse([call], "tool_use", {})
        yield StreamEvent("done", response)

    async def close(self):
        """让评测程序可以统一关闭两种客户端。回放没有网络连接，直接返回。"""
