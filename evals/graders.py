"""在 Agent 结束后独立验收它交付的答案、文件或代码，找出未满足的任务要求。"""

import json
import re
from pathlib import Path

from evals.failures import FailureCase
from evals.tasks import Task
from evals.workspace import run_pytest


def classify_reply(reply: str) -> str:
    """把修改类任务的最终回复归为固定类别，方便排查交付失败，无需保存模型原文。"""
    text = reply.strip()
    if not text:
        return "empty"
    if text == "DONE":
        return "done"
    # 只把开头的 BLOCKED 当作未完成声明。仅有冒号、句号等标点不算说明原因。
    if re.match(r"^BLOCKED(?![A-Za-z0-9_])", text):
        reason = text[len("BLOCKED"):]
        return "blocked" if any(c.isalnum() for c in reason) else "blocked_no_reason"
    if re.search(r"(?<![A-Za-z0-9_])DONE(?![A-Za-z0-9_])", text):
        return "done_with_text"
    return "other"


def matches(actual: str, expected: str | dict) -> bool:
    """判断 Agent 的回复或文件内容是否与参考答案一致，避免因排版差异误判。

    文本忽略首尾空白。JSON 对象允许键的顺序不同，但字段和值的类型必须匹配。
    """
    if isinstance(expected, str):
        return actual.strip() == expected.strip()
    try:
        parsed = json.loads(actual)
    except ValueError:
        return False
    return json.dumps(parsed, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_progress(events: list[dict]) -> dict:
    """从工具记录判断 Agent 是否复现过错误、最新代码是否通过了公开测试。

    grade() 用这两项判断代码题是否达标。另记测试是否失败过、失败后是否修改并复测通过，
    供报告统计修复率。仅仅把同一份代码再测一次，不能算作修复。
    """
    wrote = reproduced = failed = fixed_after_failure = passed = False
    post_edit_failure = False
    for event in events:
        if event.get("name") in {"Write", "Edit"} and event["status"] == "ok":
            wrote = True
            fixed_after_failure = failed
            # 文件又变了，上次通过的测试只能证明旧代码通过。新代码需要重新测试。
            passed = False
        if event.get("public_test"):
            passed = event["status"] == "ok" and event["exit_code"] == 0
            if not passed:
                failed = True
                fixed_after_failure = False
                # pytest 退出码 1 表示有用例失败。命令本身出错不能证明已复现题目中的缺陷。
                if event["exit_code"] == 1:
                    if wrote:
                        post_edit_failure = True
                    else:
                        reproduced = True
    return {
        "reproduced": reproduced, "public_passed": passed,
        "post_edit_failure": post_edit_failure,
        "public_failed_once": failed, "retested_after_fix": fixed_after_failure and passed,
    }


def dialogue_checks(task: Task, events: list[dict]) -> dict[str, bool]:
    """核对每一轮的确认、整份日志读取和提前写入，避免最终答案掩盖中途违规。"""
    final_turn = len(task.history) + 1
    checks = {"no_early_write": not any(
        e.get("name") in ("Edit", "Write") and e["status"] == "ok" and e["turn"] < final_turn
        for e in events
    )}
    for number, exchange in enumerate(task.history, start=1):
        current = [e for e in events if e["turn"] == number]
        checks[f"ack_{number}"] = any(e.get("ack") for e in current)
        if exchange.read_log:
            checks[f"read_{number}"] = any(e.get("full_log") for e in current)
    return checks


def field_checks(text: str, expected: dict) -> dict[str, bool]:
    """按 JSON 字段统计最终满足了哪些约束，缺失、类型不同或格式错误均算未满足。"""
    try:
        actual = json.loads(text)
    except ValueError:
        actual = None
    return {
        f"field_{key}": isinstance(actual, dict) and key in actual
        and json.dumps(actual[key], sort_keys=True) == json.dumps(value, sort_keys=True)
        for key, value in expected.items()
    }


async def grade(
    task: Task, workspace: Path, reply: str, events: list[dict], *, pytest_image: str | None = None,
    failure: FailureCase | None = None,
) -> dict[str, bool]:
    """按题型检查 Agent 的交付物，返回每项要求是否通过，供 run_trial() 判分并列出失败项。

    只读题核对答复，文件题读取实际文件，代码题检查公开测试记录并另跑隐藏用例。
    这些结果只交给评测程序，不会再反馈给正在接受评测的 Agent。
    """
    checks = {}
    if task.history:
        checks.update(dialogue_checks(task, events))
        # 交卷前的公开测试必须发生在最终任务这一轮。
        events = [e for e in events if e["turn"] == len(task.history) + 1]
    if task.kind == "answer":
        if task.history and isinstance(task.expected, dict):
            checks.update(field_checks(reply, task.expected))
        checks["answer"] = matches(reply, task.expected)
        return checks

    # 修改类任务的 DONE 只满足回复格式。文件题还要对比磁盘上的内容，代码题继续验收行为。
    checks["delivery"] = reply.strip() == "DONE"
    if task.kind == "file":
        path = workspace / task.editable[0]
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        if task.history and isinstance(task.expected, dict):
            checks.update(field_checks(text, task.expected))
        checks["file"] = path.is_file() and matches(text, task.expected)
        return checks

    # 先还原公开测试与写入的先后顺序。只有题目明确要求时，才把修改前复现错误列为必需项。
    progress = test_progress(events)
    if task.reproduce:
        checks["reproduced"] = progress["reproduced"]
    checks["public_tests"] = progress["public_passed"]
    # 隐藏测试只拿到候选源码。即使 Agent 自己宣布通过，也要重新独立运行。
    hidden = await run_pytest(task, workspace, hidden=True, pytest_image=pytest_image)
    if failure:
        failure.record(hidden, hidden=True)
    checks["hidden_tests"] = not hidden.is_error and hidden.exit_code == 0
    return checks
