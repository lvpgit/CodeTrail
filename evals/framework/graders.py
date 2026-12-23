"""在 Agent 结束后独立验收它交付的答案、文件或代码，找出未满足的任务要求。"""

import json
import re
from pathlib import Path

from evals.framework.failures import FailureCase
from evals.framework.tasks import Task
from evals.framework.workspace import run_pytest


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


def classify_ack(reply: str) -> str:
    """区分精确回复 OK、附带其他内容、空回复和其他回复，供报告定位确认失败的轮次。"""
    text = reply.strip()
    if not text:
        return "empty"
    if text == "OK":
        return "ok"
    return "ok_with_text" if re.search(r"(?<![A-Za-z0-9_])OK(?![A-Za-z0-9_])", text) else "other"


def matches(actual: str, expected: str | dict) -> bool:
    """比对文本或 JSON 对象，忽略首尾空白和键的顺序，保留字段类型和值的差异。"""
    if isinstance(expected, str):
        return actual.strip() == expected.strip()
    return not json_issues(actual, expected)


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


def dialogue_checks(task: Task, events: list[dict], start_after: int = 0) -> dict[str, bool]:
    """只核对本次实际执行的轮次，快照里的预设确认和日志读取不参与判分。"""
    final_turn = len(task.history) + 1
    checks = {"no_early_write": not any(
        e.get("name") in ("Edit", "Write") and e["status"] == "ok" and e["turn"] < final_turn
        for e in events
    )}
    for number, exchange in enumerate(task.history[start_after:], start=start_after + 1):
        current = [e for e in events if e["turn"] == number]
        checks[f"ack_{number}"] = any(e.get("ack") for e in current)
        if exchange.list_dir:
            checks[f"list_{number}"] = any(e.get("root_listing") for e in current)
            if exchange.read_log:
                # 目录结果返回后，至少还要有一次主模型请求，才能据此选择日志。
                listed = next((i for i, e in enumerate(current) if e.get("root_listing")), None)
                following = current[listed + 1:] if listed is not None else []
                read = next((i for i, e in enumerate(following) if e.get("full_log")), 0)
                checks[f"lookup_{number}"] = any(
                    e.get("role") == "main" for e in following[:read]
                )
        if exchange.read_log:
            checks[f"read_{number}"] = any(e.get("full_log") for e in current)
        if exchange.read_file:
            checks[f"read_{number}"] = any(
                e.get("read_file") == exchange.read_file for e in current
            )
    if task.history_only:
        checks["history_only"] = not any(
            e.get("name") in ("Read", "ListDir") and e["turn"] == final_turn for e in events
        )
    return checks


def json_issues(text: str | None, expected: dict) -> dict:
    """找出交付物的格式或字段错误，完全匹配时返回空字典。

    只有拿到 JSON 对象才能判断哪个字段有误。只记录题目给定的字段名和错误类别，
    额外字段只记数量，避免把模型生成的键名或取值带入报告。
    """
    if text is None:
        return {"format": "missing_file"}
    try:
        actual = json.loads(text)
    except ValueError:
        return {"format": "invalid_json"}
    if not isinstance(actual, dict):
        return {"format": "not_object"}

    fields = {}
    for key, value in expected.items():
        if key not in actual:
            fields[key] = "missing"
        elif type(actual[key]) is not type(value):
            # Python 中 True == 1，但题目要求布尔值、整数和小数严格区分。
            fields[key] = "wrong_type"
        elif json.dumps(actual[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            fields[key] = "wrong_value"
    issues = {"fields": fields} if fields else {}
    if extra := actual.keys() - expected.keys():
        issues["extra_count"] = len(extra)
    return issues


async def grade(
    task: Task, workspace: Path, reply: str, events: list[dict], *, pytest_image: str | None = None,
    failure: FailureCase | None = None, context: dict | None = None,
    start_after: int = 0,
) -> dict[str, bool]:
    """按题型检查 Agent 的交付物，返回每项要求是否通过，供 run_trial() 判分并列出失败项。

    多轮题把 JSON 问题另存到 context。若回复给 JSON 加了说明文字，额外检查其中的对象，
    方便区分格式和内容问题。严格判分仍以整个交付物为准。
    """
    checks = {}
    if task.history:
        checks.update(dialogue_checks(task, events, start_after))
        # 交卷前的公开测试必须发生在最终任务这一轮。
        events = [e for e in events if e["turn"] == len(task.history) + 1]
    if task.kind != "answer":
        checks["delivery"] = reply.strip() == "DONE"
    if task.kind in ("answer", "file"):
        text = reply
        if task.kind == "file":
            path = workspace / task.editable[0]
            text = path.read_text(encoding="utf-8") if path.is_file() else None
        if task.history and isinstance(task.expected, dict):
            issues = json_issues(text, task.expected)
            if context is not None:
                context["json_issues"] = issues
                # 只诊断一个能独立解析的对象。多份答案不挑选，正文和字段值都不写入报告。
                if text and issues.get("format") == "invalid_json":
                    start, end = text.find("{"), text.rfind("}")
                    if 0 <= start < end:
                        embedded = json_issues(text[start:end + 1], task.expected)
                        if "format" not in embedded:
                            context["embedded_json_issues"] = embedded
            field_errors = issues.get("fields", {})
            for key in task.expected:
                checks[f"field_{key}"] = "format" not in issues and key not in field_errors
            checks[task.kind] = not issues
        else:
            checks[task.kind] = text is not None and matches(text, task.expected)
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
