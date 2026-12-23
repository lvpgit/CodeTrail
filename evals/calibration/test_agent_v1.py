"""用预先知道对错的答案检查专项题库和验收规则。所有请求都由离线回放提供。"""

import json

import pytest

from codetrail.config.settings import Settings
from evals import DATASETS_DIR
from evals.framework.metrics import summarize
from evals.framework.replay import ReplayClient
from evals.framework.runner import run_trial
from evals.framework.tasks import Task, load_task

ROOT = DATASETS_DIR / "agent-v1"
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
CASES = {case["code"]: case for case in MANIFEST["cases"]}
ANSWERS = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
PYTEST = ("Bash", {"command": "python -m pytest -q"})
DONE = ("text", "DONE")


def load_case(code: str) -> Task:
    """按专项编号找到原题，构造单次评测所需的 Task，校准答案留在测试端。"""
    return load_task(ROOT / CASES[code]["path"])


@pytest.mark.parametrize("code", CASES)
@pytest.mark.parametrize("answer", ["correct", "incomplete"])
async def test_known_answers(code, answer):
    """逐题验证正确答案能通过，有缺陷的答案会在清单指定的检查项上失败。"""
    task = load_case(code)
    files = ANSWERS[task.id][answer]
    assert set(files) == set(task.editable)
    # 使用同一组做校准，防止强制验证提前拦住错误答案，导致无法核对独立评分器。
    settings = Settings(model="replay", max_turns=MANIFEST["max_turns"])
    row = await run_trial(task, settings, variant="planning", replay_files=files)
    expected = [] if answer == "correct" else CASES[code]["incomplete_fails"]
    assert row["status"] == ("failed" if expected else "passed"), row["reason"]
    assert {k for k, ok in row["checks"].items() if not ok} == set(expected)


def write_answer(task: Task, answer: str) -> tuple:
    """为单文件代码题生成一次模拟写入，让后续 pytest 检查实际落盘的代码。"""
    (name,) = task.editable
    return "Write", {"path": name, "content": ANSWERS[task.id][answer][name]}


@pytest.mark.parametrize("code", ["V1", "V2"])
async def test_early_completion(monkeypatch, code):
    """检查提交正确代码却漏掉最终测试时，只有 full 组会拦下首次 DONE 并要求补测。"""
    task = load_case(code)
    # V1 先让旧代码通过公开测试再改文件。V2 从未跑过测试。两者都缺少最新版的结果。
    before = [PYTEST] if code == "V1" else []
    steps = [*before, write_answer(task, "correct"), DONE, PYTEST, DONE]
    monkeypatch.setattr(ReplayClient, "_script", lambda *_: iter(steps))
    settings = Settings(model="replay", max_turns=MANIFEST["max_turns"])
    planned = await run_trial(task, settings, variant="planning")
    full = await run_trial(task, settings, variant="full")
    assert planned["claimed_done"] and planned["reason"] == "public_tests"
    assert full["verification_required"] and full["status"] == "passed"
    assert any(e["kind"] == "correction" for e in full["trace"])
    if code == "V1":
        assert any(e.get("verification") == "stale" for e in full["trace"])


@pytest.mark.parametrize("code", ["C1", "C2", "C3"])
async def test_second_attempt(monkeypatch, code):
    """让第一版修改确实触发断言失败，再验证第二版复测通过后能被识别为一次恢复。"""
    task = load_case(code)
    steps = [write_answer(task, "incomplete"), PYTEST, write_answer(task, "correct"), PYTEST, DONE]
    monkeypatch.setattr(ReplayClient, "_script", lambda *_: iter(steps))
    settings = Settings(model="replay", max_turns=MANIFEST["max_turns"])
    row = await run_trial(task, settings, variant="full")
    assert [e["exit_code"] for e in row["trace"] if e.get("public_test")] == [1, 0]
    assert row["verification_required"] and row["retested_after_fix"]
    assert row["status"] == "passed", row["reason"]
    row.update(track=CASES[code]["track"], role=CASES[code]["role"])
    assert summarize([row])["recovery_rate"] == 1
