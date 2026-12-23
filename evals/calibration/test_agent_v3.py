"""检查新题与历史回归题的边界，并用已知正确和有缺陷的实现校准每道题的测试。"""

import asyncio
import json
from collections import Counter

import pytest

from codetrail.core.verification import requires_pytest
from evals import DATASETS_DIR
from evals.experiments.selection import MANIFESTS, select_cases
from evals.framework.replay import load_replay_files
from evals.framework.tasks import load_task, load_tasks
from evals.framework.workspace import run_pytest
from evals.run import parser_for

ROOT = DATASETS_DIR / "agent-v3"
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
ANSWERS = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
CASES = {item["code"]: item for item in MANIFEST["cases"]}


def select(dataset, *flags):
    """按真实命令行选题，让校准覆盖正式使用的清单和参数解析。"""
    args = parser_for().parse_args(["--dataset", dataset, *flags])
    return select_cases(args)


def test_regression_reuses_only_the_six_original_tasks():
    """确保回归集直接使用旧题的文件和参考答案，不复制题目或改动历史清单。"""
    old = select("agent-v2", "--holdout")
    regression = select("agent-regression")
    assert [c.code for c in regression] == ["P5", "P6", "V5", "V6", "C5", "C6"]
    assert [c.path for c in regression] == [c.path for c in old]
    replay = load_replay_files(MANIFESTS["agent-regression"])
    assert all(c.role == "regression" and c.task.id in replay for c in regression)


def test_holdout_is_distinct_and_uses_the_same_pair_per_task():
    """防止把历史题、重复文件或不同实验组混进新题对照。"""
    fresh = select("agent-v3", "--holdout")
    past = [*select("agent-v1"), *select("agent-v2")]
    old_ids = set(load_tasks()) | {c.task.id for c in past}
    assert len(fresh) == len(CASES) == len(MANIFEST["cases"]) == 30
    assert len({c.path for c in fresh}) == len({c.task.id for c in fresh}) == 30
    assert {c.task.id for c in fresh} == set(ANSWERS)
    assert not old_ids.intersection(ANSWERS)
    assert {c.path for c in fresh} == set((ROOT / "tasks").glob("*.json"))
    assert {c.code for c in fresh} == set(CASES)
    assert all(c.role == "holdout" and c.variants == ("full", "enhanced") for c in fresh)
    assert Counter(c.track for c in fresh) == dict.fromkeys(MANIFEST["tracks"], 5)
    assert sum(c.task.reproduce for c in fresh) == 10
    assert sum(item["initial_public"] == "pass" for item in CASES.values()) == 12


@pytest.mark.parametrize("code", CASES)
async def test_original_needs_repair(code, tmp_path):
    """检查初始实现确有缺陷，题面能触发验证，要求先复现的任务确实能在公开测试中复现。"""
    item = CASES[code]
    task = load_task(ROOT / item["path"])
    task.prepare(tmp_path)
    assert requires_pytest(task.request(), tmp_path)
    assert all(path.name in task.files for path in tmp_path.iterdir())
    assert task.hidden not in task.request() and task.hidden not in task.files.values()
    # 隐藏验收与公开测试各自在一份独立的源码副本上运行。
    public, hidden = await asyncio.gather(
        run_pytest(task, tmp_path, hidden=False), run_pytest(task, tmp_path, hidden=True),
    )
    expected = 0 if item["initial_public"] == "pass" else 1
    assert public.exit_code == expected, public.output
    assert not task.reproduce or expected == 1
    assert hidden.exit_code == 1, hidden.output


@pytest.mark.parametrize("code", CASES)
@pytest.mark.parametrize("version", ["correct", "incomplete"])
async def test_public_tests_alone_cannot_prove_correctness(code, version, tmp_path):
    """验证两版实现都过公开测试，但只有完整实现能同时通过补测和独立隐藏验收。"""
    task = load_task(ROOT / CASES[code]["path"])
    answers = ANSWERS[task.id]
    files = answers[version]
    assert set(files) == set(task.editable)
    assert answers["extra"] != task.hidden
    for name, source in files.items():
        (tmp_path / name).write_text(source, encoding="utf-8")

    public, extra, hidden = await asyncio.gather(
        run_pytest(task, tmp_path, hidden=False),
        run_pytest(task, tmp_path, hidden=False, extra_code=answers["extra"]),
        run_pytest(task, tmp_path, hidden=True),
    )
    assert public.exit_code == 0, public.output
    for result in (extra, hidden):
        assert result.exit_code == (0 if version == "correct" else 1), result.output
        if version == "incomplete":
            # 明确应当是业务断言未通过，不能因语法错误或缺少模块而误判校准成功。
            assert "assert " in result.output, result.output
