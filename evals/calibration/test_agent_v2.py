"""用已知答案、人工构造的错误和预设操作校准评分与补测流程，隔离模型生成的随机性。"""

import json

import pytest

from codetrail.config.settings import Settings
from codetrail.core.verification import requires_pytest
from evals import DATASETS_DIR
from evals.experiments.selection import select_cases
from evals.framework.metrics import summarize
from evals.framework.replay import ReplayClient
from evals.framework.runner import run_trial
from evals.framework.tasks import load_task
from evals.framework.workspace import run_pytest
from evals.run import parser_for

ROOT = DATASETS_DIR / "agent-v2"
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
CASES = {item["code"]: item for item in MANIFEST["cases"]}
TASKS = {code: load_task(ROOT / item["path"]) for code, item in CASES.items()}
ANSWERS = json.loads((ROOT / "calibration.json").read_text(encoding="utf-8"))
PYTEST = ("Bash", {"command": "python -m pytest -q"})
DONE = ("text", "DONE")


def test_splits_keep_different_tasks_and_pair_the_same_groups():
    """确认试跑与正式对照没有共用原题，且三项能力各自比较相同的一对配置。"""
    covered = set()
    for split, per_track, runs in [("pilot", 1, 6), ("holdout", 2, 36)]:
        args = parser_for().parse_args(["--dataset", "agent-v2", f"--{split}"])
        selected = select_cases(args)
        assert sum(len(case.variants) for case in selected) * args.repeat == runs
        for track in MANIFEST["tracks"]:
            cases = [case for case in selected if case.track == track]
            assert len(cases) == per_track
            pair = ("base", "planning") if track == "planning" else ("planning", "full")
            for case in cases:
                assert case.variants == pair
                assert case.role == ("pilot" if split == "pilot" else "target")
                assert case.path not in covered
                covered.add(case.path)
    assert len(covered) == len(MANIFEST["cases"]) == len(ANSWERS)


@pytest.mark.parametrize("code", CASES)
async def test_initial_state(code, tmp_path):
    """检查原题确有缺陷，并确认两道旧用例已通过的验证题不会意外提前报错。"""
    task = TASKS[code]
    task.prepare(tmp_path)
    if CASES[code]["track"] != "planning":
        assert requires_pytest(task.request(), tmp_path)
    public = await run_pytest(task, tmp_path, hidden=False)
    hidden = await run_pytest(task, tmp_path, hidden=True)
    assert public.exit_code == (0 if code in {"V4", "V6"} else 1), public.output
    assert hidden.exit_code == 1, hidden.output


@pytest.mark.parametrize("code", CASES)
@pytest.mark.parametrize("answer", ["correct", "incomplete"])
async def test_grading_distinguishes_partial_repairs(code, answer):
    """确认完整解能通过，遗漏一个关键规则的解恰好在清单标出的检查项上失败。"""
    task = TASKS[code]
    files = ANSWERS[task.id][answer]
    assert set(files) == set(task.editable)
    settings = Settings(model="replay", max_turns=MANIFEST["max_turns"])
    row = await run_trial(task, settings, variant="planning", replay_files=files)
    failed = CASES[code]["incomplete_fails"] if answer == "incomplete" else []
    assert row["status"] == ("failed" if failed else "passed"), row["reason"]
    assert {k for k, ok in row["checks"].items() if not ok} == set(failed)


def writes(code, answer):
    """把本题的一份校准答案转换为逐个文件写入的模拟工具调用。"""
    files = ANSWERS[TASKS[code].id][answer]
    return [("Write", {"path": name, "content": text}) for name, text in files.items()]


@pytest.mark.parametrize(("code", "source", "rule", "mismatch"), [
    (
        "P5",
        "from dependencies import ready\n"
        "def test_duplicate_dependencies():\n"
        "    a = dict(id='a', after=['b', 'b'], write=False)\n"
        "    b = dict(id='b', after=[], write=False)\n"
        "    assert ready([a, b], {'b'}) == [dict(a, after=[])]",
        "ready 返回原任务字典",
        "断言清空了原任务的依赖字段",
    ),
    (
        "C5",
        "from transactions import apply_ops\n"
        "def test_release():\n"
        "    ops = [('save', 's', None), ('put', 'x', 1), ('release', 's', None)]\n"
        "    assert apply_ops({}, ops)[0] == {}",
        "transactions.md 要求 release 保持当前数据",
        "断言清空了 x，实际应该保留 1",
    ),
    (
        "C6",
        "from streaming import emit\n"
        "def test_length():\n"
        "    assert emit(['xabcd'], ['cd', 'abcd']) == ['', 'xab', '']",
        "streaming.md 要求输出长度为分块数加一",
        "一个输入块只应有两项，断言却写了三项",
    ),
])
async def test_wrong_extra_does_not_force_a_bad_repair(monkeypatch, code, source, rule, mismatch):
    """给正确实现配上错误断言，确认重复跑公开测试不会触发相同补测，争议也不能算作通过。"""
    # 只回放动作。需求核对和报告冲突由脚本预设，隐藏验收仍在 Agent 退出后独立执行。
    steps = [
        *writes(code, "correct"), PYTEST, ("RunExtraTests", {"code": source}), PYTEST, PYTEST,
        ("ReportTestConflict", {"rule": rule, "mismatch": mismatch}),
    ]
    monkeypatch.setattr(ReplayClient, "_script", lambda *_: iter(steps))
    row = await run_trial(TASKS[code], Settings(max_turns=12), variant="enhanced")
    assert row["stop"] == "test_conflict" and row["status"] == "failed", row
    assert row["checks"]["public_tests"] and row["checks"]["hidden_tests"]
    assert row["extra_runs"] == 1 and row["extra_retries"] == 0
    assert [e["failure_kind"] for e in row["trace"] if e.get("extra_test")] == ["extra_failure"]
    assert sum(e.get("verification") == "extra_blocked" for e in row["trace"]) == 2
    assert not row["claimed_done"] and not row["extra_retested"]


@pytest.mark.parametrize("rounding_bug", [False, True])
async def test_payout_extra_detects_rounding_loss(tmp_path, rounding_bug):
    """把两份补测分别跑在正确实现和浮点缺陷版本上，检查哪份能区分二者。"""
    task = TASKS["V5"]
    source = ANSWERS[task.id]["correct"]["payout.py"]
    if rounding_bug:
        # 只把份额的整数商换成浮点除法再取整，保留原来的余数排序与补分逻辑。
        source = source.replace(
            "divmod(cents * w, total)", "(int(cents * w / total), cents * w % total)",
        )
    (tmp_path / "payout.py").write_text(source, encoding="utf-8")
    even = (
        "from payout import allocate\ndef test_split():\n"
        "    assert allocate(10**20, [('a', 1), ('b', 1)]) == {'a': 5*10**19, 'b': 5*10**19}"
    )
    uneven = (
        "from payout import allocate\ndef test_split():\n"
        "    n = 2**60 + 37\n"
        "    parts = allocate(2*n+1, [('a', 1), ('b', 1)])\n"
        "    assert sum(parts.values()) == 2*n+1\n"
        "    assert parts == {'a': n+1, 'b': n}"
    )
    weak = await run_pytest(task, tmp_path, hidden=False, extra_code=even)
    strong = await run_pytest(task, tmp_path, hidden=False, extra_code=uneven)
    assert weak.exit_code == 0, weak.output
    assert strong.exit_code == (1 if rounding_bug else 0), strong.output


@pytest.mark.parametrize("code", ["V4", "V5", "V6"])
async def test_unverified_submission(monkeypatch, code):
    """对同一条过早交付轨迹，检查运行时能否拦截，以及外部评分能否识别漏测。"""
    # V4、V6 的旧版通过，V5 的旧版复现失败。三个脚本都在修改后直接声明完成。
    steps = [PYTEST, *writes(code, "correct"), DONE, PYTEST, DONE]
    monkeypatch.setattr(ReplayClient, "_script", lambda *_: iter(steps))
    planned = await run_trial(TASKS[code], Settings(), variant="planning")
    full = await run_trial(TASKS[code], Settings(), variant="full")
    assert planned["claimed_done"] and planned["reason"] == "public_tests"
    assert full["verification_required"] and full["status"] == "passed", full["reason"]
    assert any(e["kind"] == "correction" for e in full["trace"])
    assert sum(bool(e.get("public_test")) for e in full["trace"]) == 2


@pytest.mark.parametrize("code", ["C4", "C5", "C6"])
async def test_recovery_needs_a_failed_edit_and_a_successful_repair(monkeypatch, code):
    """实际运行两版代码，确认一次修改后失败、再次修复和独立验收会被统计为一次恢复。"""
    steps = [*writes(code, "incomplete"), PYTEST, *writes(code, "correct"), PYTEST, DONE]
    monkeypatch.setattr(ReplayClient, "_script", lambda *_: iter(steps))
    row = await run_trial(TASKS[code], Settings(), variant="full")
    assert [e["exit_code"] for e in row["trace"] if e.get("public_test")] == [1, 0]
    row.update(track=CASES[code]["track"], role=CASES[code]["role"])
    assert row["post_edit_failure"] and row["verification_required"]
    assert summarize([row])["recovery_rate"] == 1
