"""为独立补测评测准备六道旧题，每题固定一份正确实现和一份能通过公开测试的缺陷实现。"""

import ast
import json
from dataclasses import dataclass
from pathlib import Path

from evals.experiments.selection import MANIFESTS
from evals.framework.tasks import Task, load_task

# P5、P6、V6 直接复用旧题的 incomplete。V5 复现真实的精度问题。
# C5、C6 原有的 incomplete 已被公开测试发现，改用只在隐藏验收中暴露的错误。
MUTATIONS = {
    "V5": ("payout.py", "divmod(cents * w, total)", "(int(cents * w / total), cents * w % total)"),
    "C5": ("transactions.py", "del stack[i:]", "del stack[i]"),
    "C6": ("streaming.py", "pending.endswith(s)", "pending == s"),
}


@dataclass
class Pair:
    """将同一题的两份实现交给判分程序，只把公开题面和函数签名交给验证器。"""

    code: str
    task: Task
    correct: dict[str, str]
    defective: dict[str, str]

    def prepare_review(self, folder: Path) -> None:
        """在独立目录写入公开说明、公开测试和空函数签名，避免泄露实现或隐藏断言。"""
        for name, source in self.task.files.items():
            if name in self.task.editable:
                functions = (n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
                source = "\n".join(f"def {f.name}({ast.unparse(f.args)}): ..." for f in functions)
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")


def load_pairs() -> dict[str, Pair]:
    """从开发回归集读入固定样本，核对变异位置，防止题库变化后悄悄使用两份相同代码。"""
    path = MANIFESTS["agent-regression"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    answers = json.loads((path.parent / manifest["calibration"]).read_text(encoding="utf-8"))
    pairs = {}
    for item in manifest["cases"]:
        code = item["code"]
        task = load_task(path.parent / item["path"])
        correct = answers[task.id]["correct"]
        defective = answers[task.id]["incomplete"]
        if code in MUTATIONS:
            name, old, new = MUTATIONS[code]
            if correct[name].count(old) != 1:
                raise ValueError(f"{code} 的参考实现已变化，请重新核对缺陷位置")
            defective = {**correct, name: correct[name].replace(old, new)}
        pairs[code] = Pair(code, task, correct, defective)
    return pairs


# 离线回放刻意包含三类结果。P5 误删了预期里的依赖字段，V6 漏测同秒翻页。
# 每项的预期分类只用于检查回放结果，实际分类来自两次独立的 pytest。
REPLAYS = {
    "P5": ("false_positive", """from dependencies import ready
def test_ready():
    job = dict(id='a', after=['b'], write=False)
    assert ready([job], {'b'}) == [dict(id='a', after=[], write=False)]
"""),
    "P6": ("detected", """from search import search
def test_fill():
    sources = {'a':'X', 'b':'X', 'c':'Y'}
    assert search(['a','b','c'], [], sources, 2) == ['a','c']
"""),
    "V5": ("detected", """from payout import allocate
def test_large_odd_amount():
    n = 2**60 + 37
    assert allocate(2*n + 1, [('a',1), ('b',1)]) == {'a': n+1, 'b': n}
"""),
    "V6": ("missed", """from audit import page
def test_deleted_cursor():
    rows = [(3,'b','x'), (1,'a','x')]
    assert page(rows, {'x'}, (2,'c'), 1) == (['a'], None)
"""),
    "C5": ("detected", """from transactions import apply_ops
def test_release_outer():
    ops = [('save','a',0), ('save','b',0), ('put','x',1),
           ('release','a',0), ('rollback','b',0)]
    assert apply_ops({}, ops)[0] == {'x': 1}
"""),
    "C6": ("detected", """from streaming import emit
def test_finish_shorter_stop():
    assert emit(['ax','y'], ['axyz','xy']) == ['', 'a', '']
"""),
}
