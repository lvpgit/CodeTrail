"""记录一次任务的执行顺序、耗时和结果。只收集运行指标，不保存对话或工具正文。"""

import asyncio
import json
import logging
import sqlite3
from collections.abc import Awaitable
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from codetrail.session_store import workspace_key


# 根据字段自动生成 __init__、__repr__ 等方法，方便创建和查看 Span 实例。
@dataclass
class Span:
    """一个执行步骤。子步骤的时间包含在父步骤内，不能直接累加。"""

    kind: str
    data: dict
    status: str = "ok"
    start_ms: float = 0
    duration_ms: float = 0
    children: list["Span"] = field(default_factory=list)


# ContextVar 按异步执行上下文保存值，避免并发任务共享并互相覆盖当前追踪状态。
# _active 保存当前步骤和计时基准；子步骤据此查找父步骤并计算相对开始时间。
# asyncio.gather 创建的任务会继承各自创建时的上下文，避免并发工具被误记成彼此的子步骤。
_active: ContextVar[tuple[Span, float] | None] = ContextVar("active_span", default=None)


# 将生成器包装成上下文管理器，让 span 可通过 with 使用并在进入/退出时执行追踪逻辑。
@contextmanager
def span(kind: str, **data):
    """进入时按开始顺序挂到父节点，离开时记录耗时，并原样传播异常。"""
    start = perf_counter()
    step = Span(kind, data)
    origin = start
    if parent := _active.get():  # 根节点跳过挂载步骤
        owner, origin = parent
        owner.children.append(step)  # 例如把 approval 挂到 Edit 的 children 下
        step.start_ms = round((start - origin) * 1000, 2)
    token = _active.set((step, origin))  # 让后续嵌套的 span 把 step 当作父节点
    try:
        yield step  # 把节点交给 as 后的变量。接下来执行 with 块内的代码。
    except (asyncio.CancelledError, KeyboardInterrupt):
        step.status = "cancelled"
        raise
    except Exception as exc:
        step.status = "error"
        step.data["error"] = type(exc).__name__
        raise
    finally:
        step.duration_ms = round((perf_counter() - start) * 1000, 2)
        _active.reset(token)  # 恢复进入前的节点。子节点仍留在树中。


def annotate(*, status: str | None = None, **data) -> None:
    """在得知实际结果的位置补充当前步骤的信息。"""
    if current := _active.get():
        step = current[0]  # 直接在已有节点上补充信息
        if status:
            step.status = status
        step.data.update(data)


async def wait_for_approval(decision: Awaitable[bool]) -> bool:
    """单列等待用户的时间。被拒绝的工具不会被计作执行失败。"""
    with span("approval") as approval:
        allowed = await decision
        approval.status = "approved" if allowed else "denied"
    if not allowed:
        # 已退出审批的 with 块。此时 annotate 标记的是外层工具。
        annotate(status="denied")
    return allowed


class TraceStore:
    """每个任务结束时追加一行，失败的任务也可以独立于会话快照回看。"""

    def __init__(self, path: Path, working_dir: Path):
        self.path = path
        self.workspace = workspace_key(working_dir)

    @contextmanager
    def capture(self, mode: str, model: str, session_id: str | None = None):
        started = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            with span(mode, model=model) as root:
                yield root  # 交互模式下回到 UI 执行 agent.run()。各步骤挂在这棵树上。
        finally:
            # 即使 SQLite 暂时不可用，也要让原任务正常返回或抛出原来的异常。
            try:
                self._save(started, session_id, root)
            except (OSError, sqlite3.Error) as exc:
                logging.getLogger("codetrail").warning("Trace not saved: %s", exc)

    def _save(self, started: str, session_id: str | None, root: Span) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(root), ensure_ascii=False)
        with closing(sqlite3.connect(self.path, timeout=0.2)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY, working_dir TEXT NOT NULL, session_id TEXT,
                    started_at TEXT NOT NULL, payload TEXT NOT NULL
                )
            """)
            db.execute("""
                INSERT INTO traces (working_dir, session_id, started_at, payload)
                VALUES (?, ?, ?, ?)
            """, (self.workspace, session_id, started, payload))

    def recent(self, trace_id: int | None = None, limit: int = 1) -> list[sqlite3.Row]:
        """只返回本工作目录的记录。默认取最后写入的一条。"""
        if not self.path.exists():
            return []
        uri = self.path.absolute().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            return db.execute("""
                SELECT id, session_id, started_at, payload FROM traces
                WHERE working_dir=? AND (? IS NULL OR id=?)
                ORDER BY id DESC LIMIT ?
            """, (self.workspace, trace_id, trace_id, limit)).fetchall()
