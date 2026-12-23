"""为两种近期对话保留策略准备同一份历史，让对照从摘要前的同一刻开始。"""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from codetrail.config.settings import Settings
from codetrail.core.agent import Agent
from codetrail.session.state import SessionState
from codetrail.session.tracing import span
from evals.framework.metrics import timeline
from evals.framework.replay import ReplayClient
from evals.framework.tasks import Case, Task
from evals.framework.workspace import build_registry


def select_fixed_cases(cases: list[Case], args) -> list[Case]:
    """只保留可共用同一段历史的问答题，点名不适用的题目时明确报错。"""
    if args.dataset != "context-recent" or not (args.compare_recent or args.compare_dedup):
        raise ValueError(
            "--fixed-history 需要 context-recent 和 --compare-recent 或 --compare-dedup"
        )
    # 整批选择时只取固定检查点题。单独点名的自动压缩题不能悄悄略过。
    fixed = [case for case in cases if case.track == "retention"]
    if not fixed or (args.task and len(fixed) != len(cases)):
        raise ValueError("固定历史只支持有固定检查点的题目，自动压缩题请去掉 --fixed-history")
    for case in fixed:
        if case.task.kind != "answer" or sum(e.compact for e in case.task.history) != 1:
            raise ValueError(f"{case.code} 必须是只有一个压缩检查点的问答题")
    return fixed


@dataclass(frozen=True)
class FixedHistory:
    """保存检查点前的完整交互和原始输入，供每个实验组恢复独立副本。"""

    turn: int
    state: SessionState
    read_log: bool
    digest: str


async def prepare_history(task: Task, settings: Settings) -> FixedHistory:
    """用本地预设回复和真实 Read 工具生成摘要前的快照，全程无需模型服务。"""
    turn, = [i for i, exchange in enumerate(task.history, 1) if exchange.compact]
    # 只装入前半段题面。交卷要求、标准答案和检查点后的输入不参与准备。
    prefix = replace(task, history=task.history[:turn], prompt="", expected=None)
    with TemporaryDirectory(prefix="codetrail-history-") as folder:
        workspace = Path(folder).resolve()
        prefix.prepare(workspace)
        local = replace(
            settings, working_dir=workspace, auto_approve=True, auto_compact=False, mcp_servers={},
        )
        client = ReplayClient(prefix, planning=False)
        agent = Agent(local, build_registry(prefix), client=client)
        agent.registry.unregister("TodoWrite")
        # 不走轮末的压缩分支，等两组各自恢复历史以后再决定保留哪些原文。
        with span("prepare") as root:
            for exchange in prefix.history:
                reply = await agent.run(exchange.request(), memory_query=exchange.prompt)
                if reply != "OK":
                    raise ValueError(f"{task.id} 无法生成固定历史")
        reads = sum(e.get("full_log", False) for e in timeline(root, agent.registry.tool_names))
        if reads != sum(item.read_log for item in prefix.history):
            raise ValueError(f"{task.id} 准备历史时未按要求读取日志")
        state = agent.export_state()

    # 报告只保存指纹，便于确认两组起点相同，避免写出对话正文和整份日志。
    data = json.dumps(state.to_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
    return FixedHistory(turn, state, bool(reads), hashlib.sha256(data).hexdigest())
