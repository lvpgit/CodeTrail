"""在独立目录里运行一道题，保留 Agent 的操作记录和最终验收结果，供批量评测汇总。"""

import asyncio
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from codetrail.agent import Agent
from codetrail.compaction import ContextBudgetError
from codetrail.config import Settings
from codetrail.tracing import annotate, span
from evals.failures import FailureCase
from evals.fixed_history import FixedHistory
from evals.graders import classify_ack, classify_reply, grade
from evals.metrics import context_metrics, outcomes, timeline, trial_metrics
from evals.replay import ReplayClient
from evals.tasks import Task
from evals.workspace import build_registry

# 每个组名对应一种 Agent 配置。相邻两组只改变一个开关，方便比较它的作用。
VARIANTS = ("base", "planning", "full", "auto", "enhanced")
QUOTE_VARIANTS = {"summary": "summary-quotes", "automatic": "automatic-quotes"}
# 第二次对照沿用原话组，只有 -recent 改用 Token 选择近期交互。
RECENT_VARIANTS = {"summary-quotes": "summary-recent", "automatic-quotes": "automatic-recent"}
DEDUP_VARIANTS = {"summary-recent": "summary-dedup", "automatic-recent": "automatic-dedup"}
PRUNE_VARIANTS = {"automatic-dedup": "automatic-prune"}
WITH_DEDUP = (*DEDUP_VARIANTS.values(), *PRUNE_VARIANTS.values())
WITH_RECENT = (*RECENT_VARIANTS.values(), *WITH_DEDUP)
WITH_QUOTES = (*QUOTE_VARIANTS.values(), *WITH_RECENT)
CONTEXT_VARIANTS = ("intact", "trim", *QUOTE_VARIANTS, *WITH_QUOTES)


async def run_dialogue(
    agent: Agent, task: Task, variant: str, fixed: FixedHistory | None = None,
) -> str:
    """从头或从指定快照开始多轮对话，返回最终答复，未正常结束时停止追加新任务。"""
    start_after = 0
    if fixed:
        # restore_state 会复制数据。两组只共用起点，不会把某一组的新摘要写回快照。
        agent.restore_state(fixed.state)
        start_after = fixed.turn
        with span("interaction", number=fixed.turn, fixed_history=True):
            await agent.summarize_history()
    for number, exchange in enumerate((*task.history[start_after:], None), start=start_after + 1):
        # 每轮独立标记停止原因，工具和摘要消耗都归入触发它们的用户轮次。
        with span("interaction", number=number) as step:
            # 只把题面视作原话，排除评测器每轮追加的读日志和回复 OK 等提示。
            reply = await agent.run(
                exchange.request() if exchange else task.request(),
                memory_query=exchange.prompt if exchange else None,
            )
            if exchange and step.status == "end_turn":
                # 保留确认类别供失败分析，只有精确的 OK 才通过本轮检查。
                step.data["ack_kind"] = classify_ack(reply)
                step.data["ack"] = step.data["ack_kind"] == "ok"
                if exchange.compact:
                    # 同一轮结束后再分组。完整历史不处理，自动组由主循环自己判断。
                    if variant.startswith("summary"):
                        await agent.summarize_history()
                    elif variant == "trim":
                        before = len(agent.messages)
                        with span("trim") as trim:
                            agent.compact_history(agent.settings.compact_keep_recent)
                            trim.data["removed"] = before - len(agent.messages)
        annotate(status=step.status)
        if step.status != "end_turn":
            break
    return reply


async def run_trial(
    task: Task, settings: Settings, *, variant: str = "full", live: bool = False,
    repeat: int = 1, timeout: int = 120,
    pytest_image: str | None = None, replay_files: dict[str, str] | None = None,
    failure: FailureCase | None = None, replay_extra: str = "", fixed: FixedHistory | None = None,
) -> dict:
    """让指定配置的 Agent 独立完成一道题，返回本次判分、失败原因和执行记录。

    一次调用只运行一次。repeat 是本次的序号，重复执行由 run_suite() 负责。
    超时记为任务失败，模型无响应或运行异常单独记为 error，方便报告区分两类问题。
    """
    row = {
        "task": task.id, "kind": task.kind, "variant": variant, "repeat": repeat,
        "mode": "live" if live else "replay", "model": settings.model if live else "replay",
        "status": "error", "reason": "", "checks": {}, "claimed_done": False,
        "agent_ms": None, "grade_ms": None, "tokens": None, "trace": [],
    }
    start_after = fixed.turn if fixed else 0
    if fixed:
        row["history_sha256"] = fixed.digest
    # 第 3 步，从题目原始文件开始。超时后也要在临时目录清理前保存已经写入的内容。
    with TemporaryDirectory(prefix="codetrail-task-") as folder:
        workspace = Path(folder).resolve()
        try:
            task.prepare(workspace)
            local = replace(settings, working_dir=workspace, auto_approve=True, mcp_servers={})
            if task.history:
                local.auto_compact = variant.startswith("automatic")
                local.deduplicate_reads = variant in WITH_DEDUP
                local.prune_search_results = variant in PRUNE_VARIANTS.values()
                # 旧对照组只测原有策略，避免新增的通用清理改变历史基线。
                local.prune_tool_results = False
                # 旧分组仍按清单里的消息条数切分，避免修改运行时默认值后改变历史基线。
                if variant not in WITH_RECENT:
                    local.compact_recent_tokens = 0
                if variant not in WITH_QUOTES:
                    local.compact_user_tokens = 0

            # 第 4 步，按组名配置 Agent。planning 在 base 上提供 TodoWrite，
            # full 只验证已有测试，auto 允许模型选择补测，enhanced 强制补测。
            # 关闭额外的计划存储，避免被裁剪的约束经计划重新进入请求。
            planning = variant != "base" and not task.history
            allow_extra = variant in ("auto", "enhanced")
            agent = Agent(
                local, build_registry(task, pytest_image, failure, allow_extra=allow_extra),
                client=None if live else ReplayClient(
                    task, planning, replay_files, variant, replay_extra, start_after=start_after,
                ),
                enforce_verification=variant in ("full", "auto", "enhanced") or bool(task.history),
                require_extra_tests=variant == "enhanced",
                verification_files=tuple(task.files),
            )
            if not planning:
                # Agent 初始化时会自动注册 TodoWrite，base 需要在第一次模型请求前移除它。
                agent.registry.unregister("TodoWrite")

            try:
                # 第 5 步，多轮题共用一个工作区和整题限时，每次输入仍有自己的主循环轮数上限。
                with span("evaluation") as root:
                    async with asyncio.timeout(timeout):
                        if task.history:
                            reply = await run_dialogue(agent, task, variant, fixed)
                        else:
                            reply = await agent.run(task.request())
            finally:
                # 第 6 步，即使中途超时，也从已有轨迹中提取模型请求、工具调用和公开测试结果。
                row["agent_ms"] = root.duration_ms
                row["trace"] = timeline(root, agent.registry.tool_names)
                if task.history:
                    row["context"] = context_metrics(
                        row["trace"], live=live, final_turn=len(task.history) + 1,
                        log_seen=fixed.read_log if fixed else False,
                    )
                row.update(trial_metrics(row["trace"]))
                row["stop"] = root.status
                row["verification_required"] = agent.verification.required
                row["extra_required"] = agent.verification.extra_required
                if live:
                    usage = agent.client.usage
                    row.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                               cache_read_tokens=usage.cache_read_tokens,
                               cache_creation_tokens=usage.cache_creation_tokens)
                    row["tokens"] = usage.total
                await agent.client.close()

            if root.status == "no_response":
                row["reason"] = "no_response"
                row.update(outcomes(row))
                return row
            # 第 7 步，只分类正常结束时的模型答复。程序生成的停止说明不能算模型格式错误。
            if task.editable and root.status == "end_turn":
                row["reply_kind"] = classify_reply(reply)
            row["claimed_done"] = bool(task.editable) and reply.strip() == "DONE"
            # 原有严格判分保持不变，分项指标只用来解释结果。
            start = perf_counter()
            if task.history and root.status != "end_turn":
                checks = {}
            else:
                checks = await grade(
                    task, workspace, reply, row["trace"],
                    pytest_image=pytest_image, failure=failure, context=row.get("context"),
                    start_after=start_after,
                )
            row["grade_ms"] = round((perf_counter() - start) * 1000, 2)
            checks["end_turn"] = root.status == "end_turn"
            row["checks"] = checks
            row["status"] = "passed" if all(checks.values()) else "failed"
            row["reason"] = ", ".join(key for key, passed in checks.items() if not passed)
        except ContextBudgetError:
            # 预算不足属于一次未完成的任务，不能漏出成功率分母。摘要失败另列。
            if task.history:
                row["status"] = "failed"
                summary_error = any(
                    e["kind"] == "summary" and e["status"] == "error" for e in row["trace"]
                )
                row["reason"] = "summary_failed" if summary_error else "context_budget"
                row["stop"] = row["reason"]
            else:
                row["reason"] = "ContextBudgetError"
        except TimeoutError:
            row["status"] = "failed"
            row["reason"] = "timeout"
        except Exception as exc:
            # 错误消息可能含模型服务地址、请求内容或密钥。只记录类型并继续下一题。
            row["status"] = "error"
            row["reason"] = type(exc).__name__

        row.update(outcomes(row))
        # 判分已结束。保存失败材料不再执行测试，也不改变该次任务的成绩。
        if failure and task.editable and row["status"] == "failed":
            try:
                row["artifacts"] = failure.save(task, workspace, row["reason"])
            except (OSError, ValueError) as exc:
                row["artifact_error"] = type(exc).__name__
    return row
