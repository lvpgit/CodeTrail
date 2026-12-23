"""按题目的轮次推进对话，在指定检查点执行对应的上下文策略。"""

from codetrail.core.agent import Agent
from codetrail.session.tracing import annotate, span
from evals.framework.graders import classify_ack
from evals.framework.tasks import Task
from evals.pilots.fixed_history import FixedHistory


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
